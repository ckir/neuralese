import builtins
import ctypes
import dataclasses
import errno
import hashlib
import json
import mmap
import os
import sys
import types
from pathlib import Path
from unittest.mock import ANY

import pytest

from neuralese import cli, pins, stage0
from neuralese.fetch import FetchError
from neuralese.stage0 import PhaseLog, count, measure
from neuralese.thoughts import filters
from neuralese.thoughts.questions import load_questions, make_pairs, sample
from tests.conftest import ANSWERS, FACTS, install_known, novel_questions

PROMPTS = ["the cat sat on the mat", "a cat slept on the mat and then slept"]
# uids 4 and 7 of the sample file fall in the test split; their prompts name these.
TEST_SPLIT_MARKERS = ("Emma", "Queen Victoria")


def lines_of(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def phases_of(path: Path) -> list[str]:
    return [rec["phase"] for rec in lines_of(path) if rec["event"] == "end"]


# --- PhaseLog ---------------------------------------------------------------------------------


def test_phase_log_writes_start_before_the_work_runs(tmp_path):
    log = PhaseLog(tmp_path / "p.jsonl")
    with pytest.raises(KeyboardInterrupt):
        with log.phase("load"):
            assert json.loads((tmp_path / "p.jsonl").read_text().splitlines()[-1]) == {
                "phase": "load",
                "event": "start",
                "rss_mb": ANY,
            }
            raise KeyboardInterrupt


def test_phase_log_end_has_peak_and_seconds(tmp_path):
    log = PhaseLog(tmp_path / "p.jsonl")
    with log.phase("load"):
        pass
    start, end = lines_of(tmp_path / "p.jsonl")
    assert end == {"phase": "load", "event": "end", "peak_rss_mb": ANY, "seconds": ANY}
    assert isinstance(end["seconds"], float) and isinstance(end["peak_rss_mb"], float)
    assert end["peak_rss_mb"] >= start["rss_mb"]


def test_phase_log_records_the_memory_the_process_reports_in_each_phase(tmp_path, monkeypatch):
    # scripted readings: the high-water mark rises in phase "b", the phase that needed the memory
    readings = {"VmRSS": iter([100.0, 150.0, 120.0]), "VmHWM": iter([110.0, 400.0, 400.0])}
    monkeypatch.setattr(stage0, "_status_mb", lambda field: next(readings[field]))
    log = PhaseLog(tmp_path / "p.jsonl")
    for name in ("a", "b", "c"):
        with log.phase(name):
            pass
    records = lines_of(tmp_path / "p.jsonl")
    assert [(r["phase"], r["event"], r.get("rss_mb"), r.get("peak_rss_mb")) for r in records] == [
        ("a", "start", 100.0, None),
        ("a", "end", None, 110.0),
        ("b", "start", 150.0, None),
        ("b", "end", None, 400.0),
        ("c", "start", 120.0, None),
        ("c", "end", None, 400.0),
    ]
    assert log.peaks() == {"a": 110.0, "b": 400.0, "c": 400.0}


def test_status_mb_reads_the_proc_status_fields():
    resident, high_water = stage0._status_mb("VmRSS"), stage0._status_mb("VmHWM")
    assert resident > 0 and high_water >= resident


def test_status_mb_follows_the_memory_the_process_touches():
    # Megabytes on every platform: touching 256 MB raises resident memory by about that much, not by a
    # thousandth (kB read as bytes) or a thousand times (bytes read as kB). Unmapping it lowers resident memory
    # again while the high-water mark still covers it, which a "peak" that echoed the current figure would not.
    before = stage0._status_mb("VmRSS")
    size = 256 * 1024 * 1024
    block = mmap.mmap(-1, size)  # an anonymous mapping: close() gives it back to the system at once
    block[::4096] = b"\x01" * (size // 4096)  # one write per page makes every page resident
    resident = stage0._status_mb("VmRSS")
    block.close()
    after, high_water = stage0._status_mb("VmRSS"), stage0._status_mb("VmHWM")
    assert 200 <= resident - before < 400
    assert after <= resident - 200
    # The kernel's counters are batched, so Linux's VmHWM can trail VmRSS by a few hundred kB (measured: 650.4
    # against 650.6); a peak that echoed the current figure would trail it by the whole 256 MB.
    assert resident - 16 <= high_water < 64 * 1024


def test_status_mb_refuses_a_field_it_does_not_know():
    with pytest.raises(RuntimeError, match="VmNope"):
        stage0._status_mb("VmNope")


class _FakeCall:
    """A foreign function stand-in: takes the argtypes and restype the reader sets, returns a fixed value."""

    def __init__(self, result):
        self.result = result
        self.argtypes = self.restype = None

    def __call__(self, *args):
        return self.result


@pytest.mark.skipif(sys.platform != "darwin", reason="the Mach task_info reader is macOS's")
def test_status_mb_raises_when_task_info_fails(monkeypatch):
    real = ctypes.CDLL(None)
    libc = types.SimpleNamespace(_handle=real._handle, task_info=_FakeCall(5))  # 5: KERN_FAILURE
    monkeypatch.setattr(ctypes, "CDLL", lambda name: libc)
    with pytest.raises(RuntimeError, match="kern_return_t 5"):
        stage0._status_mb("VmRSS")


@pytest.mark.skipif(sys.platform != "win32", reason="the GetProcessMemoryInfo reader is Windows'")
def test_status_mb_raises_the_windows_error_when_get_process_memory_info_fails(monkeypatch):
    kernel32 = types.SimpleNamespace(GetCurrentProcess=_FakeCall(-1), K32GetProcessMemoryInfo=_FakeCall(0))
    monkeypatch.setattr(ctypes, "WinDLL", lambda name, use_last_error=False: kernel32)
    monkeypatch.setattr(ctypes, "get_last_error", lambda: 5)  # 5: ERROR_ACCESS_DENIED
    with pytest.raises(OSError) as raised:
        stage0._status_mb("VmHWM")
    assert getattr(raised.value, "winerror", None) == 5


@pytest.mark.skipif(sys.platform != "linux", reason="renames the process through Linux prctl and reads /proc")
def test_status_mb_reads_the_fields_when_the_process_name_is_not_ascii():
    # The kernel copies the process name into the `Name:` line as raw bytes, e.g. when the
    # interpreter is started through a path like `.../pÿthon`. Rename this process to that
    # (PR_SET_NAME = 15) and read the real file.
    libc = ctypes.CDLL(None, use_errno=True)
    old_name = Path("/proc/self/comm").read_bytes().rstrip(b"\n")
    assert libc.prctl(15, ctypes.c_char_p("pÿthon".encode()), 0, 0, 0) == 0
    try:
        assert Path("/proc/self/status").read_bytes().startswith(b"Name:\tp\xc3\xbfthon\n")
        assert stage0._status_mb("VmRSS") > 0
    finally:
        libc.prctl(15, ctypes.c_char_p(old_name), 0, 0, 0)


def test_phase_log_end_is_written_when_the_work_fails(tmp_path):
    log = PhaseLog(tmp_path / "p.jsonl")
    with pytest.raises(RuntimeError):
        with log.phase("run"):
            raise RuntimeError("boom")
    assert [(r["phase"], r["event"]) for r in lines_of(tmp_path / "p.jsonl")] == [("run", "start"), ("run", "end")]
    assert log.failed_phase == "run"


def test_phase_log_fsyncs_every_line_and_makes_parent_directories(tmp_path, monkeypatch):
    synced = []
    monkeypatch.setattr(os, "fsync", lambda fd: synced.append(fd))
    log = PhaseLog(tmp_path / "deep" / "er" / "p.jsonl")
    with log.phase("a"):
        pass
    assert len(synced) == 2 and (tmp_path / "deep" / "er" / "p.jsonl").is_file()


def test_phase_log_appends_to_an_existing_file(tmp_path):
    path = tmp_path / "p.jsonl"
    with PhaseLog(path).phase("first"):
        pass
    with PhaseLog(path).phase("second"):
        pass
    assert phases_of(path) == ["first", "second"]


# --- count ------------------------------------------------------------------------------------


def spy_on_make_pairs(monkeypatch):
    seen = []
    real = stage0.make_pairs

    def spy(questions, **kwargs):
        seen.append(([q.uid for q in questions], kwargs))
        return real(questions, **kwargs)

    monkeypatch.setattr(stage0, "make_pairs", spy)
    return seen


def test_count_filters_before_pairing(tiny_lm, monkeypatch, tmp_path):
    # 4 questions in one category, 2 known to the fake model (different facts and answers):
    # the pairing sees exactly those 2 questions, and both are survivors
    questions = novel_questions()
    install_known(monkeypatch, tiny_lm, questions, {0, 1})
    seen = spy_on_make_pairs(monkeypatch)
    result = count(tiny_lm, questions, PhaseLog(tmp_path / "p.jsonl"))
    assert [uids for uids, _ in seen] == [[0, 1]]
    assert result["survivors"] == 2


def test_count_result_names_model_revision_format_and_seed(tiny_lm, monkeypatch, tmp_path):
    questions = novel_questions()
    install_known(monkeypatch, tiny_lm, questions, {0, 1})
    seen = spy_on_make_pairs(monkeypatch)
    result = count(tiny_lm, questions, PhaseLog(tmp_path / "p.jsonl"), seed=7)
    assert (result["model"], result["revision"], result["number_format"], result["seed"]) == (
        "tiny",
        "none",
        "float32",
        7,
    )
    assert seen[0][1] == {"seed": 7}  # the seed reaches the pairing
    assert result["sample_size"] == 4
    assert count(tiny_lm, questions, PhaseLog(tmp_path / "q.jsonl"))["seed"] == 0


@pytest.mark.parametrize(
    ("known", "survivors"),
    [
        ({0, 1, 2, 3}, 4),  # two pairs
        ({0, 1, 2}, 2),  # three questions pass the filter, but one has no partner: it is not a survivor
        ({0}, 0),  # a single question cannot form a pair
        (set(), 0),
    ],
)
def test_count_reports_survivors_as_questions_in_pairs(tiny_lm, monkeypatch, tmp_path, known, survivors):
    questions = novel_questions()
    install_known(monkeypatch, tiny_lm, questions, known)
    result = count(tiny_lm, questions, PhaseLog(tmp_path / "p.jsonl"))
    assert result["survivors"] == survivors
    assert result["survival_rate"] == survivors / 4
    assert result["survivors_by_split"] == ({"train": survivors} if survivors else {})
    # the pair funnel counts pairs: twice its remaining pairs is the survivor count
    assert result["pair_funnel_text"].splitlines()[-1] == f"remaining: {survivors // 2}"
    assert result["question_funnel_text"].splitlines()[-1] == f"remaining: {len(known)}"


def test_count_reports_both_funnels_as_text_and_lists_and_its_seconds(tiny_lm, monkeypatch, tmp_path):
    questions = novel_questions()
    install_known(monkeypatch, tiny_lm, questions, {0, 1})
    log = PhaseLog(tmp_path / "p.jsonl")
    result = count(tiny_lm, questions, log)
    # lists are the funnel steps, JSON-encodable
    assert [step[0] for step in result["question_funnel"]] == [
        "fact_in_prompt",
        "position",
        "two_step_wrong",
        "step1_wrong",
        "step2_wrong",
    ]
    assert [step[0] for step in result["pair_funnel"]] == ["common_first_word", "same_fact_token", "same_answer_token"]
    assert [step[1] for step in result["question_funnel"]] == [0, 0, 2, 0, 0]
    assert result["question_funnel_text"].startswith(f"in: {result['sample_size']}\nfact_in_prompt: -0")
    assert result["seconds"] == pytest.approx(log.finished["filter"]["seconds"] + log.finished["pair"]["seconds"])
    assert phases_of(tmp_path / "p.jsonl") == ["filter", "pair"]
    json.dumps(result)


# --- measure ----------------------------------------------------------------------------------


MEASURE_KEYS = {
    "model",
    "revision",
    "number_format",
    "load_seconds",
    "seconds_per_prompt",
    "capture_seconds_per_prompt",
    "replace_seconds_per_prompt",
    "peak_rss_mb",
    "top_tokens",
    "ok",
    "device",
    "gpu",
    "gpu_peak_mb",
}


def test_measure_result_has_the_contract_keys(tiny_lm, monkeypatch, tmp_path):
    monkeypatch.setattr(stage0, "load_model", lambda key, fmt, device="auto": tiny_lm)
    log = PhaseLog(tmp_path / "p.jsonl")
    result = measure("pythia", "float32", PROMPTS, log)
    assert set(result) == MEASURE_KEYS and result["ok"] is True
    assert (result["model"], result["revision"], result["number_format"]) == ("tiny", "none", "float32")
    assert len(result["top_tokens"]) == len(PROMPTS) and all(isinstance(t, int) for t in result["top_tokens"])
    for key in ("load_seconds", "seconds_per_prompt", "capture_seconds_per_prompt", "replace_seconds_per_prompt"):
        assert isinstance(result[key], float)
    assert list(result["peak_rss_mb"]) == ["load", "run", "capture", "replace"]
    assert list(result["peak_rss_mb"].values()) == sorted(result["peak_rss_mb"].values())
    assert phases_of(tmp_path / "p.jsonl") == ["load", "run", "capture", "replace"]
    json.dumps(result)


def test_measure_times_each_phase_per_prompt_over_the_prompts_it_used(tiny_lm, monkeypatch, tmp_path):
    monkeypatch.setattr(stage0, "load_model", lambda key, fmt, device="auto": tiny_lm)
    prompts = [PROMPTS[i % 2] for i in range(20)]
    seen = {"run": [], "capture": [], "replace": []}
    monkeypatch.setattr(
        stage0, "top_next_tokens", lambda lm, ps, **kw: seen["run"].append((list(ps), kw)) or [0] * len(ps)
    )
    real_capture, real_replace = stage0.capture, stage0.run_replaced
    monkeypatch.setattr(stage0, "capture", lambda lm, p: seen["capture"].append(p) or real_capture(lm, p))
    monkeypatch.setattr(stage0, "run_replaced", lambda lm, p, *a: seen["replace"].append(p) or real_replace(lm, p, *a))
    log = PhaseLog(tmp_path / "p.jsonl")
    result = measure("pythia", "float32", prompts, log)
    assert seen["run"] == [(prompts, {"batch_size": 16})]
    assert seen["capture"] == prompts[:8] and seen["replace"] == prompts[:8]
    assert result["seconds_per_prompt"] == pytest.approx(log.finished["run"]["seconds"] / 20)
    assert result["capture_seconds_per_prompt"] == pytest.approx(log.finished["capture"]["seconds"] / 8)
    assert result["replace_seconds_per_prompt"] == pytest.approx(log.finished["replace"]["seconds"] / 8)


@pytest.mark.parametrize(
    ("patched", "phase"),
    [("load_model", "load"), ("top_next_tokens", "run"), ("capture", "capture"), ("run_replaced", "replace")],
)
def test_measure_records_failure_phase(monkeypatch, tmp_path, tiny_lm, patched, phase):
    monkeypatch.setattr(stage0, "load_model", lambda key, fmt, device="auto": tiny_lm)

    def boom(*args, **kwargs):
        raise RuntimeError(f"{patched} broke")

    monkeypatch.setattr(stage0, patched, boom)
    result = measure("qwen", "bfloat16", PROMPTS, PhaseLog(tmp_path / "p.jsonl"))
    assert result["ok"] is False and result["failed_phase"] == phase
    assert result["error"] == f"RuntimeError: {patched} broke"
    assert set(result) == MEASURE_KEYS | {"error", "failed_phase"}
    assert result["number_format"] == "bfloat16"
    json.dumps(result)


def test_measure_failure_before_load_still_names_the_pinned_model(monkeypatch, tmp_path):
    def unavailable(key, fmt, device="auto"):
        raise stage0.ModelUnavailable("no network")

    monkeypatch.setattr(stage0, "load_model", unavailable)
    result = measure("qwen", "float32", PROMPTS, PhaseLog(tmp_path / "p.jsonl"))
    assert (result["model"], result["revision"]) == pins.MODELS["qwen"]
    assert result["failed_phase"] == "load" and "no network" in result["error"]


# --- the commands -----------------------------------------------------------------------------


def run(capsys, *argv) -> tuple[int, str, str]:
    code = cli.main(["stage0", *argv])
    out = capsys.readouterr()
    return code, out.out, out.err


def test_commands_write_a_phase_log_beside_out(offline, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(stage0, "self_check", lambda lm: ["ok: x"])
    measured, counted = tmp_path / "m.json", tmp_path / "sub" / "c.json"
    assert run(capsys, "measure", "--model", "pythia", "--format", "float32", "--out", str(measured))[0] == 0
    assert (
        run(capsys, "count", "--model", "pythia", "--format", "float32", "--sample", "6", "--out", str(counted))[0] == 0
    )
    assert run(capsys, "check")[0] == 0
    assert phases_of(tmp_path / "m.json.phases.jsonl") == ["download", "load", "run", "capture", "replace"]
    assert phases_of(tmp_path / "sub" / "c.json.phases.jsonl") == ["download", "load", "filter", "pair"]
    assert phases_of(tmp_path / "artifacts" / "stage0-check.phases.jsonl") == ["load", "check"]
    assert not list(tmp_path.glob("*.phases.jsonl.phases.jsonl"))


def test_measure_command_writes_and_prints_the_result(offline, tmp_path, capsys):
    out = tmp_path / "out" / "m.json"
    code, printed, _ = run(
        capsys, "measure", "--model", "pythia", "--format", "float32", "--out", str(out), "--prompts", "3"
    )
    assert code == 0
    assert json.loads(printed) == json.loads(out.read_text())
    result = json.loads(out.read_text())
    assert set(result) == MEASURE_KEYS and result["ok"] is True
    # the first 3 of the sample of train and development questions, nothing else
    expected = [q.prompt for q in sample(load_questions(Path(__file__).parent / "data" / "twohop_sample.csv"), 3)]
    assert offline.prompts == expected and offline.captured == expected
    assert offline.fetch == [(pins.TWOHOP_URL, pins.TWOHOP_SHA256, "TwoHopFact.csv")]
    assert offline.download == ["pythia"] and offline.load == [("pythia", "float32")]
    assert "download" in result["peak_rss_mb"]


def test_measure_command_records_a_failed_download(offline, monkeypatch, tmp_path, capsys):
    def offline_fetch(*args, **kwargs):
        raise FetchError("no network")

    monkeypatch.setattr(stage0, "fetch_pinned", offline_fetch)
    out = tmp_path / "m.json"
    code, printed, _ = run(capsys, "measure", "--model", "qwen", "--format", "bfloat16", "--out", str(out))
    result = json.loads(out.read_text())
    assert code == 1 and json.loads(printed) == result
    assert result["ok"] is False and result["failed_phase"] == "download" and "no network" in result["error"]
    assert (result["model"], result["revision"]) == pins.MODELS["qwen"]
    assert offline.load == []


def test_measure_command_records_a_failed_load_and_exits_1(offline, monkeypatch, tmp_path, capsys):
    def unavailable(key, fmt, device="auto"):
        raise stage0.ModelUnavailable("no licence")

    monkeypatch.setattr(stage0, "load_model", unavailable)
    out = tmp_path / "m.json"
    assert run(capsys, "measure", "--model", "qwen", "--format", "float32", "--out", str(out))[0] == 1
    result = json.loads(out.read_text())
    assert result["failed_phase"] == "load" and result["ok"] is False


def test_count_command_result_and_questions_checksum(offline, monkeypatch, tmp_path, capsys, sample_csv):
    from neuralese.provenance import sha256_file

    out = tmp_path / "c.json"
    code, printed, _ = run(
        capsys, "count", "--model", "pythia", "--format", "float32", "--sample", "6", "--out", str(out)
    )
    result = json.loads(out.read_text())
    assert code == 0 and json.loads(printed) == result
    assert result["sample_size"] == 6 and result["questions_sha256"] == sha256_file(sample_csv)
    assert {
        "survivors",
        "survival_rate",
        "survivors_by_split",
        "question_funnel_text",
        "pair_funnel_text",
        "seconds",
    } <= set(result)
    assert result["seed"] == 0 and result["model"] == "tiny"
    assert offline.load == [("pythia", "float32")]


def test_count_needs_sample_unless_final_test(offline, tmp_path, capsys):
    code, _, err = run(capsys, "count", "--model", "pythia", "--format", "float32", "--out", str(tmp_path / "c.json"))
    assert code == 2 and "--sample" in err
    assert offline.fetch == [] and offline.load == []


def test_count_default_never_loads_test_questions(offline, tmp_path, capsys):
    # spy on load_questions: allow_test stays False; and no test-split question reaches the model
    code, _, _ = run(
        capsys,
        "count",
        "--model",
        "pythia",
        "--format",
        "float32",
        "--sample",
        "100",
        "--out",
        str(tmp_path / "c.json"),
    )
    assert code == 0
    assert offline.load_questions and all(not kw.get("allow_test", False) for kw in offline.load_questions)
    assert offline.prompts, "the filters should have asked the model something"
    assert not [p for p in offline.prompts if any(m in p for m in TEST_SPLIT_MARKERS)]


def test_measure_default_never_loads_test_questions(offline, tmp_path, capsys):
    code, _, _ = run(
        capsys,
        "measure",
        "--model",
        "pythia",
        "--format",
        "float32",
        "--prompts",
        "100",
        "--out",
        str(tmp_path / "m.json"),
    )
    assert code == 0
    assert offline.load_questions and all(not kw.get("allow_test", False) for kw in offline.load_questions)
    assert len(offline.prompts) == 6  # the six train and development questions of the sample file
    assert not [p for p in offline.prompts + offline.captured if any(m in p for m in TEST_SPLIT_MARKERS)]


def test_count_final_test_uses_only_the_test_split_and_whole_of_it(offline, tmp_path, capsys):
    out = tmp_path / "final.json"
    code, _, _ = run(capsys, "count", "--model", "pythia", "--format", "float32", "--final-test", "--out", str(out))
    result = json.loads(out.read_text())
    assert code == 0
    assert offline.load_questions == [{"allow_test": True}]
    assert result["sample_size"] == 2  # uids 4 and 7
    assert "survivors_by_split" not in result
    assert not [p for p in offline.prompts if "Hitchhiker" in p or "Orwell" in p]


def test_count_final_test_sample_limits_it(offline, tmp_path, capsys):
    out = tmp_path / "final.json"
    assert (
        run(
            capsys,
            "count",
            "--model",
            "pythia",
            "--format",
            "float32",
            "--final-test",
            "--sample",
            "1",
            "--out",
            str(out),
        )[0]
        == 0
    )
    assert json.loads(out.read_text())["sample_size"] == 1


def test_final_test_refuses_a_second_run_with_another_out(offline, tmp_path, capsys):
    first, second = tmp_path / "first.json", tmp_path / "second.json"
    base = ("count", "--model", "pythia", "--format", "float32", "--final-test", "--out")
    assert run(capsys, *base, str(first))[0] == 0
    code, _, err = run(capsys, *base, str(second))
    assert code == 1 and "refusing to run the final test again" in err
    assert not second.exists()


def test_final_test_marker_names_the_out_file(offline, tmp_path, capsys):
    out = tmp_path / "final.json"
    assert run(capsys, "count", "--model", "pythia", "--format", "float32", "--final-test", "--out", str(out))[0] == 0
    marker = tmp_path / "cache" / "final-test-pythia.started"
    assert json.loads(marker.read_text())["out"] == str(out)


def test_final_test_leaves_no_marker_when_the_download_fails(offline, monkeypatch, tmp_path, capsys):
    out = tmp_path / "final.json"
    argv = ("count", "--model", "pythia", "--format", "float32", "--final-test", "--out", str(out))
    real_fetch = stage0.fetch_pinned

    def failing(*args, **kwargs):
        raise FetchError("no network")

    monkeypatch.setattr(stage0, "fetch_pinned", failing)
    assert run(capsys, *argv)[0] == 1
    assert not (tmp_path / "cache" / "final-test-pythia.started").exists()
    monkeypatch.setattr(stage0, "fetch_pinned", real_fetch)
    assert run(capsys, *argv)[0] == 0


def test_final_test_leaves_no_marker_when_the_model_fails_to_load(offline, monkeypatch, tmp_path, capsys):
    out = tmp_path / "final.json"
    argv = ("count", "--model", "pythia", "--format", "float32", "--final-test", "--out", str(out))
    real_load = stage0.load_model

    def failing(key, fmt, device="auto"):
        raise stage0.ModelUnavailable("out of memory")

    monkeypatch.setattr(stage0, "load_model", failing)
    assert run(capsys, *argv)[0] == 1
    assert not (tmp_path / "cache" / "final-test-pythia.started").exists()
    monkeypatch.setattr(stage0, "load_model", real_load)
    assert run(capsys, *argv)[0] == 0


def test_refused_final_test_fetches_nothing_and_writes_no_log(offline, tmp_path, capsys):
    marker = tmp_path / "cache" / "final-test-pythia.started"
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text("{}")
    out = tmp_path / "other.json"
    code, _, err = run(capsys, "count", "--model", "pythia", "--format", "float32", "--final-test", "--out", str(out))
    assert code == 1 and f"refusing to run the final test again: {marker} records an earlier final test" in err
    assert offline.fetch == [] and offline.download == [] and offline.load == []
    assert not list(tmp_path.glob("other.json*"))


def test_emit_exclusive_keeps_the_result_when_out_exists(tmp_path):
    out = tmp_path / "r.json"
    out.write_text("old")
    with pytest.raises(FileExistsError) as raised:
        stage0._emit({"a": 1}, out, exclusive=True)
    assert out.read_text() == "old"
    (kept,) = tmp_path.glob(out.name + ".*.part")
    assert raised.value.filename == str(kept)
    assert json.loads(kept.read_text()) == {"a": 1}


def test_emit_leaves_no_temporary_file(tmp_path):
    out, out2 = tmp_path / "r.json", tmp_path / "r2.json"
    stage0._emit({"a": 1}, out)
    stage0._emit({"a": 2}, out2, exclusive=True)
    assert not list(tmp_path.glob("*.part"))
    assert json.loads(out.read_text()) == {"a": 1} and json.loads(out2.read_text()) == {"a": 2}


def test_count_refuses_second_final_test(offline, tmp_path, capsys):
    out = tmp_path / "final.json"
    argv = ("count", "--model", "pythia", "--format", "float32", "--final-test", "--out", str(out))
    assert run(capsys, *argv)[0] == 0
    first = out.read_text()
    offline.fetch.clear()
    offline.load.clear()
    code, printed, err = run(capsys, *argv)
    assert code == 1 and str(out) in err + printed
    assert out.read_text() == first
    # refused before anything was fetched, loaded or logged
    assert offline.fetch == [] and offline.load == []
    assert phases_of(tmp_path / "final.json.phases.jsonl") == ["download", "load", "filter", "pair"]


def test_count_final_test_refusal_applies_to_any_existing_out(offline, tmp_path, capsys):
    out = tmp_path / "final.json"
    out.write_text("not mine")
    code, _, err = run(capsys, "count", "--model", "pythia", "--format", "float32", "--final-test", "--out", str(out))
    assert code == 1 and str(out) in err and out.read_text() == "not mine"
    assert not (tmp_path / "final.json.phases.jsonl").exists()


def test_count_without_final_test_may_overwrite_out(offline, tmp_path, capsys):
    out = tmp_path / "c.json"
    out.write_text("old")
    argv = ("count", "--model", "pythia", "--format", "float32", "--sample", "6", "--out", str(out))
    assert run(capsys, *argv)[0] == 0
    assert json.loads(out.read_text())["sample_size"] == 6


def test_count_failure_names_the_phase_and_exits_1(offline, monkeypatch, tmp_path, capsys):
    def unavailable(key, fmt, device="auto"):
        raise stage0.ModelUnavailable("no licence")

    monkeypatch.setattr(stage0, "load_model", unavailable)
    out = tmp_path / "c.json"
    code, _, err = run(capsys, "count", "--model", "qwen", "--format", "float32", "--sample", "6", "--out", str(out))
    assert code == 1 and "load" in err and "no licence" in err
    assert not out.exists()


# --- worked examples, shards and the pair step -----------------------------------------------


OLD_COUNT_KEYS = {
    "model",
    "revision",
    "number_format",
    "seed",
    "sample_size",
    "survivors",
    "survival_rate",
    "survivors_by_split",
    "question_funnel_text",
    "pair_funnel_text",
    "question_funnel",
    "pair_funnel",
    "seconds",
    "questions_sha256",
}
NEW_COUNT_KEYS = {
    "examples",
    "shard",
    "kept_uids",
    "code_version",
    "library_versions",
    "sample",
    "clean_names",
    "example_uids",
    "device",
    "gpu",
    "gpu_peak_mb",
    "predictions",
    "pair_uids",
    "survivors_by_category",
    "survivors_by_relation",
    "survivors_detector_holdout_by_relation",
    "kept_by_category",
    "pairs",
}
QUESTION_STEPS = ["fact_in_prompt", "position", "two_step_wrong", "step1_wrong", "step2_wrong"]
PAIR_STEPS = ["common_first_word", "same_fact_token", "same_answer_token"]


def install_table(monkeypatch, lm, table):
    """The model's top token after a text is the one the table names for it, otherwise a token that is no name.

    Returns the calls, each the list of texts asked for in one call.
    """
    calls = []
    wrong = lm.tokenizer("a", add_special_tokens=False).input_ids[0]

    def top(model, texts, **_):
        calls.append(list(texts))
        return [table.get(t, wrong) for t in texts]

    monkeypatch.setattr(filters, "top_next_tokens", top)
    return calls


def token_of(lm, word):
    return lm.tokenizer(word, add_special_tokens=False).input_ids[0]


def read(path) -> dict:
    return json.loads(Path(path).read_text())


def test_count_default_output_keeps_its_old_keys_and_adds_the_new_ones(offline, tmp_path, capsys):
    out = tmp_path / "c.json"
    assert run(capsys, "count", "--model", "pythia", "--format", "float32", "--sample", "6", "--out", str(out))[0] == 0
    result = read(out)
    assert set(result) == OLD_COUNT_KEYS | NEW_COUNT_KEYS  # "pairs" is null with --filter-only
    assert result["examples"] == 0 and result["shard"] is None
    assert result["kept_uids"] == sorted(result["kept_uids"]) and isinstance(result["code_version"], str)
    assert set(result["library_versions"]) == {"python", "torch", "transformers"}
    assert [step[0] for step in result["question_funnel"]] == QUESTION_STEPS  # no "no_examples" step by default
    assert [step[0] for step in result["pair_funnel"]] == PAIR_STEPS
    assert phases_of(tmp_path / "c.json.phases.jsonl") == ["download", "load", "filter", "pair"]


def test_count_result_kept_uids_are_the_questions_that_passed_the_filters(tiny_lm, monkeypatch, tmp_path):
    questions = novel_questions()
    install_known(monkeypatch, tiny_lm, questions, {3, 1})
    result = count(tiny_lm, questions, PhaseLog(tmp_path / "p.jsonl"))
    assert result["kept_uids"] == [1, 3]
    assert (result["examples"], result["shard"]) == (0, None)
    assert result["pairs"] == len(result["pair_uids"])
    json.dumps(result)


NOVEL = "novel-author-birthcity"
SPOUSE = "person-spouse-birthcity"


def test_count_with_examples_uses_category_prefixes_and_clean_names(tiny_lm, monkeypatch, tmp_path):
    # one example (uid 0: all answers are equally rare, so the lowest uid is taken); question 2 has the aliases ("then", "the")
    questions = [dataclasses.replace(q, answer_aliases=("then", "the")) if q.uid == 2 else q for q in novel_questions()]
    q0 = questions[0]
    prefix = types.SimpleNamespace(
        two_step=f"{q0.prompt} cat.\n", step1=f"{q0.step1_prompt} France.\n", step2=f"{q0.step2_prompt} cat.\n"
    )
    table = {}
    for q in questions[1:]:
        said = "the" if q.uid == 2 else q.answer  # "the" is an alias of question 2, but a common-first-word one
        table[prefix.two_step + q.prompt] = token_of(tiny_lm, said)
        table[prefix.step1 + q.step1_prompt] = token_of(tiny_lm, q.fact)
        table[prefix.step2 + q.step2_prompt] = token_of(tiny_lm, q.answer)
    calls = install_table(monkeypatch, tiny_lm, table)
    built, filtered, paired = [], [], []
    real_build, real_questions, real_pairs = stage0.build_prefixes, stage0.filter_questions, stage0.filter_pairs
    monkeypatch.setattr(
        stage0, "build_prefixes", lambda qs, pool, **kw: built.append((qs, pool, kw)) or real_build(qs, pool, **kw)
    )
    monkeypatch.setattr(
        stage0, "filter_questions", lambda lm, qs, **kw: filtered.append(kw) or real_questions(lm, qs, **kw)
    )
    monkeypatch.setattr(stage0, "filter_pairs", lambda lm, ps, **kw: paired.append(kw) or real_pairs(lm, ps, **kw))
    result = count(tiny_lm, questions, PhaseLog(tmp_path / "p.jsonl"), seed=3, examples=1, pool=questions)
    assert built == [(questions, questions, {"shots": 1})]  # no seed
    assert [sorted(kw) for kw in filtered] == [["clean_names", "predictions", "prefixes"]] and filtered[0][
        "clean_names"
    ] is True
    assert paired == [{"clean_names": True}]
    assert result["examples"] == 1 and result["seed"] == 3
    # the model is asked the same prefix before every question of the category, in the sample's order;
    # question 0 is the example itself and has no entry; question 2 is gone after the first step
    assert calls[0] == [prefix.two_step + q.prompt for q in questions[1:]]
    assert calls[1] == [prefix.step1 + q.step1_prompt for q in questions[1:] if q.uid != 2]
    assert calls[2] == [prefix.step2 + q.step2_prompt for q in questions[1:] if q.uid != 2]
    assert [step[0] for step in result["question_funnel"]] == [
        "no_examples",
        "fact_in_prompt",
        "answer_in_prompt",
        *QUESTION_STEPS[1:],
    ]
    assert {step[0]: step[1] for step in result["question_funnel"]}["no_examples"] == 1
    assert {step[0]: step[1] for step in result["question_funnel"]}["two_step_wrong"] == 1
    assert result["kept_uids"] == [1, 3]
    assert result["survivors"] == 2  # two kept, one pair


def test_count_without_examples_asks_for_neither_prefixes_nor_clean_names(tiny_lm, monkeypatch, tmp_path):
    questions = novel_questions()
    install_known(monkeypatch, tiny_lm, questions, {0, 1})
    filtered, paired = [], []
    real_questions, real_pairs = stage0.filter_questions, stage0.filter_pairs
    monkeypatch.setattr(
        stage0, "filter_questions", lambda lm, qs, **kw: filtered.append(kw) or real_questions(lm, qs, **kw)
    )
    monkeypatch.setattr(stage0, "filter_pairs", lambda lm, ps, **kw: paired.append(kw) or real_pairs(lm, ps, **kw))
    result = count(tiny_lm, questions, PhaseLog(tmp_path / "p.jsonl"))
    assert [sorted(kw) for kw in filtered] == [["clean_names", "predictions", "prefixes"]]
    assert (
        filtered[0]["prefixes"] is None and filtered[0]["clean_names"] is False and paired == [{"clean_names": False}]
    )
    assert (result["clean_names"], result["example_uids"], result["sample"]) == (False, {}, None)


def test_count_records_sample_clean_names_and_example_uids(tiny_lm, monkeypatch, tmp_path):
    questions = novel_questions()
    install_table(monkeypatch, tiny_lm, {})
    # all four answers are equally rare, so the examples are the lowest uids
    one = count(tiny_lm, questions, PhaseLog(tmp_path / "a.jsonl"), examples=1, pool=questions, sample=4)
    assert (one["sample"], one["clean_names"], one["example_uids"]) == (4, True, {NOVEL: [0]})
    two = count(tiny_lm, questions, PhaseLog(tmp_path / "b.jsonl"), examples=2, pool=questions, sample=3)
    assert (two["sample"], two["clean_names"], two["example_uids"]) == (3, True, {NOVEL: [0, 1]})
    # the examples come from the pool, not from the questions counted
    other = [dataclasses.replace(q, uid=q.uid + 100, fact_id=f"Z{q.uid}") for q in questions[2:]]
    pooled = count(tiny_lm, questions[:2], PhaseLog(tmp_path / "c.jsonl"), examples=1, pool=other)
    assert pooled["example_uids"] == {NOVEL: [102]} and pooled["sample"] is None
    none = count(tiny_lm, questions, PhaseLog(tmp_path / "d.jsonl"), sample=4)
    assert (none["sample"], none["clean_names"], none["example_uids"]) == (4, False, {})
    json.dumps([one, two, pooled, none])


def test_count_command_records_the_sample_asked_for_and_the_example_uids(offline, tmp_path, capsys):
    # train questions of the sample file: 1 and 3 (novel), 5 and 6 (spouse); the answers are all different words
    base = ("count", "--model", "pythia", "--format", "float32")
    out = tmp_path / "c.json"
    assert run(capsys, *base, "--sample", "6", "--examples", "1", "--out", str(out))[0] == 0
    assert (read(out)["sample"], read(out)["clean_names"], read(out)["example_uids"]) == (
        6,
        True,
        {NOVEL: [1], SPOUSE: [5]},
    )
    assert run(capsys, *base, "--sample", "5", "--examples", "2", "--out", str(out))[0] == 0
    assert (read(out)["sample"], read(out)["example_uids"]) == (5, {NOVEL: [1, 3], SPOUSE: [5, 6]})
    assert run(capsys, *base, "--sample", "4", "--out", str(out))[0] == 0
    assert (read(out)["sample"], read(out)["clean_names"], read(out)["example_uids"]) == (4, False, {})
    # with --final-test the result says null without --sample, and the cut with it
    final = tmp_path / "final.json"
    assert run(capsys, *base, "--final-test", "--out", str(final))[0] == 0
    assert read(final)["sample"] is None and read(final)["sample_size"] == 2
    final2 = tmp_path / "final2.json"
    (tmp_path / "cache" / "final-test-pythia.started").unlink()  # one final test per model and machine; start afresh
    assert run(capsys, *base, "--final-test", "--sample", "1", "--out", str(final2))[0] == 0
    assert read(final2)["sample"] == 1 and read(final2)["sample_size"] == 1


def test_final_test_with_examples_takes_examples_only_from_non_test_questions(offline, tmp_path, capsys):
    out = tmp_path / "final.json"
    code, _, _ = run(
        capsys,
        "count",
        "--model",
        "pythia",
        "--format",
        "float32",
        "--final-test",
        "--examples",
        "1",
        "--out",
        str(out),
    )
    result = read(out)
    assert code == 0
    # the questions counted are the test ones (uids 4 and 7), the pool is the train and development questions
    assert offline.load_questions == [{"allow_test": True}, {}]
    assert (
        result["sample_size"] == 2
        and result["sample"] is None
        and result["examples"] == 1
        and result["clean_names"] is True
    )
    assert result["example_uids"] == {NOVEL: [1], SPOUSE: [5]}  # train questions, none of them a test one
    assert "survivors_by_split" not in result
    assert next(step[:2] for step in result["question_funnel"]) == [
        "no_examples",
        0,
    ]  # both test questions got examples
    # the model was given the examples before the test questions' prompts, and no test question inside an example
    line = "The author of the novel The Hitchhiker's Guide to the Galaxy was born in the city of Cambridge.\n"
    assert line + "The author of the novel Emma was born in the city of" in offline.prompts
    assert not [t for t in offline.prompts if "Steventon" in t or "Rosenau" in t]
    assert not [
        t for t in offline.prompts if "Emma" in t and not t.endswith(("Emma was born in the city of", "Emma is"))
    ]
    # the final test still refuses a second run
    assert (
        run(
            capsys,
            "count",
            "--model",
            "pythia",
            "--format",
            "float32",
            "--final-test",
            "--examples",
            "1",
            "--out",
            str(out),
        )[0]
        == 1
    )


def test_count_with_examples_default_pool_is_the_questions_themselves(tiny_lm, monkeypatch, tmp_path):
    questions = novel_questions()
    install_table(monkeypatch, tiny_lm, {})
    result = count(tiny_lm, questions, PhaseLog(tmp_path / "p.jsonl"), examples=2)
    # the two examples are questions 0 and 1 (taken from the questions themselves): they have no entry, 2 and 3 have
    assert result["question_funnel"][0][:2] == ("no_examples", 2)
    assert result["example_uids"] == {NOVEL: [0, 1]}


def test_shard_selects_every_kth_question_and_shards_partition_the_sample(novel, tmp_path, capsys):
    for k in (2, 3):
        shards = []
        for i in range(k):
            out = tmp_path / f"s{k}-{i}.json"
            argv = (
                "count",
                "--model",
                "pythia",
                "--format",
                "float32",
                "--sample",
                "4",
                "--filter-only",
                "--shard",
                f"{i}/{k}",
            )
            assert run(capsys, *argv, "--out", str(out))[0] == 0
            result = read(out)
            assert result["shard"] == f"{i}/{k}"
            assert result["kept_uids"] == sorted(novel.order[i::k])  # positions p with p % k == i of the sampled order
            assert result["sample_size"] == len(novel.order[i::k])
            shards.append(result["kept_uids"])
        assert sorted(uid for shard in shards for uid in shard) == [
            0,
            1,
            2,
            3,
        ]  # the union is the sample, with no repeats
    # a shard past the end of a short sample is empty, and still a result
    out = tmp_path / "empty.json"
    assert (
        run(
            capsys,
            "count",
            "--model",
            "pythia",
            "--format",
            "float32",
            "--sample",
            "2",
            "--filter-only",
            "--shard",
            "3/4",
            "--out",
            str(out),
        )[0]
        == 0
    )
    assert read(out)["sample_size"] == 0 and read(out)["kept_uids"] == []


def test_prefixes_do_not_depend_on_the_shard_count(tiny_lm, monkeypatch, tmp_path):
    questions = novel_questions()
    calls = install_table(monkeypatch, tiny_lm, {})
    built = []
    real_build = stage0.build_prefixes
    monkeypatch.setattr(stage0, "build_prefixes", lambda qs, pool, **kw: built.append(qs) or real_build(qs, pool, **kw))
    texts = {}  # shard layout -> the first texts asked: prefix + two-step prompt of each question in the shard that has an entry
    for layout in (None, (0, 2), (1, 2), (0, 3), (2, 3)):
        calls.clear()
        count(
            tiny_lm,
            questions,
            PhaseLog(tmp_path / "p.jsonl"),
            examples=2,
            pool=questions,
            shard=layout,
            filter_only=True,
        )
        texts[layout] = calls[0]
    assert all(qs == questions for qs in built)  # always built for the whole sample
    # the examples are questions 0 and 1, so only questions 2 and 3 have an entry
    with_entry = [q for q in questions if q.uid in (2, 3)]
    whole = dict(zip([q.uid for q in with_entry], texts[None], strict=True))
    assert all(
        text.endswith(q.prompt) and len(text) > len(q.prompt) for q, text in zip(with_entry, texts[None], strict=True)
    )
    for i, k in [layout for layout in texts if layout is not None]:
        assert texts[(i, k)] == [whole[q.uid] for p, q in enumerate(questions) if p % k == i and q.uid in whole]


def test_filter_only_skips_pairing(novel, monkeypatch, tmp_path, capsys):
    seen = spy_on_make_pairs(monkeypatch)
    out = tmp_path / "f.json"
    assert (
        run(
            capsys,
            "count",
            "--model",
            "pythia",
            "--format",
            "float32",
            "--sample",
            "4",
            "--filter-only",
            "--out",
            str(out),
        )[0]
        == 0
    )
    result = read(out)
    assert seen == []
    assert phases_of(tmp_path / "f.json.phases.jsonl") == ["download", "load", "filter"]
    assert result["pairs"] is None and result["survivors"] is None and result["survival_rate"] is None
    assert result["pair_funnel"] is None and result["pair_funnel_text"] is None
    assert result["survivors_by_split"] is None
    assert result["kept_uids"] == [0, 1, 2, 3] and result["sample_size"] == 4
    assert result["question_funnel_text"].splitlines()[-1] == "remaining: 4"
    assert [step[0] for step in result["question_funnel"]] == QUESTION_STEPS
    assert set(result) == OLD_COUNT_KEYS | NEW_COUNT_KEYS
    lines = lines_of(tmp_path / "f.json.phases.jsonl")
    assert result["seconds"] == next(
        rec["seconds"] for rec in lines if rec["event"] == "end" and rec["phase"] == "filter"
    )


@pytest.mark.parametrize(
    ("extra", "named", "not_named"),
    [
        (["--final-test", "--shard", "0/2", "--filter-only"], "--shard", "--examples"),
        (["--final-test", "--shard", "0/2"], "--shard", "--filter-only"),
        (["--final-test", "--filter-only"], "--filter-only", "--shard"),
        (["--sample", "6", "--shard", "0/2"], "--filter-only", "--final-test"),  # a shard cannot make pairs
        (["--sample", "6", "--examples", "1", "--shard", "1/3"], "--filter-only", "--final-test"),
    ],
)
def test_rejected_option_combinations(offline, tmp_path, capsys, extra, named, not_named):
    out = tmp_path / "c.json"
    out.write_text(
        "old"
    )  # even a --final-test that would be refused for an existing out is refused as a bad combination
    code, printed, err = run(capsys, "count", "--model", "pythia", "--format", "float32", "--out", str(out), *extra)
    assert code == 2 and named in err and not_named not in err and printed == ""
    assert offline.fetch == [] and offline.download == [] and offline.load == [] and offline.load_questions == []
    assert out.read_text() == "old" and not (tmp_path / "c.json.phases.jsonl").exists()


def test_final_test_may_be_combined_with_examples_but_not_with_shard_or_filter_only(offline, tmp_path, capsys):
    out = tmp_path / "c.json"
    argv = ("count", "--model", "pythia", "--format", "float32", "--final-test", "--out", str(out))
    assert (
        stage0._rejected_count_options(cli._build_parser()[0].parse_args(["stage0", *argv, "--examples", "2"])) is None
    )
    for extra, named in (
        (["--shard", "0/2"], "--shard"),
        (["--filter-only"], "--filter-only"),
        (["--shard", "0/2", "--filter-only"], "--shard"),
    ):
        rejected = stage0._rejected_count_options(
            cli._build_parser()[0].parse_args(["stage0", *argv, "--examples", "2", *extra])
        )
        assert rejected is not None and named in rejected and "--examples" not in rejected


def test_the_allowed_combinations_are_not_rejected(novel, tmp_path, capsys):
    base = ("count", "--model", "pythia", "--format", "float32", "--sample", "4", "--out")
    assert run(capsys, *base, str(tmp_path / "a.json"), "--examples", "1", "--filter-only")[0] == 0
    assert run(capsys, *base, str(tmp_path / "b.json"), "--examples", "1", "--filter-only", "--shard", "1/2")[0] == 0
    assert run(capsys, *base, str(tmp_path / "c.json"), "--examples", "1")[0] == 0
    assert read(tmp_path / "c.json")["examples"] == 1 and read(tmp_path / "c.json")["shard"] is None


def test_examples_never_load_test_questions(offline, tmp_path, capsys):
    out = tmp_path / "c.json"
    code, _, _ = run(
        capsys,
        "count",
        "--model",
        "pythia",
        "--format",
        "float32",
        "--sample",
        "100",
        "--examples",
        "1",
        "--out",
        str(out),
    )
    assert code == 0
    assert offline.load_questions and all(not kw.get("allow_test", False) for kw in offline.load_questions)
    # one example per category (uids 1 and 5): the two questions that are the examples have no entry, the others do
    assert next(step[:2] for step in read(out)["question_funnel"]) == ["no_examples", 2]
    prefixed = [text for text in offline.prompts if "\n" in text]
    assert prefixed, "the filters should have been given texts with examples before them"
    assert not [text for text in offline.prompts if any(m in text for m in TEST_SPLIT_MARKERS)]
    # with two examples per category (uids 1, 3 and 5, 6) only questions 0 and 2 can be served: the others leave at the first step
    out2 = tmp_path / "c2.json"
    assert (
        run(
            capsys,
            "count",
            "--model",
            "pythia",
            "--format",
            "float32",
            "--sample",
            "100",
            "--examples",
            "2",
            "--out",
            str(out2),
        )[0]
        == 0
    )
    assert read(out2)["question_funnel"][0][:2] == ["no_examples", 4]
    assert all(not kw.get("allow_test", False) for kw in offline.load_questions)
    assert not [text for text in offline.prompts if any(m in text for m in TEST_SPLIT_MARKERS)]


def kept_file(path, **overrides):
    """A shard result as `count --filter-only` writes it, as far as `pair` reads it."""
    result = {
        "model": "tiny",
        "revision": "none",
        "number_format": "float32",
        "seed": 0,
        "examples": 2,
        "sample": 6,
        "example_uids": {NOVEL: [0, 1]},
        "questions_sha256": "abc",
        "shard": "0/2",
        "sample_size": 3,
        "kept_uids": [1],
        "question_funnel": [["fact_in_prompt", 0, []], ["position", 0, []]],
    }
    result.update(overrides)
    Path(path).write_text(json.dumps(result))
    return str(path)


def pair_argv(out, *inputs):
    return ("pair", "--model", "pythia", "--format", "float32", "--out", str(out), *inputs)


def test_pair_merges_shards_and_reports_survivors(novel, monkeypatch, tiny_lm, tmp_path, capsys):
    install_known(monkeypatch, tiny_lm, novel.questions, {0, 1, 2})  # question 3 is lost at the first filter
    files = []
    for i in range(2):
        files.append(str(tmp_path / f"shard{i}.json"))
        argv = (
            "count",
            "--model",
            "pythia",
            "--format",
            "float32",
            "--sample",
            "4",
            "--filter-only",
            "--shard",
            f"{i}/2",
        )
        assert run(capsys, *argv, "--out", files[i])[0] == 0
    shards = [read(f) for f in files]
    assert sorted(uid for r in shards for uid in r["kept_uids"]) == [0, 1, 2]
    novel.load_questions.clear()
    novel.load.clear()
    out = tmp_path / "merged" / "pairs.json"
    code, printed, _ = run(capsys, *pair_argv(out, *files))
    assert code == 0 and json.loads(printed) == read(out)
    result = read(out)
    # pairs are made on the union of the shards' kept questions, exactly as the one-process run makes them
    expected = make_pairs([q for q in novel.questions if q.uid in {0, 1, 2}], seed=0)
    expected = [[a.uid, b.uid] for a, b in expected]
    assert result["pair_uids"] == expected and len(expected) == 1
    assert {uid for pair in expected for uid in pair} <= set(shards[0]["kept_uids"]) | set(shards[1]["kept_uids"])
    assert result["survivors"] == 2 and result["survival_rate"] == 2 / 4
    assert result["survivors_by_split"] == {"train": 2}
    assert result["sample_size"] == 4 and result["kept"] == 3
    one_process = count(tiny_lm, novel.questions, PhaseLog(tmp_path / "x.jsonl"))
    assert result["survivors"] == one_process["survivors"]
    assert result["pair_funnel"] == json.loads(json.dumps(one_process["pair_funnel"]))
    assert result["pair_funnel_text"] == one_process["pair_funnel_text"]
    # the question funnel adds the removals of the shards, step by step, and drops the example prompts
    assert [step[0] for step in result["question_funnel"]] == QUESTION_STEPS
    assert result["question_funnel"] == [[name, removed] for name, removed, _ in one_process["question_funnel"]]
    assert {step[0]: step[1] for step in result["question_funnel"]}["two_step_wrong"] == 1
    for key in ("model", "revision", "number_format", "seed", "examples", "questions_sha256"):
        assert result[key] == shards[0][key]
    assert result["inputs"] == files
    assert isinstance(result["code_version"], str) and set(result["library_versions"]) == {
        "python",
        "torch",
        "transformers",
    }
    assert phases_of(tmp_path / "merged" / "pairs.json.phases.jsonl") == ["download", "load", "pair"]
    assert novel.load == [("pythia", "float32")] and all(not kw.get("allow_test", False) for kw in novel.load_questions)
    assert set(result) == {
        "model", "revision", "number_format", "seed", "examples", "questions_sha256", "sample", "example_uids", "clean_names",
        "sample_size", "kept", "question_funnel",
        "pair_funnel", "pair_funnel_text", "survivors", "survival_rate", "survivors_by_split", "pair_uids", "inputs",
        "code_version", "library_versions", "device", "gpu", "gpu_peak_mb",
    }  # fmt: skip


def test_pair_makes_pairs_across_shards(novel, tmp_path, capsys):
    # one question per shard file: a pair can only come from putting the shards together
    first, second = (
        kept_file(tmp_path / "a.json", kept_uids=[0], shard="0/2"),
        kept_file(tmp_path / "b.json", kept_uids=[1], shard="1/2"),
    )
    out = tmp_path / "pairs.json"
    assert run(capsys, *pair_argv(out, first, second))[0] == 0
    result = read(out)
    expected = [[a.uid, b.uid] for a, b in make_pairs([q for q in novel.questions if q.uid in (0, 1)], seed=0)]
    assert expected and result["pair_uids"] == expected
    assert result["survivors"] == 2 and result["kept"] == 2
    assert result["sample_size"] == 6  # 3 + 3, as the files say


def test_pair_uses_the_seed_the_shards_were_run_with(novel, tmp_path, capsys):
    # a seed whose pairing of the four questions differs from the pairing of seed 0
    seed = next(n for n in range(1, 50) if make_pairs(novel.questions, seed=n) != make_pairs(novel.questions, seed=0))
    files = [
        kept_file(tmp_path / "a.json", kept_uids=[0, 1], shard="0/2", seed=seed),
        kept_file(tmp_path / "b.json", kept_uids=[2, 3], shard="1/2", seed=seed),
    ]
    out = tmp_path / "p.json"
    assert run(capsys, *pair_argv(out, *files))[0] == 0
    expected = [[a.uid, b.uid] for a, b in make_pairs(novel.questions, seed=seed)]
    other = [[a.uid, b.uid] for a, b in make_pairs(novel.questions, seed=0)]
    assert expected != other and read(out)["pair_uids"] == expected and read(out)["seed"] == seed


def test_count_refuses_a_shard_outside_its_range(tiny_lm, monkeypatch, tmp_path):
    install_table(monkeypatch, tiny_lm, {})
    for shard in ((2, 2), (0, 0), (-1, 2)):
        with pytest.raises(ValueError, match="shard"):
            count(tiny_lm, novel_questions(), PhaseLog(tmp_path / "p.jsonl"), shard=shard, filter_only=True)


@pytest.mark.parametrize("field", ["model", "revision", "number_format", "seed", "examples", "questions_sha256"])
def test_pair_refuses_mismatched_inputs(offline, tmp_path, capsys, field):
    other = {
        "model": "other",
        "revision": "x",
        "number_format": "bfloat16",
        "seed": 1,
        "examples": 3,
        "questions_sha256": "def",
    }[field]
    first = kept_file(tmp_path / "a.json", shard="0/2")
    second = kept_file(tmp_path / "b.json", shard="1/2", **{field: other})
    out = tmp_path / "p.json"
    code, printed, err = run(capsys, *pair_argv(out, first, second))
    assert code == 1 and f"differ in {field}" in err and printed == ""
    assert not out.exists() and offline.fetch == [] and offline.load == []


@pytest.mark.parametrize(
    ("field", "other"), [("model", "other-model"), ("revision", "other-revision"), ("number_format", "bfloat16")]
)
def test_pair_refuses_inputs_counted_with_another_model_or_format(novel, tmp_path, capsys, field, other):
    # the inputs agree with each other, but not with the model --model and --format load (the tiny model here)
    files = [
        kept_file(tmp_path / "a.json", kept_uids=[0], shard="0/2", **{field: other}),
        kept_file(tmp_path / "b.json", kept_uids=[1], shard="1/2", **{field: other}),
    ]
    out = tmp_path / "p.json"
    code, printed, err = run(capsys, *pair_argv(out, *files))
    assert code == 1 and printed == "" and not out.exists()
    loaded = {"model": "tiny", "revision": "none", "number_format": "float32"}[field]  # what tiny_lm is labelled
    assert "failed in phase load" in err and f"load {field} {loaded}, but" in err
    assert f"counted with {field} {other}" in err
    assert phases_of(tmp_path / "p.json.phases.jsonl") == ["download", "load"]


def test_pair_refuses_a_repeated_shard(offline, tmp_path, capsys):
    out = tmp_path / "p.json"
    twice = [kept_file(tmp_path / "a.json", shard="0/2"), kept_file(tmp_path / "b.json", shard="0/2", kept_uids=[3])]
    code, _, err = run(capsys, *pair_argv(out, *twice))
    assert code == 1 and "shard" in err and "0/2" in err
    assert not out.exists() and offline.fetch == [] and offline.load == []
    # the same file twice is a repeated shard too
    code, _, err = run(capsys, *pair_argv(out, twice[0], twice[0]))
    assert code == 1 and "shard" in err
    # two results of unsharded runs are repeats of each other
    unsharded = [kept_file(tmp_path / "c.json", shard=None), kept_file(tmp_path / "d.json", shard=None)]
    assert run(capsys, *pair_argv(out, *unsharded))[0] == 1
    assert not out.exists() and offline.load == []


def test_pair_refuses_an_unreadable_or_incomplete_input(offline, tmp_path, capsys):
    out = tmp_path / "p.json"
    missing = tmp_path / "missing.json"
    assert run(capsys, *pair_argv(out, str(missing)))[0] == 1
    broken = tmp_path / "broken.json"
    broken.write_text("{not json")
    assert run(capsys, *pair_argv(out, str(broken)))[0] == 1
    no_uids = kept_file(tmp_path / "n.json")
    data = read(no_uids)
    del data["kept_uids"]
    Path(no_uids).write_text(json.dumps(data))
    code, _, err = run(capsys, *pair_argv(out, no_uids))
    assert code == 1 and "kept_uids" in err
    assert not out.exists() and offline.fetch == []


def test_pair_refuses_an_incomplete_shard_set(offline, tmp_path, capsys):
    out = tmp_path / "p.json"
    gap = [kept_file(tmp_path / "a.json", shard="0/3"), kept_file(tmp_path / "b.json", shard="2/3")]
    code, printed, err = run(capsys, *pair_argv(out, *gap))
    assert code == 1 and printed == "" and "1/3" in err and "missing" in err
    # the last shard missing, and a shard alone
    code, _, err = run(
        capsys,
        *pair_argv(out, kept_file(tmp_path / "c.json", shard="0/3"), kept_file(tmp_path / "d.json", shard="1/3")),
    )
    assert code == 1 and "2/3" in err
    code, _, err = run(capsys, *pair_argv(out, kept_file(tmp_path / "e.json", shard="1/2")))
    assert code == 1 and "0/2" in err
    # an input made without --shard is accepted only alone
    unsharded = kept_file(tmp_path / "u.json", shard=None)
    code, _, err = run(capsys, *pair_argv(out, unsharded, kept_file(tmp_path / "f.json", shard="0/2")))
    assert code == 1 and "--shard" in err
    assert not out.exists() and offline.fetch == [] and offline.load == []


def test_pair_refuses_mixed_shard_counts(offline, tmp_path, capsys):
    out = tmp_path / "p.json"
    code, printed, err = run(
        capsys,
        *pair_argv(out, kept_file(tmp_path / "a.json", shard="0/2"), kept_file(tmp_path / "b.json", shard="1/3")),
    )
    assert code == 1 and printed == "" and "0/2" in err and "1/3" in err and "shard count" in err
    assert not out.exists() and offline.fetch == [] and offline.load == []


def test_pair_accepts_a_complete_shard_set_in_any_order_and_an_unsharded_input_alone(novel, tmp_path, capsys):
    files = [kept_file(tmp_path / f"{i}.json", shard=f"{i}/3", kept_uids=[i]) for i in (2, 0, 1)]
    assert run(capsys, *pair_argv(tmp_path / "all.json", *files))[0] == 0
    assert read(tmp_path / "all.json")["kept"] == 3
    alone = kept_file(tmp_path / "u.json", shard=None, kept_uids=[0, 1], sample_size=4)
    assert run(capsys, *pair_argv(tmp_path / "alone.json", alone))[0] == 0
    assert read(tmp_path / "alone.json")["kept"] == 2


def test_pair_refuses_different_samples_or_example_sets(offline, tmp_path, capsys):
    out = tmp_path / "p.json"
    for field, other in (
        ("sample", 7),
        ("sample", None),
        ("example_uids", {NOVEL: [0, 2]}),
        ("example_uids", {}),
        ("example_uids", {SPOUSE: [0, 1]}),
    ):
        first = kept_file(tmp_path / "a.json", shard="0/2")
        second = kept_file(tmp_path / "b.json", shard="1/2", **{field: other})
        code, printed, err = run(capsys, *pair_argv(out, first, second))
        assert code == 1 and f"differ in {field}" in err and printed == "", (field, other)
        assert not out.exists() and offline.fetch == [] and offline.load == []
    # an input without the field is refused too
    data = read(kept_file(tmp_path / "c.json", shard="0/2"))
    del data["sample"]
    Path(tmp_path / "c.json").write_text(json.dumps(data))
    code, _, err = run(capsys, *pair_argv(out, str(tmp_path / "c.json"), kept_file(tmp_path / "d.json", shard="1/2")))
    assert code == 1 and "'sample'" in err


def test_pair_applies_clean_names_when_inputs_used_examples(novel, monkeypatch, tmp_path, capsys):
    asked = []
    real = stage0.filter_pairs
    monkeypatch.setattr(stage0, "filter_pairs", lambda lm, pairs, **kw: asked.append(kw) or real(lm, pairs, **kw))
    for examples, clean in ((2, True), (1, True), (0, False)):
        files = [
            kept_file(tmp_path / f"a{examples}.json", kept_uids=[0], shard="0/2", examples=examples),
            kept_file(tmp_path / f"b{examples}.json", kept_uids=[1], shard="1/2", examples=examples),
        ]
        out = tmp_path / f"p{examples}.json"
        assert run(capsys, *pair_argv(out, *files))[0] == 0
        assert read(out)["clean_names"] is clean and read(out)["examples"] == examples
    assert asked == [{"clean_names": True}, {"clean_names": True}, {"clean_names": False}]


def test_pair_result_carries_the_sample_and_the_example_uids_the_inputs_agree_on(novel, tmp_path, capsys):
    files = [
        kept_file(tmp_path / "a.json", kept_uids=[0], shard="0/2", sample=9, example_uids={NOVEL: [3, 1]}),
        kept_file(tmp_path / "b.json", kept_uids=[1], shard="1/2", sample=9, example_uids={NOVEL: [3, 1]}),
    ]
    out = tmp_path / "p.json"
    assert run(capsys, *pair_argv(out, *files))[0] == 0
    assert (read(out)["sample"], read(out)["example_uids"], read(out)["clean_names"]) == (9, {NOVEL: [3, 1]}, True)


def test_pair_never_loads_test_questions(offline, tmp_path, capsys):
    # uids 4 and 7 of the sample file are test questions: asking for one is an error, and they are never loaded
    out = tmp_path / "p.json"
    sneaky = kept_file(tmp_path / "t.json", kept_uids=[1, 4], shard="0/1")
    code, _, err = run(capsys, *pair_argv(out, sneaky))
    assert code == 1 and "[4]" in err and not out.exists()
    assert offline.load_questions and all(not kw.get("allow_test", False) for kw in offline.load_questions)
    assert not [p for p in offline.prompts if any(m in p for m in TEST_SPLIT_MARKERS)]
    # a valid request also loads only train and development questions
    offline.load_questions.clear()
    fine = kept_file(tmp_path / "f.json", kept_uids=[1, 3], shard="0/1")
    assert run(capsys, *pair_argv(out, fine))[0] == 0
    assert offline.load_questions and all(not kw.get("allow_test", False) for kw in offline.load_questions)


# --- check ------------------------------------------------------------------------------------


def test_cli_stage0_check_exit_code(monkeypatch, tmp_path, tiny_lm, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(stage0, "load_model", lambda key, fmt, device="auto": tiny_lm)
    monkeypatch.setattr(stage0, "self_check", lambda lm: ["ok: first", "ok: second"])
    assert cli.main(["stage0", "check"]) == 0
    assert capsys.readouterr().out.splitlines() == ["ok: first", "ok: second", "device: cpu"]

    def failing(lm):
        raise AssertionError("read out the last vector: it does not match the model's own prediction")

    monkeypatch.setattr(stage0, "self_check", failing)
    assert cli.main(["stage0", "check"]) == 1
    assert "read out the last vector" in capsys.readouterr().err


def test_check_passes_model_and_format_and_defaults_to_pythia_float32(monkeypatch, tmp_path, tiny_lm):
    monkeypatch.chdir(tmp_path)
    asked = []
    monkeypatch.setattr(stage0, "load_model", lambda key, fmt, device="auto": asked.append((key, fmt)) or tiny_lm)
    monkeypatch.setattr(stage0, "self_check", lambda lm: ["ok: x"])
    assert cli.main(["stage0", "check"]) == 0
    assert cli.main(["stage0", "check", "--model", "qwen", "--format", "bfloat16"]) == 0
    assert asked == [("pythia", "float32"), ("qwen", "bfloat16")]


def test_check_reports_an_unavailable_model(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)

    def unavailable(key, fmt, device="auto"):
        raise stage0.ModelUnavailable("pythia could not be loaded")

    monkeypatch.setattr(stage0, "load_model", unavailable)
    assert cli.main(["stage0", "check"]) == 1
    assert "pythia could not be loaded" in capsys.readouterr().err


# --- the model download -----------------------------------------------------------------------


def test_download_model_fetches_the_pinned_revision_into_the_model_cache(monkeypatch, tmp_path):
    monkeypatch.setenv("NEURALESE_CACHE", str(tmp_path))
    calls = []
    monkeypatch.setattr(stage0, "snapshot_download", lambda repo, **kw: calls.append((repo, kw)))
    stage0._download_model("qwen")
    model_id, revision = pins.MODELS["qwen"]
    assert calls == [(model_id, {"revision": revision, "cache_dir": tmp_path / "models", "ignore_patterns": ANY})]


# --- the device -------------------------------------------------------------------------------

CPU_REPORT = {"device": "cpu", "gpu": None, "gpu_peak_mb": None}


def test_device_option_defaults_to_auto_and_is_passed_to_load_model(novel, monkeypatch, tiny_lm, tmp_path, capsys):
    asked = []
    monkeypatch.setattr(stage0, "load_model", lambda key, fmt, device="unset": asked.append(device) or tiny_lm)
    files = [
        kept_file(tmp_path / "a.json", kept_uids=[0], shard="0/2"),
        kept_file(tmp_path / "b.json", kept_uids=[1], shard="1/2"),
    ]
    count_argv = ("count", "--model", "pythia", "--format", "float32", "--sample", "4")
    assert run(capsys, *count_argv, "--out", str(tmp_path / "c1.json"))[0] == 0
    assert run(capsys, *count_argv, "--device", "cpu", "--out", str(tmp_path / "c2.json"))[0] == 0
    assert run(capsys, *pair_argv(tmp_path / "p1.json", *files))[0] == 0
    assert run(capsys, *pair_argv(tmp_path / "p2.json", *files), "--device", "cuda")[0] == 0
    assert asked == ["auto", "cpu", "auto", "cuda"]


def test_device_option_is_passed_by_check_and_measure(offline, monkeypatch, tiny_lm, tmp_path, capsys):
    asked = []
    monkeypatch.setattr(stage0, "load_model", lambda key, fmt, device="unset": asked.append(device) or tiny_lm)
    monkeypatch.setattr(stage0, "self_check", lambda lm: ["ok: x"])
    measure_argv = ("measure", "--model", "pythia", "--format", "float32", "--prompts", "2")
    assert run(capsys, "check")[0] == 0
    assert run(capsys, "check", "--device", "cpu")[0] == 0
    assert run(capsys, *measure_argv, "--out", str(tmp_path / "m1.json"))[0] == 0
    assert run(capsys, *measure_argv, "--device", "cuda", "--out", str(tmp_path / "m2.json"))[0] == 0
    assert asked == ["auto", "cpu", "auto", "cuda"]
    assert measure("pythia", "float32", PROMPTS, PhaseLog(tmp_path / "p.jsonl"), device="cpu")["ok"] is True
    assert asked[-1] == "cpu"


def test_device_option_rejects_other_values(capsys):
    for action, extra in (
        ("check", []),
        ("measure", ["--model", "pythia", "--format", "float32", "--out", "x.json"]),
        ("count", ["--model", "pythia", "--format", "float32", "--out", "x.json", "--sample", "3"]),
        ("pair", ["--model", "pythia", "--format", "float32", "--out", "x.json", "a.json"]),
    ):
        with pytest.raises(SystemExit) as stopped:
            cli.main(["stage0", action, *extra, "--device", "tpu"])
        assert stopped.value.code == 2, action
    err = capsys.readouterr().err
    assert err.count("usage") == 4 and err.count("invalid choice: 'tpu'") == 4


def test_check_prints_the_device_last(offline, monkeypatch, capsys):
    monkeypatch.setattr(stage0, "self_check", lambda lm: ["ok: x"])
    assert run(capsys, "check") == (0, "ok: x\ndevice: cpu\n", "")


def test_results_carry_the_gpu_report(novel, tmp_path, capsys):
    measured, counted, paired = tmp_path / "m.json", tmp_path / "c.json", tmp_path / "p.json"
    assert (
        run(capsys, "measure", "--model", "pythia", "--format", "float32", "--prompts", "2", "--out", str(measured))[0]
        == 0
    )
    assert (
        run(capsys, "count", "--model", "pythia", "--format", "float32", "--sample", "4", "--out", str(counted))[0] == 0
    )
    files = [
        kept_file(tmp_path / "a.json", kept_uids=[0], shard="0/2"),
        kept_file(tmp_path / "b.json", kept_uids=[1], shard="1/2"),
    ]
    assert run(capsys, *pair_argv(paired, *files))[0] == 0
    for path in (measured, counted, paired):
        result = read(path)
        assert {key: result[key] for key in CPU_REPORT} == CPU_REPORT, path


def test_measure_result_carries_the_gpu_report_even_when_a_phase_fails(tiny_lm, monkeypatch, tmp_path):
    on_gpu = dataclasses.replace(tiny_lm, device="cuda")
    monkeypatch.setattr(stage0, "load_model", lambda key, fmt, device="auto": on_gpu)
    monkeypatch.setattr(stage0, "gpu_report", lambda lm: {"device": lm.device, "gpu": "Fake GPU", "gpu_peak_mb": 1.5})

    def boom(*args, **kwargs):
        raise RuntimeError("run broke")

    monkeypatch.setattr(stage0, "top_next_tokens", boom)
    result = measure("pythia", "float32", PROMPTS, PhaseLog(tmp_path / "p.jsonl"))
    assert result["ok"] is False and result["failed_phase"] == "run"
    assert (result["device"], result["gpu"], result["gpu_peak_mb"]) == ("cuda", "Fake GPU", 1.5)


def test_measure_result_without_a_loaded_model_has_empty_gpu_values(monkeypatch, tmp_path):
    def unavailable(key, fmt, device="auto"):
        raise stage0.ModelUnavailable("no network")

    monkeypatch.setattr(stage0, "load_model", unavailable)
    result = measure("qwen", "float32", PROMPTS, PhaseLog(tmp_path / "p.jsonl"))
    assert (result["device"], result["gpu"], result["gpu_peak_mb"]) == (None, None, None)


# --- what a count records so that it never has to be run again --------------------------------


def question_ids_by_relation(questions):
    'Relations and holdout flags chosen so that sorting and the holdout restriction show: 0 and 1 "zeta", 2 and 3 "alpha"; 0 and 2 holdout.'
    return [
        dataclasses.replace(q, relation="zeta" if q.uid < 2 else "alpha", detector_holdout=q.uid in (0, 2))
        for q in questions
    ]


def test_count_records_predictions_pairs_and_breakdowns(tiny_lm, monkeypatch, tmp_path):
    questions = question_ids_by_relation(novel_questions())
    category = questions[0].category
    install_known(monkeypatch, tiny_lm, questions, {0, 1, 2, 3})
    result = count(tiny_lm, questions, PhaseLog(tmp_path / "p.jsonl"))
    # every prompt that ran, under the uid as a string, as [token id, token text]
    assert sorted(result["predictions"]) == ["0", "1", "2", "3"]
    for uid, _q in enumerate(questions):
        assert result["predictions"][str(uid)] == {
            "two_step": [token_of(tiny_lm, ANSWERS[uid]), ANSWERS[uid]],
            "step1": [token_of(tiny_lm, FACTS[uid]), FACTS[uid]],
            "step2": [token_of(tiny_lm, ANSWERS[uid]), ANSWERS[uid]],
        }
    # the surviving pairs, in pair order
    assert result["pair_uids"] == [[a.uid, b.uid] for a, b in make_pairs(questions, seed=0)]
    assert len(result["pair_uids"]) == 2 and sorted(u for pair in result["pair_uids"] for u in pair) == [0, 1, 2, 3]
    assert result["survivors_by_category"] == {category: 4}
    assert result["survivors_by_relation"] == {"alpha": 2, "zeta": 2} and list(result["survivors_by_relation"]) == [
        "alpha",
        "zeta",
    ]
    assert result["survivors_detector_holdout_by_relation"] == {"alpha": 1, "zeta": 1}
    assert result["kept_by_category"] == {category: 4}
    json.dumps(result)


def test_count_breakdowns_cover_survivors_and_kept_separately(tiny_lm, monkeypatch, tmp_path):
    # three questions pass the question filters, one pair survives: kept counts three, the survivors two
    questions = question_ids_by_relation(novel_questions())
    install_known(monkeypatch, tiny_lm, questions, {0, 1, 2})
    result = count(tiny_lm, questions, PhaseLog(tmp_path / "p.jsonl"))
    assert result["kept_by_category"] == {questions[0].category: 3} and result["survivors"] == 2
    assert sum(result["survivors_by_relation"].values()) == 2 and sum(result["survivors_by_category"].values()) == 2
    assert len(result["pair_uids"]) == 1
    # the fourth question failed at the first prompt: it has that prediction only, and it is not the answer
    assert list(result["predictions"]["3"]) == ["two_step"]
    # nothing survives: empty mappings and lists, not null
    install_known(monkeypatch, tiny_lm, questions, set())
    empty = count(tiny_lm, questions, PhaseLog(tmp_path / "q.jsonl"))
    assert empty["pair_uids"] == [] and empty["survivors_by_category"] == {} and empty["survivors_by_relation"] == {}
    assert empty["survivors_detector_holdout_by_relation"] == {} and empty["kept_by_category"] == {}
    assert sorted(empty["predictions"]) == ["0", "1", "2", "3"]


def test_count_records_predictions_with_examples_too(tiny_lm, monkeypatch, tmp_path):
    questions = novel_questions()
    q0 = questions[0]
    prefix_two = f"{q0.prompt} cat.\n"
    table = {prefix_two + q.prompt: token_of(tiny_lm, ANSWERS[q.uid]) for q in questions[1:]}
    install_table(monkeypatch, tiny_lm, table)
    result = count(tiny_lm, questions, PhaseLog(tmp_path / "p.jsonl"), examples=1, pool=questions)
    # question 0 is the example and has no entry, so no prompt of it ran; the others ran at least the first
    assert sorted(result["predictions"]) == ["1", "2", "3"]
    assert result["predictions"]["1"]["two_step"] == [token_of(tiny_lm, ANSWERS[1]), ANSWERS[1]]


def test_final_test_result_keeps_predictions_and_breakdowns(novel, tmp_path, capsys):
    out = tmp_path / "final.json"
    assert run(capsys, "count", "--model", "pythia", "--format", "float32", "--final-test", "--out", str(out))[0] == 0
    result = read(out)
    category = novel.questions[0].category
    assert "survivors_by_split" not in result  # the one key the final test still leaves out
    assert sorted(result["predictions"]) == ["0", "1", "2", "3"]
    assert len(result["pair_uids"]) == 2
    assert result["survivors_by_category"] == {category: 4} and result["kept_by_category"] == {category: 4}
    assert sum(result["survivors_by_relation"].values()) == 4
    assert set(result["survivors_detector_holdout_by_relation"]) <= set(result["survivors_by_relation"])


def test_filter_only_has_null_pair_breakdowns(novel, tmp_path, capsys):
    out = tmp_path / "f.json"
    assert (
        run(
            capsys,
            "count",
            "--model",
            "pythia",
            "--format",
            "float32",
            "--sample",
            "4",
            "--filter-only",
            "--out",
            str(out),
        )[0]
        == 0
    )
    result = read(out)
    for key in (
        "pair_uids",
        "survivors_by_category",
        "survivors_by_relation",
        "survivors_detector_holdout_by_relation",
    ):
        assert key in result and result[key] is None
    # what the question filters saw is still recorded
    assert sorted(result["predictions"]) == ["0", "1", "2", "3"]
    assert result["kept_by_category"] == {novel.questions[0].category: 4}


def test_final_test_with_examples_records_predictions_and_breakdowns(novel, monkeypatch, tiny_lm, tmp_path, capsys):
    # the planned command: the final test with worked examples; uid 0 is the one example, the other three are known given it
    questions = novel.questions
    q0 = questions[0]
    prefix = types.SimpleNamespace(
        two_step=f"{q0.prompt} cat.\n", step1=f"{q0.step1_prompt} France.\n", step2=f"{q0.step2_prompt} cat.\n"
    )
    table = {}
    for q in questions[1:]:
        table[prefix.two_step + q.prompt] = table[prefix.step2 + q.step2_prompt] = token_of(tiny_lm, ANSWERS[q.uid])
        table[prefix.step1 + q.step1_prompt] = token_of(tiny_lm, FACTS[q.uid])
    install_table(monkeypatch, tiny_lm, table)
    out = tmp_path / "final.json"
    code, printed, _ = run(
        capsys,
        "count",
        "--model",
        "pythia",
        "--format",
        "float32",
        "--final-test",
        "--examples",
        "1",
        "--out",
        str(out),
    )
    assert code == 0
    result = read(out)  # what was written to disk, which is what a re-check reads
    assert json.loads(printed) == result
    assert "survivors_by_split" not in result and result["clean_names"] is True
    category = q0.category
    assert sorted(result["predictions"]) == ["1", "2", "3"]
    for uid in (1, 2, 3):
        assert result["predictions"][str(uid)] == {
            "two_step": [token_of(tiny_lm, ANSWERS[uid]), ANSWERS[uid]],
            "step1": [token_of(tiny_lm, FACTS[uid]), FACTS[uid]],
            "step2": [token_of(tiny_lm, ANSWERS[uid]), ANSWERS[uid]],
        }
    assert result["kept_by_category"] == {category: 3}
    assert len(result["pair_uids"]) == 1 and set(result["pair_uids"][0]) <= {1, 2, 3}
    assert result["survivors"] == 2
    assert result["survivors_by_category"] == {category: 2}
    assert sum(result["survivors_by_relation"].values()) == 2
    assert set(result["survivors_detector_holdout_by_relation"]) <= set(result["survivors_by_relation"])


def test_count_keys_are_the_same_with_and_without_pairing(tiny_lm, monkeypatch, tmp_path):
    questions = novel_questions()
    install_known(monkeypatch, tiny_lm, questions, {0, 1, 2, 3})
    paired = count(tiny_lm, questions, PhaseLog(tmp_path / "a.jsonl"))
    filtered = count(tiny_lm, questions, PhaseLog(tmp_path / "b.jsonl"), filter_only=True)
    assert set(paired) == set(filtered)
    assert paired["pairs"] == len(paired["pair_uids"]) and filtered["survivors_by_split"] is None


def test_emit_leaves_the_old_file_when_the_replace_fails(tmp_path, monkeypatch):
    out = tmp_path / "r.json"
    out.write_text("old")

    def failing(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(stage0.os, "replace", failing)
    with pytest.raises(OSError):
        stage0._emit({"a": 1}, out)
    assert out.read_text() == "old" and not list(tmp_path.glob("*.part"))


def test_emit_exclusive_keeps_the_result_when_the_link_fails(tmp_path, monkeypatch, capsys):
    out = tmp_path / "r.json"

    def failing(*args, **kwargs):
        raise PermissionError(errno.EPERM, "hard links not supported")

    monkeypatch.setattr(stage0.os, "link", failing)
    with pytest.raises(stage0.ResultKeptError) as raised:
        stage0._emit({"a": 1}, out, exclusive=True)
    assert not out.exists() and capsys.readouterr().out == ""
    (kept,) = tmp_path.glob(out.name + ".*.part")
    assert raised.value.filename == str(kept) and raised.value.errno == errno.EPERM
    assert json.loads(kept.read_text()) == {"a": 1}


@pytest.mark.parametrize("failing_call", ["link", "mkstemp"])
def test_count_final_test_prints_the_result_it_cannot_write(offline, tmp_path, capsys, monkeypatch, failing_call):
    out = tmp_path / "final.json"

    def failing(*args, **kwargs):
        raise OSError(errno.EIO, "write failed")

    if failing_call == "link":
        monkeypatch.setattr(stage0.os, "link", failing)
    else:
        monkeypatch.setattr(stage0.tempfile, "mkstemp", failing)
    argv = ("count", "--model", "pythia", "--format", "float32", "--final-test", "--out", str(out))
    code, printed, err = run(capsys, *argv)
    assert code == 1 and not out.exists()
    assert (tmp_path / "cache" / "final-test-pythia.started").exists()  # the marker is spent
    result = json.loads(printed)
    assert result["survivors"] >= 0 and "survivors_by_split" not in result
    assert f"could not be written to {out}" in err and "printed below" in err
    kept = list(tmp_path.glob(out.name + ".*.part"))
    if failing_call == "link":
        assert len(kept) == 1 and json.loads(kept[0].read_text()) == result and str(kept[0]) in err
    else:
        assert kept == [] and "kept in" not in err


def test_emit_exclusive_succeeds_when_only_the_cleanup_fails(tmp_path, monkeypatch, capsys):
    out = tmp_path / "r.json"
    real_unlink = Path.unlink

    def unlink(self, *args, **kwargs):
        if self.name.endswith(".part"):
            raise PermissionError(errno.EACCES, "locked by a scanner")
        return real_unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", unlink)
    stage0._emit({"a": 1}, out, exclusive=True)  # out holds the result: a stray temporary file is no failure
    assert json.loads(out.read_text()) == {"a": 1} and json.loads(capsys.readouterr().out) == {"a": 1}


def _stdout_breaks_on_json(monkeypatch):
    """Make printing a JSON document to stdout raise BrokenPipeError, as a closed pipe does."""
    real_print = builtins.print

    def print_(*args, **kwargs):
        if kwargs.get("file") is None and args and str(args[0]).startswith("{"):
            raise BrokenPipeError(errno.EPIPE, "broken pipe")
        return real_print(*args, **kwargs)

    monkeypatch.setattr(builtins, "print", print_)


def test_count_final_test_with_a_broken_stdout_after_the_write_is_not_a_failed_write(
    offline, tmp_path, capsys, monkeypatch
):
    out = tmp_path / "final.json"
    _stdout_breaks_on_json(monkeypatch)
    with pytest.raises(BrokenPipeError) as raised:
        run(capsys, "count", "--model", "pythia", "--format", "float32", "--final-test", "--out", str(out))
    assert raised.value.__context__ is None  # raised by the one print, not inside a write-failure handler
    assert "could not be written" not in capsys.readouterr().err
    assert json.loads(out.read_text())["survivors"] >= 0 and not list(tmp_path.glob("*.part"))


def test_count_final_test_names_the_kept_copy_even_when_stdout_is_broken(offline, tmp_path, capsys, monkeypatch):
    out = tmp_path / "final.json"

    def failing(*args, **kwargs):
        raise OSError(errno.EIO, "write failed")

    monkeypatch.setattr(stage0.os, "link", failing)
    _stdout_breaks_on_json(monkeypatch)
    with pytest.raises(BrokenPipeError):
        run(capsys, "count", "--model", "pythia", "--format", "float32", "--final-test", "--out", str(out))
    (kept,) = tmp_path.glob(out.name + ".*.part")
    assert f"kept in {kept}" in capsys.readouterr().err and not out.exists()


def test_count_final_test_prints_the_result_it_cannot_write_even_when_stderr_is_broken(
    offline, tmp_path, capsys, monkeypatch
):
    out = tmp_path / "final.json"

    def failing(*args, **kwargs):
        raise OSError(errno.EIO, "write failed")

    monkeypatch.setattr(stage0.tempfile, "mkstemp", failing)
    real_print = builtins.print

    def print_(*args, **kwargs):
        if kwargs.get("file") is sys.stderr:
            raise BrokenPipeError(errno.EPIPE, "broken pipe")
        return real_print(*args, **kwargs)

    monkeypatch.setattr(builtins, "print", print_)
    code, printed, _ = run(
        capsys, "count", "--model", "pythia", "--format", "float32", "--final-test", "--out", str(out)
    )
    assert code == 1 and json.loads(printed)["survivors"] >= 0 and not out.exists()


def test_emit_exclusive_removes_the_temporary_file_when_the_fsync_fails(tmp_path, monkeypatch, capsys):
    out = tmp_path / "r.json"

    def failing(descriptor):
        raise OSError(errno.ENOSPC, "no space left")

    monkeypatch.setattr(stage0.os, "fsync", failing)
    with pytest.raises(OSError, match="no space left") as raised:
        stage0._emit({"a": 1}, out, exclusive=True)
    # nothing complete was written, so nothing is kept: no ResultKeptError, no out, no temporary file
    assert not isinstance(raised.value, stage0.ResultKeptError)
    assert not out.exists() and not list(tmp_path.glob("*.part")) and capsys.readouterr().out == ""


def test_emit_exclusive_flushes_the_result_to_disk_before_linking(tmp_path, monkeypatch):
    out, calls = tmp_path / "r.json", []
    real_fsync, real_link = os.fsync, os.link

    def fsync(descriptor):
        calls.append(("fsync", os.fstat(descriptor).st_size))
        return real_fsync(descriptor)

    def link(source, target):
        calls.append(("link", Path(source).stat().st_size))
        return real_link(source, target)

    monkeypatch.setattr(stage0.os, "fsync", fsync)
    monkeypatch.setattr(stage0.os, "link", link)
    stage0._emit({"a": 1}, out, exclusive=True)
    size = out.stat().st_size
    assert calls == [("fsync", size), ("link", size)]  # the whole text is on disk before out names it


def test_count_without_final_test_raises_a_failed_write(offline, tmp_path, capsys, monkeypatch):
    out = tmp_path / "c.json"

    def failing(*args, **kwargs):
        raise OSError(errno.EIO, "write failed")

    monkeypatch.setattr(stage0.os, "replace", failing)
    with pytest.raises(OSError, match="write failed"):
        run(capsys, "count", "--model", "pythia", "--format", "float32", "--sample", "2", "--out", str(out))
    # only a final test, whose marker is spent, falls back to printing the result
    captured = capsys.readouterr()
    assert captured.out == "" and "could not be written" not in captured.err and not out.exists()


def test_cut_final_test_records_its_sample(offline, tmp_path, capsys):
    base = ("count", "--model", "pythia", "--format", "float32", "--final-test", "--out")
    cut, whole = tmp_path / "cut.json", tmp_path / "whole.json"
    assert run(capsys, *base, str(cut), "--sample", "1")[0] == 0
    assert read(cut)["sample"] == 1
    (tmp_path / "cache" / "final-test-pythia.started").unlink()  # one final test per model and machine; start afresh
    assert run(capsys, *base, str(whole))[0] == 0
    assert read(whole)["sample"] is None


# --- what the pair command drops, and how it counts -------------------------------------------


def test_pair_command_leaves_out_pairs_the_pair_filters_drop(novel, monkeypatch, tmp_path, capsys):
    pairs = make_pairs(novel.questions, seed=0)
    assert len(pairs) == 2
    (first, second), (kept_first, kept_second) = pairs
    # the second question of the first pair gets a fact that starts with its partner's fact, so same_fact_token drops the pair
    edited = [dataclasses.replace(q, fact=f"{first.fact} on") if q.uid == second.uid else q for q in novel.questions]
    assert [[a.uid, b.uid] for a, b in make_pairs(edited, seed=0)] == [
        [a.uid, b.uid] for a, b in pairs
    ]  # the fact does not change the pairing
    monkeypatch.setattr(stage0, "load_questions", lambda path, **kw: list(edited))
    files = [
        kept_file(tmp_path / "a.json", kept_uids=[0, 1], shard="0/2"),
        kept_file(tmp_path / "b.json", kept_uids=[2, 3], shard="1/2"),
    ]
    out = tmp_path / "pairs.json"
    assert run(capsys, *pair_argv(out, *files))[0] == 0
    result = read(out)
    assert result["pair_uids"] == [[kept_first.uid, kept_second.uid]]
    assert [first.uid, second.uid] not in result["pair_uids"]
    assert result["survivors"] == 2 * len(result["pair_uids"]) == 2
    assert {name: removed for name, removed, _ in result["pair_funnel"]} == {
        "common_first_word": 0,
        "same_fact_token": 1,
        "same_answer_token": 0,
    }


def test_survivors_by_split_counts_each_split_in_sorted_order():
    q = novel_questions()
    train_pair = (dataclasses.replace(q[0], split="train"), dataclasses.replace(q[1], split="train"))
    development_pair = (dataclasses.replace(q[2], split="development"), dataclasses.replace(q[3], split="development"))
    result = stage0._survivors_by_split([train_pair, development_pair])  # the first pair is from train
    assert result == {"development": 2, "train": 2}
    assert list(result) == ["development", "train"]


# --- debt: the stage0-named gaps (final-test race, different funnels, empty samples, timing figures) -----


def test_final_test_refuses_to_overwrite_an_out_that_appears_while_it_runs(
    offline, sample_csv, monkeypatch, tmp_path, capsys
):
    out = tmp_path / "final.json"
    real_count = stage0.count

    def count_while_another_run_writes_out(*args, **kwargs):
        result = real_count(*args, **kwargs)
        out.write_text("written by someone else")  # out did not exist when the run started
        return result

    monkeypatch.setattr(stage0, "count", count_while_another_run_writes_out)
    code, printed, err = run(
        capsys, "count", "--model", "pythia", "--format", "float32", "--final-test", "--out", str(out)
    )
    assert code == 1 and printed == ""
    assert out.read_text() == "written by someone else"  # the final test did not replace it
    (kept,) = tmp_path.glob("final.json.*.part")  # the only copy of the result stays beside out
    assert err == f"stage0 count: {out} appeared while the final test ran; the result is in {kept}\n"
    saved = json.loads(kept.read_text())
    assert saved["sample_size"] == 2  # uids 4 and 7, the whole test split
    assert "survivors_by_split" not in saved
    assert saved["questions_sha256"] == hashlib.sha256(Path(sample_csv).read_bytes()).hexdigest()


FIRST_STEPS = [["fact_in_prompt", 0, []], ["position", 0, []]]


@pytest.mark.parametrize(
    ("first", "second"),
    [
        (FIRST_STEPS, [["fact_in_prompt", 0, []], ["other_step", 0, []]]),  # a step has another name
        (FIRST_STEPS, [["position", 0, []], ["fact_in_prompt", 0, []]]),  # the same steps in another order
        (FIRST_STEPS, [["fact_in_prompt", 0, []]]),  # the second has a step fewer
        ([["fact_in_prompt", 0, []]], FIRST_STEPS),  # the first has a step fewer
    ],
)
def test_pair_refuses_inputs_that_ran_different_question_filter_steps(offline, tmp_path, capsys, first, second):
    out = tmp_path / "p.json"
    files = [
        kept_file(tmp_path / "a.json", shard="0/2", question_funnel=first),
        kept_file(tmp_path / "b.json", shard="1/2", question_funnel=second),
    ]
    code, printed, err = run(capsys, *pair_argv(out, *files))
    assert code == 1 and printed == ""
    assert err == "stage0 pair: the inputs ran different question filter steps\n"
    assert not out.exists() and offline.fetch == [] and offline.load == []


def test_pair_adds_the_removals_of_inputs_that_ran_the_same_steps(novel, tmp_path, capsys):
    # the same two steps in both inputs: the step names agree, so the removal counts are added step by step
    files = [
        kept_file(
            tmp_path / "a.json",
            shard="0/2",
            kept_uids=[0],
            question_funnel=[["fact_in_prompt", 1, []], ["position", 2, []]],
        ),
        kept_file(
            tmp_path / "b.json",
            shard="1/2",
            kept_uids=[1],
            question_funnel=[["fact_in_prompt", 3, []], ["position", 4, []]],
        ),
    ]
    assert run(capsys, *pair_argv(tmp_path / "p.json", *files))[0] == 0
    assert read(tmp_path / "p.json")["question_funnel"] == [["fact_in_prompt", 4], ["position", 6]]


def test_count_of_no_questions_has_survival_rate_zero(tiny_lm, monkeypatch, tmp_path):
    install_known(monkeypatch, tiny_lm, novel_questions(), set())
    result = count(tiny_lm, [], PhaseLog(tmp_path / "p.jsonl"))
    assert result["sample_size"] == 0 and result["pairs"] == 0 and result["survivors"] == 0
    assert result["survival_rate"] == 0.0
    assert result["survivors_by_split"] == {} and result["pair_uids"] == []


def test_pair_of_empty_samples_has_survival_rate_zero(novel, tmp_path, capsys):
    only = kept_file(tmp_path / "a.json", shard=None, sample_size=0, kept_uids=[])
    out = tmp_path / "p.json"
    assert run(capsys, *pair_argv(out, only))[0] == 0
    result = read(out)
    assert result["sample_size"] == 0 and result["kept"] == 0 and result["survivors"] == 0
    assert result["survival_rate"] == 0.0
    assert result["survivors_by_split"] == {} and result["pair_uids"] == []


def test_measure_refuses_no_prompts_before_loading_anything(monkeypatch, tmp_path):
    loaded = []
    monkeypatch.setattr(stage0, "load_model", lambda key, fmt, device="auto": loaded.append(key))
    with pytest.raises(ValueError, match=r"^measure needs at least one prompt$"):
        measure("pythia", "float32", [], PhaseLog(tmp_path / "p.jsonl"))
    assert loaded == [] and not (tmp_path / "p.jsonl").exists()  # nothing ran, nothing was logged


@pytest.mark.parametrize(
    ("n_prompts", "seconds_per_prompt", "capture_seconds_per_prompt", "replace_seconds_per_prompt"),
    [
        # run took 4.0 s over all the prompts, capture 2.0 s and replace 3.0 s over the first min(n, 8)
        (20, 4.0 / 20, 2.0 / 8, 3.0 / 8),  # 0.2, 0.25, 0.375
        (4, 4.0 / 4, 2.0 / 4, 3.0 / 4),  # fewer than 8 prompts: capture and replace divide by the 4 they used
    ],
)
def test_measure_reports_each_timing_figure_as_phase_seconds_over_its_prompt_count(
    tiny_lm,
    monkeypatch,
    tmp_path,
    n_prompts,
    seconds_per_prompt,
    capture_seconds_per_prompt,
    replace_seconds_per_prompt,
):
    monkeypatch.setattr(stage0, "load_model", lambda key, fmt, device="auto": tiny_lm)
    monkeypatch.setattr(stage0, "top_next_tokens", lambda lm, ps, **kw: [0] * len(ps))
    # PhaseLog reads the clock on entering and on leaving a phase: load 2.0 s, run 4.0 s, capture 2.0 s, replace 3.0 s
    clock = iter([0.0, 2.0, 10.0, 14.0, 20.0, 22.0, 30.0, 33.0])
    monkeypatch.setattr(stage0, "time", types.SimpleNamespace(perf_counter=lambda: next(clock)))
    log = PhaseLog(tmp_path / "p.jsonl")
    result = measure("pythia", "float32", [PROMPTS[i % 2] for i in range(n_prompts)], log)
    assert result["ok"] is True
    assert [rec["seconds"] for rec in lines_of(tmp_path / "p.jsonl") if rec["event"] == "end"] == [2.0, 4.0, 2.0, 3.0]
    assert result["load_seconds"] == 2.0
    assert result["seconds_per_prompt"] == seconds_per_prompt
    assert result["capture_seconds_per_prompt"] == capture_seconds_per_prompt
    assert result["replace_seconds_per_prompt"] == replace_seconds_per_prompt
