import dataclasses
import json
import os
import types
from pathlib import Path
from unittest.mock import ANY

import pytest

from neuralese import cli, pins, stage0
from neuralese.fetch import FetchError
from neuralese.stage0 import PhaseLog, count, measure
from neuralese.thoughts import filters
from neuralese.thoughts.questions import load_questions, sample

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


# Single words the tiny tokenizer knows, one per question, so no two facts (and no two answers) share a
# first token: the sample file's own names are all the unknown token there, and the pair filters
# (same_fact_token, same_answer_token) would drop every pair.
FACTS = {0: "France", 1: "Dune", 2: "slept", 3: "mat"}
ANSWERS = {0: "cat", 1: "sat", 2: "then", 3: "and"}


def novel_questions():
    """The four questions of one category in the sample file, in one split so they can pair, with names the model can tell apart."""
    questions = [q for q in load_questions(Path(__file__).parent / "data" / "twohop_sample.csv") if q.uid in (0, 1, 2, 3)]
    assert len(questions) == 4 and len({q.category for q in questions}) == 1
    return [
        dataclasses.replace(q, split="train", fact=FACTS[q.uid], answer=ANSWERS[q.uid], answer_aliases=(ANSWERS[q.uid],))
        for q in questions
    ]


def install_known(monkeypatch, lm, questions, known_uids):
    """The model answers every prompt of a known question correctly and every other prompt with a token that is no name."""

    def token(word):
        return lm.tokenizer(word, add_special_tokens=False).input_ids[0]

    wrong = token("a")
    table = {}
    for q in questions:
        if q.uid in known_uids:
            table[q.prompt] = table[q.step2_prompt] = token(q.answer)
            table[q.step1_prompt] = token(q.fact)
    monkeypatch.setattr(filters, "top_next_tokens", lambda model, prompts, **_: [table.get(p, wrong) for p in prompts])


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
    assert result["question_funnel_text"].startswith("fact_in_prompt: -0")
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
}


def test_measure_result_has_the_contract_keys(tiny_lm, monkeypatch, tmp_path):
    monkeypatch.setattr(stage0, "load_model", lambda key, fmt: tiny_lm)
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
    monkeypatch.setattr(stage0, "load_model", lambda key, fmt: tiny_lm)
    prompts = [PROMPTS[i % 2] for i in range(20)]
    seen = {"run": [], "capture": [], "replace": []}
    monkeypatch.setattr(stage0, "top_next_tokens", lambda lm, ps, **kw: seen["run"].append((list(ps), kw)) or [0] * len(ps))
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
    monkeypatch.setattr(stage0, "load_model", lambda key, fmt: tiny_lm)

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
    def unavailable(key, fmt):
        raise stage0.ModelUnavailable("no network")

    monkeypatch.setattr(stage0, "load_model", unavailable)
    result = measure("qwen", "float32", PROMPTS, PhaseLog(tmp_path / "p.jsonl"))
    assert (result["model"], result["revision"]) == pins.MODELS["qwen"]
    assert result["failed_phase"] == "load" and "no network" in result["error"]


# --- the commands -----------------------------------------------------------------------------


@pytest.fixture
def offline(monkeypatch, tiny_lm, sample_csv, tmp_path):
    """Everything that touches the network replaced; the real filters and model code run on the tiny model."""
    seen = types.SimpleNamespace(fetch=[], download=[], load=[], load_questions=[], prompts=[], captured=[])
    monkeypatch.setattr(stage0, "fetch_pinned", lambda *args, **kw: seen.fetch.append(args) or sample_csv)
    monkeypatch.setattr(stage0, "_download_model", lambda key: seen.download.append(key))
    monkeypatch.setattr(stage0, "load_model", lambda key, fmt: seen.load.append((key, fmt)) or tiny_lm)

    real_load = stage0.load_questions
    monkeypatch.setattr(stage0, "load_questions", lambda path, **kw: seen.load_questions.append(kw) or real_load(path, **kw))

    real_top = stage0.top_next_tokens

    def top(lm, prompts, **kw):
        seen.prompts.extend(prompts)
        return real_top(lm, prompts, **kw)

    monkeypatch.setattr(stage0, "top_next_tokens", top)
    monkeypatch.setattr(filters, "top_next_tokens", top)
    real_capture = stage0.capture
    monkeypatch.setattr(stage0, "capture", lambda lm, p: seen.captured.append(p) or real_capture(lm, p))
    monkeypatch.chdir(tmp_path)
    return seen


def run(capsys, *argv) -> tuple[int, str, str]:
    code = cli.main(["stage0", *argv])
    out = capsys.readouterr()
    return code, out.out, out.err


def test_commands_write_a_phase_log_beside_out(offline, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(stage0, "self_check", lambda lm: ["ok: x"])
    measured, counted = tmp_path / "m.json", tmp_path / "sub" / "c.json"
    assert run(capsys, "measure", "--model", "pythia", "--format", "float32", "--out", str(measured))[0] == 0
    assert run(capsys, "count", "--model", "pythia", "--format", "float32", "--sample", "6", "--out", str(counted))[0] == 0
    assert run(capsys, "check")[0] == 0
    assert phases_of(tmp_path / "m.json.phases.jsonl") == ["download", "load", "run", "capture", "replace"]
    assert phases_of(tmp_path / "sub" / "c.json.phases.jsonl") == ["download", "load", "filter", "pair"]
    assert phases_of(tmp_path / "artifacts" / "stage0-check.phases.jsonl") == ["load", "check"]
    assert not list(tmp_path.glob("*.phases.jsonl.phases.jsonl"))


def test_measure_command_writes_and_prints_the_result(offline, tmp_path, capsys):
    out = tmp_path / "out" / "m.json"
    code, printed, _ = run(capsys, "measure", "--model", "pythia", "--format", "float32", "--out", str(out), "--prompts", "3")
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
    def unavailable(key, fmt):
        raise stage0.ModelUnavailable("no licence")

    monkeypatch.setattr(stage0, "load_model", unavailable)
    out = tmp_path / "m.json"
    assert run(capsys, "measure", "--model", "qwen", "--format", "float32", "--out", str(out))[0] == 1
    result = json.loads(out.read_text())
    assert result["failed_phase"] == "load" and result["ok"] is False


def test_count_command_result_and_questions_checksum(offline, monkeypatch, tmp_path, capsys, sample_csv):
    from neuralese.provenance import sha256_file

    out = tmp_path / "c.json"
    code, printed, _ = run(capsys, "count", "--model", "pythia", "--format", "float32", "--sample", "6", "--out", str(out))
    result = json.loads(out.read_text())
    assert code == 0 and json.loads(printed) == result
    assert result["sample_size"] == 6 and result["questions_sha256"] == sha256_file(sample_csv)
    assert {"survivors", "survival_rate", "survivors_by_split", "question_funnel_text", "pair_funnel_text", "seconds"} <= set(result)
    assert result["seed"] == 0 and result["model"] == "tiny"
    assert offline.load == [("pythia", "float32")]


def test_count_needs_sample_unless_final_test(offline, tmp_path, capsys):
    code, _, err = run(capsys, "count", "--model", "pythia", "--format", "float32", "--out", str(tmp_path / "c.json"))
    assert code == 2 and "--sample" in err
    assert offline.fetch == [] and offline.load == []


def test_count_default_never_loads_test_questions(offline, tmp_path, capsys):
    # spy on load_questions: allow_test stays False; and no test-split question reaches the model
    code, _, _ = run(
        capsys, "count", "--model", "pythia", "--format", "float32", "--sample", "100", "--out", str(tmp_path / "c.json")
    )
    assert code == 0
    assert offline.load_questions and all(not kw.get("allow_test", False) for kw in offline.load_questions)
    assert offline.prompts, "the filters should have asked the model something"
    assert not [p for p in offline.prompts if any(m in p for m in TEST_SPLIT_MARKERS)]


def test_measure_default_never_loads_test_questions(offline, tmp_path, capsys):
    code, _, _ = run(
        capsys, "measure", "--model", "pythia", "--format", "float32", "--prompts", "100", "--out", str(tmp_path / "m.json")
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
    assert run(capsys, "count", "--model", "pythia", "--format", "float32", "--final-test", "--sample", "1", "--out", str(out))[0] == 0
    assert json.loads(out.read_text())["sample_size"] == 1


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
    def unavailable(key, fmt):
        raise stage0.ModelUnavailable("no licence")

    monkeypatch.setattr(stage0, "load_model", unavailable)
    out = tmp_path / "c.json"
    code, _, err = run(capsys, "count", "--model", "qwen", "--format", "float32", "--sample", "6", "--out", str(out))
    assert code == 1 and "load" in err and "no licence" in err
    assert not out.exists()


# --- check ------------------------------------------------------------------------------------


def test_cli_stage0_check_exit_code(monkeypatch, tmp_path, tiny_lm, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(stage0, "load_model", lambda key, fmt: tiny_lm)
    monkeypatch.setattr(stage0, "self_check", lambda lm: ["ok: first", "ok: second"])
    assert cli.main(["stage0", "check"]) == 0
    assert capsys.readouterr().out.splitlines() == ["ok: first", "ok: second"]

    def failing(lm):
        raise AssertionError("read out the last vector: it does not match the model's own prediction")

    monkeypatch.setattr(stage0, "self_check", failing)
    assert cli.main(["stage0", "check"]) == 1
    assert "read out the last vector" in capsys.readouterr().err


def test_check_passes_model_and_format_and_defaults_to_pythia_float32(monkeypatch, tmp_path, tiny_lm):
    monkeypatch.chdir(tmp_path)
    asked = []
    monkeypatch.setattr(stage0, "load_model", lambda key, fmt: asked.append((key, fmt)) or tiny_lm)
    monkeypatch.setattr(stage0, "self_check", lambda lm: ["ok: x"])
    assert cli.main(["stage0", "check"]) == 0
    assert cli.main(["stage0", "check", "--model", "qwen", "--format", "bfloat16"]) == 0
    assert asked == [("pythia", "float32"), ("qwen", "bfloat16")]


def test_check_reports_an_unavailable_model(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)

    def unavailable(key, fmt):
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
