"""Tests that kill the live survivors of the mutation run over `neuralese.stage0` (stage 0/1 test debt).

Each test names, in its comment, the line of `stage0.py` it pins. Expected values are hand-derived (arithmetic,
the format a docstring or message defines), never copied from a run. The fixtures and helpers of `test_stage0.py`
(`offline`, `novel`, `run`, `read`, `kept_file`, `pair_argv`, `novel_questions`) are used as they are.
"""

import errno
import io
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import ClassVar

import pytest
import torch

from neuralese import pins, stage0
from neuralese.stage0 import PhaseLog, count, measure
from tests.conftest import novel_questions
from tests.test_stage0 import (
    PROMPTS,
    kept_file,
    pair_argv,
    read,
    run,
)

COUNT_ARGV = ("count", "--model", "pythia", "--format", "float32")
FINAL_ARGV = (*COUNT_ARGV, "--final-test", "--out")
TWOHOP_FETCH = (pins.TWOHOP_URL, pins.TWOHOP_SHA256, "TwoHopFact.csv")


# --- _status_mb: kilobytes to megabytes, one decimal ------------------------------------------


@pytest.mark.skipif(sys.platform != "linux", reason="the /proc/self/status reader is Linux's")
def test_status_mb_divides_kilobytes_by_1024_and_rounds_to_one_decimal(monkeypatch):
    # 102400 kB = 100 MB exactly; 1234 kB = 1.205078125 MB, which is 1.2 at one decimal
    status = "Name:\tpython\nVmHWM:\t  102400 kB\nVmRSS:\t    1234 kB\n"
    real_open = open

    def fake_open(path, *args, **kwargs):
        return io.StringIO(status) if path == "/proc/self/status" else real_open(path, *args, **kwargs)

    monkeypatch.setattr(stage0, "open", fake_open, raising=False)
    assert stage0._status_mb("VmHWM") == 100.0
    assert stage0._status_mb("VmRSS") == 1.2


# --- _download_model: which weight files are skipped -------------------------------------------


def test_download_model_skips_every_weight_format_from_pretrained_does_not_use(monkeypatch, tmp_path):
    monkeypatch.setenv("NEURALESE_CACHE", str(tmp_path))
    calls = []
    monkeypatch.setattr(stage0, "snapshot_download", lambda repo, **kw: calls.append(kw))
    stage0._download_model("pythia")
    # the comment on _UNUSED_WEIGHTS: formats `from_pretrained` does not use when safetensors exist
    assert calls[0]["ignore_patterns"] == ["*.bin", "*.h5", "*.msgpack", "*.onnx", "*.ot", "*.tflite"]


# --- measure: which vector the replace phase puts back ----------------------------------------


def test_measure_replaces_the_middle_layers_own_vector_at_the_last_position(tiny_lm, monkeypatch, tmp_path):
    # the tiny models have 3 blocks, so 4 vector layers (the input to the first block plus one per block): middle 4 // 2 = 2
    assert stage0.n_layers(tiny_lm) == 4
    monkeypatch.setattr(stage0, "load_model", lambda key, fmt, device="auto": tiny_lm)
    seen = []
    real_replace = stage0.run_replaced
    monkeypatch.setattr(stage0, "run_replaced", lambda lm, p, *a: seen.append((p, *a)) or real_replace(lm, p, *a))
    assert measure("pythia", "float32", PROMPTS, PhaseLog(tmp_path / "p.jsonl"))["ok"] is True
    # the prompts hold 6 and 9 whitespace-separated words of the tiny vocabulary, one token each: last positions 5 and 8
    assert [(p, layer, position) for p, layer, position, _ in seen] == [(PROMPTS[0], 2, 5), (PROMPTS[1], 2, 8)]
    for prompt, _, position, vector in seen:
        taken = stage0.capture(tiny_lm, prompt)
        assert taken.input_ids.shape == (position + 1,)
        assert torch.equal(vector, taken.vectors[2, position])


# --- count: an empty sample and the rounding of its seconds ------------------------------------


def test_count_of_no_questions_has_survival_rate_zero(tiny_lm, tmp_path):
    result = count(tiny_lm, [], PhaseLog(tmp_path / "p.jsonl"))
    assert (result["sample_size"], result["pairs"], result["survivors"]) == (0, 0, 0)
    assert result["survival_rate"] == 0.0


class FixedSecondsLog(PhaseLog):
    """A phase log whose phases took exactly the seconds given."""

    TOOK: ClassVar[dict[str, float]] = {"filter": 0.12345, "pair": 0.00004}

    def seconds(self, name):
        return self.TOOK[name]


def test_count_rounds_its_seconds_to_milliseconds(tiny_lm, tmp_path):
    questions = novel_questions()
    # 0.12345 + 0.00004 = 0.12349 s, which is 0.123 at three decimals (0.1235 at four)
    assert count(tiny_lm, questions, FixedSecondsLog(tmp_path / "p.jsonl"))["seconds"] == 0.123
    # without pairing only the filter phase counts: 0.12345 s is 0.123 at three decimals
    filtered = count(tiny_lm, questions, FixedSecondsLog(tmp_path / "q.jsonl"), filter_only=True)
    assert filtered["seconds"] == 0.123


# --- _emit -------------------------------------------------------------------------------------


def test_emit_writes_and_prints_the_result_indented_by_two_spaces(tmp_path, capsys):
    out = tmp_path / "r.json"
    stage0._emit({"a": 1, "b": [1, 2]}, out)
    expected = '{\n  "a": 1,\n  "b": [\n    1,\n    2\n  ]\n}\n'
    assert out.read_text() == expected
    assert capsys.readouterr().out == expected


def test_emit_makes_the_missing_parent_folders_of_out(tmp_path, capsys):
    out = tmp_path / "deeper" / "still" / "r.json"
    stage0._emit({"a": 1}, out)
    assert json.loads(out.read_text()) == {"a": 1}
    out2 = tmp_path / "x" / "y" / "r2.json"
    stage0._emit({"a": 2}, out2, exclusive=True)
    assert json.loads(out2.read_text()) == {"a": 2}


def test_emit_exclusive_raises_file_exists_with_the_eexist_code_and_the_message(tmp_path):
    out = tmp_path / "r.json"
    out.write_text("old")
    with pytest.raises(FileExistsError) as raised:
        stage0._emit({"a": 1}, out, exclusive=True)
    assert raised.value.errno == errno.EEXIST
    assert raised.value.strerror == f"{out} already exists"
    (kept,) = tmp_path.glob(out.name + ".*.part")
    assert raised.value.filename == str(kept)


def test_emit_passes_on_the_original_error_when_the_temporary_file_is_already_gone(tmp_path, monkeypatch):
    out = tmp_path / "r.json"

    def lose_the_temporary_file_then_fail(source, target):
        Path(source).unlink()
        raise OSError("disk full")

    monkeypatch.setattr(stage0.os, "replace", lose_the_temporary_file_then_fail)
    with pytest.raises(OSError, match="disk full"):
        stage0._emit({"a": 1}, out)
    assert not out.exists() and not list(tmp_path.glob("*.part"))


# --- check -------------------------------------------------------------------------------------


def test_check_runs_the_self_check_on_the_model_it_loaded(monkeypatch, tmp_path, tiny_lm):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(stage0, "load_model", lambda key, fmt, device="auto": tiny_lm)
    given = []
    monkeypatch.setattr(stage0, "self_check", lambda lm: given.append(lm) or ["ok: x"])
    assert stage0.run_check(type("Args", (), {"model": "pythia", "format": "float32", "device": "auto"})()) == 0
    assert len(given) == 1 and given[0] is tiny_lm


# --- count and pair fetch the pinned question file and download the named model -----------------


def test_count_command_fetches_the_pinned_question_file_and_downloads_the_named_model(offline, tmp_path, capsys):
    assert run(capsys, *COUNT_ARGV, "--sample", "6", "--out", str(tmp_path / "c.json"))[0] == 0
    assert offline.fetch == [TWOHOP_FETCH]
    assert offline.download == ["pythia"]


def test_pair_command_fetches_the_pinned_question_file_and_downloads_the_named_model(novel, tmp_path, capsys):
    files = [
        kept_file(tmp_path / "a.json", kept_uids=[0], shard="0/2"),
        kept_file(tmp_path / "b.json", kept_uids=[1], shard="1/2"),
    ]
    assert run(capsys, *pair_argv(tmp_path / "p.json", *files))[0] == 0
    assert novel.fetch == [TWOHOP_FETCH]
    assert novel.download == ["pythia"]


# --- the final test: a marker or an out file that appears while it runs ------------------------


def test_final_test_whose_marker_appears_during_the_load_is_refused_like_an_earlier_one(
    offline, monkeypatch, tmp_path, capsys, tiny_lm
):
    marker = tmp_path / "cache" / "final-test-pythia.started"

    def load_while_another_run_claims_the_test(key, fmt, device="auto"):
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text("{}")
        return tiny_lm

    monkeypatch.setattr(stage0, "load_model", load_while_another_run_claims_the_test)
    out = tmp_path / "final.json"
    code, printed, err = run(capsys, *FINAL_ARGV, str(out))
    assert code == 1
    assert printed == ""
    assert (
        err
        == f"refusing to run the final test again: {marker} records an earlier final test of this model on this machine\n"
    )
    assert marker.read_text() == "{}"  # the other run's marker is not overwritten
    assert not out.exists()


def test_final_test_whose_out_appears_while_it_runs_keeps_both_files_and_says_where_the_result_is(
    offline, monkeypatch, tmp_path, capsys, tiny_lm
):
    out = tmp_path / "final.json"

    def load_while_someone_writes_out(key, fmt, device="auto"):
        out.write_text("someone else's")
        return tiny_lm

    monkeypatch.setattr(stage0, "load_model", load_while_someone_writes_out)
    code, printed, err = run(capsys, *FINAL_ARGV, str(out))
    assert code == 1
    assert printed == ""  # the result is not printed: it is in the kept file
    shown = re.fullmatch(
        re.escape(f"stage0 count: {out} appeared while the final test ran; the result is in ") + r"(.+)\n", err
    )
    assert shown is not None, err
    kept = Path(shown[1])
    assert kept.parent == tmp_path and kept.name.startswith("final.json.") and kept.name.endswith(".part")
    assert read(kept)["sample_size"] == 2  # the whole test split of the sample file: uids 4 and 7
    assert out.read_text() == "someone else's"


# --- pair: an empty sample, and the shard values it accepts -----------------------------------


def test_pair_of_a_sample_of_no_questions_has_survival_rate_zero(novel, tmp_path, capsys):
    only = kept_file(tmp_path / "a.json", shard=None, sample_size=0, kept_uids=[])
    out = tmp_path / "p.json"
    assert run(capsys, *pair_argv(out, only))[0] == 0
    result = read(out)
    assert (result["sample_size"], result["kept"], result["survivors"]) == (0, 0, 0)
    assert result["survival_rate"] == 0.0


@pytest.mark.parametrize("shard", [3, ["0/2"], "first", "0-2", "1/1", "2/2", "3/2"])
def test_pair_refuses_a_shard_that_is_not_i_over_k_with_i_below_k(offline, tmp_path, capsys, shard):
    out = tmp_path / "p.json"
    code, printed, err = run(capsys, *pair_argv(out, kept_file(tmp_path / "a.json", shard=shard)))
    assert code == 1 and printed == ""
    assert err == f"stage0 pair: the shard {shard!r} is not of the form I/K with I below K\n"
    assert not out.exists() and offline.fetch == [] and offline.load == []


def test_pair_names_the_inputs_and_their_values_where_they_differ(offline, tmp_path, capsys):
    first = kept_file(tmp_path / "a.json", shard="0/2")
    second = kept_file(tmp_path / "b.json", shard="1/2", model="other", seed=1)
    code, printed, err = run(capsys, *pair_argv(tmp_path / "p.json", first, second))
    assert code == 1 and printed == ""
    # the first field of the agreed ones that differs is named with each input's value, in input order
    assert err == f"stage0 pair: the inputs differ in model ({first}: 'tiny', {second}: 'other')\n"


# --- the shard results are read as UTF-8 whatever the locale is ------------------------------


def test_shard_results_are_read_as_utf_8_even_when_the_locale_is_not(tmp_path):
    path = tmp_path / "a.json"
    result = read(kept_file(path, shard=None))
    result["model"] = "mödel"
    path.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")  # the raw UTF-8 bytes of the o-umlaut
    script = (
        "import sys; from neuralese import stage0; print(ascii(stage0._read_shard_results([sys.argv[1]])[0]['model']))"
    )
    # a C locale with UTF-8 mode off: what a plain open() would read the file as is ASCII
    env = {**os.environ, "LC_ALL": "C", "PYTHONUTF8": "0", "PYTHONCOERCECLOCALE": "0"}
    done = subprocess.run(
        [sys.executable, "-I", "-X", "utf8=0", "-c", script, str(path)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "'m\\xf6del'"
