import dataclasses
import json
from pathlib import Path

import pytest

from neuralese import cli, pins, records
from neuralese.fetch import FetchError
from neuralese.messages import commands
from neuralese.messages.contexts import ContextError
from neuralese.messages.corpus import CorpusLayoutError, build_inventory, half_of, load_corpus, split_rounds
from neuralese.provenance import code_version
from neuralese.records import RecordError
from neuralese.scoring.record import FinalExistsError
from neuralese.scoring.splits import split_of
from tests.messages_corpus import tiny_settings, write_corpus

TINY = tiny_settings()  # its listeners learn the synthetic corpus to about 98-100%, well over the 0.75 yardstick


@pytest.fixture
def setup(tmp_path, monkeypatch):
    """Patch the settings and the corpus; return the artifacts directory argument."""
    corpus = write_corpus(tmp_path / "corpus.csv", games_per_part=4)
    monkeypatch.setattr(commands, "current_settings", lambda: TINY)
    monkeypatch.setattr(commands, "corpus_path", lambda: corpus)
    return tmp_path / "artifacts"


def train(artifacts: Path, step="listeners") -> int:
    return cli.main(["messages", "train", "--step", step, "--artifacts", str(artifacts)])


def gates_of(artifacts: Path) -> dict:
    return json.loads((artifacts / "messages" / "gates.json").read_text())


def test_train_listeners_writes_both_with_records(setup, capsys):
    assert train(setup) == 0
    root = setup / "messages"
    for name, role, seed, half in (
        ("listener-translator.pt", "translator's listener", 10, "A"),
        ("listener-scoring.pt", "scoring listener", 20, "B"),
    ):
        assert (root / name).is_file()
        stored = json.loads((root / f"{name}.record.json").read_text())
        assert stored == {
            "part_type": "listener",
            "role": role,
            "split": "train",
            "seed": seed,
            "number_format": "float32",
            "code_version": code_version(),
            "inputs": {"corpus_sha256": pins.CORPUS_SHA256, "train_half": half},
        }
        expected = records.StoredRecord("listener", role, "train", seed, "float32", code_version(), stored["inputs"])
        records.check_record(root / name, expected, remedy="x")
    gates = gates_of(setup)
    assert set(gates) == {"yardstick"}
    assert set(gates["yardstick"]) == {"scoring", "translator"}
    assert gates["yardstick"]["scoring"]["passed"] is True
    assert gates["yardstick"]["scoring"]["rounds"] == gates["yardstick"]["translator"]["rounds"] > 0
    corpus = load_corpus(commands.corpus_path())
    development = split_rounds(corpus, "development")
    half_a = split_rounds(corpus, "train", half="A")
    for report in gates["yardstick"].values():  # both reports measure the same rounds against the half-A inventory
        assert set(report["inventory_coverage"]) == {"1", "2"}
        for threshold in (1, 2):
            inventory = set(build_inventory(half_a, threshold))
            expected = sum(r.description in inventory for r in development) / len(development)
            assert report["inventory_coverage"][str(threshold)] == expected
    assert "yardstick passed" in capsys.readouterr().out


def test_train_listeners_trains_on_disjoint_halves(setup, monkeypatch):
    corpus = load_corpus(commands.corpus_path())
    seen = []
    real = commands.train_listener

    def spy(rounds, *, seed, settings):
        seen.append((seed, list(rounds)))
        return real(rounds, seed=seed, settings=settings)

    monkeypatch.setattr(commands, "train_listener", spy)
    assert train(setup) == 0
    assert [seed for seed, _ in seen] == [10, 20]
    (_, half_a), (_, half_b) = seen
    assert half_a and half_b
    assert {split_of(r.game) for r in half_a + half_b} == {"train"}
    assert {half_of(r.game) for r in half_a} == {"A"}
    assert {half_of(r.game) for r in half_b} == {"B"}
    assert {r.game for r in half_a}.isdisjoint({r.game for r in half_b})
    assert len(corpus.rounds) > len(half_a) + len(half_b)  # development and test rounds exist and were left out


def test_retraining_removes_stale_downstream_parts(setup):
    root = setup / "messages"
    (root / "scores" / "development").mkdir(parents=True)
    (root / "scores" / "development" / "x.json").write_text("{}")
    (root / "scores" / "final").mkdir(parents=True)
    (root / "scores" / "final" / "y.json").write_text("{}")
    (root / "translator.json").write_text("{}")
    (root / "translator.json.record.json").write_text("{}")
    (root / "agents-seed0.pt").write_text("keep")
    (root / "gates.json").write_text(json.dumps({"agents": {"passed": True}}))
    assert train(setup) == 0
    assert not (root / "translator.json").exists()
    assert not (root / "translator.json.record.json").exists()
    assert not (root / "scores" / "development").exists()
    assert (root / "scores" / "final" / "y.json").read_text() == "{}"
    assert (root / "agents-seed0.pt").read_text() == "keep"  # only the downstream parts of the listeners go
    assert gates_of(setup)["agents"] == {"passed": True}  # each step rewrites only its own key
    assert "yardstick" in gates_of(setup)


def test_a_killed_step_leaves_no_passed_gate(setup, monkeypatch, capsys):
    assert train(setup) == 0
    assert gates_of(setup)["yardstick"]["scoring"]["passed"] is True

    def killed(rounds, *, seed, settings):
        raise RuntimeError("killed")

    monkeypatch.setattr(commands, "train_listener", killed)
    with pytest.raises(RuntimeError, match="killed"):
        train(setup)
    assert "yardstick" not in gates_of(setup)
    capsys.readouterr()
    assert train(setup, "agents") == 3
    assert "yardstick" in capsys.readouterr().err
    assert train(setup, "translator") == 3


@pytest.mark.parametrize(
    "error",
    [FetchError("download failed"), CorpusLayoutError("column x: bad"), RecordError("part is missing. Run: y"),
     FinalExistsError("final exists"), ContextError("no context")],
)
def test_known_errors_are_one_line_exit_3(setup, monkeypatch, capsys, error):
    def failing():
        raise error

    monkeypatch.setattr(commands, "corpus_path", failing)
    assert train(setup) == 3
    captured = capsys.readouterr()
    assert captured.err.strip() == str(error)
    assert len(captured.err.splitlines()) == 1
    assert "Traceback" not in captured.err
    assert captured.out == ""
    assert not (setup / "messages" / "gates.json").exists()


def test_a_multi_line_error_message_is_printed_on_one_line(setup, monkeypatch, capsys):
    def failing():
        raise FetchError("first\nsecond")

    monkeypatch.setattr(commands, "corpus_path", failing)
    assert train(setup) == 3
    assert capsys.readouterr().err.splitlines() == ["first second"]


def test_other_errors_are_not_caught(setup, monkeypatch):
    def failing():
        raise ValueError("a bug")

    monkeypatch.setattr(commands, "corpus_path", failing)
    with pytest.raises(ValueError, match="a bug"):
        train(setup)


def test_failed_yardstick_exits_3_and_blocks_later_steps(setup, monkeypatch, capsys):
    monkeypatch.setattr(commands, "current_settings", lambda: dataclasses.replace(TINY, yardstick=1.01))
    assert train(setup) == 3
    err = capsys.readouterr().err
    assert len(err.splitlines()) == 1
    assert err.startswith("yardstick failed: the scoring listener picks the target in ")
    assert err.endswith(" of development rounds (needed 101%). Stop and report to the owner.\n")
    assert gates_of(setup)["yardstick"]["scoring"]["passed"] is False  # the failed report is kept for the owner
    for step in ("agents", "translator", "all"):
        assert train(setup, step) == 3
        assert "yardstick" in capsys.readouterr().err


def test_failure_message_format(setup, monkeypatch, capsys):
    monkeypatch.setattr(commands, "current_settings", lambda: dataclasses.replace(TINY, yardstick=1.01))
    train(setup)
    accuracy = gates_of(setup)["yardstick"]["scoring"]["accuracy"]
    assert capsys.readouterr().err == (
        f"yardstick failed: the scoring listener picks the target in {accuracy:.1%} of development rounds"
        " (needed 101%). Stop and report to the owner.\n"
    )


def test_a_passed_yardstick_lets_agents_through_to_the_unbuilt_step(setup):
    assert train(setup) == 0
    with pytest.raises(NotImplementedError):
        train(setup, "agents")
    with pytest.raises(NotImplementedError):  # `all` runs listeners, then reaches agents
        train(setup, "all")


def test_translator_needs_the_agents_gate_too(setup, capsys):
    assert train(setup) == 0
    capsys.readouterr()
    assert train(setup, "translator") == 3
    assert "agents" in capsys.readouterr().err
    (setup / "messages" / "gates.json").write_text(
        json.dumps({**gates_of(setup), "agents": {"passed": False}})
    )
    assert train(setup, "translator") == 3
    assert "agents" in capsys.readouterr().err
    (setup / "messages" / "gates.json").write_text(
        json.dumps({**gates_of(setup), "agents": {"passed": True}})
    )
    with pytest.raises(NotImplementedError):
        train(setup, "translator")


def test_agents_before_any_training_is_refused(setup, capsys):
    assert train(setup, "agents") == 3
    err = capsys.readouterr().err
    assert "yardstick" in err and len(err.splitlines()) == 1
    assert not (setup / "messages" / "gates.json").exists()  # a refusal writes nothing


def test_gates_json_is_replaced_atomically(setup, monkeypatch):
    replaced = []
    real = commands.os.replace

    def spy(source, target):
        replaced.append((Path(source).parent, Path(target).name))
        return real(source, target)

    monkeypatch.setattr(commands.os, "replace", spy)
    assert train(setup) == 0
    gates_writes = [entry for entry in replaced if entry[1] == "gates.json"]
    assert gates_writes and all(parent == setup / "messages" for parent, _ in gates_writes)
    assert not list((setup / "messages").glob(".*.tmp"))


def test_a_failed_removal_of_stale_development_scores_stops_the_step(setup, monkeypatch):
    assert train(setup) == 0
    stale = setup / "messages" / "scores" / "development"
    stale.mkdir(parents=True)
    (stale / "x.json").write_text("{}")
    trained = []
    real = commands.train_listener

    def spy(rounds, *, seed, settings):
        trained.append(seed)
        return real(rounds, seed=seed, settings=settings)

    def refuse(path, *args, ignore_errors=False, **kwargs):
        if ignore_errors:  # like the real rmtree, which swallows the failure it is told to ignore
            return
        raise PermissionError(f"cannot remove {path}")

    monkeypatch.setattr(commands, "train_listener", spy)
    monkeypatch.setattr(commands.shutil, "rmtree", refuse)
    with pytest.raises(PermissionError):
        train(setup)
    assert trained == []  # nothing was retrained beside the stale scores
    assert "yardstick" not in gates_of(setup)  # and no gate is left standing
    assert (stale / "x.json").exists()


def test_a_symlinked_development_scores_folder_is_not_ignored(setup):
    assert train(setup) == 0
    target = setup / "elsewhere"
    target.mkdir()
    (setup / "messages" / "scores").mkdir()
    (setup / "messages" / "scores" / "development").symlink_to(target, target_is_directory=True)
    with pytest.raises(OSError):
        train(setup)
    assert "yardstick" not in gates_of(setup)


def test_a_run_without_development_scores_succeeds(setup):
    assert not (setup / "messages" / "scores").exists()
    assert train(setup) == 0
    assert train(setup) == 0
