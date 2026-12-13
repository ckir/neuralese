import dataclasses
import json
import shutil
import warnings
from pathlib import Path

import pytest
import torch

from neuralese import cli, pins, records
from neuralese.fetch import FetchError
from neuralese.messages import commands
from neuralese.messages.agents import AgentListener, Speaker, load_agents
from neuralese.messages.contexts import ContextError
from neuralese.messages.corpus import CorpusLayoutError, build_inventory, half_of, load_corpus, split_rounds
from neuralese.messages.listener import HumanListener, load_listener
from neuralese.messages.translate import load_translator
from neuralese.provenance import code_version, sha256_file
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


def test_the_yardstick_gate_runs_at_the_pinned_thread_count(setup, monkeypatch):
    monkeypatch.setattr(commands, "current_settings", lambda: dataclasses.replace(TINY, compute_threads=3))
    counts = []
    real = commands.gates.yardstick_report

    def spy(*args, **kwargs):
        counts.append(torch.get_num_threads())
        return real(*args, **kwargs)

    monkeypatch.setattr(commands.gates, "yardstick_report", spy)
    assert train(setup, "listeners") == 0
    assert counts and set(counts) == {3}


def test_yardstick_reports_score_each_listener_on_its_own_half(setup, monkeypatch):
    trained = {}  # seed -> (listener, vocabulary) exactly as train_listener returned them
    real_train = commands.train_listener

    def train_spy(rounds, *, seed, settings):
        trained[seed] = real_train(rounds, seed=seed, settings=settings)
        return trained[seed]

    heard = []  # (listener, vocabulary) handed to each yardstick_report call, in call order
    real_report = commands.gates.yardstick_report

    def report_spy(listener, vocabulary, *rest, **kwargs):
        heard.append((listener, vocabulary))
        who = next(seed for seed, (candidate, v) in trained.items() if candidate is listener)
        return {**real_report(listener, vocabulary, *rest, **kwargs), "heard_by_seed": who}

    monkeypatch.setattr(commands, "train_listener", train_spy)
    monkeypatch.setattr(commands.gates, "yardstick_report", report_spy)
    assert train(setup, "listeners") == 0
    half_a_seed, half_b_seed = TINY.translator_listener_seed, TINY.scoring_listener_seed
    assert half_a_seed != half_b_seed and set(trained) == {half_a_seed, half_b_seed}
    scoring, scoring_vocabulary = trained[half_b_seed]  # the half-B listener is the scoring one
    translator, translator_vocabulary = trained[half_a_seed]  # the half-A listener is the translator's
    assert scoring is not translator and scoring_vocabulary is not translator_vocabulary
    # each report is tied to the listener it measured through the seed the spy stamped on it
    stored = gates_of(setup)["yardstick"]
    assert stored["scoring"]["heard_by_seed"] == half_b_seed
    assert stored["translator"]["heard_by_seed"] == half_a_seed
    # and the vocabulary that went with each listener is its own, by identity
    assert len(heard) == 2
    assert heard[0][0] is scoring and heard[0][1] is scoring_vocabulary
    assert heard[1][0] is translator and heard[1][1] is translator_vocabulary


def test_the_agent_gate_runs_at_the_pinned_thread_count(setup, monkeypatch):
    monkeypatch.setattr(commands, "current_settings", lambda: dataclasses.replace(TINY, compute_threads=3))
    counts = []
    real = commands.agent_success

    def spy(*args, **kwargs):
        counts.append(torch.get_num_threads())
        return real(*args, **kwargs)

    monkeypatch.setattr(commands, "agent_success", spy)
    assert train(setup, "listeners") == 0
    assert train(setup, "agents") == 0
    assert counts and set(counts) == {3}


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


@pytest.mark.parametrize("text", ["{", "[]"])
def test_a_corrupt_gates_file_is_a_known_error(setup, capsys, text):
    root = setup / "messages"
    root.mkdir(parents=True)
    (root / "gates.json").write_text(text)
    assert train(setup, "agents") == 3
    captured = capsys.readouterr()
    assert "unreadable" in captured.err and "--step all" in captured.err
    assert len(captured.err.splitlines()) == 1
    assert "Traceback" not in captured.err
    with pytest.raises(RecordError, match="unreadable"):
        commands._refusal(root, "agents")


def test_train_listeners_recovers_from_a_corrupt_gates_file(setup):
    root = setup / "messages"
    root.mkdir(parents=True)
    (root / "gates.json").write_text("{")
    assert train(setup, "listeners") == 0
    gates = gates_of(setup)
    assert isinstance(gates, dict) and "yardstick" in gates


def test_train_all_recovers_from_a_corrupt_gates_file(setup):
    root = setup / "messages"
    root.mkdir(parents=True)
    (root / "gates.json").write_text("{")
    assert train(setup, "all") == 0  # the same code as "all" on this fixture with no corrupt file (measured 0)
    gates = gates_of(setup)
    assert isinstance(gates, dict) and "yardstick" in gates


@pytest.mark.parametrize(
    "error",
    [
        FetchError("download failed"),
        CorpusLayoutError("column x: bad"),
        RecordError("part is missing. Run: y"),
        FinalExistsError("final exists"),
        ContextError("no context"),
    ],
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


def test_all_runs_listeners_then_agents_then_the_translator(setup, monkeypatch):
    canned = canned_calibration()
    monkeypatch.setattr(commands, "calibrate", lambda *args, **kwargs: canned)
    assert train(setup, "all") == 0  # listeners, agents and translator ran in order, each passing its gate first
    assert gates_of(setup)["yardstick"]["scoring"]["passed"] is True
    assert gates_of(setup)["agents"]["passed"] is True
    assert (setup / "messages" / "agents-seed2.pt").is_file()
    assert json.loads((setup / "messages" / "translator.json").read_text()) == canned


def test_translator_needs_the_agents_gate_too(setup, capsys):
    assert train(setup) == 0
    capsys.readouterr()
    assert train(setup, "translator") == 3
    assert "agents" in capsys.readouterr().err
    (setup / "messages" / "gates.json").write_text(json.dumps({**gates_of(setup), "agents": {"passed": False}}))
    assert train(setup, "translator") == 3
    assert "agents" in capsys.readouterr().err
    (setup / "messages" / "gates.json").write_text(json.dumps({**gates_of(setup), "agents": {"passed": True}}))
    capsys.readouterr()
    assert train(setup, "translator") == 3  # both gates read as passed, but no agent was ever trained
    err = capsys.readouterr().err
    assert "agents-seed0.pt" in err and err.rstrip().endswith("Run: neuralese messages train --step agents")
    assert len(err.splitlines()) == 1


@pytest.mark.parametrize("step", ["translator", "score"])
def test_refusal_names_the_remedy_for_the_first_open_gate(setup, capsys, step):
    # REQUIRES lists the yardstick gate before the agents gate, and REMEDY_STEP maps them to listeners and agents,
    # so a refusal for two open gates names `--step listeners`; with only the agents gate open it names `--step agents`.
    root = setup / "messages"
    run = (lambda: train(setup, "translator")) if step == "translator" else (lambda: score_cmd(setup))
    train_command = "neuralese messages train"
    passed_yardstick = {"yardstick": {"scoring": {"passed": True}}}
    cases = (
        (  # no gates.json at all: both gates were never run
            None,
            "the yardstick gate has not been run, the agents gate has not been run",
            "listeners",
        ),
        (  # both gates written and failed
            {"yardstick": {"scoring": {"passed": False}}, "agents": {"passed": False}},
            "the yardstick gate has not passed, the agents gate has not passed",
            "listeners",
        ),
        (passed_yardstick, "the agents gate has not been run", "agents"),
        ({**passed_yardstick, "agents": {"passed": False}}, "the agents gate has not passed", "agents"),
    )
    for gates, states, remedy in cases:
        root.mkdir(parents=True, exist_ok=True)
        if gates is not None:
            (root / "gates.json").write_text(json.dumps(gates))
        capsys.readouterr()
        assert run() == 3
        assert capsys.readouterr().err == f"{step} refused: {states}. Run: {train_command} --step {remedy}\n"


def test_train_agents_step_needs_a_passed_yardstick(setup, capsys):
    assert train(setup, "agents") == 3
    err = capsys.readouterr().err
    assert "yardstick" in err and len(err.splitlines()) == 1
    assert not (setup / "messages").exists()  # a refusal writes nothing
    assert train(setup) == 0
    gates = gates_of(setup)
    gates["yardstick"]["scoring"]["passed"] = False  # a failed yardstick refuses the step
    (setup / "messages" / "gates.json").write_text(json.dumps(gates))
    capsys.readouterr()
    assert train(setup, "agents") == 3
    assert "yardstick" in capsys.readouterr().err
    assert not list((setup / "messages").glob("agents-seed*"))


def test_train_agents_writes_three_seeds_with_records(setup, capsys):
    assert train(setup) == 0
    capsys.readouterr()
    assert train(setup, "agents") == 0
    root = setup / "messages"
    for seed in (0, 1, 2):
        name = f"agents-seed{seed}.pt"
        assert (root / name).is_file()
        stored = json.loads((root / f"{name}.record.json").read_text())
        assert stored == {
            "part_type": "agents",
            "role": "agents",
            "split": "train",
            "seed": seed,
            "number_format": "float32",
            "code_version": code_version(),
            "inputs": {"corpus_sha256": pins.CORPUS_SHA256},
        }
        expected = records.StoredRecord("agents", "agents", "train", seed, "float32", code_version(), stored["inputs"])
        load_agents(root / name, expected, settings=TINY, remedy="x")
    assert not list(root.glob(".*.tmp"))
    gates = gates_of(setup)
    assert set(gates) == {"yardstick", "agents"}
    assert gates["agents"]["passed"] is True
    assert set(gates["agents"]["by_condition"]) == {"far", "split", "close"}  # gates.json is written with sorted keys
    for entry in gates["agents"]["by_condition"].values():
        assert len(entry["per_seed"]) == 3 and entry["passed"] is True
        assert entry["success"] == pytest.approx(sum(entry["per_seed"]) / 3)
    assert "agents passed" in capsys.readouterr().out


def test_train_agents_trains_on_all_training_rounds_with_each_seed(setup, monkeypatch):
    corpus = load_corpus(commands.corpus_path())
    assert train(setup) == 0
    seen = []
    real = commands.train_agents

    def spy(rounds, *, seed, settings):
        seen.append((seed, list(rounds)))
        return real(rounds, seed=seed, settings=settings)

    monkeypatch.setattr(commands, "train_agents", spy)
    assert train(setup, "agents") == 0
    assert [seed for seed, _ in seen] == [0, 1, 2]
    expected = split_rounds(corpus, "train")
    assert all(rounds == expected for _, rounds in seen)
    assert {half_of(r.game) for r in expected} == {"A", "B"}  # both halves


def test_a_failed_agent_gate_exits_3_naming_the_condition(setup, monkeypatch, capsys):
    assert train(setup) == 0

    def chance_in_close(speaker, listener, rounds):
        pattern = iter(([1.0, 0.0, 0.0] * len(rounds))[: len(rounds)])
        return [next(pattern) if r.condition == "close" else 1.0 for r in rounds]

    monkeypatch.setattr(commands, "agent_success", chance_in_close)
    capsys.readouterr()
    assert train(setup, "agents") == 3
    err = capsys.readouterr().err
    assert len(err.splitlines()) == 1 and err.startswith("agents failed")
    assert "close" in err and "far" not in err and "split" not in err
    gates = gates_of(setup)
    assert gates["agents"]["passed"] is False  # the failed report is kept for the owner
    assert gates["agents"]["by_condition"]["close"]["passed"] is False
    assert gates["agents"]["by_condition"]["far"]["passed"] is True
    assert gates["yardstick"]["scoring"]["passed"] is True
    assert (setup / "messages" / "agents-seed0.pt").is_file()
    capsys.readouterr()
    assert train(setup, "translator") == 3
    assert "agents" in capsys.readouterr().err


def test_retraining_agents_removes_stale_downstream_parts_and_its_own_gate(setup):
    assert train(setup) == 0
    root = setup / "messages"
    (root / "scores" / "development").mkdir(parents=True)
    (root / "scores" / "development" / "x.json").write_text("{}")
    (root / "scores" / "final").mkdir(parents=True)
    (root / "scores" / "final" / "y.json").write_text("{}")
    (root / "translator.json").write_text("{}")
    (root / "translator.json.record.json").write_text("{}")
    listener_bytes = (root / "listener-scoring.pt").read_bytes()
    (root / "gates.json").write_text(json.dumps({**gates_of(setup), "agents": {"passed": True, "old": 1}}))
    assert train(setup, "agents") == 0
    assert not (root / "translator.json").exists() and not (root / "translator.json.record.json").exists()
    assert not (root / "scores" / "development").exists()
    assert (root / "scores" / "final" / "y.json").read_text() == "{}"
    assert (root / "listener-scoring.pt").read_bytes() == listener_bytes
    assert "old" not in gates_of(setup)["agents"]


def test_a_killed_agents_step_leaves_no_passed_gate(setup, monkeypatch, capsys):
    assert train(setup) == 0
    assert train(setup, "agents") == 0
    assert gates_of(setup)["agents"]["passed"] is True

    def killed(rounds, *, seed, settings):
        raise RuntimeError("killed")

    monkeypatch.setattr(commands, "train_agents", killed)
    with pytest.raises(RuntimeError, match="killed"):
        train(setup, "agents")
    assert "agents" not in gates_of(setup)
    assert "yardstick" in gates_of(setup)
    capsys.readouterr()
    assert train(setup, "translator") == 3
    assert "agents" in capsys.readouterr().err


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


# --- the translator step -----------------------------------------------------------------------------


def canned_calibration() -> dict:
    return {
        "threshold": 2,
        "inventory": ["red", "blue"],
        "cutoffs": {"far": 0.25, "split": 0.5, "close": 0.75},
        "feasible": True,
        "table": [{"threshold": 2, "declined": {"far": 0.0, "split": 0.5, "close": 0.25}}],
    }


@pytest.fixture(scope="module")
def trained_root(tmp_path_factory):
    """A directory with the corpus and the listeners and agents trained on it, made once."""
    base = tmp_path_factory.mktemp("trained")
    corpus = write_corpus(base / "corpus.csv", games_per_part=4)
    patch = pytest.MonkeyPatch()
    patch.setattr(commands, "current_settings", lambda: TINY)
    patch.setattr(commands, "corpus_path", lambda: corpus)
    try:
        for step in ("listeners", "agents"):
            assert train(base / "artifacts", step) == 0
    finally:
        patch.undo()
    return base


def copy_of(source: Path, destination: Path, monkeypatch) -> Path:
    """A private copy of the trained artifacts, with the settings and the corpus patched in."""
    shutil.copytree(source / "artifacts", destination / "artifacts")
    monkeypatch.setattr(commands, "current_settings", lambda: TINY)
    monkeypatch.setattr(commands, "corpus_path", lambda: source / "corpus.csv")
    return destination / "artifacts"


@pytest.fixture
def ready(trained_root, tmp_path, monkeypatch):
    return copy_of(trained_root, tmp_path, monkeypatch)


@pytest.fixture(scope="module")
def translated(trained_root, tmp_path_factory):
    """The translator step run for real, once, on a copy of the trained artifacts."""
    destination = tmp_path_factory.mktemp("translated")
    patch = pytest.MonkeyPatch()
    try:
        artifacts = copy_of(trained_root, destination, patch)
        assert train(artifacts, "translator") == 0
    finally:
        patch.undo()
    return destination


def test_translator_step_needs_both_gates(tmp_path, monkeypatch, trained_root, capsys):
    artifacts = copy_of(trained_root, tmp_path, monkeypatch)
    root = artifacts / "messages"
    calls = []
    monkeypatch.setattr(commands, "calibrate", lambda *args, **kwargs: calls.append(1) or canned_calibration())
    stale = root / "scores" / "development"
    stale.mkdir(parents=True)
    (stale / "x.json").write_text("{}")
    good = gates_of(artifacts)
    for gates, named in (
        ({**good, "agents": {"passed": False}}, "agents"),
        ({"agents": good["agents"]}, "yardstick"),
        ({**good, "yardstick": {"scoring": {"passed": False}}}, "yardstick"),
        ({"yardstick": good["yardstick"]}, "agents"),
    ):
        (root / "gates.json").write_text(json.dumps(gates))
        capsys.readouterr()
        assert train(artifacts, "translator") == 3
        err = capsys.readouterr().err
        assert len(err.splitlines()) == 1 and named in err and "translator refused" in err
        assert not (root / "translator.json").exists()
        assert (stale / "x.json").exists()  # a refusal changes nothing
    assert calls == []
    (root / "gates.json").write_text(json.dumps(good))
    assert train(artifacts, "translator") == 0
    assert calls == [1] and (root / "translator.json").is_file()


def test_the_translator_step_hands_calibrate_the_translators_own_parts(ready, monkeypatch):
    corpus = load_corpus(commands.corpus_path())
    seen = {}

    def spy(dev_rounds, agents, listener, vocabulary, half_a_rounds, train_rounds, *, settings):
        seen.update(
            dev=dev_rounds,
            agents=agents,
            listener=listener,
            vocabulary=vocabulary,
            half_a=half_a_rounds,
            train=train_rounds,
            settings=settings,
        )
        return canned_calibration()

    monkeypatch.setattr(commands, "calibrate", spy)
    assert train(ready, "translator") == 0
    root = ready / "messages"
    assert seen["dev"] == split_rounds(corpus, "development")
    assert seen["half_a"] == split_rounds(corpus, "train", half="A")
    assert seen["train"] == split_rounds(corpus, "train")  # both halves: they feed the direct baseline of the next task
    assert {half_of(r.game) for r in seen["train"]} == {"A", "B"} and {half_of(r.game) for r in seen["half_a"]} == {"A"}
    assert seen["settings"] == TINY
    assert sorted(seen["agents"]) == [0, 1, 2]
    for seed, (speaker, listener) in seen["agents"].items():
        assert isinstance(speaker, Speaker) and isinstance(listener, AgentListener)
        again = load_agents(root / f"agents-seed{seed}.pt", commands.agent_record(seed), settings=TINY, remedy="x")[1]
        assert all(
            torch.equal(a, b) for a, b in zip(listener.state_dict().values(), again.state_dict().values(), strict=True)
        )
    translators, vocabulary = load_listener(
        root / "listener-translator.pt",
        commands.listener_record("translator's listener", 10, "A"),
        settings=TINY,
        remedy="x",
    )
    assert isinstance(seen["listener"], HumanListener) and seen["vocabulary"] == vocabulary
    assert torch.equal(
        seen["listener"].encode_text(["red"]), translators.encode_text(["red"])
    )  # not the scoring listener
    scoring, _ = load_listener(
        root / "listener-scoring.pt", commands.listener_record("scoring listener", 20, "B"), settings=TINY, remedy="x"
    )
    assert not torch.equal(seen["listener"].encode_text(["red"]), scoring.encode_text(["red"]))


def test_translator_json_has_a_record(translated, trained_root):
    root = translated / "artifacts" / "messages"
    stored = json.loads((root / "translator.json.record.json").read_text())
    agents = ",".join(sha256_file(root / f"agents-seed{seed}.pt") for seed in (0, 1, 2))
    assert stored == {
        "part_type": "translator",
        "role": "translator",
        "split": "development",
        "seed": None,
        "number_format": "float32",
        "code_version": code_version(),
        "inputs": {
            "corpus_sha256": pins.CORPUS_SHA256,
            "train_half": "A",
            "listener_sha256": sha256_file(root / "listener-translator.pt"),
            "agents_sha256": agents,
        },
    }
    assert len(agents.split(",")) == 3
    assert sha256_file(root / "listener-translator.pt") not in agents
    result = json.loads((root / "translator.json").read_text())
    assert set(result) == {"threshold", "inventory", "cutoffs", "feasible", "table", "direct_k"}
    assert result["threshold"] in TINY.inventory_grid
    half_a = split_rounds(load_corpus(trained_root / "corpus.csv"), "train", half="A")
    assert result["inventory"] == build_inventory(half_a, result["threshold"])
    expected = commands.translator_record(root)
    assert load_translator(root / "translator.json", expected, remedy="x") == result
    assert not list(root.glob(".*.tmp"))


def test_the_translator_step_prints_its_choice(trained_root, tmp_path, monkeypatch, capsys):
    artifacts = copy_of(trained_root, tmp_path, monkeypatch)
    monkeypatch.setattr(commands, "calibrate", lambda *args, **kwargs: canned_calibration())
    capsys.readouterr()
    assert train(artifacts, "translator") == 0
    captured = capsys.readouterr()
    assert "translator" in captured.out and "T=2" in captured.out and "2 descriptions" in captured.out
    assert captured.err == ""
    infeasible = {**canned_calibration(), "feasible": False}
    monkeypatch.setattr(commands, "calibrate", lambda *args, **kwargs: infeasible)
    assert train(artifacts, "translator") == 0
    captured = capsys.readouterr()
    assert "decline" in captured.err and len(captured.err.splitlines()) == 1


def test_translator_json_from_another_listener_is_refused(translated, tmp_path, monkeypatch):
    artifacts = copy_of(translated, tmp_path, monkeypatch)
    root = artifacts / "messages"
    expected = commands.translator_record(root)
    load_translator(root / "translator.json", expected, remedy="x")  # fine as it stands
    shutil.copy(root / "listener-scoring.pt", root / "listener-translator.pt")  # a listener from the other half
    with pytest.raises(RecordError, match=r"inputs\.listener_sha256"):
        load_translator(root / "translator.json", commands.translator_record(root), remedy="x")


def test_translator_json_from_other_agents_is_refused(translated, tmp_path, monkeypatch):
    artifacts = copy_of(translated, tmp_path, monkeypatch)
    root = artifacts / "messages"
    shutil.copy(root / "agents-seed0.pt", root / "agents-seed1.pt")
    with pytest.raises(RecordError, match=r"inputs\.agents_sha256"):
        load_translator(root / "translator.json", commands.translator_record(root), remedy="x")


def test_translator_json_without_its_record_or_with_another_part_type_is_refused(translated, tmp_path, monkeypatch):
    artifacts = copy_of(translated, tmp_path, monkeypatch)
    root = artifacts / "messages"
    expected = commands.translator_record(root)
    (root / "translator.json.record.json").unlink()
    with pytest.raises(RecordError, match="no stored record"):
        load_translator(root / "translator.json", expected, remedy="x")
    (root / "translator.json").unlink()
    with pytest.raises(RecordError, match="missing"):
        load_translator(root / "translator.json", expected, remedy="x")


def test_translator_step_with_a_part_from_the_other_half_stops_before_changing_anything(ready, monkeypatch, capsys):
    root = ready / "messages"
    monkeypatch.setattr(commands, "calibrate", lambda *args, **kwargs: canned_calibration())
    assert train(ready, "translator") == 0
    first = (root / "translator.json").read_text()
    stale = root / "scores" / "development"
    stale.mkdir(parents=True)
    (stale / "x.json").write_text("{}")
    path = root / "listener-translator.pt.record.json"
    stored = json.loads(path.read_text())
    stored["inputs"]["train_half"] = "B"
    path.write_text(json.dumps(stored))
    capsys.readouterr()
    assert train(ready, "translator") == 3
    err = capsys.readouterr().err
    assert len(err.splitlines()) == 1 and "train_half" in err and "listener-translator.pt" in err
    assert err.rstrip().endswith("Run: neuralese messages train --step listeners")
    assert (stale / "x.json").exists() and (root / "translator.json").read_text() == first


def test_translator_step_with_a_missing_agent_names_the_agents_step(ready, monkeypatch, capsys):
    (ready / "messages" / "agents-seed1.pt.record.json").unlink()
    monkeypatch.setattr(commands, "calibrate", lambda *args, **kwargs: canned_calibration())
    assert train(ready, "translator") == 3
    err = capsys.readouterr().err
    assert "agents-seed1.pt" in err and "no stored record" in err and err.rstrip().endswith("--step agents")


def test_translator_step_removes_stale_scores_and_the_old_translator_before_calibrating(ready, monkeypatch):
    root = ready / "messages"
    (root / "scores" / "development").mkdir(parents=True)
    (root / "scores" / "development" / "x.json").write_text("{}")
    (root / "scores" / "final").mkdir(parents=True)
    (root / "scores" / "final" / "y.json").write_text("{}")
    (root / "translator.json").write_text("{}")
    (root / "translator.json.record.json").write_text("{}")
    gates_before = gates_of(ready)

    def killed(*args, **kwargs):
        raise RuntimeError("killed")

    monkeypatch.setattr(commands, "calibrate", killed)
    with pytest.raises(RuntimeError, match="killed"):
        train(ready, "translator")
    assert not (root / "scores" / "development").exists()
    assert not (root / "translator.json").exists() and not (root / "translator.json.record.json").exists()
    assert (root / "scores" / "final" / "y.json").read_text() == "{}"
    assert gates_of(ready) == gates_before  # the translator has no gate of its own
    assert not list(root.glob(".*.tmp"))


def test_translator_json_is_replaced_atomically_and_its_record_comes_last(ready, monkeypatch):
    root = ready / "messages"
    monkeypatch.setattr(commands, "calibrate", lambda *args, **kwargs: canned_calibration())
    replaced, order = [], []
    real_replace, real_write = commands.os.replace, commands.records.write_record

    def spy_replace(source, target):
        if Path(target).name == "translator.json":
            replaced.append(Path(source).parent == Path(target).parent)
            order.append(("json", (root / "translator.json.record.json").exists()))
        return real_replace(source, target)

    def spy_write(artifact, record):
        if Path(artifact).name == "translator.json":
            order.append(("record", (root / "translator.json").exists()))
        return real_write(artifact, record)

    monkeypatch.setattr(commands.os, "replace", spy_replace)
    monkeypatch.setattr(commands.records, "write_record", spy_write)
    assert train(ready, "translator") == 0
    assert replaced == [True]  # a temporary file in the same folder, moved into place
    assert order == [
        ("json", False),
        ("record", True),
    ]  # no old record beside the new file; the record is written after it
    assert not list(root.glob(".*.tmp"))
    assert json.loads((root / "translator.json").read_text()) == canned_calibration()


# --- the score command ---------------------------------------------------------------------------------


def score_cmd(artifacts: Path, *flags: str) -> int:
    return cli.main(["messages", "score", "--artifacts", str(artifacts), *flags])


@pytest.fixture
def scorable(translated, trained_root, tmp_path, monkeypatch):
    """A private copy of the artifacts after the translator step, with the settings and the corpus patched in."""
    shutil.copytree(translated / "artifacts", tmp_path / "artifacts")
    monkeypatch.setattr(commands, "current_settings", lambda: TINY)
    monkeypatch.setattr(commands, "corpus_path", lambda: trained_root / "corpus.csv")
    return tmp_path / "artifacts"


def stub_score(monkeypatch, calls=None):
    """Replace score_split by one that returns hand-made records of the split asked for."""
    from tests.test_messages_score import stub_records, verdict_of

    def fake(split, *args, **kwargs):
        if calls is not None:
            calls.append((split, args, kwargs))
        records = stub_records(split=split)
        return records, verdict_of(records)

    monkeypatch.setattr(commands, "score_split", fake)


def tree_bytes(directory: Path) -> dict:
    return {str(p.relative_to(directory)): p.read_bytes() for p in sorted(directory.rglob("*")) if p.is_file()}


def test_score_parses_final_json_and_artifacts():
    parser, _ = cli._build_parser()
    default = parser.parse_args(["messages", "score"])
    assert (default.group, default.action, default.handler) == ("messages", "score", "run_score")
    assert (default.final, default.json, default.artifacts) == (False, False, "artifacts")
    given = parser.parse_args(["messages", "score", "--final", "--json", "--artifacts", "out"])
    assert (given.final, given.json, given.artifacts) == (True, True, "out")


def test_score_refuses_without_gates_or_translator(scorable, monkeypatch, capsys):
    root = scorable / "messages"
    calls = []
    stub_score(monkeypatch, calls)
    stale = root / "scores" / "development"
    stale.mkdir(parents=True)
    (stale / "x.json").write_text("{}")
    good = gates_of(scorable)
    for gates, named in (
        ({**good, "agents": {"passed": False}}, "agents"),
        ({"agents": good["agents"]}, "yardstick"),
        ({**good, "yardstick": {"scoring": {"passed": False}}}, "yardstick"),
        ({"yardstick": good["yardstick"]}, "agents"),
        ({}, "yardstick"),
    ):
        (root / "gates.json").write_text(json.dumps(gates))
        capsys.readouterr()
        for flags in ((), ("--final",)):
            assert score_cmd(scorable, *flags) == 3
            err = capsys.readouterr().err
            assert (
                len(err.splitlines()) == 1
                and "score refused" in err
                and named in err
                and "neuralese messages train" in err
            )
        assert (stale / "x.json").read_text() == "{}" and not (root / "scores" / "final").exists()
    (root / "gates.json").write_text(json.dumps(good))
    translator = (root / "translator.json").read_bytes()
    (root / "translator.json").unlink()
    assert score_cmd(scorable) == 3
    err = capsys.readouterr().err
    assert len(err.splitlines()) == 1 and "translator.json" in err and "--step translator" in err
    (root / "translator.json.record.json").rename(root / "moved.json")
    (root / "translator.json").write_bytes(translator)
    assert score_cmd(scorable) == 3  # a result with no record
    assert "no stored record" in capsys.readouterr().err
    assert calls == [] and (stale / "x.json").read_text() == "{}"


def test_score_with_a_part_from_another_half_stops_with_the_stored_record_message(scorable, monkeypatch, capsys):
    root = scorable / "messages"
    calls = []
    stub_score(monkeypatch, calls)
    shutil.copy(root / "listener-scoring.pt", root / "listener-translator.pt")
    assert score_cmd(scorable) == 3
    err = capsys.readouterr().err
    assert len(err.splitlines()) == 1 and "listener_sha256" in err and "Run:" in err
    assert calls == []


def test_score_end_to_end_on_the_synthetic_corpus(scorable, trained_root, capsys):
    # the fixture is `train --step all` (listeners, agents, translator) on the tiny settings; the score step runs for real
    root = scorable / "messages"
    capsys.readouterr()
    assert score_cmd(scorable) == 0  # whatever the verdict
    out = capsys.readouterr().out
    assert out.splitlines()[0] in ("PASS", "FAIL")
    development = root / "scores" / "development"
    names = sorted(p.name for p in development.iterdir())
    assert len(names) == 17 and "verdict.json" in names
    assert "messages_transfer_agree_close.json" in names and "messages_in_round_target_far.json" in names
    verdict = json.loads((development / "verdict.json").read_text())
    assert verdict["split"] == "development" and verdict["translator_sha256"] == sha256_file(root / "translator.json")
    assert verdict["passed"] == (out.splitlines()[0] == "PASS")
    for name in names:
        if name != "verdict.json":
            record = json.loads((development / name).read_text())
            assert record["split"] == "development" and record["what"].replace("/", "_") + ".json" == name
            assert set(record["model"]) == {
                "agents",
                "translator_listener",
                "scoring_listener",
                "translator",
                "scoring_listener_sha256",
            }
            assert [part["seed"] for part in record["model"]["agents"]] == [0, 1, 2]
            assert record["model"]["scoring_listener"]["inputs"]["train_half"] == "B"
            assert record["model"]["translator_listener"]["inputs"]["train_half"] == "A"
            assert record["model"]["translator"] == dataclasses.asdict(commands.translator_record(root))
    for what in verdict["deciding"]:
        assert f"translator ({what}, development," in out  # each deciding record's report, comparisons beneath it
    assert not (root / "scores" / "final").exists()
    assert not [p for p in (root / "scores").iterdir() if p.name != "development"]  # no temporary sibling


def test_score_json_prints_one_object_with_the_verdict_and_the_records(scorable, capsys):
    capsys.readouterr()
    assert score_cmd(scorable, "--json") == 0
    document = json.loads(capsys.readouterr().out)
    assert set(document) == {"verdict", "records"}
    assert len(document["records"]) == 16 and document["verdict"]["split"] == "development"
    development = scorable / "messages" / "scores" / "development"
    for record in document["records"]:
        assert record == json.loads((development / (record["what"].replace("/", "_") + ".json")).read_text())
    assert document["verdict"] == json.loads((development / "verdict.json").read_text())


def test_score_replaces_the_development_folder(scorable, monkeypatch):
    stub_score(monkeypatch)
    development = scorable / "messages" / "scores" / "development"
    development.mkdir(parents=True)
    (development / "stale.json").write_text("{}")
    assert score_cmd(scorable) == 0
    assert not (development / "stale.json").exists() and len(list(development.iterdir())) == 17


def test_score_hands_score_split_the_translators_parts_and_the_scoring_listener(scorable, trained_root, monkeypatch):
    calls = []
    stub_score(monkeypatch, calls)
    root = scorable / "messages"
    assert score_cmd(scorable) == 0
    ((split, args, kwargs),) = calls
    (
        _corpus,
        agents,
        translator_listener,
        _translator_vocabulary,
        scoring_listener,
        _scoring_vocabulary,
        translator,
        sha,
        parts,
    ) = args
    assert split == "development" and kwargs == {"settings": TINY}
    assert sorted(agents) == [0, 1, 2] and sha == sha256_file(root / "translator.json")
    assert translator == json.loads((root / "translator.json").read_text())
    translators, _ = load_listener(
        root / "listener-translator.pt",
        commands.listener_record("translator's listener", 10, "A"),
        settings=TINY,
        remedy="x",
    )
    scoring, _ = load_listener(
        root / "listener-scoring.pt", commands.listener_record("scoring listener", 20, "B"), settings=TINY, remedy="x"
    )
    assert torch.equal(translator_listener.encode_text(["red"]), translators.encode_text(["red"]))
    assert torch.equal(scoring_listener.encode_text(["red"]), scoring.encode_text(["red"]))
    assert not torch.equal(translator_listener.encode_text(["red"]), scoring_listener.encode_text(["red"]))
    assert list(parts) == ["agents", "translator_listener", "scoring_listener", "translator", "scoring_listener_sha256"]

    def stored(name):  # the .record.json beside the part, as it is on disk
        return json.loads((root / f"{name}.record.json").read_text())

    assert parts["translator"] == stored("translator.json")
    assert parts["translator_listener"] == stored("listener-translator.pt")
    assert parts["scoring_listener"] == stored("listener-scoring.pt")
    assert parts["agents"] == [stored(f"agents-seed{s}.pt") for s in (0, 1, 2)]
    assert parts["scoring_listener_sha256"] == sha256_file(root / "listener-scoring.pt")


def test_score_records_stamp_the_stored_part_records(scorable, trained_root):
    root = scorable / "messages"
    path = root / "listener-scoring.pt.record.json"
    stored = json.loads(path.read_text())
    assert stored["code_version"] != "0000000"
    path.write_text(json.dumps({**stored, "code_version": "0000000"}))
    assert score_cmd(scorable) == 0
    development = root / "scores" / "development"
    for record_file in development.glob("messages_*.json"):
        model = json.loads(record_file.read_text())["model"]
        assert model["scoring_listener"]["code_version"] == "0000000"  # the stored stamp, not this run's
        assert model["translator_listener"]["code_version"] == code_version()


def test_score_shows_each_stale_part_warning_once(scorable):
    root = scorable / "messages"
    parts = [f"agents-seed{seed}.pt" for seed in TINY.agent_seeds] + [
        "listener-translator.pt",
        "listener-scoring.pt",
        "translator.json",
    ]
    for name in parts:  # every stored part is stamped as made by another version of the code
        path = root / f"{name}.record.json"
        path.write_text(json.dumps({**json.loads(path.read_text()), "code_version": "0000000"}))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert score_cmd(scorable) == 0
    # a part's loader warns once; reading its stored record again for the verdict's stamp must not warn a second time
    stale = [
        str(w.message).split(": made by code version")[0]
        for w in caught
        if issubclass(w.category, records.RecordWarning)
    ]
    assert sorted(stale) == sorted(str(root / name) for name in parts)


def test_final_twice_is_refused_before_computing(scorable, monkeypatch, capsys):
    calls = []
    stub_score(monkeypatch, calls)
    root = scorable / "messages"
    assert score_cmd(scorable, "--final") == 0
    assert [call[0] for call in calls] == ["test"]  # --final scores the test split
    final = root / "scores" / "final"
    assert len(list(final.iterdir())) == 17 and not (root / "scores" / "development").exists()
    before = tree_bytes(final)
    capsys.readouterr()
    with pytest.raises(FinalExistsError):
        commands._score(root, final=True, as_json=False)
    assert score_cmd(scorable, "--final") == 3
    err = capsys.readouterr().err
    assert len(err.splitlines()) == 1 and "final" in err and "already exists" in err
    assert len(calls) == 1  # score_split was not called again
    assert tree_bytes(final) == before
    assert [p.name for p in (root / "scores").iterdir()] == ["final"]
    assert score_cmd(scorable) == 0  # development scoring is still allowed
    assert tree_bytes(final) == before


def test_final_is_refused_before_anything_is_loaded(scorable, monkeypatch):
    root = scorable / "messages"
    (root / "scores" / "final").mkdir(parents=True)

    def boom(*args, **kwargs):
        raise AssertionError("loaded or computed")

    for name in ("load_corpus", "load_listener", "load_agents", "score_split"):
        monkeypatch.setattr(commands, name, boom)
    with pytest.raises(FinalExistsError):
        commands._score(root, final=True, as_json=False)


def test_final_scores_the_test_split_for_real(scorable, capsys):
    root = scorable / "messages"
    assert score_cmd(scorable, "--final") == 0
    final = root / "scores" / "final"
    names = sorted(p.name for p in final.iterdir())
    assert len(names) == 17 and "verdict.json" in names and "messages_transfer_target_split.final.json" in names
    record = json.loads((final / "messages_transfer_agree_all.final.json").read_text())
    corpus = load_corpus(commands.corpus_path())
    assert record["split"] == "test" and record["n_items"] == len(split_rounds(corpus, "test"))
    assert json.loads((final / "verdict.json").read_text())["split"] == "test"
    assert score_cmd(scorable, "--final") == 3


# --- the translate command -----------------------------------------------------------------------------

FAR = {"colours": [[10, 80, 50], [130, 80, 50], [250, 80, 50]], "target": 0}
SPLIT = {"colours": [[10, 80, 50], [20, 80, 50], [200, 80, 50]], "target": 0}
CLOSE = {"colours": [[10, 80, 50], [18, 80, 50], [26, 80, 50]], "target": 0}
NO_CONDITION = {"colours": [[10, 80, 50], [22, 80, 50], [34, 80, 50]], "target": 0}  # 10.43, 24.95 and 14.51 apart
VECTOR = [0.5, -1.0, 2.0, 0.25]  # TINY.message_width is 4


def translate_cmd(artifacts: Path, *flags: str) -> int:
    return cli.main(["messages", "translate", "--artifacts", str(artifacts), *flags])


def with_round(round_json, *flags: str) -> tuple[str, ...]:
    return ("--round", json.dumps(round_json), *flags)


def canonical(round_json) -> str:
    return json.dumps(round_json, sort_keys=True, separators=(",", ":"))


def write_verdict(artifacts: Path, which: str, *, sha: str | None = None, passed: bool = True, value: float = 0.9137):
    """scores/<which>/verdict.json made from the stub records, for the translator.json now in `artifacts` unless `sha` says otherwise."""
    from tests.test_messages_score import stub_records, verdict_of

    root = artifacts / "messages"
    split = "test" if which == "final" else "development"
    failing = () if passed else ("messages/transfer/target/close",)
    verdict = dataclasses.replace(
        verdict_of(stub_records(failing, split=split, value=value)),
        split=split,
        translator_sha256=sha or sha256_file(root / "translator.json"),
    )
    folder = root / "scores" / which
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "verdict.json").write_text(json.dumps(dataclasses.asdict(verdict)))
    return verdict


def run_translate(artifacts: Path, capsys, *flags: str) -> tuple[int, str, str]:
    capsys.readouterr()
    code = translate_cmd(artifacts, *flags)
    out, err = capsys.readouterr()
    return code, out, err


def one_line_error(code: int, out: str, err: str) -> str:
    assert code == 2
    assert out == ""
    assert err.count("\n") == 1 and "Traceback" not in err
    return err.strip()


def test_translate_round_prints_english_closeness_and_not_yet_scored(scorable, capsys):
    code, out, err = run_translate(scorable, capsys, *with_round(FAR))
    assert (code, err) == (0, "")
    lines = out.splitlines()
    assert [line.split(":")[0] for line in lines[:4]] == ["english", "closeness", "condition", "seed"]
    translator = json.loads((scorable / "messages" / "translator.json").read_text())
    english = lines[0].split(": ", 1)[1]
    assert english == "nothing readable" or english in translator["inventory"]
    assert float(lines[1].split(": ")[1]) >= 0.0
    assert lines[2] == "condition: far" and lines[3] == "seed: 0"
    assert lines[4] == "score: not yet scored"
    assert len(lines) == 5


def test_translate_matches_with_the_translators_listener(scorable, monkeypatch, capsys):
    loads = []
    real_load = commands.load_listener

    def spy(path, expected, **kwargs):
        loads.append((Path(path).name, expected))
        return real_load(path, expected, **kwargs)

    monkeypatch.setattr(commands, "load_listener", spy)
    code, _, err = run_translate(scorable, capsys, *with_round(FAR))
    assert (code, err) == (0, "")
    assert loads == [
        (
            "listener-translator.pt",
            commands.listener_record("translator's listener", TINY.translator_listener_seed, "A"),
        )
    ]


def test_translate_declined_vector_prints_nothing_readable(scorable, capsys):
    translator_path = scorable / "messages" / "translator.json"
    translator = json.loads(translator_path.read_text())
    translator["cutoffs"] = {c: -1.0 for c in translator["cutoffs"]}  # a divergence is never below -1
    translator_path.write_text(
        json.dumps(translator)
    )  # the record holds the hashes of the upstream parts, not of this file
    code, out, err = run_translate(scorable, capsys, *with_round(FAR), "--json")
    assert (code, err) == (0, "")
    shown = json.loads(out)
    assert shown["english"] is None and shown["declined"] is True
    code, out, _ = run_translate(scorable, capsys, *with_round(FAR))
    assert out.splitlines()[0] == "english: nothing readable"


def test_translate_vector_needs_a_round(scorable, capsys):
    code, out, err = run_translate(scorable, capsys, "--vector", json.dumps(VECTOR))
    assert one_line_error(code, out, err) == (
        "a vector needs its round: without one, real messages could not be told from random vectors on development"
    )
    code, out, err = run_translate(scorable, capsys)  # neither
    assert "--round" in one_line_error(code, out, err)


def test_translate_vector_with_a_round_uses_the_vector(scorable, monkeypatch, capsys):
    from neuralese.messages.agents import Speaker

    def refuse(self, *args, **kwargs):
        raise AssertionError("the speaker must not be called when a vector is given")

    seen = []
    real = commands.translate_vector

    def spy(vector, contexts, cutoff, *rest, **kwargs):
        seen.append((vector, contexts, cutoff))
        return real(vector, contexts, cutoff, *rest, **kwargs)

    monkeypatch.setattr(Speaker, "forward", refuse)
    monkeypatch.setattr(commands, "translate_vector", spy)
    code, out, err = run_translate(scorable, capsys, *with_round(SPLIT, "--vector", json.dumps(VECTOR)))
    assert (code, err) == (0, "")
    ((vector, contexts, cutoff),) = seen
    assert vector.dtype == torch.float32 and vector.tolist() == VECTOR
    assert len(contexts) == TINY.translate_contexts
    assert sorted(contexts[0].colours) == sorted(tuple(c) for c in SPLIT["colours"])  # the given round comes first
    assert contexts[0].colours[contexts[0].target] == (10, 80, 50)
    translator = json.loads((scorable / "messages" / "translator.json").read_text())
    assert cutoff == translator["cutoffs"]["split"]
    assert "condition: split" in out


def test_translate_runs_at_the_pinned_thread_count(scorable, monkeypatch, capsys):
    monkeypatch.setattr(commands, "current_settings", lambda: dataclasses.replace(TINY, compute_threads=3))
    counts = []
    real = commands.translate_vector

    def spy(*args, **kwargs):
        counts.append(torch.get_num_threads())
        return real(*args, **kwargs)

    monkeypatch.setattr(commands, "translate_vector", spy)
    before = torch.get_num_threads()
    code, _out, err = run_translate(scorable, capsys, *with_round(FAR))
    assert (code, err) == (0, "")
    assert counts and set(counts) == {3}
    assert torch.get_num_threads() == before


def test_translate_runs_the_speaker_at_the_pinned_thread_count(scorable, monkeypatch, capsys):
    from neuralese.messages.agents import Speaker

    monkeypatch.setattr(commands, "current_settings", lambda: dataclasses.replace(TINY, compute_threads=3))
    counts = []
    real = Speaker.forward

    def spy(self, colours, target):
        counts.append(torch.get_num_threads())
        return real(self, colours, target)

    monkeypatch.setattr(Speaker, "forward", spy)
    before = torch.get_num_threads()
    torch.set_num_threads(
        2
    )  # the caller's count is not the pinned 3, so "inside the pin" cannot be the caller's own count
    try:
        code, _out, err = run_translate(
            scorable, capsys, *with_round(FAR)
        )  # no --vector: the speaker produces the message
        assert (code, err) == (0, "")
        assert counts == [3]  # one speaker call, made inside the pin
        assert torch.get_num_threads() == 2  # the caller's count is back
    finally:
        torch.set_num_threads(before)


def test_translate_without_a_vector_gives_the_speaker_the_round_in_its_keyed_order(scorable, monkeypatch, capsys):
    from neuralese.messages.agents import Speaker
    from neuralese.messages.contexts import Context, shuffled

    heard = []
    real = Speaker.forward

    def spy(self, colours, target):
        heard.append((colours.tolist(), target.tolist()))
        return real(self, colours, target)

    monkeypatch.setattr(Speaker, "forward", spy)
    assert run_translate(scorable, capsys, *with_round(CLOSE))[0] == 0
    expected = shuffled(Context(tuple(tuple(c) for c in CLOSE["colours"]), 0), "speaker:" + canonical(CLOSE))
    assert heard == [([[list(c) for c in expected.colours]], [expected.target])]


def test_translate_generates_the_other_contexts_from_the_canonical_round_key(scorable, monkeypatch, capsys):
    from neuralese.messages.contexts import generate_context, key_generator

    seen = []
    real = commands.translate_vector

    def spy(vector, contexts, *rest, **kwargs):
        seen.append(contexts)
        return real(vector, contexts, *rest, **kwargs)

    monkeypatch.setattr(commands, "translate_vector", spy)
    reordered = (
        '{"target": 0, "colours": [[10, 80, 50], [130, 80, 50], [250, 80, 50]]}'  # the same round, another spelling
    )
    assert run_translate(scorable, capsys, "--round", reordered)[0] == 0
    generator = key_generator("translate:" + canonical(FAR))
    wanted = [
        generate_context((10, 80, 50), "far", generator, settings=TINY) for _ in range(TINY.translate_contexts - 1)
    ]
    assert seen[0][1:] == wanted


def test_translate_shuffles_the_round_context_by_its_own_key(scorable, monkeypatch, capsys):
    from neuralese.messages.contexts import Context, shuffled

    seen = []
    real = commands.translate_vector

    def spy(vector, contexts, *rest, **kwargs):
        seen.append(contexts)
        return real(vector, contexts, *rest, **kwargs)

    monkeypatch.setattr(commands, "translate_vector", spy)
    assert run_translate(scorable, capsys, *with_round(FAR))[0] == 0
    colours = tuple(tuple(c) for c in FAR["colours"])
    plain = Context(colours, FAR["target"])
    expected = shuffled(plain, "round:" + canonical(FAR))
    # the key is chosen so that the three readings differ: a later change cannot make them coincide silently
    assert expected != plain
    assert expected != shuffled(plain, "round:")
    assert seen[0][0] == expected
    assert seen[0][0] != plain and seen[0][0] != shuffled(plain, "round:")


def test_translate_shows_development_then_final_score(scorable, capsys):
    write_verdict(scorable, "development", value=0.9137)
    code, out, err = run_translate(scorable, capsys, *with_round(FAR))
    assert (code, err) == (0, "")
    score_lines = out.splitlines()[4:]
    assert score_lines[0] == "score (development): PASS"
    assert len(score_lines) == 5  # the heading and one line for each of the four deciding cells
    verdict = json.loads((scorable / "messages" / "scores" / "development" / "verdict.json").read_text())
    for what, line in zip(verdict["deciding"], score_lines[1:], strict=True):
        cell = verdict["cells"][what]
        place, measure, condition = what.split("/")[1:]
        assert f"{place} {measure} on {condition}" in line
        assert f"translator {cell['translator']:.3f}" in line
        assert f"{cell['best_baseline']} {cell['best_baseline_value']:.3f}" in line
        assert f"{cell['best_control']} {cell['best_control_value']:.3f}" in line
    write_verdict(scorable, "final", value=0.8213, passed=False)
    code, out, _ = run_translate(scorable, capsys, *with_round(FAR))
    score_lines = out.splitlines()[4:]
    assert score_lines[0] == "score (test): FAIL"
    assert "translator 0.821" in score_lines[1] and "translator 0.914" not in out


def test_translate_rejects_a_triple_with_no_condition(scorable, capsys):
    message = one_line_error(*run_translate(scorable, capsys, *with_round(NO_CONDITION)))
    for distance in ("10.43", "24.95", "14.51"):
        assert distance in message
    assert "none of far, split or close" in message


@pytest.mark.parametrize("target", [1, 2])
def test_close_target_message_when_target_index_is_above_the_other(scorable, capsys, target):
    # NO_CONDITION's pairs are 10.43 (colours 0, 1), 24.95 (colours 0, 2) and 14.51 (colours 1, 2) apart, as the test above
    # shows for target 0. For a target above the other colour the message must still read the pair as (low, high).
    # target 1: first=0, second=2: the target is 10.43 from colour 0 and 14.51 from colour 2; colours 0 and 2 are 24.95 apart.
    # target 2: first=0, second=1: the target is 24.95 from colour 0 and 14.51 from colour 1; colours 0 and 1 are 10.43 apart.
    round_ = {**NO_CONDITION, "target": target}
    expected = {
        1: "the target (colour 1) is 10.43 from colour 0 and 14.51 from colour 2, and colours 0 and 2 are 24.95 apart",
        2: "the target (colour 2) is 24.95 from colour 0 and 14.51 from colour 1, and colours 0 and 1 are 10.43 apart",
    }[target]
    message = one_line_error(*run_translate(scorable, capsys, *with_round(round_)))
    assert message == f"{expected}: none of far, split or close (close is below 20)"


def test_translate_refuses_distinct_colours_closer_than_the_floor(scorable, capsys):
    # Hue 10 and hue 12 at saturation 50, lightness 50 are two different colours (the test above has the exact repeat) but a
    # 2-degree hue step is a just-noticeable difference (CIEDE2000 of order 1): above 0 and well under the 3.5 floor.
    assert TINY.same_colour_below == 3.5
    close_pair = {"colours": [[10, 50, 50], [12, 50, 50], [130, 50, 50]], "target": 0}
    message = one_line_error(*run_translate(scorable, capsys, *with_round(close_pair)))
    prefix = "colours 0 and 1 ([10, 50, 50] and [12, 50, 50]) are "
    suffix = " apart in CIEDE2000; at least 3.5 is needed to tell two colours apart"
    assert message.startswith(prefix) and message.endswith(suffix)
    apart = message[len(prefix) : -len(suffix)]
    assert apart != "0.00" and 0.0 < float(apart) < 3.5


def test_translate_context_error_is_exit_2(scorable, monkeypatch, capsys):
    def fail(*args, **kwargs):
        raise ContextError("no far context for target (10, 80, 50) within 5 candidates")

    monkeypatch.setattr(commands, "generate_context", fail)
    message = one_line_error(*run_translate(scorable, capsys, *with_round(FAR)))
    assert message == "no far context for target (10, 80, 50) within 5 candidates"


def test_translate_rejects_repeated_colours_and_other_lightness(scorable, capsys):
    repeated = {"colours": [[10, 50, 50], [10, 50, 50], [200, 50, 50]], "target": 0}
    greys = {"colours": [[10, 0, 50], [200, 0, 50], [120, 80, 50]], "target": 2}
    lighter = {"colours": [[10, 80, 40], [130, 80, 50], [250, 80, 50]], "target": 0}
    message = one_line_error(*run_translate(scorable, capsys, *with_round(repeated)))
    assert "colours 0 and 1" in message and "0.00" in message and "3.5" in message
    message = one_line_error(*run_translate(scorable, capsys, *with_round(greys)))
    assert "colours 0 and 1" in message and "0.00" in message
    message = one_line_error(*run_translate(scorable, capsys, *with_round(lighter)))
    assert "lightness" in message and "50" in message and "40" in message


@pytest.mark.parametrize(
    ("flags", "reason"),
    [
        (
            (
                "--round",
                '{"colours": [[10, 80, 50]',
            ),
            "not valid JSON",
        ),
        (("--round", "[1, 2]"), "object"),
        (("--round", json.dumps({"colours": FAR["colours"]})), "exactly"),
        (("--round", json.dumps({**FAR, "extra": 1})), "exactly"),
        (("--round", json.dumps({"colours": FAR["colours"][:2], "target": 0})), "three"),
        (("--round", json.dumps({"colours": [[10, 80], [130, 80, 50], [250, 80, 50]], "target": 0})), "three"),
        (("--round", json.dumps({"colours": "red", "target": 0})), "three"),
        (("--round", json.dumps({"colours": [[10.5, 80, 50], [130, 80, 50], [250, 80, 50]], "target": 0})), "integer"),
        (("--round", json.dumps({"colours": [[10.0, 80, 50], [130, 80, 50], [250, 80, 50]], "target": 0})), "integer"),
        (("--round", json.dumps({"colours": [[True, 80, 50], [130, 80, 50], [250, 80, 50]], "target": 0})), "integer"),
        (("--round", json.dumps({"colours": FAR["colours"], "target": True})), "integer"),
        (("--round", json.dumps({"colours": FAR["colours"], "target": 1.0})), "integer"),
        (("--round", json.dumps({"colours": [[400, 80, 50], [130, 80, 50], [250, 80, 50]], "target": 0})), "hue"),
        (("--round", json.dumps({"colours": [[-1, 80, 50], [130, 80, 50], [250, 80, 50]], "target": 0})), "hue"),
        (
            ("--round", json.dumps({"colours": [[10, 101, 50], [130, 80, 50], [250, 80, 50]], "target": 0})),
            "saturation",
        ),
        (("--round", json.dumps({"colours": FAR["colours"], "target": 3})), "target"),
        (("--round", json.dumps({"colours": FAR["colours"], "target": -1})), "target"),
        (("--round", json.dumps(FAR), "--seed", "7"), "seed 7"),
        (("--round", json.dumps(FAR), "--seed", "-1"), "seed -1"),
        (("--round", json.dumps(FAR), "--vector", "[1, 2, 3]"), "4 numbers"),
        (("--round", json.dumps(FAR), "--vector", "[1, 2, 3, 4, 5]"), "4 numbers"),
        (("--round", json.dumps(FAR), "--vector", "[1, NaN, 0, 0]"), "finite"),
        (("--round", json.dumps(FAR), "--vector", "[1, Infinity, 0, 0]"), "finite"),
        (("--round", json.dumps(FAR), "--vector", "[1, 1e999, 0, 0]"), "finite"),
        (("--round", json.dumps(FAR), "--vector", "[1, 1e300, 0, 0]"), "finite"),
        (("--round", json.dumps(FAR), "--vector", "[1, " + "9" * 400 + ", 0, 0]"), "finite"),
        (("--round", json.dumps(FAR), "--vector", "[1, true, 0, 0]"), "number"),
        (("--round", json.dumps(FAR), "--vector", '[1, "2", 0, 0]'), "number"),
        (("--round", json.dumps(FAR), "--vector", "[1, 2, 3, 4"), "not valid JSON"),
        (("--round", json.dumps(FAR), "--vector", '{"a": 1}'), "list"),
    ],
)
def test_translate_rejects_bad_vectors_and_rounds(scorable, capsys, flags, reason):
    message = one_line_error(*run_translate(scorable, capsys, *flags))
    assert reason in message


@pytest.mark.parametrize(
    ("colour", "reason"),
    [
        ([359, 80, 50], None),  # the largest hue (HUE_MAX is 359) is in range
        (
            [10, -1, 50],
            "the saturation of colour 0 is -1; a saturation is 0 to 100",
        ),  # one below the smallest saturation is not
    ],
)
def test_translate_vector_bounds_at_the_exact_edges(scorable, capsys, colour, reason):
    # colour 0 is the target; hue 359 is 131 and 109 degrees from hues 130 and 250, so the round is "far" when it is valid
    given = {"colours": [colour, [130, 80, 50], [250, 80, 50]], "target": 0}
    if reason is None:
        code, out, err = run_translate(scorable, capsys, *with_round(given))
        assert (code, err) == (0, "") and "condition: far" in out
    else:
        assert one_line_error(*run_translate(scorable, capsys, *with_round(given))) == reason


@pytest.mark.parametrize("flags", [(), ("--json",)])
def test_translate_a_vector_too_large_to_match_is_an_input_error(scorable, capsys, flags):
    huge = json.dumps([3e38, -3e38, *[3e38] * (TINY.message_width - 2)])  # finite in float32, but its beliefs are NaN
    message = one_line_error(*run_translate(scorable, capsys, *with_round(FAR, "--vector", huge, *flags)))
    assert message == "the vector gives no finite closeness: its entries are too large to match"


def test_translate_checks_the_input_before_loading_anything(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(commands, "current_settings", lambda: TINY)
    message = one_line_error(*run_translate(tmp_path / "nothing", capsys, *with_round(NO_CONDITION)))
    assert "none of far, split or close" in message  # not "translator.json is missing"


def test_translate_json_has_the_same_fields(scorable, capsys):
    code, out, err = run_translate(scorable, capsys, *with_round(SPLIT, "--seed", "1", "--json"))
    assert (code, err) == (0, "")
    shown = json.loads(out)
    assert set(shown) == {"english", "declined", "closeness", "condition", "seed", "score"}
    assert isinstance(shown["declined"], bool) and isinstance(shown["closeness"], float)
    assert (shown["condition"], shown["seed"], shown["score"]) == ("split", 1, None)
    assert (shown["english"] is None) == shown["declined"]
    verdict = write_verdict(scorable, "development")
    shown = json.loads(run_translate(scorable, capsys, *with_round(SPLIT, "--json"))[1])
    assert set(shown["score"]) == {"split", "passed", "cells"}
    assert shown["score"] == {"split": "development", "passed": True, "cells": json.loads(json.dumps(verdict.cells))}
    write_verdict(scorable, "final", passed=False)
    shown = json.loads(run_translate(scorable, capsys, *with_round(SPLIT, "--json"))[1])
    assert (shown["score"]["split"], shown["score"]["passed"]) == ("test", False)


def test_translate_seeds_change_the_message_not_the_round(scorable, capsys):
    shown = [
        json.loads(run_translate(scorable, capsys, *with_round(CLOSE, "--seed", str(s), "--json"))[1])
        for s in TINY.agent_seeds
    ]
    assert [s["seed"] for s in shown] == list(TINY.agent_seeds)
    assert len({s["closeness"] for s in shown}) > 1  # three different speakers and listeners


def test_translate_ignores_a_score_for_an_earlier_translator(scorable, capsys):
    write_verdict(scorable, "development", sha="b" * 64)
    code, out, err = run_translate(scorable, capsys, *with_round(FAR))
    assert (code, err) == (0, "")
    assert out.splitlines()[4] == "score: not yet scored (the stored score is for an earlier translator)"
    assert "PASS" not in out and "0.914" not in out
    shown = json.loads(run_translate(scorable, capsys, *with_round(FAR, "--json"))[1])
    assert shown["score"] is None


def test_translate_skips_a_stale_final_for_a_matching_development_score(scorable, capsys):
    write_verdict(scorable, "final", sha="c" * 64, value=0.8213)
    write_verdict(scorable, "development", value=0.9137)
    out = run_translate(scorable, capsys, *with_round(FAR))[1]
    assert out.splitlines()[4] == "score (development): PASS"
    assert "0.914" in out and "0.821" not in out
    assert "earlier translator" not in out


def test_translate_with_a_matching_final_ignores_the_development_score(scorable, capsys):
    write_verdict(scorable, "final", value=0.8213)
    write_verdict(scorable, "development", sha="d" * 64, value=0.9137)
    out = run_translate(scorable, capsys, *with_round(FAR))[1]
    assert out.splitlines()[4] == "score (test): PASS" and "0.821" in out and "0.914" not in out


def test_translate_with_an_unreadable_score_is_a_known_error(scorable, capsys):
    folder = scorable / "messages" / "scores" / "development"
    folder.mkdir(parents=True)
    (folder / "verdict.json").write_text("{not json")
    code, out, err = run_translate(scorable, capsys, *with_round(FAR))
    assert code == 3 and out == "" and "verdict.json" in err and err.count("\n") == 1


def stored_verdict(artifacts: Path, folder: str, **changes) -> Path:
    """A well-formed verdict.json for the current translator in `scores/<folder>`, with `changes` applied."""
    root = artifacts / "messages"
    cell = {
        "translator": 0.5,
        "best_baseline": "direct",
        "best_baseline_value": 0.4,
        "best_control": "unrelated",
        "best_control_value": 0.1,
    }
    verdict = {
        "translator_sha256": sha256_file(root / "translator.json"),
        "passed": True,
        "cells": {"messages/transfer/agree/far": cell},
        **changes,
    }
    path = root / "scores" / folder / "verdict.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(verdict))
    return path


def test_translate_with_an_unreadable_verdict_names_the_command_for_the_folder(scorable, capsys):
    path = stored_verdict(scorable, "development", passed="false")
    code, _out, err = run_translate(scorable, capsys, *with_round(FAR))
    assert code == 3 and err.count("\n") == 1 and f"{path} is unreadable" in err
    assert err.strip().endswith("Run: neuralese messages score")
    path.unlink()
    path.parent.rmdir()
    path = stored_verdict(scorable, "final", passed="false")
    code, _out, err = run_translate(scorable, capsys, *with_round(FAR))
    assert code == 3 and err.count("\n") == 1 and f"{path} is unreadable" in err
    assert err.strip().endswith(f"restore or remove {path} by hand; the final score is written once")
    assert "train" not in err


@pytest.mark.parametrize("folder", ["development", "final"])
def test_translate_with_a_cell_missing_best_control_is_a_known_error(scorable, capsys, folder):
    cell = {"translator": 0.5, "best_baseline": "direct", "best_baseline_value": 0.4, "best_control_value": 0.1}
    path = stored_verdict(scorable, folder, cells={"messages/transfer/agree/far": cell})
    code, out, err = run_translate(scorable, capsys, *with_round(FAR))
    assert code == 3 and out == "" and err.count("\n") == 1 and "Traceback" not in err
    assert f"{path} is unreadable" in err and "best_control" in err


@pytest.mark.parametrize(
    "changes",
    [
        {"passed": 1},
        {"cells": []},
        {"cells": {"messages/transfer/agree/far": []}},
        {
            "cells": {
                "messages/transfer/agree/far": {
                    "translator": "0.5",
                    "best_baseline": "d",
                    "best_baseline_value": 0.4,
                    "best_control": "u",
                    "best_control_value": 0.1,
                }
            }
        },
        {
            "cells": {
                "messages/transfer/agree/far": {
                    "translator": 0.5,
                    "best_baseline": 3,
                    "best_baseline_value": 0.4,
                    "best_control": "u",
                    "best_control_value": 0.1,
                }
            }
        },
    ],
)
def test_translate_with_a_mistyped_verdict_is_a_known_error(scorable, capsys, changes):
    stored_verdict(scorable, "development", **changes)
    code, out, err = run_translate(scorable, capsys, *with_round(FAR))
    assert code == 3 and out == "" and err.count("\n") == 1 and "is unreadable" in err


@pytest.mark.parametrize("text", ["{}", "[]"])
def test_translate_with_a_verdict_that_is_not_a_full_object_is_a_known_error(scorable, capsys, text):
    # `{}` has no translator_sha256 (a KeyError on lookup) and `[]` is not indexable by name (a TypeError): both are known errors
    path = stored_verdict(scorable, "development")
    path.write_text(text)
    code, out, err = run_translate(scorable, capsys, *with_round(FAR))
    assert code == 3 and out == "" and err.count("\n") == 1 and "Traceback" not in err
    assert f"{path} is unreadable" in err


def test_translate_shows_a_well_formed_stored_verdict(scorable, capsys):
    stored_verdict(scorable, "development")
    code, out, err = run_translate(scorable, capsys, *with_round(FAR))
    assert (code, err) == (0, "") and "score (development): PASS" in out
    assert "transfer agree on far: translator 0.500, best baseline direct 0.400, best control unrelated 0.100" in out


def test_translate_before_training_names_the_command(tmp_path, capsys):
    code, out, err = run_translate(tmp_path / "artifacts", capsys, *with_round(FAR))
    assert code == 3 and out == ""
    assert "Run: neuralese messages train" in err and err.count("\n") == 1 and "Traceback" not in err


def test_translate_without_the_translator_names_the_translator_step(scorable, capsys):
    (scorable / "messages" / "translator.json").unlink()
    code, _out, err = run_translate(scorable, capsys, *with_round(FAR))
    assert code == 3 and "Run: neuralese messages train --step translator" in err


def test_translate_with_a_changed_agent_stops_with_the_stored_record_message(scorable, capsys):
    (scorable / "messages" / "agents-seed1.pt").write_bytes(b"another file")
    code, _out, err = run_translate(scorable, capsys, *with_round(FAR))
    assert code == 3 and "translator.json" in err and "Run: neuralese messages train" in err


def test_translate_does_not_need_a_passed_gate(scorable, capsys):
    (scorable / "messages" / "gates.json").unlink()
    assert run_translate(scorable, capsys, *with_round(FAR))[0] == 0
