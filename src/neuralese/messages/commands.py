"""`neuralese messages train | score`: the steps, the artifact layout and the error boundary."""

import argparse
import dataclasses
import functools
import json
import os
import shutil
import sys
import uuid
from pathlib import Path

from neuralese import fetch, pins, records
from neuralese.fetch import FetchError
from neuralese.messages import gates
from neuralese.messages.agents import agent_success, load_agents, save_agents, train_agents
from neuralese.messages.contexts import ContextError
from neuralese.messages.corpus import CorpusLayoutError, build_inventory, load_corpus, split_rounds
from neuralese.messages.listener import load_listener, save_listener, train_listener
from neuralese.messages.score import refuse_existing_final, render_verdict, score_split, write_development, write_final_set
from neuralese.messages.settings import Settings
from neuralese.messages.translate import calibrate, load_translator, save_translator
from neuralese.provenance import code_version, sha256_file
from neuralese.records import RecordError
from neuralese.scoring.record import FinalExistsError, to_json

# Errors the user can act on: printed as one line, exit code 3. Nothing else is caught.
KNOWN_ERRORS = (RecordError, FinalExistsError, FetchError, CorpusLayoutError, ContextError)
STEP_ORDER = ("listeners", "agents", "translator")
TRAIN_COMMAND = "neuralese messages train"
# What each step needs to have passed before it may run.
REQUIRES = {"listeners": (), "agents": ("yardstick",), "translator": ("yardstick", "agents"), "score": ("yardstick", "agents")}
OWN_GATE = {"listeners": "yardstick", "agents": "agents", "translator": None}  # the translator has no gate
REMEDY_STEP = {"yardstick": "listeners", "agents": "agents"}


def current_settings() -> Settings:
    return Settings()


def corpus_path() -> Path:
    return fetch.fetch_pinned(pins.CORPUS_URL, pins.CORPUS_SHA256, "filteredCorpus.csv")


def listener_record(role: str, seed: int, half: str) -> records.StoredRecord:
    return records.StoredRecord(
        part_type="listener",
        role=role,
        split="train",
        seed=seed,
        number_format="float32",
        code_version=code_version(),
        inputs={"corpus_sha256": pins.CORPUS_SHA256, "train_half": half},
    )


def agent_record(seed: int) -> records.StoredRecord:
    return records.StoredRecord(
        part_type="agents",
        role="agents",
        split="train",
        seed=seed,
        number_format="float32",
        code_version=code_version(),
        inputs={"corpus_sha256": pins.CORPUS_SHA256},
    )


def _digest(path: Path, step: str) -> str:
    """The SHA-256 of an upstream part, or the stored-record error naming the step that makes it."""
    if not path.is_file():
        raise RecordError(f"{path} is missing. Run: {TRAIN_COMMAND} --step {step}")
    return sha256_file(path)


def translator_record(root: Path) -> records.StoredRecord:
    """What translator.json must have been made from, with the hashes of the upstream files taken from `root` now."""
    seeds = current_settings().agent_seeds
    return records.StoredRecord(
        part_type="translator",
        role="translator",
        split="development",
        seed=None,
        number_format="float32",
        code_version=code_version(),
        inputs={
            "corpus_sha256": pins.CORPUS_SHA256,
            "train_half": "A",
            "listener_sha256": _digest(root / "listener-translator.pt", "listeners"),
            "agents_sha256": ",".join(_digest(root / f"agents-seed{seed}.pt", "agents") for seed in seeds),
        },
    )


def _boundary(handler):
    """Print a known error as one line on stderr and return 3."""

    @functools.wraps(handler)
    def guarded(args: argparse.Namespace) -> int:
        try:
            return handler(args)
        except KNOWN_ERRORS as error:
            print(" ".join(str(error).split()), file=sys.stderr)
            return 3

    return guarded


def _gates(root: Path) -> dict:
    path = root / "gates.json"
    return json.loads(path.read_text()) if path.exists() else {}


def _write_gates(root: Path, data: dict) -> None:
    """Replace gates.json through a temporary file in the same folder."""
    root.mkdir(parents=True, exist_ok=True)
    path = root / "gates.json"
    partial = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        partial.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
        os.replace(partial, path)
    finally:
        partial.unlink(missing_ok=True)


def _passed(found: dict, name: str) -> bool:
    gate = found.get(name)
    if name == "yardstick":
        gate = (gate or {}).get("scoring")
    return isinstance(gate, dict) and gate.get("passed") is True


def _refusal(root: Path, step: str) -> str | None:
    """The message refusing `step` because a gate it needs has not passed, or None."""
    found = _gates(root)
    open_gates = [name for name in REQUIRES[step] if not _passed(found, name)]
    if not open_gates:
        return None
    states = ", ".join(
        f"the {name} gate {'has not passed' if name in found else 'has not been run'}" for name in open_gates
    )
    return f"{step} refused: {states}. Run: {TRAIN_COMMAND} --step {REMEDY_STEP[open_gates[0]]}"


def _invalidate(root: Path, step: str) -> None:
    """Before `step` writes anything: drop its own gate (a killed run leaves no passed gate over
    half-written parts), then the parts downstream of it. scores/final is never touched."""
    found = _gates(root)
    if OWN_GATE[step] in found:
        del found[OWN_GATE[step]]
        _write_gates(root, found)
    if step in ("listeners", "agents"):
        for name in ("translator.json", "translator.json.record.json"):
            (root / name).unlink(missing_ok=True)
    development = root / "scores" / "development"
    if development.exists() or development.is_symlink():
        shutil.rmtree(development)  # a real failure (permissions, a symlink) must stop the step, not leave stale scores


def _train_listeners(root: Path) -> int:
    settings = current_settings()
    corpus = load_corpus(corpus_path())
    half_a = split_rounds(corpus, "train", half="A")
    half_b = split_rounds(corpus, "train", half="B")
    development = split_rounds(corpus, "development")
    root.mkdir(parents=True, exist_ok=True)
    _invalidate(root, "listeners")

    translators, translator_vocabulary = train_listener(half_a, seed=settings.translator_listener_seed, settings=settings)
    save_listener(
        root / "listener-translator.pt",
        translators,
        translator_vocabulary,
        listener_record("translator's listener", settings.translator_listener_seed, "A"),
    )
    scoring, scoring_vocabulary = train_listener(half_b, seed=settings.scoring_listener_seed, settings=settings)
    save_listener(
        root / "listener-scoring.pt",
        scoring,
        scoring_vocabulary,
        listener_record("scoring listener", settings.scoring_listener_seed, "B"),
    )

    inventories = {t: set(build_inventory(half_a, t)) for t in settings.inventory_grid}
    report = {
        "scoring": gates.yardstick_report(scoring, scoring_vocabulary, development, inventories=inventories, settings=settings),
        "translator": gates.yardstick_report(translators, translator_vocabulary, development, inventories=inventories, settings=settings),
    }
    _write_gates(root, {**_gates(root), "yardstick": report})
    accuracy = report["scoring"]["accuracy"]
    if not report["scoring"]["passed"]:
        print(
            f"yardstick failed: the scoring listener picks the target in {accuracy:.1%} of development rounds"
            f" (needed {settings.yardstick * 100:g}%). Stop and report to the owner.",
            file=sys.stderr,
        )
        return 3
    print(f"yardstick passed: the scoring listener picks the target in {accuracy:.1%} of development rounds")
    return 0


def _train_agents(root: Path) -> int:
    settings = current_settings()
    corpus = load_corpus(corpus_path())
    training = split_rounds(corpus, "train")
    development = split_rounds(corpus, "development")
    root.mkdir(parents=True, exist_ok=True)
    _invalidate(root, "agents")

    per_seed: list[list[float]] = []
    for seed in settings.agent_seeds:
        speaker, listener = train_agents(training, seed=seed, settings=settings)
        save_agents(root / f"agents-seed{seed}.pt", speaker, listener, agent_record(seed))
        per_seed.append(agent_success(speaker, listener, development))

    success = {
        condition: [[hit for hit, round_ in zip(hits, development) if round_.condition == condition] for hits in per_seed]
        for condition in ("far", "split", "close")
    }
    report = gates.agent_gate(success, settings=settings)
    _write_gates(root, {**_gates(root), "agents": report})
    if not report["passed"]:
        failing = [name for name, entry in report["by_condition"].items() if not entry["passed"]]
        print(
            f"agents failed: not better than chance in {', '.join(failing)} on development rounds."
            " Stop and report to the owner.",
            file=sys.stderr,
        )
        return 3
    figures = ", ".join(f"{name} {entry['success']:.1%}" for name, entry in report["by_condition"].items())
    print(f"agents passed: the listeners pick the target in {figures} of development rounds")
    return 0


def _train_translator(root: Path) -> int:
    settings = current_settings()
    corpus = load_corpus(corpus_path())
    training = split_rounds(corpus, "train")
    half_a = split_rounds(corpus, "train", half="A")
    development = split_rounds(corpus, "development")
    # Load and check every upstream part first: a part from another half or seed stops the step before anything changes.
    listener, vocabulary = load_listener(
        root / "listener-translator.pt",
        listener_record("translator's listener", settings.translator_listener_seed, "A"),
        settings=settings,
        remedy=f"{TRAIN_COMMAND} --step listeners",
    )
    agents = {
        seed: load_agents(
            root / f"agents-seed{seed}.pt", agent_record(seed), settings=settings, remedy=f"{TRAIN_COMMAND} --step agents"
        )
        for seed in settings.agent_seeds
    }
    record = translator_record(root)
    _invalidate(root, "translator")
    for name in ("translator.json", "translator.json.record.json"):
        (root / name).unlink(missing_ok=True)  # a killed run leaves no result from an earlier one
    result = calibrate(development, agents, listener, vocabulary, half_a, training, settings=settings)
    save_translator(root / "translator.json", result, record)
    cutoffs = ", ".join(f"{name} {value:.3f}" for name, value in result["cutoffs"].items())
    print(f"translator written: T={result['threshold']} ({len(result['inventory'])} descriptions), cut-offs {cutoffs}")
    if not result["feasible"]:
        print(
            f"no inventory threshold keeps the declined share within {settings.decline_limit:.0%} in every condition;"
            f" T={result['threshold']} has the smallest worst declined share. Report to the owner.",
            file=sys.stderr,
        )
    return 0


def _run_step(root: Path, step: str) -> int:
    refusal = _refusal(root, step)
    if refusal is not None:
        print(refusal, file=sys.stderr)
        return 3
    if step == "listeners":
        return _train_listeners(root)
    if step == "agents":
        return _train_agents(root)
    return _train_translator(root)


@_boundary
def run_train(args: argparse.Namespace) -> int:
    root = Path(args.artifacts) / "messages"
    for step in STEP_ORDER if args.step == "all" else (args.step,):
        code = _run_step(root, step)
        if code != 0:
            return code
    return 0


def _score(root: Path, *, final: bool, as_json: bool) -> int:
    """Score the translator on the development split (or, with `final`, the test split, once) and print the verdict."""
    refusal = _refusal(root, "score")
    if refusal is not None:
        print(refusal, file=sys.stderr)
        return 3
    scores = root / "scores"
    if final:
        refuse_existing_final(scores)  # before anything is loaded or computed
    settings = current_settings()
    expected = translator_record(root)
    translator = load_translator(root / "translator.json", expected, remedy=f"{TRAIN_COMMAND} --step translator")
    translator_sha256 = sha256_file(root / "translator.json")
    translator_expected = listener_record("translator's listener", settings.translator_listener_seed, "A")
    scoring_expected = listener_record("scoring listener", settings.scoring_listener_seed, "B")
    listeners = f"{TRAIN_COMMAND} --step listeners"
    translator_listener, translator_vocabulary = load_listener(
        root / "listener-translator.pt", translator_expected, settings=settings, remedy=listeners
    )
    scoring_listener, scoring_vocabulary = load_listener(
        root / "listener-scoring.pt", scoring_expected, settings=settings, remedy=listeners
    )
    agents = {
        seed: load_agents(
            root / f"agents-seed{seed}.pt", agent_record(seed), settings=settings, remedy=f"{TRAIN_COMMAND} --step agents"
        )
        for seed in settings.agent_seeds
    }
    corpus = load_corpus(corpus_path())
    part_records = {
        "agents": [dataclasses.asdict(agent_record(seed)) for seed in settings.agent_seeds],
        "translator_listener": dataclasses.asdict(translator_expected),
        "scoring_listener": dataclasses.asdict(scoring_expected),
        "translator": dataclasses.asdict(expected),
    }
    records, verdict = score_split(
        "test" if final else "development",
        corpus,
        agents,
        translator_listener,
        translator_vocabulary,
        scoring_listener,
        scoring_vocabulary,
        translator,
        translator_sha256,
        part_records,
        settings=settings,
    )
    if final:
        write_final_set(scores, records, verdict)
    else:
        write_development(scores, records, verdict)
    if as_json:
        document = {"verdict": dataclasses.asdict(verdict), "records": [json.loads(to_json(r)) for r in records]}
        print(json.dumps(document, sort_keys=True, indent=2, allow_nan=False))
    else:
        print(render_verdict(verdict, records))
    return 0


@_boundary
def run_score(args: argparse.Namespace) -> int:
    return _score(Path(args.artifacts) / "messages", final=args.final, as_json=args.json)
