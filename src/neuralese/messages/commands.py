"""`neuralese messages train | score | translate`: the steps, the artifact layout and the error boundary."""

import argparse
import dataclasses
import functools
import json
import os
import shutil
import sys
import uuid
import warnings
from pathlib import Path

import torch

from neuralese import fetch, pins, records
from neuralese.fetch import FetchError
from neuralese.messages import gates
from neuralese.messages.agents import agent_success, load_agents, save_agents, train_agents
from neuralese.messages.colour import ciede2000, condition_of, to_lab
from neuralese.messages.contexts import Context, ContextError, generate_context, key_generator, shuffled, torch_threads
from neuralese.messages.corpus import CorpusLayoutError, build_inventory, load_corpus, split_rounds
from neuralese.messages.listener import load_listener, save_listener, train_listener
from neuralese.messages.score import (
    refuse_existing_final,
    render_verdict,
    score_split,
    write_development,
    write_final_set,
)
from neuralese.messages.settings import Settings
from neuralese.messages.translate import (
    NoFiniteCloseness,
    calibrate,
    load_translator,
    save_translator,
    translate_vector,
)
from neuralese.provenance import code_version, sha256_file
from neuralese.records import RecordError
from neuralese.scoring.record import FinalExistsError, to_json

# Errors the user can act on: printed as one line, exit code 3. Nothing else is caught.
KNOWN_ERRORS = (RecordError, FinalExistsError, FetchError, CorpusLayoutError, ContextError)
STEP_ORDER = ("listeners", "agents", "translator")
TRAIN_COMMAND = "neuralese messages train"
SCORE_COMMAND = "neuralese messages score"
# What `_render_score` reads from each verdict cell: (key, whether it is a number rather than a string).
CELL_FIELDS = (
    ("translator", True),
    ("best_baseline", False),
    ("best_baseline_value", True),
    ("best_control", False),
    ("best_control_value", True),
)
# What each step needs to have passed before it may run.
REQUIRES = {
    "listeners": (),
    "agents": ("yardstick",),
    "translator": ("yardstick", "agents"),
    "score": ("yardstick", "agents"),
}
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
    if not path.exists():
        return {}
    try:
        found = json.loads(path.read_text())
    except (ValueError, UnicodeDecodeError) as error:
        raise RecordError(f"{path} is unreadable ({error}). Run: {TRAIN_COMMAND} --step all") from error
    if not isinstance(found, dict):
        raise RecordError(
            f"{path} is unreadable (expected a JSON object, found {type(found).__name__}). Run: {TRAIN_COMMAND} --step all"
        )
    return found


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
    if not REQUIRES[step]:
        return None  # a step that needs no gate must not read gates.json: an unreadable one is its own recovery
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
    try:
        found = _gates(root)
    except RecordError:
        (
            root / "gates.json"
        ).unlink()  # unreadable means no gate has passed: downstream steps will require theirs again
        found = {}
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

    translators, translator_vocabulary = train_listener(
        half_a, seed=settings.translator_listener_seed, settings=settings
    )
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
    with torch_threads(settings.compute_threads):
        report = {
            "scoring": gates.yardstick_report(
                scoring, scoring_vocabulary, development, inventories=inventories, settings=settings
            ),
            "translator": gates.yardstick_report(
                translators, translator_vocabulary, development, inventories=inventories, settings=settings
            ),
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
        with torch_threads(settings.compute_threads):
            per_seed.append(agent_success(speaker, listener, development))

    success = {
        condition: [
            [hit for hit, round_ in zip(hits, development, strict=True) if round_.condition == condition]
            for hits in per_seed
        ]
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
            root / f"agents-seed{seed}.pt",
            agent_record(seed),
            settings=settings,
            remedy=f"{TRAIN_COMMAND} --step agents",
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


def _stored_record(path: Path, expected: records.StoredRecord, remedy: str) -> dict:
    """The record stored beside `path`, as the loader that just read the part checked it (no second warning)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", records.RecordWarning)
        return dataclasses.asdict(records.check_record(path, expected, remedy=remedy))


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
            root / f"agents-seed{seed}.pt",
            agent_record(seed),
            settings=settings,
            remedy=f"{TRAIN_COMMAND} --step agents",
        )
        for seed in settings.agent_seeds
    }
    corpus = load_corpus(corpus_path())
    agents_remedy = f"{TRAIN_COMMAND} --step agents"
    part_records: dict[str, object] = {
        "agents": [
            _stored_record(root / f"agents-seed{seed}.pt", agent_record(seed), agents_remedy)
            for seed in settings.agent_seeds
        ],
        "translator_listener": _stored_record(root / "listener-translator.pt", translator_expected, listeners),
        "scoring_listener": _stored_record(root / "listener-scoring.pt", scoring_expected, listeners),
        "translator": _stored_record(root / "translator.json", expected, f"{TRAIN_COMMAND} --step translator"),
        "scoring_listener_sha256": sha256_file(root / "listener-scoring.pt"),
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


# --- translate -----------------------------------------------------------------------------------------

NOT_SCORED = "not yet scored"
EARLIER_TRANSLATOR = "the stored score is for an earlier translator"
VECTOR_NEEDS_ROUND = (
    "a vector needs its round: without one, real messages could not be told from random vectors on development"
)
NOTHING_READABLE = "nothing readable"
HUE_MAX, SATURATION_MAX, LIGHTNESS = 359, 100, 50


class InputError(Exception):
    """What the user gave to `translate` is not usable: printed as one line, exit code 2."""


def _json_of(text: str, name: str):
    try:
        return json.loads(text)
    except (ValueError, RecursionError) as error:  # JSONDecodeError is a ValueError
        raise InputError(f"{name} is not valid JSON: {error}") from None


def _is_integer(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _parse_round(text: str, *, settings: Settings) -> tuple[dict, tuple, int, str]:
    """(the round as parsed, its three colours, its target, its condition) or an InputError naming the reason.

    The checks go in this order: JSON and shape, types, ranges, the distance of every pair, the condition.
    """
    given = _json_of(text, "--round")
    if not isinstance(given, dict):
        raise InputError("--round must be a JSON object with the keys colours and target")
    if set(given) != {"colours", "target"}:
        raise InputError(
            f"--round must have exactly the keys colours and target, found {', '.join(sorted(given)) or 'none'}"
        )
    colours, target = given["colours"], given["target"]
    if not (
        isinstance(colours, list) and len(colours) == 3 and all(isinstance(c, list) and len(c) == 3 for c in colours)
    ):
        raise InputError(
            "colours must be a list of three colours, each a list of three numbers [hue, saturation, lightness]"
        )
    if not all(_is_integer(value) for colour in colours for value in colour):
        raise InputError("every hue, saturation and lightness must be a JSON integer")
    if not _is_integer(target):
        raise InputError("target must be a JSON integer")
    for index, (hue, saturation, lightness) in enumerate(colours):
        if not 0 <= hue <= HUE_MAX:
            raise InputError(f"the hue of colour {index} is {hue}; a hue is 0 to {HUE_MAX}")
        if not 0 <= saturation <= SATURATION_MAX:
            raise InputError(f"the saturation of colour {index} is {saturation}; a saturation is 0 to {SATURATION_MAX}")
        if lightness != LIGHTNESS:
            raise InputError(f"the lightness of colour {index} is {lightness}; the lightness must be {LIGHTNESS}")
    if not 0 <= target <= 2:
        raise InputError(f"target is {target}; it must be 0, 1 or 2")
    triple = tuple(tuple(colour) for colour in colours)
    labs = to_lab(torch.tensor(triple))
    distance: dict[tuple[int, ...], float] = {
        (i, j): float(ciede2000(labs[i], labs[j])) for i, j in ((0, 1), (0, 2), (1, 2))
    }
    for (i, j), apart in distance.items():
        if apart < settings.same_colour_below:
            raise InputError(
                f"colours {i} and {j} ({list(triple[i])} and {list(triple[j])}) are {apart:.2f} apart in CIEDE2000;"
                f" at least {settings.same_colour_below:g} is needed to tell two colours apart"
            )
    condition = condition_of(triple, target, settings=settings)
    if condition is None:
        first, second = (index for index in range(3) if index != target)
        raise InputError(
            f"the target (colour {target}) is {distance[tuple(sorted((target, first)))]:.2f} from colour {first}"
            f" and {distance[tuple(sorted((target, second)))]:.2f} from colour {second}, and colours {first} and {second}"
            f" are {distance[(first, second)]:.2f} apart: none of far, split or close (close is below {settings.close_below:g})"
        )
    return given, triple, target, condition


def _parse_vector(text: str, *, settings: Settings) -> torch.Tensor:
    given = _json_of(text, "--vector")
    width = settings.message_width
    if not isinstance(given, list):
        raise InputError(f"--vector must be a JSON list of {width} numbers")
    if len(given) != width:
        raise InputError(f"--vector must have {width} numbers, found {len(given)}")
    for index, value in enumerate(given):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise InputError(f"--vector entry {index} is not a number")
    try:
        vector = torch.tensor([float(value) for value in given], dtype=torch.float32)
    except OverflowError:
        raise InputError("--vector must hold finite numbers that fit a 32-bit float") from None
    if not bool(vector.isfinite().all()):
        raise InputError("--vector must hold finite numbers that fit a 32-bit float")
    return vector


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _check_verdict_types(cells: object, passed: object) -> None:
    """ValueError unless `passed` is a bool and `cells` holds, per record, what `_render_score` prints."""
    if type(passed) is not bool:
        raise ValueError(f"passed is not true or false: {passed!r}")
    if not isinstance(cells, dict):
        raise ValueError("cells is not a JSON object")
    for what, cell in cells.items():
        if not isinstance(cell, dict):
            raise ValueError(f"cells[{what!r}] is not a JSON object")
        for name, numeric in CELL_FIELDS:
            if name not in cell:
                raise ValueError(f"cells[{what!r}] has no {name}")
            if not (_is_number(cell[name]) if numeric else isinstance(cell[name], str)):
                raise ValueError(f"cells[{what!r}][{name!r}] has the wrong type: {cell[name]!r}")


def _stored_score(root: Path, translator_sha256: str) -> tuple[dict | None, bool]:
    """(the verdict to show with its `split` label, whether a file was present but for another translator).

    `scores/final` first, then `scores/development`; each only when its `translator_sha256` is the current translator.json's.
    """
    stale = False
    for folder, label in (("final", "test"), ("development", "development")):
        path = root / "scores" / folder / "verdict.json"
        if not path.is_file():
            continue
        if folder == "development":
            remedy = f"Run: {SCORE_COMMAND}"
        else:
            remedy = f"restore or remove {path} by hand; the final score is written once"
        try:
            verdict = json.loads(path.read_text())
            found, cells, passed = verdict["translator_sha256"], verdict["cells"], verdict["passed"]
            _check_verdict_types(cells, passed)
        except (ValueError, KeyError, TypeError, UnicodeDecodeError) as error:
            raise RecordError(f"{path} is unreadable ({type(error).__name__}: {error}). {remedy}") from error
        if found == translator_sha256:
            return {"split": label, "passed": bool(passed), "cells": cells}, stale
        stale = True
    return None, stale


def _render_score(score: dict | None, stale: bool) -> list[str]:
    if score is None:
        return [f"score: {NOT_SCORED} ({EARLIER_TRANSLATOR})" if stale else f"score: {NOT_SCORED}"]
    lines = [f"score ({score['split']}): {'PASS' if score['passed'] else 'FAIL'}"]
    for what, cell in score["cells"].items():
        place, measure, condition = what.split("/")[1:]
        lines.append(
            f"  {place} {measure} on {condition}: translator {cell['translator']:.3f},"
            f" best baseline {cell['best_baseline']} {cell['best_baseline_value']:.3f},"
            f" best control {cell['best_control']} {cell['best_control_value']:.3f}"
        )
    return lines


def _translate(root: Path, args: argparse.Namespace) -> int:
    settings = current_settings()
    if args.round is None:
        raise InputError(VECTOR_NEEDS_ROUND if args.vector is not None else "translate needs --round")
    given, colours, target, condition = _parse_round(args.round, settings=settings)
    vector = _parse_vector(args.vector, settings=settings) if args.vector is not None else None
    if args.seed not in settings.agent_seeds:
        raise InputError(f"seed {args.seed} is not one of {', '.join(map(str, settings.agent_seeds))}")

    remedy = f"{TRAIN_COMMAND} --step"
    expected = translator_record(root)
    translator = load_translator(root / "translator.json", expected, remedy=f"{remedy} translator")
    translator_sha256 = sha256_file(root / "translator.json")
    listener, vocabulary = load_listener(
        root / "listener-translator.pt",
        listener_record("translator's listener", settings.translator_listener_seed, "A"),
        settings=settings,
        remedy=f"{remedy} listeners",
    )
    speaker, agent_listener = load_agents(
        root / f"agents-seed{args.seed}.pt", agent_record(args.seed), settings=settings, remedy=f"{remedy} agents"
    )
    score, stale = _stored_score(root, translator_sha256)

    # Slot order leaks the answer: the colours are put in a keyed order, as the corpus rounds are by `_round_of`.
    key = json.dumps(given, sort_keys=True, separators=(",", ":"))
    with torch_threads(settings.compute_threads):
        if vector is None:
            heard = shuffled(Context(colours, target), "speaker:" + key)
            with torch.inference_mode():
                vector = speaker(torch.tensor([heard.colours]), torch.tensor([heard.target]))[0]
        generator = key_generator("translate:" + key)
        try:
            generated = [
                generate_context(colours[target], condition, generator, settings=settings)
                for _ in range(settings.translate_contexts - 1)
            ]
        except ContextError as error:
            raise InputError(str(error)) from None
        contexts = [shuffled(Context(colours, target), "round:" + key), *generated]
        try:
            match = translate_vector(
                vector,
                contexts,
                translator["cutoffs"][condition],
                agent_listener,
                listener,
                vocabulary,
                translator["inventory"],
                settings=settings,
            )
        except NoFiniteCloseness as error:
            raise InputError(str(error)) from None
    if args.json:
        document = {
            "english": match.description,
            "declined": match.declined,
            "closeness": match.closeness,
            "condition": condition,
            "seed": args.seed,
            "score": score,
        }
        print(json.dumps(document, sort_keys=True, indent=2, allow_nan=False))
    else:
        print(f"english: {NOTHING_READABLE if match.declined else match.description}")
        print(f"closeness: {match.closeness:.4f}")
        print(f"condition: {condition}")
        print(f"seed: {args.seed}")
        print("\n".join(_render_score(score, stale)))
    return 0


@_boundary
def _translate_guarded(args: argparse.Namespace) -> int:
    return _translate(Path(args.artifacts) / "messages", args)


def run_translate(args: argparse.Namespace) -> int:
    """Exit 2 for input the user can fix without any artifact, 3 for a known error (a missing or stale part)."""
    try:
        return _translate_guarded(args)
    except InputError as error:
        print(" ".join(str(error).split()), file=sys.stderr)
        return 2
