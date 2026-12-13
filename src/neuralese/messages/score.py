"""Scoring the translator on a split: item scores, the 16 score records, the stage verdict and where they are written.

An item is one held-out round. Each agent seed reads the round's contexts through its own listener given the
seed's REAL message for the round (the item rules are `items`); the scoring listener (half B) reads the English
chosen for some vector, or for no vector at all (a baseline). The translator's own listener (half A) does the
belief matching and nothing else. A declined vector scores 0; an item's score is the mean over the three seeds
and over its contexts.
"""

import errno
import json
import os
import shutil
import sys
import uuid
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from neuralese import pins
from neuralese.messages.agents import AgentListener, Speaker
from neuralese.messages.baselines import NO_MESSAGE, direct, direct_pool, human_reference, random_descriptions
from neuralese.messages.contexts import Context, round_contexts, shuffled, single_thread, torch_threads
from neuralese.messages.corpus import Corpus, build_inventory, split_rounds
from neuralese.messages.items import agent_picks, item_scores
from neuralese.messages.listener import HumanListener, Vocabulary
from neuralese.messages.settings import Settings
from neuralese.messages.translate import (
    CONDITIONS,
    KINDS,
    MEASURES,
    _check_vocabulary,
    condition_rows,
    match_chunks,
    seed_vectors,
)
from neuralese.scoring.compare import Comparison, compare
from neuralese.scoring.record import FinalExistsError, ScoreRecord, make_record, render, to_json, write_final

PLACES = ("in_round", "transfer")
RECORD_CONDITIONS = (*CONDITIONS, "all")
DECIDING_RECORDS = tuple(
    f"messages/transfer/{measure}/{condition}" for measure in MEASURES for condition in ("split", "close")
)
DECIDING = ", ".join(DECIDING_RECORDS)  # the text of every record's `deciding` field
# comparison name -> kind, in the order the records list them
COMPARISONS = (
    ("random", "baseline"),
    ("direct", "baseline"),
    ("no_message", "baseline"),
    ("random_direction", "control"),
    ("unrelated", "control"),
    ("human", "reference"),
)
SPLITS = ("development", "test")
VERDICT_FILE = "verdict.json"


@dataclass(frozen=True)
class MessagesVerdict:
    split: str
    translator_sha256: str  # of the translator.json that was scored
    deciding: tuple[str, ...]
    deciding_passed: dict[str, bool]
    cells: dict[str, dict[str, object]]  # per deciding record: the translator and its best baseline and best control
    declined_share: dict[str, float]  # far, split, close: the real messages declined, pooled over the seeds
    decline_limit: float
    passed: bool
    failures: tuple[str, ...]


# --- the verdict ---------------------------------------------------------------------------------------


def _failure_sentence(record: ScoreRecord, comparison: Comparison) -> str:
    _, place, measure, condition = record.what.split("/")
    words = "not as good as" if comparison.rule == "not_worse" else "not better than"
    return f"{place.replace('_', ' ')} {measure} on {condition}: {words} {comparison.name}"


def _cell(record: ScoreRecord) -> dict[str, object]:
    """The translator beside the best baseline and the best control of one record (the highest `other`; a tie goes to the first)."""
    best = {
        kind: max((c for c in record.comparisons if c.kind == kind), key=lambda c: c.other)
        for kind in ("baseline", "control")
    }
    return {
        "translator": record.translator,
        "best_baseline": best["baseline"].name,
        "best_baseline_value": best["baseline"].other,
        "best_control": best["control"].name,
        "best_control_value": best["control"].other,
    }


def make_verdict(
    records: list[ScoreRecord],
    *,
    split: str,
    translator_sha256: str,
    declined_share: dict[str, float],
    decline_limit: float,
) -> MessagesVerdict:
    """Passed only when the four deciding records (transfer agree and target, split and close) each passed and no
    condition declines more than `decline_limit` of its real messages. The average over all conditions does not count."""
    if set(declined_share) != set(CONDITIONS):
        raise ValueError(f"the declined shares must be for exactly {list(CONDITIONS)}, got {sorted(declined_share)}")
    by_what = {record.what: record for record in records}
    missing = [what for what in DECIDING_RECORDS if what not in by_what]
    if missing:
        raise ValueError(f"the verdict needs the records {', '.join(missing)}")
    deciding = [by_what[what] for what in DECIDING_RECORDS]
    failures = [
        _failure_sentence(record, comparison)
        for record in deciding
        for comparison in record.comparisons
        if comparison.kind != "reference" and not comparison.passed
    ]
    for condition in CONDITIONS:
        if declined_share[condition] > decline_limit:
            failures.append(
                f"declines {declined_share[condition]:.1%} of real messages on {condition} (limit {decline_limit:.1%})"
            )
    averages = [by_what.get(f"messages/transfer/{measure}/all") for measure in MEASURES]
    if any(not record.verdict for record in deciding) and any(
        record is not None and record.verdict for record in averages
    ):
        failures.append("passes on the average of all conditions, which does not count")
    return MessagesVerdict(
        split=split,
        translator_sha256=translator_sha256,
        deciding=DECIDING_RECORDS,
        deciding_passed={record.what: record.verdict for record in deciding},
        cells={record.what: _cell(record) for record in deciding},
        declined_share={condition: float(declined_share[condition]) for condition in CONDITIONS},
        decline_limit=decline_limit,
        passed=all(record.verdict for record in deciding)
        and all(share <= decline_limit for share in declined_share.values()),
        failures=tuple(failures),
    )


def render_verdict(verdict: MessagesVerdict, records: list[ScoreRecord]) -> str:
    """PASS or FAIL, the failures, then the full report of each deciding record: no translator score without its comparisons."""
    by_what = {record.what: record for record in records}
    missing = [what for what in verdict.deciding if what not in by_what]
    if missing:
        raise ValueError(f"cannot render without the records {', '.join(missing)}")
    head = ["PASS" if verdict.passed else "FAIL", *verdict.failures]
    blocks = [render(by_what[what]) for what in verdict.deciding]
    return "\n".join(head) + "\n\n" + "\n\n".join(blocks)


# --- the records ---------------------------------------------------------------------------------------


def _comparison(name: str, kind: str, translator: torch.Tensor, other: torch.Tensor) -> Comparison:
    """`translator` and `other` are [seeds, items]. Each item's score is its mean over the seeds; a seed's
    figure is the margin of its own mean over the items: translator minus the other."""
    margins = (translator.mean(dim=1) - other.mean(dim=1)).tolist()
    return compare(
        name,
        kind,
        translator.mean(dim=0).tolist(),
        other.mean(dim=0).tolist(),
        per_seed_scores=margins,
        rule="beats",
    )


def _share(mask: torch.Tensor) -> float:
    return float(mask.to(torch.float64).mean())


@torch.inference_mode()
def score_split(
    split: str,
    corpus: Corpus,
    agents: dict[int, tuple[Speaker, AgentListener]],
    translator_listener: HumanListener,
    translator_vocabulary: Vocabulary,
    scoring_listener: HumanListener,
    scoring_vocabulary: Vocabulary,
    translator: dict,
    translator_sha256: str,
    part_records: dict[str, object],
    *,
    settings: Settings,
) -> tuple[list[ScoreRecord], MessagesVerdict]:
    """The 16 records (place x measure x condition) and the verdict for `split`.

    `translator` is the loaded translator.json and `translator_sha256` its digest; `part_records` becomes every
    record's `model`. The translator's listener does the belief matching, the scoring listener scores every
    English. Belief matching goes through the same functions, over the same encoding of the inventory and the
    same chunks of rounds, as `calibrate`, so a vector at a cut-off is declined here exactly when it was there.
    """
    with torch_threads(settings.compute_threads):
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
        seeds = tuple(sorted(agents))
        if seeds != tuple(settings.agent_seeds):
            raise ValueError(f"scoring needs the agents of seeds {list(settings.agent_seeds)}, got {list(seeds)}")
        _check_vocabulary(translator_listener, translator_vocabulary)
        _check_vocabulary(scoring_listener, scoring_vocabulary)
        floor = settings.probability_floor
        rounds = split_rounds(corpus, split)
        train_rounds = split_rounds(corpus, "train")  # both halves: the direct baseline draws on all of them
        half_a = split_rounds(corpus, "train", half="A")
        inventory = list(translator["inventory"])
        cutoffs = translator["cutoffs"]
        direct_k = translator["direct_k"]
        # calibrate encodes the inventory of the smallest T and reads leading columns; so does scoring
        longest = build_inventory(half_a, min(settings.inventory_grid))
        if not inventory or inventory != longest[: len(inventory)]:
            raise ValueError("the translator's inventory is not a prefix of the half-A inventory at the smallest T")
        rows_of = condition_rows(rounds)
        for condition, rows in rows_of.items():
            if len(rows) < 2:
                raise ValueError(f"scoring needs at least two {split} rounds in {condition}, found {len(rows)}")
        everything = {**rows_of, "all": torch.arange(len(rounds))}

        # Every round's contexts are made once and used for every seed and every kind of vector.
        with single_thread():
            translate_contexts = [round_contexts(r, "translate", settings=settings) for r in rounds]
            contexts = {
                "transfer": [round_contexts(r, "transfer", settings=settings) for r in rounds],
                "in_round": [[shuffled(Context(r.colours, r.target), f"listener:{r.game}:{r.number}")] for r in rounds],
            }
        answers = {place: torch.tensor([[c.target for c in row] for row in contexts[place]]) for place in PLACES}
        colours = torch.tensor([[context.colours for context in row] for row in translate_contexts])

        vectors = {seed: seed_vectors(agents[seed][0], rounds, seed, rows_of) for seed in seeds}
        # the agent's pick comes from the seed's REAL message, whatever vector the English was chosen for
        picks = {
            place: {seed: agent_picks(agents[seed][1], vectors[seed]["real"], contexts[place]) for seed in seeds}
            for place in PLACES
        }
        best, chosen = match_chunks(
            translator_listener,
            translator_listener.encode_text(longest),
            agents,
            vectors,
            colours,
            {"inventory": len(inventory)},
            floor=floor,
        )
        best, chosen = best["inventory"], chosen["inventory"]
        round_cutoff = torch.tensor([cutoffs[r.condition] for r in rounds], dtype=torch.float64)
        declined = {
            kind: torch.stack([best[seed][kind].to(torch.float64) > round_cutoff for seed in seeds]) for kind in KINDS
        }  # [seeds, rounds]
        english: dict[str, dict[int, Sequence[str | None]]] = {
            "real": {},
            "random_direction": {},
            "unrelated": {},
            "random": {},
            "direct": {},
            "human": {},
        }
        random_english = random_descriptions(rounds, inventory)
        human_english = human_reference(rounds)
        for row, seed in enumerate(seeds):
            for kind in KINDS:
                english[kind][seed] = [
                    None if no else inventory[index]
                    for no, index in zip(declined[kind][row].tolist(), chosen[seed][kind].tolist(), strict=True)
                ]
            english["random"][seed] = random_english
            english["human"][seed] = human_english
            pool = direct_pool(train_rounds, agents[seed][0])
            english["direct"][seed] = direct(pool, vectors[seed]["real"], direct_k)

        # items[place][source][measure]: [seeds, rounds]
        items = {}
        for place in PLACES:
            items[place] = {}
            for source in english:
                scored = [
                    item_scores(
                        english[source][seed], picks[place][seed], contexts[place], scoring_listener, scoring_vocabulary
                    )
                    for seed in seeds
                ]
                items[place][source] = {
                    measure: torch.stack([part[measure] for part in scored]) for measure in MEASURES
                }
        success = {
            place: torch.stack([(picks[place][seed] == answers[place]).to(torch.float64).mean(dim=1) for seed in seeds])
            for place in PLACES
        }  # [seeds, rounds]: the agent listener's own hits
        known = set(inventory)
        in_inventory = torch.tensor([r.description in known for r in rounds])

        records: list[ScoreRecord] = []
        for place in PLACES:
            for measure in MEASURES:
                for condition in RECORD_CONDITIONS:
                    rows = everything[condition]
                    mine = items[place]["real"][measure][:, rows]
                    headline = torch.tensor(mine.mean(dim=0).tolist(), dtype=torch.float64).mean()
                    comparisons = []
                    for name, kind in COMPARISONS:
                        if name == "no_message":
                            other = torch.full_like(mine, NO_MESSAGE)
                        else:
                            other = items[place][name][measure][:, rows]
                        comparisons.append(_comparison(name, kind, mine, other))
                    parts = {
                        "declined_share": _share(declined["real"][:, rows]),
                        "random_direction_accepted": _share(~declined["random_direction"][:, rows]),
                        "unrelated_accepted": _share(~declined["unrelated"][:, rows]),
                        "agent_in_round_success": float(success["in_round"][:, rows].mean()),
                        "agent_transfer_target": float(success["transfer"][:, rows].mean()),
                        "inventory_coverage": _share(in_inventory[rows]),
                        **{f"seed_{seed}": float(mine[row].mean()) for row, seed in enumerate(seeds)},
                    }
                    records.append(
                        make_record(
                            what=f"messages/{place}/{measure}/{condition}",
                            split=split,
                            n_items=len(rows),
                            translator=float(headline),
                            comparisons=comparisons,
                            deciding=DECIDING,
                            parts=parts,
                            model=dict(part_records),
                            data_sha256=pins.CORPUS_SHA256,
                            number_format="float32",
                            seeds=seeds,
                        )
                    )
        verdict = make_verdict(
            records,
            split=split,
            translator_sha256=translator_sha256,
            declined_share={condition: _share(declined["real"][:, rows_of[condition]]) for condition in CONDITIONS},
            decline_limit=settings.decline_limit,
        )
        return records, verdict


# --- writing -------------------------------------------------------------------------------------------


def _file_name(record: ScoreRecord) -> str:
    return record.what.replace("/", "_") + ".json"


def _verdict_text(verdict: MessagesVerdict) -> str:
    return json.dumps(asdict(verdict), sort_keys=True, indent=2, allow_nan=False) + "\n"


def final_exists(scores: Path) -> bool:
    final = scores / "final"
    return final.exists() or final.is_symlink()


def refuse_existing_final(scores: Path) -> None:
    if final_exists(scores):
        raise FinalExistsError(f"{scores / 'final'} already exists; the final score is written once")


def write_development(scores: Path, records: list[ScoreRecord], verdict: MessagesVerdict) -> Path:
    """Replace `scores/development/` with these records and the verdict.

    They are written into a hidden sibling directory first and moved into place, so a run that fails while
    writing leaves the earlier development folder as it was, never a half-written one that looks complete.
    """
    scores.mkdir(parents=True, exist_ok=True)
    development = scores / "development"
    part = scores / f".development.{uuid.uuid4().hex}.part"
    try:
        part.mkdir()
        for record in records:
            (part / _file_name(record)).write_text(to_json(record))
        (part / VERDICT_FILE).write_text(_verdict_text(verdict))
        if development.exists() or development.is_symlink():
            shutil.rmtree(development)  # a symlink or a permission failure stops the run
        os.rename(part, development)
    finally:
        shutil.rmtree(part, ignore_errors=True)
    return development


def _fsync(path: Path) -> None:
    """Flush a file or a directory to disk (a directory only where it can be: Windows has no directory flush).

    Windows flushes only a handle opened for writing (fsync there is FlushFileBuffers), so a file is opened
    read-write there; the files flushed here are ones this module has just written and closed.
    """
    flags = os.O_RDONLY
    if sys.platform == "win32":
        if path.is_dir():
            return
        flags = os.O_RDWR
    descriptor = os.open(path, flags)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def write_final_set(scores: Path, records: list[ScoreRecord], verdict: MessagesVerdict) -> Path:
    """Write the test-split records and the verdict as `scores/final/`, once.

    Everything goes into a new `.final.<uuid>.part` directory, which is renamed to `final` when complete. An
    existing `final/`, or one that appears before the rename, is a `FinalExistsError`; on any failure the
    `.part` directory is removed and this run has created no `final/`.
    """
    refuse_existing_final(scores)
    final = scores / "final"
    part = scores / f".final.{uuid.uuid4().hex}.part"
    try:
        for record in records:
            write_final(record, part)
        (part / VERDICT_FILE).write_text(_verdict_text(verdict))
        for written in sorted(part.iterdir()):
            _fsync(written)  # the rename must not outrun the data: a power cut leaves no empty `final/` files
        _fsync(part)
        try:
            os.rename(part, final)
        except OSError as error:
            if error.errno in (errno.EEXIST, errno.ENOTEMPTY, errno.ENOTDIR, errno.EISDIR):
                raise FinalExistsError(f"{final} already exists; the final score is written once") from None
            raise
        _fsync(scores)
    finally:
        shutil.rmtree(part, ignore_errors=True)
    return final
