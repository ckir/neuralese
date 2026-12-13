"""The Colors in Context corpus: layout check, rounds, descriptions and game halves."""

import csv
import hashlib
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from neuralese.scoring.splits import split_of

Colour = tuple[int, int, int]  # hue, saturation, lightness in corpus units

ROLES = frozenset({"speaker", "listener"})
CONDITIONS = frozenset({"far", "split", "close"})
STATUSES = frozenset({"target", "distr1", "distr2"})
OUTCOMES = frozenset({"true", "false"})
_SLOTS = ("click", "alt1", "alt2")
_REQUIRED = (
    "gameid",
    "roundNum",
    "condition",
    "role",
    "contents",
    "msgTime",
    "outcome",
    *(f"{slot}{part}" for slot in _SLOTS for part in ("Status", "ColH", "ColS", "ColL")),
)
_COLOUR_RANGE = {"H": 359, "S": 100, "L": 100}
# The columns that hold the same value on every row of a round.
_ROUND_COLUMNS = (
    "condition",
    "outcome",
    *(f"{slot}{part}" for slot in _SLOTS for part in ("Status", "ColH", "ColS", "ColL")),
)


class CorpusLayoutError(ValueError):
    """The corpus file does not have the layout stage 2 relies on."""


@dataclass(frozen=True)
class Round:
    game: str
    number: int
    condition: str
    colours: tuple[Colour, Colour, Colour]
    target: int
    clicked: int
    human_correct: bool
    description: str


@dataclass(frozen=True)
class Corpus:
    rounds: tuple[Round, ...]
    no_message: int  # rounds dropped for having no speaker line


def normalise(text: str) -> str:
    """Lower-case; anything outside [a-z0-9'] becomes a space; runs of whitespace collapse; strip."""
    return " ".join(re.sub(r"[^a-z0-9']", " ", text.lower()).split())


def half_of(game: str) -> str:
    """ "A" or "B": a fixed hash of the game id, used to split the training games in two."""
    return "A" if int(hashlib.sha256(f"1:{game}".encode()).hexdigest(), 16) % 2 == 0 else "B"


def _fail(column: str, value: str, row: int, reason: str) -> CorpusLayoutError:
    return CorpusLayoutError(f"column {column}, value {value!r}, row {row}: {reason}")


def _integer(row: dict, column: str, number: int) -> int:
    value = row[column]
    if re.fullmatch(r"-?[0-9]+", value) is None:
        raise _fail(column, value, number, "not an integer")
    return int(value)


def _checked_row(row: dict, number: int) -> None:
    """Raise `CorpusLayoutError` for the first value of `row` outside the allowed ones."""
    for column, allowed in (("role", ROLES), ("condition", CONDITIONS), ("outcome", OUTCOMES)):
        if row[column] not in allowed:
            raise _fail(column, row[column], number, f"not one of {sorted(allowed)}")
    for slot in _SLOTS:
        if row[f"{slot}Status"] not in STATUSES:
            raise _fail(f"{slot}Status", row[f"{slot}Status"], number, f"not one of {sorted(STATUSES)}")
        for part, highest in _COLOUR_RANGE.items():
            column = f"{slot}Col{part}"
            if not 0 <= _integer(row, column, number) <= highest:
                raise _fail(column, row[column], number, f"outside 0..{highest}")
    statuses = {row[f"{slot}Status"] for slot in _SLOTS}
    if statuses != STATUSES:
        found = [row[f"{slot}Status"] for slot in _SLOTS]
        raise _fail(
            "clickStatus, alt1Status, alt2Status", ",".join(found), number, "not each of target, distr1, distr2 once"
        )
    _integer(row, "roundNum", number)
    try:
        finite = math.isfinite(float(row["msgTime"]))
    except ValueError:
        finite = False
    if not finite:
        raise _fail("msgTime", row["msgTime"], number, "not a finite number")


def _round_of(game: str, number: int, row: dict, description: str) -> Round:
    """Build a round from one of its rows, with the colours in a hashed order instead of slot order."""
    canonical: list[Colour | None] = [None, None, None]  # target, distr1, distr2
    clicked_canonical = 0
    for slot in _SLOTS:
        index = ("target", "distr1", "distr2").index(row[f"{slot}Status"])
        canonical[index] = cast(Colour, tuple(int(row[f"{slot}Col{part}"]) for part in "HSL"))
        if slot == "click":
            clicked_canonical = index
    order = sorted(range(3), key=lambda i: hashlib.sha256(f"round:{game}:{number}:{i}".encode()).hexdigest())
    return Round(
        game=game,
        number=number,
        condition=row["condition"],
        colours=cast(tuple[Colour, Colour, Colour], tuple(canonical[i] for i in order)),
        target=order.index(0),
        clicked=order.index(clicked_canonical),
        human_correct=row["clickStatus"] == "target",
        description=description,
    )


def load_corpus(path: Path) -> Corpus:
    """Read and check the corpus file; rounds without a speaker line are dropped and counted."""
    first_row: dict[tuple[str, int], dict] = {}
    lines: dict[tuple[str, int], list[tuple[float, int, str]]] = {}
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        missing = [column for column in _REQUIRED if column not in (reader.fieldnames or ())]
        if missing:
            raise CorpusLayoutError(f"missing column(s): {', '.join(missing)}")
        for number, row in enumerate(reader, start=1):
            _checked_row(row, number)
            key = (row["gameid"], int(row["roundNum"]))
            first = first_row.setdefault(key, row)
            for column in _ROUND_COLUMNS:
                if row[column] != first[column]:
                    raise _fail(
                        column,
                        row[column],
                        number,
                        f"differs from {first[column]!r} on an earlier row of the same round",
                    )
            lines.setdefault(key, [])
            if row["role"] == "speaker":
                lines[key].append((float(row["msgTime"]), number, row["contents"]))

    rounds: list[Round] = []
    no_message = 0
    for (game, number), row in first_row.items():
        description = normalise(" ".join(text for _, _, text in sorted(lines[(game, number)])))
        if not description:
            no_message += 1
            continue
        rounds.append(_round_of(game, number, row, description))
    return Corpus(rounds=tuple(rounds), no_message=no_message)


def build_inventory(rounds: list[Round], threshold: int) -> list[str]:
    """Descriptions used at least `threshold` times, most used first, ties in alphabetical order."""
    counts = Counter(round_.description for round_ in rounds)
    return sorted((d for d, n in counts.items() if n >= threshold), key=lambda d: (-counts[d], d))


def split_rounds(corpus: Corpus, split: str, *, half: str | None = None) -> list[Round]:
    """The rounds of the games in `split`; with `half`, only training games of that half."""
    if half not in (None, "A", "B"):
        raise ValueError(f"half must be 'A' or 'B', not {half!r}")
    if half is not None and split != "train":
        raise ValueError(f"half is only allowed for the train split, not {split!r}")
    return [
        round_
        for round_ in corpus.rounds
        if split_of(round_.game) == split and (half is None or half_of(round_.game) == half)
    ]
