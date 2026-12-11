"""The score record: what a printed score may claim, and the one place a final score is written."""

import json
import math
import os
import tempfile
from dataclasses import asdict, dataclass
from numbers import Real
from pathlib import Path

from neuralese.provenance import code_version, library_versions
from neuralese.scoring.compare import Comparison

_SPLITS = ("development", "test")
_KINDS = ("baseline", "control", "earlier-stage", "reference")


class BareScoreError(ValueError):
    """A translator score was about to be reported without its baseline and control."""


class FinalExistsError(RuntimeError):
    """A final score is already written for this measurement; it is written once."""


@dataclass(frozen=True)
class ScoreRecord:
    what: str  # e.g. "messages/transfer/target"
    split: str  # "development" | "test"
    n_items: int
    translator: float
    comparisons: tuple[Comparison, ...]
    verdict: bool
    deciding: str  # name of the measure that decides the verdict
    parts: dict[str, float]  # named sub-scores (per condition, halves, rates)
    model: dict[str, object]  # {"id":..., "revision":...} or dataclasses.asdict(StoredRecord)
    data_sha256: str
    number_format: str
    seeds: tuple[int, ...]
    code_version: str
    library_versions: dict[str, str]


def _require_baseline_and_control(comparisons: tuple[Comparison, ...]) -> None:
    kinds = {comparison.kind for comparison in comparisons}
    if "baseline" not in kinds or "control" not in kinds:
        raise BareScoreError("a translator score is never reported on its own")


def _derived_verdict(comparisons: tuple[Comparison, ...]) -> bool:
    """True when every comparison that is not a reference passed."""
    return all(comparison.passed for comparison in comparisons if comparison.kind != "reference")


def _derived_passed(comparison: Comparison) -> bool:
    """The `passed` a comparison must have, from its rule, margin and noise figures."""
    noise = max(comparison.seed_figure, comparison.item_figure)
    if comparison.rule == "beats":
        return comparison.margin > noise
    return comparison.margin >= -noise


def _check_headline(n_items: int, translator: float, comparisons: tuple[Comparison, ...]) -> None:
    """The headline must agree with what the comparisons were computed from."""
    if not math.isfinite(translator):
        raise ValueError(f"the translator score must be finite, got {translator!r}")
    if n_items < 1:
        raise ValueError(f"n_items must be at least 1, got {n_items}")
    for comparison in comparisons:
        if not all(math.isfinite(v) for v in (comparison.translator, comparison.other, comparison.margin)):
            raise ValueError(f"comparison {comparison.name}: translator, other and margin must be finite")
        if comparison.kind != "reference" and not math.isclose(
            comparison.translator, translator, rel_tol=1e-9, abs_tol=1e-9
        ):
            raise ValueError(
                f"comparison {comparison.name}: its translator mean {comparison.translator!r} "
                f"does not match the record's translator {translator!r}"
            )
        if comparison.rule not in ("beats", "not_worse"):
            raise ValueError(f"comparison {comparison.name}: unknown rule {comparison.rule!r}")
        if not math.isclose(comparison.margin, comparison.translator - comparison.other, rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError(f"comparison {comparison.name}: margin {comparison.margin!r} is not translator - other")
        if not all(math.isfinite(figure) and figure >= 0 for figure in (comparison.seed_figure, comparison.item_figure)):
            raise ValueError(
                f"comparison {comparison.name}: seed_figure and item_figure must be finite and not negative"
            )
        if comparison.passed != _derived_passed(comparison):
            raise ValueError(f"comparison {comparison.name}: passed does not match its margin")


def _check_consistent(record: ScoreRecord) -> None:
    """A record may be shown or serialised only if it is not bare and agrees with itself."""
    _require_baseline_and_control(record.comparisons)
    _check_headline(record.n_items, record.translator, record.comparisons)
    if record.verdict != _derived_verdict(record.comparisons):
        raise ValueError("verdict does not match comparisons")
    for name, value in record.parts.items():
        if isinstance(value, Real) and not math.isfinite(value):  # a non-number is left alone
            raise ValueError(f"part {name!r} must be finite, got {value!r}")


def make_record(
    *,
    what: str,
    split: str,
    n_items: int,
    translator: float,
    comparisons,
    deciding: str,
    parts: dict[str, float],
    model: dict[str, object],
    data_sha256: str,
    number_format: str,
    seeds,
) -> ScoreRecord:
    if split not in _SPLITS:
        raise ValueError(f"split must be one of {_SPLITS}, got {split!r}")
    comparisons = tuple(comparisons)
    for comparison in comparisons:
        if comparison.kind not in _KINDS:
            raise ValueError(
                f"comparison {comparison.name!r} has kind {comparison.kind!r}, "
                f"which must be one of {_KINDS}"
            )
    _require_baseline_and_control(comparisons)
    _check_headline(n_items, translator, comparisons)
    record = ScoreRecord(
        what=what,
        split=split,
        n_items=n_items,
        translator=translator,
        comparisons=comparisons,
        verdict=_derived_verdict(comparisons),
        deciding=deciding,
        parts=dict(parts),
        model=dict(model),
        data_sha256=data_sha256,
        number_format=number_format,
        seeds=tuple(seeds),
        code_version=code_version(),
        library_versions=library_versions(),
    )
    _check_consistent(record)  # the numeric parts too, as when it is shown or saved
    return record


def _comparison_line(comparison: Comparison) -> str:
    return (
        f"vs {comparison.name} ({comparison.kind}, {comparison.rule}): "
        f"other {comparison.other:.4f}, margin {comparison.margin:+.4f}, "
        f"seed figure {comparison.seed_figure:.4f}, item figure {comparison.item_figure:.4f}"
    )


def _failure_line(comparison: Comparison) -> str:
    if comparison.rule == "not_worse":
        return f"not as good as {comparison.name}"
    return f"not better than {comparison.name}"


def render(record: ScoreRecord) -> str:
    """The report: translator line, one line per comparison, the verdict, then provenance.

    Every failed comparison except a reference is named; a reference comparison is shown
    but never fails the score.
    """
    _check_consistent(record)
    lines = [
        f"translator ({record.what}, {record.split}, {record.n_items} items): "
        f"{record.translator:.4f}"
    ]
    lines.extend(_comparison_line(comparison) for comparison in record.comparisons)
    if record.verdict:
        lines.append("PASS")
    else:
        lines.extend(
            _failure_line(comparison)
            for comparison in record.comparisons
            if comparison.kind != "reference" and not comparison.passed
        )
    lines.append(f"deciding measure: {record.deciding}")
    for name, value in record.parts.items():
        lines.append(f"part {name}: {value:.4f}")
    lines.append(f"model: {json.dumps(record.model, sort_keys=True)}")
    lines.append(f"data sha256: {record.data_sha256}")
    lines.append(f"number format: {record.number_format}")
    lines.append(f"seeds: {', '.join(str(seed) for seed in record.seeds)}")
    lines.append(f"code version: {record.code_version}")
    versions = ", ".join(f"{name} {version}" for name, version in record.library_versions.items())
    lines.append(f"libraries: {versions}")
    return "\n".join(lines)


def to_json(record: ScoreRecord) -> str:
    _check_consistent(record)
    return json.dumps(asdict(record), sort_keys=True, indent=2, allow_nan=False) + "\n"


def write_final(record: ScoreRecord, directory: Path) -> Path:
    """Write a test-split record once; a second write for the same measurement is refused."""
    if record.split != "test":
        raise ValueError(f"only test-split records are written as final, got {record.split!r}")
    text = to_json(record)  # before the file exists: a failure here must leave nothing behind
    path = directory / (record.what.replace("/", "_") + ".final.json")
    directory.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(dir=directory, prefix=path.name + ".", suffix=".part")
    temp = Path(name)
    try:
        with os.fdopen(descriptor, "w") as handle:
            handle.write(text)
        os.link(temp, path)  # whole or not at all; FileExistsError when the final score exists
    except FileExistsError:
        raise FinalExistsError(f"{path} already exists; a final score is written once") from None
    finally:
        temp.unlink(missing_ok=True)
    return path
