"""The score record: what a printed score may claim, and the one place a final score is written."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from neuralese.provenance import code_version, library_versions
from neuralese.scoring.compare import Comparison

_SPLITS = ("development", "test")
_GATING_KINDS = ("baseline", "control", "earlier-stage")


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
    _require_baseline_and_control(comparisons)
    verdict = all(
        comparison.passed for comparison in comparisons if comparison.kind in _GATING_KINDS
    )
    return ScoreRecord(
        what=what,
        split=split,
        n_items=n_items,
        translator=translator,
        comparisons=comparisons,
        verdict=verdict,
        deciding=deciding,
        parts=dict(parts),
        model=dict(model),
        data_sha256=data_sha256,
        number_format=number_format,
        seeds=tuple(seeds),
        code_version=code_version(),
        library_versions=library_versions(),
    )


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

    Only comparisons that count toward the verdict are named as failures; a reference
    comparison is shown but never fails the score.
    """
    _require_baseline_and_control(record.comparisons)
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
            if comparison.kind in _GATING_KINDS and not comparison.passed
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
    return json.dumps(asdict(record), sort_keys=True, indent=2) + "\n"


def write_final(record: ScoreRecord, directory: Path) -> Path:
    """Write a test-split record once; a second write for the same measurement is refused."""
    if record.split != "test":
        raise ValueError(f"only test-split records are written as final, got {record.split!r}")
    path = directory / (record.what.replace("/", "_") + ".final.json")
    try:
        with open(path, "x") as handle:
            handle.write(to_json(record))
    except FileExistsError:
        raise FinalExistsError(f"{path} already exists; a final score is written once") from None
    return path
