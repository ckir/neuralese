"""The comparison rule: a translator beats another score only by more than the noise."""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch

_RULES = ("beats", "not_worse")


@dataclass(frozen=True)
class Comparison:
    name: str  # e.g. "direct", "random", "control"
    kind: str  # "baseline" | "control" | "reference" | "earlier-stage"
    translator: float  # mean of a
    other: float  # mean of b
    margin: float  # translator - other
    seed_figure: float
    item_figure: float
    rule: str  # "beats" | "not_worse"
    passed: bool


def _paired(a: Sequence[float], b: Sequence[float]) -> torch.Tensor:
    """Per-item differences a - b, as float64; the inputs must pair up item for item."""
    if len(a) != len(b):
        raise ValueError(f"a and b must have the same length, got {len(a)} and {len(b)}")
    if len(a) == 0:
        raise ValueError("a and b must not be empty")
    first, second = torch.tensor(list(a), dtype=torch.float64), torch.tensor(list(b), dtype=torch.float64)
    if not (first.isfinite().all() and second.isfinite().all()):
        raise ValueError("a and b must be finite")
    return first - second


def seed_figure(per_seed_scores: Sequence[float], *, deterministic: bool = False) -> float:
    """Spread across training seeds: max - min of the per-seed overall scores."""
    if deterministic:
        return 0.0
    if len(per_seed_scores) < 3:
        raise ValueError("at least three seeds")
    if not all(math.isfinite(score) for score in per_seed_scores):
        raise ValueError("seed scores must be finite")
    return float(max(per_seed_scores) - min(per_seed_scores))


def item_figure(
    a: Sequence[float], b: Sequence[float], *, resamples: int = 2000, seed: int = 0
) -> float:
    """Half-width of the 95% percentile interval of mean(a - b), paired bootstrap over items."""
    diffs = _paired(a, b)
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randint(len(diffs), (resamples, len(diffs)), generator=generator)
    means = diffs[indices].mean(dim=1)
    bounds = torch.quantile(means, torch.tensor([0.025, 0.975], dtype=torch.float64))
    return float((bounds[1] - bounds[0]) / 2)


def compare(
    name: str,
    kind: str,
    a: Sequence[float],
    b: Sequence[float],
    *,
    per_seed_scores: Sequence[float] = (),
    deterministic: bool = False,
    rule: str = "beats",
    resamples: int = 2000,
    seed: int = 0,
) -> Comparison:
    """Compare translator scores `a` with another's `b`, item for item, under `rule`."""
    if rule not in _RULES:
        raise ValueError(f"rule must be one of {_RULES}, got {rule!r}")
    diffs = _paired(a, b)
    translator = float(torch.tensor(list(a), dtype=torch.float64).mean())
    other = float(torch.tensor(list(b), dtype=torch.float64).mean())
    margin = translator - other
    seeds = seed_figure(per_seed_scores, deterministic=deterministic)
    items = item_figure(a, b, resamples=resamples, seed=seed)
    noise = max(seeds, items)
    passed = margin > noise if rule == "beats" else margin >= -noise
    return Comparison(
        name=name,
        kind=kind,
        translator=translator,
        other=other,
        margin=margin,
        seed_figure=seeds,
        item_figure=items,
        rule=rule,
        passed=passed,
    )
