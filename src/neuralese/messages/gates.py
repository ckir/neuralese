"""The two stop points of stage 2: the yardstick report and the agent gate."""

import torch

from neuralese.messages.corpus import CONDITIONS, Round
from neuralese.messages.settings import Settings
from neuralese.scoring.compare import compare

_BATCH = 1024
_ORDER = ("far", "split", "close")  # CONDITIONS is a set; the report lists the conditions in this order
assert set(_ORDER) == CONDITIONS


def _share(hits: int, total: int) -> float | None:
    """`hits / total`, or None when there are no such rounds."""
    return hits / total if total else None


def _picks(listener, rounds: list[Round]) -> list[int]:
    """The colour the listener gives the highest score in each round, with the round's own colours."""
    picks: list[int] = []
    with torch.inference_mode():
        for start in range(0, len(rounds), _BATCH):
            chunk = rounds[start : start + _BATCH]
            colours = torch.tensor([round_.colours for round_ in chunk])
            logits = listener([round_.description for round_ in chunk], colours)
            picks.extend(logits.argmax(dim=-1).tolist())
    return picks


def yardstick_report(
    listener, vocabulary, rounds: list[Round], *, inventories: dict[int, set[str]], settings: Settings
) -> dict:
    """How well `listener` picks the true target of `rounds` from their descriptions.

    `inventories` maps each threshold T of `settings.inventory_grid` to the set of descriptions the
    translator could choose from at that T. `vocabulary` is accepted for the interface and unused.
    A group with no rounds reports None.
    """
    picks = _picks(listener, rounds)
    found = [(round_, pick) for round_, pick in zip(rounds, picks)]

    def accuracy(selected: list[tuple[Round, int]]) -> float | None:
        return _share(sum(pick == round_.target for round_, pick in selected), len(selected))

    def agreement(selected: list[tuple[Round, int]]) -> float | None:
        return _share(sum(pick == round_.clicked for round_, pick in selected), len(selected))

    def of(condition: str, right: bool | None = None) -> list[tuple[Round, int]]:
        return [
            (round_, pick)
            for round_, pick in found
            if round_.condition == condition and (right is None or round_.human_correct == right)
        ]

    overall = accuracy(found) or 0.0
    return {
        "accuracy": overall,
        "passed": overall >= settings.yardstick,
        "by_condition": {condition: accuracy(of(condition)) for condition in _ORDER},
        "by_condition_and_human_outcome": {
            f"{condition}/{'right' if right else 'wrong'}": accuracy(of(condition, right))
            for condition in _ORDER
            for right in (True, False)
        },
        "agreement_with_human_clicks": {
            "overall": agreement(found),
            **{condition: agreement(of(condition)) for condition in _ORDER},
        },
        "inventory_coverage": {
            str(threshold): _share(
                sum(round_.description in inventories[threshold] for round_ in rounds), len(rounds)
            )
            for threshold in settings.inventory_grid
        },
        "rounds": len(rounds),
    }


def agent_gate(success: dict[str, list[list[float]]], *, settings: Settings) -> dict:
    """Do the agents beat chance (1/3) in every condition?

    `success[condition][s][i]` is 1.0 when seed s's listener picked round i's target. An item's score is
    its mean over the seeds; the stage 1 comparison against a constant 1/3 decides each condition, with the
    per-seed margins as the seed spread. `settings` is accepted for the interface.
    """
    by_condition = {}
    for condition in _ORDER:
        seeds = success[condition]
        items = torch.tensor(seeds, dtype=torch.float64).mean(dim=0).tolist()
        per_seed = [sum(scores) / len(scores) for scores in seeds]
        comparison = compare(
            "chance",
            "baseline",
            items,
            [1 / 3] * len(items),
            per_seed_scores=[mean - 1 / 3 for mean in per_seed],
        )
        by_condition[condition] = {
            "success": comparison.translator,
            "per_seed": per_seed,
            "margin": comparison.margin,
            "seed_figure": comparison.seed_figure,
            "item_figure": comparison.item_figure,
            "passed": comparison.passed,
        }
    return {"passed": all(entry["passed"] for entry in by_condition.values()), "by_condition": by_condition}
