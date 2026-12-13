"""Keyed random generators and generated contexts: a target colour with two distractors."""

import hashlib
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cache

import torch

from neuralese.messages.colour import ciede2000, to_lab
from neuralese.messages.corpus import Colour, Round
from neuralese.messages.settings import Settings


class ContextError(RuntimeError):
    """No context of the wanted condition could be generated for a colour."""


@dataclass(frozen=True)
class Context:
    colours: tuple[Colour, Colour, Colour]
    target: int


def key_generator(key: str) -> torch.Generator:
    """A CPU generator seeded from the first 16 hex digits of the key's SHA-256."""
    return torch.Generator().manual_seed(int(hashlib.sha256(key.encode()).hexdigest()[:16], 16))


# `to_lab`'s matmul is not batch-size invariant in the last bit; the table was verified exact only against batches of this size.
_TABLE_BATCH = 256


@cache
def _candidate_lab() -> torch.Tensor:
    """`to_lab` of every candidate (hue, saturation, 50): [360, 100, 3] float64, built on first use."""
    hue, saturation = torch.meshgrid(torch.arange(360), torch.arange(100), indexing="ij")
    return to_lab(torch.stack([hue, saturation, torch.full_like(hue, 50)], dim=-1))


@contextmanager
def torch_threads(count: int) -> Iterator[None]:
    """Run the block with `count` intra-op threads, then restore the previous count, also on an error."""
    saved = torch.get_num_threads()
    torch.set_num_threads(count)
    try:
        yield
    finally:
        torch.set_num_threads(saved)


@contextmanager
def single_thread() -> Iterator[None]:
    """Run the block with one intra-op thread (tiny tensors do not pay for eight), then restore the count."""
    with torch_threads(1):
        yield


def _draw(
    generator: torch.Generator,
    qualifies,
    *,
    target: Colour,
    condition: str,
    settings: Settings,
) -> Colour:
    """Draw batches of (hue, saturation, 50) candidates; return the first that `qualifies` (a Lab -> mask function)."""
    drawn = 0
    while drawn < settings.max_candidates:
        size = min(settings.candidate_batch, settings.max_candidates - drawn)
        hue = torch.randint(0, 360, (size,), generator=generator)
        saturation = torch.randint(0, 100, (size,), generator=generator)
        candidates = torch.stack([hue, saturation, torch.full((size,), 50)], dim=-1)
        labs = _candidate_lab()[hue, saturation] if size == _TABLE_BATCH else to_lab(candidates)
        mask = qualifies(labs)
        if mask.any():
            hue, saturation, lightness = candidates[int(mask.nonzero()[0])].tolist()
            return (hue, saturation, lightness)
        drawn += size
    raise ContextError(
        f"no {condition} context for target {target} within {settings.max_candidates} candidates"
    )


def _in_band(distance: torch.Tensor, low: float, high: float) -> torch.Tensor:
    return (distance >= low) & (distance < high)


def generate_context(target: Colour, condition: str, generator: torch.Generator, *, settings: Settings) -> Context:
    """A context of the wanted condition around `target`, with the colours put in a random order."""
    if condition not in ("far", "split", "close"):
        raise ValueError(f"unknown condition {condition!r}")
    cut, minimum = settings.close_below, settings.min_difference
    target_lab = to_lab(torch.tensor(target, dtype=torch.float64))
    keywords = {"target": target, "condition": condition, "settings": settings}

    def first_ok(labs: torch.Tensor) -> torch.Tensor:
        distance = ciede2000(target_lab, labs)
        return distance >= cut if condition == "far" else _in_band(distance, minimum, cut)

    first = _draw(generator, first_ok, **keywords)
    first_lab = to_lab(torch.tensor(first, dtype=torch.float64))

    def second_ok(labs: torch.Tensor) -> torch.Tensor:
        to_target, to_first = ciede2000(target_lab, labs), ciede2000(first_lab, labs)
        if condition == "close":
            return _in_band(to_target, minimum, cut) & _in_band(to_first, minimum, cut)
        return (to_target >= cut) & (to_first >= cut)

    second = _draw(generator, second_ok, **keywords)
    order = torch.randperm(3, generator=generator).tolist()
    triple = (target, first, second)
    return Context(tuple(triple[i] for i in order), order.index(0))


def round_contexts(round: Round, kind: str, *, settings: Settings) -> list[Context]:
    """The contexts a round is translated or transferred over: its own (translate only) plus generated ones."""
    if kind not in ("translate", "transfer"):
        raise ValueError(f"kind must be 'translate' or 'transfer', not {kind!r}")
    generator = key_generator(f"{kind}:{round.game}:{round.number}")
    own = [Context(round.colours, round.target)] if kind == "translate" else []
    count = settings.translate_contexts - 1 if kind == "translate" else settings.transfer_contexts
    target = round.colours[round.target]
    return own + [generate_context(target, round.condition, generator, settings=settings) for _ in range(count)]


def shuffled(context: Context, key: str) -> Context:
    """The same colours in the order of `torch.randperm(3)` under `key`, the target index moved with them."""
    order = torch.randperm(3, generator=key_generator(key)).tolist()
    return Context(tuple(context.colours[i] for i in order), order.index(context.target))
