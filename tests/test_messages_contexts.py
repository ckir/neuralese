import hashlib
from dataclasses import replace

import pytest
import torch

from neuralese.messages import contexts
from neuralese.messages.colour import ciede2000, condition_of, to_lab
from neuralese.messages.contexts import (
    Context,
    ContextError,
    _candidate_lab,
    generate_context,
    key_generator,
    round_contexts,
    shuffled,
    single_thread,
    torch_threads,
)
from neuralese.messages.corpus import Round
from neuralese.messages.settings import Settings

SETTINGS = Settings()
TARGET = (200, 70, 50)


def distances(context: Context) -> tuple[float, float, float]:
    labs = to_lab(torch.tensor(context.colours, dtype=torch.float64))
    target = context.target
    first, second = [i for i in range(3) if i != target]
    return (
        ciede2000(labs[target], labs[first]).item(),
        ciede2000(labs[target], labs[second]).item(),
        ciede2000(labs[first], labs[second]).item(),
    )


def make_round(condition: str = "split", target: int = 1) -> Round:
    colours = [(10, 60, 50), (200, 70, 50), (90, 40, 50)]
    return Round("g7", 12, condition, tuple(colours), target, target, True, "blue")


def test_generated_context_has_the_condition():
    for condition in ("far", "split", "close"):
        for number in range(30):
            generator = key_generator(f"check:{condition}:{number}")
            context = generate_context(TARGET, condition, generator, settings=SETTINGS)
            assert condition_of(context.colours, context.target, settings=SETTINGS) == condition
            assert min(distances(context)) >= SETTINGS.min_difference
            assert context.colours[context.target] == TARGET
            assert all(
                lightness == 50 and 0 <= h <= 359 and 0 <= s <= 99
                for h, s, lightness in context.colours
                if (h, s, lightness) != TARGET
            )


def test_generated_contexts_are_keyed():
    first = generate_context(TARGET, "split", key_generator("alpha"), settings=SETTINGS)
    again = generate_context(TARGET, "split", key_generator("alpha"), settings=SETTINGS)
    other = generate_context(TARGET, "split", key_generator("beta"), settings=SETTINGS)
    assert first == again
    assert first != other


def test_key_generator_seeds_from_the_hash():
    seed = int(hashlib.sha256(b"some key").hexdigest()[:16], 16)
    expected = torch.Generator().manual_seed(seed)
    assert (
        torch.randint(0, 1000, (5,), generator=key_generator("some key")).tolist()
        == torch.randint(0, 1000, (5,), generator=expected).tolist()
    )


def test_round_contexts_translate_starts_with_the_round():
    round = make_round()
    contexts = round_contexts(round, "translate", settings=SETTINGS)
    assert len(contexts) == SETTINGS.translate_contexts
    assert contexts[0] == Context(round.colours, round.target)
    assert all(c.colours[c.target] == round.colours[round.target] for c in contexts)
    assert all(condition_of(c.colours, c.target, settings=SETTINGS) == "split" for c in contexts[1:])
    assert contexts == round_contexts(round, "translate", settings=SETTINGS)
    transfer = round_contexts(round, "transfer", settings=SETTINGS)
    assert len(transfer) == SETTINGS.transfer_contexts
    assert transfer != contexts[: len(transfer)]
    assert transfer == round_contexts(round, "transfer", settings=SETTINGS)
    smaller = replace(SETTINGS, translate_contexts=3, transfer_contexts=2)
    assert len(round_contexts(round, "translate", settings=smaller)) == 3
    assert len(round_contexts(round, "transfer", settings=smaller)) == 2
    with pytest.raises(ValueError):
        round_contexts(round, "other", settings=SETTINGS)


def test_round_contexts_are_keyed_by_game_and_number():
    first = make_round()
    other = Round("g8", 12, "split", first.colours, 1, 1, True, "blue")
    assert round_contexts(first, "transfer", settings=SETTINGS) != round_contexts(other, "transfer", settings=SETTINGS)


def test_target_position_is_spread():
    seen = set()
    for number in range(60):
        context = generate_context(TARGET, "far", key_generator(f"spread:{number}"), settings=SETTINGS)
        seen.add(context.target)
    assert seen == {0, 1, 2}


def test_shuffled_keeps_colours_and_moves_the_target():
    context = Context(((1, 2, 50), (3, 4, 50), (5, 6, 50)), 2)
    result = shuffled(context, "k")
    assert sorted(result.colours) == sorted(context.colours)
    assert result.colours[result.target] == context.colours[context.target]
    order = torch.randperm(3, generator=key_generator("k")).tolist()
    assert order != [0, 1, 2]  # the target move below is not vacuous
    assert result.colours == tuple(context.colours[i] for i in order)
    assert shuffled(context, "k") == result


def test_impossible_condition_raises_context_error():
    settings = replace(SETTINGS, close_below=0.5, min_difference=0.4, max_candidates=512)
    with pytest.raises(ContextError, match=rf"close.*{TARGET}|{TARGET}.*close"):
        generate_context(TARGET, "close", key_generator("x"), settings=settings)


# Measured: `to_lab` on a single candidate differs from its value inside a batch in 2,162 of the 36,000 candidates,
# by up to 1.1e-13 (its matmul is not batch-size invariant). That is why the target and the first colour stay on
# `to_lab`, and why the table is used only for batches of 256.
def test_candidate_lab_table_equals_to_lab_on_any_batch():
    table = _candidate_lab()
    assert table.shape == (360, 100, 3) and table.dtype == torch.float64
    hue, saturation = torch.meshgrid(torch.arange(360), torch.arange(100), indexing="ij")
    everything = torch.stack([hue.reshape(-1), saturation.reshape(-1), torch.full((36000,), 50)], dim=-1)
    # (a) all 36,000 candidates as one batch
    assert torch.equal(table[everything[:, 0], everything[:, 1]], to_lab(everything))
    # (b) 50 batches of 256, in the stack layout `_draw` builds
    generator = key_generator("table-batches")
    for _ in range(50):
        h = torch.randint(0, 360, (256,), generator=generator)
        s = torch.randint(0, 100, (256,), generator=generator)
        candidates = torch.stack([h, s, torch.full((256,), 50)], dim=-1)
        assert torch.equal(table[h, s], to_lab(candidates))


def test_candidate_lab_table_equals_to_lab_on_many_batches_of_256():
    table = _candidate_lab()
    generator = key_generator("table-many-batches")
    for _ in range(500):
        h = torch.randint(0, 360, (256,), generator=generator)
        s = torch.randint(0, 100, (256,), generator=generator)
        candidates = torch.stack([h, s, torch.full((256,), 50)], dim=-1)
        assert torch.equal(table[h, s], to_lab(candidates))


def test_draw_uses_to_lab_for_other_batch_sizes(monkeypatch):
    import neuralese.messages.contexts as contexts

    seen = []
    real = contexts.to_lab

    def spy(colours):
        seen.append(tuple(colours.shape))
        return real(colours)

    contexts._candidate_lab()  # warm the table first, so that only candidate conversions reach the spy
    monkeypatch.setattr(contexts, "to_lab", spy)
    settings = replace(SETTINGS, candidate_batch=100)
    first = contexts._draw(
        key_generator("other-size"),
        lambda labs: torch.ones(len(labs), dtype=torch.bool),
        target=TARGET,
        condition="far",
        settings=settings,
    )
    assert seen == [(100, 3)]
    assert first[2] == 50
    # at the table's own batch size `to_lab` is not called on the candidates
    seen.clear()
    contexts._draw(
        key_generator("table-size"),
        lambda labs: torch.ones(len(labs), dtype=torch.bool),
        target=TARGET,
        condition="far",
        settings=SETTINGS,
    )
    assert seen == []


def _reference_draw(generator, qualifies, *, target, condition, settings):
    """The `_draw` of BASE 7e2cb54: `to_lab` per batch, no table."""
    drawn = 0
    while drawn < settings.max_candidates:
        size = min(settings.candidate_batch, settings.max_candidates - drawn)
        hue = torch.randint(0, 360, (size,), generator=generator)
        saturation = torch.randint(0, 100, (size,), generator=generator)
        candidates = torch.stack([hue, saturation, torch.full((size,), 50)], dim=-1)
        mask = qualifies(to_lab(candidates))
        if mask.any():
            hue, saturation, lightness = candidates[int(mask.nonzero()[0])].tolist()
            return (hue, saturation, lightness)
        drawn += size
    raise ContextError(f"no {condition} context for target {target} within {settings.max_candidates} candidates")


def _reference_generate_context(target, condition, generator, *, settings):
    """The `generate_context` of BASE 7e2cb54, over the reference draw."""
    if condition not in ("far", "split", "close"):
        raise ValueError(f"unknown condition {condition!r}")
    cut, minimum = settings.close_below, settings.min_difference
    target_lab = to_lab(torch.tensor(target, dtype=torch.float64))
    keywords = {"target": target, "condition": condition, "settings": settings}

    def in_band(distance, low, high):
        return (distance >= low) & (distance < high)

    def first_ok(labs):
        distance = ciede2000(target_lab, labs)
        return distance >= cut if condition == "far" else in_band(distance, minimum, cut)

    first = _reference_draw(generator, first_ok, **keywords)
    first_lab = to_lab(torch.tensor(first, dtype=torch.float64))

    def second_ok(labs):
        to_target, to_first = ciede2000(target_lab, labs), ciede2000(first_lab, labs)
        if condition == "close":
            return in_band(to_target, minimum, cut) & in_band(to_first, minimum, cut)
        return (to_target >= cut) & (to_first >= cut)

    second = _reference_draw(generator, second_ok, **keywords)
    order = torch.randperm(3, generator=generator).tolist()
    triple = (target, first, second)
    return Context(tuple(triple[i] for i in order), order.index(0))


def _reference_round_contexts(round, kind, *, settings):
    generator = key_generator(f"{kind}:{round.game}:{round.number}")
    own = [Context(round.colours, round.target)] if kind == "translate" else []
    count = settings.translate_contexts - 1 if kind == "translate" else settings.transfer_contexts
    target = round.colours[round.target]
    return own + [
        _reference_generate_context(target, round.condition, generator, settings=settings) for _ in range(count)
    ]


def synthetic_rounds(count: int = 90) -> list[Round]:
    """`count` rounds, evenly over the three conditions, with targets spread over hue and saturation at L=50."""
    rounds = []
    for i in range(count):
        condition = ("far", "split", "close")[i % 3]
        target = ((i * 37) % 360, (i * 11) % 100, 50)
        colours = ((10, 60, 50), target, (90, 40, 50))
        rounds.append(Round(f"s{i}", i, condition, colours, 1, 1, True, "blue"))
    return rounds


def test_round_contexts_are_unchanged_by_the_table():
    for r in synthetic_rounds():
        for kind in ("translate", "transfer"):
            assert round_contexts(r, kind, settings=SETTINGS) == _reference_round_contexts(r, kind, settings=SETTINGS)


def test_single_thread_restores_the_thread_count():
    original = torch.get_num_threads()
    try:
        torch.set_num_threads(3)
        with single_thread():
            assert torch.get_num_threads() == 1
        assert torch.get_num_threads() == 3
        with pytest.raises(RuntimeError, match="boom"):
            with single_thread():
                assert torch.get_num_threads() == 1
                raise RuntimeError("boom")
        assert torch.get_num_threads() == 3
    finally:
        torch.set_num_threads(original)


def test_contexts_match_across_thread_counts():
    original = torch.get_num_threads()
    rounds = synthetic_rounds(30)
    try:
        torch.set_num_threads(4)
        contexts._candidate_lab.cache_clear()
        many = [round_contexts(r, "transfer", settings=SETTINGS) for r in rounds]
        with single_thread():
            contexts._candidate_lab.cache_clear()
            one = [round_contexts(r, "transfer", settings=SETTINGS) for r in rounds]
        assert one == many
    finally:
        torch.set_num_threads(original)


def test_torch_threads_sets_and_restores_the_count():
    original = torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        with torch_threads(3):
            assert torch.get_num_threads() == 3
        assert torch.get_num_threads() == 2
        with pytest.raises(RuntimeError, match="boom"):
            with torch_threads(3):
                raise RuntimeError("boom")
        assert torch.get_num_threads() == 2
    finally:
        torch.set_num_threads(original)


def test_training_threads_default_to_the_published_count():
    assert Settings().compute_threads == 8
