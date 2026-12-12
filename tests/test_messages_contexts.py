import hashlib
from dataclasses import replace

import pytest
import torch

from neuralese.messages.colour import ciede2000, condition_of, to_lab
from neuralese.messages.contexts import (
    Context,
    ContextError,
    generate_context,
    key_generator,
    round_contexts,
    shuffled,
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
            assert all(l == 50 and 0 <= h <= 359 and 0 <= s <= 99 for h, s, l in context.colours if (h, s, l) != TARGET)


def test_generated_contexts_are_keyed():
    first = generate_context(TARGET, "split", key_generator("alpha"), settings=SETTINGS)
    again = generate_context(TARGET, "split", key_generator("alpha"), settings=SETTINGS)
    other = generate_context(TARGET, "split", key_generator("beta"), settings=SETTINGS)
    assert first == again
    assert first != other


def test_key_generator_seeds_from_the_hash():
    seed = int(hashlib.sha256(b"some key").hexdigest()[:16], 16)
    expected = torch.Generator().manual_seed(seed)
    assert torch.randint(0, 1000, (5,), generator=key_generator("some key")).tolist() == torch.randint(
        0, 1000, (5,), generator=expected
    ).tolist()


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
