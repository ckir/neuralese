from types import SimpleNamespace
from typing import ClassVar

import pytest
import torch

from neuralese.messages.agents import AgentListener, Speaker
from neuralese.messages.contexts import Context, shuffled
from neuralese.messages.corpus import Round
from neuralese.messages.items import agent_picks, item_scores, speaker_messages
from neuralese.messages.listener import Vocabulary
from tests.messages_corpus import tiny_settings

SETTINGS = tiny_settings()


class Reader:
    """A listener whose picks are easy to work out by hand: "hue" picks the colour with the highest
    hue, "sat" the one with the highest saturation."""

    vocabulary = Vocabulary(("hue", "sat"))
    seen_modes: ClassVar[list[bool]] = []

    def encode_text(self, descriptions):
        self.seen_modes.append(torch.is_inference_mode_enabled())
        table = {"hue": [1.0, 0.0], "sat": [0.0, 1.0]}
        return torch.tensor([table[d] for d in descriptions])

    def encode_colours(self, colours):
        return colours[..., :2].float()


FIRST = Context(((10, 50, 50), (90, 20, 50), (30, 80, 50)), 0)  # hue picks 1, sat picks 2
SECOND = Context(((5, 10, 50), (60, 90, 50), (80, 40, 50)), 1)  # hue picks 2, sat picks 1


def test_item_scores_mean_over_contexts_and_decline_is_zero():
    contexts = [[FIRST, SECOND], [SECOND, FIRST], [FIRST, SECOND]]
    english = ["hue", "sat", None]
    # hue on (FIRST, SECOND) picks (1, 2); sat on (SECOND, FIRST) picks (1, 2)
    agent = torch.tensor([[1, 1], [1, 0], [2, 1]])
    scores = item_scores(english, agent, contexts, Reader(), Reader.vocabulary)
    assert set(scores) == {"agree", "target"}
    assert scores["agree"].tolist() == [0.5, 0.5, 0.0]  # item 0 agrees in FIRST only, item 1 in SECOND only
    # item 0: human picks (1, 2) against targets (0, 1): neither; item 1: picks (1, 2) against (1, 0): the first
    assert scores["target"].tolist() == [0.0, 0.5, 0.0]
    assert scores["agree"].shape == scores["target"].shape == (3,)


def test_a_declined_item_scores_zero_even_when_it_would_have_matched():
    # the agent picked the target in both contexts and a human reading "hue" would too; the decline still scores 0
    contexts = [[Context(((90, 0, 50), (10, 0, 50), (20, 0, 50)), 0)] * 2]
    agent = torch.tensor([[0, 0]])
    assert item_scores(["hue"], agent, contexts, Reader(), Reader.vocabulary)["agree"].tolist() == [1.0]
    declined = item_scores([None], agent, contexts, Reader(), Reader.vocabulary)
    assert declined["agree"].tolist() == [0.0] and declined["target"].tolist() == [0.0]


def test_item_scores_with_every_item_declined():
    scores = item_scores(
        [None, None], torch.zeros(2, 2, dtype=torch.long), [[FIRST, SECOND]] * 2, Reader(), Reader.vocabulary
    )
    assert scores["agree"].tolist() == [0.0, 0.0] and scores["target"].tolist() == [0.0, 0.0]


def test_item_scores_run_in_inference_mode():
    Reader.seen_modes.clear()
    scores = item_scores(["hue"], torch.tensor([[1, 2]]), [[FIRST, SECOND]], Reader(), Reader.vocabulary)
    assert Reader.seen_modes == [True]
    assert not scores["agree"].requires_grad


def test_item_scores_rejects_misaligned_inputs():
    with pytest.raises(ValueError, match="2 descriptions"):
        item_scores(
            ["hue", "sat"], torch.zeros(3, 2, dtype=torch.long), [[FIRST, SECOND]] * 3, Reader(), Reader.vocabulary
        )


def test_item_scores_rejects_a_listener_with_another_vocabulary():
    with pytest.raises(ValueError, match="vocabulary"):
        item_scores(["hue"], torch.tensor([[1, 2]]), [[FIRST, SECOND]], Reader(), Vocabulary(("other",)))


def test_agent_picks_are_the_argmax_of_the_agent_listener_in_each_context():
    torch.manual_seed(5)
    listener = AgentListener(SETTINGS)
    messages = torch.randn(4, SETTINGS.message_width)
    contexts = [[FIRST, SECOND, FIRST], [SECOND, SECOND, FIRST], [FIRST, FIRST, FIRST], [SECOND, FIRST, SECOND]]
    picks = agent_picks(listener, messages, contexts)
    assert picks.shape == (4, 3)
    for item, row in enumerate(contexts):
        for slot, context in enumerate(row):
            with torch.no_grad():
                logits = listener(messages[item : item + 1], torch.tensor([context.colours]))
            assert picks[item, slot].item() == logits.argmax().item()


def test_agent_picks_run_in_inference_mode_and_keep_no_graph():
    modes = []

    class Spy(AgentListener):
        def forward(self, messages, colours):
            modes.append(torch.is_inference_mode_enabled())
            return super().forward(messages, colours)

    torch.manual_seed(1)
    picks = agent_picks(Spy(SETTINGS), torch.randn(2, SETTINGS.message_width), [[FIRST], [SECOND]])
    assert modes and all(modes)
    assert not picks.requires_grad


def test_agent_picks_need_the_same_number_of_contexts_for_every_item():
    listener = AgentListener(SETTINGS)
    with pytest.raises(ValueError, match="same number"):
        agent_picks(listener, torch.zeros(2, SETTINGS.message_width), [[FIRST, SECOND], [FIRST]])


def test_speaker_messages_use_the_keyed_order_of_each_round():
    torch.manual_seed(2)
    speaker = Speaker(SETTINGS)
    rounds = [
        Round("g1", 1, "far", ((10, 80, 50), (130, 80, 50), (250, 80, 50)), 1, 1, True, "x"),
        Round("g1", 2, "far", ((10, 80, 50), (130, 80, 50), (250, 80, 50)), 2, 2, True, "x"),
        Round("g2", 1, "close", ((10, 80, 50), (20, 80, 50), (30, 80, 50)), 0, 0, True, "x"),
    ]
    got = speaker_messages(speaker, rounds)
    assert got.shape == (3, SETTINGS.message_width)
    assert not got.requires_grad
    for row, round_ in zip(got, rounds, strict=True):
        heard = shuffled(Context(round_.colours, round_.target), f"speaker:{round_.game}:{round_.number}")
        with torch.no_grad():
            expected = speaker(torch.tensor([heard.colours]), torch.tensor([heard.target]))[0]
        assert torch.allclose(row, expected, atol=1e-5)  # a batch and a single row differ by float32 noise


class OrderSpeaker:
    """A speaker whose message is its colours in the order it is shown, then the target index: order-sensitive."""

    head: ClassVar[list] = [None, SimpleNamespace(out_features=10)]

    def __call__(self, colours, target):
        return torch.cat([colours.reshape(len(colours), 9).float(), target[:, None].float()], dim=1)


def test_speaker_messages_show_the_speaker_the_keyed_order_of_each_round_exactly():
    rounds = [
        Round("g1", 1, "far", ((10, 80, 50), (130, 80, 50), (250, 80, 50)), 1, 1, True, "x"),
        Round("g1", 2, "far", ((10, 80, 50), (130, 80, 50), (250, 80, 50)), 2, 2, True, "x"),
        Round("g2", 7, "close", ((10, 80, 50), (20, 80, 50), (30, 80, 50)), 0, 0, True, "x"),
    ]
    got = speaker_messages(OrderSpeaker(), rounds)
    for row, round_ in zip(got, rounds, strict=True):
        heard = shuffled(Context(round_.colours, round_.target), f"speaker:{round_.game}:{round_.number}")
        assert row[:9].tolist() == [float(v) for colour in heard.colours for v in colour]
        assert row[9].item() == heard.target
    assert any(
        row[:9].tolist() != [float(v) for colour in r.colours for v in colour]
        for row, r in zip(got, rounds, strict=True)
    )  # not the corpus order


def test_speaker_messages_of_no_rounds_is_empty():
    speaker = Speaker(SETTINGS)
    assert speaker_messages(speaker, []).shape == (0, SETTINGS.message_width)
