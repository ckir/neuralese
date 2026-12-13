"""The item rules shared by calibration (the translator's listener) and scoring (the scoring listener).

An item is one held-out round, read by one agent seed. The agent's pick in a context is the colour its
listener rates highest given the seed's real message for the round. The human listener's pick is the
colour it rates highest given the English chosen for the vector. In each context the two agree when the
picks are equal, and the English hits the target when the human pick is the context's target. An item's
value is the mean over its contexts; a declined vector (English None) scores 0 on both measures.
"""

from collections.abc import Sequence
from typing import cast

import torch
from torch import nn

from neuralese.messages.agents import AgentListener, Speaker
from neuralese.messages.contexts import Context, shuffled
from neuralese.messages.corpus import Round
from neuralese.messages.listener import HumanListener, Vocabulary

_BATCH = 1024


def _context_tensor(contexts: list[list[Context]]) -> torch.Tensor:
    """[N, K, 3, 3] of hue, saturation, lightness; every item must have the same number of contexts."""
    widths = {len(row) for row in contexts}
    if len(widths) > 1:
        raise ValueError(f"every item needs the same number of contexts, found {sorted(widths)}")
    if widths == {0}:
        raise ValueError("an item needs at least one context")
    return torch.tensor([[context.colours for context in row] for row in contexts])


@torch.inference_mode()
def speaker_messages(speaker: Speaker, rounds: list[Round]) -> torch.Tensor:
    """[N, w]: the speaker's real message for each round, no noise.

    The speaker sees the round's colours in the keyed order of `speaker:{game}:{number}`, never the corpus slot order.
    """
    width = cast(nn.Linear, speaker.head[-1]).out_features
    parts = [torch.zeros(0, width)]
    for start in range(0, len(rounds), _BATCH):
        heard = [
            shuffled(Context(r.colours, r.target), f"speaker:{r.game}:{r.number}")
            for r in rounds[start : start + _BATCH]
        ]
        parts.append(speaker(torch.tensor([c.colours for c in heard]), torch.tensor([c.target for c in heard])))
    return torch.cat(parts)


@torch.inference_mode()
def agent_picks(agent_listener: AgentListener, messages: torch.Tensor, contexts: list[list[Context]]) -> torch.Tensor:
    """[N, K]: the colour index the agent listener rates highest for each message in each of its contexts."""
    if len(contexts) != len(messages):
        raise ValueError(f"{len(messages)} messages but {len(contexts)} lists of contexts")
    if len(contexts) == 0:
        return torch.zeros(0, 0, dtype=torch.long)
    colours = _context_tensor(contexts)
    items, per_item = colours.shape[:2]
    picks = []
    for start in range(0, items, _BATCH):
        stop = min(start + _BATCH, items)
        repeated = messages[start:stop].repeat_interleave(per_item, dim=0)
        logits = agent_listener(repeated, colours[start:stop].reshape(-1, 3, 3))
        picks.append(logits.argmax(dim=-1).reshape(stop - start, per_item))
    return torch.cat(picks)


@torch.inference_mode()
def item_scores(
    english: Sequence[str | None],
    agent_pick: torch.Tensor,
    contexts: list[list[Context]],
    listener: HumanListener,
    vocabulary: Vocabulary,
) -> dict[str, torch.Tensor]:
    """{"agree": [N], "target": [N]} (float64): each item's mean over its contexts. English None scores 0."""
    count = len(english)
    if agent_pick.shape[0] != count or len(contexts) != count:
        raise ValueError(
            f"{count} descriptions but {agent_pick.shape[0]} rows of agent picks and {len(contexts)} lists of contexts"
        )
    if getattr(listener, "vocabulary", vocabulary) != vocabulary:
        raise ValueError("the listener's vocabulary is not the vocabulary given")
    agree = torch.zeros(count, dtype=torch.float64)
    target = torch.zeros(count, dtype=torch.float64)
    kept = [i for i, text in enumerate(english) if text is not None]
    if not kept:
        return {"agree": agree, "target": target}
    colours = _context_tensor([contexts[i] for i in kept])
    if agent_pick.shape[1] != colours.shape[1]:
        raise ValueError(f"{agent_pick.shape[1]} agent picks per item but {colours.shape[1]} contexts per item")
    answers = torch.tensor([[context.target for context in contexts[i]] for i in kept])
    unique = sorted({cast(str, english[i]) for i in kept})
    text = listener.encode_text(unique)
    row_of = {description: row for row, description in enumerate(unique)}
    rows = torch.tensor([row_of[cast(str, english[i])] for i in kept])
    picked = agent_pick[torch.tensor(kept)]
    for start in range(0, len(kept), _BATCH):
        part = slice(start, start + _BATCH)
        scores = torch.einsum("nkch,nh->nkc", listener.encode_colours(colours[part]), text[rows[part]])
        human = scores.argmax(dim=-1)
        place = torch.tensor(kept[part])
        agree[place] = (human == picked[part]).to(torch.float64).mean(dim=1)
        target[place] = (human == answers[part]).to(torch.float64).mean(dim=1)
    return {"agree": agree, "target": target}
