"""The two agents: a speaker that sends a continuous vector and a listener that reads it."""

import os
import uuid
from pathlib import Path

import torch
from torch import nn

from neuralese import records
from neuralese.messages.colour import features
from neuralese.messages.contexts import Context, shuffled, torch_threads
from neuralese.messages.corpus import Round
from neuralese.messages.settings import Settings

_BATCH = 1024


def _encoder(inputs: int, hidden: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(inputs, hidden), nn.ReLU(), nn.Linear(hidden, hidden))


class Speaker(nn.Module):
    """Describes the target with a vector of fixed length. Reads the colours as a set: slot order is ignored."""

    def __init__(self, settings: Settings):
        super().__init__()
        hidden = settings.agent_hidden
        self.message_norm = settings.message_norm
        self.colour_encoder = _encoder(14, hidden)
        self.head = nn.Sequential(nn.Linear(3 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, settings.message_width))

    def forward(self, colours: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """colours [n, 3, 3] (hue, saturation, lightness), target [n] -> messages [n, message_width]."""
        encoded = self.colour_encoder(features(colours))  # [n, 3, h]
        index = torch.arange(len(target))
        chosen = encoded[index, target]
        total = encoded.sum(dim=1)
        others = (total - chosen) / 2
        raw = self.head(torch.cat([chosen, others, total / 3], dim=-1))
        length = raw.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        return raw / length * self.message_norm


class AgentListener(nn.Module):
    """Scores each colour by the dot product of its vector with the message's vector."""

    def __init__(self, settings: Settings):
        super().__init__()
        hidden = settings.agent_hidden
        self.colour_encoder = _encoder(14, hidden)
        self.message_encoder = _encoder(settings.message_width, hidden)

    def encode_colours(self, colours: torch.Tensor) -> torch.Tensor:
        """[..., 3] of hue, saturation, lightness -> [..., h]."""
        return self.colour_encoder(features(colours))

    def forward(self, messages: torch.Tensor, colours: torch.Tensor) -> torch.Tensor:
        """messages [n, w], colours [n, 3, 3] -> logits [n, 3]."""
        return torch.einsum("nch,nh->nc", self.encode_colours(colours), self.message_encoder(messages))


def train_agents(rounds: list[Round], *, seed: int, settings: Settings) -> tuple[Speaker, AgentListener]:
    """Train a speaker and a listener together on the target-picking game over `rounds`.

    Every batch gives the speaker and the listener independently permuted colour orders; Gaussian noise
    is added to the (already scaled) messages in training only.
    """
    with torch_threads(settings.compute_threads):
        torch.manual_seed(seed)
        speaker, listener = Speaker(settings), AgentListener(settings)
        optimiser = torch.optim.Adam([*speaker.parameters(), *listener.parameters()], lr=settings.agent_lr)
        generator = torch.Generator().manual_seed(seed)
        colours = torch.tensor([round_.colours for round_ in rounds])
        targets = torch.tensor([round_.target for round_ in rounds])

        def permuted(chosen: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            permutation = torch.rand(len(chosen), 3, generator=generator).argsort(dim=1)
            moved = torch.gather(colours[chosen], 1, permutation[:, :, None].expand(-1, -1, 3))
            return moved, (permutation == targets[chosen][:, None]).int().argmax(dim=1)

        speaker.train()
        listener.train()
        for _ in range(settings.agent_epochs):
            order = torch.randperm(len(rounds), generator=generator)
            for start in range(0, len(rounds), settings.agent_batch):
                chosen = order[start : start + settings.agent_batch]
                speaker_colours, speaker_target = permuted(chosen)
                listener_colours, listener_target = permuted(chosen)
                messages = speaker(speaker_colours, speaker_target)
                messages = messages + torch.randn_like(messages) * settings.channel_noise
                loss = nn.functional.cross_entropy(listener(messages, listener_colours), listener_target)
                optimiser.zero_grad()
                loss.backward()
                optimiser.step()
        speaker.eval()
        listener.eval()
        return speaker, listener


def agent_beliefs(
    listener: AgentListener, messages: torch.Tensor, colours: torch.Tensor, *, floor: float
) -> torch.Tensor:
    """[N, K, 3]: the listener's probability over the three colours of each of K contexts, for each of
    N messages, floored at `floor` and rescaled to sum to 1. No noise, no graph."""
    with torch.inference_mode():
        scores = torch.einsum("nkch,nh->nkc", listener.encode_colours(colours), listener.message_encoder(messages))
        floored = scores.softmax(dim=-1).clamp_min(floor)
        return floored / floored.sum(dim=-1, keepdim=True)


def agent_success(speaker: Speaker, listener: AgentListener, rounds: list[Round]) -> list[float]:
    """1.0 where the listener picks the round's target, else 0.0, one entry per round.

    The speaker and the listener each see the round's colours in their own keyed order, and no noise
    is added to the message.
    """
    success: list[float] = []
    with torch.inference_mode():
        for start in range(0, len(rounds), _BATCH):
            chunk = rounds[start : start + _BATCH]
            heard = [shuffled(Context(r.colours, r.target), f"speaker:{r.game}:{r.number}") for r in chunk]
            read = [shuffled(Context(r.colours, r.target), f"listener:{r.game}:{r.number}") for r in chunk]
            messages = speaker(torch.tensor([c.colours for c in heard]), torch.tensor([c.target for c in heard]))
            picks = listener(messages, torch.tensor([c.colours for c in read])).argmax(dim=-1)
            success.extend(float(pick == c.target) for pick, c in zip(picks.tolist(), read, strict=True))
    return success


def save_agents(path: Path, speaker: Speaker, listener: AgentListener, record: records.StoredRecord) -> None:
    """Write the part to a temporary file beside `path`, move it into place, then write its record."""
    partial = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        torch.save({"speaker": speaker.state_dict(), "listener": listener.state_dict()}, partial)
        path.with_name(path.name + ".record.json").unlink(missing_ok=True)
        os.replace(partial, path)
    finally:
        partial.unlink(missing_ok=True)
    records.write_record(path, record)


def load_agents(
    path: Path, expected: records.StoredRecord, *, settings: Settings, remedy: str
) -> tuple[Speaker, AgentListener]:
    """Check the stored record first, then load the part."""
    records.check_record(path, expected, remedy=remedy)
    saved = torch.load(path, weights_only=True)
    speaker, listener = Speaker(settings), AgentListener(settings)
    speaker.load_state_dict(saved["speaker"])
    listener.load_state_dict(saved["listener"])
    speaker.eval()
    listener.eval()
    return speaker, listener
