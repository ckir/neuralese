"""The human listener: a description vector dotted with a vector per colour, trained on corpus rounds."""

import os
import uuid
from collections import Counter
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

from neuralese import records
from neuralese.messages.colour import features
from neuralese.messages.contexts import torch_threads
from neuralese.messages.corpus import Round
from neuralese.messages.settings import Settings

PADDING, UNKNOWN = 0, 1


@dataclass(frozen=True)
class Vocabulary:
    words: tuple[str, ...]

    @classmethod
    def build(cls, descriptions: list[str], min_count: int) -> "Vocabulary":
        """The words used at least `min_count` times, most used first, ties in alphabetical order."""
        counts = Counter(word for description in descriptions for word in description.split())
        kept = sorted((word for word, count in counts.items() if count >= min_count), key=lambda w: (-counts[w], w))
        return cls(tuple(kept))

    @cached_property
    def _index(self) -> dict[str, int]:
        """Each word's index (padding is 0, unknown 1), built once; the cache is not a field, so equality is unchanged."""
        return {word: position + 2 for position, word in enumerate(self.words)}

    def encode(self, description: str, max_words: int) -> list[int]:
        """Indices of the first `max_words` words: 0 is padding, 1 unknown, word i is i + 2. Never empty."""
        ids = [self._index.get(word, UNKNOWN) for word in description.split()[:max_words]]
        return ids if any(i != UNKNOWN for i in ids) else [UNKNOWN]


class HumanListener(nn.Module):
    def __init__(self, vocabulary: Vocabulary, settings: Settings):
        super().__init__()
        self.vocabulary = vocabulary
        self.max_words = settings.listener_max_words
        hidden = settings.listener_hidden
        self.embedding = nn.Embedding(len(vocabulary.words) + 2, settings.listener_embed, padding_idx=PADDING)
        self.gru = nn.GRU(settings.listener_embed, hidden, batch_first=True)
        self.text_head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
        self.colour_tower = nn.Sequential(nn.Linear(14, hidden), nn.ReLU(), nn.Linear(hidden, hidden))

    def encode_text(self, descriptions: list[str]) -> torch.Tensor:
        """[n, h]: the last GRU state of each description, read at its own length."""
        encoded = [self.vocabulary.encode(description, self.max_words) for description in descriptions]
        lengths = torch.tensor([len(ids) for ids in encoded])
        padded = torch.zeros(len(encoded), int(lengths.max()), dtype=torch.long)
        for row, ids in enumerate(encoded):
            padded[row, : len(ids)] = torch.tensor(ids)
        packed = pack_padded_sequence(self.embedding(padded), lengths, batch_first=True, enforce_sorted=False)
        _, last = self.gru(packed)
        return self.text_head(last[-1])

    def encode_colours(self, colours: torch.Tensor) -> torch.Tensor:
        """[..., 3] of hue, saturation, lightness -> [..., h]."""
        return self.colour_tower(features(colours))

    def forward(self, descriptions: list[str], colours: torch.Tensor) -> torch.Tensor:
        """Logits [n, 3]: each colour's vector dotted with the description's vector."""
        return torch.einsum("nch,nh->nc", self.encode_colours(colours), self.encode_text(descriptions))


def train_listener(rounds: list[Round], *, seed: int, settings: Settings) -> tuple[HumanListener, Vocabulary]:
    """Train on `rounds`; every batch's colour order is permuted afresh for each example."""
    with torch_threads(settings.compute_threads):
        torch.manual_seed(seed)
        vocabulary = Vocabulary.build([round_.description for round_ in rounds], settings.listener_min_count)
        listener = HumanListener(vocabulary, settings)
        optimiser = torch.optim.Adam(listener.parameters(), lr=settings.listener_lr)
        generator = torch.Generator().manual_seed(seed)
        descriptions = [round_.description for round_ in rounds]
        colours = torch.tensor([round_.colours for round_ in rounds])
        targets = torch.tensor([round_.target for round_ in rounds])
        listener.train()
        for _ in range(settings.listener_epochs):
            order = torch.randperm(len(rounds), generator=generator)
            for start in range(0, len(rounds), settings.listener_batch):
                chosen = order[start : start + settings.listener_batch]
                permutation = torch.rand(len(chosen), 3, generator=generator).argsort(dim=1)
                batch_colours = torch.gather(colours[chosen], 1, permutation[:, :, None].expand(-1, -1, 3))
                batch_targets = (permutation == targets[chosen][:, None]).int().argmax(dim=1)
                logits = listener([descriptions[i] for i in chosen.tolist()], batch_colours)
                loss = nn.functional.cross_entropy(logits, batch_targets)
                optimiser.zero_grad()
                loss.backward()
                optimiser.step()
        listener.eval()
        return listener, vocabulary


def beliefs(
    listener: HumanListener, text_vectors: torch.Tensor, colours: torch.Tensor, *, floor: float
) -> torch.Tensor:
    """[N, K, V, 3]: the listener's probability over the three colours of each of N rounds' K contexts,
    for each of V descriptions, floored at `floor` and rescaled to sum to 1."""
    with torch.inference_mode():
        scores = torch.einsum("nkch,vh->nkvc", listener.encode_colours(colours), text_vectors)
        floored = scores.softmax(dim=-1).clamp_min(floor)
        return floored / floored.sum(dim=-1, keepdim=True)


def save_listener(path: Path, listener: HumanListener, vocabulary: Vocabulary, record: records.StoredRecord) -> None:
    """Write the part to a temporary file beside `path`, move it into place, then write its record."""
    partial = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        torch.save({"state": listener.state_dict(), "words": list(vocabulary.words)}, partial)
        path.with_name(path.name + ".record.json").unlink(missing_ok=True)
        os.replace(partial, path)
    finally:
        partial.unlink(missing_ok=True)
    records.write_record(path, record)


def load_listener(
    path: Path, expected: records.StoredRecord, *, settings: Settings, remedy: str
) -> tuple[HumanListener, Vocabulary]:
    """Check the stored record first, then load the part."""
    records.check_record(path, expected, remedy=remedy)
    saved = torch.load(path, weights_only=True)
    vocabulary = Vocabulary(tuple(saved["words"]))
    listener = HumanListener(vocabulary, settings)
    listener.load_state_dict(saved["state"])
    listener.eval()
    return listener, vocabulary
