"""The baselines the translator is compared with: a random description, a direct nearest-neighbour vote,
no message at all, and the human reference."""

from dataclasses import dataclass

import torch

from neuralese.messages.agents import Speaker
from neuralese.messages.contexts import key_generator
from neuralese.messages.corpus import Round
from neuralese.messages.items import speaker_messages

NO_MESSAGE = 1.0 / 3.0  # the per-item score of "no message at all" on both measures: a guess among three colours
CHUNK = 256  # queries handled at a time: 256 queries against 25,000 pool messages are 26 MB of similarities
_VOTE_CHUNK = 1024


def random_descriptions(rounds: list[Round], inventory: list[str]) -> list[str]:
    """One inventory description per round, drawn with the generator keyed by the round.

    The draw does not depend on the other rounds, their order or an agent seed, so every seed gets the same descriptions.
    """
    if not inventory:
        raise ValueError("the inventory is empty")
    return [
        inventory[int(torch.randint(len(inventory), (1,), generator=key_generator(f"random:{r.game}:{r.number}")))]
        for r in rounds
    ]


@dataclass(frozen=True)
class DirectPool:
    """Speaker messages of the training rounds a human pair got right, with the description that round used."""

    vectors: torch.Tensor  # [P, w]
    descriptions: tuple[str, ...]  # P of them


@torch.inference_mode()
def direct_pool(train_rounds: list[Round], speaker: Speaker) -> DirectPool:
    """The pool of one agent seed: every human-correct round of `train_rounds` (both halves).

    The speaker is given each round's colours in the keyed `speaker:` order, as `speaker_messages` does.
    """
    kept = [r for r in train_rounds if r.human_correct]
    if not kept:
        raise ValueError("there are no human-correct training rounds to build the direct pool from")
    return DirectPool(speaker_messages(speaker, kept), tuple(r.description for r in kept))


@torch.inference_mode()
def neighbours(pool: DirectPool, queries: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """(similarities [N, k'], indices [N, k']): each query's k' = min(k, P) most cosine-similar pool messages, nearest first.

    Equal similarities are ordered by pool index, so the list is the first k' of one total order and the
    neighbours of a smaller k are a prefix of the neighbours of a larger one. The queries are taken CHUNK at a
    time: the full [N, P] similarity matrix is never built.
    """
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")
    size = pool.vectors.shape[0]
    if size == 0:
        raise ValueError("the direct pool is empty")
    if queries.ndim != 2 or queries.shape[1] != pool.vectors.shape[1]:
        raise ValueError(
            f"the queries must have the pool's width {pool.vectors.shape[1]}, got shape {tuple(queries.shape)}"
        )
    wanted = min(k, size)
    unit_pool = torch.nn.functional.normalize(pool.vectors, dim=1)
    unit_queries = torch.nn.functional.normalize(queries, dim=1)
    similarities, indices = [torch.zeros(0, wanted)], [torch.zeros(0, wanted, dtype=torch.long)]
    for start in range(0, len(queries), CHUNK):
        similarity = unit_queries[start : start + CHUNK] @ unit_pool.T  # [c, P]
        edge = similarity.topk(wanted, dim=1).values[:, -1:]  # the least similar neighbour kept
        above = similarity > edge
        tied = similarity == edge
        room = wanted - above.sum(dim=1, keepdim=True)  # slots left for the tied ones: the lowest pool indices
        taken = above | (tied & (tied.cumsum(dim=1) <= room))
        rows = taken.nonzero()[:, 1].reshape(-1, wanted)  # each row has exactly `wanted` True; in pool order
        values = similarity.gather(1, rows)
        order = values.sort(
            dim=1, descending=True, stable=True
        ).indices  # stable: equal similarities stay in pool order
        similarities.append(values.gather(1, order))
        indices.append(rows.gather(1, order))
    return torch.cat(similarities), torch.cat(indices)


@torch.inference_mode()
def vote(pool: DirectPool, similarities: torch.Tensor, indices: torch.Tensor, k: int) -> list[str]:
    """The winning description of the first `k` columns of `neighbours` output, one per query.

    Most votes wins; among tied descriptions the one whose best neighbour is most similar; then the alphabetically first.
    """
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")
    names = sorted(set(pool.descriptions))  # alphabetical, so a description's number orders it alphabetically
    number = {name: i for i, name in enumerate(names)}
    of_pool = torch.tensor([number[text] for text in pool.descriptions])
    winners = []
    for start in range(0, len(indices), _VOTE_CHUNK):
        part = slice(start, start + _VOTE_CHUNK)
        heard = of_pool[indices[part, :k]]  # [n, k] the description of each neighbour
        nearness = similarities[part, :k]
        same = heard[:, :, None] == heard[:, None, :]  # [n, k, k]
        votes = same.sum(dim=2)
        best = (
            torch.where(same, nearness[:, None, :], -torch.inf).max(dim=2).values
        )  # best neighbour of the same description
        contenders = votes == votes.max(dim=1, keepdim=True).values
        best = torch.where(contenders, best, -torch.inf)
        contenders &= best == best.max(dim=1, keepdim=True).values
        winners.extend(torch.where(contenders, heard, len(names)).min(dim=1).values.tolist())
    return [names[i] for i in winners]


@torch.inference_mode()
def direct(pool: DirectPool, queries: torch.Tensor, k: int) -> list[str]:
    """The description most of the query's k nearest pool messages (cosine) used; ties as in `vote`."""
    similarities, indices = neighbours(pool, queries, k)
    return vote(pool, similarities, indices, k)


def human_reference(rounds: list[Round]) -> list[str]:
    """Each round's own description, scored with the scoring listener (kind "reference")."""
    return [r.description for r in rounds]
