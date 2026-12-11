"""Solved examples placed before a prompt, so a model that cannot answer a bare prompt sees the pattern first.

Each question gets its own examples, chosen from the training questions only, and the same examples
build the three prefixes (before the two-step prompt, the first-step prompt and the second-step
prompt). An example never shares the question's middle fact or answer, so a prefix cannot hand
over what is being asked.
"""

import random
from dataclasses import dataclass

from neuralese.thoughts.questions import Question


@dataclass(frozen=True)
class Prefixes:
    two_step: str  # goes before Question.prompt
    step1: str  # goes before Question.step1_prompt
    step2: str  # goes before Question.step2_prompt
    example_uids: tuple[int, ...]


def _choose(q: Question, candidates: list[Question], shots: int, seed: int) -> list[Question] | None:
    """`shots` examples for `q` from the uid-sorted `candidates`, or None when too few can be told apart."""
    eligible = [e for e in candidates if e.uid != q.uid and e.fact_id != q.fact_id and e.answer != q.answer]
    random.Random(f"{seed}:{q.uid}").shuffle(eligible)
    chosen: list[Question] = []
    seen_facts: set[str] = set()
    for e in eligible:
        if e.fact_id in seen_facts:
            continue
        chosen.append(e)
        seen_facts.add(e.fact_id)
        if len(chosen) == shots:
            return chosen
    return None


def build_prefixes(
    questions: list[Question], pool: list[Question], *, shots: int = 3, seed: int = 0
) -> dict[int, Prefixes]:
    """The prefixes of each question in `questions`, keyed by uid, with `shots` examples taken from `pool`.

    The eligible examples of `q` are the pool's training questions of the same category with a different
    uid, middle fact and answer; among themselves the chosen ones have pairwise different middle facts.
    They are sorted by uid, shuffled with `random.Random(f"{seed}:{q.uid}")`, and the first `shots` that
    keep the facts different are taken, so the result does not depend on the order of either list.
    A question with fewer than `shots` such examples has no entry. One line per example, ending in ".\\n":
    the prompt and the answer (two-step), the first-step prompt and the fact, the second-step prompt and the answer.
    """
    if shots < 1:
        raise ValueError(f"shots must be at least 1, got {shots}")
    by_category: dict[str, list[Question]] = {}
    for e in sorted((p for p in pool if p.split == "train"), key=lambda p: p.uid):
        by_category.setdefault(e.category, []).append(e)
    prefixes: dict[int, Prefixes] = {}
    for q in questions:
        chosen = _choose(q, by_category.get(q.category, []), shots, seed)
        if chosen is None:
            continue
        prefixes[q.uid] = Prefixes(
            two_step="".join(f"{e.prompt} {e.answer}.\n" for e in chosen),
            step1="".join(f"{e.step1_prompt} {e.fact}.\n" for e in chosen),
            step2="".join(f"{e.step2_prompt} {e.answer}.\n" for e in chosen),
            example_uids=tuple(e.uid for e in chosen),
        )
    return prefixes
