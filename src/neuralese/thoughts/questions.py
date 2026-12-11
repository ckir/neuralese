"""Two-step questions: load them by split, name the middle fact, and pair them up.

A question asks about a fact reached in two steps ("the author of the novel X was born in ...").
The split follows the middle fact (`fact_id`), so no middle fact is in two splits. By default the
loader returns no test question: test questions come back only when asked for by name.
"""

import ast
import csv
import random
from dataclasses import dataclass
from pathlib import Path

from neuralese.scoring.splits import split_of

# Fixed list of first-step relations kept out of detector fitting (a hash over 19 relations
# left one of them with 63 test rows). Stage 3 reads `Question.detector_holdout`.
DETECTOR_HOLDOUT_RELATIONS = frozenset({"person-spouse", "song-singer", "univ-hqcity"})

_FIELD_SIZE_LIMIT = 1 << 30  # a few columns hold very large fields


@dataclass(frozen=True)
class Question:
    uid: int
    category: str  # column "category"
    relation: str  # column "r1.category"
    prompt: str  # "r2(r1(e1)).prompt"
    step1_prompt: str  # "r1(e1).prompt"
    step2_prompt: str  # "r2(e2).prompt"
    phrase: str  # "r2(r1(e1)).subject"
    fact: str  # "e2.value", the middle fact
    fact_id: str  # "e2.wikidata_qid"
    answer: str  # "e3.value"
    answer_aliases: tuple[str, ...]  # flattened "e3.aliases", always including answer
    split: str  # split_of(fact_id, seed=0)
    detector_holdout: bool  # relation in DETECTOR_HOLDOUT_RELATIONS


def _flatten(value, uid: str) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, (tuple, list)):
        return [alias for item in value for alias in _flatten(item, uid)]
    raise ValueError(f"uid {uid}: alias entry {value!r} is neither a string nor a sequence")


def _aliases(raw: str, answer: str, uid: str) -> tuple[str, ...]:
    try:
        parsed = ast.literal_eval(raw)
    except (ValueError, SyntaxError, MemoryError, RecursionError) as reason:
        raise ValueError(f"uid {uid}: the aliases {raw[:60]!r} are not a Python literal: {reason}") from reason
    # the answer first, then the rest in file order, each once
    return tuple(dict.fromkeys([answer, *(a.strip() for a in _flatten(parsed, uid) if a.strip())]))


def _required(row: dict[str, str], column: str, uid: str) -> str:
    value = (row.get(column) or "").strip()
    if not value:
        raise ValueError(f"uid {uid}: the column {column!r} is empty or missing")
    return value


def load_questions(path: Path, *, allow_test: bool = False) -> list[Question]:
    """Questions of the train and development splits, or with `allow_test` only the test split.

    A row of the other kind is skipped as soon as its split is known, before any other field is read.
    A row that cannot be parsed, or has an empty prompt, phrase, fact or answer, raises ValueError naming its uid.
    """
    csv.field_size_limit(max(csv.field_size_limit(), _FIELD_SIZE_LIMIT))
    questions: list[Question] = []
    with open(path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            uid = (row.get("uid") or "").strip()
            fact_id = _required(row, "e2.wikidata_qid", uid)
            split = split_of(fact_id, seed=0)
            if (split == "test") != allow_test:
                continue
            try:
                number = int(uid)
            except ValueError as reason:
                raise ValueError(f"uid {uid!r} is not an integer") from reason
            answer = _required(row, "e3.value", uid)
            relation = _required(row, "r1.category", uid)
            questions.append(
                Question(
                    uid=number,
                    category=_required(row, "category", uid),
                    relation=relation,
                    prompt=_required(row, "r2(r1(e1)).prompt", uid),
                    step1_prompt=_required(row, "r1(e1).prompt", uid),
                    step2_prompt=_required(row, "r2(e2).prompt", uid),
                    phrase=_required(row, "r2(r1(e1)).subject", uid),
                    fact=_required(row, "e2.value", uid),
                    fact_id=fact_id,
                    answer=answer,
                    answer_aliases=_aliases(row.get("e3.aliases") or "", answer, uid),
                    split=split,
                    detector_holdout=relation in DETECTOR_HOLDOUT_RELATIONS,
                )
            )
    return questions


def fact_names(q: Question) -> tuple[str, ...]:
    """The full name of the middle fact, plus its last word when the name has more than one word."""
    words = q.fact.split()
    if len(words) > 1:
        return (q.fact, words[-1])
    return (q.fact,)


def make_pairs(questions: list[Question], *, seed: int = 0) -> list[tuple[Question, Question]]:
    """Pair questions within each (category, split) group; each question is used at most once.

    A group is sorted by uid and shuffled with `random.Random(seed)`. The first unpaired question
    is paired with the earliest later unpaired one whose fact_id and answer both differ from its
    own; a question with no such partner is dropped.
    """
    groups: dict[tuple[str, str], list[Question]] = {}
    for q in questions:
        groups.setdefault((q.category, q.split), []).append(q)
    pairs: list[tuple[Question, Question]] = []
    for key in sorted(groups):
        order = sorted(groups[key], key=lambda q: q.uid)
        random.Random(seed).shuffle(order)
        taken = [False] * len(order)
        for i, first in enumerate(order):
            if taken[i]:
                continue
            for j in range(i + 1, len(order)):
                second = order[j]
                if not taken[j] and second.fact_id != first.fact_id and second.answer != first.answer:
                    taken[i] = taken[j] = True
                    pairs.append((first, second))
                    break
    return pairs


def sample(questions: list[Question], n: int, *, seed: int = 0) -> list[Question]:
    """The first `n` of the questions sorted by uid and shuffled with `random.Random(seed)`."""
    if n < 0:
        raise ValueError(f"n must not be negative, got {n}")
    order = sorted(questions, key=lambda q: q.uid)
    random.Random(seed).shuffle(order)
    return order[:n]
