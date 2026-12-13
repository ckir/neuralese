"""Solved examples placed before a prompt, so a model that cannot answer a bare prompt sees the pattern first.

Each category has one fixed set of examples, taken from the training questions only, and every
question of the category gets the same set, in three prefixes (before the two-step prompt, the
first-step prompt and the second-step prompt). A question that shares its uid, middle fact, answer,
the first word of its answer or of its fact, or the first word of any clean name of its answer aliases or
of its fact, with one of the examples gets no prefix,
so a prefix cannot hand over what is being asked, and the two questions of a pair see the same text.
"""

from dataclasses import dataclass

from neuralese.thoughts.names import clean_names_of, first_word, names_in_text
from neuralese.thoughts.questions import Question, fact_names


@dataclass(frozen=True)
class Prefixes:
    two_step: str  # goes before Question.prompt
    step1: str  # goes before Question.step1_prompt
    step2: str  # goes before Question.step2_prompt
    example_uids: tuple[int, ...]


def _check_shots(shots: int) -> None:
    if shots < 1:
        raise ValueError(f"shots must be at least 1, got {shots}")


def _shares_with(q: Question, e: Question) -> bool:
    """Is `e` the question `q`, or does it share a middle fact, an answer or a first word of either with it.

    Answers are compared with answers and facts with facts, by first word: that of `q`'s answer and of
    each clean name (`clean_names_of`) of its answer aliases against that of `e`'s answer, that of `q`'s
    fact and of each clean name of the fact (`fact_names`) against that of `e`'s fact. It also shares when the
    answer, the fact or a clean name of the answer aliases occurs as a whole word (`names_in_text`) in any text
    an example line can show: `e`'s prompt, first-step prompt, second-step prompt, answer or fact. The fact's
    last word alone does not count here (many unrelated facts end with "Studios"); the first-word rules above still apply.
    """
    names = [q.answer, q.fact, *clean_names_of(q.answer_aliases)]
    text = "\n".join((e.prompt, e.step1_prompt, e.step2_prompt, e.answer, e.fact))
    return (
        q.uid == e.uid
        or q.fact_id == e.fact_id
        or q.answer == e.answer
        or first_word(q.answer) == first_word(e.answer)
        or first_word(q.fact) == first_word(e.fact)
        or any(first_word(name) == first_word(e.answer) for name in clean_names_of(q.answer_aliases))
        or any(first_word(name) == first_word(e.fact) for name in clean_names_of(fact_names(q)))
        or bool(names_in_text(names, text))
    )


def category_examples(pool: list[Question], *, shots: int = 3) -> dict[str, tuple[Question, ...]]:
    """The fixed examples of each category that has `shots` of them, in the order they were taken.

    For a category present among the training questions of `pool`: `freq[w]` is the number of pool
    questions of the category, of any split, whose answer starts with the word `w` (`first_word`), and
    `fact_freq[w]` the number whose middle fact starts with `w`. The category's training questions are
    sorted by (`freq` of their answer's first word + `fact_freq` of their fact's first word, uid), so the
    rarest answers and facts come first, and walked in that order: a question is taken when its middle
    fact id, answer, first word of answer and first word of fact all differ from those of every question
    taken before it, until `shots` are taken. A category with fewer than `shots` takeable questions is
    not in the result. A question with "://" in any of its prompts, answer, fact or answer aliases (a Wikidata
    blank-node URI) is never taken. The result, its keys in sorted category order, does not depend on the order of `pool`.
    """
    _check_shots(shots)
    freq: dict[tuple[str, str], int] = {}
    fact_freq: dict[tuple[str, str], int] = {}
    train: dict[str, list[Question]] = {}
    for q in pool:
        key = (q.category, first_word(q.answer))
        freq[key] = freq.get(key, 0) + 1
        fact_key = (q.category, first_word(q.fact))
        fact_freq[fact_key] = fact_freq.get(fact_key, 0) + 1
        if q.split == "train":
            train.setdefault(q.category, []).append(q)
    examples: dict[str, tuple[Question, ...]] = {}
    for category, candidates in sorted(train.items()):
        candidates.sort(
            key=lambda q: (freq[(category, first_word(q.answer))] + fact_freq[(category, first_word(q.fact))], q.uid)
        )
        taken: list[Question] = []
        for q in candidates:
            if any(
                "://" in text
                for text in (q.prompt, q.step1_prompt, q.step2_prompt, q.answer, q.fact, *q.answer_aliases)
            ):
                continue  # a Wikidata blank-node URI is no example
            clashes = any(_shares_with(q, e) for e in taken)
            if not clashes:
                taken.append(q)
                if len(taken) == shots:
                    examples[category] = tuple(taken)
                    break
    return examples


def _line(prompt: str, value: str) -> str:
    return f"{prompt} {value.rstrip('.')}.\n"


def build_prefixes(questions: list[Question], pool: list[Question], *, shots: int = 3) -> dict[int, Prefixes]:
    """The prefixes of the questions in `questions`, keyed by uid, from the examples `category_examples` takes from `pool`.

    A question has an entry only when its category has examples and none of them shares anything with it
    (`_shares_with`). Every question of a category that has entries gets the same prefixes. One line per
    example, in the order the examples were taken, ending in ".\\n" (a trailing period of the value is not
    doubled): the prompt and the answer (two-step), the first-step prompt and the fact, the second-step
    prompt and the answer.
    """
    examples = category_examples(pool, shots=shots)
    shared: dict[str, Prefixes] = {
        category: Prefixes(
            two_step="".join(_line(e.prompt, e.answer) for e in chosen),
            step1="".join(_line(e.step1_prompt, e.fact) for e in chosen),
            step2="".join(_line(e.step2_prompt, e.answer) for e in chosen),
            example_uids=tuple(e.uid for e in chosen),
        )
        for category, chosen in examples.items()
    }
    return {
        q.uid: shared[q.category]
        for q in questions
        if q.category in examples and not any(_shares_with(q, e) for e in examples[q.category])
    }
