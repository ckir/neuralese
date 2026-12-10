"""Question and pair filters, and the funnel that counts what each one removed.

Order of work is always: `filter_questions`, then `make_pairs` on the survivors, then
`filter_pairs`. Pairing before filtering would keep a pair only when both of its questions
happened to survive, squaring the survival rate.

The survivor count that every floor uses is the number of questions in surviving pairs,
that is, twice the number of pairs.
"""

from collections.abc import Iterable
from dataclasses import dataclass

from neuralese.thoughts.model import LoadedModel, top_next_tokens
from neuralese.thoughts.positions import PositionError, phrase_end
from neuralese.thoughts.questions import Question, fact_names

COMMON_FIRST_WORDS = frozenset(
    {"the", "a", "an", "new", "saint", "st", "st.", "san", "santa", "los", "las", "la", "le", "el", "de", "of"}
)

_MAX_EXAMPLES = 3


@dataclass
class Funnel:
    """What each filter step removed, in the order the steps ran.

    `start` and the removed counts are in the unit being filtered: questions for `filter_questions`,
    pairs for `filter_pairs`.
    """

    start: int
    steps: list[tuple[str, int, list[str]]]  # (filter name, number removed, up to 3 example prompts)

    def remaining(self) -> int:
        return self.start - sum(removed for _, removed, _ in self.steps)

    def render(self) -> str:
        lines = []
        for name, removed, examples in self.steps:
            line = f"{name}: -{removed}"
            if examples:
                line += f" (e.g. {' | '.join(examples)})"
            lines.append(line)
        lines.append(f"remaining: {self.remaining()}")
        return "\n".join(lines)


def first_tokens(lm: LoadedModel, names: Iterable[str]) -> set[int]:
    """The first token id of each name, tokenised with a leading space and without one (no special tokens)."""
    ids: set[int] = set()
    for name in names:
        for text in (f" {name}", name):
            encoded = lm.tokenizer(text, add_special_tokens=False).input_ids
            if encoded:
                ids.add(encoded[0])
    return ids


def _top_is_in(lm: LoadedModel, items: list[tuple[Question, str]], accepted: dict[int, set[int]]) -> list[bool]:
    """For each (question, prompt): is the model's top next token after the prompt one of the question's accepted tokens."""
    tops = top_next_tokens(lm, [prompt for _, prompt in items]) if items else []
    return [top in accepted[q.uid] for (q, _), top in zip(items, tops, strict=True)]


def _record(funnel: Funnel, name: str, removed: list[str]) -> None:
    funnel.steps.append((name, len(removed), removed[:_MAX_EXAMPLES]))


def filter_questions(lm: LoadedModel, questions: list[Question]) -> tuple[list[Question], Funnel]:
    """Keep the questions whose fact the model demonstrably knows, step by step.

    A question "answers correctly" at a prompt when the model's top next token after it is the first
    token of an accepted name: an answer alias for the two-step and second-step prompts, a name of the
    fact (`fact_names`) for the first-step prompt. The steps, each on the survivors of the one before:
    `fact_in_prompt` (the fact's full name occurs in the prompt, ignoring case), `position`
    (`phrase_end` raises), `two_step_wrong`, `step1_wrong`, `step2_wrong`. The two-step prompt runs
    first because it removes the most, so the single-step prompts run only on its survivors.
    """
    funnel = Funnel(start=len(questions), steps=[])
    alive = list(questions)

    stated = [q.fact.lower() in q.prompt.lower() for q in alive]
    _record(funnel, "fact_in_prompt", [q.prompt for q, gone in zip(alive, stated, strict=True) if gone])
    alive = [q for q, gone in zip(alive, stated, strict=True) if not gone]

    placed = []
    unplaced = []
    for q in alive:
        try:
            phrase_end(lm, q.prompt, q.phrase)
        except PositionError:
            unplaced.append(q)
        else:
            placed.append(q)
    alive = placed
    _record(funnel, "position", [q.prompt for q in unplaced])

    answers = {q.uid: first_tokens(lm, q.answer_aliases) for q in alive}
    facts = {q.uid: first_tokens(lm, fact_names(q)) for q in alive}
    for name, prompt_of, accepted in (
        ("two_step_wrong", lambda q: q.prompt, answers),
        ("step1_wrong", lambda q: q.step1_prompt, facts),
        ("step2_wrong", lambda q: q.step2_prompt, answers),
    ):
        right = _top_is_in(lm, [(q, prompt_of(q)) for q in alive], accepted)
        _record(funnel, name, [q.prompt for q, ok in zip(alive, right, strict=True) if not ok])
        alive = [q for q, ok in zip(alive, right, strict=True) if ok]
    return alive, funnel


def _first_word(q: Question) -> str:
    words = q.fact.split()
    return words[0].lower() if words else ""


def filter_pairs(
    lm: LoadedModel, pairs: list[tuple[Question, Question]]
) -> tuple[list[tuple[Question, Question]], Funnel]:
    """Keep the pairs usable for swap experiments, step by step.

    The steps, each on the survivors of the one before: `common_first_word` (either fact's first word,
    lower-cased, is in `COMMON_FIRST_WORDS`), `same_fact_token` (the two facts' first tokens intersect),
    `same_answer_token` (likewise for the answers' aliases). The funnel counts pairs; a floor counts
    the questions in the surviving pairs, twice the number of pairs.
    """
    funnel = Funnel(start=len(pairs), steps=[])
    alive = list(pairs)
    rules = (
        ("common_first_word", lambda a, b: _first_word(a) in COMMON_FIRST_WORDS or _first_word(b) in COMMON_FIRST_WORDS),
        ("same_fact_token", lambda a, b: bool(first_tokens(lm, fact_names(a)) & first_tokens(lm, fact_names(b)))),
        ("same_answer_token", lambda a, b: bool(first_tokens(lm, a.answer_aliases) & first_tokens(lm, b.answer_aliases))),
    )
    for name, removes in rules:
        flags = [removes(*pair) for pair in alive]
        _record(funnel, name, [a.prompt for (a, _), gone in zip(alive, flags, strict=True) if gone])
        alive = [pair for pair, gone in zip(alive, flags, strict=True) if not gone]
    return alive, funnel
