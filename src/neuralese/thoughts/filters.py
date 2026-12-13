"""Question and pair filters, and the funnel that counts what each one removed.

Order of work is always: `filter_questions`, then `make_pairs` on the survivors, then
`filter_pairs`. Pairing before filtering would keep a pair only when both of its questions
happened to survive, squaring the survival rate.

The survivor count that every floor uses is the number of questions in surviving pairs,
that is, twice the number of pairs.
"""

from collections.abc import Iterable
from dataclasses import dataclass

from neuralese.thoughts.examples import Prefixes
from neuralese.thoughts.model import LoadedModel, top_next_tokens
from neuralese.thoughts.names import COMMON_FIRST_WORDS, clean_names_of, first_word, names_in_text  # noqa: F401  (first_word is re-exported)
from neuralese.thoughts.positions import PositionError, phrase_end
from neuralese.thoughts.questions import Question, fact_names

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
        lines = [f"in: {self.start}"]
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
        if not name.strip():
            continue
        for text in (f" {name}", name):
            encoded = lm.tokenizer(text, add_special_tokens=False).input_ids
            if encoded:
                ids.add(encoded[0])
    return ids


def _top_is_in(
    lm: LoadedModel, items: list[tuple[Question, str]], accepted: dict[int, set[int]]
) -> list[tuple[bool, int]]:
    """For each (question, prompt): is the model's top next token after the prompt one of the question's accepted tokens, and that token."""
    tops = top_next_tokens(lm, [prompt for _, prompt in items]) if items else []
    return [(top in accepted[q.uid], top) for (q, _), top in zip(items, tops, strict=True)]


def _record(funnel: Funnel, name: str, removed: list[str]) -> None:
    funnel.steps.append((name, len(removed), removed[:_MAX_EXAMPLES]))


@dataclass(frozen=True)
class AcceptedNames:
    """The names that count as right for one question: `facts` for the first-step prompt, `answers` for the others."""

    facts: tuple[str, ...]
    answers: tuple[str, ...]


def accepted_names(q: Question, two_step_prefix: str = "") -> AcceptedNames:
    """The names that count as right in stage 0 with `clean_names`, in input order.

    `facts` are the clean names of the fact (`clean_names_of(fact_names(q))`, all of them when none is clean)
    that do not occur as a whole word in `two_step_prefix + q.prompt`. `answers` are the clean names of the
    answer aliases (no fallback: an alias that is not clean never counts) that do not occur in the bare
    `q.prompt`. Stage 3 must use this function, with the two-step prefix rebuilt from the recorded
    `example_uids`, rather than recompute the names. An empty `answers` or `facts` means the question has no
    name that counts.
    """
    text = two_step_prefix + q.prompt
    return AcceptedNames(
        facts=tuple(n for n in clean_names_of(fact_names(q)) if not names_in_text([n], text)),
        answers=tuple(n for n in clean_names_of(q.answer_aliases, fallback=False) if not names_in_text([n], q.prompt)),
    )


def filter_questions(
    lm: LoadedModel,
    questions: list[Question],
    *,
    prefixes: dict[int, Prefixes] | None = None,
    clean_names: bool = False,
    predictions: dict | None = None,
) -> tuple[list[Question], Funnel]:
    """Keep the questions whose fact the model demonstrably knows, step by step.

    A question "answers correctly" at a prompt when the model's top next token after it is the first
    token of an accepted name: an answer alias for the two-step and second-step prompts, a name of the
    fact (`fact_names`) for the first-step prompt. The steps, each on the survivors of the one before:
    `fact_in_prompt` (the fact's full name occurs in the prompt, ignoring case), `position`
    (`phrase_end` raises), `two_step_wrong`, `step1_wrong`, `step2_wrong`. The two-step prompt runs
    first because it removes the most, so the single-step prompts run only on its survivors.

    With `prefixes` (even an empty mapping) a first step `no_examples` removes the questions that have
    no entry, and the model is given each entry's prefix before the matching prompt; `fact_in_prompt`
    and `position` look at the two-step prompt with its prefix in front of it, since that is the text
    the model reads. With `clean_names`, the answer aliases and the names of the fact that count as right
    are cut to `clean_names_of` them, and a name that occurs as a whole word (`names_in_text`) in the prompt
    is not accepted either, but the question stays unless nothing acceptable is left: `fact_in_prompt`
    removes a question when the full fact occurs in the prefixed two-step text (as without `clean_names`)
    or when none of the clean names of the fact (`fact_names`) is absent from that text, and a step
    `answer_in_prompt`, right after it, removes one when its canonical answer occurs in its bare prompt (an
    example's own answer in a prefix is not a leak of this one's) or when none of the clean names of its
    answer aliases is absent from that prompt: a question also goes there when none of its answer aliases is
    a clean name (no fallback for answers; facts keep it). The names left are the ones that count as right
    (`accepted_names`).

    With `predictions` (a dict the caller owns) it is filled as `predictions[uid][field] = [token_id,
    token_text]` for every prompt that was asked, field "two_step", "step1" or "step2", so a question
    removed at `two_step_wrong` has only the first.
    """
    funnel = Funnel(start=len(questions), steps=[])
    alive = list(questions)

    if prefixes is not None:
        _record(funnel, "no_examples", [q.prompt for q in alive if q.uid not in prefixes])
        alive = [q for q in alive if q.uid in prefixes]

    def asked(q: Question, prompt: str, field: str) -> str:
        return prompt if prefixes is None else getattr(prefixes[q.uid], field) + prompt

    names_of: dict[int, AcceptedNames] = {}

    def fact_stated(q: Question) -> bool:
        text = asked(q, q.prompt, "two_step")
        if clean_names:
            prefix = "" if prefixes is None else prefixes[q.uid].two_step
            names_of[q.uid] = accepted_names(q, prefix)
        if q.fact.lower() in text.lower():
            return True
        return clean_names and not names_of[q.uid].facts

    stated = [fact_stated(q) for q in alive]
    _record(funnel, "fact_in_prompt", [q.prompt for q, gone in zip(alive, stated, strict=True) if gone])
    alive = [q for q, gone in zip(alive, stated, strict=True) if not gone]

    if clean_names:

        def answer_stated(q: Question) -> bool:
            return bool(names_in_text([q.answer], q.prompt)) or not names_of[q.uid].answers

        leaked = [answer_stated(q) for q in alive]
        _record(funnel, "answer_in_prompt", [q.prompt for q, gone in zip(alive, leaked, strict=True) if gone])
        alive = [q for q, gone in zip(alive, leaked, strict=True) if not gone]

    placed = []
    unplaced = []
    for q in alive:
        try:
            phrase_end(lm, asked(q, q.prompt, "two_step"), q.phrase)
        except PositionError:
            unplaced.append(q)
        else:
            placed.append(q)
    alive = placed
    _record(funnel, "position", [q.prompt for q in unplaced])

    answers = {q.uid: first_tokens(lm, names_of[q.uid].answers if clean_names else q.answer_aliases) for q in alive}
    facts = {q.uid: first_tokens(lm, names_of[q.uid].facts if clean_names else fact_names(q)) for q in alive}

    for name, field, text_of, accepted in (
        ("two_step_wrong", "two_step", lambda q: asked(q, q.prompt, "two_step"), answers),
        ("step1_wrong", "step1", lambda q: asked(q, q.step1_prompt, "step1"), facts),
        ("step2_wrong", "step2", lambda q: asked(q, q.step2_prompt, "step2"), answers),
    ):
        results = _top_is_in(lm, [(q, text_of(q)) for q in alive], accepted)
        if predictions is not None:
            for q, (_, top) in zip(alive, results, strict=True):
                predictions.setdefault(q.uid, {})[field] = [top, lm.tokenizer.decode([top])]
        _record(funnel, name, [q.prompt for q, (ok, _) in zip(alive, results, strict=True) if not ok])
        alive = [q for q, (ok, _) in zip(alive, results, strict=True) if ok]
    return alive, funnel


def _first_word(q: Question) -> str:
    words = q.fact.split()
    return words[0].lower() if words else ""


def filter_pairs(
    lm: LoadedModel, pairs: list[tuple[Question, Question]], *, clean_names: bool = False
) -> tuple[list[tuple[Question, Question]], Funnel]:
    """Keep the pairs usable for swap experiments, step by step.

    The steps, each on the survivors of the one before: `common_first_word` (either fact's first word,
    lower-cased, is in `COMMON_FIRST_WORDS`), `same_fact_token` (the two facts' first tokens intersect),
    `same_answer_token` (likewise for the answers' aliases). The funnel counts pairs; a floor counts
    the questions in the surviving pairs, twice the number of pairs. With `clean_names` the names
    compared in the last two steps are cut to `clean_names_of` them, on both sides.
    """
    funnel = Funnel(start=len(pairs), steps=[])
    alive = list(pairs)
    names = clean_names_of if clean_names else list
    rules = (
        (
            "common_first_word",
            lambda a, b: _first_word(a) in COMMON_FIRST_WORDS or _first_word(b) in COMMON_FIRST_WORDS,
        ),
        (
            "same_fact_token",
            lambda a, b: bool(first_tokens(lm, names(fact_names(a))) & first_tokens(lm, names(fact_names(b)))),
        ),
        (
            "same_answer_token",
            lambda a, b: bool(first_tokens(lm, names(a.answer_aliases)) & first_tokens(lm, names(b.answer_aliases))),
        ),
    )
    for name, removes in rules:
        flags = [removes(*pair) for pair in alive]
        _record(funnel, name, [a.prompt for (a, _), gone in zip(alive, flags, strict=True) if gone])
        alive = [pair for pair, gone in zip(alive, flags, strict=True) if not gone]
    return alive, funnel
