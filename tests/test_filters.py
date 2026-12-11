import pytest

from neuralese.thoughts import filters
from neuralese.thoughts.examples import Prefixes
from neuralese.thoughts.filters import (
    COMMON_FIRST_WORDS,
    Funnel,
    filter_pairs,
    filter_questions,
    first_tokens,
)
from neuralese.thoughts.questions import Question


def make(uid, *, fact="France", answer="Dune", aliases=None, prompt=None, phrase=None, step1=None, step2=None):
    """A question whose three prompts are unique to its uid, so a fake can tell them apart."""
    phrase = f"novel Hamlet{uid}" if phrase is None else phrase
    return Question(
        uid=uid,
        category="books",
        relation="novel-author",
        prompt=f"Q{uid} the author of the {phrase} was born in" if prompt is None else prompt,
        step1_prompt=f"S1-{uid} the author of the novel Hamlet{uid} is" if step1 is None else step1,
        step2_prompt=f"S2-{uid} the author {fact} was born in" if step2 is None else step2,
        phrase=phrase,
        fact=fact,
        fact_id=f"Q{uid}",
        answer=answer,
        answer_aliases=tuple(aliases) if aliases is not None else (answer,),
        split="train",
        detector_holdout=False,
    )


def unplaced(uid):
    """A question whose phrase does not occur in its prompt."""
    return make(uid, prompt=f"Q{uid} the author of the novel Hamlet{uid} was born in", phrase="not in the prompt")


def token(lm, word):
    return lm.tokenizer(word, add_special_tokens=False).input_ids[0]


def install_fake(monkeypatch, lm, predicted):
    """Replace top_next_tokens by a table prompt -> predicted word; an unlisted prompt is an error.

    Returns the list of calls, each the list of prompts asked for in one call.
    """
    calls = []

    def fake(model, prompts, **_):
        assert model is lm
        calls.append(list(prompts))
        missing = [p for p in prompts if p not in predicted]
        assert not missing, f"the filter asked for prompts the test did not expect: {missing}"
        return [token(lm, predicted[p]) for p in prompts]

    monkeypatch.setattr(filters, "top_next_tokens", fake)
    return calls


def knows(q, *, two="Dune", one="France", second="Dune"):
    """What the model predicts after each of the question's three prompts."""
    return {q.prompt: two, q.step1_prompt: one, q.step2_prompt: second}


def test_first_tokens_cover_both_spacings(spaced_tokenizer_lm):
    # a byte-level tokenizer, where " Orwell" and "Orwell" start with different tokens
    t = spaced_tokenizer_lm.tokenizer
    with_space, without = t(" Orwell", add_special_tokens=False).input_ids[0], t("Orwell", add_special_tokens=False).input_ids[0]
    assert with_space != without and first_tokens(spaced_tokenizer_lm, ["Orwell"]) == {with_space, without}


def test_first_tokens_collects_every_name(tiny_lm):
    assert first_tokens(tiny_lm, ["Dune", "France sat"]) == {token(tiny_lm, "Dune"), token(tiny_lm, "France")}
    assert first_tokens(tiny_lm, []) == set()


def test_keeps_a_question_the_model_knows(tiny_lm, monkeypatch):
    # the answer is reached through an alias; the first step is answered with the last word of a two-word fact
    q = make(1, fact="The France", answer="slept", aliases=("slept", "Dune"))
    calls = install_fake(monkeypatch, tiny_lm, knows(q, two="Dune", one="France", second="slept"))
    kept, funnel = filter_questions(tiny_lm, [q])
    assert kept == [q]
    assert funnel.start == 1 and funnel.remaining() == 1
    assert calls == [[q.prompt], [q.step1_prompt], [q.step2_prompt]]


def six_questions():
    fact_in_prompt = make(1, prompt="Q1 the author of the novel France was born in", phrase="novel France")
    bad_position = unplaced(2)
    two_wrong = make(3)
    step1_wrong = make(4)
    step2_wrong = make(5)
    good = make(6)
    table = {}
    table.update(knows(two_wrong, two="the"))
    table.update(knows(step1_wrong, one="the"))
    table.update(knows(step2_wrong, second="the"))
    table.update(knows(good))
    return [fact_in_prompt, bad_position, two_wrong, step1_wrong, step2_wrong, good], table


def test_removes_in_order_and_counts(tiny_lm, monkeypatch):
    # 6 questions: one per removal reason, one survivor
    qs, table = six_questions()
    install_fake(monkeypatch, tiny_lm, table)
    kept, f = filter_questions(tiny_lm, qs)
    assert [(n, k) for n, k, _ in f.steps] == [("fact_in_prompt", 1), ("position", 1), ("two_step_wrong", 1), ("step1_wrong", 1), ("step2_wrong", 1)]
    assert f.start == 6 and f.remaining() == len(kept) == 1
    assert [q.uid for q in kept] == [6]


def test_each_step_names_the_prompt_it_removed(tiny_lm, monkeypatch):
    qs, table = six_questions()
    install_fake(monkeypatch, tiny_lm, table)
    _, f = filter_questions(tiny_lm, qs)
    assert [examples for _, _, examples in f.steps] == [[q.prompt] for q in qs[:5]]


def test_fact_in_prompt_ignores_case(tiny_lm, monkeypatch):
    q = make(1, fact="Hamlet1", prompt="Q1 the author of the novel HAMLET1 was born in", phrase="novel HAMLET1")
    install_fake(monkeypatch, tiny_lm, {})
    kept, f = filter_questions(tiny_lm, [q])
    assert kept == [] and f.steps[0][:2] == ("fact_in_prompt", 1)


def test_single_steps_run_only_on_two_step_survivors(tiny_lm, monkeypatch):
    # fake records prompts; step prompts of a two-step failure never requested
    two_wrong, step1_wrong, good = make(1), make(2), make(3)
    table = {
        two_wrong.prompt: "the",
        step1_wrong.prompt: "Dune",
        step1_wrong.step1_prompt: "the",
        **knows(good),
    }
    calls = install_fake(monkeypatch, tiny_lm, table)
    kept, _ = filter_questions(tiny_lm, [two_wrong, step1_wrong, good])
    assert kept == [good]
    assert calls == [
        [two_wrong.prompt, step1_wrong.prompt, good.prompt],
        [step1_wrong.step1_prompt, good.step1_prompt],
        [good.step2_prompt],
    ]


def test_position_failure_is_counted_not_raised(tiny_lm, monkeypatch):
    missing = unplaced(1)
    at_end = make(2, prompt="Q2 the author of the novel Hamlet2", phrase="novel Hamlet2")
    twice = make(3, prompt="Q3 the novel Hamlet3 and the novel Hamlet3 was born in", phrase="novel Hamlet3")
    inside_a_token = make(4, prompt="Q4 the author of the novel Hamlet4 was born in", phrase="novel Haml")
    good = make(5)
    calls = install_fake(monkeypatch, tiny_lm, knows(good))
    kept, f = filter_questions(tiny_lm, [missing, at_end, twice, inside_a_token, good])
    assert kept == [good]
    assert f.steps[1][:2] == ("position", 4)
    assert calls[0] == [good.prompt]


def test_every_step_is_recorded_even_when_nothing_is_removed(tiny_lm, monkeypatch):
    good = make(1)
    install_fake(monkeypatch, tiny_lm, knows(good))
    _, f = filter_questions(tiny_lm, [good])
    assert [(n, k, e) for n, k, e in f.steps] == [
        ("fact_in_prompt", 0, []),
        ("position", 0, []),
        ("two_step_wrong", 0, []),
        ("step1_wrong", 0, []),
        ("step2_wrong", 0, []),
    ]


def test_no_questions_gives_an_empty_funnel(tiny_lm, monkeypatch):
    install_fake(monkeypatch, tiny_lm, {})
    kept, f = filter_questions(tiny_lm, [])
    assert kept == [] and f.start == 0 and f.remaining() == 0 and len(f.steps) == 5


def test_a_funnel_keeps_at_most_three_examples(tiny_lm, monkeypatch):
    qs = [unplaced(i) for i in range(5)]
    install_fake(monkeypatch, tiny_lm, {})
    _, f = filter_questions(tiny_lm, qs)
    assert f.steps[1][1] == 5 and f.steps[1][2] == [q.prompt for q in qs[:3]]


def pair_of(uid, a_kwargs, b_kwargs):
    return make(uid, **a_kwargs), make(uid + 1, **b_kwargs)


def test_pair_filters(tiny_lm):
    # one pair per reason plus one survivor; step names and counts in order
    common = pair_of(10, {"fact": "France"}, {"fact": "St. Dune"})  # the second fact starts with a common word
    same_fact = pair_of(20, {"fact": "cat sat"}, {"fact": "cat mat"})  # both names can start with "cat"
    same_answer = pair_of(30, {"fact": "France", "answer": "slept"}, {"fact": "Dune", "answer": "on", "aliases": ("on", "slept")})
    survivor = pair_of(40, {"fact": "France", "answer": "mat"}, {"fact": "Dune", "answer": "then"})
    kept, f = filter_pairs(tiny_lm, [common, same_fact, same_answer, survivor])
    assert [(n, k) for n, k, _ in f.steps] == [("common_first_word", 1), ("same_fact_token", 1), ("same_answer_token", 1)]
    assert f.start == 4 and f.remaining() == len(kept) == 1
    assert kept == [survivor]


def test_pair_step_takes_each_pair_once_in_order(tiny_lm):
    # fails both the common-word and the same-token rule: counted under the first only
    both = pair_of(10, {"fact": "The cat"}, {"fact": "The cat"})
    # fails both the same-fact and the same-answer rule: counted under the first only
    fact_and_answer = pair_of(20, {"fact": "cat", "answer": "mat"}, {"fact": "cat", "answer": "mat"})
    kept, f = filter_pairs(tiny_lm, [both, fact_and_answer])
    assert kept == []
    assert [(n, k) for n, k, _ in f.steps] == [("common_first_word", 1), ("same_fact_token", 1), ("same_answer_token", 0)]
    assert [e for _, _, e in f.steps] == [[both[0].prompt], [fact_and_answer[0].prompt], []]


def test_common_first_word_checks_either_fact_lowercased(tiny_lm):
    first_is_common = pair_of(10, {"fact": "SAINT France"}, {"fact": "Dune"})
    kept, f = filter_pairs(tiny_lm, [first_is_common])
    assert kept == [] and f.steps[0][:2] == ("common_first_word", 1)
    assert {"the", "st.", "de", "of", "los"} <= COMMON_FIRST_WORDS


def test_no_pairs_gives_an_empty_funnel(tiny_lm):
    kept, f = filter_pairs(tiny_lm, [])
    assert kept == [] and f.start == 0 and f.remaining() == 0
    assert [n for n, _, _ in f.steps] == ["common_first_word", "same_fact_token", "same_answer_token"]


def test_funnel_render_has_examples_and_remaining():
    f = Funnel(start=10, steps=[("fact_in_prompt", 4, ["p1", "p2", "p3"]), ("position", 0, []), ("two_step_wrong", 2, ["p4"])])
    assert f.remaining() == 4
    assert f.render().splitlines() == [
        "fact_in_prompt: -4 (e.g. p1 | p2 | p3)",
        "position: -0",
        "two_step_wrong: -2 (e.g. p4)",
        "remaining: 4",
    ]


def test_funnel_without_steps_renders_its_start():
    f = Funnel(start=7, steps=[])
    assert f.remaining() == 7 and f.render() == "remaining: 7"


@pytest.mark.parametrize("name", ["fact_in_prompt", "position", "two_step_wrong", "step1_wrong", "step2_wrong"])
def test_question_filter_names_are_the_contract(tiny_lm, monkeypatch, name):
    install_fake(monkeypatch, tiny_lm, {})
    _, f = filter_questions(tiny_lm, [])
    assert name in [n for n, _, _ in f.steps]


# --- worked examples before the prompts, and the short-name rule --------------------------------

QUESTION_STEPS = ["fact_in_prompt", "position", "two_step_wrong", "step1_wrong", "step2_wrong"]


def prefixed(two="EX2 cat.\n", one="EX1 cat.\n", second="EXS cat.\n"):
    return Prefixes(two_step=two, step1=one, step2=second, example_uids=(99,))


def test_default_call_is_unchanged(tiny_lm, monkeypatch):
    qs, table = six_questions()
    install_fake(monkeypatch, tiny_lm, table)
    kept, funnel = filter_questions(tiny_lm, qs)
    explicit_kept, explicit_funnel = filter_questions(tiny_lm, qs, prefixes=None, ignore_short_names=False)
    assert [n for n, _, _ in funnel.steps] == QUESTION_STEPS
    assert [q.uid for q in kept] == [6]
    assert (explicit_kept, explicit_funnel) == (kept, funnel)


def test_prefix_is_sent_before_each_prompt(tiny_lm, monkeypatch):
    q = make(1)
    prefixes = {1: prefixed(two="A1 cat.\n", one="B1 cat.\n", second="C1 cat.\n")}
    table = {
        "A1 cat.\n" + q.prompt: "Dune",
        "B1 cat.\n" + q.step1_prompt: "France",
        "C1 cat.\n" + q.step2_prompt: "Dune",
    }
    calls = install_fake(monkeypatch, tiny_lm, table)
    kept, funnel = filter_questions(tiny_lm, [q], prefixes=prefixes)
    assert kept == [q]
    assert calls == [["A1 cat.\n" + q.prompt], ["B1 cat.\n" + q.step1_prompt], ["C1 cat.\n" + q.step2_prompt]]
    assert [n for n, _, _ in funnel.steps] == ["no_examples", *QUESTION_STEPS]
    assert funnel.start == 1 and funnel.remaining() == 1


def test_question_without_examples_is_counted_as_no_examples(tiny_lm, monkeypatch):
    with_examples, without = make(1), make(2)
    prefixes = {1: prefixed()}
    table = {
        "EX2 cat.\n" + with_examples.prompt: "Dune",
        "EX1 cat.\n" + with_examples.step1_prompt: "France",
        "EXS cat.\n" + with_examples.step2_prompt: "Dune",
    }
    calls = install_fake(monkeypatch, tiny_lm, table)
    kept, funnel = filter_questions(tiny_lm, [without, with_examples], prefixes=prefixes)
    assert kept == [with_examples]
    assert funnel.start == 2 and funnel.steps[0] == ("no_examples", 1, [without.prompt])
    assert [removed for _, removed, _ in funnel.steps[1:]] == [0, 0, 0, 0, 0]
    assert all(without.prompt not in prompt and without.step1_prompt not in prompt for call in calls for prompt in call)


def test_empty_prefixes_remove_every_question_and_ask_the_model_nothing(tiny_lm, monkeypatch):
    # an empty mapping is still "prefixes given", not "no prefixes"
    qs = [make(1), make(2)]
    calls = install_fake(monkeypatch, tiny_lm, {})
    kept, funnel = filter_questions(tiny_lm, qs, prefixes={})
    assert kept == [] and calls == []
    assert [(n, k) for n, k, _ in funnel.steps] == [("no_examples", 2)] + [(n, 0) for n in QUESTION_STEPS]


def test_position_and_fact_checks_ignore_the_prefix(tiny_lm, monkeypatch):
    # the prefix names this question's fact and its phrase, and the phrase would then occur twice in prefix + prompt
    q = make(1)
    prefix = f"{q.fact} {q.phrase}.\n"
    unplaced_q = unplaced(2)
    prefixes = {1: prefixed(two=prefix, one=prefix, second=prefix), 2: prefixed(two=unplaced_q.phrase + "\n")}
    table = {prefix + q.prompt: "Dune", prefix + q.step1_prompt: "France", prefix + q.step2_prompt: "Dune"}
    install_fake(monkeypatch, tiny_lm, table)
    kept, funnel = filter_questions(tiny_lm, [q, unplaced_q], prefixes=prefixes)
    assert kept == [q]
    steps = {n: k for n, k, _ in funnel.steps}
    assert steps["fact_in_prompt"] == 0 and steps["position"] == 1


def test_short_names_are_ignored_when_a_longer_one_exists(tiny_lm, monkeypatch):
    q = make(1, answer="Thailand", aliases=("the", "Thailand"))
    # the model's top token is the article, which is an alias but a short one
    install_fake(monkeypatch, tiny_lm, knows(q, two="the", one="France", second="Thailand"))
    kept, funnel = filter_questions(tiny_lm, [q])
    assert kept == [q]  # without the rule the article counts as the answer
    kept, funnel = filter_questions(tiny_lm, [q], ignore_short_names=True)
    assert kept == [] and {n: k for n, k, _ in funnel.steps}["two_step_wrong"] == 1


def test_short_names_are_ignored_for_the_fact_names_too(tiny_lm, monkeypatch):
    # names of the fact: "the cat" and its last word "cat" (3 characters, so ignored)
    q = make(1, fact="the cat")
    install_fake(monkeypatch, tiny_lm, knows(q, two="Dune", one="cat", second="Dune"))
    assert filter_questions(tiny_lm, [q])[0] == [q]
    kept, funnel = filter_questions(tiny_lm, [q], ignore_short_names=True)
    assert kept == [] and {n: k for n, k, _ in funnel.steps}["step1_wrong"] == 1


def test_a_name_of_exactly_four_characters_is_kept_by_the_rule(tiny_lm, monkeypatch):
    # "Dune" is 4 characters, "the" 3: the longer-than-3 rule keeps "Dune" and drops "the"
    q = make(1, answer="Dune", aliases=("the", "Dune"))
    install_fake(monkeypatch, tiny_lm, knows(q, two="Dune", one="France", second="Dune"))
    assert filter_questions(tiny_lm, [q], ignore_short_names=True)[0] == [q]


def test_short_names_are_kept_when_they_are_all_there_is(tiny_lm, monkeypatch):
    q = make(1, answer="UK", aliases=("UK",))
    install_fake(monkeypatch, tiny_lm, knows(q, two="UK", one="France", second="UK"))
    kept, _ = filter_questions(tiny_lm, [q], ignore_short_names=True)
    assert kept == [q]
    q = make(2, answer="cat", aliases=("cat", "the"))  # both short: the whole list is used
    install_fake(monkeypatch, tiny_lm, knows(q, two="the", one="France", second="cat"))
    assert filter_questions(tiny_lm, [q], ignore_short_names=True)[0] == [q]
