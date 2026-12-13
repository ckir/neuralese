import pytest

from neuralese.thoughts import filters
from neuralese.thoughts.examples import Prefixes
from neuralese.thoughts.filters import (
    COMMON_FIRST_WORDS,
    Funnel,
    clean_names_of,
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
    with_space, without = (
        t(" Orwell", add_special_tokens=False).input_ids[0],
        t("Orwell", add_special_tokens=False).input_ids[0],
    )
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
    assert [(n, k) for n, k, _ in f.steps] == [
        ("fact_in_prompt", 1),
        ("position", 1),
        ("two_step_wrong", 1),
        ("step1_wrong", 1),
        ("step2_wrong", 1),
    ]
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
    same_answer = pair_of(
        30, {"fact": "France", "answer": "slept"}, {"fact": "Dune", "answer": "on", "aliases": ("on", "slept")}
    )
    survivor = pair_of(40, {"fact": "France", "answer": "mat"}, {"fact": "Dune", "answer": "then"})
    kept, f = filter_pairs(tiny_lm, [common, same_fact, same_answer, survivor])
    assert [(n, k) for n, k, _ in f.steps] == [
        ("common_first_word", 1),
        ("same_fact_token", 1),
        ("same_answer_token", 1),
    ]
    assert f.start == 4 and f.remaining() == len(kept) == 1
    assert kept == [survivor]


def test_pair_step_takes_each_pair_once_in_order(tiny_lm):
    # fails both the common-word and the same-token rule: counted under the first only
    both = pair_of(10, {"fact": "The cat"}, {"fact": "The cat"})
    # fails both the same-fact and the same-answer rule: counted under the first only
    fact_and_answer = pair_of(20, {"fact": "cat", "answer": "mat"}, {"fact": "cat", "answer": "mat"})
    kept, f = filter_pairs(tiny_lm, [both, fact_and_answer])
    assert kept == []
    assert [(n, k) for n, k, _ in f.steps] == [
        ("common_first_word", 1),
        ("same_fact_token", 1),
        ("same_answer_token", 0),
    ]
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
    f = Funnel(
        start=10, steps=[("fact_in_prompt", 4, ["p1", "p2", "p3"]), ("position", 0, []), ("two_step_wrong", 2, ["p4"])]
    )
    assert f.remaining() == 4
    assert f.render().splitlines() == [
        "in: 10",
        "fact_in_prompt: -4 (e.g. p1 | p2 | p3)",
        "position: -0",
        "two_step_wrong: -2 (e.g. p4)",
        "remaining: 4",
    ]


def test_funnel_without_steps_renders_its_start():
    f = Funnel(start=7, steps=[])
    assert f.remaining() == 7 and f.render() == "in: 7\nremaining: 7"


@pytest.mark.parametrize("name", ["fact_in_prompt", "position", "two_step_wrong", "step1_wrong", "step2_wrong"])
def test_question_filter_names_are_the_contract(tiny_lm, monkeypatch, name):
    install_fake(monkeypatch, tiny_lm, {})
    _, f = filter_questions(tiny_lm, [])
    assert name in [n for n, _, _ in f.steps]


# --- worked examples before the prompts, and the clean-name rule ---------------------------------

QUESTION_STEPS = ["fact_in_prompt", "position", "two_step_wrong", "step1_wrong", "step2_wrong"]


def prefixed(two="EX2 cat.\n", one="EX1 cat.\n", second="EXS cat.\n"):
    return Prefixes(two_step=two, step1=one, step2=second, example_uids=(99,))


def test_default_call_is_unchanged(tiny_lm, monkeypatch):
    qs, table = six_questions()
    install_fake(monkeypatch, tiny_lm, table)
    kept, funnel = filter_questions(tiny_lm, qs)
    explicit_kept, explicit_funnel = filter_questions(tiny_lm, qs, prefixes=None, clean_names=False)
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


def test_fact_in_prompt_and_position_use_the_prefixed_text_when_given(tiny_lm, monkeypatch):
    good = make(1)
    # the fact is named only in the prefix: the bare prompt would pass the step, the prefixed text does not
    in_prefix = make(2)
    # the phrase occurs once in the prompt and once more in the prefix: one place in the prompt, two in the prefixed text
    twice = make(3)
    # the phrase is not in the prompt at all but occurs once in the prefix: the bare prompt fails the step, the prefixed text does not
    only_in_prefix = unplaced(4)
    assert in_prefix.fact.lower() not in in_prefix.prompt.lower()
    prefixes = {
        1: prefixed(two="A1 cat.\n", one="B1 cat.\n", second="C1 cat.\n"),
        2: prefixed(two=f"{in_prefix.fact} is a country.\n"),
        3: prefixed(two=f"{twice.phrase} again.\n"),
        4: prefixed(two=f"{only_in_prefix.phrase} and more.\n", one="B4 cat.\n", second="C4 cat.\n"),
    }
    table = {
        "A1 cat.\n" + good.prompt: "Dune",
        "B1 cat.\n" + good.step1_prompt: "France",
        "C1 cat.\n" + good.step2_prompt: "Dune",
        prefixes[4].two_step + only_in_prefix.prompt: "the",  # reaches the model, which gets it wrong
    }
    calls = install_fake(monkeypatch, tiny_lm, table)
    kept, funnel = filter_questions(tiny_lm, [good, in_prefix, twice, only_in_prefix], prefixes=prefixes)
    steps = {n: k for n, k, _ in funnel.steps}
    assert steps["fact_in_prompt"] == 1 and funnel.steps[1] == ("fact_in_prompt", 1, [in_prefix.prompt])
    assert steps["position"] == 1 and [e for n, _, e in funnel.steps if n == "position"] == [[twice.prompt]]
    assert steps["two_step_wrong"] == 1 and [e for n, _, e in funnel.steps if n == "two_step_wrong"] == [
        [only_in_prefix.prompt]
    ]
    assert kept == [good]
    assert calls[0] == [prefixes[1].two_step + good.prompt, prefixes[4].two_step + only_in_prefix.prompt]


def test_prefix_that_does_not_touch_the_fact_or_phrase_changes_neither_step(tiny_lm, monkeypatch):
    q = make(1)
    prefixes = {1: prefixed(two="A1 cat.\n", one="B1 cat.\n", second="C1 cat.\n")}
    table = {
        "A1 cat.\n" + q.prompt: "Dune",
        "B1 cat.\n" + q.step1_prompt: "France",
        "C1 cat.\n" + q.step2_prompt: "Dune",
    }
    install_fake(monkeypatch, tiny_lm, table)
    kept, funnel = filter_questions(tiny_lm, [q], prefixes=prefixes)
    assert (
        kept == [q]
        and {n: k for n, k, _ in funnel.steps}["fact_in_prompt"] == 0
        and {n: k for n, k, _ in funnel.steps}["position"] == 0
    )


def test_clean_names_drop_short_and_common_first_word_names():
    assert clean_names_of(["the US", "US", "United States"]) == ["United States"]
    assert clean_names_of(["USA", "the UK"]) == ["USA"]
    assert clean_names_of(iter(["St. Louis", "Cat", "Saint Paul", "Mo"])) == [
        "Cat"
    ]  # longer than 2 characters: "Cat" stays
    assert clean_names_of(("Dune", "an Ox")) == ["Dune"]


def test_clean_names_keep_all_when_none_survive():
    assert clean_names_of(["the UK", "UK"]) == ["the UK", "UK"]
    assert clean_names_of(["UK"]) == ["UK"]
    assert clean_names_of(iter(["a Cat", "El"])) == ["a Cat", "El"]
    assert clean_names_of([]) == []


def test_clean_names_apply_to_answers_and_facts(tiny_lm, monkeypatch):
    # answer: the alias "the cat" starts with the model's top token "the", but is dropped for its common first word
    answer_q = make(1, answer="Dune", aliases=("Dune", "the cat"))
    install_fake(monkeypatch, tiny_lm, knows(answer_q, two="the", one="France", second="Dune"))
    assert filter_questions(tiny_lm, [answer_q])[0] == [answer_q]
    kept, funnel = filter_questions(tiny_lm, [answer_q], clean_names=True)
    assert kept == [] and {n: k for n, k, _ in funnel.steps}["two_step_wrong"] == 1
    # second step answers use the same names
    install_fake(monkeypatch, tiny_lm, knows(answer_q, two="Dune", one="France", second="the"))
    assert filter_questions(tiny_lm, [answer_q])[0] == [answer_q]
    kept, funnel = filter_questions(tiny_lm, [answer_q], clean_names=True)
    assert kept == [] and {n: k for n, k, _ in funnel.steps}["step2_wrong"] == 1
    # fact: the names of "the cat" are "the cat" and "cat"; the first is dropped, so the top token "the" no longer passes
    fact_q = make(2, fact="the cat")
    install_fake(monkeypatch, tiny_lm, knows(fact_q, two="Dune", one="the", second="Dune"))
    assert filter_questions(tiny_lm, [fact_q])[0] == [fact_q]
    kept, funnel = filter_questions(tiny_lm, [fact_q], clean_names=True)
    assert kept == [] and {n: k for n, k, _ in funnel.steps}["step1_wrong"] == 1
    # the name that is left still passes
    install_fake(monkeypatch, tiny_lm, knows(fact_q, two="Dune", one="cat", second="Dune"))
    assert filter_questions(tiny_lm, [fact_q], clean_names=True)[0] == [fact_q]


def test_clean_names_keep_the_clean_answer_and_remove_a_question_with_none(tiny_lm, monkeypatch):
    q = make(1, answer="cat", aliases=("cat", "the"))  # "cat" is clean, "the" is not
    install_fake(monkeypatch, tiny_lm, knows(q, two="cat", one="France", second="cat"))
    assert filter_questions(tiny_lm, [q], clean_names=True)[0] == [q]
    # nothing is clean: no answer name counts (owner ruling 2026-12-12), so the question goes at answer_in_prompt
    q = make(2, answer="UK", aliases=("UK", "the UK"))
    calls = install_fake(monkeypatch, tiny_lm, knows(q, two="the", one="France", second="UK"))
    kept, funnel = filter_questions(tiny_lm, [q], clean_names=True)
    assert kept == [] and {n: k for n, k, _ in funnel.steps}["answer_in_prompt"] == 1 and calls == []
    # without clean_names every alias still counts
    install_fake(monkeypatch, tiny_lm, knows(q, two="the", one="France", second="UK"))
    assert filter_questions(tiny_lm, [q])[0] == [q]


def test_accepted_names_leave_out_names_in_the_prompt_and_unclean_answers():
    q = make(
        1,
        fact="Shinzo Abe",
        answer="Tokyo",
        aliases=("Tokyo", "the capital", "TK"),
        prompt="Q1 the wife of Abe was born in",
    )
    # "Abe" (the fact's last word) is in the prompt; "the capital" and "TK" are not clean answer names
    assert filters.accepted_names(q) == filters.AcceptedNames(facts=("Shinzo Abe",), answers=("Tokyo",))
    # the fact is checked against the two-step prefix and the prompt together, the answer against the bare prompt
    assert filters.accepted_names(q, "Shinzo Abe lived in Tokyo.\n") == filters.AcceptedNames(
        facts=(), answers=("Tokyo",)
    )
    # no clean answer name: none is accepted; a fact with no clean name keeps all of its names
    q = make(2, fact="UK", answer="La Congolaise", aliases=("La Congolaise",))
    assert filters.accepted_names(q) == filters.AcceptedNames(facts=("UK",), answers=())
    # input order is kept, and the result cannot be changed
    q = make(3, fact="Mount Fuji", answer="Kyoto", aliases=("Kyoto", "Heian-kyo"))
    names = filters.accepted_names(q)
    assert names == filters.AcceptedNames(facts=("Mount Fuji", "Fuji"), answers=("Kyoto", "Heian-kyo"))
    with pytest.raises(AttributeError):
        names.answers = ()


def test_filter_questions_takes_its_names_from_accepted_names(tiny_lm, monkeypatch):
    q = make(1)
    seen = []
    real = filters.accepted_names

    def spy(question, two_step_prefix=""):
        seen.append((question.uid, two_step_prefix))
        return real(question, two_step_prefix)

    monkeypatch.setattr(filters, "accepted_names", spy)
    prefix = prefixed()
    install_fake(
        monkeypatch,
        tiny_lm,
        {
            prefix.two_step + q.prompt: "Dune",
            prefix.step1 + q.step1_prompt: "France",
            prefix.step2 + q.step2_prompt: "Dune",
        },
    )
    assert filter_questions(tiny_lm, [q], prefixes={1: prefix}, clean_names=True)[0] == [q]
    assert set(seen) == {(1, prefix.two_step)}
    # what the helper accepts is what the filter accepts
    monkeypatch.setattr(
        filters,
        "accepted_names",
        lambda question, two_step_prefix="": filters.AcceptedNames(facts=("France",), answers=("cat",)),
    )
    install_fake(
        monkeypatch,
        tiny_lm,
        {
            prefix.two_step + q.prompt: "Dune",
            prefix.step1 + q.step1_prompt: "France",
            prefix.step2 + q.step2_prompt: "Dune",
        },
    )
    kept, funnel = filter_questions(tiny_lm, [q], prefixes={1: prefix}, clean_names=True)
    assert kept == [] and {n: k for n, k, _ in funnel.steps}["two_step_wrong"] == 1


def test_filter_pairs_uses_clean_names_when_asked(tiny_lm):
    # the facts share only the first token of a short name ("on")
    via_short_fact_name = pair_of(10, {"fact": "Dune on", "answer": "mat"}, {"fact": "France on", "answer": "then"})
    # the answers share only the first token of an alias with a common first word ("the")
    via_common_alias = pair_of(
        20,
        {"fact": "France", "answer": "sat", "aliases": ("sat", "the")},
        {"fact": "Dune", "answer": "then", "aliases": ("then", "the")},
    )
    # the facts share the first token "cat" of names that are clean: removed either way
    really_same = pair_of(30, {"fact": "cat sat"}, {"fact": "cat mat"})
    pairs = [via_short_fact_name, via_common_alias, really_same]
    kept, f = filter_pairs(tiny_lm, pairs)
    assert kept == [] and [(n, k) for n, k, _ in f.steps] == [
        ("common_first_word", 0),
        ("same_fact_token", 2),
        ("same_answer_token", 1),
    ]
    assert filter_pairs(tiny_lm, pairs, clean_names=False) == (kept, f)  # the default
    kept, f = filter_pairs(tiny_lm, pairs, clean_names=True)
    assert kept == [via_short_fact_name, via_common_alias]
    assert [(n, k) for n, k, _ in f.steps] == [
        ("common_first_word", 0),
        ("same_fact_token", 1),
        ("same_answer_token", 0),
    ]
    assert [e for _, _, e in f.steps][1] == [really_same[0].prompt]
    # both sides of a pair are cleaned: the result is the same with the two questions of each pair the other way round
    swapped = [(b, a) for a, b in pairs]
    kept_swapped, f_swapped = filter_pairs(tiny_lm, swapped, clean_names=True)
    assert kept_swapped == [(b, a) for a, b in kept]
    assert [(n, k) for n, k, _ in f_swapped.steps] == [(n, k) for n, k, _ in f.steps]


def test_clean_names_leave_common_first_word_unchanged(tiny_lm):
    # the common-first-word rule looks at the facts as they are, with and without clean names
    common = pair_of(10, {"fact": "The cat"}, {"fact": "Dune"})
    for clean in (False, True):
        kept, f = filter_pairs(tiny_lm, [common], clean_names=clean)
        assert kept == [] and f.steps[0][:2] == ("common_first_word", 1)


# --- answers and facts that the prompt names, and the predictions the filter saw -----------------

CLEAN_STEPS = ["fact_in_prompt", "answer_in_prompt", "position", "two_step_wrong", "step1_wrong", "step2_wrong"]


def step_counts(funnel):
    return {n: k for n, k, _ in funnel.steps}


def test_fact_name_in_prompt_is_not_accepted_but_question_kept(tiny_lm, monkeypatch):
    # the fact "cat sat" has the short name "sat", and the prompt says "sat": the name is not accepted, the question stays
    q = make(1, fact="cat sat", prompt="Q1 sat the author of the novel Hamlet1 was born in")
    install_fake(monkeypatch, tiny_lm, knows(q, one="cat"))
    kept, funnel = filter_questions(tiny_lm, [q], clean_names=True)
    assert kept == [q] and step_counts(funnel) == {name: 0 for name in CLEAN_STEPS}
    # the model's top token at step 1 being the stated short name is now wrong, the first token of the full name right
    install_fake(monkeypatch, tiny_lm, knows(q, one="sat"))
    kept, funnel = filter_questions(tiny_lm, [q], clean_names=True)
    assert kept == [] and step_counts(funnel)["step1_wrong"] == 1 and step_counts(funnel)["fact_in_prompt"] == 0
    # without clean names every name counts, as before
    assert filter_questions(tiny_lm, [q])[0] == [q]


def test_fact_with_no_accepted_name_left_is_removed(tiny_lm, monkeypatch):
    # the only clean name of "the cat" is "cat", and the prompt says it
    q = make(1, fact="the cat", prompt="Q1 cat the author of the novel Hamlet1 was born in")
    install_fake(monkeypatch, tiny_lm, {})
    kept, funnel = filter_questions(tiny_lm, [q], clean_names=True)
    assert kept == [] and funnel.steps[0] == ("fact_in_prompt", 1, [q.prompt])


def test_generic_word_in_prompt_does_not_remove_question(tiny_lm, monkeypatch):
    # "City" is a name of the fact "New York City" only through the fallback (no name of it is clean)
    q = make(
        1, fact="New York City", prompt="Q1 the city where Hamlet1 was born is in the country of", phrase="city where"
    )
    install_fake(monkeypatch, tiny_lm, knows(q, one="New"))
    kept, funnel = filter_questions(tiny_lm, [q], clean_names=True)
    assert kept == [q] and funnel.steps[0] == ("fact_in_prompt", 0, [])


def test_spouse_surname_in_prompt_keeps_question(spaced_tokenizer_lm, monkeypatch):
    lm = spaced_tokenizer_lm
    q = make(
        1,
        fact="Michelle Obama",
        prompt="The spouse of Barack Obama was born in the country of",
        phrase="spouse of Barack Obama",
    )
    for word, kept_expected in (("Michelle", True), ("Obama", False)):
        install_fake(monkeypatch, lm, knows(q, one=word))
        kept, funnel = filter_questions(lm, [q], clean_names=True)
        assert (kept == [q]) is kept_expected and step_counts(funnel)["fact_in_prompt"] == 0
        assert step_counts(funnel)["step1_wrong"] == (0 if kept_expected else 1)
    # without clean names the surname is a name of the fact, so it counts as right
    install_fake(monkeypatch, lm, knows(q, one="Obama"))
    assert filter_questions(lm, [q])[0] == [q]


def test_fact_in_prompt_with_clean_names_looks_in_the_prefixed_text(tiny_lm, monkeypatch):
    # the full fact in the example prefix counts, as the model reads it; its short name in the prefix only is not accepted
    full_in_prefix = make(2, fact="Charlotte Smith")
    short_in_prefix = make(3, fact="Charlotte Smith")
    prefixes = {
        2: prefixed(two="Charlotte smith wrote.\n"),
        3: prefixed(two="smith wrote.\n", one="B3 cat.\n", second="C3 cat.\n"),
    }
    table = {
        "smith wrote.\n" + short_in_prefix.prompt: "Dune",
        "B3 cat.\n" + short_in_prefix.step1_prompt: "Charlotte",
        "C3 cat.\n" + short_in_prefix.step2_prompt: "Dune",
    }
    install_fake(monkeypatch, tiny_lm, table)
    kept, funnel = filter_questions(tiny_lm, [full_in_prefix, short_in_prefix], prefixes=prefixes, clean_names=True)
    assert kept == [short_in_prefix]
    assert funnel.steps[1] == ("fact_in_prompt", 1, [full_in_prefix.prompt])


def test_canonical_answer_in_prompt_is_removed(tiny_lm, monkeypatch):
    q = make(
        1,
        answer="Somalia",
        prompt="Q1 The president of Somalia was born in the country of",
        phrase="president of Somalia",
    )
    clear = make(3)
    install_fake(monkeypatch, tiny_lm, {**knows(clear), **knows(q, two="Somalia", second="Somalia")})
    kept, funnel = filter_questions(tiny_lm, [q, clear])
    assert kept == [q, clear] and "answer_in_prompt" not in [n for n, _, _ in funnel.steps]
    kept, funnel = filter_questions(tiny_lm, [q, clear], clean_names=True)
    assert kept == [clear] and [n for n, _, _ in funnel.steps] == CLEAN_STEPS
    assert funnel.steps[1] == ("answer_in_prompt", 1, [q.prompt])
    assert funnel.start == 2 and funnel.remaining() == 1


def test_answer_alias_in_prompt_is_dropped_not_removed(spaced_tokenizer_lm, monkeypatch):
    lm = spaced_tokenizer_lm
    q = make(
        1,
        answer="United Kingdom",
        aliases=("United Kingdom", "Britain"),
        prompt="The author born in Britain wrote the novel Hamlet1 and was born in the country of",
        phrase="novel Hamlet1",
    )
    install_fake(monkeypatch, lm, knows(q, two="United", second="United"))
    kept, funnel = filter_questions(lm, [q], clean_names=True)
    assert kept == [q] and step_counts(funnel)["answer_in_prompt"] == 0
    # the stated alias is no longer accepted at the two-step prompt (nor at the second step)
    for step, wrong in (
        ("two_step_wrong", {"two": "Britain", "second": "United"}),
        ("step2_wrong", {"two": "United", "second": "Britain"}),
    ):
        install_fake(monkeypatch, lm, knows(q, **wrong))
        kept, funnel = filter_questions(lm, [q], clean_names=True)
        assert kept == [] and step_counts(funnel)[step] == 1
    # without clean names every alias counts
    install_fake(monkeypatch, lm, knows(q, two="Britain", second="Britain"))
    assert filter_questions(lm, [q])[0] == [q]


def test_answer_in_prompt_looks_at_the_bare_prompt_and_follows_no_examples(tiny_lm, monkeypatch):
    # an example's answer in the prefix is no leak of this question's answer; the step comes after no_examples
    q = make(1, answer="Dune")
    unlisted = make(2)
    prefixes = {1: prefixed(two="Q9 someone was born in Dune.\n", one="B1 cat.\n", second="C1 cat.\n")}
    table = {
        prefixes[1].two_step + q.prompt: "Dune",
        prefixes[1].step1 + q.step1_prompt: "France",
        prefixes[1].step2 + q.step2_prompt: "Dune",
    }
    install_fake(monkeypatch, tiny_lm, table)
    kept, funnel = filter_questions(tiny_lm, [q, unlisted], prefixes=prefixes, clean_names=True)
    assert kept == [q]
    assert [n for n, _, _ in funnel.steps] == ["no_examples", *CLEAN_STEPS]
    assert [k for _, k, _ in funnel.steps] == [1, 0, 0, 0, 0, 0, 0]


def test_without_clean_names_steps_are_as_before(tiny_lm, monkeypatch):
    # the answer is in the prompt, the fact is named only by its last word: neither removes a question
    q = make(
        1, fact="Charlotte Smith", answer="Dune", prompt="Q1 Smith wrote Dune and was born in", phrase="Smith wrote"
    )
    install_fake(monkeypatch, tiny_lm, knows(q, one="Smith"))
    for kwargs in ({}, {"clean_names": False}, {"prefixes": {1: prefixed(two="", one="", second="")}}):
        kept, funnel = filter_questions(tiny_lm, [q], **kwargs)
        assert kept == [q]
        assert "answer_in_prompt" not in [n for n, _, _ in funnel.steps]
        assert step_counts(funnel)["fact_in_prompt"] == 0
    # the full name, even inside a longer word, still removes it, as before
    full = make(2, fact="Iran", prompt="Q2 the author of the novel Hamlet2 was born in Tirana")
    install_fake(monkeypatch, tiny_lm, {})
    kept, funnel = filter_questions(tiny_lm, [full])
    assert kept == [] and funnel.steps[0] == ("fact_in_prompt", 1, [full.prompt])


def test_predictions_are_recorded_for_every_prompt_run(tiny_lm, monkeypatch):
    fact_named = make(1, prompt="Q1 the author of the novel France was born in", phrase="novel France")
    no_place = unplaced(2)
    two_wrong, step1_wrong, step2_wrong, good = make(3), make(4), make(5), make(6)
    table = {}
    table.update(knows(two_wrong, two="the"))
    table.update(knows(step1_wrong, one="the"))
    table.update(knows(step2_wrong, second="the"))
    table.update(knows(good))
    install_fake(monkeypatch, tiny_lm, table)
    predictions: dict = {}
    qs = [fact_named, no_place, two_wrong, step1_wrong, step2_wrong, good]
    kept, _ = filter_questions(tiny_lm, qs, predictions=predictions)
    assert kept == [good]
    dune, france, the = ([token(tiny_lm, w), w] for w in ("Dune", "France", "the"))
    assert predictions == {
        3: {"two_step": the},
        4: {"two_step": dune, "step1": the},
        5: {"two_step": dune, "step1": france, "step2": the},
        6: {"two_step": dune, "step1": france, "step2": dune},
    }
    assert all(
        isinstance(value[0], int) and isinstance(value[1], str)
        for fields in predictions.values()
        for value in fields.values()
    )
    # the same with clean names and prefixes; a question with no entry in `prefixes` ran no prompt
    with_prefix = {
        q.uid: prefixed(two=f"A{q.uid} cat.\n", one=f"B{q.uid} cat.\n", second=f"C{q.uid} cat.\n") for q in qs[2:]
    }
    prefixed_table = {}
    for q in qs[2:]:
        prefixed_table.update(
            {f"A{q.uid} cat.\n" + q.prompt: table[q.prompt], f"B{q.uid} cat.\n" + q.step1_prompt: table[q.step1_prompt]}
        )
        prefixed_table[f"C{q.uid} cat.\n" + q.step2_prompt] = table[q.step2_prompt]
    install_fake(monkeypatch, tiny_lm, prefixed_table)
    again: dict = {}
    kept, _ = filter_questions(tiny_lm, qs, prefixes=with_prefix, clean_names=True, predictions=again)
    assert kept == [good] and again == {uid: fields for uid, fields in predictions.items() if uid >= 3}


def test_predictions_are_not_needed_and_not_touched_by_default(tiny_lm, monkeypatch):
    q = make(1)
    install_fake(monkeypatch, tiny_lm, knows(q))
    assert filter_questions(tiny_lm, [q])[0] == [q]
    predictions: dict = {}
    install_fake(monkeypatch, tiny_lm, {})
    assert filter_questions(tiny_lm, [], predictions=predictions)[0] == [] and predictions == {}


def test_generic_short_fact_names_do_not_collide_in_pairs(tiny_lm):
    # the facts differ in their first word; their last word, "University", is the same unknown token
    universities = pair_of(10, {"fact": "cat University", "answer": "mat"}, {"fact": "on University", "answer": "then"})
    kept, f = filter_pairs(tiny_lm, [universities])
    assert kept == [] and step_counts(f)["same_fact_token"] == 1
    kept, f = filter_pairs(tiny_lm, [universities], clean_names=True)
    assert kept == [universities] and [(n, k) for n, k, _ in f.steps] == [
        ("common_first_word", 0),
        ("same_fact_token", 0),
        ("same_answer_token", 0),
    ]
    # the same first word still collides
    same = pair_of(20, {"fact": "cat University", "answer": "mat"}, {"fact": "cat College", "answer": "then"})
    assert filter_pairs(tiny_lm, [same], clean_names=True)[0] == []


def test_fact_shorter_than_three_characters_in_the_prompt_is_still_removed_with_clean_names(tiny_lm, monkeypatch):
    # names_in_text never reports a name under 3 characters; the full-name check of today still catches it
    q = make(1, fact="UK", prompt="Q1 the author of the novel Hamlet1 born in the UK was born in")
    install_fake(monkeypatch, tiny_lm, {})
    for clean in (False, True):
        kept, funnel = filter_questions(tiny_lm, [q], clean_names=clean)
        assert kept == [] and funnel.steps[0] == ("fact_in_prompt", 1, [q.prompt])


def test_first_tokens_ignores_blank_names(spaced_tokenizer_lm):
    assert first_tokens(spaced_tokenizer_lm, ["France", "", "  "]) == first_tokens(spaced_tokenizer_lm, ["France"])


def test_funnel_render_starts_with_what_went_in():
    f = Funnel(start=10, steps=[("a", 3, ["p1"])])
    assert f.render().splitlines()[0] == "in: 10"


def test_canonical_answer_in_prompt_is_removed_even_with_another_clean_alias(tiny_lm, monkeypatch):
    q = make(1, answer="Dune", aliases=("Dune", "cat"), prompt="Q1 Dune the author of the novel Hamlet1 was born in")
    # the second alias is clean and absent from the prompt, so only the canonical answer in the prompt can remove the question
    assert filters.accepted_names(q).answers == ("cat",)
    assert filters.names_in_text(["cat"], q.prompt) == []
    calls = install_fake(monkeypatch, tiny_lm, knows(q, two="cat", one="France", second="cat"))
    kept, funnel = filter_questions(tiny_lm, [q], clean_names=True)
    assert kept == []
    assert {n: k for n, k, _ in funnel.steps}["answer_in_prompt"] == 1
    assert calls == []
