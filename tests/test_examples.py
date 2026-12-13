import dataclasses
import random

import pytest

from neuralese.thoughts.examples import Prefixes, _shares_with, build_prefixes, category_examples, first_word
from neuralese.thoughts.questions import Question


def make(uid, *, category="books", fact=None, fact_id=None, answer=None, split="train"):
    """A question whose prompts, fact and answer are unique to its uid unless told otherwise, so a line says whose it is."""
    answer = f"Ans{uid}" if answer is None else answer
    return Question(
        uid=uid,
        category=category,
        relation="novel-author",
        prompt=f"P{uid}",
        step1_prompt=f"S1-{uid}",
        step2_prompt=f"S2-{uid}",
        phrase=f"phrase{uid}",
        fact=f"Fact{uid}" if fact is None else fact,
        fact_id=f"Q{uid}" if fact_id is None else fact_id,
        answer=answer,
        answer_aliases=(answer,),
        split=split,
        detector_holdout=False,
    )


def uids_of(examples):
    return {category: [e.uid for e in chosen] for category, chosen in examples.items()}


def test_first_word():
    assert first_word("The Hague") == "the"
    assert first_word("  Washington,  D.C. ") == "washington,"
    assert first_word("Paris") == "paris"
    assert first_word("") == ""
    assert first_word("   \t ") == ""


def test_examples_come_only_from_train():
    pool = [make(1), make(2), make(3), make(4, split="development"), make(5, split="test")]
    assert uids_of(category_examples(pool, shots=3)) == {"books": [1, 2, 3]}
    # a development or test question never fills a place: with two train questions three shots cannot be filled
    assert category_examples([make(1), make(2), make(4, split="development"), make(5, split="test")], shots=3) == {}
    # and a category with no train question at all is not in the result
    assert uids_of(category_examples([make(1), make(2), make(6, category="songs", split="development")], shots=2)) == {
        "books": [1, 2]
    }


def test_rarest_answers_are_taken_first():
    # "paris" starts the answers of uids 1, 5 and 6: development questions count towards how common a word is,
    # so uid 1 is passed over even though it has the lowest uid
    pool = [
        make(1, answer="Paris X"),
        make(2, answer="Rome"),
        make(3, answer="Oslo"),
        make(4, answer="Bern"),
        make(5, answer="Paris Y", split="development"),
        make(6, answer="Paris Z", split="development"),
    ]
    assert uids_of(category_examples(pool, shots=2)) == {"books": [2, 3]}
    # when the rare ones run out the common one follows, in the order the candidates were taken
    assert uids_of(category_examples(pool, shots=4)) == {"books": [2, 3, 4, 1]}
    # the rule looks at one category at a time: a common word elsewhere does not count
    other = [*pool, *(make(10 + i, category="songs", answer="Rome") for i in range(3))]
    assert uids_of(category_examples(other, shots=2))["books"] == [2, 3]


def test_rare_fact_first_words_are_preferred():
    # every answer starts with a word of its own, but "university" starts the facts of uids 1, 2, 3 and 6 (6 is a development
    # question: it counts too), so uids 4 and 5 are taken first although uid 1 has the lowest uid
    pool = [
        make(1, fact="University of A"),
        make(2, fact="University of B"),
        make(3, fact="University of C"),
        make(4, fact="Rarefact D"),
        make(5, fact="Another E"),
        make(6, fact="University of F", split="development"),
    ]
    assert uids_of(category_examples(pool, shots=2)) == {"books": [4, 5]}
    # the common ones follow when the rare ones run out (only one of them can be taken: they share a first word of fact)
    assert uids_of(category_examples(pool, shots=3)) == {"books": [4, 5, 1]}
    # the count is per category: "university" in another category does not make these facts common there
    other = [
        make(1, fact="University of A"),
        make(2, fact="Plain B"),
        *(make(10 + i, category="songs", fact="University X") for i in range(3)),
    ]
    assert uids_of(category_examples(other, shots=2))["books"] == [1, 2]
    # the two counts add: uid 1 scores 2 + 2, uid 2 scores 2 + 1, uid 3 scores 1 + 1, uid 4 scores 1 + 2
    both = [
        make(1, fact="Same A", answer="Red 1"),
        make(2, fact="Plain B", answer="Red 2"),
        make(3),
        make(4, fact="Same C"),
    ]
    assert uids_of(category_examples(both, shots=2)) == {"books": [3, 2]}


def test_rarity_ties_are_broken_by_uid():
    pool = [make(7), make(3), make(9), make(5)]
    assert uids_of(category_examples(pool, shots=3)) == {"books": [3, 5, 7]}


CONFLICTS = {
    # name: (fields of uid 1, fields of uid 2): uid 2 clashes with uid 1 on exactly that attribute
    "fact_id": ({"fact_id": "SAME"}, {"fact_id": "SAME"}),
    "answer": ({"answer": "Same ans"}, {"answer": "Same ans"}),
    "first_word_of_answer": ({"answer": "Same one"}, {"answer": "Same two"}),
    "first_word_of_fact": ({"fact": "Alpha One"}, {"fact": "Alpha Two"}),
}


@pytest.mark.parametrize("name", list(CONFLICTS))
def test_taken_examples_differ_in_fact_answer_and_first_words(name):
    first_fields, second_fields = CONFLICTS[name]
    clean = make(3)
    control = [make(1), make(2), clean]
    # the control has no conflict: the two lowest uids are taken (all answers equally rare)
    assert uids_of(category_examples(control, shots=2)) == {"books": [1, 2]}
    pool = [make(1, **first_fields), make(2, **second_fields), clean]
    got = uids_of(category_examples(pool, shots=2))["books"]
    # uids 1 and 2 clash on one attribute, so only one of them is taken, together with uid 3
    assert sorted(got) == [1, 3]
    # and with three shots the clash leaves too few
    assert category_examples(pool, shots=3) == {}


def test_every_attribute_is_different_between_all_taken_examples():
    pool = [
        make(1, fact="Alpha A", fact_id="F1", answer="Aaa x"),
        make(2, fact="Beta B", fact_id="F1", answer="Bbb y"),  # same fact_id as 1
        make(3, fact="Gamma C", fact_id="F3", answer="Aaa x"),  # same answer as 1
        make(4, fact="Delta D", fact_id="F4", answer="Aaa z"),  # same first word of answer as 1 and 3
        make(5, fact="Alpha E", fact_id="F5", answer="Eee w"),  # same first word of fact as 1
        make(6, fact="Zeta F", fact_id="F6", answer="Fff v"),
        make(7, fact="Eta G", fact_id="F7", answer="Ggg u"),
    ]
    chosen = category_examples(pool, shots=5)["books"]
    # sort keys (answer first word count + fact first word count): uid 2, 6, 7 -> 2; uid 5 -> 3 ("alpha" starts two facts);
    # uid 3, 4 -> 4 ("aaa" starts three answers); uid 1 -> 5. Taken in that order: 2, 6, 7, 5, then 3 (clean);
    # 1 would share its fact_id with 2 (and a first word of fact with 5)
    assert [e.uid for e in chosen] == [2, 6, 7, 5, 3]
    # 4 shares its first word of answer with 3, so a sixth example cannot be found
    assert category_examples(pool, shots=6) == {}
    for field in (
        lambda e: e.fact_id,
        lambda e: e.answer,
        lambda e: first_word(e.answer),
        lambda e: first_word(e.fact),
    ):
        values = [field(e) for e in chosen]
        assert len(set(values)) == len(values)


def test_category_with_too_few_candidates_is_absent():
    pool = [
        *(make(i) for i in (1, 2, 3)),  # books: three that can be told apart
        make(10, category="songs"),  # songs: two train questions ...
        make(11, category="songs"),
        *(make(12 + i, category="songs", split="development") for i in range(4)),  # ... and plenty of others
        *(make(20 + i, category="films", fact_id="SAME") for i in range(3)),  # films: three, but one middle fact
        make(30, category="places", split="test"),  # places: no train question
    ]
    assert uids_of(category_examples(pool, shots=3)) == {"books": [1, 2, 3]}
    assert set(uids_of(category_examples(pool, shots=1))) == {"books", "songs", "films"}


def test_same_prefixes_for_every_question_of_a_category():
    pool = [
        *(make(i) for i in (1, 2, 3)),
        *(make(10 + i, category="songs") for i in (1, 2, 3)),
        make(40, split="development"),
        make(41, split="development"),
        make(50, category="films", split="development"),  # a category with no example
    ]
    questions = [
        make(40, split="development"),
        make(41, split="development"),
        make(42, category="songs", split="development"),
        make(50, category="films", split="development"),
    ]
    got = build_prefixes(questions, pool, shots=3)
    assert set(got) == {40, 41, 42}
    assert got[40] == got[41] and got[40] != got[42]
    assert got[40].example_uids == (1, 2, 3) and got[42].example_uids == (11, 12, 13)
    assert isinstance(got[40], Prefixes) and isinstance(got[40].example_uids, tuple)
    # one line per example, in the order the examples were taken, the same examples in all three prefixes
    assert got[40].two_step == "P1 Ans1.\nP2 Ans2.\nP3 Ans3.\n"
    assert got[40].step1 == "S1-1 Fact1.\nS1-2 Fact2.\nS1-3 Fact3.\n"
    assert got[40].step2 == "S2-1 Ans1.\nS2-2 Ans2.\nS2-3 Ans3.\n"
    assert got[42].two_step == "P11 Ans11.\nP12 Ans12.\nP13 Ans13.\n"


def test_prefix_lines_follow_the_order_examples_were_taken():
    pool = [make(1, answer="Common a"), make(2, answer="Rare b"), make(3, answer="Common c"), make(4, answer="Other d")]
    got = build_prefixes([make(9, split="development")], pool, shots=3)[9]
    assert got.example_uids == (2, 4, 1)  # "common" starts two answers
    assert got.two_step == "P2 Rare b.\nP4 Other d.\nP1 Common a.\n"
    assert got.step2 == "S2-2 Rare b.\nS2-4 Other d.\nS2-1 Common a.\n"


def test_question_sharing_anything_with_an_example_gets_no_entry():
    pool = [make(1), make(2), make(3)]  # the examples taken for shots=3
    questions = {
        "uid": make(2),
        "fact_id": make(21, fact_id="Q3"),
        "answer": make(22, answer="Ans1"),
        "first word of the answer": make(23, answer="Ans1 extra"),
        "first word of the fact": make(24, fact="Fact2 other"),
        "nothing": make(25),
    }
    got = build_prefixes(list(questions.values()), pool, shots=3)
    assert set(got) == {25}
    for name, q in questions.items():
        assert (q.uid in got) == (name == "nothing"), name


def test_each_example_is_checked_not_only_the_first():
    # the clashing example is the last one taken
    pool = [make(1), make(2), make(3)]
    assert build_prefixes([make(30, fact_id="Q3")], pool, shots=3) == {}
    assert set(build_prefixes([make(30, fact_id="Q3")], pool, shots=2)) == {30}  # only 1 and 2 are taken then


def test_trailing_period_is_not_doubled():
    pool = [make(1, answer="Washington, D.C.", fact="St. Louis."), make(2)]
    got = build_prefixes([make(9, split="development")], pool, shots=2)[9]
    assert got.two_step.splitlines(keepends=True)[0] == "P1 Washington, D.C.\n"
    assert got.step2.splitlines(keepends=True)[0] == "S2-1 Washington, D.C.\n"
    assert got.step1.splitlines(keepends=True)[0] == "S1-1 St. Louis.\n"
    assert got.two_step.splitlines(keepends=True)[1] == "P2 Ans2.\n"


def test_result_does_not_depend_on_pool_order():
    words = ["red", "blue", "green", "cyan", "pink"]
    rng = random.Random(1)
    pool = [
        make(
            i,
            category=("books", "songs")[i % 2],
            answer=f"{rng.choice(words)} {i}",
            fact=f"{rng.choice(words)} fact {i}",
            fact_id=f"Q{i % 7}",
        )
        for i in range(40)
    ]
    questions = [make(100 + i, category=("books", "songs")[i % 2], split="development") for i in range(6)]
    expected_examples = category_examples(pool, shots=3)
    expected = build_prefixes(questions, pool, shots=3)
    assert expected_examples and expected
    for round_ in range(5):
        shuffled = list(pool)
        random.Random(round_).shuffle(shuffled)
        assert category_examples(shuffled, shots=3) == expected_examples
        assert build_prefixes(questions, shuffled, shots=3) == expected
        again = list(questions)
        random.Random(round_ + 50).shuffle(again)
        assert build_prefixes(again, shuffled, shots=3) == expected


def test_shots_below_one_is_an_error():
    for shots in (0, -1):
        with pytest.raises(ValueError, match=f"^shots must be at least 1, got {shots}$"):
            category_examples([make(1)], shots=shots)
        with pytest.raises(ValueError, match=f"^shots must be at least 1, got {shots}$"):
            build_prefixes([make(0)], [make(1)], shots=shots)
        with pytest.raises(ValueError, match="shots must be at least 1"):
            build_prefixes([], [], shots=shots)


def test_no_questions_gives_an_empty_dict():
    assert build_prefixes([], [make(1)]) == {}
    assert category_examples([]) == {}


def with_aliases(q, *aliases):
    return dataclasses.replace(q, answer_aliases=(q.answer, *aliases))


def test_question_whose_alias_starts_like_an_example_answer_gets_no_entry():
    pool = [make(1, answer="Republic of Ireland"), make(2), make(3)]
    plain = make(8, answer="Congo")
    by_alias = with_aliases(make(9, answer="Congo"), "Republic of the Congo")
    entries = build_prefixes([plain, by_alias], pool, shots=3)
    assert list(entries) == [8]  # same first word as the example answer "Republic of Ireland" through an alias only
    assert entries[8].example_uids == (1, 2, 3)


def test_question_whose_fact_name_starts_like_an_example_fact_gets_no_entry():
    # the last word of the fact "Charlotte Smith" is a name of it, and starts like the example's fact "Smith Jones"
    pool = [make(1, fact="Smith Jones"), make(2), make(3)]
    plain = make(8, fact="Charlotte Brown")
    by_last_word = make(9, fact="Charlotte Smith")
    assert list(build_prefixes([plain, by_last_word], pool, shots=3)) == [8]


def test_a_question_that_shares_a_first_word_through_an_alias_is_not_taken_as_an_example():
    # uid 2 comes after uid 1, whose answer starts "Zed", and has an alias that starts "Zed": it is passed over
    second = with_aliases(make(2, answer="Ans2"), "Zed Alias")
    pool = [make(1, answer="Zed Land"), second, make(3), make(4)]
    assert [e.uid for e in category_examples(pool, shots=3)["books"]] == [1, 3, 4]
    # a name that clean_names_of drops (here a single generic word) is not compared
    generic = with_aliases(make(2, answer="Ans2"), "City")
    assert [e.uid for e in category_examples([make(1, answer="City Hall"), generic, make(3)], shots=3)["books"]] == [
        1,
        2,
        3,
    ]


def test_example_whose_answer_contains_the_question_answer_is_not_used():
    q = make(1, answer="Athens")
    e = make(2, answer="Classical Athens")
    assert _shares_with(q, e) is True


def test_example_whose_step1_prompt_names_the_question_fact_is_not_used():
    q = make(1, fact="Barack Obama")
    e = dataclasses.replace(make(2), step1_prompt="The spouse of Barack Obama is called")
    assert _shares_with(q, e) is True


def test_unrelated_example_is_still_used():
    assert _shares_with(make(1, answer="Athens", fact="Barack Obama"), make(2)) is False


def test_example_sharing_only_the_fact_last_word_is_still_used():
    q = make(1, fact="Mojang Studios")
    e = make(2, fact="Cyberframe Studios")
    assert _shares_with(q, e) is False


def test_question_with_a_uri_is_never_an_example():
    uri = "http://www.wikidata.org/.well-known/genid/abc"
    blank_node = dataclasses.replace(make(0), answer=uri, answer_aliases=(uri,))
    pool = [blank_node, make(1), make(2), make(3)]
    assert uids_of(category_examples(pool, shots=2)) == {"books": [1, 2]}
    in_prompt = dataclasses.replace(make(0), step2_prompt="see http://x.example/y")
    assert uids_of(category_examples([in_prompt, make(1), make(2), make(3)], shots=2)) == {"books": [1, 2]}


def test_category_examples_key_order_does_not_depend_on_pool_order():
    pool = [make(10 * i + j, category=name) for i, name in enumerate(["zoo", "books", "art"]) for j in range(1, 4)]
    forward = list(category_examples(pool))
    assert forward == list(category_examples(list(reversed(pool)))) and forward == sorted(forward)
    assert forward == ["art", "books", "zoo"]


def test_shares_with_reads_every_example_text_and_the_clean_aliases():
    q = dataclasses.replace(make(1, answer="Zorbland", fact="Quibble Hall"), answer_aliases=("Zorbland", "Zephyr Isle"))
    base = make(2)  # shares nothing with q: its own uid, fact id, answer, fact and prompts
    assert _shares_with(q, base) is False  # the control: no shared text, and none of the first-word rules fires

    def only_through_text(e):
        # every rule that does not read the texts is False for this example, so the text alone decides
        assert e.uid != q.uid and e.fact_id != q.fact_id and e.answer != q.answer
        assert first_word(e.answer) != first_word(q.answer) and first_word(e.fact) != first_word(q.fact)
        assert all(first_word(e.answer) != first_word(alias) for alias in q.answer_aliases)
        assert first_word(e.fact) not in {first_word(name) for name in ("Quibble Hall", "Hall")}
        return _shares_with(q, e)

    in_prompt = dataclasses.replace(base, prompt="P2 about Zorbland here")  # (a) the answer, in the prompt only
    in_step2 = dataclasses.replace(base, step2_prompt="S2-2 Zorbland")  # (b) the answer, in the second-step prompt only
    in_fact = dataclasses.replace(
        base, fact="Old Quibble Hall"
    )  # (c) the fact as a whole word of the example's fact only
    in_step1 = dataclasses.replace(
        base, step1_prompt="S1-2 on Zephyr Isle"
    )  # (d) a clean alias, in the first-step prompt only
    assert "Zephyr Isle" not in (q.answer, q.fact) and "Zephyr Isle" in q.answer_aliases
    for shared in (in_prompt, in_step2, in_fact, in_step1):
        assert only_through_text(shared) is True
    # the same examples with the shared text taken out share nothing
    assert only_through_text(dataclasses.replace(in_prompt, prompt="P2")) is False
    assert only_through_text(dataclasses.replace(in_step2, step2_prompt="S2-2")) is False
    assert only_through_text(dataclasses.replace(in_fact, fact="Old Hall")) is False
    assert only_through_text(dataclasses.replace(in_step1, step1_prompt="S1-2")) is False


@pytest.mark.parametrize("field", ["prompt", "step1_prompt", "fact", "alias"])
def test_a_uri_in_any_field_keeps_a_question_out_of_the_examples(field):
    uri = "http://www.wikidata.org/.well-known/genid/abc"
    clean = make(1)
    assert "://" not in "".join(
        (clean.prompt, clean.step1_prompt, clean.step2_prompt, clean.answer, clean.fact, *clean.answer_aliases)
    )
    if field == "alias":
        tainted = dataclasses.replace(clean, answer_aliases=(clean.answer, uri))
    else:
        tainted = dataclasses.replace(clean, **{field: getattr(clean, field) + " " + uri})
    pool = [make(2), make(3)]
    # the control: with no URI the lowest uid is taken first, and the category has just enough candidates
    assert uids_of(category_examples([clean, *pool], shots=2)) == {"books": [1, 2]}
    # with the URI in one field the question is passed over, and the two others still fill the category
    assert uids_of(category_examples([tainted, *pool], shots=2)) == {"books": [2, 3]}
    assert tainted.uid not in {e.uid for e in category_examples([tainted, *pool], shots=2)["books"]}


def test_an_answer_that_starts_with_a_common_word_still_shares_by_its_first_word():
    # "The Hague" is not a clean name, and its clean alias starts with another word, so only the answer's own first word matches
    q = dataclasses.replace(make(1, answer="The Hague", fact="Quibble Hall"), answer_aliases=("The Hague", "Den Haag"))
    e = make(2, answer="The Bronx")
    assert first_word(q.fact) != first_word(e.fact)
    assert _shares_with(q, e) is True
    assert _shares_with(q, dataclasses.replace(e, answer="Bronx")) is False  # the control: no shared first word


def test_a_fact_that_starts_with_a_common_word_still_shares_by_its_first_word():
    # "The Beatles" is not a clean name, and its last word starts differently, so only the fact's own first word matches
    q = make(1, answer="Zorbland", fact="The Beatles")
    e = make(2, fact="The Who")
    assert first_word(q.answer) != first_word(e.answer)
    assert _shares_with(q, e) is True
    assert _shares_with(q, dataclasses.replace(e, fact="Who Band")) is False  # the control: no shared first word
