import random

import pytest

from neuralese.thoughts.examples import Prefixes, build_prefixes
from neuralese.thoughts.questions import Question


def make(uid, *, category="books", fact_id=None, answer=None, split="train"):
    """A question whose three prompts, fact and answer are unique to its uid, so a line says whose it is."""
    return Question(
        uid=uid,
        category=category,
        relation="novel-author",
        prompt=f"P{uid}",
        step1_prompt=f"S1-{uid}",
        step2_prompt=f"S2-{uid}",
        phrase=f"phrase{uid}",
        fact=f"Fact{uid}",
        fact_id=f"Q{uid}" if fact_id is None else fact_id,
        answer=f"Ans{uid}" if answer is None else answer,
        answer_aliases=(f"Ans{uid}" if answer is None else answer,),
        split=split,
        detector_holdout=False,
    )


def by_uid(questions):
    return {q.uid: q for q in questions}


def test_prefix_lines_have_the_three_forms():
    asked = make(0)
    pool = [make(1), make(2)]
    got = build_prefixes([asked], pool, shots=2, seed=0)[0]
    assert sorted(got.example_uids) == [1, 2]
    lines = {1: ("P1 Ans1.\n", "S1-1 Fact1.\n", "S2-1 Ans1.\n"), 2: ("P2 Ans2.\n", "S1-2 Fact2.\n", "S2-2 Ans2.\n")}
    assert got.two_step == "".join(lines[uid][0] for uid in got.example_uids)
    assert got.step1 == "".join(lines[uid][1] for uid in got.example_uids)
    assert got.step2 == "".join(lines[uid][2] for uid in got.example_uids)
    assert isinstance(got, Prefixes) and isinstance(got.example_uids, tuple)


def test_examples_come_only_from_train():
    asked = make(0)
    pool = [make(1), make(2), make(3, split="development"), make(4, split="test")]
    for seed in range(10):
        assert sorted(build_prefixes([asked], pool, shots=2, seed=seed)[0].example_uids) == [1, 2]
    # with only one train candidate left, two shots cannot be filled
    assert build_prefixes([asked], [make(1), make(3, split="development")], shots=2) == {}


def test_examples_come_only_from_the_questions_category():
    asked = make(0)
    pool = [make(1), make(2), make(3, category="songs")]
    assert sorted(build_prefixes([asked], pool, shots=2)[0].example_uids) == [1, 2]
    assert build_prefixes([asked], pool, shots=3) == {}


def test_examples_never_share_the_questions_fact_or_answer():
    asked = make(0, fact_id="QA", answer="Same")
    pool = [
        make(0, fact_id="QB"),  # the question itself, in the pool under its own uid
        make(1, fact_id="QA"),  # same middle fact
        make(2, answer="Same"),  # same answer
        make(3),
        make(4),
    ]
    for seed in range(10):
        assert sorted(build_prefixes([asked], pool, shots=2, seed=seed)[0].example_uids) == [3, 4]
    assert build_prefixes([asked], pool, shots=3) == {}


def test_examples_have_pairwise_different_facts():
    asked = make(0)
    # five candidates, two middle facts: only two examples can be told apart
    pool = [make(1, fact_id="QX"), make(2, fact_id="QX"), make(3, fact_id="QX"), make(4, fact_id="QY"), make(5, fact_id="QY")]
    pool_by_uid = by_uid(pool)
    for seed in range(20):
        got = build_prefixes([asked], pool, shots=2, seed=seed)[0]
        assert len({pool_by_uid[uid].fact_id for uid in got.example_uids}) == 2
    assert build_prefixes([asked], pool, shots=3) == {}


def test_same_examples_in_all_three_prefixes():
    asked = make(0)
    pool = [make(i) for i in range(1, 9)]
    got = build_prefixes([asked], pool, shots=3, seed=4)[0]
    assert len(got.example_uids) == 3
    assert got.two_step == "".join(f"P{uid} Ans{uid}.\n" for uid in got.example_uids)
    assert got.step1 == "".join(f"S1-{uid} Fact{uid}.\n" for uid in got.example_uids)
    assert got.step2 == "".join(f"S2-{uid} Ans{uid}.\n" for uid in got.example_uids)
    for prefix in (got.two_step, got.step1, got.step2):
        assert prefix.count("\n") == 3 and prefix.endswith(".\n")


def test_too_few_examples_gives_no_entry():
    questions = [make(0), make(1), make(2)]
    # each question has two eligible others: three shots fill for none, two for all
    assert build_prefixes(questions, questions, shots=3) == {}
    assert set(build_prefixes(questions, questions, shots=2)) == {0, 1, 2}
    # a question the pool cannot serve is left out, the rest keep their entry
    lonely = make(9, category="songs")
    assert set(build_prefixes([*questions, lonely], [*questions, lonely], shots=2)) == {0, 1, 2}


def test_deterministic_and_order_independent():
    questions = [make(i, category="books" if i % 2 else "songs") for i in range(30)]
    pool = list(questions)
    expected = build_prefixes(questions, pool, shots=3, seed=5)
    assert expected and build_prefixes(questions, pool, shots=3, seed=5) == expected
    for round_ in range(3):
        shuffled_questions, shuffled_pool = list(questions), list(pool)
        random.Random(round_).shuffle(shuffled_questions)
        random.Random(round_ + 100).shuffle(shuffled_pool)
        assert build_prefixes(shuffled_questions, shuffled_pool, shots=3, seed=5) == expected


def test_the_choice_depends_on_the_questions_own_uid_not_on_the_others_asked():
    pool = [make(i) for i in range(1, 11)]
    alone = build_prefixes([make(0)], pool, shots=3, seed=2)[0]
    among_others = build_prefixes([make(0), make(50), make(51)], pool, shots=3, seed=2)[0]
    assert alone == among_others


def test_different_seed_can_change_the_choice():
    questions = [make(0), make(100), make(200)]
    pool = [make(i) for i in range(1, 11)]
    first = build_prefixes(questions, pool, shots=3, seed=0)
    second = build_prefixes(questions, pool, shots=3, seed=1)
    assert set(first) == set(second) == {0, 100, 200}
    assert any(first[uid] != second[uid] for uid in first)


def test_shots_below_one_is_an_error():
    for shots in (0, -1):
        with pytest.raises(ValueError):
            build_prefixes([make(0)], [make(1)], shots=shots)


def test_no_questions_gives_an_empty_dict():
    assert build_prefixes([], [make(1)]) == {}
