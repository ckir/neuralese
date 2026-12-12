import csv
import random
from collections import Counter
from dataclasses import replace

import pytest

from neuralese import fetch, pins
from neuralese.provenance import sha256_file
from neuralese.scoring.splits import split_of
from neuralese.thoughts.questions import (
    DETECTOR_HOLDOUT_RELATIONS,
    Question,
    fact_names,
    load_questions,
    _aliases,
    make_pairs,
    sample,
)

TEST_UIDS = {4, 7}  # rows of the sample file whose middle fact falls in the test split
ALL_UIDS = set(range(8))


def by_uid(questions):
    return {q.uid: q for q in questions}


def rewrite(source, target, edit):
    """Copy the sample file to `target`, letting `edit(row)` change each row."""
    with open(source, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = [edit(dict(row)) for row in reader]
        fields = reader.fieldnames
    with open(target, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return target


def make_question(uid, *, fact_id="Q1", answer="A", category="c", split="train") -> Question:
    return Question(
        uid=uid,
        category=category,
        relation="r",
        prompt="p",
        step1_prompt="p1",
        step2_prompt="p2",
        phrase="p",
        fact="f",
        fact_id=fact_id,
        answer=answer,
        answer_aliases=(answer,),
        split=split,
        detector_holdout=False,
    )


def test_loads_fields(sample_csv):
    q = by_uid(load_questions(sample_csv))[0]
    assert q.uid == 0
    assert q.fact == "George Orwell"
    assert q.fact_id == "Q3335"
    assert q.answer == "Motihari"
    assert q.phrase == "the author of the novel Nineteen Eighty-Four"
    assert q.category == "novel-author-birthcity"
    assert q.relation == "novel-author"
    assert q.prompt == "The author of the novel Nineteen Eighty-Four was born in the city of"
    assert q.step1_prompt == "The author of the novel Nineteen Eighty-Four is"
    assert q.step2_prompt == "George Orwell was born in the city of"
    assert q.split == split_of("Q3335", seed=0)


def test_default_load_has_no_test_questions(sample_csv):
    questions = load_questions(sample_csv)
    assert all(q.split != "test" for q in questions)
    # the file does hold test rows, so this fails if one leaks through
    assert {q.uid for q in questions} == ALL_UIDS - TEST_UIDS


def test_allow_test_returns_only_test(sample_csv):
    questions = load_questions(sample_csv, allow_test=True)
    assert {q.uid for q in questions} == TEST_UIDS
    assert all(q.split == "test" for q in questions)


def test_same_fact_same_split(sample_csv):
    questions = load_questions(sample_csv) + load_questions(sample_csv, allow_test=True)
    by_fact = {}
    for q in questions:
        by_fact.setdefault(q.fact_id, []).append(q)
    shared = [group for group in by_fact.values() if len({q.category for q in group}) > 1]
    assert shared, "the sample file must hold a middle fact in two categories"
    for group in shared:
        assert len({q.split for q in group}) == 1


def test_fact_names():
    assert fact_names(replace(make_question(0), fact="George Orwell")) == ("George Orwell", "Orwell")
    assert fact_names(replace(make_question(0), fact="Plato")) == ("Plato",)


def test_aliases_include_answer_and_are_flat(sample_csv):
    questions = by_uid(load_questions(sample_csv))
    for q in questions.values():
        assert q.answer in q.answer_aliases
        assert all(isinstance(alias, str) for alias in q.answer_aliases)
        assert len(set(q.answer_aliases)) == len(q.answer_aliases)
    assert questions[0].answer_aliases == ("Motihari", "Motihari, Bihar")  # answer already listed once
    assert questions[1].answer_aliases == ("Cambridge", "Cambridge, England")  # answer added
    assert questions[3].answer_aliases == ("Athens", "Athina", "City of Athens", "Athens, Greece")  # flattened


def test_bad_alias_literal_names_uid(sample_csv, tmp_path):
    def edit(row):
        if row["uid"] == "3":
            row["e3.aliases"] = "(('Athina',"
        return row

    path = rewrite(sample_csv, tmp_path / "bad.csv", edit)
    with pytest.raises(ValueError, match="uid 3"):
        load_questions(path)


@pytest.mark.parametrize(
    "column", ["r2(r1(e1)).prompt", "r2(r1(e1)).subject", "e2.value", "e3.value"]
)
def test_empty_required_field_names_uid(sample_csv, tmp_path, column):
    def edit(row):
        if row["uid"] == "2":
            row[column] = ""
        return row

    path = rewrite(sample_csv, tmp_path / "empty.csv", edit)
    with pytest.raises(ValueError, match="uid 2"):
        load_questions(path)


def test_pairs_share_category_and_split_and_differ(sample_csv):
    pairs = make_pairs(load_questions(sample_csv))
    assert len(pairs) == 3  # the three (category, split) groups that hold two usable rows
    for first, second in pairs:
        assert first.category == second.category
        assert first.split == second.split
        assert first.fact_id != second.fact_id
        assert first.answer != second.answer


def test_pairs_use_each_question_once(sample_csv):
    pairs = make_pairs(load_questions(sample_csv))
    used = Counter(q.uid for pair in pairs for q in pair)
    assert used and max(used.values()) == 1


def test_pairs_are_seeded(sample_csv):
    questions = load_questions(sample_csv)
    assert make_pairs(questions, seed=3) == make_pairs(questions, seed=3)


def test_pairing_scans_past_a_clash():
    a = make_question(1, fact_id="Q1", answer="X")
    a2 = make_question(2, fact_id="Q1", answer="Y")  # same fact as a
    b = make_question(3, fact_id="Q2", answer="Z")
    order = sorted([a, a2, b], key=lambda q: q.uid)
    random.Random(5).shuffle(order)
    assert order == [a, a2, b]  # seed 5 gives the order this test is about
    assert make_pairs([a, a2, b], seed=5) == [(a, b)]


def test_pairing_clash_on_answer_alone():
    a = make_question(1, fact_id="Q1", answer="X")
    a2 = make_question(2, fact_id="Q2", answer="X")  # different fact, same answer
    b = make_question(3, fact_id="Q3", answer="Z")
    assert make_pairs([a, a2, b], seed=5) == [(a, b)]


def test_pairing_does_not_cross_groups():
    a = make_question(1, fact_id="Q1", category="c1")
    b = make_question(2, fact_id="Q2", answer="B", category="c2")
    c = make_question(3, fact_id="Q3", answer="C", split="test")
    assert make_pairs([a, b, c]) == []


def test_holdout_flag_follows_the_fixed_list(sample_csv):
    assert DETECTOR_HOLDOUT_RELATIONS == frozenset({"person-spouse", "song-singer", "univ-hqcity"})
    questions = by_uid(load_questions(sample_csv))
    assert questions[5].relation == "person-spouse" and questions[5].detector_holdout is True
    assert questions[0].relation == "novel-author" and questions[0].detector_holdout is False
    for q in questions.values():
        assert q.detector_holdout == (q.relation in DETECTOR_HOLDOUT_RELATIONS)


def test_split_sizes_on_real_file_if_cached():
    path = fetch.cache_dir() / "TwoHopFact.csv"
    if not path.is_file() or sha256_file(path) != pins.TWOHOP_SHA256:
        pytest.skip("the pinned TwoHopFact.csv is not in the cache")
    counts = Counter(q.split for q in load_questions(path))
    assert counts == {"train": 26784, "development": 9518}
    assert len(load_questions(path, allow_test=True)) == 9293


def test_sample_is_seeded_and_model_independent(sample_csv):
    questions = load_questions(sample_csv)
    first = sample(questions, 3, seed=1)
    assert first == sample(questions, 3, seed=1)
    assert len(first) == 3
    assert sample(questions, 3, seed=1) == sample(list(reversed(questions)), 3, seed=1)
    everything = sample(questions, 1000, seed=1)
    assert sorted(q.uid for q in everything) == sorted(q.uid for q in questions)


def test_blank_aliases_are_dropped():
    assert _aliases("['', '  ', 'Paris']", "France", "1") == ("France", "Paris")


def test_aliases_are_stripped():
    assert _aliases("['France', ' France ']", "France", "1") == ("France",)
    assert _aliases("[' Paris ', '  ']", "France", "1") == ("France", "Paris")


def _spread(count, *, categories=("c1", "c2"), splits=("train", "development")):
    """Questions with their own fact and answer, spread over every (category, split) group in turn."""
    groups = [(c, s) for c in categories for s in splits]
    return [
        make_question(uid, fact_id=f"Q{uid}", answer=f"A{uid}", category=groups[uid % len(groups)][0], split=groups[uid % len(groups)][1])
        for uid in range(count)
    ]


def test_sample_order_depends_on_the_seed_and_is_not_uid_order():
    questions = _spread(20)
    in_uid_order = sorted(questions, key=lambda q: q.uid)
    first = sample(questions, len(questions), seed=0)
    second = sample(questions, len(questions), seed=1)
    assert len(first) == len(second) == 20
    assert first != second
    assert first != in_uid_order and second != in_uid_order


def test_make_pairs_does_not_depend_on_input_order():
    questions = _spread(24)
    expected = make_pairs(questions)
    assert expected
    assert len({(a.category, a.split) for a, _ in expected}) > 1
    assert len(expected) > len({(a.category, a.split) for a, _ in expected})  # several pairs per group
    shuffled = list(questions)
    random.Random(7).shuffle(shuffled)
    assert shuffled != questions
    assert make_pairs(list(reversed(questions))) == expected
    assert make_pairs(shuffled) == expected


def test_fact_names_adds_the_last_word_of_a_long_name():
    assert fact_names(replace(make_question(0), fact="University of Southern California")) == (
        "University of Southern California",
        "California",
    )
    assert fact_names(replace(make_question(0), fact="Plato")) == ("Plato",)


def test_an_alias_entry_that_is_not_a_string_is_refused(sample_csv, tmp_path):
    def edit(row):
        if row["uid"] == "3":
            row["e3.aliases"] = "['Athina', 42]"
        return row

    path = rewrite(sample_csv, tmp_path / "number.csv", edit)
    with pytest.raises(ValueError, match="uid 3.*neither a string nor a sequence"):
        load_questions(path)


def test_a_uid_that_is_not_an_integer_is_refused(sample_csv, tmp_path):
    def edit(row):
        if row["uid"] == "2":
            row["uid"] = "x7"
        return row

    path = rewrite(sample_csv, tmp_path / "uid.csv", edit)
    with pytest.raises(ValueError, match="is not an integer"):
        load_questions(path)


def test_make_pairs_pairs_each_question_with_the_earliest_later_partner():
    uids = list(range(7))  # one (category, split) group
    order = sorted(uids)
    random.Random(0).shuffle(order)  # the order the docstring promises: by uid, then shuffled with the seed
    # the second question of that order shares its answer with the first, so the first must skip it
    answers = {uid: f"A{uid}" for uid in uids}
    answers[order[1]] = answers[order[0]]
    questions = [make_question(uid, fact_id=f"Q{uid}", answer=answers[uid]) for uid in uids]
    pairs = [[a.uid, b.uid] for a, b in make_pairs(questions, seed=0)]
    assert pairs == [[order[0], order[2]], [order[1], order[3]], [order[4], order[5]]]  # the last one is left over
