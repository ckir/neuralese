import csv
import os
import random
import re
import subprocess
import sys
from collections import Counter
from dataclasses import replace

import pytest

from neuralese import fetch, pins
from neuralese.provenance import sha256_file
from neuralese.scoring.splits import split_of
from neuralese.thoughts.questions import (
    DETECTOR_HOLDOUT_RELATIONS,
    Question,
    _aliases,
    fact_names,
    load_questions,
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


@pytest.mark.parametrize("column", ["r2(r1(e1)).prompt", "r2(r1(e1)).subject", "e2.value", "e3.value"])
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
        make_question(
            uid,
            fact_id=f"Q{uid}",
            answer=f"A{uid}",
            category=groups[uid % len(groups)][0],
            split=groups[uid % len(groups)][1],
        )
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
    with pytest.raises(ValueError, match=r"uid 3.*neither a string nor a sequence"):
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


REQUIRED_COLUMNS = [
    "e2.wikidata_qid",
    "r1.category",
    "category",
    "r2(r1(e1)).prompt",
    "r1(e1).prompt",
    "r2(e2).prompt",
    "r2(r1(e1)).subject",
    "e2.value",
    "e3.value",
]


@pytest.mark.parametrize("column", REQUIRED_COLUMNS)
def test_every_required_column_names_the_uid_when_empty(sample_csv, tmp_path, column):
    def edit(row):
        if row["uid"] == "2":
            row[column] = " "
        return row

    path = rewrite(sample_csv, tmp_path / "empty.csv", edit)
    with pytest.raises(ValueError, match=re.escape(f"uid 2: the column {column!r} is empty or missing")):
        load_questions(path)


def test_a_line_break_inside_a_quoted_field_is_kept_as_written(sample_csv, tmp_path):
    # the csv module's rule: a file opened with newline='' hands an embedded \r\n back as it was written
    def edit(row):
        if row["uid"] == "2":
            row["r2(r1(e1)).prompt"] = "first line\r\nsecond line"
        return row

    path = rewrite(sample_csv, tmp_path / "break.csv", edit)
    assert by_uid(load_questions(path))[2].prompt == "first line\r\nsecond line"


def test_the_file_is_read_as_utf_8_whatever_the_locale(sample_csv, tmp_path):
    def edit(row):
        if row["uid"] == "2":
            row["e3.value"] = "S\u00e3o Paulo"
            row["e3.aliases"] = "(('S\u00e3o Paulo',),)"
        return row

    path = rewrite(sample_csv, tmp_path / "accents.csv", edit)
    # a fresh interpreter whose locale encoding is ASCII and whose UTF-8 mode is off (this one may have it on)
    script = (
        "import sys\n"
        "from neuralese.thoughts.questions import load_questions\n"
        "q = {q.uid: q for q in load_questions(sys.argv[1])}[2]\n"
        "print(ascii(q.answer), ascii(q.answer_aliases))\n"
    )
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONUTF8", "PYTHONIOENCODING")}
    env.update(LC_ALL="C", LANG="C", PYTHONCOERCECLOCALE="0")
    done = subprocess.run(
        [sys.executable, "-X", "utf8=0", "-c", script, str(path)], env=env, capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == ascii("S\u00e3o Paulo") + " " + ascii(("S\u00e3o Paulo",))


def test_sample_default_seed_is_zero_and_zero_questions_is_allowed():
    questions = _spread(20)
    order = sorted(questions, key=lambda q: q.uid)  # the docstring: sorted by uid, shuffled with Random(seed)
    random.Random(0).shuffle(order)
    assert sample(questions, 5) == order[:5]
    assert sample(questions, 5) != sample(questions, 5, seed=1)
    assert sample(questions, 0) == []
    with pytest.raises(ValueError, match="must not be negative"):
        sample(questions, -1)
