import csv
import hashlib
from pathlib import Path

import pytest

from neuralese import fetch, pins
from neuralese.messages.corpus import (
    Corpus,
    CorpusLayoutError,
    Round,
    build_inventory,
    half_of,
    load_corpus,
    normalise,
    split_rounds,
)
from neuralese.messages.settings import Settings
from neuralese.provenance import sha256_file
from neuralese.scoring.splits import split_of
from tests.messages_corpus import COLUMNS, WORDS, tiny_settings, write_corpus

PAIRS = "click", "alt1", "alt2"


def read_rows(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_rows(path: Path, rows: list[dict], columns=COLUMNS) -> Path:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return path


def corpus_with(tmp_path: Path, change) -> Path:
    """Write the synthetic corpus, let `change(rows)` edit its rows in place, and rewrite it."""
    rows = read_rows(write_corpus(tmp_path / "corpus.csv", games_per_part=1))
    change(rows)
    return write_rows(tmp_path / "changed.csv", rows)


def test_layout_check_names_a_missing_column(tmp_path):
    path = write_corpus(tmp_path / "corpus.csv", games_per_part=1)
    path = write_rows(tmp_path / "missing.csv", read_rows(path), [c for c in COLUMNS if c != "msgTime"])
    with pytest.raises(CorpusLayoutError, match="msgTime"):
        load_corpus(path)


def test_layout_check_rejects_unknown_role_condition_status(tmp_path):
    def role(rows):
        rows[2]["role"] = "bystander"

    def condition(rows):
        rows[2]["condition"] = "near"

    def status(rows):
        rows[2]["alt1Status"] = "decoy"

    def repeated_status(rows):
        rows[2]["alt1Status"] = "target"  # the click is already the target

    for change, value in ((role, "bystander"), (condition, "near"), (status, "decoy"), (repeated_status, "target")):
        with pytest.raises(CorpusLayoutError) as caught:
            load_corpus(corpus_with(tmp_path, change))
        assert value in str(caught.value)
        assert "row 3" in str(caught.value)


def test_layout_check_rejects_out_of_range_colour(tmp_path):
    def hue(rows):
        rows[0]["clickColH"] = "360"

    with pytest.raises(CorpusLayoutError, match="clickColH") as caught:
        load_corpus(corpus_with(tmp_path, hue))
    assert "360" in str(caught.value) and "row 1" in str(caught.value)

    for column, value in (("alt1ColS", "101"), ("alt2ColL", "-1"), ("clickColS", "50.5"), ("clickColH", "x")):

        def change(rows, column=column, value=value):
            rows[0][column] = value

        with pytest.raises(CorpusLayoutError, match=column):
            load_corpus(corpus_with(tmp_path, change))


def test_layout_check_rejects_round_fields_that_differ_between_rows(tmp_path):
    def second_line_differs(rows):
        rows[6]["alt2ColH"] = "1"  # round 7 has two speaker rows (rows 7 and 8, 1-based)
        assert rows[6]["roundNum"] == rows[7]["roundNum"] == "7"

    with pytest.raises(CorpusLayoutError, match="alt2ColH") as caught:
        load_corpus(corpus_with(tmp_path, second_line_differs))
    assert "row" in str(caught.value)

    def outcome_differs(rows):
        rows[7]["outcome"] = "false"

    with pytest.raises(CorpusLayoutError, match="outcome"):
        load_corpus(corpus_with(tmp_path, outcome_differs))


def test_rounds_without_speaker_are_dropped_and_counted(tmp_path):
    path = write_corpus(tmp_path / "corpus.csv", games_per_part=2, rounds_per_game=30)
    games = {row["gameid"] for row in read_rows(path)}
    corpus = load_corpus(path)
    assert corpus.no_message == 3 * len(games)  # rounds 10, 20 and 30 are listener-only
    assert len(corpus.rounds) == 27 * len(games)
    assert all(round_.description for round_ in corpus.rounds)


def test_several_speaker_lines_join_in_msgTime_order(tmp_path):
    def reorder(rows):
        first, second = rows[6], rows[7]  # round 7: two speaker rows
        assert first["roundNum"] == second["roundNum"] == "7"
        first["contents"], first["msgTime"] = "second", "1459877207001.0"
        second["contents"], second["msgTime"] = "first", "1459877207000.0"

    corpus = load_corpus(corpus_with(tmp_path, reorder))
    game = read_rows(tmp_path / "changed.csv")[6]["gameid"]
    assert [r.description for r in corpus.rounds if r.game == game and r.number == 7] == ["first second"]


def test_listener_lines_do_not_enter_the_description(tmp_path):
    def add_listener(rows):
        listener = dict(rows[0], role="listener", contents="mumble", msgTime="1.0")
        rows.insert(0, listener)

    corpus = load_corpus(corpus_with(tmp_path, add_listener))
    first = corpus.rounds[0]
    assert first.description == WORDS[(first.colours[first.target][0] - 30) // 60]


def test_msgTime_must_be_finite(tmp_path):
    def bad(rows):
        rows[0]["msgTime"] = "nan"

    with pytest.raises(CorpusLayoutError, match="msgTime"):
        load_corpus(corpus_with(tmp_path, bad))


@pytest.mark.parametrize("value", ["1.5", "abc"])
def test_roundNum_must_be_an_integer(tmp_path, value):
    def bad(rows):
        rows[0]["roundNum"] = value

    # without the layout check, `int(row["roundNum"])` in load_corpus would raise a bare ValueError instead
    with pytest.raises(CorpusLayoutError, match="roundNum") as caught:
        load_corpus(corpus_with(tmp_path, bad))
    assert repr(value) in str(caught.value) and "row 1" in str(caught.value)


def test_outcome_must_be_a_known_value(tmp_path):
    def bad(rows):
        # change every row of round 1 so the "round fields differ between rows" check cannot be what rejects it
        same_round = [
            row for row in rows if (row["gameid"], row["roundNum"]) == (rows[0]["gameid"], rows[0]["roundNum"])
        ]
        assert same_round and same_round[0] is rows[0]
        for row in same_round:
            row["outcome"] = "maybe"

    with pytest.raises(CorpusLayoutError, match="outcome") as caught:
        load_corpus(corpus_with(tmp_path, bad))
    assert "'maybe'" in str(caught.value) and "row 1" in str(caught.value)


def test_normalise():
    assert normalise("  The DARKER-blue one!! ") == "the darker blue one"
    assert normalise("Mint green.") == "mint green"
    assert normalise("it's   teal") == "it's teal"


def column_colour(row: dict, prefix: str) -> tuple[int, int, int]:
    return int(row[f"{prefix}ColH"]), int(row[f"{prefix}ColS"]), int(row[f"{prefix}ColL"])


def test_target_and_clicked_index_into_colours(tmp_path):
    path = write_corpus(tmp_path / "corpus.csv", games_per_part=2)
    by_round = {}
    for row in read_rows(path):
        by_round.setdefault((row["gameid"], int(row["roundNum"])), row)
    corpus = load_corpus(path)
    assert corpus.rounds
    wrong = 0
    for round_ in corpus.rounds:
        row = by_round[(round_.game, round_.number)]
        target_prefix = next(p for p in PAIRS if row[f"{p}Status"] == "target")
        assert round_.colours[round_.target] == column_colour(row, target_prefix)
        assert round_.colours[round_.clicked] == column_colour(row, "click")
        assert round_.human_correct == (row["clickStatus"] == "target") == (round_.clicked == round_.target)
        assert round_.condition == row["condition"]
        assert len(set(round_.colours)) == 3
        wrong += not round_.human_correct
    assert wrong > 0


def test_colour_order_does_not_follow_corpus_slots(tmp_path):
    corpus = load_corpus(write_corpus(tmp_path / "corpus.csv", games_per_part=3))
    assert {r.target for r in corpus.rounds} == {0, 1, 2}
    assert {r.clicked for r in corpus.rounds} == {0, 1, 2}
    for round_ in corpus.rounds[:50]:
        order = sorted(
            range(3), key=lambda i: hashlib.sha256(f"round:{round_.game}:{round_.number}:{i}".encode()).hexdigest()
        )
        # colours holds (target, distr1, distr2) permuted by `order`: the target sits where 0 sits in it.
        assert round_.target == order.index(0)


def test_write_corpus_populates_every_part(tmp_path):
    rows = read_rows(write_corpus(tmp_path / "corpus.csv", games_per_part=3))
    games = sorted({row["gameid"] for row in rows})
    parts = {"A": [], "B": [], "development": [], "test": []}
    for game in games:
        split = split_of(game)
        parts[half_of(game) if split == "train" else split].append(game)
    assert {name: len(found) for name, found in parts.items()} == {"A": 3, "B": 3, "development": 3, "test": 3}
    assert len(rows[0]) == 36 and list(rows[0]) == list(COLUMNS)
    assert {r["role"] for r in rows} == {"speaker", "listener"}
    # every condition has both human outcomes in the default corpus
    keys = {(r["condition"], r["outcome"]) for r in rows}
    assert keys == {(c, o) for c in ("far", "split", "close") for o in ("true", "false")}


def test_tiny_settings_overrides_only_the_listed_fields():
    tiny, default = tiny_settings(), Settings()
    assert tiny.agent_seeds == (0, 1, 2)
    assert tiny.message_width == 4 and tiny.inventory_grid == (1, 2) and tiny.k_grid == (1, 3)
    assert tiny.same_colour_below == default.same_colour_below == 3.5


def test_settings_defaults_match_the_fixed_values_table():
    s = Settings()
    assert (s.agent_seeds, s.translator_listener_seed, s.scoring_listener_seed) == ((0, 1, 2), 10, 20)
    assert (s.listener_embed, s.listener_hidden, s.listener_max_words, s.listener_min_count) == (64, 128, 20, 2)
    assert (s.listener_epochs, s.listener_batch, s.listener_lr) == (12, 64, 1e-3)
    assert (s.agent_hidden, s.message_width, s.message_norm, s.channel_noise) == (128, 16, 4.0, 0.5)
    assert (s.agent_epochs, s.agent_batch, s.agent_lr) == (10, 128, 1e-3)
    assert (s.translate_contexts, s.transfer_contexts) == (8, 8)
    assert (s.close_below, s.min_difference, s.same_colour_below) == (20.0, 5.0, 3.5)
    assert (s.candidate_batch, s.max_candidates, s.probability_floor) == (256, 100_000, 1e-6)
    assert (s.inventory_grid, s.k_grid) == ((2, 3, 5, 10), (1, 3, 5, 10, 20, 50))
    assert (s.yardstick, s.decline_limit) == (0.75, 0.5)
    with pytest.raises(AttributeError):
        s.yardstick = 0.5  # frozen


def make_round(description: str, number: int = 1, game: str = "g") -> Round:
    return Round(game, number, "far", ((0, 0, 50), (100, 0, 50), (200, 0, 50)), 0, 0, True, description)


def test_inventory_threshold_and_order():
    rounds = [make_round(d, i) for i, d in enumerate(["a", "a", "b", "b", "b", "c"])]
    assert build_inventory(rounds, 2) == ["b", "a"]
    assert build_inventory(rounds, 1) == ["b", "a", "c"]
    assert build_inventory(rounds, 4) == []
    ties = [make_round(d, i) for i, d in enumerate(["y", "x", "y", "x"])]
    assert build_inventory(ties, 2) == ["x", "y"]


def test_half_of_is_a_fixed_hash():
    assert half_of("1124-1") == ("A" if int(hashlib.sha256(b"1:1124-1").hexdigest(), 16) % 2 == 0 else "B")
    assert {half_of(f"g{i}") for i in range(20)} == {"A", "B"}


def test_split_rounds_rejects_an_unknown_half(tmp_path):
    corpus = load_corpus(write_corpus(tmp_path / "corpus.csv", games_per_part=3))
    for half in ("C", "a", ""):
        with pytest.raises(ValueError, match=f"half must be 'A' or 'B', not {half!r}"):
            split_rounds(corpus, "train", half=half)


def test_split_rounds_half_only_for_train(tmp_path):
    corpus = load_corpus(write_corpus(tmp_path / "corpus.csv", games_per_part=3))
    with pytest.raises(ValueError):
        split_rounds(corpus, "development", half="A")
    with pytest.raises(ValueError):
        split_rounds(corpus, "test", half="B")
    train = split_rounds(corpus, "train")
    half_a, half_b = split_rounds(corpus, "train", half="A"), split_rounds(corpus, "train", half="B")
    assert half_a and half_b
    assert {r.game for r in half_a}.isdisjoint({r.game for r in half_b})
    assert sorted(half_a + half_b, key=lambda r: (r.game, r.number)) == sorted(train, key=lambda r: (r.game, r.number))
    assert all(split_of(r.game) == "train" for r in train)
    assert {r.game for r in half_a} and all(half_of(r.game) == "A" for r in half_a)
    parts = [split_rounds(corpus, s) for s in ("train", "development", "test")]
    assert sum(len(p) for p in parts) == len(corpus.rounds)
    assert all(split_of(r.game) == "development" for r in parts[1])


def test_real_corpus_counts():
    path = fetch.cache_dir() / "filteredCorpus.csv"
    if not path.is_file() or sha256_file(path) != pins.CORPUS_SHA256:
        pytest.skip("the pinned corpus is not cached")
    corpus = load_corpus(path)
    assert isinstance(corpus, Corpus)
    assert len(corpus.rounds) == 46_994
    assert corpus.no_message == 47
    development = split_rounds(corpus, "development")
    assert {c: sum(r.condition == c for r in development) for c in ("far", "split", "close")} == {
        "far": 3418,
        "split": 3404,
        "close": 3375,
    }
    assert len(split_rounds(corpus, "train", half="A")) == 13_910
    assert len(split_rounds(corpus, "train", half="B")) == 14_729
