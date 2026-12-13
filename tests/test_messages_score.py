import errno
import functools
import json
import os
import sys
from dataclasses import asdict, replace
from pathlib import Path

import pytest
import torch

from neuralese import pins
from neuralese.messages import score
from neuralese.messages.baselines import random_descriptions
from neuralese.messages.contexts import Context, shuffled
from neuralese.messages.corpus import half_of
from neuralese.messages.items import agent_picks, speaker_messages
from neuralese.messages.score import (
    DECIDING,
    DECIDING_RECORDS,
    make_verdict,
    refuse_existing_final,
    render_verdict,
    score_split,
    write_development,
    write_final_set,
)
from neuralese.scoring.compare import compare
from neuralese.scoring.controls import random_direction_like
from neuralese.scoring.record import FinalExistsError, make_record, render
from neuralese.scoring.splits import split_of
from tests.conftest import SETTINGS

CONDITIONS = ("far", "split", "close")
MODEL = {"agents": [{"seed": 0}], "translator_listener": {}, "scoring_listener": {}, "translator": {}}


@pytest.fixture(scope="module", autouse=True)
def cached_contexts():
    """Generating a round's contexts is the slow part of a scoring run; the same round gives the same contexts, so keep them."""
    real, kept = score.round_contexts, {}

    def cached(round_, kind, *, settings):
        key = (round_.game, round_.number, kind, settings)
        if key not in kept:
            kept[key] = real(round_, kind, settings=settings)
        return kept[key]

    patch = pytest.MonkeyPatch()
    patch.setattr(score, "round_contexts", cached)
    yield
    patch.undo()


@pytest.fixture
def quick(monkeypatch):
    """A bootstrap of 50 resamples instead of 2000, for the tests that are not about the noise figures."""
    monkeypatch.setattr(score, "compare", lambda *args, **kwargs: compare(*args, resamples=50, **kwargs))


def run(world, split="development", *, translator=None, scoring=None):
    """score_split with the world's parts; `scoring` = (listener, vocabulary) replaces the scoring listener."""
    listener, vocabulary = scoring or (world["scoring_listener"], world["scoring_vocabulary"])
    return score_split(
        split,
        world["corpus"],
        world["agents"],
        world["translator_listener"],
        world["translator_vocabulary"],
        listener,
        vocabulary,
        translator or world["translator"],
        "f" * 64,
        MODEL,
        settings=SETTINGS,
    )


@pytest.fixture(scope="module")
def scored(world):
    return run(world)


def test_score_split_runs_at_the_pinned_thread_count(world, monkeypatch):
    counts = []
    real_match, real_picks = score.match_chunks, score.agent_picks

    def match_spy(*args, **kwargs):
        counts.append(torch.get_num_threads())
        return real_match(*args, **kwargs)

    def picks_spy(*args, **kwargs):
        counts.append(torch.get_num_threads())
        return real_picks(*args, **kwargs)

    monkeypatch.setattr(score, "match_chunks", match_spy)
    monkeypatch.setattr(score, "agent_picks", picks_spy)
    before = torch.get_num_threads()
    score_split(
        "development",
        world["corpus"],
        world["agents"],
        world["translator_listener"],
        world["translator_vocabulary"],
        world["scoring_listener"],
        world["scoring_vocabulary"],
        world["translator"],
        "f" * 64,
        MODEL,
        settings=replace(SETTINGS, compute_threads=3),
    )
    assert counts and set(counts) == {3}
    assert torch.get_num_threads() == before


def test_score_split_builds_contexts_single_threaded(world, monkeypatch, quick):
    # Spy on round_contexts as score.py calls it (outermost, so the module's context cache cannot hide a call):
    # every call must see one thread although the run is pinned to 3, and the caller's count comes back after.
    counts = []
    underneath = score.round_contexts

    def spy(round_, kind, *, settings):
        counts.append(torch.get_num_threads())
        return underneath(round_, kind, settings=settings)

    monkeypatch.setattr(score, "round_contexts", spy)
    before = torch.get_num_threads()
    torch.set_num_threads(2)  # the caller's own count, different from the pin (3) and from the single thread (1)
    try:
        score_split(
            "development",
            world["corpus"],
            world["agents"],
            world["translator_listener"],
            world["translator_vocabulary"],
            world["scoring_listener"],
            world["scoring_vocabulary"],
            world["translator"],
            "f" * 64,
            MODEL,
            settings=replace(SETTINGS, compute_threads=3),
        )
        after = torch.get_num_threads()
    finally:
        torch.set_num_threads(before)
    # one "translate" and one "transfer" call per development round, every one on a single thread
    assert len(counts) == 2 * len(world["development"])
    assert set(counts) == {1}
    assert after == 2


def by_what(records):
    return {record.what: record for record in records}


# --- hand-made records for the verdict --------------------------------------------------------------------


def stub_record(what: str, passes: bool, *, split="development", value=0.9137):
    """A record whose every non-reference comparison passes (margin 0.8, no noise) or fails (margin 0)."""
    n = 6
    mine = [[value] * n] * 3
    other = [[value - 0.8 if passes else value] * n] * 3
    comparisons = [
        compare(
            name,
            kind,
            [value] * n,
            other[0],
            per_seed_scores=[mine[i][0] - other[i][0] for i in range(3)],
        )
        for name, kind in score.COMPARISONS
    ]
    return make_record(
        what=what,
        split=split,
        n_items=n,
        translator=value,
        comparisons=comparisons,
        deciding=DECIDING,
        parts={"declined_share": 0.1},
        model=MODEL,
        data_sha256=pins.CORPUS_SHA256,
        number_format="float32",
        seeds=(0, 1, 2),
    )


def stub_records(failing=(), *, split="development", value=0.9137):
    """The 16 records; the ones whose names are in `failing` fail every comparison, the others pass them all."""
    return list(_stub_records(frozenset(failing), split, value))


@functools.cache
def _stub_records(failing, split, value):
    return tuple(
        stub_record(
            f"messages/{place}/{measure}/{condition}",
            f"messages/{place}/{measure}/{condition}" not in failing,
            split=split,
            value=value,
        )
        for place in ("in_round", "transfer")
        for measure in ("agree", "target")
        for condition in (*CONDITIONS, "all")
    )


SHARES = {"far": 0.1, "split": 0.2, "close": 0.3}


def verdict_of(records, shares=SHARES):
    return make_verdict(
        records, split="development", translator_sha256="a" * 64, declined_share=shares, decline_limit=0.5
    )


# --- the item rules through score_split ---------------------------------------------------------------------


def test_declined_vector_scores_zero_on_every_measure(world, quick):
    nothing = {**world["translator"], "cutoffs": {c: -1.0 for c in CONDITIONS}}  # a divergence is never below -1
    records, verdict = run(world, translator=nothing)
    assert len(records) == 16
    for record in records:
        comparisons = {c.name: c for c in record.comparisons}
        assert record.translator == 0.0
        assert comparisons["random_direction"].other == 0.0 and comparisons["unrelated"].other == 0.0
        assert comparisons["direct"].other > 0.0  # the baselines are not declined
        assert record.parts["declined_share"] == 1.0
        assert record.parts["random_direction_accepted"] == record.parts["unrelated_accepted"] == 0.0
        assert all(record.parts[f"seed_{s}"] == 0.0 for s in (0, 1, 2))
        assert record.verdict is False
    assert verdict.declined_share == {"far": 1.0, "split": 1.0, "close": 1.0}
    assert verdict.passed is False
    everything = {**world["translator"], "cutoffs": {c: float("inf") for c in CONDITIONS}}
    records, _ = run(world, translator=everything)
    for record in records:
        assert record.parts["declined_share"] == 0.0
        assert record.parts["random_direction_accepted"] == record.parts["unrelated_accepted"] == 1.0


def stub_matching(monkeypatch):
    """Every vector of every kind matches inventory[0] exactly: the English is the same for real and controls."""
    real = score.match_chunks

    def fake(listener, text, agents, vectors, colours, sizes, *, floor):
        best, chosen = real(listener, text, agents, vectors, colours, sizes, floor=floor)
        for key in best:
            for seed in best[key]:
                for kind in best[key][seed]:
                    best[key][seed][kind].zero_()
                    chosen[key][seed][kind].zero_()
        return best, chosen

    monkeypatch.setattr(score, "match_chunks", fake)


def test_score_split_matches_with_the_translators_listener(world, monkeypatch, quick):
    """Decision 5: belief matching, which chooses the English, uses the translator's listener, never the scoring one."""
    assert world["translator_listener"] is not world["scoring_listener"]
    firsts = []
    real_match = score.match_chunks

    def spy(listener, *args, **kwargs):
        firsts.append(listener)
        return real_match(listener, *args, **kwargs)

    monkeypatch.setattr(score, "match_chunks", spy)
    run(world)
    assert firsts and all(listener is world["translator_listener"] for listener in firsts)


def test_control_agree_uses_the_real_message_pick(world, monkeypatch, quick):
    stub_matching(monkeypatch)
    calls = []
    real_scores = score.item_scores

    def spy(english, agent_pick, contexts, listener, vocabulary):
        calls.append((english, agent_pick.clone()))
        assert listener is world["scoring_listener"]
        return real_scores(english, agent_pick, contexts, listener, vocabulary)

    monkeypatch.setattr(score, "item_scores", spy)
    records, _ = run(world)
    development = world["development"]
    in_round = [[shuffled(Context(r.colours, r.target), f"listener:{r.game}:{r.number}")] for r in development]
    transfer = [score.round_contexts(r, "transfer", settings=SETTINGS) for r in development]
    expected = {
        place: [
            agent_picks(world["agents"][s][1], speaker_messages(world["agents"][s][0], development), contexts)
            for s in (0, 1, 2)
        ]
        for place, contexts in (("transfer", transfer), ("in_round", in_round))
    }
    # the same English for the real message and both controls: every comparison with a control is a tie
    for record in records:
        comparisons = {c.name: c for c in record.comparisons}
        for name in ("random_direction", "unrelated"):
            assert comparisons[name].other == comparisons[name].translator
            assert comparisons[name].margin == 0.0 and comparisons[name].passed is False
    # and every pick handed to the scoring came from some seed's real message (in round: one context; transfer: several)
    shapes = {tuple(pick.shape) for _, pick in calls}
    assert shapes == {(len(development), 1), (len(development), SETTINGS.transfer_contexts)}
    real_picks = {tuple(pick.flatten().tolist()) for picks in expected.values() for pick in picks}
    assert {tuple(pick.flatten().tolist()) for _, pick in calls} <= real_picks
    # the test could fail: a control vector's own pick differs from the real message's somewhere
    speaker, listener = world["agents"][0]
    messages = speaker_messages(speaker, development)
    control = random_direction_like(messages, generator=torch.Generator().manual_seed(1))
    contexts = [[Context(r.colours, r.target)] for r in development]
    assert not torch.equal(agent_picks(listener, control, contexts), agent_picks(listener, messages, contexts))


def stub_worth(monkeypatch, inventory):
    """Replace item_scores with a score that can be read off the English: the position in the inventory of 12, as (position + 1) / 13.

    A declined (None) English is 0, as in the real item_scores; `target` is the square of `agree`, so the two
    measures differ. An English outside the inventory (a direct or human one) is 0.5; no test below reads those.
    """

    def worth(description):
        if description is None:
            return 0.0
        return (inventory.index(description) + 1) / (len(inventory) + 1) if description in inventory else 0.5

    def fake(english, agent_pick, contexts, listener, vocabulary):
        assert len(english) == agent_pick.shape[0] == len(contexts)
        agree = torch.tensor([worth(text) for text in english], dtype=torch.float64)
        return {"agree": agree, "target": agree * agree}

    monkeypatch.setattr(score, "item_scores", fake)
    return worth


# which description each (seed, kind) vector matches at a round: a different, uneven sequence for every seed and kind
KIND_NUMBER = {"real": 0, "random_direction": 1, "unrelated": 2}


def chosen_index(seed, kind, row, size):
    k = KIND_NUMBER[kind]
    return (row * row * (seed + 1 + k) // 7 + row * (k + 1) // 4 + 2 * seed + k) % size


def stub_chosen(monkeypatch, size):
    """Belief matching that chooses `chosen_index` for every vector and gives every one a divergence of 0."""
    real = score.match_chunks

    def fake(listener, text, agents, vectors, colours, sizes, *, floor):
        best, chosen = real(listener, text, agents, vectors, colours, sizes, floor=floor)
        for key in best:
            for seed in best[key]:
                for kind in best[key][seed]:
                    best[key][seed][kind].zero_()
                    picked = [chosen_index(seed, kind, row, size) for row in range(len(colours))]
                    chosen[key][seed][kind].copy_(torch.tensor(picked))
        return best, chosen

    monkeypatch.setattr(score, "match_chunks", fake)


def rows_in(development, condition):
    return [i for i, r in enumerate(development) if condition == "all" or r.condition == condition]


def test_random_english_baseline_scores_the_random_descriptions(world, monkeypatch, quick):
    inventory = world["translator"]["inventory"]
    worth = stub_worth(monkeypatch, inventory)
    development = world["development"]
    drawn = random_descriptions(development, inventory)  # one description per round, the same for every seed
    records, _ = run(world)
    by = by_what(records)
    figures = set()
    for what, record in by.items():
        _, _place, measure, condition = what.split("/")
        rows = rows_in(development, condition)
        # the random baseline's figure is the mean over the condition's rounds of the drawn description's score
        # (every seed has the same draw, so the mean over the seeds changes nothing); `target` is the square
        expected = sum(worth(drawn[i]) ** (2 if measure == "target" else 1) for i in rows) / len(rows)
        figure = next(c for c in record.comparisons if c.name == "random").other
        assert figure == pytest.approx(expected, abs=1e-9), what
        assert expected > 0.0  # a None description scores 0, so the figure tells the draw from "no English"
        if measure == "agree":
            figures.add(round(expected, 6))
    assert len(figures) > 1  # the conditions' figures differ, so the rows of each condition are the ones used


def test_each_control_is_scored_on_its_own_chosen_descriptions(world, monkeypatch, quick):
    inventory = world["translator"]["inventory"]
    worth = stub_worth(monkeypatch, inventory)
    stub_chosen(monkeypatch, len(inventory))
    development = world["development"]
    nothing_declined = {**world["translator"], "cutoffs": {c: float("inf") for c in CONDITIONS}}
    records, _ = run(world, translator=nothing_declined)

    def figure(kind, rows, measure):
        """The mean over the seeds and the rows of the score of the description this kind's vector chose."""
        power = 2 if measure == "target" else 1
        values = [
            worth(inventory[chosen_index(seed, kind, row, len(inventory))]) ** power
            for seed in (0, 1, 2)
            for row in rows
        ]
        return sum(values) / len(values)

    for record in records:
        _, _place, measure, condition = record.what.split("/")
        rows = rows_in(development, condition)
        comparisons = {c.name: c for c in record.comparisons}
        assert record.parts["declined_share"] == 0.0  # nothing declined: every vector's English is its chosen one
        assert record.translator == pytest.approx(figure("real", rows, measure), abs=1e-9)
        assert comparisons["random_direction"].other == pytest.approx(
            figure("random_direction", rows, measure), abs=1e-9
        )
        assert comparisons["unrelated"].other == pytest.approx(figure("unrelated", rows, measure), abs=1e-9)
    # the test could fail: over all rounds the three kinds choose different descriptions with different figures
    everyone = range(len(development))
    assert len({round(figure(kind, everyone, "agree"), 6) for kind in KIND_NUMBER}) == 3


def test_score_record_parts_carry_the_agent_coverage_and_seed_figures(world, monkeypatch, quick):
    inventory = world["translator"]["inventory"]
    worth = stub_worth(monkeypatch, inventory)
    kept = inventory[:6]  # the six plain colour words: the "... too" descriptions of the rounds are outside it
    stub_chosen(monkeypatch, len(kept))
    development = world["development"]
    translator = {**world["translator"], "inventory": kept, "cutoffs": {c: float("inf") for c in CONDITIONS}}
    records, _ = run(world, translator=translator)
    # the agent listener's own hits: per round, the share of its contexts where its pick (from the real message) is the target
    in_round = [[shuffled(Context(r.colours, r.target), f"listener:{r.game}:{r.number}")] for r in development]
    transfer = [score.round_contexts(r, "transfer", settings=SETTINGS) for r in development]
    hits = {"in_round": [], "transfer": []}
    for seed in (0, 1, 2):
        speaker, listener = world["agents"][seed]
        messages = speaker_messages(speaker, development)
        for place, contexts in (("in_round", in_round), ("transfer", transfer)):
            picks = agent_picks(listener, messages, contexts).tolist()
            hits[place].append(
                [
                    sum(p == c.target for p, c in zip(row, ctxs, strict=True)) / len(ctxs)
                    for row, ctxs in zip(picks, contexts, strict=True)
                ]
            )

    def mean(values):
        values = list(values)
        return sum(values) / len(values)

    seen = {"in_round": set(), "transfer": set(), "coverage": set(), "seed": set()}
    for record in records:
        _, place, measure, condition = record.what.split("/")
        rows = rows_in(development, condition)
        power = 2 if measure == "target" else 1
        in_round_success = mean(hits["in_round"][s][i] for s in (0, 1, 2) for i in rows)
        transfer_success = mean(hits["transfer"][s][i] for s in (0, 1, 2) for i in rows)
        coverage = mean(float(development[i].description in kept) for i in rows)
        assert record.parts["agent_in_round_success"] == pytest.approx(in_round_success, abs=1e-9), record.what
        assert record.parts["agent_transfer_target"] == pytest.approx(transfer_success, abs=1e-9), record.what
        assert record.parts["inventory_coverage"] == pytest.approx(coverage, abs=1e-9), record.what
        # a seed's figure: the mean over the rows of the score of the English that seed's real vector chose
        for seed in (0, 1, 2):
            own = mean(worth(kept[chosen_index(seed, "real", i, len(kept))]) ** power for i in rows)
            assert record.parts[f"seed_{seed}"] == pytest.approx(own, abs=1e-9), (record.what, seed)
            if condition == "all" and place == "transfer" and measure == "agree":
                seen["seed"].add(round(own, 6))
        if condition == "all":
            seen["in_round"].add(in_round_success)
            seen["transfer"].add(transfer_success)
            seen["coverage"].add(coverage)
    # the test could fail: none of the figures is 0.0, the coverage is partial, and the three seeds differ
    assert all(value > 0.0 for values in seen.values() for value in values)
    assert 0.0 < min(seen["coverage"]) < 1.0
    assert len(seen["seed"]) == 3


def test_item_is_mean_over_contexts_and_seeds(world, monkeypatch, quick):
    stub_matching(monkeypatch)  # every English is inventory[0]: the figures can be recomputed by hand
    records, _ = run(world)
    development = world["development"]
    english = world["translator"]["inventory"][0]
    scoring = world["scoring_listener"]
    totals = {"in_round": {"agree": [], "target": []}, "transfer": {"agree": [], "target": []}}
    for r in development:
        places = {
            "in_round": [shuffled(Context(r.colours, r.target), f"listener:{r.game}:{r.number}")],
            "transfer": score.round_contexts(r, "transfer", settings=SETTINGS),
        }
        for place, contexts in places.items():
            per_seed = {"agree": [], "target": []}
            for seed in (0, 1, 2):
                speaker, agent = world["agents"][seed]
                heard = shuffled(Context(r.colours, r.target), f"speaker:{r.game}:{r.number}")
                with torch.inference_mode():
                    message = speaker(torch.tensor([heard.colours]), torch.tensor([heard.target]))
                    agree, target = [], []
                    for context in contexts:
                        colours = torch.tensor([context.colours])
                        theirs = int(agent(message, colours).argmax())
                        ours = int(scoring([english], colours).argmax())
                        agree.append(float(ours == theirs))
                        target.append(float(ours == context.target))
                per_seed["agree"].append(sum(agree) / len(agree))
                per_seed["target"].append(sum(target) / len(target))
            for measure in ("agree", "target"):
                totals[place][measure].append(sum(per_seed[measure]) / 3)
    records = by_what(records)
    for place in totals:
        for measure, values in totals[place].items():
            record = records[f"messages/{place}/{measure}/all"]
            assert record.n_items == len(development)  # one item per round: not rounds x contexts, not rounds x seeds
            assert record.translator == pytest.approx(sum(values) / len(values), abs=1e-9)
    for condition in CONDITIONS:
        count = sum(r.condition == condition for r in development)
        assert records[f"messages/transfer/agree/{condition}"].n_items == count


def test_per_seed_scores_are_margins():
    translator = torch.tensor([[0.8] * 4, [0.7] * 4, [0.9] * 4], dtype=torch.float64)
    other = torch.tensor([[0.5] * 4, [0.5] * 4, [0.6] * 4], dtype=torch.float64)
    comparison = score._comparison("direct", "baseline", translator, other)
    # margins per seed are (0.3, 0.2, 0.3): the figure is their spread 0.1, not the spread 0.2 of the translator's own seeds
    assert comparison.seed_figure == pytest.approx(0.1)
    assert comparison.translator == pytest.approx(0.8) and comparison.other == pytest.approx(0.5333333333)
    assert comparison.margin == pytest.approx(0.2666666667)
    assert comparison.rule == "beats" and comparison.kind == "baseline" and comparison.passed is True


def test_sixteen_records_and_four_deciding(world, scored):
    records, verdict = scored
    assert [r.what for r in records] == [
        f"messages/{place}/{measure}/{condition}"
        for place in ("in_round", "transfer")
        for measure in ("agree", "target")
        for condition in ("far", "split", "close", "all")
    ]
    development = world["development"]
    for record in records:
        condition = record.what.split("/")[-1]
        assert record.n_items == (
            len(development) if condition == "all" else sum(r.condition == condition for r in development)
        )
        assert [(c.name, c.kind, c.rule) for c in record.comparisons] == [
            ("random", "baseline", "beats"),
            ("direct", "baseline", "beats"),
            ("no_message", "baseline", "beats"),
            ("random_direction", "control", "beats"),
            ("unrelated", "control", "beats"),
            ("human", "reference", "beats"),
        ]
        assert record.deciding == (
            "messages/transfer/agree/split, messages/transfer/agree/close, "
            "messages/transfer/target/split, messages/transfer/target/close"
        )
        assert set(record.parts) == {
            "declined_share",
            "random_direction_accepted",
            "unrelated_accepted",
            "agent_in_round_success",
            "agent_transfer_target",
            "inventory_coverage",
            "seed_0",
            "seed_1",
            "seed_2",
        }
        assert all(type(v) is float and 0.0 <= v <= 1.0 for v in record.parts.values())
        assert record.split == "development" and record.seeds == (0, 1, 2)
        assert record.data_sha256 == pins.CORPUS_SHA256 and record.number_format == "float32"
        assert record.model == MODEL
        assert next(c for c in record.comparisons if c.name == "no_message").other == pytest.approx(1 / 3)
        assert all(len(record.parts) == 9 for _ in [0])
    assert (
        verdict.deciding
        == DECIDING_RECORDS
        == (
            "messages/transfer/agree/split",
            "messages/transfer/agree/close",
            "messages/transfer/target/split",
            "messages/transfer/target/close",
        )
    )
    assert set(verdict.deciding_passed) == set(verdict.cells) == set(verdict.deciding)
    assert set(verdict.declined_share) == {"far", "split", "close"}
    assert verdict.split == "development" and verdict.translator_sha256 == "f" * 64
    assert verdict.decline_limit == SETTINGS.decline_limit
    by = by_what(records)
    for what, cell in verdict.cells.items():
        record = by[what]
        assert set(cell) == {"translator", "best_baseline", "best_baseline_value", "best_control", "best_control_value"}
        assert cell["translator"] == record.translator
        baselines = [c for c in record.comparisons if c.kind == "baseline"]
        controls = [c for c in record.comparisons if c.kind == "control"]
        assert cell["best_baseline_value"] == max(c.other for c in baselines)
        assert cell["best_baseline"] == next(c.name for c in baselines if c.other == cell["best_baseline_value"])
        assert cell["best_control_value"] == max(c.other for c in controls)
        assert verdict.deciding_passed[what] is record.verdict
    # the per-condition parts agree with the verdict's shares
    for condition in CONDITIONS:
        assert by[f"messages/transfer/agree/{condition}"].parts["declined_share"] == verdict.declined_share[condition]
    assert json.loads(json.dumps(asdict(verdict)))["deciding"] == list(DECIDING_RECORDS)


def test_declined_shares_equal_the_calibration_table_exactly(world):
    """The oracle: with the translator's own listener as the scoring listener, scoring declines exactly what calibrate declined."""
    translator = world["translator"]
    own = (world["translator_listener"], world["translator_vocabulary"])
    records, verdict = run(world, scoring=own)
    row = next(entry for entry in translator["table"] if entry["threshold"] == translator["threshold"])
    by = by_what(records)
    for condition in CONDITIONS:
        assert (
            by[f"messages/transfer/agree/{condition}"].parts["declined_share"] == row["declined"][condition]
        )  # ==, not approx
        assert verdict.declined_share[condition] == row["declined"][condition]
        assert (
            by[f"messages/transfer/agree/{condition}"].parts["random_direction_accepted"]
            == row["accepted"]["random_direction"][condition]
        )
        assert (
            by[f"messages/transfer/agree/{condition}"].parts["unrelated_accepted"]
            == row["accepted"]["unrelated"][condition]
        )
        # and its translator scores are the table's scores for the same listener
        assert by[f"messages/transfer/agree/{condition}"].translator == pytest.approx(
            row["scores"][condition]["agree"], abs=1e-9
        )
        assert by[f"messages/transfer/target/{condition}"].translator == pytest.approx(
            row["scores"][condition]["target"], abs=1e-9
        )


def test_score_builds_the_direct_pool_from_both_halves(world, monkeypatch, quick):
    calls = []
    real = score.direct_pool

    def spy(rounds, speaker):
        calls.append((list(rounds), speaker))
        return real(rounds, speaker)

    monkeypatch.setattr(score, "direct_pool", spy)
    for split in ("development", "test"):
        calls.clear()
        run(world, split)
        assert len(calls) == 3  # one pool per seed
        assert {id(speaker) for _, speaker in calls} == {id(world["agents"][s][0]) for s in world["agents"]}
        for rounds, _ in calls:
            assert rounds == world["training"]
            assert {split_of(r.game) for r in rounds} == {"train"}
            assert {half_of(r.game) for r in rounds} == {"A", "B"}  # both halves
        scored_games = {r.game for r in world[split]}
        assert scored_games.isdisjoint({r.game for rounds, _ in calls for r in rounds})


def test_score_uses_the_stored_k_and_the_stored_inventory(world, monkeypatch, quick):
    seen = []
    real = score.direct

    def spy(pool, queries, k):
        seen.append(k)
        return real(pool, queries, k)

    monkeypatch.setattr(score, "direct", spy)
    run(world, translator={**world["translator"], "direct_k": 3})
    assert seen == [3, 3, 3]
    with pytest.raises(ValueError, match="prefix"):
        run(world, translator={**world["translator"], "inventory": ["zzz-not-in-it"]})
    with pytest.raises(ValueError, match="split"):
        run(world, "train")


def test_the_test_split_is_scored_with_the_test_rounds(world, quick):
    records, verdict = run(world, "test")
    assert {r.split for r in records} == {"test"} and verdict.split == "test"
    assert by_what(records)["messages/transfer/agree/all"].n_items == len(world["test"])


# --- the verdict -------------------------------------------------------------------------------------------


def test_verdict_needs_split_and_close_each():
    # split and close pass, far fails: the far records do not decide
    failing = {f"messages/{p}/{m}/far" for p in ("in_round", "transfer") for m in ("agree", "target")}
    verdict = verdict_of(stub_records(failing))
    assert verdict.passed is True and verdict.failures == ()
    assert all(verdict.deciding_passed.values()) and len(verdict.deciding_passed) == 4
    # close fails on one measure while every `all` record passes: FAIL, and the average is named as not counting
    failing = {"messages/transfer/agree/close"}
    verdict = verdict_of(stub_records(failing))
    assert verdict.passed is False
    assert verdict.deciding_passed["messages/transfer/agree/close"] is False
    assert verdict.deciding_passed["messages/transfer/agree/split"] is True
    assert "transfer agree on close: not better than direct" in verdict.failures
    assert verdict.failures[-1] == "passes on the average of all conditions, which does not count"
    assert not any("split" in sentence for sentence in verdict.failures)
    # split fails too: both are named; with the `all` records failing as well there is no average sentence
    records = stub_records(
        {"messages/transfer/target/split", "messages/transfer/agree/all", "messages/transfer/target/all"}
    )
    verdict = verdict_of(records)
    assert verdict.passed is False and "transfer target on split: not better than random" in verdict.failures
    assert not any("average" in sentence for sentence in verdict.failures)
    # the reference comparison never fails a record
    assert not any("human" in sentence for sentence in verdict.failures)


def test_verdict_fails_on_decline_share_in_any_condition():
    records = stub_records()
    assert verdict_of(records, {"far": 0.5, "split": 0.5, "close": 0.5}).passed is True  # at the limit is within it
    verdict = verdict_of(records, {"far": 0.6, "split": 0.2, "close": 0.3})
    assert verdict.passed is False
    assert verdict.failures == ("declines 60.0% of real messages on far (limit 50.0%)",)
    assert all(verdict.deciding_passed.values())  # the four records themselves passed
    verdict = verdict_of(records, {"far": 0.1, "split": 0.2, "close": 0.61})
    assert verdict.failures == ("declines 61.0% of real messages on close (limit 50.0%)",)
    verdict = verdict_of(records, {"far": 0.504, "split": 0.2, "close": 0.3})
    assert verdict.failures == ("declines 50.4% of real messages on far (limit 50.0%)",)  # not "50% (limit 50%)"
    with pytest.raises(ValueError, match="exactly"):
        verdict_of(records, {"far": 0.1, "split": 0.2})


def test_render_never_prints_a_bare_score():
    records = stub_records({"messages/transfer/agree/close"}, value=0.9137)
    verdict = verdict_of(records)
    text = render_verdict(verdict, records)
    lines = text.splitlines()
    assert lines[0] == "FAIL"
    assert lines[1 : 1 + len(verdict.failures)] == list(verdict.failures)
    by = by_what(records)
    remaining = text
    for what in verdict.deciding:
        block = render(by[what])
        assert block in text  # the full report, comparisons and all
        remaining = remaining.replace(block, "")
    assert "0.9137" in text
    assert all("0.9137" not in line for line in remaining.splitlines())  # no translator value outside the blocks
    passing = stub_records()
    assert render_verdict(verdict_of(passing), passing).splitlines()[0] == "PASS"
    with pytest.raises(ValueError, match="records"):
        render_verdict(verdict, records[:3])


# --- writing -----------------------------------------------------------------------------------------------


def test_development_scores_replace_the_folder(tmp_path):
    scores = tmp_path / "scores"
    (scores / "development").mkdir(parents=True)
    (scores / "development" / "stale.json").write_text("{}")
    records = stub_records()
    verdict = verdict_of(records)
    write_development(scores, records, verdict)
    names = sorted(p.name for p in (scores / "development").iterdir())
    assert names == sorted([r.what.replace("/", "_") + ".json" for r in records] + ["verdict.json"])
    assert len(names) == 17
    assert json.loads((scores / "development" / "verdict.json").read_text()) == json.loads(json.dumps(asdict(verdict)))
    assert [p.name for p in scores.iterdir()] == ["development"]  # no temporary sibling is left


def test_a_failed_development_write_keeps_the_earlier_folder_and_leaves_no_part(tmp_path, monkeypatch):
    scores = tmp_path / "scores"
    (scores / "development").mkdir(parents=True)
    (scores / "development" / "old.json").write_text("{}")
    calls = []
    real = score.to_json

    def killed(record):
        calls.append(record.what)
        if len(calls) == 3:
            raise RuntimeError("killed")
        return real(record)

    monkeypatch.setattr(score, "to_json", killed)
    records = stub_records()
    with pytest.raises(RuntimeError, match="killed"):
        write_development(scores, records, verdict_of(records))
    assert [p.name for p in scores.iterdir()] == ["development"]
    assert [p.name for p in (scores / "development").iterdir()] == ["old.json"]


def test_final_set_is_written_whole(tmp_path):
    scores = tmp_path / "scores"
    records = stub_records(split="test")
    verdict = verdict_of(records)
    write_final_set(scores, records, verdict)
    names = sorted(p.name for p in (scores / "final").iterdir())
    assert names == sorted([r.what.replace("/", "_") + ".final.json" for r in records] + ["verdict.json"])
    assert [p.name for p in scores.iterdir()] == ["final"]
    with pytest.raises(FinalExistsError):
        write_final_set(scores, records, verdict)
    assert sorted(p.name for p in (scores / "final").iterdir()) == names


def test_final_rename_race_is_final_exists(tmp_path, monkeypatch):
    scores = tmp_path / "scores"
    records = stub_records(split="test")
    real = os.rename

    def race(source, destination):
        # another run finishes first, between the check and the rename
        (scores / "final").mkdir()
        (scores / "final" / "theirs.json").write_text("first")
        return real(source, destination)

    monkeypatch.setattr(score.os, "rename", race)
    with pytest.raises(FinalExistsError):
        write_final_set(scores, records, verdict_of(records))
    assert [p.name for p in scores.iterdir()] == ["final"]  # no .part left
    assert (scores / "final" / "theirs.json").read_text() == "first"


def test_a_file_named_final_that_appears_before_the_rename_is_final_exists(tmp_path, monkeypatch):
    scores = tmp_path / "scores"
    records = stub_records(split="test")
    real = os.rename

    def race(source, destination):
        (scores / "final").write_text("theirs")  # a file, so the rename fails with ENOTDIR
        return real(source, destination)

    monkeypatch.setattr(score.os, "rename", race)
    with pytest.raises(FinalExistsError, match="already exists"):
        write_final_set(scores, records, verdict_of(records))
    assert [p.name for p in scores.iterdir()] == ["final"] and (scores / "final").read_text() == "theirs"


def test_the_final_set_is_flushed_before_the_rename(tmp_path, monkeypatch):
    scores = tmp_path / "scores"
    records = stub_records(split="test")
    events = []
    real_fsync, real_rename = os.fsync, os.rename

    def fsync(descriptor):
        events.append("fsync")
        return real_fsync(descriptor)

    def rename(source, destination):
        events.append("rename")
        return real_rename(source, destination)

    monkeypatch.setattr(score.os, "fsync", fsync)
    monkeypatch.setattr(score.os, "rename", rename)
    write_final_set(scores, records, verdict_of(records))
    rename_at = events.index("rename")
    directories = 0 if sys.platform == "win32" else 1  # Windows has no directory flush
    # every record, the verdict and the part directory
    assert events[:rename_at].count("fsync") >= len(records) + 1 + directories
    assert events[rename_at + 1 :] == ["fsync"] * directories  # the scores directory


def test_the_final_set_flushes_each_of_its_files_and_its_directory_before_the_rename(tmp_path, monkeypatch):
    # Which paths, not how many: a count passes when one file is skipped and another flushed twice.
    scores = tmp_path / "scores"
    records = stub_records(split="test")
    events = []
    real_flush, real_rename = score._fsync, os.rename

    def flush(path):
        events.append(("flush", Path(path).name))
        real_flush(path)

    def rename(source, destination):
        events.append(("rename", Path(source).name))
        return real_rename(source, destination)

    monkeypatch.setattr(score, "_fsync", flush)
    monkeypatch.setattr(score.os, "rename", rename)
    write_final_set(scores, records, verdict_of(records))
    rename_at = [kind for kind, _ in events].index("rename")
    part = events[rename_at][1]
    written = sorted(p.name for p in (scores / "final").iterdir())
    assert len(written) == len(records) + 1  # every record and the verdict
    assert sorted(name for _, name in events[:rename_at]) == sorted([*written, part])
    assert events[rename_at + 1 :] == [("flush", "scores")]


def test_a_failed_flush_closes_its_file_and_leaves_no_final_set(tmp_path, monkeypatch):
    # An open handle left behind would also stop the .part directory being removed on Windows.
    scores = tmp_path / "scores"
    records = stub_records(split="test")
    flushed = []

    def fsync(descriptor):
        flushed.append(descriptor)
        raise OSError(errno.EIO, "the disk went away")

    monkeypatch.setattr(score.os, "fsync", fsync)
    with pytest.raises(OSError, match="the disk went away"):
        write_final_set(scores, records, verdict_of(records))
    assert len(flushed) == 1
    with pytest.raises(OSError):  # EBADF: _fsync closed it
        os.fstat(flushed[0])
    assert list(scores.iterdir()) == []


def test_other_rename_errors_are_not_final_exists(tmp_path, monkeypatch):
    scores = tmp_path / "scores"
    records = stub_records(split="test")

    def broken(source, destination):
        raise OSError(errno.EACCES, "denied")

    monkeypatch.setattr(score.os, "rename", broken)
    with pytest.raises(OSError, match="denied") as raised:
        write_final_set(scores, records, verdict_of(records))
    assert not isinstance(raised.value, FinalExistsError)
    assert list(scores.iterdir()) == []


def test_interrupted_final_leaves_no_final_directory(tmp_path, monkeypatch):
    scores = tmp_path / "scores"
    records = stub_records(split="test")
    real = score.write_final
    calls = []

    def killed(record, directory):
        calls.append(record.what)
        if len(calls) == 3:
            raise RuntimeError("killed")
        return real(record, directory)

    monkeypatch.setattr(score, "write_final", killed)
    with pytest.raises(RuntimeError, match="killed"):
        write_final_set(scores, records, verdict_of(records))
    assert len(calls) == 3
    assert list(scores.iterdir()) == []  # no final/, no .part


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_verdict_writers_refuse_non_finite_values(tmp_path, bad):
    # a verdict is JSON: NaN and Infinity are not JSON, so a verdict holding one is refused whole
    records = stub_records()
    verdict = replace(verdict_of(records), decline_limit=bad)
    development_scores = tmp_path / "development_scores"
    with pytest.raises(ValueError):
        write_development(development_scores, records, verdict)
    assert list(development_scores.iterdir()) == []  # no development/, no verdict.json, no .part
    final_records = stub_records(split="test")
    final_verdict = replace(verdict_of(final_records), decline_limit=bad)
    final_scores = tmp_path / "final_scores"
    final_scores.mkdir()
    with pytest.raises(ValueError):
        write_final_set(final_scores, final_records, final_verdict)
    assert list(final_scores.iterdir()) == []  # no final/, no .part


def test_dangling_final_symlink_is_refused_before_writing(tmp_path, monkeypatch):
    scores = tmp_path / "scores"
    scores.mkdir()
    (scores / "final").symlink_to(tmp_path / "nowhere")  # exists() is False for it, but the name is taken
    assert not (scores / "final").exists()
    with pytest.raises(FinalExistsError, match="already exists"):
        refuse_existing_final(scores)
    written = []
    monkeypatch.setattr(score, "write_final", lambda record, directory: written.append(record.what))
    records = stub_records(split="test")
    with pytest.raises(FinalExistsError, match="already exists"):
        write_final_set(scores, records, verdict_of(records))
    assert written == []  # refused before any record was written, so no .part folder was made
    assert [p.name for p in scores.iterdir()] == ["final"] and (scores / "final").is_symlink()
