import dataclasses
import importlib.util
import json
from pathlib import Path

import pytest
import torch

from neuralese.messages import commands
from neuralese.messages.agents import save_agents
from neuralese.messages.baselines import direct, direct_pool
from neuralese.messages.contexts import round_contexts, single_thread
from neuralese.messages.corpus import build_inventory, half_of, split_rounds
from neuralese.messages.items import speaker_messages
from neuralese.messages.listener import save_listener
from neuralese.messages.score import RECORD_CONDITIONS
from neuralese.messages.translate import MEASURES, condition_rows, match_chunks, save_translator, seed_vectors
from tests.test_messages_score import SETTINGS, by_what, run, world  # noqa: F401  (world is the shared fixture)

SCRIPT = Path(__file__).resolve().parent.parent / "docs" / "measurements" / "stage2" / "diagnose.py"
FIRST_LINE = "stage 2 development diagnostics (diagnostic, not deciding; the verdict is in dev-score.json)"


def _load_script():
    spec = importlib.util.spec_from_file_location("stage2_diagnose", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


diagnose_script = _load_script()


def diagnose(world, translator=None):
    return diagnose_script.diagnose(
        world["corpus"],
        translator or world["translator"],
        world["translator_listener"],
        world["translator_vocabulary"],
        world["scoring_listener"],
        world["scoring_vocabulary"],
        world["agents"],
        settings=SETTINGS,
    )


@pytest.fixture(scope="module")
def diagnosed(world):
    return diagnose(world)


@pytest.fixture(scope="module")
def scored(world):
    return run(world)


def test_diagnose_reproduces_the_scored_translator_and_baselines(diagnosed, scored):
    """The oracle: what the diagnostics call the translator, direct_both and human is what `score_split` recorded."""
    records, _ = scored
    found = by_what(records)
    scoring = diagnosed["scores"]["scoring"]
    for measure in MEASURES:
        for condition in RECORD_CONDITIONS:
            record = found[f"messages/transfer/{measure}/{condition}"]
            others = {c.name: c for c in record.comparisons}
            assert scoring["translator"][measure][condition] == record.translator
            assert scoring["direct_both"][measure][condition] == others["direct"].other
            assert scoring["human"][measure][condition] == others["human"].other


def test_the_anchor_comparison_has_the_scored_statistics(diagnosed, scored):
    """`translator vs direct_both` goes through the same `compare` as the record's `direct` comparison."""
    records, _ = scored
    found = by_what(records)
    for measure in MEASURES:
        for condition in diagnose_script.COMPARED_CONDITIONS:
            mine = diagnosed["comparisons"]["translator vs direct_both"][measure][condition]
            theirs = {c.name: c for c in found[f"messages/transfer/{measure}/{condition}"].comparisons}["direct"]
            assert mine["a"] == theirs.translator
            assert mine["b"] == theirs.other
            assert mine["margin"] == theirs.margin
            assert mine["seed_figure"] == theirs.seed_figure
            assert mine["item_figure"] == theirs.item_figure


def test_no_decline_never_declines_and_equals_the_translator_where_accepted(world, diagnosed):
    english = diagnosed["englishes"]
    declines = 0
    for seed in world["agents"]:
        assert None not in english["translator_no_decline"][seed]
        for kept, real in zip(english["translator_no_decline"][seed], english["translator"][seed]):
            if real is None:
                declines += 1
            else:
                assert real == kept
    assert declines > 0, "the synthetic world declines nothing, so the test would be vacuous"


def test_no_decline_on_a_translator_that_declines_everything(world):
    nothing = {**world["translator"], "cutoffs": {c: -1.0 for c in ("far", "split", "close")}}
    result = diagnose(world, nothing)
    assert all(text is None for seed in world["agents"] for text in result["englishes"]["translator"][seed])
    assert all(
        text is not None for seed in world["agents"] for text in result["englishes"]["translator_no_decline"][seed]
    )
    assert result["scores"]["scoring"]["translator"]["agree"]["all"] == 0.0
    assert result["scores"]["scoring"]["translator_no_decline"]["agree"]["all"] > 0.0
    assert result["accepted_declined"]["all"]["accepted"]["pairs"] == 0
    assert result["accepted_declined"]["all"]["accepted"]["direct_both"]["agree"] is None


def test_pools_are_the_halves_and_the_matched_half_has_half_as_size(world, diagnosed):
    corpus = world["corpus"]
    pools = diagnose_script.pool_rounds(corpus)
    half_a = [r for r in split_rounds(corpus, "train", half="A") if r.human_correct]
    half_b = [r for r in split_rounds(corpus, "train", half="B") if r.human_correct]
    matched = [r for r in pools["direct_half_b_matched"] if r.human_correct]
    assert half_a and half_b
    assert pools["direct_half_b_matched"] == matched  # only human-correct rounds
    assert all(half_of(r.game) == "B" for r in matched)
    assert matched == half_b[: len(half_a)]  # the first N in split_rounds order
    assert len(matched) == min(len(half_a), len(half_b))
    assert {half_of(r.game) for r in pools["direct_half_a"]} == {"A"}
    assert {half_of(r.game) for r in pools["direct_half_b"]} == {"B"}
    assert {half_of(r.game) for r in pools["direct_both"]} == {"A", "B"}
    assert pools["direct_both"] == split_rounds(corpus, "train")
    reported = diagnosed["pools"]
    assert reported["direct_both"]["A"] == len(half_a) and reported["direct_both"]["B"] == len(half_b)
    assert reported["direct_both"]["total"] == len(half_a) + len(half_b)
    assert reported["direct_half_a"] == {**reported["direct_half_a"], "A": len(half_a), "B": 0, "total": len(half_a)}
    assert reported["direct_half_b"] == {**reported["direct_half_b"], "A": 0, "B": len(half_b), "total": len(half_b)}
    assert reported["direct_half_b_matched"] == {
        **reported["direct_half_b_matched"],
        "A": 0,
        "B": len(matched),
        "total": len(matched),
    }


def test_the_matched_half_is_cut_to_the_first_n_human_correct_rounds_of_half_b(world):
    """The synthetic halves are equally large, so cut half A down to make half B the larger one and see the cut."""
    corpus = world["corpus"]
    half_a = [r for r in split_rounds(corpus, "train", half="A") if r.human_correct]
    half_b = [r for r in split_rounds(corpus, "train", half="B") if r.human_correct]
    dropped = {(r.game, r.number) for r in half_a[-7:]}
    smaller = dataclasses.replace(corpus, rounds=tuple(r for r in corpus.rounds if (r.game, r.number) not in dropped))
    wanted = len(half_a) - 7
    matched = diagnose_script.pool_rounds(smaller)["direct_half_b_matched"]
    assert len(matched) == wanted < len(half_b)
    assert matched == half_b[:wanted]
    assert matched[-1] != half_b[-1]
    larger = dataclasses.replace(
        corpus,
        rounds=tuple(r for r in corpus.rounds if (r.game, r.number) not in {(x.game, x.number) for x in half_b[-3:]}),
    )
    assert (
        diagnose_script.pool_rounds(larger)["direct_half_b_matched"] == half_b[:-3]
    )  # half B is the smaller: all of it


def test_each_direct_english_is_voted_over_its_own_pool(world, diagnosed):
    """The named pool really is the pool of the English: recompute it with the library from the pool's rounds."""
    corpus = world["corpus"]
    development = split_rounds(corpus, "development")
    pools = diagnose_script.pool_rounds(corpus)
    k = world["translator"]["direct_k"]
    for seed, (speaker, _) in world["agents"].items():
        real = speaker_messages(speaker, development)
        for name, rounds in pools.items():
            assert diagnosed["englishes"][name][seed] == direct(direct_pool(rounds, speaker), real, k)


def test_vocabulary_shares_and_listener_gap_are_reported_for_every_english(world, diagnosed):
    assert set(diagnosed["vocabulary"]) == set(diagnose_script.ENGLISHES)
    assert set(diagnosed["listener_gap"]) == set(diagnose_script.ENGLISHES)
    assert diagnosed["vocabulary"]["translator"]["inside_inventory"] == 1.0
    assert diagnosed["vocabulary"]["translator_no_decline"]["inside_inventory"] == 1.0
    for shares in diagnosed["vocabulary"].values():
        assert 0.0 <= shares["outside_scoring_vocabulary"] <= 1.0
        assert 0.0 <= shares["inside_inventory"] <= 1.0
    scores = diagnosed["scores"]
    for name in diagnose_script.ENGLISHES:
        for measure in MEASURES:
            for condition in RECORD_CONDITIONS:
                assert diagnosed["listener_gap"][name][measure][condition] == (
                    scores["translator_listener"][name][measure][condition]
                    - scores["scoring"][name][measure][condition]
                )


def test_diagnose_scoring_listener_hears_its_own_matched_descriptions(world, diagnosed):
    """`translator_matched_by_scoring_listener` is belief matching with the SCORING listener, not the translator's.

    Oracle: match every development round with the scoring listener (library calls only, outside the script) and
    read the chosen descriptions from the inventory. The two listeners are trained on different halves with
    different seeds, so their matches differ somewhere; assert that too, so the test cannot pass vacuously.
    """
    rounds = split_rounds(world["corpus"], "development")
    inventory = list(world["translator"]["inventory"])
    longest = build_inventory(split_rounds(world["corpus"], "train", half="A"), min(SETTINGS.inventory_grid))
    with single_thread():
        contexts = [round_contexts(r, "translate", settings=SETTINGS) for r in rounds]
    colours = torch.tensor([[context.colours for context in row] for row in contexts])
    seeds = sorted(world["agents"])
    vectors = {seed: seed_vectors(world["agents"][seed][0], rounds, seed, condition_rows(rounds)) for seed in seeds}

    def matched(listener):
        _, chosen = match_chunks(
            listener,
            listener.encode_text(longest),
            world["agents"],
            vectors,
            colours,
            {"inventory": len(inventory)},
            floor=SETTINGS.probability_floor,
        )
        return {seed: [inventory[i] for i in chosen["inventory"][seed]["real"].tolist()] for seed in seeds}

    by_scoring = matched(world["scoring_listener"])
    by_translator = matched(world["translator_listener"])
    assert any(by_scoring[seed] != by_translator[seed] for seed in seeds), "the two listeners match alike: vacuous"
    english = diagnosed["englishes"]
    for seed in seeds:
        assert english["translator_matched_by_scoring_listener"][seed] == by_scoring[seed]
        assert english["translator_no_decline"][seed] == by_translator[seed]


def test_masked_mean_is_the_mean_of_the_selected_scores():
    # [seeds, rounds] scores and a mask picking 0.5, 2.0, 2.5, 3.0 -> (0.5 + 2.0 + 2.5 + 3.0) / 4 = 8.0 / 4 = 2.0
    scores = torch.tensor([[0.5, 1.5, 2.0], [4.0, 2.5, 3.0]])
    mask = torch.tensor([[True, False, True], [False, True, True]])
    result = diagnose_script._masked_mean(scores, mask)
    assert isinstance(result, float) and result == 2.0
    # a single selected value is itself, and nothing selected is None (not 0.0)
    assert diagnose_script._masked_mean(scores, torch.tensor([[False, False, False], [True, False, False]])) == 4.0
    assert diagnose_script._masked_mean(scores, torch.zeros_like(mask)) is None


# --- main on stored parts --------------------------------------------------------------------------------


@pytest.fixture
def stored_root(world, tmp_path, monkeypatch):
    """The world's parts saved as `neuralese messages train` would, with the records the loaders expect."""
    monkeypatch.setattr(commands, "current_settings", lambda: SETTINGS)
    monkeypatch.setattr(commands, "corpus_path", lambda: world["path"])
    root = tmp_path / "artifacts" / "messages"
    root.mkdir(parents=True)
    save_listener(
        root / "listener-translator.pt",
        world["translator_listener"],
        world["translator_vocabulary"],
        commands.listener_record("translator's listener", SETTINGS.translator_listener_seed, "A"),
    )
    save_listener(
        root / "listener-scoring.pt",
        world["scoring_listener"],
        world["scoring_vocabulary"],
        commands.listener_record("scoring listener", SETTINGS.scoring_listener_seed, "B"),
    )
    for seed, (speaker, listener) in world["agents"].items():
        save_agents(root / f"agents-seed{seed}.pt", speaker, listener, commands.agent_record(seed))
    save_translator(root / "translator.json", world["translator"], commands.translator_record(root))
    return root


def listing(root: Path):
    return sorted((str(p.relative_to(root)), p.stat().st_size, p.stat().st_mtime_ns) for p in root.rglob("*"))


def test_first_line_says_not_deciding(stored_root, capsys):
    assert diagnose_script.main(["--root", str(stored_root)]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == FIRST_LINE
    assert any("pools" in line for line in lines)


def test_diagnose_runs_at_the_pinned_thread_count(stored_root, monkeypatch):
    monkeypatch.setattr(commands, "current_settings", lambda: dataclasses.replace(SETTINGS, compute_threads=3))
    counts = []
    real = diagnose_script.match_chunks

    def spy(*args, **kwargs):
        counts.append(torch.get_num_threads())
        return real(*args, **kwargs)

    monkeypatch.setattr(diagnose_script, "match_chunks", spy)
    before = torch.get_num_threads()
    assert diagnose_script.main(["--root", str(stored_root)]) == 0
    assert counts and set(counts) == {3}
    assert torch.get_num_threads() == before


def test_diagnose_builds_contexts_single_threaded(world, monkeypatch):
    """The development contexts are built on one thread inside a run pinned to three, and the pin is restored.

    Oracle: `diagnose` pins `compute_threads` (3 here, so a run that forgot `single_thread()` would record 3, not 1)
    and builds the translate and transfer contexts of every development round under `single_thread()`; the caller's
    count is its own again afterwards. One call per round and kind: 2 * len(development rounds).
    """
    counts = []
    real = diagnose_script.round_contexts

    def spy(*args, **kwargs):
        counts.append(torch.get_num_threads())
        return real(*args, **kwargs)

    monkeypatch.setattr(diagnose_script, "round_contexts", spy)
    rounds = split_rounds(world["corpus"], "development")
    before = torch.get_num_threads()
    diagnose_script.diagnose(
        world["corpus"],
        world["translator"],
        world["translator_listener"],
        world["translator_vocabulary"],
        world["scoring_listener"],
        world["scoring_vocabulary"],
        world["agents"],
        settings=dataclasses.replace(SETTINGS, compute_threads=3),
    )
    assert len(counts) == 2 * len(rounds)
    assert set(counts) == {1}
    assert torch.get_num_threads() == before


def test_a_missing_out_folder_is_refused_before_any_work(stored_root, tmp_path, capsys, monkeypatch):
    def ran(*args, **kwargs):
        raise AssertionError("ran")

    monkeypatch.setattr(diagnose_script, "diagnose", ran)
    assert diagnose_script.main(["--root", str(stored_root), "--out", str(tmp_path / "missing" / "d.json")]) == 2
    assert "does not exist" in capsys.readouterr().err


def test_diagnose_writes_nothing_under_the_root(stored_root, tmp_path, capsys):
    before = listing(stored_root)
    out = tmp_path / "elsewhere" / "diagnose.json"
    out.parent.mkdir()
    assert diagnose_script.main(["--root", str(stored_root), "--out", str(out)]) == 0
    assert listing(stored_root) == before
    written = json.loads(out.read_text())
    assert written["label"] == "diagnostic, not deciding"
    assert set(written["scores"]) == {"scoring", "translator_listener"}


def test_an_out_path_under_the_root_is_refused(stored_root, capsys):
    before = listing(stored_root)
    assert diagnose_script.main(["--root", str(stored_root), "--out", str(stored_root / "scores" / "x.json")]) == 2
    assert listing(stored_root) == before
    assert capsys.readouterr().out == ""


def test_a_missing_part_is_a_one_line_error_and_writes_nothing(stored_root, capsys):
    (stored_root / "listener-scoring.pt").unlink()
    before = listing(stored_root)
    assert diagnose_script.main(["--root", str(stored_root)]) == 3
    captured = capsys.readouterr()
    assert captured.out == "" and "listener-scoring.pt" in captured.err and captured.err.count("\n") == 1
    assert listing(stored_root) == before
