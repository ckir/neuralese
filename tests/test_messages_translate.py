import inspect
import json
import math
from dataclasses import replace

import pytest
import torch

from neuralese.messages import translate
from neuralese.messages.agents import AgentListener, Speaker
from neuralese.messages.agents import agent_beliefs, train_agents
from neuralese.messages.contexts import Context, key_generator, round_contexts
from neuralese.messages.corpus import Round, build_inventory, load_corpus, split_rounds
from neuralese.messages.items import agent_picks, item_scores, speaker_messages
from neuralese.messages.listener import HumanListener, Vocabulary, beliefs, train_listener
from neuralese.messages.translate import (
    Match,
    best_matches,
    calibrate,
    choose_threshold,
    divergence,
    translate_vector,
    youden_cutoff,
)
from neuralese.scoring.controls import random_direction_like, unrelated
from tests.messages_corpus import tiny_settings, write_corpus

F64 = {"dtype": torch.float64}
SETTINGS = tiny_settings()
CONDITIONS = ("far", "split", "close")


def kl(agent, human):
    return sum(a * (math.log(a) - math.log(h)) for a, h in zip(agent, human))


def test_divergence_is_kl_agent_to_human():
    p_agent = torch.tensor([[[0.5, 0.25, 0.25], [0.2, 0.3, 0.5]]], **F64)  # N=1, K=2
    p_human = torch.tensor(
        [
            [
                [[0.25, 0.25, 0.5], [0.5, 0.25, 0.25]],  # context 0: description 0, description 1
                [[0.2, 0.2, 0.6], [0.1, 0.1, 0.8]],  # context 1: description 0, description 1
            ]
        ],
        **F64,
    )
    got = divergence(p_agent, p_human)
    assert got.shape == (1, 2)
    first = 0.5 * (kl([0.5, 0.25, 0.25], [0.25, 0.25, 0.5]) + kl([0.2, 0.3, 0.5], [0.2, 0.2, 0.6]))
    second = 0.5 * (0.0 + kl([0.2, 0.3, 0.5], [0.1, 0.1, 0.8]))  # an identical context costs nothing
    assert got[0, 0].item() == pytest.approx(first, abs=1e-9)
    assert got[0, 1].item() == pytest.approx(second, abs=1e-9)
    assert second == pytest.approx(0.5 * (0.2 * math.log(2) + 0.3 * math.log(3) + 0.5 * math.log(0.625)), abs=1e-12)


def test_divergence_is_not_symmetric_and_is_zero_for_equal_beliefs():
    p = torch.tensor([[[0.7, 0.2, 0.1]]], **F64)
    q = torch.tensor([[[[0.3, 0.3, 0.4]]]], **F64)
    forward = divergence(p, q)[0, 0].item()
    backward = divergence(q[:, :, 0, :], p[:, :, None, :])[0, 0].item()
    assert forward == pytest.approx(kl([0.7, 0.2, 0.1], [0.3, 0.3, 0.4]), abs=1e-9)
    assert backward == pytest.approx(kl([0.3, 0.3, 0.4], [0.7, 0.2, 0.1]), abs=1e-9)
    assert forward != pytest.approx(backward, abs=1e-3)
    assert divergence(p, p[:, :, None, :])[0, 0].item() == pytest.approx(0.0, abs=1e-12)


def test_divergence_over_more_than_one_chunk_matches_the_plain_formula():
    generator = torch.Generator().manual_seed(7)
    n, k, v = 600, 3, 5  # three chunks of up to 256 rows, the last a short one
    p_agent = torch.rand(n, k, 3, generator=generator, **F64) + 0.05
    p_agent = p_agent / p_agent.sum(-1, keepdim=True)
    p_human = torch.rand(n, k, v, 3, generator=generator, **F64) + 0.05
    p_human = p_human / p_human.sum(-1, keepdim=True)
    plain = (p_agent[:, :, None, :] * (p_agent[:, :, None, :].log() - p_human.log())).sum(-1).mean(1)
    got = divergence(p_agent, p_human)
    assert got.shape == (n, v)
    assert torch.allclose(got, plain, atol=1e-12)
    assert got.min() >= 0


def test_best_match_ties_go_to_the_most_common():
    values, indices = best_matches(torch.tensor([[0.5, 0.2, 0.2, 0.9], [0.1, 0.1, 0.1, 0.1], [0.3, 0.4, 0.1, 0.1]]))
    assert indices.tolist() == [1, 0, 2]  # the lower index is the more common description
    assert values.tolist() == pytest.approx([0.2, 0.1, 0.1])
    assert values.shape == indices.shape == (3,)


def test_best_match_of_a_single_description():
    values, indices = best_matches(torch.tensor([[0.4], [0.2]]))
    assert indices.tolist() == [0, 0] and values.tolist() == pytest.approx([0.4, 0.2])


def test_youden_cutoff():
    result = youden_cutoff(torch.tensor([0.1, 0.2], **F64), torch.tensor([0.5, 0.6], **F64))
    assert result == 0.2
    assert type(result) is float
    # overlapping: J = .25 at .1, 0 at .15, .25 at .2, .5 at .4, .25 at .5, 0 at .6, .25 at .7, 0 at .8
    assert youden_cutoff(torch.tensor([0.1, 0.2, 0.4, 0.7], **F64), torch.tensor([0.15, 0.5, 0.6, 0.8], **F64)) == 0.4
    # a tie: J is 1/3 at .1, .3 and .5 and 0 elsewhere, so the largest of them wins (thirds are not exact in floating point)
    assert youden_cutoff(torch.tensor([0.1, 0.3, 0.5], **F64), torch.tensor([0.2, 0.4, 0.6], **F64)) == 0.5
    # controls closer than the real values: no cut-off separates them, J is best (0) at the largest value
    assert youden_cutoff(torch.tensor([0.5, 0.6], **F64), torch.tensor([0.1, 0.2], **F64)) == 0.6


def test_youden_cutoff_uses_the_distinct_values_of_both_and_counts_repeats():
    # real 0.3 twice and 0.9 once; controls 0.3 once and 0.5 twice. J(.3) = 2/3 - 1/3, J(.5) = 2/3 - 1, J(.9) = 0
    assert youden_cutoff(torch.tensor([0.3, 0.3, 0.9], **F64), torch.tensor([0.3, 0.5, 0.5], **F64)) == 0.3
    # a cut-off is a value of the input and is accepted at equality: a real value equal to it is not above it
    cutoff = youden_cutoff(torch.tensor([0.25, 0.25], **F64), torch.tensor([0.75], **F64))
    assert cutoff == 0.25


def test_youden_cutoff_needs_both_samples():
    with pytest.raises(ValueError):
        youden_cutoff(torch.tensor([], **F64), torch.tensor([0.1], **F64))
    with pytest.raises(ValueError):
        youden_cutoff(torch.tensor([0.1], **F64), torch.tensor([], **F64))


def test_youden_cutoff_weights_unequal_sample_sizes():
    # real [0.1, 0.2] (n=2), controls [0.15]*3 + [0.5]*3 (n=6); J(tau) = mean(real <= tau) - mean(controls <= tau)
    # tau 0.1: 1/2 - 0/6 = 1/2; tau 0.15: 1/2 - 3/6 = 0; tau 0.2: 2/2 - 3/6 = 1/2; tau 0.5: 2/2 - 6/6 = 0
    # 0.1 and 0.2 tie at J = 1/2 and a tie goes to the largest, so 0.2. (The raw count difference real_below -
    # controls_below is 1, -2, -1, -4 here and would pick 0.1.)
    real = torch.tensor([0.1, 0.2], **F64)
    controls = torch.tensor([0.15] * 3 + [0.5] * 3, **F64)
    assert youden_cutoff(real, controls) == 0.2


@pytest.mark.parametrize("where", ["real", "controls"])
def test_youden_cutoff_rejects_nan(where):
    real = torch.tensor([0.1, 0.2], **F64)
    controls = torch.tensor([0.5, 0.6], **F64)
    if where == "real":
        real = torch.tensor([0.1, math.nan], **F64)
    else:
        controls = torch.tensor([0.5, math.nan], **F64)
    with pytest.raises(ValueError, match="NaN"):
        youden_cutoff(real, controls)


# --- translate_vector -------------------------------------------------------------------------------

INVENTORY = ["red", "blue", "not red", "green"]
CONTEXTS = [
    Context(((0, 80, 50), (120, 80, 50), (240, 80, 50)), 0),
    Context(((10, 40, 50), (20, 90, 50), (200, 60, 50)), 2),
    Context(((300, 80, 50), (330, 20, 50), (60, 70, 50)), 1),
]


def untrained_models(seed: int = 3):
    torch.manual_seed(seed)
    vocabulary = Vocabulary.build(INVENTORY * 2, 1)
    return HumanListener(vocabulary, SETTINGS), vocabulary, AgentListener(SETTINGS)


def test_declined_exactly_when_closeness_above_cutoff():
    listener, vocabulary, agent = untrained_models()
    vector = torch.randn(SETTINGS.message_width)
    probe = translate_vector(vector, CONTEXTS, math.inf, agent, listener, vocabulary, INVENTORY, settings=SETTINGS)
    assert isinstance(probe, Match) and not probe.declined and probe.description in INVENTORY
    closeness = probe.closeness
    assert closeness > 0
    at = translate_vector(vector, CONTEXTS, closeness, agent, listener, vocabulary, INVENTORY, settings=SETTINGS)
    assert at == probe  # equal to the cut-off is accepted
    below = translate_vector(
        vector, CONTEXTS, closeness - 1e-9, agent, listener, vocabulary, INVENTORY, settings=SETTINGS
    )
    assert below.declined is True and below.description is None
    assert below.closeness == closeness  # the closeness is reported either way
    nothing = translate_vector(vector, CONTEXTS, -1.0, agent, listener, vocabulary, INVENTORY, settings=SETTINGS)
    assert nothing.declined and nothing.description is None


def test_translate_vector_picks_the_description_with_the_least_divergence():
    listener, vocabulary, agent = untrained_models(seed=11)
    vector = torch.randn(SETTINGS.message_width)
    colours = torch.tensor([[c.colours for c in CONTEXTS]])
    with torch.no_grad():
        p_agent = agent_beliefs(agent, vector[None], colours, floor=SETTINGS.probability_floor)[0]
        p_human = beliefs(listener, listener.encode_text(INVENTORY), colours, floor=SETTINGS.probability_floor)[0]
    by_hand = [
        sum(kl(p_agent[k].tolist(), p_human[k, v].tolist()) for k in range(len(CONTEXTS))) / len(CONTEXTS)
        for v in range(len(INVENTORY))
    ]
    match = translate_vector(vector, CONTEXTS, math.inf, agent, listener, vocabulary, INVENTORY, settings=SETTINGS)
    assert match.description == INVENTORY[min(range(len(by_hand)), key=by_hand.__getitem__)]
    assert match.closeness == pytest.approx(min(by_hand), abs=1e-5)


def test_translate_vector_runs_at_the_pinned_thread_count(monkeypatch):
    listener, vocabulary, agent = untrained_models(seed=11)
    vector = torch.randn(SETTINGS.message_width)
    counts = []
    real = translate.beliefs

    def spy(*args, **kwargs):
        counts.append(torch.get_num_threads())
        return real(*args, **kwargs)

    monkeypatch.setattr(translate, "beliefs", spy)
    before = torch.get_num_threads()
    settings = replace(SETTINGS, compute_threads=3)
    translate_vector(vector, CONTEXTS, math.inf, agent, listener, vocabulary, INVENTORY, settings=settings)
    assert set(counts) == {3}
    assert torch.get_num_threads() == before


def test_translate_vector_runs_in_inference_mode():
    listener, vocabulary, agent = untrained_models()
    modes = []
    real = listener.encode_colours

    def spy(colours):
        modes.append(torch.is_inference_mode_enabled())
        return real(colours)

    listener.encode_colours = spy
    translate_vector(
        torch.randn(SETTINGS.message_width), CONTEXTS, 1.0, agent, listener, vocabulary, INVENTORY, settings=SETTINGS
    )
    assert modes == [True]


def test_translate_vector_refuses_an_empty_inventory_or_no_contexts():
    listener, vocabulary, agent = untrained_models()
    vector = torch.randn(SETTINGS.message_width)
    with pytest.raises(ValueError, match="inventory"):
        translate_vector(vector, CONTEXTS, 1.0, agent, listener, vocabulary, [], settings=SETTINGS)
    with pytest.raises(ValueError, match="context"):
        translate_vector(vector, [], 1.0, agent, listener, vocabulary, INVENTORY, settings=SETTINGS)


def test_translate_vector_with_no_finite_closeness_raises_a_named_error_not_an_index_error():
    listener, vocabulary, agent = untrained_models()
    with torch.no_grad():
        agent.message_encoder[0].weight.fill_(1.0)  # the sum of the entries overflows float32: inf, then NaN beliefs
    huge = torch.full((SETTINGS.message_width,), 3e38)  # every entry is finite in float32
    with pytest.raises(translate.NoFiniteCloseness, match="no finite closeness"):
        translate_vector(huge, CONTEXTS, 1.0, agent, listener, vocabulary, INVENTORY, settings=SETTINGS)
    assert issubclass(translate.NoFiniteCloseness, ValueError)


# --- the choice of T --------------------------------------------------------------------------------


def row(threshold, declined, split, close):
    """A table row: `declined` is the declined share in far, split and close; `split` and `close` are (agree, target)."""
    return {
        "threshold": threshold,
        "declined": dict(zip(CONDITIONS, declined)),
        "scores": {
            "split": {"agree": split[0], "target": split[1]},
            "close": {"agree": close[0], "target": close[1]},
        },
    }


def test_calibrate_picks_feasible_t_by_minimum_of_four():
    table = [
        row(2, (0.1, 0.6, 0.2), (0.95, 0.95), (0.95, 0.95)),  # best scores, but declines 60% in split: infeasible
        row(3, (0.1, 0.2, 0.2), (0.7, 0.8), (0.5, 0.9)),  # minimum 0.5
        row(5, (0.5, 0.5, 0.5), (0.6, 0.65), (0.9, 0.55)),  # exactly the limit is feasible; minimum 0.55
        row(10, (0.0, 0.1, 0.0), (0.9, 0.9), (0.52, 0.99)),  # minimum 0.52
    ]
    assert choose_threshold(table, decline_limit=0.5) == (5, True)
    assert choose_threshold(table[:2], decline_limit=0.5) == (3, True)  # the infeasible one never wins on score
    # no feasible row: the smallest worst declined share wins, and feasible is False
    assert choose_threshold([table[0], row(7, (0.9, 0.1, 0.1), (1, 1), (1, 1))], decline_limit=0.5) == (2, False)


def test_the_minimum_of_the_four_is_not_the_mean_and_ties_go_to_the_larger_t():
    table = [
        row(3, (0, 0, 0), (0.9, 0.9), (0.9, 0.4)),  # mean 0.775, minimum 0.4
        row(5, (0, 0, 0), (0.5, 0.5), (0.5, 0.5)),  # mean 0.5, minimum 0.5
        row(10, (0, 0, 0), (0.5, 0.9), (0.9, 0.5)),  # minimum 0.5 again
    ]
    assert choose_threshold(table, decline_limit=0.5) == (10, True)
    assert choose_threshold(table[:2], decline_limit=0.5) == (5, True)


def test_the_far_scores_do_not_decide():
    table = [row(3, (0, 0, 0), (0.6, 0.6), (0.6, 0.6)), row(5, (0, 0, 0), (0.7, 0.7), (0.7, 0.7))]
    table[0]["scores"]["far"] = {"agree": 1.0, "target": 1.0}
    table[1]["scores"]["far"] = {"agree": 0.0, "target": 0.0}
    assert choose_threshold(table, decline_limit=0.5) == (5, True)


def test_an_infeasible_table_picks_the_smallest_largest_declined_share():
    table = [
        row(2, (0.9, 0.1, 0.1), (0.9, 0.9), (0.9, 0.9)),  # worst share 0.9
        row(3, (0.2, 0.6, 0.55), (0.1, 0.1), (0.1, 0.1)),  # worst share 0.6
        row(5, (0.2, 0.2, 0.7), (0.8, 0.8), (0.8, 0.8)),  # worst share 0.7
        row(10, (0.8, 0.2, 0.2), (0.8, 0.8), (0.8, 0.8)),  # worst share 0.8
    ]
    assert choose_threshold(table, decline_limit=0.5) == (3, False)


def test_an_infeasible_tie_goes_to_the_larger_t():
    table = [row(3, (0.7, 0.1, 0.1), (0, 0), (0, 0)), row(5, (0.1, 0.7, 0.1), (0, 0), (0, 0))]
    assert choose_threshold(table, decline_limit=0.5) == (5, False)


def test_choose_threshold_of_an_empty_table_is_an_error():
    with pytest.raises(ValueError):
        choose_threshold([], decline_limit=0.5)


# --- calibrate ---------------------------------------------------------------------------------------


def hand_rounds(count: int, *, game: str = "gx") -> list[Round]:
    """Rounds made by hand: three conditions in turn, a few repeated descriptions."""
    words = ("red", "blue", "not red", "green", "red red")
    return [
        Round(
            game,
            number,
            CONDITIONS[number % 3],
            (((number * 7) % 360, 80, 50), ((number * 13 + 100) % 360, 40, 50), ((number * 29 + 200) % 360, 60, 50)),
            number % 3,
            number % 3,
            True,
            words[number % len(words)],
        )
        for number in range(count)
    ]


def stub_contexts(monkeypatch, translate_k: int, transfer_k: int) -> list:
    """Replace the context generator with fixed contexts and record every call."""
    calls = []

    def fake(round_, kind, *, settings):
        calls.append((round_.game, round_.number, kind))
        pool = CONTEXTS * 3
        return pool[: translate_k if kind == "translate" else transfer_k]

    monkeypatch.setattr(translate, "round_contexts", fake)
    return calls


def test_human_beliefs_are_computed_once_per_round_and_context(monkeypatch):
    settings = replace(SETTINGS, translate_contexts=2, transfer_contexts=3, inventory_grid=(1, 2, 3))
    development = hand_rounds(300)  # two chunks of rows: 256 and 44
    half_a = hand_rounds(40, game="ga") + hand_rounds(40, game="gb")  # every description is used well over 3 times
    stub_contexts(monkeypatch, 2, 3)
    torch.manual_seed(4)
    vocabulary = Vocabulary.build([r.description for r in half_a], 1)
    listener = HumanListener(vocabulary, settings)
    agents = {seed: (Speaker(settings), AgentListener(settings)) for seed in (0, 1, 2)}
    shapes, modes = [], []
    real = listener.encode_colours

    def spy(colours):
        shapes.append(tuple(colours.shape))
        modes.append(torch.is_inference_mode_enabled())
        return real(colours)

    listener.encode_colours = spy
    result = calibrate(development, agents, listener, vocabulary, half_a, half_a, settings=settings)
    translate_shapes = [shape for shape in shapes if shape[1:] == (2, 3, 3)]  # K = 2 is the translate contexts here
    # one call per chunk of 256 rounds: not one per seed (3), vector kind (3: real, random, unrelated) or T (3)
    assert sorted(shape[0] for shape in translate_shapes) == [44, 256]
    assert all(modes)
    assert {"threshold", "inventory", "cutoffs", "feasible", "table", "direct_k"} == set(result)


def test_calibrate_runs_at_the_pinned_thread_count(monkeypatch):
    settings = replace(SETTINGS, translate_contexts=2, transfer_contexts=3, inventory_grid=(1, 2, 3), compute_threads=3)
    development = hand_rounds(300)
    half_a = hand_rounds(40, game="ga") + hand_rounds(40, game="gb")
    stub_contexts(monkeypatch, 2, 3)
    torch.manual_seed(4)
    vocabulary = Vocabulary.build([r.description for r in half_a], 1)
    listener = HumanListener(vocabulary, settings)
    agents = {seed: (Speaker(settings), AgentListener(settings)) for seed in (0, 1, 2)}
    counts = []
    real = listener.encode_colours

    def spy(colours):
        counts.append(torch.get_num_threads())
        return real(colours)

    listener.encode_colours = spy
    before = torch.get_num_threads()
    calibrate(development, agents, listener, vocabulary, half_a, half_a, settings=settings)
    assert set(counts) == {3}
    assert torch.get_num_threads() == before


def test_calibrate_builds_contexts_single_threaded(monkeypatch):
    # compute_threads=3 pins the whole run at 3 threads, but the contexts are built by tiny draws that must run at
    # exactly 1 (`single_thread`); the caller's count is back afterwards.
    settings = replace(SETTINGS, inventory_grid=(1, 2), compute_threads=3)
    development = hand_rounds(30)
    half_a = hand_rounds(30, game="ga")
    counts = []

    def fake(round_, kind, *, settings):
        counts.append(torch.get_num_threads())
        return CONTEXTS * 3

    monkeypatch.setattr(translate, "round_contexts", fake)
    torch.manual_seed(4)
    vocabulary = Vocabulary.build([r.description for r in half_a], 1)
    agents = {seed: (Speaker(settings), AgentListener(settings)) for seed in (0, 1, 2)}
    before = torch.get_num_threads()
    calibrate(development, agents, HumanListener(vocabulary, settings), vocabulary, half_a, half_a, settings=settings)
    assert len(counts) == 2 * len(development)  # one translate and one transfer call per development round
    assert set(counts) == {1}
    assert torch.get_num_threads() == before


def test_every_round_has_its_contexts_generated_once(monkeypatch):
    settings = replace(SETTINGS, inventory_grid=(1, 2))
    development = hand_rounds(30)
    half_a = hand_rounds(30, game="ga")
    calls = stub_contexts(monkeypatch, 3, 3)
    torch.manual_seed(4)
    vocabulary = Vocabulary.build([r.description for r in half_a], 1)
    agents = {seed: (Speaker(settings), AgentListener(settings)) for seed in (0, 1, 2)}
    calibrate(development, agents, HumanListener(vocabulary, settings), vocabulary, half_a, half_a, settings=settings)
    assert sorted(calls) == sorted((r.game, r.number, kind) for r in development for kind in ("translate", "transfer"))


def test_a_threshold_whose_inventory_is_not_a_prefix_of_the_smallest_is_refused(monkeypatch):
    settings = replace(SETTINGS, inventory_grid=(1, 2))
    development, half_a = hand_rounds(30), hand_rounds(30, game="ga")
    stub_contexts(monkeypatch, 3, 3)
    monkeypatch.setattr(translate, "build_inventory", lambda rounds, t: ["red", "blue"] if t == 1 else ["blue"])
    vocabulary = Vocabulary.build(["red", "blue"], 1)
    agents = {0: (Speaker(settings), AgentListener(settings))}
    with pytest.raises(ValueError, match="prefix"):
        calibrate(
            development, agents, HumanListener(vocabulary, settings), vocabulary, half_a, half_a, settings=settings
        )


def test_calibrate_has_no_parameter_for_the_scoring_listener():
    assert list(inspect.signature(calibrate).parameters) == [
        "dev_rounds",
        "agents",
        "listener",
        "vocabulary",
        "half_a_rounds",
        "train_rounds",
        "settings",
    ]


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    corpus = load_corpus(write_corpus(tmp_path_factory.mktemp("corpus") / "corpus.csv", games_per_part=4))
    half_a = split_rounds(corpus, "train", half="A")
    training = split_rounds(corpus, "train")
    development = split_rounds(corpus, "development")
    listener, vocabulary = train_listener(half_a, seed=10, settings=SETTINGS)
    agents = {seed: train_agents(training, seed=seed, settings=SETTINGS) for seed in (0, 1, 2)}
    return {
        "half_a": half_a,
        "training": training,
        "development": development,
        "listener": listener,
        "vocabulary": vocabulary,
        "agents": agents,
    }


@pytest.fixture(scope="module")
def calibrated(trained):
    """One real calibrate run on the synthetic corpus, with the control generators recorded."""
    seen = {"random": [], "unrelated": []}

    def record(kind, real):
        def wrapper(vectors, *, generator):
            seen[kind].append((generator.initial_seed(), vectors.clone()))
            return real(vectors, generator=generator)

        return wrapper

    patch = pytest.MonkeyPatch()
    patch.setattr(translate, "random_direction_like", record("random", random_direction_like))
    patch.setattr(translate, "unrelated", record("unrelated", unrelated))
    try:
        result = calibrate(
            trained["development"],
            trained["agents"],
            trained["listener"],
            trained["vocabulary"],
            trained["half_a"],
            trained["training"],
            settings=SETTINGS,
        )
    finally:
        patch.undo()
    return result, seen


def test_calibrate_result_has_the_specified_keys_and_is_plain_json(calibrated, trained):
    result, _ = calibrated
    assert set(result) == {"threshold", "inventory", "cutoffs", "feasible", "table", "direct_k"}
    assert set(result["cutoffs"]) == {"far", "split", "close"}
    assert [entry["threshold"] for entry in result["table"]] == list(SETTINGS.inventory_grid)
    assert result["threshold"] in SETTINGS.inventory_grid
    assert result["inventory"] == build_inventory(trained["half_a"], result["threshold"])
    assert json.loads(json.dumps(result)) == result
    chosen = next(entry for entry in result["table"] if entry["threshold"] == result["threshold"])
    assert result["cutoffs"] == chosen["cutoffs"]
    assert choose_threshold(result["table"], decline_limit=SETTINGS.decline_limit) == (
        result["threshold"],
        result["feasible"],
    )
    assert all(type(value) is float for value in result["cutoffs"].values())


def test_calibrate_table_rows_hold_cutoffs_declined_shares_scores_and_control_acceptance(calibrated):
    result, _ = calibrated
    for entry in result["table"]:
        assert set(entry["cutoffs"]) == set(entry["declined"]) == {"far", "split", "close"}
        assert set(entry["scores"]) == {"far", "split", "close"}
        for scores in entry["scores"].values():
            assert set(scores) == {"agree", "target"}
            assert all(0.0 <= value <= 1.0 for value in scores.values())
        assert all(0.0 <= share <= 1.0 for share in entry["declined"].values())
        assert set(entry["accepted"]) == {"random_direction", "unrelated"}
        for shares in entry["accepted"].values():
            assert set(shares) == {"far", "split", "close"}
        assert entry["inventory_size"] > 0


def test_the_control_generators_are_keyed_by_seed_and_condition(calibrated, trained):
    _, seen = calibrated
    development = trained["development"]
    expected = {}
    for seed, (speaker, _) in trained["agents"].items():
        messages = speaker_messages(speaker, development)
        for condition in CONDITIONS:
            rows = [i for i, r in enumerate(development) if r.condition == condition]  # corpus order
            expected[(seed, condition)] = messages[rows]
    for kind, label in (("random", "random-direction"), ("unrelated", "unrelated")):
        assert len(seen[kind]) == len(expected)
        by_key = {initial: vectors for initial, vectors in seen[kind]}
        for (seed, condition), messages in expected.items():
            initial = key_generator(f"{label}:{seed}:{condition}").initial_seed()
            assert torch.equal(by_key[initial], messages), (label, seed, condition)


def test_calibrate_matches_a_round_by_round_recomputation(calibrated, trained):
    """Redo every figure of every table row from the per-round functions alone."""
    result, _ = calibrated
    development, listener, vocabulary = trained["development"], trained["listener"], trained["vocabulary"]
    translate_contexts = [round_contexts(r, "translate", settings=SETTINGS) for r in development]
    transfer_contexts = [round_contexts(r, "transfer", settings=SETTINGS) for r in development]
    rows_of = {c: [i for i, r in enumerate(development) if r.condition == c] for c in CONDITIONS}
    for entry in result["table"]:
        inventory = build_inventory(trained["half_a"], entry["threshold"])
        assert entry["inventory_size"] == len(inventory)
        real = {c: [] for c in CONDITIONS}
        random = {c: [] for c in CONDITIONS}
        other = {c: [] for c in CONDITIONS}
        matches = {}
        for seed, (speaker, agent) in trained["agents"].items():
            messages = speaker_messages(speaker, development)
            for condition in CONDITIONS:
                rows = rows_of[condition]
                vectors = {
                    "real": messages[rows],
                    "random": random_direction_like(
                        messages[rows], generator=key_generator(f"random-direction:{seed}:{condition}")
                    ),
                    "other": unrelated(messages[rows], generator=key_generator(f"unrelated:{seed}:{condition}")),
                }
                for kind, store in (("real", real), ("random", random), ("other", other)):
                    found = [
                        translate_vector(
                            vectors[kind][j],
                            translate_contexts[i],
                            math.inf,
                            agent,
                            listener,
                            vocabulary,
                            inventory,
                            settings=SETTINGS,
                        )
                        for j, i in enumerate(rows)
                    ]
                    store[condition] += [match.closeness for match in found]
                    if kind == "real":
                        matches[(seed, condition)] = found
        cutoffs = {
            c: youden_cutoff(torch.tensor(real[c], **F64), torch.tensor(random[c] + other[c], **F64))
            for c in CONDITIONS
        }
        cutoff_of = entry["cutoffs"]
        for c in CONDITIONS:
            assert cutoff_of[c] == pytest.approx(cutoffs[c], abs=1e-5)
            # A cut-off is one of the observed values, and a value computed alone differs from the same value
            # computed in a batch by float32 noise (about 1e-7), so the comparisons carry a margin of 1e-6.
            assert entry["declined"][c] == pytest.approx(sum(v > cutoff_of[c] + 1e-6 for v in real[c]) / len(real[c]))
            assert entry["accepted"]["random_direction"][c] == pytest.approx(
                sum(v <= cutoff_of[c] + 1e-6 for v in random[c]) / len(random[c])
            )
            assert entry["accepted"]["unrelated"][c] == pytest.approx(
                sum(v <= cutoff_of[c] + 1e-6 for v in other[c]) / len(other[c])
            )
        for condition in CONDITIONS:
            agree, target = [], []
            for seed, (speaker, agent) in trained["agents"].items():
                rows = rows_of[condition]
                english = [
                    None if match.closeness > cutoff_of[condition] + 1e-6 else match.description
                    for match in matches[(seed, condition)]
                ]
                contexts = [transfer_contexts[i] for i in rows]
                picks = agent_picks(agent, speaker_messages(speaker, development)[rows], contexts)
                scored = item_scores(english, picks, contexts, listener, vocabulary)
                agree += scored["agree"].tolist()
                target += scored["target"].tolist()
            assert entry["scores"][condition]["agree"] == pytest.approx(sum(agree) / len(agree), abs=1e-6)
            assert entry["scores"][condition]["target"] == pytest.approx(sum(target) / len(target), abs=1e-6)


# --- the pieces calibrate shares with scoring ---------------------------------------------------------


def test_condition_rows_are_the_rounds_of_each_condition_in_corpus_order():
    rounds = hand_rounds(10)
    rows = translate.condition_rows(rounds)
    assert list(rows) == list(CONDITIONS)
    for condition in CONDITIONS:
        assert rows[condition].tolist() == [i for i, r in enumerate(rounds) if r.condition == condition]


def test_seed_vectors_are_the_real_messages_and_the_two_controls_keyed_by_seed_and_condition():
    rounds = hand_rounds(12)
    speaker = Speaker(SETTINGS)
    torch.manual_seed(5)
    rows_of = translate.condition_rows(rounds)
    made = translate.seed_vectors(speaker, rounds, 2, rows_of)
    real = speaker_messages(speaker, rounds)
    assert list(made) == ["real", "random_direction", "unrelated"]
    assert torch.equal(made["real"], real)
    for condition, rows in rows_of.items():
        direction = random_direction_like(real[rows], generator=key_generator(f"random-direction:2:{condition}"))
        assert torch.equal(made["random_direction"][rows], direction)
        assert torch.equal(
            made["unrelated"][rows], unrelated(real[rows], generator=key_generator(f"unrelated:2:{condition}"))
        )


def test_match_chunks_equals_the_plain_computation_for_every_prefix_and_chunk():
    torch.manual_seed(6)
    settings = replace(SETTINGS, inventory_grid=(1, 2))
    rounds = hand_rounds(300)  # two chunks of rows: 256 and 44
    inventory = ["red", "blue", "not red", "green", "red red"]
    vocabulary = Vocabulary.build(inventory * 2, 1)
    listener = HumanListener(vocabulary, settings)
    agents = {seed: (Speaker(settings), AgentListener(settings)) for seed in (0, 1)}
    rows_of = translate.condition_rows(rounds)
    vectors = {seed: translate.seed_vectors(agents[seed][0], rounds, seed, rows_of) for seed in agents}
    colours = torch.tensor([[context.colours for context in [Context(r.colours, r.target)] * 2] for r in rounds])
    text = listener.encode_text(inventory)
    best, chosen = translate.match_chunks(
        listener, text, agents, vectors, colours, {"short": 3, "long": 5}, floor=settings.probability_floor
    )
    assert set(best) == set(chosen) == {"short", "long"}
    for key, size in (("short", 3), ("long", 5)):
        for seed in agents:
            for kind in translate.KINDS:
                assert best[key][seed][kind].shape == chosen[key][seed][kind].shape == (300,)
                for start in range(0, 300, translate.CHUNK):
                    part = slice(start, start + translate.CHUNK)
                    p_human = beliefs(listener, text, colours[part], floor=settings.probability_floor)
                    p_agent = agent_beliefs(
                        agents[seed][1], vectors[seed][kind][part], colours[part], floor=settings.probability_floor
                    )
                    values, indices = translate.best_matches(translate.divergence(p_agent, p_human)[:, :size])
                    assert torch.equal(best[key][seed][kind][part], values)
                    assert torch.equal(chosen[key][seed][kind][part], indices)


def test_direct_k_scores_each_seeds_candidates_against_that_seeds_picks(monkeypatch):
    seeds = (0, 1, 2)
    picks = {seed: torch.full((4, 1), seed) for seed in seeds}
    asked = []

    def spy(english, agent_pick, contexts, listener, vocabulary):
        asked.append((english, agent_pick))
        return {measure: torch.zeros(4) for measure in translate.MEASURES}

    monkeypatch.setattr(translate, "direct_pool", lambda train_rounds, speaker: speaker)  # the pool names its seed
    monkeypatch.setattr(translate, "neighbours", lambda pool, messages, k: (pool, messages))
    monkeypatch.setattr(translate, "vote", lambda pool, similarities, indices, k: (similarities, k))
    monkeypatch.setattr(translate, "item_scores", spy)
    translate._choose_direct_k(
        [],
        {seed: (seed, None) for seed in seeds},
        {seed: {"real": seed} for seed in seeds},
        picks,
        {condition: torch.arange(4) for condition in CONDITIONS},
        [],
        None,
        None,
        SETTINGS,
    )
    assert len(asked) == len(seeds) * len(set(SETTINGS.k_grid))
    for (seed, _), pick in asked:
        assert pick is picks[seed]
