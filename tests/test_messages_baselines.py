import inspect
import random
from collections import Counter
from dataclasses import fields, replace

import pytest
import torch

from neuralese.messages import baselines, translate
from neuralese.messages.agents import AgentListener, Speaker
from neuralese.messages.baselines import (
    NO_MESSAGE,
    DirectPool,
    direct,
    direct_pool,
    human_reference,
    neighbours,
    random_descriptions,
)
from neuralese.messages.contexts import key_generator
from neuralese.messages.corpus import Round, half_of
from neuralese.messages.items import speaker_messages
from neuralese.messages.listener import HumanListener, Vocabulary
from neuralese.messages.translate import calibrate, choose_direct_k
from neuralese.scoring.splits import split_of
from tests.messages_corpus import tiny_settings
from tests.test_messages_translate import hand_rounds, stub_contexts

SETTINGS = tiny_settings()


def make_round(game: str, number: int, description: str, *, correct: bool = True, condition: str = "far") -> Round:
    colours = ((10, 80, 50), (130, 80, 50), (250, 80, 50))
    return Round(game, number, condition, colours, 0, 0 if correct else 1, correct, description)


# --- random description --------------------------------------------------------------------------------------


def test_random_descriptions_are_keyed_and_from_the_inventory():
    inventory = ["red", "blue", "not red", "green", "dark teal"]
    rounds = [make_round(f"g{n % 4}", n, "x") for n in range(40)]
    drawn = random_descriptions(rounds, inventory)
    assert len(drawn) == len(rounds) and all(text in inventory for text in drawn)
    for round_, text in zip(rounds, drawn, strict=True):
        generator = key_generator(f"random:{round_.game}:{round_.number}")
        assert text == inventory[int(torch.randint(len(inventory), (1,), generator=generator))]
    assert len(set(drawn)) > 1  # not one description for every round
    # keyed by the round, not by its place in the list or by the other rounds: the same for every seed and every call
    assert random_descriptions(rounds, inventory) == drawn
    assert random_descriptions(rounds[::-1], inventory) == drawn[::-1]
    assert random_descriptions(rounds[7:8], inventory) == drawn[7:8]
    assert random_descriptions([], inventory) == []


def test_random_descriptions_need_an_inventory():
    with pytest.raises(ValueError, match="inventory"):
        random_descriptions([make_round("g", 1, "x")], [])
    assert list(inspect.signature(random_descriptions).parameters) == [
        "rounds",
        "inventory",
    ]  # no seed: same for every seed


# --- direct --------------------------------------------------------------------------------------------------


def pool_of(vectors, descriptions) -> DirectPool:
    return DirectPool(torch.tensor(vectors, dtype=torch.float32), tuple(descriptions))


def test_direct_pool_holds_the_specified_fields():
    assert [(f.name) for f in fields(DirectPool)] == ["vectors", "descriptions"]
    pool = pool_of([[1.0, 0.0]], ["a"])
    with pytest.raises(AttributeError):
        pool.vectors = torch.zeros(1, 2)  # frozen


def test_direct_votes_and_tie_breaks():
    # constructed pool: majority wins; 1-1 tie goes to the nearer neighbour's description
    pool = pool_of(
        [[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.1, 0.9], [-1.0, 0.0]],
        ["a", "b", "a", "b", "c"],
    )
    near_a_axis = torch.tensor([[1.0, 0.0]])  # cosine to the pool: a 1.0, b 0.994, b 0.110, a 0.0, c -1.0
    assert direct(pool, near_a_axis, 1) == ["a"]
    assert direct(pool, near_a_axis, 2) == ["a"]  # a and b one vote each: a's best neighbour is the nearer
    near_b = torch.tensor([[0.9, 0.1]])  # its own vector is in the pool as the nearest, a "b"
    assert direct(pool, near_b, 2) == ["b"]  # 1-1 again: b's neighbour (1.0) is nearer than a's (0.994)
    # majority: three neighbours, two "a" and one "b", though the nearest is the "b"
    majority = pool_of([[1.0, 0.0], [0.8, 0.6], [0.6, 0.8], [-1.0, 0.0]], ["b", "a", "a", "c"])
    query = torch.tensor([[1.0, 0.0]])
    assert direct(majority, query, 1) == ["b"]
    assert direct(majority, query, 3) == ["a"]  # 2 votes beat 1, whatever the nearest
    # equal votes and equal best similarity: the alphabetically first
    equal = pool_of([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]], ["b", "a", "c"])
    assert direct(equal, torch.tensor([[1.0, 0.0]]), 2) == ["a"]
    assert direct(equal, torch.tensor([[1.0, 0.0]]), 3) == ["a"]
    # cosine, not a dot product: length does not matter
    long = pool_of([[10.0, 0.0], [0.0, 0.5]], ["x", "y"])
    assert direct(long, torch.tensor([[0.0, 3.0]]), 1) == ["y"]
    # a k beyond the pool reads the whole pool; one query per answer, in order
    assert direct(long, torch.tensor([[1.0, 0.0], [0.0, 1.0]]), 50) == ["x", "y"]  # 1-1 on votes: nearer neighbour
    assert direct(long, torch.tensor([[0.0, 1.0], [1.0, 0.0]]), 1) == ["y", "x"]
    assert direct(long, torch.zeros(0, 2), 1) == []


def reference_vote(pool: DirectPool, query: torch.Tensor, k: int) -> str:
    """The rule written plainly: most votes, then the best neighbour's similarity, then alphabetical."""

    def unit(v):
        return v / v.norm().clamp_min(1e-12)

    similarity = [float(unit(v) @ unit(query)) for v in pool.vectors]
    order = sorted(range(len(similarity)), key=lambda i: (-similarity[i], i))[:k]
    votes, best = Counter(), {}
    for i in order:
        votes[pool.descriptions[i]] += 1
        best.setdefault(pool.descriptions[i], similarity[i])
    return min(votes, key=lambda d: (-votes[d], -best[d], d))


def duplicated_pool(seed: int = 0, size: int = 40) -> DirectPool:
    """A pool with exactly repeated vectors under different descriptions, so equal similarities straddle every k."""
    generator = torch.Generator().manual_seed(seed)
    base = torch.randn(size // 4, 3, generator=generator)
    vectors = base.repeat(4, 1)  # every vector four times
    words = random.Random(seed).choices("abcdef", k=size)
    return DirectPool(vectors, tuple(words))


def test_direct_matches_a_plain_reference_even_with_equal_similarities(monkeypatch):
    monkeypatch.setattr(baselines, "CHUNK", 7)  # several chunks of queries
    pool = duplicated_pool()
    queries = torch.cat([pool.vectors[:5], torch.randn(20, 3, generator=torch.Generator().manual_seed(2))])
    for k in (1, 2, 3, 4, 5, 8, 20, 50):
        assert direct(pool, queries, k) == [reference_vote(pool, q, k) for q in queries], k


def test_neighbours_for_the_largest_k_hold_the_neighbours_of_every_smaller_k(monkeypatch):
    """Equal similarities break by pool order, so the top-k list is a prefix of the top-kmax list."""
    monkeypatch.setattr(baselines, "CHUNK", 5)
    pool = duplicated_pool(1)
    queries = torch.cat([pool.vectors[:6], torch.randn(9, 3, generator=torch.Generator().manual_seed(5))])
    big_sim, big_idx = neighbours(pool, queries, 12)
    for k in (1, 2, 3, 4, 5, 7, 12):
        sim, idx = neighbours(pool, queries, k)
        assert torch.equal(idx, big_idx[:, :k]) and torch.equal(sim, big_sim[:, :k]), k
    assert neighbours(pool, queries, 500)[1].shape == (15, len(pool.descriptions))  # k beyond the pool reads it all
    assert (big_sim[:, :-1] >= big_sim[:, 1:]).all()  # most similar first
    for k in (1, 3, 12):  # voting from the shared neighbours is voting from scratch
        assert baselines.vote(pool, big_sim, big_idx, k) == direct(pool, queries, k)


def test_vote_spans_several_chunks(monkeypatch):
    """`vote` handles _VOTE_CHUNK rows at a time: every row gets a winner, including the rows after the first chunk."""
    monkeypatch.setattr(baselines, "_VOTE_CHUNK", 2)  # 5 rows are three chunks: 2 + 2 + 1
    # Hand derivation, k=1 (the winner is the description of the single nearest pool message by cosine):
    # pool messages b=(1,0), a=(0.8,0.6), a=(0.6,0.8), c=(-1,0). Queries and their nearest message:
    #   (1,0) -> b (cos 1.0);  (0.8,0.6) -> a (the pool's own, 1.0);  (0.6,0.8) -> a (own, 1.0);
    #   (-1,0) -> c (own, 1.0);  (1,0) -> b again.
    pool = pool_of([[1.0, 0.0], [0.8, 0.6], [0.6, 0.8], [-1.0, 0.0]], ["b", "a", "a", "c"])
    queries = torch.tensor([[1.0, 0.0], [0.8, 0.6], [0.6, 0.8], [-1.0, 0.0], [1.0, 0.0]])
    expected = ["b", "a", "a", "c", "b"]
    assert direct(pool, queries, 1) == expected
    # k=3 for the query (-1,0) in the last-but-one row (second chunk): neighbours c (1.0), a (-0.6), a (-0.8):
    # "a" has 2 votes against c's 1, so "a" wins whatever the nearest is.
    assert direct(pool, queries, 3)[3] == "a"
    # the last row alone sits in the third chunk: one winner for it, the same as when it is the only query
    assert direct(pool, queries[4:], 1) == ["b"]
    # the same call with the default chunk gives the same winners
    monkeypatch.setattr(baselines, "_VOTE_CHUNK", 1024)
    assert direct(pool, queries, 1) == expected


def test_direct_runs_in_inference_mode_and_checks_its_arguments():
    pool = pool_of([[1.0, 0.0], [0.0, 1.0]], ["a", "b"])
    seen = []
    real = baselines.neighbours

    def spy(*args, **kwargs):
        seen.append(torch.is_inference_mode_enabled())
        return real(*args, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(baselines, "neighbours", spy)
        direct(pool, torch.tensor([[1.0, 0.0]]), 1)
    assert seen == [True]
    with pytest.raises(ValueError, match="k"):
        direct(pool, torch.tensor([[1.0, 0.0]]), 0)
    with pytest.raises(ValueError, match="width"):
        direct(pool, torch.tensor([[1.0, 0.0, 0.0]]), 1)
    with pytest.raises(ValueError, match="empty"):
        direct(DirectPool(torch.zeros(0, 2), ()), torch.tensor([[1.0, 0.0]]), 1)


def test_direct_pool_uses_only_human_correct_training_rounds():
    rounds = [
        make_round("ga", 1, "red"),
        make_round("ga", 2, "blue", correct=False),
        make_round("gb", 1, "green"),
        make_round("gb", 2, "red", correct=False),
        make_round("gb", 3, "dark teal"),
    ]
    torch.manual_seed(1)
    speaker = Speaker(SETTINGS)
    pool = direct_pool(rounds, speaker)
    kept = [r for r in rounds if r.human_correct]
    assert isinstance(pool, DirectPool)
    assert pool.descriptions == ("red", "green", "dark teal")
    assert pool.vectors.shape == (3, SETTINGS.message_width)
    # the speaker was given each round's colours in the keyed `speaker:` order: the same vectors as speaker_messages
    assert torch.equal(pool.vectors, speaker_messages(speaker, kept))
    with pytest.raises(ValueError, match="human-correct"):
        direct_pool([make_round("ga", 1, "red", correct=False)], speaker)
    with pytest.raises(ValueError, match="human-correct"):
        direct_pool([], speaker)


# --- no message and the human reference ---------------------------------------------------------------------


def test_no_message_is_a_third():
    assert NO_MESSAGE == 1.0 / 3.0 and isinstance(NO_MESSAGE, float)


def test_human_reference_is_each_rounds_own_description():
    rounds = [make_round("g", n, text) for n, text in enumerate(["red", "not blue", "x y z"])]
    assert human_reference(rounds) == ["red", "not blue", "x y z"]
    assert human_reference([]) == []


# --- the choice of k ----------------------------------------------------------------------------------------


def scores_of(far: float, split: tuple[float, float], close: tuple[float, float]) -> dict:
    return {
        "far": {"agree": far, "target": far},
        "split": {"agree": split[0], "target": split[1]},
        "close": {"agree": close[0], "target": close[1]},
    }


def test_choose_direct_k_takes_the_best_minimum_of_the_four_and_ties_go_to_the_smaller_k():
    table = {
        1: scores_of(0.0, (0.9, 0.9), (0.9, 0.5)),  # minimum 0.5
        3: scores_of(0.0, (0.6, 0.7), (0.8, 0.6)),  # minimum 0.6: wins; its mean is below k=1's
        5: scores_of(0.0, (0.6, 0.7), (0.8, 0.6)),  # the same minimum: the smaller k wins
        10: scores_of(0.0, (0.55, 0.9), (0.9, 0.9)),
    }
    assert choose_direct_k(table) == 3
    table[10] = scores_of(0.0, (0.7, 0.7), (0.7, 0.7))
    assert choose_direct_k(table) == 10
    # the far scores do not decide
    assert choose_direct_k({1: scores_of(1.0, (0.5, 0.5), (0.5, 0.5)), 3: scores_of(0.0, (0.6, 0.6), (0.6, 0.6))}) == 3
    assert type(choose_direct_k({3: scores_of(0.0, (0.5, 0.5), (0.5, 0.5))})) is int
    with pytest.raises(ValueError, match="empty"):
        choose_direct_k({})


def test_direct_k_is_chosen_with_the_translator_listener(monkeypatch):
    settings = replace(SETTINGS, inventory_grid=(1, 2), k_grid=(1, 3, 5))
    development, half_a = hand_rounds(30), hand_rounds(30, game="ga")
    stub_contexts(monkeypatch, 3, 3)
    torch.manual_seed(4)
    vocabulary = Vocabulary.build([r.description for r in half_a], 1)
    listener = HumanListener(vocabulary, settings)
    agents = {seed: (Speaker(settings), AgentListener(settings)) for seed in (0, 1)}
    # the direct baseline's English is "k<k>" for every round; its designed scores make k = 3 best
    designed = {
        "k1": (0.2, 0.9),
        "k3": (0.7, 0.6),
        "k5": (0.55, 0.65),
    }  # (agree, target) in split and close; far is high
    listeners, picks_seen = [], []
    real_scores = translate.item_scores

    def fake_vote(pool, similarities, indices, k):
        return [f"k{k}"] * similarities.shape[0]

    def fake_scores(english, agent_pick, contexts, scoring, vocabulary_):
        listeners.append(scoring)
        if english and english[0] in designed:
            picks_seen.append(agent_pick)
            agree, target = designed[english[0]]
            condition = [r.condition for r in development]
            row = {"far": 1.0, "split": None, "close": None}
            return {
                "agree": torch.tensor([row[c] or agree for c in condition], dtype=torch.float64),
                "target": torch.tensor([row[c] or target for c in condition], dtype=torch.float64),
            }
        return real_scores(english, agent_pick, contexts, scoring, vocabulary_)

    monkeypatch.setattr(translate, "vote", fake_vote)
    monkeypatch.setattr(translate, "item_scores", fake_scores)
    result = calibrate(development, agents, listener, vocabulary, half_a, half_a, settings=settings)
    assert result["direct_k"] == 3 and type(result["direct_k"]) is int and result["direct_k"] in settings.k_grid
    assert listeners and all(scoring is listener for scoring in listeners)  # only ever the translator's listener
    assert len(picks_seen) == 2 * len(settings.k_grid)  # one scoring per seed and k
    assert {"threshold", "inventory", "cutoffs", "feasible", "table", "direct_k"} == set(result)


def test_calibrate_builds_the_direct_pool_from_both_halves(tmp_path, monkeypatch):
    from neuralese.messages.agents import train_agents
    from neuralese.messages.corpus import load_corpus, split_rounds
    from neuralese.messages.listener import train_listener
    from tests.messages_corpus import write_corpus

    corpus = load_corpus(write_corpus(tmp_path / "corpus.csv", games_per_part=4))
    training = split_rounds(corpus, "train")
    half_a = split_rounds(corpus, "train", half="A")
    development = split_rounds(corpus, "development")
    listener, vocabulary = train_listener(half_a, seed=10, settings=SETTINGS)
    agents = {seed: train_agents(training, seed=seed, settings=SETTINGS) for seed in (0, 1, 2)}
    calls = []
    real = translate.direct_pool

    def spy(rounds, speaker):
        calls.append((list(rounds), speaker))
        return real(rounds, speaker)

    monkeypatch.setattr(translate, "direct_pool", spy)
    result = calibrate(development, agents, listener, vocabulary, half_a, training, settings=SETTINGS)
    assert len(calls) == len(agents)  # one pool per seed
    assert {id(speaker) for _, speaker in calls} == {id(agents[seed][0]) for seed in agents}  # each seed's own speaker
    for rounds, _ in calls:
        assert rounds == training
        assert {split_of(r.game) for r in rounds} == {"train"}  # only training games
        assert {half_of(r.game) for r in rounds} == {"A", "B"}  # both halves
        assert {half_of(r.game) for r in half_a} == {"A"}
    assert result["direct_k"] in SETTINGS.k_grid
    assert {r.game for r in development}.isdisjoint({r.game for rounds, _ in calls for r in rounds})
