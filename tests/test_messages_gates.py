import pytest
import torch

from neuralese.messages import gates
from neuralese.messages.corpus import Round
from neuralese.messages.listener import Vocabulary
from neuralese.messages.settings import Settings

TARGET, OTHER_A, OTHER_B = (0, 50, 50), (100, 50, 50), (200, 50, 50)


class Picker:
    """A stand-in listener that reads the target off the colours: target hue 0, wrong pick hue 100."""

    def __init__(self, *, hits: bool):
        self.hue = 0 if hits else 100

    def __call__(self, descriptions, colours):
        return (colours[..., 0] == self.hue).float()


def make_round(condition, target, clicked, description, *, correct=True) -> Round:
    others = iter((OTHER_A, OTHER_B))
    colours = tuple(TARGET if i == target else next(others) for i in range(3))
    return Round("g", 1, condition, colours, target, clicked, correct, description)


ROUNDS = [
    make_round("far", 0, 0, "a"),
    make_round("far", 1, 2, "a", correct=False),
    make_round("split", 2, 2, "b"),
    make_round("close", 1, 1, "c"),
]


def report(listener, rounds=ROUNDS, **kwargs):
    inventories = kwargs.pop("inventories", {1: {"a", "b"}, 2: {"a"}})
    settings = kwargs.pop("settings", Settings(inventory_grid=(1, 2)))
    return gates.yardstick_report(listener, Vocabulary(()), rounds, inventories=inventories, settings=settings)


def test_yardstick_report_keys_and_pass_rule():
    perfect = report(Picker(hits=True))
    assert set(perfect) == {
        "accuracy",
        "passed",
        "by_condition",
        "by_condition_and_human_outcome",
        "agreement_with_human_clicks",
        "inventory_coverage",
        "rounds",
    }
    assert (perfect["accuracy"], perfect["passed"], perfect["rounds"]) == (1.0, True, 4)
    assert perfect["by_condition"] == {"far": 1.0, "split": 1.0, "close": 1.0}
    assert set(perfect["by_condition_and_human_outcome"]) == {
        "far/right",
        "far/wrong",
        "split/right",
        "split/wrong",
        "close/right",
        "close/wrong",
    }
    assert perfect["by_condition_and_human_outcome"]["far/right"] == 1.0
    assert perfect["by_condition_and_human_outcome"]["far/wrong"] == 1.0
    assert perfect["by_condition_and_human_outcome"]["split/wrong"] is None  # no such rounds

    hopeless = report(Picker(hits=False))
    assert (hopeless["accuracy"], hopeless["passed"]) == (0.0, False)
    assert hopeless["by_condition"] == {"far": 0.0, "split": 0.0, "close": 0.0}


def test_yardstick_pass_rule_is_at_least_the_setting():
    assert report(Picker(hits=True), settings=Settings(inventory_grid=(1, 2), yardstick=1.0))["passed"] is True
    assert report(Picker(hits=True), settings=Settings(inventory_grid=(1, 2), yardstick=1.01))["passed"] is False


def test_yardstick_agreement_with_human_clicks_overall_and_per_condition():
    # The picker always picks the target; the humans clicked the target in 3 of the 4 rounds.
    agreement = report(Picker(hits=True))["agreement_with_human_clicks"]
    assert agreement == {"overall": 0.75, "far": 0.5, "split": 1.0, "close": 1.0}


def test_yardstick_inventory_coverage_is_keyed_by_threshold_text():
    # Descriptions a, a, b, c: inventory {a, b} covers 3 of 4, inventory {a} covers 2 of 4.
    assert report(Picker(hits=True))["inventory_coverage"] == {"1": 0.75, "2": 0.5}
    assert report(Picker(hits=True), inventories={1: set(), 2: {"a", "b", "c"}})["inventory_coverage"] == {
        "1": 0.0,
        "2": 1.0,
    }


def test_yardstick_report_on_no_rounds_does_not_pass():
    empty = report(Picker(hits=True), rounds=[])
    assert (empty["accuracy"], empty["passed"], empty["rounds"]) == (0.0, False, 0)


def test_yardstick_report_does_not_track_gradients():
    import torch

    class Learner(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(1))

        def forward(self, descriptions, colours):
            self.seen = torch.is_inference_mode_enabled()
            return (colours[..., 0] == 0).float() * self.weight

    learner = Learner()
    report(learner)
    assert learner.seen is True


def test_yardstick_report_is_json_serialisable():
    import json

    json.dumps(report(Picker(hits=True)))


def success_with(rate_by_condition, seeds=3, items=12):
    """success[condition][seed][item]: the first round(rate * items) items are hits in every seed."""
    return {
        condition: [[1.0 if i < round(rate * items) else 0.0 for i in range(items)] for _ in range(seeds)]
        for condition, rate in rate_by_condition.items()
    }


def test_agent_gate_passes_and_fails():
    settings = Settings()
    perfect = gates.agent_gate(success_with({"far": 1.0, "split": 1.0, "close": 1.0}), settings=settings)
    assert perfect["passed"] is True
    assert set(perfect) == {"passed", "by_condition"}
    for condition in ("far", "split", "close"):
        entry = perfect["by_condition"][condition]
        assert set(entry) == {"success", "per_seed", "margin", "seed_figure", "item_figure", "passed"}
        assert entry["success"] == 1.0 and entry["passed"] is True
        assert entry["margin"] == pytest.approx(2 / 3)
        assert entry["per_seed"] == [1.0, 1.0, 1.0]

    chance = gates.agent_gate(success_with({"far": 1 / 3, "split": 1 / 3, "close": 1 / 3}), settings=settings)
    assert chance["passed"] is False
    assert [c for c, entry in chance["by_condition"].items() if not entry["passed"]] == ["far", "split", "close"]
    assert all(len(entry["per_seed"]) == 3 for entry in chance["by_condition"].values())
    assert chance["by_condition"]["far"]["success"] == pytest.approx(1 / 3)


def test_agent_gate_names_the_failing_condition():
    result = gates.agent_gate(success_with({"far": 1.0, "split": 1.0, "close": 1 / 3}), settings=Settings())
    assert result["passed"] is False
    assert [c for c, entry in result["by_condition"].items() if not entry["passed"]] == ["close"]
    assert result["by_condition"]["far"]["passed"] is True


def test_agent_gate_per_seed_and_seed_figure():
    success = success_with({"far": 1.0, "split": 1.0, "close": 1.0})
    success["far"][0] = [0.0] * 12
    success["far"][1] = [1.0] * 6 + [0.0] * 6
    entry = gates.agent_gate(success, settings=Settings())["by_condition"]["far"]
    assert entry["per_seed"] == [0.0, 0.5, 1.0]
    assert entry["success"] == pytest.approx(0.5)
    assert entry["margin"] == pytest.approx(0.5 - 1 / 3)
    assert entry["seed_figure"] == pytest.approx(1.0)
    assert entry["passed"] is False  # the seeds disagree by more than the margin


def test_agent_gate_is_json_serialisable_and_lists_conditions_in_order():
    import json

    result = gates.agent_gate(success_with({"close": 1.0, "far": 1.0, "split": 1.0}), settings=Settings())
    assert list(json.loads(json.dumps(result))["by_condition"]) == ["far", "split", "close"]


class Chooser:
    """A stand-in listener that picks the colour index named for each description, whatever the colours."""

    def __init__(self, picks):
        self.picks = picks

    def __call__(self, descriptions, colours):
        logits = torch.zeros(len(descriptions), 3)
        for row, description in enumerate(descriptions):
            logits[row, self.picks[description]] = 1.0
        return logits


def test_yardstick_agreement_counts_listener_picks():
    # (condition, target, clicked, description, listener pick, listener agrees with the click?)
    #   far   t0 c0 "p0" pick 0 -> agrees     split t2 c2 "p2" pick 0 -> disagrees
    #   far   t1 c2 "p1" pick 2 -> agrees     close t1 c1 "p3" pick 1 -> agrees
    #   close t0 c0 "p4" pick 1 -> disagrees
    rounds = [
        make_round("far", 0, 0, "p0"),
        make_round("far", 1, 2, "p1", correct=False),
        make_round("split", 2, 2, "p2"),
        make_round("close", 1, 1, "p3"),
        make_round("close", 0, 0, "p4"),
    ]
    listener = Chooser({"p0": 0, "p1": 2, "p2": 0, "p3": 1, "p4": 1})
    result = report(listener, rounds=rounds)
    # Agreement = share of rounds where pick == clicked: 3/5 overall, far 2/2, split 0/1, close 1/2.
    assert result["agreement_with_human_clicks"] == {"overall": 0.6, "far": 1.0, "split": 0.0, "close": 0.5}
    # It is neither the humans' own accuracy (clicked == target: 4/5) nor the listener's (pick == target: 2/5).
    assert result["accuracy"] == pytest.approx(0.4)
    assert result["by_condition"] == {"far": 0.5, "split": 0.0, "close": 0.5}


def test_agent_gate_item_figure_averages_over_seeds():
    # Four seeds, two items; each item is hit by exactly two seeds, so every item's mean over the seeds is
    # 1/2 and the per-item differences from chance (1/3) are the one constant 1/6. A bootstrap over equal
    # values has no spread: the item figure is exactly 0, the margin 1/6 beats it, and the gate passes.
    # (Over the 8 flattened values the figure would be about 0.33, above the margin, and the gate would fail.)
    seeds = [[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]]
    result = gates.agent_gate({condition: seeds for condition in ("far", "split", "close")}, settings=Settings())
    assert result["passed"] is True
    for condition in ("far", "split", "close"):
        entry = result["by_condition"][condition]
        assert entry["item_figure"] == pytest.approx(0.0, abs=1e-12)
        assert entry["seed_figure"] == 0.0
        assert entry["success"] == pytest.approx(0.5)
        assert entry["margin"] == pytest.approx(1 / 6)
        assert entry["passed"] is True
