import random

import pytest

from neuralese.scoring.compare import Comparison, compare, item_figure, seed_figure


def test_seed_figure_is_range():
    assert seed_figure([0.70, 0.74, 0.71]) == pytest.approx(0.04)


def test_seed_figure_needs_three():
    with pytest.raises(ValueError, match="at least three seeds"):
        seed_figure([0.7, 0.8])


def test_seed_figure_deterministic_is_zero():
    assert seed_figure([], deterministic=True) == 0.0


def test_item_figure_zero_when_identical():
    assert item_figure([1, 0, 1, 1], [1, 0, 1, 1]) == 0.0


def test_item_figure_reproducible():
    a = [1] * 60 + [0] * 40
    b = [1] * 40 + [0] * 60
    first = item_figure(a, b, seed=3)
    assert item_figure(a, b, seed=3) == first
    assert first > 0


def test_item_figure_shrinks_with_more_items():
    small = item_figure([1] * 60 + [0] * 40, [1] * 40 + [0] * 60)
    large = item_figure([1] * 600 + [0] * 400, [1] * 400 + [0] * 600)
    assert large < small


def test_all_ties_do_not_pass():
    c = compare("direct", "baseline", [1, 0, 1], [1, 0, 1], deterministic=True)
    assert c.margin == 0 and c.passed is False


def test_clear_win_passes():
    a = [1] * 90 + [0] * 10
    b = [1] * 40 + [0] * 60
    c = compare("direct", "baseline", a, b, per_seed_scores=[0.90, 0.89, 0.91])
    assert c.passed is True


def test_win_inside_seed_spread_fails():
    a = [1] * 90 + [0] * 10
    b = [1] * 40 + [0] * 60
    c = compare("direct", "baseline", a, b, per_seed_scores=[0.30, 0.90, 0.95])
    assert c.passed is False


def test_win_inside_item_figure_fails():
    # 20 items: a wins 11, b wins 9. margin 0.1 > seed figure 0, < item figure.
    a = [1] * 11 + [0] * 9
    b = [0] * 11 + [1] * 9
    c = compare("direct", "baseline", a, b, deterministic=True)
    assert c.margin == pytest.approx(0.1)
    assert c.seed_figure == 0.0
    assert c.margin > c.seed_figure
    assert c.margin < c.item_figure
    assert c.passed is False


def test_item_figure_has_the_right_size():
    # a = [1]*200+[0]*200, b = [0]*400, shuffled alike: figure within 15% of
    # 1.96 * 0.5 / sqrt(400) = 0.049.
    a = [1] * 200 + [0] * 200
    b = [0] * 400
    order = list(range(400))
    random.Random(0).shuffle(order)
    a = [a[i] for i in order]
    b = [b[i] for i in order]
    expected = 1.96 * 0.5 / 400**0.5
    assert item_figure(a, b) == pytest.approx(expected, rel=0.15)


def test_not_worse_rule():
    # 100 items: a trails b by 0.01, inside the item figure -> passes.
    b = [1] * 50 + [0] * 50
    a_near = [1] * 49 + [0] * 51
    near = compare("random", "control", a_near, b, deterministic=True, rule="not_worse")
    assert near.margin == pytest.approx(-0.01)
    assert near.passed is True
    # far below: 0.5 behind, far outside the item figure -> not passed.
    a_far = [0] * 100
    far = compare("random", "control", a_far, b, deterministic=True, rule="not_worse")
    assert far.margin == pytest.approx(-0.5)
    assert far.passed is False


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        compare("direct", "baseline", [1, 0], [1, 0, 1], deterministic=True)
    with pytest.raises(ValueError):
        item_figure([1, 0], [1])
    with pytest.raises(ValueError):
        compare("direct", "baseline", [], [], deterministic=True)


def test_comparison_fields_and_unknown_rule():
    c = compare("direct", "baseline", [1, 1, 0], [0, 1, 0], deterministic=True)
    assert isinstance(c, Comparison)
    assert c.name == "direct" and c.kind == "baseline" and c.rule == "beats"
    assert c.translator == pytest.approx(2 / 3)
    assert c.other == pytest.approx(1 / 3)
    with pytest.raises(ValueError):
        compare("direct", "baseline", [1], [0], deterministic=True, rule="nope")


def test_seed_figure_rejects_nan():
    with pytest.raises(ValueError, match="seed scores must be finite"):
        seed_figure([0.5, float("nan"), 0.6])
    with pytest.raises(ValueError, match="seed scores must be finite"):
        seed_figure([0.5, 0.6, float("inf")])


def test_paired_figures_reject_nan():
    with pytest.raises(ValueError, match="a and b must be finite"):
        item_figure([1.0, float("nan")], [0.0, 0.0])
    with pytest.raises(ValueError, match="a and b must be finite"):
        compare("x", "baseline", [1.0, 1.0], [0.0, float("nan")], per_seed_scores=[0.1, 0.1, 0.1])


def test_noise_is_the_larger_figure_not_their_sum():
    a = [1] * 60 + [0] * 40
    b = [1] * 40 + [0] * 60
    per_seed_scores = [0.5, 0.65, 0.55]
    seeds, items = seed_figure(per_seed_scores), item_figure(a, b)
    margin = 0.2  # mean(a) - mean(b)
    assert max(seeds, items) < margin < seeds + items
    c = compare("direct", "baseline", a, b, per_seed_scores=per_seed_scores, rule="beats")
    assert c.margin == pytest.approx(margin)
    assert c.seed_figure == seeds and c.item_figure == items
    assert c.passed is True


def test_item_figure_depends_on_its_seed_and_compare_passes_seed_and_resamples_on():
    a = [1] * 60 + [0] * 40
    b = [1] * 40 + [0] * 60
    assert item_figure(a, b, seed=0) != item_figure(a, b, seed=1)
    c = compare("direct", "baseline", a, b, deterministic=True, seed=1, resamples=500)
    assert c.item_figure == item_figure(a, b, seed=1, resamples=500)
    assert c.item_figure != item_figure(a, b)


def test_not_worse_passes_on_an_exact_tie():
    a = [1.0, 0.0, 1.0, 1.0, 0.0, 0.5] * 5
    c = compare("random", "control", a, list(a), deterministic=True, rule="not_worse")
    assert c.margin == 0
    assert c.passed is True


@pytest.mark.parametrize("bad", [float("inf"), float("-inf")])
@pytest.mark.parametrize("where", ["a", "b"])
def test_infinite_scores_are_refused(bad, where):
    a, b = [1.0, 0.5, 0.0], [0.0, 0.5, 1.0]
    (a if where == "a" else b)[1] = bad
    with pytest.raises(ValueError, match="finite"):
        item_figure(a, b)
    with pytest.raises(ValueError, match="finite"):
        compare("direct", "baseline", a, b, per_seed_scores=[0.1, 0.1, 0.1])


def test_identical_float_scores_have_exactly_zero_item_figure():
    # 0.1, 0.2, 0.3 are not exact in float32: only a float64 comparison sees identical scores as identical
    a = [0.1, 0.2, 0.3, 0.7, 0.9, 0.1, 0.3]
    assert item_figure(a, list(a)) == 0.0
    assert compare("x", "baseline", a, list(a), deterministic=True).item_figure == 0.0


def test_the_defaults_are_two_thousand_resamples_and_seed_zero():
    a = [(i * 0.37) % 1.0 for i in range(50)]  # graded scores, so every resample gives its own mean
    b = [(i * 0.61 + 0.2) % 1.0 for i in range(50)]
    expected = item_figure(a, b, resamples=2000, seed=0)
    assert expected != item_figure(a, b, resamples=2001, seed=0)  # the figure does move with the count
    assert expected != item_figure(a, b, resamples=2000, seed=1)  # and with the seed
    assert item_figure(a, b) == expected
    assert compare("x", "baseline", a, b, deterministic=True).item_figure == expected


def test_invalid_pairs_are_refused_before_the_seed_figure_is_looked_at():
    # both the pairing and the seeds are wrong: the pairing is reported
    with pytest.raises(ValueError, match="same length"):
        compare("x", "baseline", [1, 0], [1], per_seed_scores=[0.1])
    with pytest.raises(ValueError, match="must not be empty"):
        compare("x", "baseline", [], [], per_seed_scores=[0.1])
    with pytest.raises(ValueError, match="a and b must be finite"):
        compare("x", "baseline", [float("nan"), 1.0], [0.0, 1.0], per_seed_scores=[0.1])
