import colorsys
import math

import pytest
import torch

from neuralese import fetch, pins
from neuralese.messages.colour import ciede2000, condition_of, conditions_of, features, to_lab
from neuralese.messages.corpus import load_corpus
from neuralese.messages.settings import Settings
from neuralese.provenance import sha256_file

# Sharma et al. 2005 test pairs (Lab1, Lab2, expected dE00), tolerance 1e-4:
SHARMA = [
    ((50.0, 2.6772, -79.7751), (50.0, 0.0, -82.7485), 2.0425),
    ((50.0, 0.0, 0.0), (50.0, -1.0, 2.0), 2.3669),
    ((50.0, 2.5, 0.0), (73.0, 25.0, -18.0), 27.1492),
    ((60.2574, -34.0099, 36.2677), (60.4626, -34.1751, 39.4387), 1.2644),
]


def lab(values) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.float64)


def test_ciede2000_matches_published_pairs():
    for first, second, expected in SHARMA:
        assert ciede2000(lab(first), lab(second)).item() == pytest.approx(expected, abs=1e-4)
        assert ciede2000(lab(second), lab(first)).item() == pytest.approx(expected, abs=1e-4)
    stacked = ciede2000(lab([p[0] for p in SHARMA]), lab([p[1] for p in SHARMA]))
    assert stacked.shape == (4,)
    assert stacked.dtype == torch.float64
    assert stacked.tolist() == pytest.approx([p[2] for p in SHARMA], abs=1e-4)


def test_ciede2000_mean_hue_wraps_when_the_hue_sum_reaches_360():
    # Sharma, Wu and Dalal (2005), Table 1, data pairs 11 and 12 (rows 11 and 12 of the published ciede2000testdata.txt).
    # Lab1 = (50, 2.49, -0.001) has h1' = 360 - 0.0153 = 359.985 deg; Lab2 = (50, -2.49, 0.0011 / 0.0012) has
    # h2' = 180 - 0.0169 = 179.983 / 180 - 0.0184 = 179.982 deg (a' = (1 + G) a with G ~ 0.4998 for both, so the
    # hue sits just under 180). So |h1' - h2'| = 180.0015 / 180.0030 > 180 and h1' + h2' ~ 539.97 >= 360, the branch
    # where the mean hue is (h1' + h2' - 360) / 2 ~ 89.98 deg, not (h1' + h2') / 2 ~ 269.98 deg.
    pairs = [
        ((50.0, 2.49, -0.001), (50.0, -2.49, 0.0011), 7.2195),
        ((50.0, 2.49, -0.001), (50.0, -2.49, 0.0012), 7.2195),
    ]
    for first, second, expected in pairs:
        h1 = math.degrees(math.atan2(first[2], 1.4998 * first[1])) % 360
        h2 = math.degrees(math.atan2(second[2], 1.4998 * second[1])) % 360
        assert abs(h1 - h2) > 180 and h1 + h2 >= 360
        assert ciede2000(lab(first), lab(second)).item() == pytest.approx(expected, abs=1e-4)
        assert ciede2000(lab(second), lab(first)).item() == pytest.approx(expected, abs=1e-4)


def test_ciede2000_is_symmetric_and_zero_on_equal_colours():
    generator = torch.Generator().manual_seed(0)
    first = torch.rand(200, 3, generator=generator, dtype=torch.float64) * torch.tensor(
        [100.0, 200.0, 200.0]
    ) - torch.tensor([0.0, 100.0, 100.0])
    second = torch.rand(200, 3, generator=generator, dtype=torch.float64) * torch.tensor(
        [100.0, 200.0, 200.0]
    ) - torch.tensor([0.0, 100.0, 100.0])
    assert torch.allclose(ciede2000(first, second), ciede2000(second, first), atol=1e-9)
    assert torch.equal(ciede2000(first, first), torch.zeros(200, dtype=torch.float64))
    # broadcasting: one colour against many
    assert ciede2000(first[:1], second).shape == (200,)


def test_to_lab_of_grey_has_zero_chroma():
    for hue in (0, 45, 120, 200, 359):
        result = to_lab(torch.tensor([hue, 0, 50]))
        assert result.dtype == torch.float64
        assert abs(result[1].item()) < 1e-4
        assert abs(result[2].item()) < 1e-4
    black, white = to_lab(torch.tensor([[0, 50, 0], [0, 50, 100]])).unbind(0)
    assert black[0].item() == pytest.approx(0.0, abs=1e-6)
    assert white[0].item() == pytest.approx(100.0, abs=1e-3)


def test_to_lab_follows_colorsys_for_a_known_colour():
    # HSL (0, 100%, 50%) is sRGB red; its Lab is about (53.24, 80.09, 67.20).
    result = to_lab(torch.tensor([0, 100, 50]))
    assert result.tolist() == pytest.approx([53.2408, 80.0925, 67.2032], abs=2e-2)
    assert to_lab(torch.zeros(4, 5, 3)).shape == (4, 5, 3)


def reference_lab(hue: float, saturation: float, lightness: float) -> list[float]:
    """HSL -> Lab in plain Python: the stdlib colorsys for the HSL step, then the brief's constants."""
    rgb = colorsys.hls_to_rgb(hue / 360, lightness / 100, saturation / 100)
    linear = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    matrix = [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ]
    xyz = [sum(m * c for m, c in zip(row, linear, strict=True)) for row in matrix]
    f = []
    for value, white in zip(xyz, (0.95047, 1.0, 1.08883), strict=True):
        t = value / white
        f.append(t ** (1 / 3) if t > 216 / 24389 else (24389 / 27 * t + 16) / 116)
    return [116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])]


def test_to_lab_matches_colorsys_reference_on_a_sweep():
    # Sector boundaries (h = 60 k, both sides), the hue wrap, grey (s = 0) and both sides of l = 50.
    hues = [h for k in range(7) for h in (60 * k - 1, 60 * k, 60 * k + 1) if 0 <= h <= 359] + [359]
    grid = [(h, s, lightness) for h in hues for s in (0, 1, 50, 99, 100) for lightness in (0, 25, 49, 50, 51, 75, 100)]
    generator = torch.Generator().manual_seed(7)
    random = torch.stack(
        [
            torch.randint(0, 360, (1000,), generator=generator),
            torch.randint(0, 101, (1000,), generator=generator),
            torch.randint(0, 101, (1000,), generator=generator),
        ],
        dim=-1,
    ).tolist()
    colours = grid + random
    assert any(lightness > 50 and 0 < s for _, s, lightness in random) and any(
        lightness <= 50 and 0 < s for _, s, lightness in random
    )
    actual = to_lab(torch.tensor(colours))
    expected = torch.tensor([reference_lab(*c) for c in colours], dtype=torch.float64)
    assert actual.dtype == torch.float64
    assert torch.allclose(actual, expected, rtol=0, atol=1e-9)


def test_features_respect_the_hue_circle():
    near = features(torch.tensor([[0, 80, 50], [359, 80, 50]]))
    far = features(torch.tensor([[0, 80, 50], [180, 80, 50]]))
    assert near.dtype == torch.float32
    assert near.shape == (2, 14)
    assert (near[0] - near[1]).norm() < (far[0] - far[1]).norm()


def test_features_order():
    row = features(torch.tensor([90, 50, 40]))
    assert row.shape == (14,)
    assert row[0].item() == pytest.approx(0.5)
    assert row[1].item() == pytest.approx(0.4)
    # theta = pi/2: k=1 sin, cos, s*sin, s*cos; k=2 theta = pi; k=3 theta = 3pi/2
    expected = [1.0, 0.0, 0.5, 0.0, 0.0, -1.0, 0.0, -0.5, -1.0, 0.0, -0.5, 0.0]
    assert row[2:].tolist() == pytest.approx(expected, abs=1e-6)
    assert features(torch.zeros(5, 4, 3)).shape == (5, 4, 14)


def test_condition_of_examples():
    settings = Settings()
    far = [(0, 80, 50), (120, 80, 50), (240, 80, 50)]
    close = [(0, 80, 50), (5, 80, 50), (10, 80, 50)]
    split = [(0, 80, 50), (5, 80, 50), (180, 80, 50)]
    # Target close to one other, and that other close to the third: no condition.
    neither = [(0, 80, 50), (15, 80, 50), (30, 80, 50)]
    labs = to_lab(torch.tensor(neither, dtype=torch.float64))
    assert ciede2000(labs[0], labs[1]).item() < 20 <= ciede2000(labs[0], labs[2]).item()
    assert ciede2000(labs[1], labs[2]).item() < 20
    assert condition_of(far, 0, settings=settings) == "far"
    assert condition_of(close, 1, settings=settings) == "close"
    assert condition_of(split, 0, settings=settings) == "split"
    assert (
        condition_of(split, 2, settings=settings) is None
    )  # both target pairs far but the other two close: none of the three
    assert condition_of(neither, 0, settings=settings) is None


def test_condition_of_agrees_with_corpus_labels():
    path = fetch.cache_dir() / "filteredCorpus.csv"
    if not path.is_file() or sha256_file(path) != pins.CORPUS_SHA256:
        pytest.skip("the pinned corpus is not cached")
    settings = Settings()
    rounds = load_corpus(path).rounds
    labels = conditions_of(
        torch.tensor([r.colours for r in rounds]), torch.tensor([r.target for r in rounds]), settings=settings
    )
    agree = sum(label == r.condition for label, r in zip(labels, rounds, strict=True))
    assert agree / len(rounds) >= 0.995
    # the batched form and the single-triple form are the same function
    for index in range(0, len(rounds), 500):
        r = rounds[index]
        assert condition_of(r.colours, r.target, settings=settings) == labels[index]
