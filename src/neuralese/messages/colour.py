"""Colour maths for stage 2: HSL to Lab, CIEDE2000, the condition of a triple, colour features."""

import math
from collections.abc import Sequence

import torch

from neuralese.messages.corpus import Colour
from neuralese.messages.settings import Settings

_SRGB_TO_XYZ = (
    (0.4124564, 0.3575761, 0.1804375),
    (0.2126729, 0.7151522, 0.0721750),
    (0.0193339, 0.1191920, 0.9503041),
)
_WHITE = (0.95047, 1.0, 1.08883)
_EPSILON = 216 / 24389
_KAPPA = 24389 / 27


def _hue_to_channel(low: torch.Tensor, high: torch.Tensor, hue: torch.Tensor) -> torch.Tensor:
    """The helper of `colorsys.hls_to_rgb`, in torch."""
    hue = hue % 1.0
    rising = low + (high - low) * hue * 6.0
    falling = low + (high - low) * (2 / 3 - hue) * 6.0
    return torch.where(hue < 1 / 6, rising, torch.where(hue < 0.5, high, torch.where(hue < 2 / 3, falling, low)))


def _lab_f(t: torch.Tensor) -> torch.Tensor:
    return torch.where(t > _EPSILON, torch.sign(t) * t.abs().pow(1 / 3), (_KAPPA * t + 16) / 116)


def to_lab(colours: torch.Tensor) -> torch.Tensor:
    """[..., 3] of hue (0..359), saturation (0..100), lightness (0..100) -> [..., 3] Lab, float64."""
    values = colours.to(torch.float64)
    hue, saturation, lightness = values[..., 0] / 360, values[..., 1] / 100, values[..., 2] / 100
    high = torch.where(lightness <= 0.5, lightness * (1 + saturation), lightness + saturation - lightness * saturation)
    low = 2 * lightness - high
    rgb = torch.stack(
        [
            _hue_to_channel(low, high, hue + 1 / 3),
            _hue_to_channel(low, high, hue),
            _hue_to_channel(low, high, hue - 1 / 3),
        ],
        dim=-1,
    )
    linear = torch.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055).pow(2.4))
    xyz = linear @ torch.tensor(_SRGB_TO_XYZ, dtype=torch.float64).T
    f = _lab_f(xyz / torch.tensor(_WHITE, dtype=torch.float64))
    return torch.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], dim=-1)


def _degrees(radians: torch.Tensor) -> torch.Tensor:
    return torch.rad2deg(radians) % 360.0


def ciede2000(lab1: torch.Tensor, lab2: torch.Tensor) -> torch.Tensor:
    """CIEDE2000 (Sharma, Wu and Dalal 2005, kL = kC = kH = 1) over the last dimension, broadcasting."""
    lab1, lab2 = torch.broadcast_tensors(lab1.to(torch.float64), lab2.to(torch.float64))
    l1, a1, b1 = lab1.unbind(-1)
    l2, a2, b2 = lab2.unbind(-1)
    c_mean = (torch.hypot(a1, b1) + torch.hypot(a2, b2)) / 2
    c_mean7 = c_mean.pow(7)
    g = 0.5 * (1 - torch.sqrt(c_mean7 / (c_mean7 + 25.0**7)))
    a1p, a2p = (1 + g) * a1, (1 + g) * a2
    c1p, c2p = torch.hypot(a1p, b1), torch.hypot(a2p, b2)
    h1p, h2p = _degrees(torch.atan2(b1, a1p)), _degrees(torch.atan2(b2, a2p))

    chromatic = c1p * c2p != 0
    raw = h2p - h1p
    delta_h = torch.where(raw > 180, raw - 360, torch.where(raw < -180, raw + 360, raw))
    delta_h = torch.where(chromatic, delta_h, torch.zeros_like(delta_h))
    delta_l = l2 - l1
    delta_c = c2p - c1p
    delta_big_h = 2 * torch.sqrt(c1p * c2p) * torch.sin(torch.deg2rad(delta_h) / 2)

    l_mean = (l1 + l2) / 2
    c_mean_p = (c1p + c2p) / 2
    total = h1p + h2p
    h_mean = torch.where(
        (h1p - h2p).abs() <= 180,
        total / 2,
        torch.where(total < 360, (total + 360) / 2, (total - 360) / 2),
    )
    h_mean = torch.where(chromatic, h_mean, total)

    def cos(degrees: torch.Tensor) -> torch.Tensor:
        return torch.cos(torch.deg2rad(degrees))

    t = 1 - 0.17 * cos(h_mean - 30) + 0.24 * cos(2 * h_mean) + 0.32 * cos(3 * h_mean + 6) - 0.20 * cos(4 * h_mean - 63)
    delta_theta = 30 * torch.exp(-(((h_mean - 275) / 25) ** 2))
    c_mean_p7 = c_mean_p.pow(7)
    r_c = 2 * torch.sqrt(c_mean_p7 / (c_mean_p7 + 25.0**7))
    s_l = 1 + 0.015 * (l_mean - 50) ** 2 / torch.sqrt(20 + (l_mean - 50) ** 2)
    s_c = 1 + 0.045 * c_mean_p
    s_h = 1 + 0.015 * c_mean_p * t
    r_t = -torch.sin(torch.deg2rad(2 * delta_theta)) * r_c
    lightness_term = delta_l / s_l
    chroma_term = delta_c / s_c
    hue_term = delta_big_h / s_h
    return torch.sqrt(lightness_term**2 + chroma_term**2 + hue_term**2 + r_t * chroma_term * hue_term)


def conditions_of(colours: torch.Tensor, targets: torch.Tensor, *, settings: Settings) -> list[str | None]:
    """`condition_of` for many triples at once: colours [N, 3, 3] (hue, saturation, lightness), targets [N]."""
    labs = to_lab(colours)
    rows = torch.arange(len(targets))
    target_lab = labs[rows, targets]
    first_lab = labs[rows, (targets + 1) % 3]
    second_lab = labs[rows, (targets + 2) % 3]
    below = settings.close_below
    first = ciede2000(target_lab, first_lab) < below
    second = ciede2000(target_lab, second_lab) < below
    others = ciede2000(first_lab, second_lab) < below
    near = first.long() + second.long() + others.long()
    result: list[str | None] = []
    for count, near_first, near_second in zip(near.tolist(), first.tolist(), second.tolist(), strict=True):
        if count == 3:
            result.append("close")
        elif count == 0:
            result.append("far")
        elif count == 1 and near_first != near_second:
            result.append("split")
        else:
            result.append(None)
    return result


def condition_of(colours: Sequence[Colour], target: int, *, settings: Settings) -> str | None:
    """ "close", "far" or "split" for a triple and its target; None when the triple fits none of them."""
    return conditions_of(torch.tensor([list(colours)]), torch.tensor([target]), settings=settings)[0]


def features(colours: torch.Tensor) -> torch.Tensor:
    """[..., 3] of hue, saturation, lightness -> [..., 14] float32 colour features."""
    values = colours.to(torch.float64)
    saturation, lightness = values[..., 1] / 100, values[..., 2] / 100
    theta = 2 * math.pi * values[..., 0] / 360
    columns = [saturation, lightness]
    for k in (1, 2, 3):
        sine, cosine = torch.sin(k * theta), torch.cos(k * theta)
        columns += [sine, cosine, saturation * sine, saturation * cosine]
    return torch.stack(columns, dim=-1).to(torch.float32)
