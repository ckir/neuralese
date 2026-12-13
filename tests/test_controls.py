import pytest
import torch

from neuralese.scoring.controls import random_direction_like, unrelated


def _gen(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def test_random_direction_keeps_length():
    x = torch.randn(50, 64, generator=_gen(1)) * 3.0
    out = random_direction_like(x, generator=_gen(2))
    assert out.shape == x.shape
    torch.testing.assert_close(out.norm(dim=1), x.norm(dim=1), rtol=1e-4, atol=0.0)


def test_random_direction_is_not_the_input():
    x = torch.randn(50, 256, generator=_gen(1))
    out = random_direction_like(x, generator=_gen(2))
    cosine = torch.nn.functional.cosine_similarity(out, x, dim=1)
    assert (cosine < 0.5).all()


def test_zero_row_stays_zero_without_nan():
    x = torch.randn(5, 16, generator=_gen(1))
    x[2] = 0.0
    out = random_direction_like(x, generator=_gen(2))
    assert not torch.isnan(out).any()
    assert torch.equal(out[2], torch.zeros(16))
    assert (out[[0, 1, 3, 4]].norm(dim=1) > 0).all()


def test_random_direction_keeps_dtype():
    x = torch.randn(8, 32, generator=_gen(1)).to(torch.bfloat16)
    out = random_direction_like(x, generator=_gen(2))
    assert out.dtype == torch.bfloat16
    assert out.shape == x.shape
    assert not torch.isnan(out.float()).any()


def test_reproducible_with_same_generator_seed():
    x = torch.randn(10, 32, generator=_gen(1))
    a = random_direction_like(x, generator=_gen(7))
    b = random_direction_like(x, generator=_gen(7))
    c = random_direction_like(x, generator=_gen(8))
    assert torch.equal(a, b)
    assert not torch.equal(a, c)


@pytest.mark.parametrize("n", [2, 3, 10])
def test_unrelated_moves_every_row(n):
    x = torch.arange(n * 4, dtype=torch.float32).reshape(n, 4)  # all rows distinct
    for seed in range(20):
        out = unrelated(x, generator=_gen(seed))
        assert out.shape == x.shape
        assert not (out == x).all(dim=1).any()
        assert sorted(map(tuple, out.tolist())) == sorted(map(tuple, x.tolist()))


def test_unrelated_uses_the_generator():
    x = torch.arange(10, dtype=torch.float32).reshape(10, 1)
    a = unrelated(x, generator=_gen(0))
    a_again = unrelated(x, generator=_gen(0))
    b = unrelated(x, generator=_gen(1))
    assert torch.equal(a, a_again)
    assert not torch.equal(a, b)


@pytest.mark.parametrize("n", [0, 1])
def test_unrelated_needs_two(n):
    with pytest.raises(ValueError):
        unrelated(torch.zeros(n, 4), generator=_gen(0))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_unrelated_with_a_cuda_generator():
    generator = torch.Generator(device="cuda").manual_seed(0)
    rows = torch.arange(10, device="cuda").unsqueeze(1).float()
    out = unrelated(rows, generator=generator)
    assert out.device == rows.device
    assert sorted(out[:, 0].tolist()) == list(range(10))
    assert not (out[:, 0] == rows[:, 0]).any()


def test_random_directions_point_every_way_and_differ_between_rows():
    x = torch.rand(64, 256, generator=_gen(1)) + 0.5  # float32, every entry positive
    assert x.dtype == torch.float32 and (x > 0).all()
    out = random_direction_like(x, generator=_gen(2))
    unit = out / out.norm(dim=1, keepdim=True)
    # directions are not confined to the positive side
    assert unit.mean().abs() < 0.05
    # two different rows do not point the same way
    cosines = unit @ unit.T
    cosines.fill_diagonal_(0.0)
    assert cosines.abs().max() < 0.5


def test_low_precision_rows_are_normalised_in_float32():
    x = (torch.randn(64, 48, generator=_gen(1)) * 3.0).to(torch.bfloat16)
    # by definition: random float32 directions, scaled to each row's float32 length, then cast back
    noise = torch.randn(x.shape, generator=_gen(2), dtype=torch.float32)
    direction = noise / noise.norm(dim=1, keepdim=True)
    expected = (direction * x.float().norm(dim=1, keepdim=True)).to(torch.bfloat16)
    out = random_direction_like(x, generator=_gen(2))
    assert out.dtype == torch.bfloat16
    assert torch.equal(out, expected)


def test_the_noise_is_float32_whatever_the_default_dtype():
    x = torch.randn(16, 32, generator=_gen(1))
    noise = torch.randn(x.shape, generator=_gen(2), dtype=torch.float32)
    expected = noise / noise.norm(dim=1, keepdim=True) * x.norm(dim=1, keepdim=True)
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        out = random_direction_like(x, generator=_gen(2))
    finally:
        torch.set_default_dtype(previous)
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, expected, rtol=1e-6, atol=0.0)


def test_random_direction_lands_on_the_vectors_device():
    # vectors on the meta device with a CPU generator: the noise must be moved to where the vectors are
    vectors = torch.empty(5, 4, device="meta")
    out = random_direction_like(vectors, generator=_gen(0))
    assert out.device == vectors.device
    assert out.shape == vectors.shape and out.dtype == vectors.dtype


def test_unrelated_result_is_on_the_vectors_device_meta():
    vectors = torch.empty(5, 4, device="meta")
    out = unrelated(vectors, generator=_gen(0))
    assert out.device == vectors.device and out.shape == vectors.shape


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_a_cuda_generator_with_vectors_on_the_cpu_gives_a_cpu_result():
    rows = torch.arange(10, dtype=torch.float32).unsqueeze(1).repeat(1, 4) + 1.0
    generator = torch.Generator(device="cuda").manual_seed(0)
    out = random_direction_like(rows, generator=generator)
    assert out.device == rows.device and out.shape == rows.shape
    torch.testing.assert_close(out.norm(dim=1), rows.norm(dim=1), rtol=1e-4, atol=0.0)
    out = unrelated(rows, generator=torch.Generator(device="cuda").manual_seed(0))
    assert out.device == rows.device
    assert sorted(out[:, 0].tolist()) == list(range(1, 11))
    assert not (out[:, 0] == rows[:, 0]).any()
