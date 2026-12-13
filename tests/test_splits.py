import hashlib
from collections import Counter

from neuralese.scoring.splits import SPLITS, split_of


def test_stable_values():
    # Computed once, independently, with hashlib only:
    # int(sha256(f"0:{group}").hexdigest(), 16) % 100 -> alpha 25, g1 63, beta 81.
    assert SPLITS == ("train", "development", "test")
    assert split_of("alpha", seed=0) == "train"
    assert split_of("g1", seed=0) == "development"
    assert split_of("beta", seed=0) == "test"
    assert split_of("alpha") == "train"  # seed defaults to 0


def test_proportions():
    counts = Counter(split_of(f"g{i}") for i in range(10_000))
    assert set(counts) == set(SPLITS)
    assert 5_800 <= counts["train"] <= 6_200
    assert 1_800 <= counts["development"] <= 2_200
    assert 1_800 <= counts["test"] <= 2_200


def test_seed_changes_assignment():
    groups = [f"g{i}" for i in range(1_000)]
    differing = sum(split_of(g, seed=0) != split_of(g, seed=1) for g in groups)
    assert differing >= 300


def test_split_boundaries_at_buckets_59_60_79_80():
    found = {}
    for i in range(100_000):
        name = f"g{i}"
        bucket = int(hashlib.sha256(f"0:{name}".encode()).hexdigest(), 16) % 100
        if bucket in (59, 60, 79, 80):
            found.setdefault(bucket, name)
        if len(found) == 4:
            break
    assert sorted(found) == [59, 60, 79, 80]
    assert [split_of(found[bucket], seed=0) for bucket in (59, 60, 79, 80)] == [
        "train",
        "development",
        "development",
        "test",
    ]


def test_the_default_seed_is_zero_not_one():
    # Buckets from int(sha256(f"{seed}:{group}").hexdigest(), 16) % 100, computed with hashlib:
    # g1 -> 63 (seed 0) / 37 (seed 1); beta -> 81 (seed 0) / 48 (seed 1).
    assert split_of("g1") == "development" and split_of("g1", seed=1) == "train"
    assert split_of("beta") == "test" and split_of("beta", seed=1) == "train"
