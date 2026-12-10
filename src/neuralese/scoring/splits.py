"""Three-way split by group: a group's split depends only on its name and the seed."""

import hashlib

SPLITS = ("train", "development", "test")


def split_of(group: str, *, seed: int = 0) -> str:
    """Return "train" (60%), "development" (20%) or "test" (20%) for a group."""
    bucket = int(hashlib.sha256(f"{seed}:{group}".encode()).hexdigest(), 16) % 100
    if bucket < 60:
        return "train"
    if bucket < 80:
        return "development"
    return "test"
