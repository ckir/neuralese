"""Meaningless-vector controls: same size as the real vectors, no message in them."""

import torch


def random_direction_like(vectors: torch.Tensor, *, generator: torch.Generator) -> torch.Tensor:
    """Rows with the same length as the input rows and a random direction.

    A zero row maps to a zero row. The result has the input's dtype and device.
    """
    rows = vectors.to(torch.float32)
    noise = torch.randn(rows.shape, generator=generator, device=generator.device, dtype=torch.float32)
    noise = noise.to(rows.device)
    direction = noise / noise.norm(dim=1, keepdim=True).clamp_min(torch.finfo(torch.float32).tiny)
    out = direction * rows.norm(dim=1, keepdim=True)
    return out.to(vectors.dtype)


def unrelated(vectors: torch.Tensor, *, generator: torch.Generator) -> torch.Tensor:
    """The input rows reordered so that no row stays in its own place (a derangement)."""
    n = vectors.shape[0]
    if n < 2:
        raise ValueError(f"need at least two rows to reorder them, got {n}")
    identity = torch.arange(n, device=generator.device)
    while True:
        order = torch.randperm(n, generator=generator, device=generator.device)
        if not (order == identity).any():
            return vectors[order.to(vectors.device)]
