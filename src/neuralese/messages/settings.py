"""Every fixed value of stage 2 in one frozen dataclass; tests pass a smaller instance."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    agent_seeds: tuple[int, ...] = (0, 1, 2)
    translator_listener_seed: int = 10
    scoring_listener_seed: int = 20
    listener_embed: int = 64
    listener_hidden: int = 128
    listener_max_words: int = 20
    listener_min_count: int = 2
    listener_epochs: int = 12
    listener_batch: int = 64
    listener_lr: float = 1e-3
    agent_hidden: int = 128
    message_width: int = 16
    message_norm: float = 4.0
    channel_noise: float = 0.5
    agent_epochs: int = 10
    agent_batch: int = 128
    agent_lr: float = 1e-3
    translate_contexts: int = 8
    transfer_contexts: int = 8
    close_below: float = 20.0
    min_difference: float = 5.0
    same_colour_below: float = 3.5
    candidate_batch: int = 256
    max_candidates: int = 100_000
    probability_floor: float = 1e-6
    inventory_grid: tuple[int, ...] = (2, 3, 5, 10)
    k_grid: tuple[int, ...] = (1, 3, 5, 10, 20, 50)
    yardstick: float = 0.75
    decline_limit: float = 0.5
    # Training, calibration, scoring and translation run at this many intra-op threads: torch's reductions
    # split work by thread count, so weights and divergences depend on it (measured: 8 threads gave the same
    # listener on 8 or 4 cores, 1 and 4 threads a different one; belief matching moved in the last float32 bits
    # between 1 and 8, and a decline cut-off is an exact observed divergence). The published parts and scores
    # were made at 8. This does not make results match across CPU instruction sets or torch versions.
    compute_threads: int = 8
