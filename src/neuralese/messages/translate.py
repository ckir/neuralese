"""The translator: belief matching of an agent message against human descriptions, decline cut-offs and the choice of T."""

import json
import math
import os
import uuid
from dataclasses import dataclass
from pathlib import Path

import torch

from neuralese import records
from neuralese.messages.agents import AgentListener, Speaker, agent_beliefs
from neuralese.messages.baselines import direct_pool, neighbours, vote
from neuralese.messages.contexts import Context, key_generator, round_contexts, single_thread, torch_threads
from neuralese.messages.corpus import Round, build_inventory
from neuralese.messages.items import agent_picks, item_scores, speaker_messages
from neuralese.messages.listener import HumanListener, Vocabulary, beliefs
from neuralese.messages.settings import Settings
from neuralese.records import RecordError
from neuralese.scoring.controls import random_direction_like, unrelated

CHUNK = 256  # rows of rounds handled at a time: the human beliefs of 256 rounds over 742 descriptions are 18 MB
CONDITIONS = ("far", "split", "close")
DECIDING = ("split", "close")  # the conditions whose transfer scores decide T
MEASURES = ("agree", "target")
KINDS = ("real", "random_direction", "unrelated")


class NoFiniteCloseness(ValueError):
    """The vector's best divergence is not a finite number (its entries are too large for the agent listener to read)."""


@dataclass(frozen=True)
class Match:
    """`description` is None exactly when declined; `closeness` is the best mean divergence either way."""

    description: str | None
    closeness: float
    declined: bool


def divergence(p_agent: torch.Tensor, p_human: torch.Tensor) -> torch.Tensor:
    """[N, V]: the mean over the K contexts of KL(agent || human) for each of V descriptions.

    `p_agent` is [N, K, 3] and `p_human` [N, K, V, 3], both floored above zero. The sum
    p log p - p log q is split so that no [N, K, V, 3] product is built; rows are taken 256 at a time.
    """
    n, k = p_agent.shape[:2]
    parts = [p_agent.new_zeros(0, p_human.shape[2])]
    for start in range(0, n, CHUNK):
        agent, human = p_agent[start : start + CHUNK], p_human[start : start + CHUNK]
        entropy = (agent * agent.log()).sum((1, 2))[:, None] / k
        cross = torch.einsum("nkc,nkvc->nv", agent, human.log()) / k
        parts.append(entropy - cross)
    return torch.cat(parts)


def best_matches(divergences: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(values [N], indices [N]) of each row's least divergence; ties go to the lowest index, the most common description."""
    values = divergences.min(dim=1).values
    columns = torch.arange(divergences.shape[1])
    indices = torch.where(divergences == values[:, None], columns, divergences.shape[1]).min(dim=1).values
    return values, indices


def youden_cutoff(real: torch.Tensor, controls: torch.Tensor) -> float:
    """The cut-off tau maximising J(tau) = mean(real <= tau) - mean(controls <= tau).

    The candidates are the sorted distinct values of both samples; ties go to the largest tau. A message
    whose best divergence is greater than the cut-off is declined. Callers pass float64 tensors (a float32
    0.2 is not 0.2). J is compared as an integer count, so a tie is exact.
    """
    if real.numel() == 0 or controls.numel() == 0:
        raise ValueError("a cut-off needs real values and control values")
    dtype = torch.promote_types(real.dtype, controls.dtype)
    real, controls = real.flatten().to(dtype), controls.flatten().to(dtype)
    if real.isnan().any() or controls.isnan().any():
        raise ValueError("a cut-off cannot be set from NaN divergences")
    candidates = torch.cat([real, controls]).unique()  # sorted, distinct
    real_below = torch.searchsorted(real.sort().values, candidates, right=True)
    controls_below = torch.searchsorted(controls.sort().values, candidates, right=True)
    # J times the product of the two sample sizes, exactly
    youden = real_below * controls.numel() - controls_below * real.numel()
    best = int((youden == youden.max()).nonzero().max())
    return float(candidates[best])


def _check_vocabulary(listener: HumanListener, vocabulary: Vocabulary) -> None:
    if getattr(listener, "vocabulary", vocabulary) != vocabulary:
        raise ValueError("the listener's vocabulary is not the vocabulary given")


@torch.inference_mode()
def translate_vector(
    vector: torch.Tensor,
    contexts: list[Context],
    cutoff: float,
    agent_listener: AgentListener,
    listener: HumanListener,
    vocabulary: Vocabulary,
    inventory: list[str],
    *,
    settings: Settings,
) -> Match:
    """The inventory description whose human beliefs over `contexts` are closest to the agent's, or a decline."""
    with torch_threads(settings.compute_threads):
        if not inventory:
            raise ValueError("the inventory is empty")
        if not contexts:
            raise ValueError("a translation needs at least one context")
        _check_vocabulary(listener, vocabulary)
        colours = torch.tensor([[context.colours for context in contexts]])
        p_agent = agent_beliefs(agent_listener, vector[None], colours, floor=settings.probability_floor)
        p_human = beliefs(listener, listener.encode_text(inventory), colours, floor=settings.probability_floor)
        values, indices = best_matches(divergence(p_agent, p_human))
        closeness = float(values[0])
        if not math.isfinite(closeness):
            raise NoFiniteCloseness("the vector gives no finite closeness: its entries are too large to match")
        declined = closeness > cutoff
        return Match(None if declined else inventory[int(indices[0])], closeness, declined)


def choose_threshold(table: list[dict], *, decline_limit: float) -> tuple[int, bool]:
    """(T, feasible) from the calibration table.

    A row is feasible when its declined share is at most `decline_limit` in every condition. Among the
    feasible rows the T with the largest minimum of the four deciding scores (transfer agree and target,
    split and close) wins, a tie going to the larger T. With no feasible row the T whose largest declined
    share is smallest wins (a tie again to the larger T) and `feasible` is False.
    """
    if not table:
        raise ValueError("the calibration table is empty")

    def worst(entry: dict) -> float:
        return max(entry["declined"][condition] for condition in CONDITIONS)

    def minimum(entry: dict) -> float:
        return min(entry["scores"][condition][measure] for condition in DECIDING for measure in MEASURES)

    feasible = [entry for entry in table if worst(entry) <= decline_limit]
    if feasible:
        return max(feasible, key=lambda entry: (minimum(entry), entry["threshold"]))["threshold"], True
    return min(table, key=lambda entry: (worst(entry), -entry["threshold"]))["threshold"], False


def choose_direct_k(scores: dict[int, dict]) -> int:
    """The k whose four deciding scores (agree and target, split and close) have the largest minimum; a tie goes to the smaller k.

    `scores` maps each k to {condition: {measure: score}}, the shape of a calibration table row's "scores".
    """
    if not scores:
        raise ValueError("the table of neighbour counts is empty")

    def minimum(k: int) -> float:
        return min(scores[k][condition][measure] for condition in DECIDING for measure in MEASURES)

    return max(sorted(scores), key=lambda k: (minimum(k), -k))


def condition_rows(rounds: list[Round]) -> dict[str, torch.Tensor]:
    """{condition: the indices of that condition's rounds, in corpus order}."""
    return {c: torch.tensor([i for i, r in enumerate(rounds) if r.condition == c]) for c in CONDITIONS}


@torch.inference_mode()
def seed_vectors(
    speaker: Speaker, rounds: list[Round], seed: int, rows_of: dict[str, torch.Tensor]
) -> dict[str, torch.Tensor]:
    """{"real", "random_direction", "unrelated"}: the seed's real message for each round and its two controls.

    The controls are made condition by condition over that condition's rounds in corpus order (`rows_of`, from
    `condition_rows`), with generators keyed `random-direction:{seed}:{condition}` and `unrelated:{seed}:{condition}`.
    """
    real = speaker_messages(speaker, rounds)
    controls = {"random_direction": torch.zeros_like(real), "unrelated": torch.zeros_like(real)}
    for condition, rows in rows_of.items():
        generator = key_generator(f"random-direction:{seed}:{condition}")
        controls["random_direction"][rows] = random_direction_like(real[rows], generator=generator)
        generator = key_generator(f"unrelated:{seed}:{condition}")
        controls["unrelated"][rows] = unrelated(real[rows], generator=generator)
    return {"real": real, **controls}


@torch.inference_mode()
def match_chunks(
    listener: HumanListener,
    text: torch.Tensor,
    agents: dict[int, tuple[Speaker, AgentListener]],
    vectors: dict[int, dict[str, torch.Tensor]],
    colours: torch.Tensor,
    sizes: dict,
    *,
    floor: float,
) -> tuple[dict, dict]:
    """Belief matching of every seed's every kind of vector, CHUNK rounds at a time.

    `text` holds the description vectors of the longest inventory; `sizes` maps a key to the number of leading
    descriptions that key's inventory has. Returns (best, chosen): `best[key][seed][kind]` is each round's least
    divergence over the key's descriptions ([N], float32) and `chosen[key][seed][kind]` the index of the
    description that gives it ([N], long; the lowest index among equal divergences). The human beliefs of a chunk are computed once,
    whatever the seeds, kinds and keys. Calibration and scoring both match through this function, so a vector
    close to a cut-off is on the same side of it in both.
    """
    seeds = sorted(agents)
    count = len(colours)
    best = {key: {s: {kind: torch.empty(count) for kind in KINDS} for s in seeds} for key in sizes}
    chosen = {key: {s: {kind: torch.empty(count, dtype=torch.long) for kind in KINDS} for s in seeds} for key in sizes}
    for start in range(0, count, CHUNK):
        part = slice(start, start + CHUNK)
        p_human = beliefs(
            listener, text, colours[part], floor=floor
        )  # once per chunk, whatever the seeds, kinds and keys
        for seed in seeds:
            for kind in KINDS:
                p_agent = agent_beliefs(agents[seed][1], vectors[seed][kind][part], colours[part], floor=floor)
                divergences = divergence(p_agent, p_human)
                for key, size in sizes.items():
                    values, indices = best_matches(divergences[:, :size])
                    best[key][seed][kind][part] = values
                    chosen[key][seed][kind][part] = indices
    return best, chosen


def _share(mask: torch.Tensor) -> float:
    return float(mask.to(torch.float64).mean())


def _mean_scores(
    scored: list[dict[str, torch.Tensor]], rows_of: dict[str, torch.Tensor]
) -> dict[str, dict[str, float]]:
    "{condition: {measure: score}}: the mean over a condition's rounds and over the seeds (`scored` has one item_scores result per seed)."
    return {
        condition: {measure: float(torch.cat([part[measure][rows] for part in scored]).mean()) for measure in MEASURES}
        for condition, rows in rows_of.items()
    }


def _choose_direct_k(
    train_rounds: list[Round],
    agents: dict[int, tuple[Speaker, AgentListener]],
    vectors: dict[int, dict[str, torch.Tensor]],
    picks: dict[int, torch.Tensor],
    rows_of: dict[str, torch.Tensor],
    transfer_contexts: list[list[Context]],
    listener: HumanListener,
    vocabulary: Vocabulary,
    settings: Settings,
) -> int:
    """The direct baseline's neighbour count, chosen on the development rounds with the translator's listener.

    Each seed has a pool of its own speaker's messages for the human-correct `train_rounds`. The seed's real
    development messages find their nearest pool messages once, for the largest k; the smaller k read the first
    columns (`neighbours` orders equal similarities by pool index, so this is what a separate search would find).
    """
    grid = list(dict.fromkeys(settings.k_grid))
    found = {k: [] for k in grid}
    for seed in sorted(agents):
        pool = direct_pool(train_rounds, agents[seed][0])
        similarities, indices = neighbours(pool, vectors[seed]["real"], max(grid))
        for k in grid:
            english = vote(pool, similarities, indices, k)
            found[k].append(item_scores(english, picks[seed], transfer_contexts, listener, vocabulary))
    return choose_direct_k({k: _mean_scores(found[k], rows_of) for k in grid})


@torch.inference_mode()
def calibrate(
    dev_rounds: list[Round],
    agents: dict[int, tuple[Speaker, AgentListener]],
    listener: HumanListener,
    vocabulary: Vocabulary,
    half_a_rounds: list[Round],
    train_rounds: list[Round],
    *,
    settings: Settings,
) -> dict:
    """Choose the inventory threshold T and the per-condition decline cut-offs on the development rounds.

    `listener` is the translator's own (half A) listener: it makes the human beliefs for matching and the human
    picks of the deciding scores. `half_a_rounds` feed the inventories; `train_rounds` (both halves) are for
    the direct baseline's neighbour count k. Each development round's contexts are
    generated once and reused for every T, seed and kind of vector, and so are its human beliefs: the
    inventories of the grid are prefixes of the smallest one, so the beliefs over the smallest are computed
    once and the other inventories read the leading columns.

    Returns {"threshold", "inventory", "cutoffs": {far, split, close}, "feasible", "table", "direct_k"}; `table` has
    one row per T with its inventory size, cut-offs, declined shares, control acceptance rates and development
    scores. `direct_k` is the k of `settings.k_grid` whose four deciding development scores have the largest minimum.
    """
    with torch_threads(settings.compute_threads):
        _check_vocabulary(listener, vocabulary)
        if not agents:
            raise ValueError("calibration needs at least one agent seed")
        seeds = sorted(agents)
        floor = settings.probability_floor
        grid = list(dict.fromkeys(settings.inventory_grid))
        inventories = {t: build_inventory(half_a_rounds, t) for t in grid}
        longest = inventories[min(grid)]
        for t, inventory in inventories.items():
            if not inventory:
                raise ValueError(f"no description is used at least {t} times in the half-A rounds")
            if inventory != longest[: len(inventory)]:
                raise ValueError(f"the inventory at T={t} is not a prefix of the inventory at T={min(grid)}")
        rows_of = condition_rows(dev_rounds)
        for condition, rows in rows_of.items():
            if len(rows) < 2:
                raise ValueError(f"calibration needs at least two development rounds in {condition}, found {len(rows)}")

        with single_thread():
            translate_contexts = [round_contexts(r, "translate", settings=settings) for r in dev_rounds]
            transfer_contexts = [round_contexts(r, "transfer", settings=settings) for r in dev_rounds]
        colours = torch.tensor([[context.colours for context in row] for row in translate_contexts])

        vectors: dict[int, dict[str, torch.Tensor]] = {}
        picks: dict[int, torch.Tensor] = {}
        for seed in seeds:
            speaker, agent_listener = agents[seed]
            vectors[seed] = seed_vectors(speaker, dev_rounds, seed, rows_of)
            real = vectors[seed]["real"]
            picks[seed] = agent_picks(agent_listener, real, transfer_contexts)

        text = listener.encode_text(longest)
        best, chosen = match_chunks(
            listener, text, agents, vectors, colours, {t: len(inventories[t]) for t in grid}, floor=floor
        )

        table = []
        for t in grid:
            cutoffs, declined = {}, {}
            accepted = {"random_direction": {}, "unrelated": {}}
            for condition, rows in rows_of.items():
                pooled = {kind: torch.cat([best[t][s][kind][rows] for s in seeds]).to(torch.float64) for kind in KINDS}
                cutoff = youden_cutoff(pooled["real"], torch.cat([pooled["random_direction"], pooled["unrelated"]]))
                cutoffs[condition] = cutoff
                declined[condition] = _share(pooled["real"] > cutoff)
                for kind in accepted:
                    accepted[kind][condition] = _share(pooled[kind] <= cutoff)
            round_cutoff = torch.tensor([cutoffs[r.condition] for r in dev_rounds], dtype=torch.float64)
            found = []
            for seed in seeds:
                refused = (best[t][seed]["real"].to(torch.float64) > round_cutoff).tolist()
                english = [
                    None if no else inventories[t][index]
                    for no, index in zip(refused, chosen[t][seed]["real"].tolist(), strict=True)
                ]
                found.append(item_scores(english, picks[seed], transfer_contexts, listener, vocabulary))
            scores = _mean_scores(found, rows_of)
            table.append(
                {
                    "threshold": t,
                    "inventory_size": len(inventories[t]),
                    "cutoffs": cutoffs,
                    "declined": declined,
                    "accepted": accepted,
                    "scores": scores,
                }
            )
        direct_k = _choose_direct_k(
            train_rounds, agents, vectors, picks, rows_of, transfer_contexts, listener, vocabulary, settings
        )
        threshold, feasible = choose_threshold(table, decline_limit=settings.decline_limit)
        row = next(entry for entry in table if entry["threshold"] == threshold)
        return {
            "threshold": threshold,
            "inventory": inventories[threshold],
            "cutoffs": row["cutoffs"],
            "feasible": feasible,
            "table": table,
            "direct_k": direct_k,
        }


def save_translator(path: Path, result: dict, record: records.StoredRecord) -> None:
    """Write the calibration result to a temporary file beside `path`, move it into place, then write its record.

    A record left by an earlier run is removed first, so a run killed between the two writes leaves a result with no record.
    """
    partial = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        partial.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        path.with_name(path.name + ".record.json").unlink(missing_ok=True)
        os.replace(partial, path)
    finally:
        partial.unlink(missing_ok=True)
    records.write_record(path, record)


def load_translator(path: Path, expected: records.StoredRecord, *, remedy: str) -> dict:
    """Check the stored record first, then read the calibration result."""
    records.check_record(path, expected, remedy=remedy)
    try:
        return json.loads(path.read_text())
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise RecordError(f"{path}: the calibration result is unreadable ({error}). Run: {remedy}") from error
