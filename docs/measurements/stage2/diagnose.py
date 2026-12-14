"""Stage 2 development diagnostics: why the development verdict failed. Diagnostic, not deciding.

Read-only. It scores several Englishes for the development rounds with the stored parts and splits the translator's
gap to the direct baseline into three parts:

1. the cost of declines (a declined vector scores 0);
2. the half-B share of the direct pool (half B is also the scoring listener's training data);
3. the winner's curse of matching with one listener (the translator's listener picks the description its own
   beliefs like best, then is scored by a different listener).

Run:  uv run --locked python docs/measurements/stage2/diagnose.py [--root artifacts/messages] [--out PATH]

It changes nothing: the pass rule, the baselines, the translator and the stored scores are used as they are, and
nothing is written under `--root` (a `--out` under it is refused). Every output says "diagnostic, not deciding".
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch

from neuralese.messages import commands
from neuralese.messages.agents import AgentListener, Speaker, load_agents
from neuralese.messages.baselines import direct, direct_pool, human_reference
from neuralese.messages.contexts import round_contexts, single_thread, torch_threads
from neuralese.messages.corpus import Corpus, Round, build_inventory, half_of, load_corpus, split_rounds
from neuralese.messages.items import agent_picks, item_scores
from neuralese.messages.listener import HumanListener, Vocabulary, load_listener
from neuralese.messages.score import RECORD_CONDITIONS
from neuralese.messages.settings import Settings
from neuralese.messages.translate import (
    CONDITIONS,
    MEASURES,
    _check_vocabulary,
    condition_rows,
    load_translator,
    match_chunks,
    seed_vectors,
)
from neuralese.scoring.compare import compare

LABEL = "diagnostic, not deciding"
FIRST_LINE = "stage 2 development diagnostics (diagnostic, not deciding; the verdict is in dev-score.json)"
ENGLISHES = (
    "translator",
    "translator_no_decline",
    "translator_matched_by_scoring_listener",
    "direct_both",
    "direct_half_a",
    "direct_half_b",
    "direct_half_b_matched",
    "human",
)
LISTENERS = ("scoring", "translator_listener")
# (first, second): the first is "the translator" side of the margin. The last one is the scored comparison, as an anchor.
COMPARED = (
    ("translator_no_decline", "direct_both"),
    ("translator_no_decline", "direct_half_a"),
    ("translator", "direct_half_a"),
    ("direct_half_b_matched", "direct_half_a"),
    ("translator", "direct_both"),
)
COMPARED_CONDITIONS = ("split", "close", "all")
BREAKDOWN_ENGLISHES = ("translator_no_decline", "direct_both", "direct_half_a")


def _progress(text: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {text}", file=sys.stderr, flush=True)


def pool_rounds(corpus: Corpus) -> dict[str, list[Round]]:
    """The training rounds each direct pool is built from (`direct_pool` then keeps the human-correct ones).

    direct_both: both halves, as `score_split`. direct_half_a, direct_half_b: one half. direct_half_b_matched: the
    human-correct half-B rounds in `split_rounds` order, cut to the first N, N being the number of human-correct
    half-A rounds, so the pool has the size of the half-A pool.
    """
    half_a = split_rounds(corpus, "train", half="A")
    half_b = split_rounds(corpus, "train", half="B")
    correct_b = [r for r in half_b if r.human_correct]
    wanted = sum(r.human_correct for r in half_a)
    return {
        "direct_both": split_rounds(corpus, "train"),
        "direct_half_a": half_a,
        "direct_half_b": half_b,
        "direct_half_b_matched": correct_b[:wanted],
    }


def _pool_sizes(rounds: list[Round]) -> dict[str, int]:
    """The human-correct rounds of a pool per half: what `direct_pool` keeps."""
    correct = [r for r in rounds if r.human_correct]
    return {
        "A": sum(half_of(r.game) == "A" for r in correct),
        "B": sum(half_of(r.game) == "B" for r in correct),
        "total": len(correct),
        "unique_descriptions": len({r.description for r in correct}),
    }


def _mean(scores: torch.Tensor, rows: torch.Tensor) -> float:
    """`score_split`'s headline of a [seeds, rounds] tensor over `rows`: mean over the seeds, then over the items."""
    return float(torch.tensor(scores[:, rows].mean(dim=0).tolist(), dtype=torch.float64).mean())


def _compare(name: str, first: torch.Tensor, second: torch.Tensor, rows: torch.Tensor) -> dict[str, float]:
    """`score.py`'s `_comparison` on `rows`: the margin of each seed's mean, the item scores the mean over the seeds."""
    a, b = first[:, rows], second[:, rows]
    margins = (a.mean(dim=1) - b.mean(dim=1)).tolist()
    result = compare(
        name, "diagnostic", a.mean(dim=0).tolist(), b.mean(dim=0).tolist(), per_seed_scores=margins, rule="beats"
    )
    return {
        "a": result.translator,
        "b": result.other,
        "margin": result.margin,
        "seed_figure": result.seed_figure,
        "item_figure": result.item_figure,
    }


def _masked_mean(scores: torch.Tensor, mask: torch.Tensor) -> float | None:
    return float(scores[mask].mean()) if bool(mask.any()) else None


@torch.inference_mode()
def diagnose(
    corpus: Corpus,
    translator: dict,
    translator_listener: HumanListener,
    translator_vocabulary: Vocabulary,
    scoring_listener: HumanListener,
    scoring_vocabulary: Vocabulary,
    agents: dict[int, tuple[Speaker, AgentListener]],
    *,
    settings: Settings,
) -> dict:
    """The diagnostics of the development split as a JSON-ready dict.

    `result["scores"][listener][english][measure][condition]` are transfer scores (agree, target) with the scoring
    listener ("scoring") or the translator's ("translator_listener"), by far/split/close/all; `translator`,
    `direct_both` and `human` under the scoring listener are exactly what `score_split` records.
    """
    with torch_threads(settings.compute_threads):
        seeds = tuple(sorted(agents))
        if seeds != tuple(settings.agent_seeds):
            raise ValueError(f"diagnostics need the agents of seeds {list(settings.agent_seeds)}, got {list(seeds)}")
        _check_vocabulary(translator_listener, translator_vocabulary)
        _check_vocabulary(scoring_listener, scoring_vocabulary)
        floor = settings.probability_floor
        rounds = split_rounds(corpus, "development")
        half_a = split_rounds(corpus, "train", half="A")
        inventory = list(translator["inventory"])
        cutoffs = translator["cutoffs"]
        direct_k = translator["direct_k"]
        longest = build_inventory(half_a, min(settings.inventory_grid))
        if not inventory or inventory != longest[: len(inventory)]:
            raise ValueError("the translator's inventory is not a prefix of the half-A inventory at the smallest T")
        rows_of = condition_rows(rounds)
        for condition, rows in rows_of.items():
            if len(rows) < 2:
                raise ValueError(f"diagnostics need at least two development rounds in {condition}, found {len(rows)}")
        everything = {**rows_of, "all": torch.arange(len(rounds))}

        _progress(f"contexts for {len(rounds)} development rounds")
        with single_thread():
            translate_contexts = [round_contexts(r, "translate", settings=settings) for r in rounds]
            transfer_contexts = [round_contexts(r, "transfer", settings=settings) for r in rounds]
        colours = torch.tensor([[context.colours for context in row] for row in translate_contexts])

        _progress("vectors and agent picks")
        vectors = {seed: seed_vectors(agents[seed][0], rounds, seed, rows_of) for seed in seeds}
        picks = {seed: agent_picks(agents[seed][1], vectors[seed]["real"], transfer_contexts) for seed in seeds}

        english: dict[str, dict[int, list[str | None]]] = {name: {} for name in ENGLISHES}
        round_cutoff = torch.tensor([cutoffs[r.condition] for r in rounds], dtype=torch.float64)
        sizes = {"inventory": len(inventory)}
        matched = {}
        for name, listener in (("translator", translator_listener), ("scoring", scoring_listener)):
            _progress(f"belief matching with the {name} listener")
            best, chosen = match_chunks(
                listener, listener.encode_text(longest), agents, vectors, colours, sizes, floor=floor
            )
            matched[name] = (best["inventory"], chosen["inventory"])
        best, chosen = matched["translator"]
        declined_real = {seed: best[seed]["real"].to(torch.float64) > round_cutoff for seed in seeds}
        for seed in seeds:
            indices = chosen[seed]["real"].tolist()
            english["translator_no_decline"][seed] = [inventory[i] for i in indices]
            english["translator"][seed] = [
                None if no else inventory[i] for no, i in zip(declined_real[seed].tolist(), indices, strict=True)
            ]
            english["translator_matched_by_scoring_listener"][seed] = [
                inventory[i] for i in matched["scoring"][1][seed]["real"].tolist()
            ]
            english["human"][seed] = human_reference(rounds)

        pools = pool_rounds(corpus)
        for seed in seeds:
            for name, pool_of in pools.items():
                pool = direct_pool(pool_of, agents[seed][0])
                english[name][seed] = direct(pool, vectors[seed]["real"], direct_k)

        _progress("scoring every English with both listeners")
        listeners = {
            "scoring": (scoring_listener, scoring_vocabulary),
            "translator_listener": (translator_listener, translator_vocabulary),
        }
        items: dict[str, dict[str, dict[str, torch.Tensor]]] = {}  # [listener][english][measure]: [seeds, rounds]
        for which, (listener, vocabulary) in listeners.items():
            items[which] = {}
            for name in ENGLISHES:
                scored = [
                    item_scores(english[name][seed], picks[seed], transfer_contexts, listener, vocabulary)
                    for seed in seeds
                ]
                items[which][name] = {measure: torch.stack([part[measure] for part in scored]) for measure in MEASURES}

        scores = {
            which: {
                name: {
                    measure: {
                        condition: _mean(items[which][name][measure], everything[condition])
                        for condition in RECORD_CONDITIONS
                    }
                    for measure in MEASURES
                }
                for name in ENGLISHES
            }
            for which in LISTENERS
        }

        _progress("comparisons")
        comparisons = {}
        for first, second in COMPARED:
            key = f"{first} vs {second}"
            comparisons[key] = {
                measure: {
                    condition: _compare(
                        key, items["scoring"][first][measure], items["scoring"][second][measure], everything[condition]
                    )
                    for condition in COMPARED_CONDITIONS
                }
                for measure in MEASURES
            }

        declined = torch.stack([declined_real[seed] for seed in seeds])  # [seeds, rounds]
        outcome = {}
        for condition in RECORD_CONDITIONS:
            in_condition = torch.zeros(len(rounds), dtype=torch.bool)
            in_condition[everything[condition]] = True
            in_condition = in_condition.expand_as(declined)
            outcome[condition] = {}
            for group, mask in (("accepted", in_condition & ~declined), ("declined", in_condition & declined)):
                outcome[condition][group] = {
                    "pairs": int(mask.sum()),
                    **{
                        name: {measure: _masked_mean(items["scoring"][name][measure], mask) for measure in MEASURES}
                        for name in BREAKDOWN_ENGLISHES
                    },
                }

        gap = {
            name: {
                measure: {
                    condition: scores["translator_listener"][name][measure][condition]
                    - scores["scoring"][name][measure][condition]
                    for condition in RECORD_CONDITIONS
                }
                for measure in MEASURES
            }
            for name in ENGLISHES
        }

        words = set(scoring_vocabulary.words)
        known = set(inventory)
        vocabulary_share = {}
        for name in ENGLISHES:
            texts = [text for seed in seeds for text in english[name][seed] if text is not None]
            vocabulary_share[name] = {
                "descriptions": len(texts),
                "outside_scoring_vocabulary": sum(any(w not in words for w in t.split()) for t in texts) / len(texts)
                if texts
                else None,
                "inside_inventory": sum(t in known for t in texts) / len(texts) if texts else None,
            }

        return {
            "label": LABEL,
            "seeds": list(seeds),
            "direct_k": direct_k,
            "inventory_size": len(inventory),
            "development_rounds": {**{c: len(rows_of[c]) for c in CONDITIONS}, "all": len(rounds)},
            "pools": {name: _pool_sizes(pool_of) for name, pool_of in pools.items()},
            "declined_share": {
                condition: float(declined[:, rows_of[condition]].to(torch.float64).mean()) for condition in CONDITIONS
            },
            "scores": scores,
            "comparisons": comparisons,
            "accepted_declined": outcome,
            "listener_gap": gap,
            "vocabulary": vocabulary_share,
            "englishes": english,
        }


# --- the report ----------------------------------------------------------------------------------------


def _cell(value: object) -> str:
    if value is None:
        return "-"
    return f"{value:.3f}" if isinstance(value, float) else str(value)


def _table(title: str, header: list[str], rows: list[list[object]]) -> list[str]:
    text = [[_cell(value) for value in row] for row in rows]
    widths = [max(len(h), *(len(row[i]) for row in text)) for i, h in enumerate(header)]

    def line(cells):
        return "  ".join(c.ljust(widths[i]) if i == 0 else c.rjust(widths[i]) for i, c in enumerate(cells))

    return ["", f"{title} ({LABEL})", line(header), *(line(row) for row in text)]


def render(result: dict) -> str:
    """The human-readable report: one table per section, three decimals."""
    out = [
        FIRST_LINE,
        f"seeds {result['seeds']}; direct k = {result['direct_k']}; inventory {result['inventory_size']} descriptions",
    ]
    rounds = result["development_rounds"]
    out += _table("development rounds", list(rounds), [list(rounds.values())])
    out += _table(
        "pools: human-correct training rounds used per half",
        ["pool", "half A", "half B", "total", "unique descriptions"],
        [[name, p["A"], p["B"], p["total"], p["unique_descriptions"]] for name, p in result["pools"].items()],
    )
    out += _table(
        "declined share of the real translator's vectors",
        list(CONDITIONS),
        [[result["declined_share"][c] for c in CONDITIONS]],
    )
    for which in LISTENERS:
        for measure in MEASURES:
            out += _table(
                f"transfer {measure}, read by the {which.replace('_', ' ')} listener",
                ["english", *RECORD_CONDITIONS],
                [[name, *(result["scores"][which][name][measure][c] for c in RECORD_CONDITIONS)] for name in ENGLISHES],
            )
    for measure in MEASURES:
        rows = [
            [key, condition, c["a"], c["b"], c["margin"], c["seed_figure"], c["item_figure"]]
            for key, by_measure in result["comparisons"].items()
            for condition, c in by_measure[measure].items()
        ]
        out += _table(
            f"comparisons, transfer {measure}, scoring listener (margin = first minus second)",
            ["comparison", "condition", "first", "second", "margin", "seed figure", "item figure"],
            rows,
        )
    rows = []
    for condition in RECORD_CONDITIONS:
        for group in ("accepted", "declined"):
            part = result["accepted_declined"][condition][group]
            cells = [part[name][measure] for name in BREAKDOWN_ENGLISHES for measure in MEASURES]
            rows.append([condition, group, part["pairs"], *cells])
    header = ["condition", "real translator", "pairs"] + [
        f"{name} {measure}" for name in BREAKDOWN_ENGLISHES for measure in MEASURES
    ]
    out += _table("accepted and declined (seed, round) pairs, transfer, scoring listener", header, rows)
    for measure in MEASURES:
        out += _table(
            f"listener gap, {measure}: translator's listener minus scoring listener",
            ["english", *RECORD_CONDITIONS],
            [[name, *(result["listener_gap"][name][measure][c] for c in RECORD_CONDITIONS)] for name in ENGLISHES],
        )
    out += _table(
        "vocabulary (declined vectors have no description)",
        ["english", "descriptions", "outside scoring vocabulary", "inside inventory"],
        [
            [name, v["descriptions"], v["outside_scoring_vocabulary"], v["inside_inventory"]]
            for name, v in result["vocabulary"].items()
        ],
    )
    return "\n".join(out) + "\n"


# --- the command ---------------------------------------------------------------------------------------


def _parse(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=f"stage 2 development diagnostics ({LABEL})")
    parser.add_argument("--root", default="artifacts/messages", help="the messages artifacts directory (read only)")
    parser.add_argument("--out", default=None, help="also write the full result here as JSON (not under --root)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse(argv)
    root = Path(args.root)
    out = Path(args.out) if args.out else None
    if out is not None and out.resolve().is_relative_to(root.resolve()):
        print(
            f"{out} is under {root}: the diagnostics write nothing there. Give --out a path elsewhere.", file=sys.stderr
        )
        return 2
    if out is not None and not out.parent.is_dir():
        print(f"{out.parent} does not exist: create it or give --out another path.", file=sys.stderr)
        return 2
    try:
        settings = commands.current_settings()
        expected = commands.translator_record(root)
        listeners = f"{commands.TRAIN_COMMAND} --step listeners"
        translator = load_translator(
            root / "translator.json", expected, remedy=f"{commands.TRAIN_COMMAND} --step translator"
        )
        translator_listener, translator_vocabulary = load_listener(
            root / "listener-translator.pt",
            commands.listener_record("translator's listener", settings.translator_listener_seed, "A"),
            settings=settings,
            remedy=listeners,
        )
        scoring_listener, scoring_vocabulary = load_listener(
            root / "listener-scoring.pt",
            commands.listener_record("scoring listener", settings.scoring_listener_seed, "B"),
            settings=settings,
            remedy=listeners,
        )
        agents = {
            seed: load_agents(
                root / f"agents-seed{seed}.pt",
                commands.agent_record(seed),
                settings=settings,
                remedy=f"{commands.TRAIN_COMMAND} --step agents",
            )
            for seed in settings.agent_seeds
        }
        corpus = load_corpus(commands.corpus_path())
    except commands.KNOWN_ERRORS as error:
        print(" ".join(str(error).split()), file=sys.stderr)
        return 3
    result = diagnose(
        corpus,
        translator,
        translator_listener,
        translator_vocabulary,
        scoring_listener,
        scoring_vocabulary,
        agents,
        settings=settings,
    )
    print(render(result), end="")
    if out is not None:
        out.write_text(json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
