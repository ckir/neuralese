"""Command line entry point: `neuralese stage0 check | measure | count | pair` and `neuralese messages train | score | translate`."""

import argparse
import re

from neuralese import pins

# Kept here, not read from the model module, so that parsing arguments does not import torch.
FORMATS = ("float32", "bfloat16")
DEVICES = ("auto", "cpu", "cuda")
MESSAGES_STEPS = ("listeners", "agents", "translator", "all")


def _positive_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not an integer") from None
    if value < 1:
        raise argparse.ArgumentTypeError(f"{text!r} is not a positive integer")
    return value


def _shard(text: str) -> tuple[int, int]:
    """`I/K` with 0 <= I < K, as (I, K)."""
    match = re.fullmatch(r"(\d+)/(\d+)", text)
    if match is None:
        raise argparse.ArgumentTypeError(f"{text!r} is not of the form I/K")
    index, parts = int(match[1]), int(match[2])
    if not index < parts:
        raise argparse.ArgumentTypeError(f"{text!r} is not a shard: I must be below K")
    return index, parts


def _add_model_arguments(parser: argparse.ArgumentParser, *, default: bool) -> None:
    parser.add_argument(
        "--model", choices=sorted(pins.MODELS), default="pythia" if default else None, required=not default
    )
    parser.add_argument("--format", choices=FORMATS, default="float32" if default else None, required=not default)
    parser.add_argument(
        "--device",
        choices=DEVICES,
        default="auto",
        help="where to run the model (default auto: the GPU when there is one)",
    )


def _build_parser() -> tuple[argparse.ArgumentParser, dict[str, argparse.ArgumentParser]]:
    """The parser, and each group's sub-parser by group name."""
    parser = argparse.ArgumentParser(prog="neuralese")
    groups = parser.add_subparsers(dest="group", metavar="GROUP")
    stage0 = groups.add_parser("stage0", help="stage 0 steps")
    actions = stage0.add_subparsers(dest="action", metavar="ACTION")

    check = actions.add_parser("check", help="load a model and run the end-to-end check")
    _add_model_arguments(check, default=True)
    check.set_defaults(handler="run_check")

    measure = actions.add_parser("measure", help="time a model's phases and record its memory")
    _add_model_arguments(measure, default=False)
    measure.add_argument("--out", required=True, help="where the JSON result goes; the phase log goes beside it")
    measure.add_argument("--prompts", type=_positive_int, default=64, help="prompts for the timed run (default 64)")
    measure.set_defaults(handler="run_measure")

    count = actions.add_parser("count", help="count the questions a model can answer")
    _add_model_arguments(count, default=False)
    count.add_argument("--sample", type=_positive_int, help="questions to draw (required unless --final-test)")
    count.add_argument("--out", required=True, help="where the JSON result goes; the phase log goes beside it")
    count.add_argument("--final-test", action="store_true", help="use the test questions, once")
    count.add_argument(
        "--examples",
        type=_positive_int,
        help=(
            "put this many solved examples of the category before each prompt (one fixed set per category; "
            "with --final-test they come from the non-test questions)"
        ),
    )
    count.add_argument(
        "--shard",
        type=_shard,
        help="I/K: only the questions at positions p of the sample with p %% K == I (needs --filter-only)",
    )
    count.add_argument("--filter-only", action="store_true", help="filter the questions and stop: no pairing")
    count.set_defaults(handler="run_count")

    pair = actions.add_parser("pair", help="make and filter pairs from the results of count --filter-only")
    _add_model_arguments(pair, default=False)
    pair.add_argument("--out", required=True, help="where the JSON result goes; the phase log goes beside it")
    pair.add_argument(
        "inputs", nargs="+", metavar="KEPT.json", help="result files of `count --filter-only`, one per shard"
    )
    pair.set_defaults(handler="run_pair")

    messages = groups.add_parser("messages", help="stage 2 steps")
    message_actions = messages.add_subparsers(dest="action", metavar="ACTION")
    train = message_actions.add_parser(
        "train", help="train the listeners, then the agents, then the translator, each behind its gate"
    )
    train.add_argument(
        "--step",
        choices=MESSAGES_STEPS,
        default="all",
        help="which step to run (default all: in order, stopping at the first failed gate)",
    )
    train.add_argument(
        "--artifacts",
        default="artifacts",
        metavar="DIR",
        help="where the trained parts go, under DIR/messages (default artifacts)",
    )
    train.set_defaults(handler="run_train")
    score = message_actions.add_parser(
        "score", help="score the translator against its baselines and controls, and print the verdict"
    )
    score.add_argument(
        "--final", action="store_true", help="score the test split, once (refused when a final score exists)"
    )
    score.add_argument(
        "--json",
        action="store_true",
        help="print one JSON object with the verdict and the records instead of the report",
    )
    score.add_argument(
        "--artifacts",
        default="artifacts",
        metavar="DIR",
        help="where the trained parts are, under DIR/messages (default artifacts)",
    )
    score.set_defaults(handler="run_score")
    translate = message_actions.add_parser(
        "translate",
        help="translate one round's message (or a given vector) into English, with its closeness and stored score",
    )
    translate.add_argument(
        "--round", metavar="JSON", help='the round: {"colours": [[h, s, l], [h, s, l], [h, s, l]], "target": 0, 1 or 2}'
    )
    translate.add_argument(
        "--vector",
        metavar="JSON",
        help="a list of numbers to translate in place of the speaker's message (needs --round)",
    )
    translate.add_argument("--seed", type=int, default=0, help="which of the agent seeds speaks (default 0)")
    translate.add_argument("--json", action="store_true", help="print one JSON object instead of the lines")
    translate.add_argument(
        "--artifacts",
        default="artifacts",
        metavar="DIR",
        help="where the trained parts are, under DIR/messages (default artifacts)",
    )
    translate.set_defaults(handler="run_translate")
    return parser, {"stage0": stage0, "messages": messages}


def main(argv: list[str] | None = None) -> int:
    parser, groups = _build_parser()
    args = parser.parse_args(argv)
    if args.group is None:
        parser.print_usage()
        return 2
    if args.action is None:
        groups[args.group].print_usage()
        return 2
    if args.group == "messages":
        from neuralese.messages import commands  # imported here: it pulls in torch
    else:
        from neuralese import stage0 as commands  # imported here: it pulls in torch

    return getattr(commands, args.handler)(args)
