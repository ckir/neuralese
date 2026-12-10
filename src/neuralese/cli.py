"""Command line entry point: `neuralese stage0 check | measure | count`."""

import argparse

from neuralese import pins

# Kept here, not read from the model module, so that parsing arguments does not import torch.
FORMATS = ("float32", "bfloat16")


def _positive_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not an integer") from None
    if value < 1:
        raise argparse.ArgumentTypeError(f"{text!r} is not a positive integer")
    return value


def _add_model_arguments(parser: argparse.ArgumentParser, *, default: bool) -> None:
    parser.add_argument("--model", choices=sorted(pins.MODELS), default="pythia" if default else None, required=not default)
    parser.add_argument("--format", choices=FORMATS, default="float32" if default else None, required=not default)


def _build_parser() -> tuple[argparse.ArgumentParser, argparse.ArgumentParser]:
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
    count.set_defaults(handler="run_count")
    return parser, stage0


def main(argv: list[str] | None = None) -> int:
    parser, stage0 = _build_parser()
    args = parser.parse_args(argv)
    if args.group is None:
        parser.print_usage()
        return 2
    if args.action is None:
        stage0.print_usage()
        return 2
    from neuralese import stage0 as commands  # imported here: it pulls in torch

    return getattr(commands, args.handler)(args)
