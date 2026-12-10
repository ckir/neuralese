"""Command line entry point: `neuralese stage0 <action>` (no actions yet)."""

import argparse


def _build_parser() -> tuple[argparse.ArgumentParser, argparse.ArgumentParser]:
    parser = argparse.ArgumentParser(prog="neuralese")
    groups = parser.add_subparsers(dest="group", metavar="GROUP")
    stage0 = groups.add_parser("stage0", help="stage 0 steps")
    stage0.add_subparsers(dest="action", metavar="ACTION")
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
    return 0
