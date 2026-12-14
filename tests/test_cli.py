import subprocess
import sys

from neuralese import cli


def test_cli_without_arguments_prints_usage_and_returns_2(capsys):
    assert cli.main([]) == 2
    assert "usage" in capsys.readouterr().out.lower()


def test_cli_stage0_without_action_prints_usage_and_returns_2(capsys):
    assert cli.main(["stage0"]) == 2
    assert "usage" in capsys.readouterr().out.lower()


def test_cli_stage0_actions_reject_missing_or_unknown_arguments(capsys):
    import pytest

    for argv in (
        ["stage0", "measure", "--model", "pythia", "--format", "float32"],  # no --out
        ["stage0", "count", "--model", "pythia", "--out", "x.json"],  # no --format
        ["stage0", "check", "--model", "gpt2"],  # not a pinned model
        ["stage0", "measure", "--model", "pythia", "--format", "float32", "--out", "x.json", "--prompts", "0"],
    ):
        with pytest.raises(SystemExit) as stopped:
            cli.main(argv)
        assert stopped.value.code == 2
    assert capsys.readouterr().err.count("usage") == 4


def test_cli_count_has_the_options_for_examples_and_shards():
    parser, _ = cli._build_parser()
    base = ["stage0", "count", "--model", "pythia", "--format", "float32", "--out", "x.json"]
    plain = parser.parse_args(base)
    assert (plain.examples, plain.shard, plain.filter_only) == (None, None, False)
    args = parser.parse_args([*base, "--sample", "9", "--examples", "3", "--shard", "2/5", "--filter-only"])
    assert (args.examples, args.shard, args.filter_only) == (3, (2, 5), True)


def test_cli_count_parses_final_test_together_with_examples():
    parser, _ = cli._build_parser()
    args = parser.parse_args(
        [
            "stage0",
            "count",
            "--model",
            "pythia",
            "--format",
            "float32",
            "--out",
            "x.json",
            "--final-test",
            "--examples",
            "3",
        ]
    )
    assert (args.final_test, args.examples, args.sample) == (True, 3, None)


def test_cli_count_rejects_a_bad_examples_or_shard_value(capsys):
    import pytest

    base = [
        "stage0",
        "count",
        "--model",
        "pythia",
        "--format",
        "float32",
        "--out",
        "x.json",
        "--sample",
        "5",
        "--filter-only",
    ]
    bad = [
        ["--examples", "0"],
        ["--examples", "-1"],
        ["--examples", "two"],
        ["--shard", "2/2"],
        ["--shard", "-1/2"],
        ["--shard", "0/0"],
        ["--shard", "1"],
        ["--shard", "a/b"],
        ["--shard", "1/2/3"],
        ["--shard", ""],
    ]
    for extra in bad:
        with pytest.raises(SystemExit) as stopped:
            cli.main([*base, *extra])
        assert stopped.value.code == 2, extra
    assert capsys.readouterr().err.count("usage") == len(bad)


def test_cli_pair_needs_model_format_out_and_at_least_one_input(capsys):
    import pytest

    for argv in (
        ["stage0", "pair", "--format", "float32", "--out", "x.json", "a.json"],  # no --model
        ["stage0", "pair", "--model", "pythia", "--out", "x.json", "a.json"],  # no --format
        ["stage0", "pair", "--model", "pythia", "--format", "float32", "a.json"],  # no --out
        ["stage0", "pair", "--model", "pythia", "--format", "float32", "--out", "x.json"],  # no input
        ["stage0", "pair", "--model", "gpt2", "--format", "float32", "--out", "x.json", "a.json"],  # not pinned
    ):
        with pytest.raises(SystemExit) as stopped:
            cli.main(argv)
        assert stopped.value.code == 2
    assert capsys.readouterr().err.count("usage") == 5


def test_cli_pair_takes_several_inputs():
    parser, _ = cli._build_parser()
    args = parser.parse_args(
        ["stage0", "pair", "--model", "qwen", "--format", "bfloat16", "--out", "o.json", "a.json", "b.json", "c.json"]
    )
    assert (args.model, args.format, args.out, args.inputs, args.handler) == (
        "qwen",
        "bfloat16",
        "o.json",
        ["a.json", "b.json", "c.json"],
        "run_pair",
    )


def test_cli_every_command_has_a_device_option_defaulting_to_auto():
    parser, _ = cli._build_parser()
    tail = {
        "check": [],
        "measure": ["--model", "pythia", "--format", "float32", "--out", "x.json"],
        "count": ["--model", "pythia", "--format", "float32", "--out", "x.json", "--sample", "3"],
        "pair": ["--model", "pythia", "--format", "float32", "--out", "x.json", "a.json"],
    }
    for action, extra in tail.items():
        assert parser.parse_args(["stage0", action, *extra]).device == "auto", action
        for choice in ("auto", "cpu", "cuda"):
            assert parser.parse_args(["stage0", action, *extra, "--device", choice]).device == choice, (action, choice)


def test_cli_messages_without_action_prints_usage_and_returns_2(capsys):
    assert cli.main(["messages"]) == 2
    output = capsys.readouterr().out
    assert "usage" in output.lower()
    assert "messages" in output


def test_cli_existing_stage0_parsing_is_unchanged(capsys):
    parser, groups = cli._build_parser()
    assert set(groups) == {"stage0", "messages"}
    assert parser.parse_args(["stage0", "check"]).handler == "run_check"
    assert cli.main(["stage0"]) == 2
    output = capsys.readouterr().out
    assert "usage" in output.lower()
    assert "stage0" in output


def test_cli_messages_train_parses_step_and_artifacts():
    import pytest

    parser, _ = cli._build_parser()
    default = parser.parse_args(["messages", "train"])
    assert (default.group, default.action, default.handler) == ("messages", "train", "run_train")
    assert (default.step, default.artifacts) == ("all", "artifacts")
    for step in ("listeners", "agents", "translator", "all"):
        assert parser.parse_args(["messages", "train", "--step", step]).step == step
    assert parser.parse_args(["messages", "train", "--artifacts", "out"]).artifacts == "out"
    with pytest.raises(SystemExit) as stopped:
        parser.parse_args(["messages", "train", "--step", "scores"])
    assert stopped.value.code == 2


def test_cli_messages_translate_parses_round_vector_seed_json_and_artifacts():
    import pytest

    parser, _ = cli._build_parser()
    default = parser.parse_args(["messages", "translate"])
    assert (default.group, default.action, default.handler) == ("messages", "translate", "run_translate")
    assert (default.round, default.vector, default.seed, default.json, default.artifacts) == (
        None,
        None,
        0,
        False,
        "artifacts",
    )
    args = parser.parse_args(
        ["messages", "translate", "--round", "{}", "--vector", "[]", "--seed", "2", "--json", "--artifacts", "x"]
    )
    assert (args.round, args.vector, args.seed, args.json, args.artifacts) == ("{}", "[]", 2, True, "x")
    with pytest.raises(SystemExit) as stopped:
        parser.parse_args(["messages", "translate", "--seed", "one"])
    assert stopped.value.code == 2


def _usage_error(capsys, argv):
    import pytest

    with pytest.raises(SystemExit) as stopped:
        cli.main(argv)
    assert stopped.value.code == 2
    return capsys.readouterr().err


def test_cli_bad_examples_value_says_what_is_wrong(capsys):
    base = ["stage0", "count", "--model", "pythia", "--format", "float32", "--out", "x.json", "--sample", "5"]
    assert "argument --examples: 'two' is not an integer" in _usage_error(capsys, [*base, "--examples", "two"])
    assert "argument --examples: '0' is not a positive integer" in _usage_error(capsys, [*base, "--examples", "0"])


def test_cli_bad_shard_value_says_what_is_wrong(capsys):
    base = ["stage0", "count", "--model", "pythia", "--format", "float32", "--out", "x.json", "--sample", "5"]
    assert "argument --shard: '1' is not of the form I/K" in _usage_error(capsys, [*base, "--shard", "1"])
    assert "argument --shard: '2/2' is not a shard: I must be below K" in _usage_error(
        capsys, [*base, "--shard", "2/2"]
    )


def test_cli_parsing_never_imports_torch():
    # run in a fresh interpreter: the test process has torch loaded already (conftest imports it)
    probe = """
import contextlib, io, sys
from neuralese import cli
parser, _ = cli._build_parser()
model = ["--model", "pythia", "--format", "float32"]
# every option with a converter, with good values and with bad ones (the converter raises, argparse exits)
for argv in (
    ["stage0", "check"],
    ["stage0", "measure", *model, "--prompts", "8", "--out", "m.json"],
    ["stage0", "count", *model, "--out", "c.json", "--sample", "9", "--examples", "3", "--shard", "2/5"],
    ["stage0", "pair", *model, "--out", "p.json", "a.json", "b.json"],
    ["messages", "translate", "--seed", "1"],
    ["stage0", "count", *model, "--out", "c.json", "--sample", "0"],
    ["stage0", "count", *model, "--out", "c.json", "--examples", "x"],
    ["stage0", "count", *model, "--out", "c.json", "--sample", "9", "--shard", "5/2"],
    ["stage0", "count", *model, "--out", "c.json", "--sample", "9", "--shard", "half"],
):
    with contextlib.redirect_stderr(io.StringIO()), contextlib.suppress(SystemExit):
        parser.parse_args(argv)
for argv in ([], ["stage0"], ["messages"]):
    with contextlib.redirect_stdout(io.StringIO()):
        cli.main(argv)
for group, action in [("stage0", a) for a in ("check", "measure", "count", "pair")] + [
    ("messages", a) for a in ("train", "score", "translate")
]:
    with contextlib.redirect_stdout(io.StringIO()), contextlib.suppress(SystemExit):
        parser.parse_args([group, action, "--help"])
parsed = sorted(m for m in ("torch", "transformers") if m in sys.modules)
import neuralese.stage0  # control: the probe sees torch once a command module is imported
print(parsed, "torch" in sys.modules)
"""
    done = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=True)
    assert done.stdout.split() == ["[]", "True"]
