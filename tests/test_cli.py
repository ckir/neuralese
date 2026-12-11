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
    args = parser.parse_args(["stage0", "count", "--model", "pythia", "--format", "float32", "--out", "x.json", "--final-test", "--examples", "3"])
    assert (args.final_test, args.examples, args.sample) == (True, 3, None)


def test_cli_count_rejects_a_bad_examples_or_shard_value(capsys):
    import pytest

    base = ["stage0", "count", "--model", "pythia", "--format", "float32", "--out", "x.json", "--sample", "5", "--filter-only"]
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
    args = parser.parse_args(["stage0", "pair", "--model", "qwen", "--format", "bfloat16", "--out", "o.json", "a.json", "b.json", "c.json"])
    assert (args.model, args.format, args.out, args.inputs, args.handler) == ("qwen", "bfloat16", "o.json", ["a.json", "b.json", "c.json"], "run_pair")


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
