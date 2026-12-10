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
