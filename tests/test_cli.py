from neuralese import cli


def test_cli_without_arguments_prints_usage_and_returns_2(capsys):
    assert cli.main([]) == 2
    assert "usage" in capsys.readouterr().out.lower()


def test_cli_stage0_without_action_prints_usage_and_returns_2(capsys):
    assert cli.main(["stage0"]) == 2
    assert "usage" in capsys.readouterr().out.lower()
