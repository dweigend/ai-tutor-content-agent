import pydantic_ai.models
import pytest

from ai_tutor_content_agent import __version__
from ai_tutor_content_agent.__main__ import main


def test_model_requests_are_disabled() -> None:
    assert pydantic_ai.models.ALLOW_MODEL_REQUESTS is False


def test_package_version() -> None:
    assert __version__ == "0.1.0"


def test_cli_help(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as result:
        main(["--help"])

    assert result.value.code == 0
    output = capsys.readouterr()
    assert "{serve,run,login,probe}" in output.out
    assert output.err == ""


@pytest.mark.parametrize("command", ["serve", "run", "login", "probe"])
def test_cli_parses_subcommands(command: str, capsys: pytest.CaptureFixture[str]) -> None:
    assert main([command]) == 2
    output = capsys.readouterr()
    assert output.out == ""
    assert output.err == f"{command}: not yet implemented\n"


@pytest.mark.parametrize("argv", [[], ["unknown"]])
def test_cli_rejects_missing_or_unknown_commands(
    argv: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as result:
        main(argv)

    assert result.value.code == 2
    assert "usage:" in capsys.readouterr().err
