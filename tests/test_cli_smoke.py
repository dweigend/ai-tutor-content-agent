import json
import stat
from io import StringIO
from pathlib import Path

import pydantic_ai.models
import pytest
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models.function import AgentInfo
from test_agent_loop import Calls, _orchestrator_model, _tool_result

from ai_tutor_content_agent import __version__
from ai_tutor_content_agent.__main__ import build_runtime, main
from ai_tutor_content_agent.api.worker import InProcessJobService


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "CONTENT_AGENT_BEARER_TOKEN",
        "CONTENT_AGENT_PORT",
        "CONTENT_AGENT_HOST",
        "CONTENT_AGENT_DEFAULT_PROFILE",
        "CONTENT_AGENT_ALLOW_PAID_FALLBACK",
        "OPENAI_API_KEY",
        "OPENROUTER_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)


def test_model_requests_are_disabled() -> None:
    assert pydantic_ai.models.ALLOW_MODEL_REQUESTS is False


def test_package_version() -> None:
    assert __version__ == "0.1.0"


@pytest.mark.parametrize(
    "argv", [[], ["serve"], ["run"], ["login"], ["probe"], ["export-openapi"], ["export-griffe"]]
)
def test_cli_help(argv: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as result:
        main([*argv, "--help"])
    assert result.value.code == 0
    output = capsys.readouterr()
    assert "usage:" in output.out
    assert output.err == ""


@pytest.mark.parametrize("argv", [[], ["unknown"]])
def test_cli_rejects_missing_or_unknown_commands(
    argv: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as result:
        main(argv)
    assert result.value.code == 2
    assert "usage:" in capsys.readouterr().err


def test_login_and_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    args = ["--data-dir", str(tmp_path / "content-agent")]
    credentials = dict(
        access_token="test-access", refresh_token="test-refresh", account_id="test-id"
    )
    monkeypatch.setenv("OPENAI_API_KEY", "sample-key")
    assert main(["probe", *args]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "error"
    assert len(report["roles"]) == 9
    assert {role["error"] for role in report["roles"].values()} == {"Paid fallback is disabled."}

    monkeypatch.setattr("sys.stdin", StringIO(json.dumps(credentials)))
    assert main(["login", "--from-stdin", *args]) == 0
    output = capsys.readouterr()
    assert all(value not in output.out + output.err for value in credentials.values())
    path = tmp_path / "content-agent" / "credentials" / "openai_codex.json"
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert json.loads(path.read_text()) == credentials

    assert main(["probe", *args]) == 0
    output = capsys.readouterr()
    assert all(value not in output.out + output.err for value in credentials.values())
    report = json.loads(output.out)
    assert report["status"] == "ready"
    assert len(report["roles"]) == 9
    assert {role["route"] for role in report["roles"].values()} == {"openai-codex:gpt-5.4"}


def test_login_uses_configured_env_variable_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("TEST_ACCESS", "test-access")
    monkeypatch.setenv("TEST_REFRESH", "test-refresh")
    assert (
        main(
            [
                "login",
                "--data-dir",
                str(tmp_path),
                "--account-id",
                "test-id",
                "--access-token-env",
                "TEST_ACCESS",
                "--refresh-token-env",
                "TEST_REFRESH",
            ]
        )
        == 0
    )
    assert "test-access" not in capsys.readouterr().out
    assert (tmp_path / "credentials" / "openai_codex.json").is_file()


@pytest.mark.parametrize(
    "options",
    [
        [],
        ["--bearer-token", " "],
        ["--bearer-token", "sample", "--host", "0.0.0.0"],
        ["--bearer-token", "sample", "--host", "0.0.0.0", "--allow-non-loopback"],
        ["--bearer-token", "sample", "--default-profile", "missing"],
    ],
)
def test_serve_refuses_unsafe_arguments(
    options: list[str], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def unexpected(*_args: object, **_kwargs: object) -> None:
        pytest.fail("Uvicorn should not run")

    monkeypatch.setattr("uvicorn.run", unexpected)
    assert main(["serve", *options]) == 2
    assert capsys.readouterr().err


@pytest.mark.parametrize("host", ["127.0.0.2", "::1", "localhost", "0.0.0.0"])
def test_serve_calls_uvicorn(host: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls: list[tuple[object, str, int]] = []

    def record(app: object, *, host: str, port: int, timeout_graceful_shutdown: int) -> None:
        assert timeout_graceful_shutdown > 0
        calls.append((app, host, port))

    monkeypatch.setattr("uvicorn.run", record)
    options = ["--allow-non-loopback"] if host == "0.0.0.0" else []
    assert (
        main(
            [
                "serve",
                "--data-dir",
                str(tmp_path),
                "--host",
                host,
                "--port",
                "8912",
                "--bearer-token",
                "abcdefghijklmnopqrstuvwxyz0123456789",
                *options,
            ]
        )
        == 0
    )
    assert len(calls) == 1 and calls[0][1:] == (host, 8912)


def test_run_fails_offline_for_missing_prerequisites(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cli = [
        "run",
        "--course-id",
        "groups",
        "--data-dir",
        str(tmp_path / "data"),
        "--revision",
        "draft-1",
        "--release-revision",
        "release-1",
        "--source-dir",
        str(tmp_path / "course"),
    ]
    assert main(cli) == 1
    result = capsys.readouterr()
    assert result.err == ""
    assert "Source directory" in json.loads(result.out)["error"]
    assert str(tmp_path) not in result.out
    (tmp_path / "course").mkdir()
    assert main([*cli, "--profile", "openai-api"]) == 1
    result = capsys.readouterr()
    assert result.err == ""
    assert json.loads(result.out)["error"] == "Model route is unavailable. Run probe for details."


def test_run_loads_a_relative_source_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    working = tmp_path / "working"
    working.mkdir()
    course = tmp_path / "course"
    course.mkdir()
    (course / "lesson.txt").write_text("Count objects in equal groups.", encoding="utf-8")
    monkeypatch.chdir(working)

    def turn(index: int, messages: list[ModelMessage], _info: AgentInfo) -> Calls:
        if index == 0:
            return [("ingest_sources", {})]
        result = _tool_result(messages, "ingest_sources").model_response_object()
        assert result["source_span_count"] == 1
        return [("blocked", {"reason": "offline_test", "summary": "Ingested the course."})]

    def offline_runtime(
        data_dir: Path, *, source_root: Path, release_dir: Path | None
    ) -> InProcessJobService:
        return build_runtime(
            data_dir,
            source_root=source_root,
            release_dir=release_dir,
            override_models={"orchestrator": _orchestrator_model(turn)},
        )

    monkeypatch.setattr("ai_tutor_content_agent.__main__.build_runtime", offline_runtime)
    assert (
        main(
            [
                "run",
                "--data-dir",
                str(tmp_path / "runtime"),
                "--source-dir",
                "../course",
                "--course-id",
                "groups",
                "--revision",
                "draft-1",
                "--release-revision",
                "release-1",
            ]
        )
        == 1
    )
    record = json.loads(capsys.readouterr().out)
    assert record["status"] == "blocked"
    assert record["workspace_revision"] == 1


@pytest.mark.parametrize(
    ("command", "filename"),
    [("export-openapi", "openapi-v1.json"), ("export-griffe", "griffe-baseline.json")],
)
def test_cli_exports_with_default_output(
    command: str, filename: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    assert main([command]) == 0
    assert isinstance(json.loads((tmp_path / "contracts" / filename).read_bytes()), dict)
    assert sorted(path.name for path in tmp_path.iterdir()) == ["contracts"]
