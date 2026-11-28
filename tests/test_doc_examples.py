import re
import sys
from pathlib import Path

import pytest
from mkdocs.config import load_config

ROOT = Path(__file__).resolve().parents[1]
QUICKSTART = ROOT / "docs/quickstart.md"


def _examples() -> list[tuple[int, str]]:
    content = QUICKSTART.read_text(encoding="utf-8")
    return [
        (content.count("\n", 0, match.start()) + 1, match[1])
        for match in re.finditer(
            r"^\x60\x60\x60python\n(.*?)^\x60\x60\x60$", content, re.MULTILINE | re.DOTALL
        )
    ]


def test_quickstart_includes_python_http_and_consumer_examples() -> None:
    assert len(_examples()) >= 3


@pytest.mark.parametrize(
    "path",
    ["examples/__pycache__/marker.txt", "examples/sample.pyc", "examples/sample.pyo", "sample.pyd"],
)
def test_mkdocs_excludes_python_cache_artifacts(path: str) -> None:
    config = load_config(config_file=str(ROOT / "mkdocs.yml"))
    assert config.exclude_docs is not None
    assert config.exclude_docs.match_file(path)


def test_mkdocs_python_reference_enables_inherited_members_and_fields() -> None:
    config = load_config(config_file=str(ROOT / "mkdocs.yml"))
    options = config.plugins["mkdocstrings"].config["handlers"]["python"]["options"]
    assert options["show_if_no_docstring"] is True
    assert options["inherited_members"] is True


@pytest.mark.parametrize(("line", "example"), _examples())
def test_quickstart_example(line: int, example: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    monkeypatch.syspath_prepend(str(ROOT))
    for name in ("OPENAI_API_KEY", "OPENROUTER_API_KEY", "CONTENT_AGENT_ALLOW_PAID_FALLBACK"):
        monkeypatch.delenv(name, raising=False)
    for provider in ("MODEL", "COACH", "VOICE"):
        monkeypatch.delenv(f"AI_TUTOR_{provider}_PROVIDER", raising=False)
    exec(compile("\n" * line + example, str(QUICKSTART), "exec"), {})
