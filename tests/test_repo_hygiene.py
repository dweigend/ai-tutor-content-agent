import hashlib
import os
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
WORD_TOKEN = re.compile(r"[a-z0-9]+", re.IGNORECASE)
BLOCKED_TERM_SHA256 = frozenset(
    {
        "1cbf5f7334f5dfbd4997a49ccc9c8cf6b2c10554d02e032b2032828801cc333e",
        "7056414022811beb04d9e9859d8e7dabd99220c9de005c872a3d2e8234fa2df1",
        "97febb956396552b1c9ba689a5a135de2489782ef009b7c213d8a1fafb2e6a86",
    }
)
SECRET_KEY_MARKERS = ("TOKEN", "SECRET", "API_KEY", "KEY", "PASSWORD", "PASSWD", "CREDENTIAL")
AI_NAMES = r"OpenAI|ChatGPT|Codex|Anthropic|Gemini|Copilot|Cursor|GPT[\w.-]*|Bot"
PATTERNS = {
    "local home path": re.compile(r"/(?:home|Users)/[A-Za-z0-9._-]+"),
    "provider token": re.compile(
        r"(?<![\w-])(?:sk-[A-Za-z0-9_-]{20,}|gh[pousr]_[A-Za-z0-9]{20,}"
        r"|github_pat_[A-Za-z0-9_]{20,}"
        r"|eyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,})(?![\w-])"
    ),
    "oauth credential field": re.compile(r'"(?:access|refresh)_token"\s*:\s*"[^"\s][^"]*"'),
    "private key": re.compile(r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----"),
    "AI attribution": re.compile(
        r"\b(?:(?:generated|assisted|written)-by[ \t]*:|"
        rf"(?:generated|written|assisted)\s+(?:by|with)\s+\[?(?:{AI_NAMES}|AI|Claude)\b|"
        r"(?:co-authored|signed-off)-by[ \t]*:[^\r\n<]*?"
        rf"(?:\b(?:{AI_NAMES})\b"
        r"|\bAI\b(?=[ \t]*(?:<|\r?$))"
        r"|\bClaude\b(?:[ \t]+(?:Code|Opus|Sonnet|Haiku|Fable)\b|(?=[ \t]*(?:<|\r?$)))"
        r"|<?\bnoreply@(?:anthropic|openai)\.com\b))",
        re.IGNORECASE | re.MULTILINE,
    ),
}


def _repository_paths() -> list[Path]:
    files = subprocess.check_output(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"], cwd=ROOT
    )
    return sorted({ROOT / os.fsdecode(name) for name in files.split(b"\0") if name})


def _text_contents(path: Path) -> str:
    if path.is_symlink():
        return os.readlink(path)
    if not path.is_file():
        return ""
    raw = path.read_bytes()
    if b"\0" in raw:
        return ""
    return raw.decode("utf-8", errors="replace")


def _text_violations(
    text: str, *, blocked_term_hashes: frozenset[str] = BLOCKED_TERM_SHA256
) -> list[tuple[int, str]]:
    violations = [
        (text.count("\n", 0, match.start()) + 1, label)
        for label, pattern in PATTERNS.items()
        for match in pattern.finditer(text)
    ]
    for match in WORD_TOKEN.finditer(text):
        digest = hashlib.sha256(match.group(0).casefold().encode("utf-8")).hexdigest()
        if digest in blocked_term_hashes:
            violations.append(
                (text.count("\n", 0, match.start()) + 1, "private institutional term")
            )
    return violations


def _env_example_violations(text: str) -> list[tuple[int, str]]:
    violations = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        if line.lstrip().startswith("#"):
            continue
        key, separator, value = line.partition("=")
        if (
            separator
            and value.strip()
            and any(marker in key.upper() for marker in SECRET_KEY_MARKERS)
        ):
            violations.append((line_number, "non-empty secret value in .env.example"))
    return violations


def test_public_repository_hygiene() -> None:
    violations = []
    for path in _repository_paths():
        relative = path.relative_to(ROOT)
        filename_matches = [label for _, label in _text_violations(relative.as_posix())]
        if filename_matches:
            violations.extend(f"{label} in a repository path" for label in filename_matches)
            continue
        text = _text_contents(path)
        matches = _text_violations(text)
        if relative == Path(".env.example"):
            matches.extend(_env_example_violations(text))
        violations.extend(f"{relative}:{line}: {label}" for line, label in matches)
    assert not violations, "\n".join(violations)


def test_commit_history_hygiene() -> None:
    if not (ROOT / ".git").exists():
        return
    raw = subprocess.check_output(["git", "log", "--format=%H%x1f%B%x1e"], cwd=ROOT, text=True)
    violations = []
    for record in raw.split("\x1e"):
        record = record.strip()
        if not record:
            continue
        commit_sha, _, message = record.partition("\x1f")
        for line, label in _text_violations(message):
            violations.append(f"commit {commit_sha[:12]}:{line}: {label}")
    assert not violations, "\n".join(violations)


def _git_objects() -> dict[str, set[str]]:
    listing = subprocess.check_output(
        ["git", "rev-list", "--objects", "--all"], cwd=ROOT, text=True
    )
    objects: dict[str, set[str]] = {}
    for line in listing.splitlines():
        oid, _, rel_path = line.partition(" ")
        if oid:
            objects.setdefault(oid, set())
            if rel_path:
                objects[oid].add(rel_path)
    return objects


def _iter_git_blobs(oids: list[str]) -> list[tuple[str, bytes]]:
    proc = subprocess.run(
        ["git", "cat-file", "--batch"],
        input=("".join(f"{oid}\n" for oid in oids)).encode("ascii"),
        capture_output=True,
        check=True,
        cwd=ROOT,
    )
    stream = proc.stdout
    blobs: list[tuple[str, bytes]] = []
    pos = 0
    total = len(stream)
    while pos < total:
        nl = stream.index(b"\n", pos)
        oid, kind, size_text = stream[pos:nl].decode("ascii").split()
        pos = nl + 1
        size = int(size_text)
        payload = stream[pos : pos + size]
        pos += size + 1
        if kind == "blob" and b"\0" not in payload:
            blobs.append((oid, payload))
    return blobs


def test_git_blob_history_hygiene() -> None:
    if not (ROOT / ".git").exists():
        return
    objects = _git_objects()
    violations = [
        f"object {oid[:12]} path: {label}"
        for oid, paths in sorted(objects.items())
        for rel_path in sorted(paths)
        for _, label in _text_violations(rel_path)
    ]
    for oid, payload in _iter_git_blobs(sorted(objects)):
        text = payload.decode("utf-8", errors="replace")
        matches = _text_violations(text)
        if ".env.example" in objects.get(oid, set()):
            matches.extend(_env_example_violations(text))
        violations.extend(f"blob {oid[:12]}:{line_no}: {label}" for line_no, label in matches)
    assert not violations, "\n".join(violations)


CO_AUTHOR = "Co-Authored" + "-By:"
SIGNED_OFF = "Signed-Off" + "-By:"


@pytest.mark.parametrize(
    "text",
    [
        "Course release notes.",
        f"{CO_AUTHOR} Jane Doe <jane@example.com>",
        f"{CO_AUTHOR} Claude Monet <claude@example.com>",
        f"{CO_AUTHOR} Ai Tan <human@example.org>",
        '{"access_token": "", "refresh_token": ""}',
    ],
)
def test_clean_text_is_allowed(text: str) -> None:
    assert not _text_violations(text)


def test_hashed_blocked_term_detection() -> None:
    synthetic_digest = hashlib.sha256(b"restrictedorg").hexdigest()
    assert _text_violations(
        "Course by RestrictedOrg.", blocked_term_hashes=frozenset({synthetic_digest})
    ) == [(1, "private institutional term")]


@pytest.mark.parametrize(
    ("text", "label"),
    [
        ("path = /" + "home/sample-user\nsecond line", "local home path"),
        ("path = /" + "Users/sample.user", "local home path"),
        ('path = "/' + 'home/sample-user"', "local home path"),
        ("path = /" + "Users/sample-user/data", "local home path"),
        ("${D:-/" + "home/sample-user}", "local home path"),
        ("/" + "home/sample-user|x", "local home path"),
        ("/" + "home/sample-user=1", "local home path"),
        (f"{CO_AUTHOR} Claude <assistant@example.com>", "AI attribution"),
        (f"{CO_AUTHOR} Claude Sonnet <assistant@example.com>", "AI attribution"),
        (f"{CO_AUTHOR} Claude Fable <assistant@example.com>", "AI attribution"),
        (f"{CO_AUTHOR} AI <assistant@example.com>", "AI attribution"),
        (f"{CO_AUTHOR} gpt-6.2-sol <assistant@example.com>", "AI attribution"),
        (f"{SIGNED_OFF} Claude <assistant@example.com>", "AI attribution"),
        (f"{CO_AUTHOR} Example <noreply@anthropic.com>", "AI attribution"),
        (f"{CO_AUTHOR} Example <noreply@openai.com>", "AI attribution"),
        (f"{CO_AUTHOR} GitHub Copilot <assistant@example.com>", "AI attribution"),
        ("Generated" + "-By: Example", "AI attribution"),
        ("Assisted" + "-By: Example", "AI attribution"),
        ("Generated with " + "AI/example", "AI attribution"),
        ("Generated with [" + "Claude Code](https://example.com)", "AI attribution"),
        ("provider key: sk-" + "A" * 24, "provider token"),
        (
            "jwt: " + "eyJ" + "a" * 16 + ".eyJ" + "b" * 16 + "." + "c" * 16,
            "provider token",
        ),
        (
            '{"access_' + 'token": "opaque-secret-value-123"}',
            "oauth credential field",
        ),
        (
            '{"refresh_' + 'token": "opaque-refresh-value-456"}',
            "oauth credential field",
        ),
    ],
)
def test_text_violations_are_detected(text: str, label: str) -> None:
    assert (1, label) in _text_violations(text)


def test_env_example_allows_empty_credentials_and_non_secret_defaults() -> None:
    assert not _env_example_violations(
        "# CONTENT_AGENT_BEARER_TOKEN=example\n"
        "CONTENT_AGENT_BEARER_TOKEN=\n"
        "OPENAI_API_KEY=\n"
        "CONTENT_AGENT_HOST=127.0.0.1\n"
    )


@pytest.mark.parametrize("marker", SECRET_KEY_MARKERS)
def test_env_example_rejects_non_empty_credentials(marker: str) -> None:
    assignment = f"CONTENT_AGENT_BEARER_{marker}=local-dev-token-123"
    assert not _text_violations(assignment)
    assert _env_example_violations(f"# Example\n{assignment}") == [
        (2, "non-empty secret value in .env.example")
    ]
