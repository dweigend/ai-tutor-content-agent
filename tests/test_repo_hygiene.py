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


def _decode_text(raw: bytes) -> tuple[str, ...]:
    utf8 = raw.decode("utf-8", errors="replace")
    if b"\0" not in raw:
        return (utf8,)
    candidates = [utf8, raw.replace(b"\0", b"").decode("utf-8", errors="replace")]
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        candidates.append(raw.decode("utf-16", errors="replace"))
    else:
        candidates.extend(
            (
                raw.decode("utf-16-le", errors="replace"),
                raw.decode("utf-16-be", errors="replace"),
            )
        )
    return tuple(dict.fromkeys(candidates))


def _text_contents(path: Path) -> tuple[str, ...]:
    if path.is_symlink():
        return (os.readlink(path),)
    if not path.is_file():
        return ()
    return _decode_text(path.read_bytes())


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
        for text in _text_contents(path):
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


def _git_blob_paths(root: Path, *, env: dict[str, str] | None = None) -> dict[str, set[str]]:
    commits = subprocess.check_output(["git", "rev-list", "--all"], cwd=root, env=env, text=True)
    paths: dict[str, set[str]] = {}
    for commit in commits.splitlines():
        tree = subprocess.check_output(["git", "ls-tree", "-r", "-z", commit], cwd=root, env=env)
        for entry in tree.split(b"\0"):
            if not entry:
                continue
            header, path = entry.split(b"\t", 1)
            _, kind, oid = header.split()
            if kind == b"blob":
                paths.setdefault(oid.decode("ascii"), set()).add(os.fsdecode(path))
    return paths


def _iter_git_blobs(
    root: Path, oids: list[str], *, env: dict[str, str] | None = None
) -> list[tuple[str, str]]:
    proc = subprocess.run(
        ["git", "cat-file", "--batch"],
        input=("".join(f"{oid}\n" for oid in oids)).encode("ascii"),
        capture_output=True,
        check=True,
        cwd=root,
        env=env,
    )
    stream = proc.stdout
    blobs: list[tuple[str, str]] = []
    pos = 0
    total = len(stream)
    while pos < total:
        nl = stream.index(b"\n", pos)
        oid, kind, size_text = stream[pos:nl].decode("ascii").split()
        pos = nl + 1
        size = int(size_text)
        payload = stream[pos : pos + size]
        pos += size + 1
        if kind == "blob":
            blobs.extend((oid, text) for text in _decode_text(payload))
    return blobs


def _git_blob_violations(root: Path, *, env: dict[str, str] | None = None) -> list[str]:
    objects = _git_blob_paths(root, env=env)
    violations = [
        f"blob {oid[:12]} path: {label}"
        for oid, paths in sorted(objects.items())
        for rel_path in sorted(paths)
        for _, label in _text_violations(rel_path)
    ]
    for oid, text in _iter_git_blobs(root, sorted(objects), env=env):
        matches = _text_violations(text)
        if ".env.example" in objects[oid]:
            matches.extend(_env_example_violations(text))
        violations.extend(f"blob {oid[:12]}:{line_no}: {label}" for line_no, label in matches)
    return list(dict.fromkeys(violations))


def test_git_blob_history_hygiene() -> None:
    if not (ROOT / ".git").exists():
        return
    violations = _git_blob_violations(ROOT)
    assert not violations, "\n".join(violations)


def test_nul_byte_does_not_hide_text_violations(tmp_path: Path) -> None:
    path = tmp_path / "payload"
    path.write_bytes(b"\0\xff /" + b"home/sample-user")
    assert list(
        dict.fromkeys(match for text in _text_contents(path) for match in _text_violations(text))
    ) == [(1, "local home path")]


@pytest.mark.parametrize(
    ("codec", "bom"),
    [
        ("utf-16-le", b""),
        ("utf-16-be", b""),
        ("utf-16-le", b"\xff\xfe"),
        ("utf-16-be", b"\xfe\xff"),
    ],
)
def test_utf16_does_not_hide_text_violations(tmp_path: Path, codec: str, bom: bytes) -> None:
    path = tmp_path / "payload"
    path.write_bytes(bom + ("path = /" + "home/sample-user").encode(codec))
    assert list(
        dict.fromkeys(match for text in _text_contents(path) for match in _text_violations(text))
    ) == [(1, "local home path")]


@pytest.mark.parametrize("codec", [None, "utf-16-le", "utf-16-be"])
def test_git_history_scans_shared_blob_at_every_path(tmp_path: Path, codec: str | None) -> None:
    env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    env.update(GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_SYSTEM=os.devnull, GIT_TERMINAL_PROMPT="0")

    def git(*args: str) -> str:
        return subprocess.check_output(["git", *args], cwd=tmp_path, env=env, text=True).strip()

    git("init", "-q")
    git("config", "user.name", "Example")
    git("config", "user.email", "demo@example.com")
    git("config", "commit.gpgsign", "false")
    fixture = "SAMPLE_TOKEN=fixture /" + "home/sample-user"
    payload = fixture.encode(codec) if codec else b"\0\xff " + fixture.encode()
    (tmp_path / "ordinary").write_bytes(payload)
    git("add", "ordinary")
    git("commit", "-qm", "Add ordinary fixture")
    (tmp_path / ".env.example").write_bytes(payload)
    git("add", "-f", ".env.example")
    git("commit", "-qm", "Use the same fixture as an env example")
    git("rm", ".env.example")
    git("commit", "-qm", "Remove the env example")

    oid = git("rev-parse", "HEAD:ordinary")
    assert _git_blob_paths(tmp_path, env=env) == {oid: {"ordinary", ".env.example"}}
    assert _git_blob_violations(tmp_path, env=env) == [
        f"blob {oid[:12]}:1: local home path",
        f"blob {oid[:12]}:1: non-empty secret value in .env.example",
    ]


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


def test_utf32_and_nul_padded_payloads_are_detected() -> None:
    payload = ("path = /" + "home/sample-user").encode("utf-32-le")
    matches = [label for text in _decode_text(payload) for _, label in _text_violations(text)]
    assert "local home path" in matches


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
