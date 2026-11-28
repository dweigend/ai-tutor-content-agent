"""Compile, verify, and atomically publish Contract A v1 releases."""

import fcntl
import json
import os
import sqlite3
import stat
from collections.abc import Callable
from contextlib import AbstractContextManager, closing, nullcontext
from hashlib import file_digest, sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from ..workspace.contracts import DraftCheck, WorkspaceSnapshot
from ._rules import canonical_rule_payload
from .contracts import (
    PublishedRelease,
    PublishError,
    ReleaseIntegrityError,
    ReleaseManifest,
    VerificationFailedError,
    VerificationReport,
)
from .verifier import (
    active_snapshot,
    compiled_practice_families,
    public_spoiler_findings,
    valid_identifier,
    verify_active_snapshot,
)

_PUBLIC_SCHEMA = """
CREATE TABLE nodes(id TEXT PRIMARY KEY, kind TEXT NOT NULL, title TEXT NOT NULL);
CREATE TABLE edges(src TEXT, relation TEXT, dst TEXT, PRIMARY KEY(src, relation, dst));
CREATE INDEX edges_by_destination ON edges(dst, relation);
CREATE TABLE materials(id TEXT PRIMARY KEY, node_id TEXT REFERENCES nodes(id), kind TEXT,
                       text TEXT, source_ref TEXT, max_help INTEGER);
CREATE INDEX materials_by_node ON materials(node_id, id);
CREATE TABLE practice_families(task_id TEXT PRIMARY KEY, family TEXT NOT NULL);
CREATE TABLE aliases(term TEXT COLLATE NOCASE, node_id TEXT, PRIMARY KEY(term, node_id));
CREATE TABLE media_assets(id TEXT PRIMARY KEY, svg TEXT);
CREATE VIRTUAL TABLE materials_fts USING fts5(material_id UNINDEXED, title, text);
"""
_PRIVATE_SCHEMA = """
CREATE TABLE checks(step_id TEXT PRIMARY KEY, target_id TEXT, rule_kind TEXT,
                    rule_version INTEGER, rule_payload TEXT, transfer_family TEXT);
"""
_RELEASE_FILES = {"manifest.json", "public.sqlite", "private.sqlite"}


def _write_public(path: Path, snapshot: WorkspaceSnapshot, families: dict[str, str]) -> None:
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("PRAGMA journal_mode=DELETE")
        db.execute("PRAGMA foreign_keys=ON")
        db.executescript(_PUBLIC_SCHEMA)
        db.executemany(
            "INSERT INTO nodes VALUES (?, ?, ?)", ((n.id, n.kind, n.title) for n in snapshot.nodes)
        )
        db.executemany(
            "INSERT INTO edges VALUES (?, ?, ?)",
            ((e.src, e.relation, e.dst) for e in snapshot.edges),
        )
        db.executemany(
            "INSERT INTO materials VALUES (?, ?, ?, ?, ?, ?)",
            (
                (m.id, m.node_id, m.kind, m.text, m.source_ref, m.max_help)
                for m in snapshot.materials
            ),
        )
        db.executemany(
            "INSERT INTO aliases VALUES (?, ?)", ((a.term, a.node_id) for a in snapshot.aliases)
        )
        db.executemany(
            "INSERT INTO practice_families VALUES (?, ?)",
            families.items(),
        )
        db.executemany(
            "INSERT INTO media_assets VALUES (?, ?)",
            ((a.id, a.svg) for a in snapshot.media_assets),
        )
        db.execute("""
            INSERT INTO materials_fts
            SELECT m.id, n.title, m.text FROM materials AS m
            JOIN nodes AS n ON n.id = m.node_id ORDER BY m.id
        """)
        db.commit()
        db.execute("VACUUM")


def _payload(check: DraftCheck) -> str:
    payload = {**check.rule_payload, "task_id": check.task_id}
    if check.aspect_id is not None:
        payload["aspect_id"] = check.aspect_id
    return json.dumps(canonical_rule_payload(payload), ensure_ascii=False, allow_nan=False)


def _write_private(path: Path, snapshot: WorkspaceSnapshot, families: dict[str, str]) -> None:
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("PRAGMA journal_mode=DELETE")
        db.executescript(_PRIVATE_SCHEMA)
        db.executemany(
            "INSERT INTO checks VALUES (?, ?, ?, 1, ?, ?)",
            (
                (
                    c.step_id,
                    c.target_id,
                    c.rule_kind,
                    _payload(c),
                    families[c.task_id],
                )
                for c in snapshot.checks
            ),
        )
        db.commit()
        db.execute("VACUUM")


def _hash_file(path: Path) -> str:
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def _exists(path: Path) -> bool:
    return path.is_symlink() or path.exists()


def _open_regular_fd(dir_fd: int, name: str) -> int:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(name, flags, dir_fd=dir_fd)
    except OSError as exc:
        raise ValueError(f"Staged {name} must be a regular file") from exc
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError(f"Staged {name} must be a regular file")
    except BaseException:
        os.close(fd)
        raise
    return fd


def _read_regular_at(dir_fd: int, name: str) -> bytes:
    with os.fdopen(_open_regular_fd(dir_fd, name), "rb") as source:
        return source.read()


def _hash_regular_at(dir_fd: int, name: str) -> str:
    with os.fdopen(_open_regular_fd(dir_fd, name), "rb") as source:
        return file_digest(source, "sha256").hexdigest()


def _verify_files(directory: Path) -> ReleaseManifest:
    dir_flags = os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_NOFOLLOW", 0)
    try:
        dir_fd = os.open(directory, dir_flags)
    except OSError as exc:
        raise ValueError("Staged release must be a regular directory") from exc
    try:
        if set(os.listdir(dir_fd)) != _RELEASE_FILES:
            raise ValueError("Staged release must contain exactly the three Contract A files")
        manifest = ReleaseManifest.model_validate_json(_read_regular_at(dir_fd, "manifest.json"))
        if manifest.model_fields_set != ReleaseManifest.model_fields.keys():
            raise ValueError("Manifest is missing required Contract A fields")
        if not all(
            valid_identifier(value)
            for value in (manifest.course_id, manifest.revision, manifest.release_revision)
        ):
            raise ValueError("Manifest identifiers must contain 1 to 128 characters")
        if _hash_regular_at(dir_fd, manifest.public_file) != manifest.public_sha256:
            raise ValueError("Public database SHA-256 mismatch")
        if _hash_regular_at(dir_fd, manifest.private_file) != manifest.private_sha256:
            raise ValueError("Private database SHA-256 mismatch")
        return manifest
    finally:
        os.close(dir_fd)


def _manifest_fingerprint(manifest: ReleaseManifest) -> str:
    return sha256(manifest.model_dump_json().encode("utf-8")).hexdigest()[:24]


def _verify_public(path: Path, snapshot: WorkspaceSnapshot) -> None:
    with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro&immutable=1", uri=True)) as db:
        if db.execute("SELECT 1 FROM sqlite_schema WHERE lower(name) = 'checks'").fetchone():
            raise ValueError("Public database contains private grading checks")
        db.execute(
            "SELECT material_id FROM materials_fts WHERE materials_fts MATCH ?", ('"fts-probe"',)
        ).fetchall()
        finding = next(
            public_spoiler_findings(
                snapshot.checks,
                nodes=db.execute("SELECT id, kind, title FROM nodes ORDER BY id"),
                materials=db.execute(
                    "SELECT id, node_id, kind, text, source_ref, max_help "
                    "FROM materials ORDER BY id"
                ),
                aliases=db.execute("SELECT node_id, term FROM aliases ORDER BY term, node_id"),
                media=db.execute("SELECT id, svg FROM media_assets ORDER BY id"),
                families=db.execute(
                    "SELECT task_id, family FROM practice_families ORDER BY task_id"
                ),
            ),
            None,
        )
        if finding is not None:
            raise ValueError(f"{finding.code} in compiled public database: {finding.message}")
        indexed = db.execute(
            "SELECT material_id, title, text FROM materials_fts ORDER BY material_id"
        ).fetchall()
        expected = db.execute(
            "SELECT m.id, n.title, m.text FROM materials AS m JOIN nodes AS n ON m.node_id = n.id "
            "ORDER BY m.id"
        ).fetchall()
        if indexed != expected:
            raise ValueError("Full-text index rows do not match public materials and node titles")


def _write_bundle(
    directory: Path, snapshot: WorkspaceSnapshot, report: VerificationReport
) -> ReleaseManifest:
    public_path, private_path = directory / "public.sqlite", directory / "private.sqlite"
    families = compiled_practice_families(snapshot)
    _write_public(public_path, snapshot, families)
    _write_private(private_path, snapshot, families)
    manifest = ReleaseManifest(
        course_id=report.course_id,
        revision=report.revision,
        release_revision=report.release_revision,
        public_sha256=_hash_file(public_path),
        private_sha256=_hash_file(private_path),
    )
    (directory / "manifest.json").write_text(
        manifest.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    verified = _verify_files(directory)
    _verify_public(public_path, snapshot)
    return verified


def _install_stage(
    staged: Path,
    destination: Path,
    manifest: ReleaseManifest,
    commit_guard: Callable[[], AbstractContextManager[None]],
) -> None:
    try:
        with commit_guard():
            os.rename(staged, destination)
        return
    except OSError:
        if not _exists(destination):
            raise
    try:
        existing = _verify_files(destination)
    except (OSError, ValueError):
        existing = None
    if existing == manifest:
        return
    displaced = staged.parent / "damaged"
    with commit_guard():
        os.rename(destination, displaced)
        try:
            os.rename(staged, destination)
        except OSError:
            os.rename(displaced, destination)
            raise


def _publish_directory(
    staged: Path, destination: Path, commit_guard: Callable[[], AbstractContextManager[None]]
) -> None:
    name_hash = sha256(os.fsencode(destination.name)).hexdigest()
    lock = destination.parent / f".publish-{name_hash}.lock"
    # Keep the inode stable so every cooperating publisher locks the same file.
    fd = os.open(lock, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise PublishError("Release destination is reserved by another publisher") from error
        if _exists(destination):
            raise PublishError("Release directory already exists")
        with (staged / "manifest.json").open("r+b") as manifest:
            os.fsync(manifest.fileno())
        with commit_guard():
            os.rename(staged, destination)
    finally:
        os.close(fd)


class ContractABundleCompiler:
    """Convert a verified workspace snapshot into an immutable Contract A bundle."""

    def verify_and_stage(
        self,
        snapshot: WorkspaceSnapshot,
        *,
        stage_root: Path,
        revision: str,
        release_revision: str,
        commit_guard: Callable[[], AbstractContextManager[None]] = nullcontext,
    ) -> VerificationReport:
        """Return a report and stage the release only when the verification gate passes."""
        if not all(
            valid_identifier(value) for value in (snapshot.course_id, revision, release_revision)
        ):
            raise VerificationFailedError(
                "Course ID, revision, and release revision must contain 1 to 128 characters"
            )
        active = active_snapshot(snapshot)
        findings = tuple(verify_active_snapshot(active))
        identity = json.dumps(
            [active.model_dump_json(), revision, release_revision], ensure_ascii=False
        )
        digest = sha256(identity.encode("utf-8")).hexdigest()
        verification_id = f"v{snapshot.workspace_revision}-{digest[:24]}"
        passed = all(finding.severity != "error" for finding in findings)
        report = VerificationReport(
            verification_id=verification_id,
            course_id=snapshot.course_id,
            workspace_revision=snapshot.workspace_revision,
            revision=revision,
            release_revision=release_revision,
            passed=passed,
            findings=findings,
        )
        if not passed:
            return report

        stage_root = stage_root.absolute()
        try:
            stage_root.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(prefix=".stage-", dir=stage_root) as temp:
                staged = Path(temp) / "bundle"
                staged.mkdir()
                manifest = _write_bundle(staged, active, report)
                verification_id = f"{verification_id}-{_manifest_fingerprint(manifest)}"
                destination = stage_root / verification_id
                _install_stage(staged, destination, manifest, commit_guard)
        except (OSError, ValueError, sqlite3.Error) as error:
            raise VerificationFailedError(f"Could not stage release: {error}") from error
        return report.model_copy(
            update={"verification_id": verification_id, "staged_dir": str(destination)}
        )

    def publish_staged(
        self,
        report: VerificationReport,
        *,
        release_dir: Path,
        commit_guard: Callable[[], AbstractContextManager[None]] = nullcontext,
    ) -> PublishedRelease:
        """Verify staged files and move the directory to a new release path.

        Cooperating publishers are serialized with `fcntl.flock`. The `os.rename`
        assumes no uncooperative writer concurrently creates an empty `release_dir`.
        """
        if not report.passed or report.staged_dir is None:
            raise PublishError("Only a passing report with a staged directory can be published")
        staged = Path(report.staged_dir)
        try:
            if _exists(release_dir):
                raise PublishError("Release directory already exists")
            manifest = _verify_files(staged)
            if (manifest.course_id, manifest.revision, manifest.release_revision) != (
                report.course_id,
                report.revision,
                report.release_revision,
            ):
                raise PublishError("Staged manifest does not match the verification report")
            if not report.verification_id.endswith(f"-{_manifest_fingerprint(manifest)}"):
                raise PublishError("Staged manifest hashes do not match the verification report")
            if release_dir.parent.resolve().is_relative_to(staged.resolve()):
                raise PublishError("Release destination must be outside the staged directory")
            release_dir.parent.mkdir(parents=True, exist_ok=True)
            if staged.stat().st_dev != release_dir.parent.stat().st_dev:
                raise PublishError("Stage and release directories must be on the same filesystem")
            _publish_directory(staged, release_dir, commit_guard)
        except (OSError, ValueError) as error:
            raise PublishError(f"Could not publish staged release: {error}") from error
        return PublishedRelease(
            verification_id=report.verification_id,
            course_id=report.course_id,
            workspace_revision=report.workspace_revision,
            release_dir=str(release_dir.absolute()),
            manifest=manifest,
        )

    def verify_published(self, release: PublishedRelease) -> None:
        """Verify the current files against the originally published manifest."""
        try:
            manifest = _verify_files(Path(release.release_dir))
        except (OSError, ValueError) as error:
            raise ReleaseIntegrityError("Published bundle integrity check failed.") from error
        if (
            manifest != release.manifest
            or manifest.course_id != release.course_id
            or not release.verification_id.endswith(f"-{_manifest_fingerprint(manifest)}")
        ):
            raise ReleaseIntegrityError("Published bundle integrity check failed.")
