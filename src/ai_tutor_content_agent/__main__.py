"""Parse commands and compose the content agent's runtime services."""

import argparse
import asyncio
import json
import os
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import partial
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import get_args
from uuid import uuid4

import uvicorn

from .agent.contracts import (
    AgentRole,
    BundleIntegrityError,
    CredentialStoreError,
    Finish,
    JobCancellation,
    JobConflictError,
    JobEvent,
    JobInputError,
    JobNotFoundError,
    JobRequest,
    JobRunResult,
    ModelProfile,
    PaidFallbackForbiddenError,
    PublicBundleDescriptor,
    PublishedRelease,
    RouteResolutionError,
)
from .agent.orchestrator import OrchestratorDeps, project_outcome, run_orchestrator
from .agent.routing import AppOwnedCodexCredentialSource, ModelOverrides, ModelRouteFactory
from .api.app import create_app
from .api.auth import is_loopback_host, validate_bearer_token
from .api.worker import InProcessJobService
from .bundle.calculator import ExerciseTemplateRenderer
from .bundle.compiler import ContractABundleCompiler
from .bundle.contracts import ReleaseIntegrityError
from .sources.contracts import SourceLoadError
from .sources.loader import LocalSourceLoader
from .workspace.store import SqliteWorkspace

_DEFAULT_PROFILE = "codex-default"


def _configured_profiles() -> dict[str, ModelProfile]:
    roles: tuple[AgentRole, ...] = get_args(AgentRole.__value__)
    routes = {
        _DEFAULT_PROFILE: "openai-codex:gpt-5.4",
        "openai-api": "openai:gpt-4.1",
        "openrouter": "openrouter:openai/gpt-4.1",
    }
    allow_fallback = os.getenv("CONTENT_AGENT_ALLOW_PAID_FALLBACK", "").lower() == "true"
    return {
        name: ModelProfile(
            name=name,
            routes=dict.fromkeys(roles, route),
            fallback_routes=(
                dict.fromkeys(roles, routes["openai-api"]) if name == _DEFAULT_PROFILE else {}
            ),
            allow_paid_fallback=allow_fallback,
        )
        for name, route in routes.items()
    }


def _route_factory(data_dir: Path) -> ModelRouteFactory:
    return ModelRouteFactory(
        data_dir,
        openai_api_key=os.getenv("OPENAI_API_KEY"),
        openrouter_api_key=os.getenv("OPENROUTER_API_KEY"),
    )


def _open_trusted_data_dir(data_dir: Path) -> int:
    data_dir.parent.mkdir(parents=True, exist_ok=True)
    created = False
    try:
        os.mkdir(data_dir, 0o700)
        created = True
    except FileExistsError:
        pass
    flags = os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(data_dir, flags)
    try:
        if created:
            os.fchmod(fd, 0o700)
        info = os.fstat(fd)
        if info.st_uid != os.getuid() or (info.st_mode & 0o022) != 0:
            raise PermissionError(
                "Data directory must be owned by the current user and not group/world writable"
            )
    except BaseException:
        os.close(fd)
        raise
    return fd


def _ensure_private_subdir(root_fd: int, root_path: Path, name: str) -> Path:
    created = False
    try:
        os.mkdir(name, 0o700, dir_fd=root_fd)
        created = True
    except FileExistsError:
        pass
    flags = os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(name, flags, dir_fd=root_fd)
    try:
        if created:
            os.fchmod(fd, 0o700)
        info = os.fstat(fd)
        if info.st_uid != os.getuid() or (info.st_mode & 0o7777) != 0o700:
            raise PermissionError("Private runtime directory must be owner-only (0700)")
    finally:
        os.close(fd)
    return root_path / name


def _ensure_private_dir(path: Path) -> Path:
    root_fd = _open_trusted_data_dir(path.parent)
    try:
        return _ensure_private_subdir(root_fd, path.parent, path.name)
    finally:
        os.close(root_fd)


@dataclass(frozen=True)
class _RuntimeJobRunner:
    data_dir: Path
    source_root: Path
    release_dir: Path | None
    sources: LocalSourceLoader
    compiler: ContractABundleCompiler
    renderer: ExerciseTemplateRenderer
    route_factory: ModelRouteFactory
    override_models: ModelOverrides | None

    def _source_dir(self, request: JobRequest) -> Path:
        path = self.source_root / request.source_dir
        try:
            self.sources.validate_directory(path)
        except (OSError, SourceLoadError, ValueError):
            raise JobInputError(
                "Source directory must be a directory within the allowed root."
            ) from None
        return path

    def _release_destination(self, request: JobRequest) -> Path:
        return self.release_dir or (
            self.data_dir / "releases" / request.course_id / request.release_revision
        )

    def admit(self, request: JobRequest, profile: ModelProfile) -> None:
        """Check source access, release availability, and model routing."""
        self._source_dir(request)
        if request.publish and os.path.lexists(self._release_destination(request)):
            raise JobConflictError("Release destination already exists")
        try:
            self.route_factory.resolve(
                "orchestrator",
                self.route_factory.freeze(profile),
                override_models=self.override_models,
            )
        except PaidFallbackForbiddenError:
            raise
        except (CredentialStoreError, RouteResolutionError):
            raise JobInputError("Model route is unavailable. Run probe for details.") from None

    def verify_published(self, release: PublishedRelease) -> PublicBundleDescriptor:
        """Verify a published release and return its path-free descriptor."""
        try:
            self.compiler.verify_published(release)
        except ReleaseIntegrityError:
            raise BundleIntegrityError("Published bundle integrity check failed.") from None
        return PublicBundleDescriptor.from_release(release)

    async def run_job(
        self,
        job_id: str,
        request: JobRequest,
        profile: ModelProfile,
        on_event: Callable[[JobEvent], None],
        cancel_event: JobCancellation,
    ) -> JobRunResult:
        """Run the orchestrator and publish a passing release if requested."""
        cancel_event.check()
        source = self._source_dir(request)
        root_fd = _open_trusted_data_dir(self.data_dir)
        try:
            workspace_dir = _ensure_private_subdir(root_fd, self.data_dir, "workspaces")
            stage_base = _ensure_private_subdir(root_fd, self.data_dir, "stage")
        finally:
            os.close(root_fd)
        with SqliteWorkspace(workspace_dir / f"{job_id}.sqlite", request.course_id) as workspace:
            deps = OrchestratorDeps(
                sources=self.sources,
                workspace=workspace,
                compiler=self.compiler,
                renderer=self.renderer,
                job_id=job_id,
                run_id=uuid4().hex,
                stage_root=stage_base / job_id,
                revision=request.revision,
                release_revision=request.release_revision,
                frozen_routes=self.route_factory.freeze(profile),
                route_factory=self.route_factory,
                source_dir=source,
                override_models=self.override_models,
                event_sink=on_event,
                cancel_event=cancel_event,
            )
            outcome = await run_orchestrator(
                f"Prepare and verify course {request.course_id!r} from the configured sources.",
                deps,
            )
            public_outcome = project_outcome(
                outcome, workspace, blocked_code=deps.last_blocked_code
            )

        report = deps.latest_report
        release = None
        if request.publish and isinstance(outcome, Finish) and report is not None and report.passed:
            release = await cancel_event.run_io(
                partial(
                    self.compiler.publish_staged,
                    report,
                    release_dir=self._release_destination(request),
                    commit_guard=partial(cancel_event.commit, publication=True),
                )
            )
        return JobRunResult(
            outcome=public_outcome,
            published_release=release,
        )


def build_runtime(
    data_dir: Path,
    *,
    source_root: Path | None = None,
    release_dir: Path | None = None,
    profiles: Mapping[str, ModelProfile] | None = None,
    default_profile: str = _DEFAULT_PROFILE,
    override_models: ModelOverrides | None = None,
) -> InProcessJobService:
    """Wire the runtime, optionally replacing provider models for offline use."""
    try:
        root = (source_root or Path.cwd()).resolve(strict=True)
        if not root.is_dir():
            raise NotADirectoryError
    except (OSError, RuntimeError):
        raise JobInputError("Source directory must be an existing directory.") from None
    runner = _RuntimeJobRunner(
        data_dir=data_dir.absolute(),
        source_root=root,
        release_dir=release_dir,
        sources=LocalSourceLoader(directory_root=root),
        compiler=ContractABundleCompiler(),
        renderer=ExerciseTemplateRenderer(),
        route_factory=_route_factory(data_dir),
        override_models=dict(override_models) if override_models is not None else None,
    )
    return InProcessJobService(
        _configured_profiles() if profiles is None else profiles,
        default_profile,
        runner,
        integrity=runner,
        admit=runner.admit,
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ai-tutor-content-agent",
        description="Prepare and publish verified course bundles.",
    )
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--data-dir", type=Path, default=os.getenv("CONTENT_AGENT_DATA_DIR", "./data")
    )
    commands = parser.add_subparsers(dest="command", required=True)
    default_profile = os.getenv("CONTENT_AGENT_DEFAULT_PROFILE") or _DEFAULT_PROFILE

    serve = commands.add_parser("serve", parents=[common], help="Serve the content agent API.")
    serve.add_argument("--host", default=os.getenv("CONTENT_AGENT_HOST", "127.0.0.1"))
    serve.add_argument("--port", type=int, default=os.getenv("CONTENT_AGENT_PORT", "8000"))
    serve.add_argument("--bearer-token", default=os.getenv("CONTENT_AGENT_BEARER_TOKEN", ""))
    serve.add_argument("--default-profile", default=default_profile)
    serve.add_argument("--source-root", type=Path, default=Path.cwd())
    serve.add_argument("--allow-non-loopback", action="store_true")

    run = commands.add_parser("run", parents=[common], help="Run a content preparation job.")
    run.add_argument("--course-id", required=True)
    run.add_argument("--source-dir", required=True)
    run.add_argument("--revision", required=True)
    run.add_argument("--release-revision", required=True)
    run.add_argument("--profile", default=default_profile)
    run.add_argument("--publish", action="store_true")
    run.add_argument("--release-dir", type=Path)

    login = commands.add_parser("login", parents=[common], help="Store app-owned credentials.")
    login.add_argument("--from-stdin", action="store_true")
    login.add_argument("--access-token-env", default="CONTENT_AGENT_CODEX_ACCESS_TOKEN")
    login.add_argument("--refresh-token-env", default="CONTENT_AGENT_CODEX_REFRESH_TOKEN")
    login.add_argument("--account-id", default=os.getenv("CONTENT_AGENT_CODEX_ACCOUNT_ID"))

    probe = commands.add_parser("probe", parents=[common], help="Check model routes offline.")
    probe.add_argument("--profile", default=default_profile)
    for command, filename in (
        ("export-openapi", "openapi-v1.json"),
        ("export-griffe", "griffe-baseline.json"),
    ):
        export = commands.add_parser(command, help=f"Write {filename}.")
        export.add_argument("--output", type=Path, default=Path("contracts") / filename)
    return parser


def _serve(args: argparse.Namespace) -> int:
    try:
        token = validate_bearer_token(args.bearer_token)
        if not is_loopback_host(args.host) and (
            not args.allow_non_loopback or len(token) < 32 or len(set(token)) < 16
        ):
            raise ValueError(
                "Non-loopback binding requires --allow-non-loopback and a strong Bearer token"
            )
        service = build_runtime(
            args.data_dir, source_root=args.source_root, default_profile=args.default_profile
        )
    except (JobInputError, ValueError) as error:
        print(str(error), file=sys.stderr)
        return 2
    # Let lifespan cancel jobs even if clients are still following their events.
    uvicorn.run(
        create_app(service, bearer_token=token),
        host=args.host,
        port=args.port,
        timeout_graceful_shutdown=5,
    )
    return 0


def _nonblank(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError
    return value


def _login_fields(args: argparse.Namespace) -> tuple[str, str, str]:
    if args.from_stdin:
        payload = json.load(sys.stdin)
        if not isinstance(payload, dict) or set(payload) != {
            "access_token",
            "refresh_token",
            "account_id",
        }:
            raise ValueError
        access, refresh, account = (
            payload[key] for key in ("access_token", "refresh_token", "account_id")
        )
    else:
        access = os.getenv(args.access_token_env)
        refresh = os.getenv(args.refresh_token_env)
        account = args.account_id
    return _nonblank(access), _nonblank(refresh), _nonblank(account)


def _login(args: argparse.Namespace) -> int:
    try:
        credentials = _login_fields(args)
        AppOwnedCodexCredentialSource(args.data_dir).save_tokens(*credentials)
    except (CredentialStoreError, OSError, ValueError):
        print(
            "Could not store app-owned credentials. Check the login inputs and data directory.",
            file=sys.stderr,
        )
        return 1
    print("App-owned credentials saved.")
    return 0


def _probe(args: argparse.Namespace) -> int:
    factory = _route_factory(args.data_dir)
    try:
        frozen = factory.freeze(_configured_profiles()[args.profile])
    except (KeyError, RouteResolutionError):
        print(json.dumps({"status": "error", "error": "Unknown or invalid profile."}))
        return 1

    roles = {}
    ready = True
    for role, route in frozen.routes.items():
        try:
            _, resolved = factory.resolve(role, frozen)
        except PaidFallbackForbiddenError:
            roles[role] = {"status": "error", "route": route, "error": "Paid fallback is disabled."}
            ready = False
        except (CredentialStoreError, RouteResolutionError) as error:
            roles[role] = {"status": "error", "route": route, "error": str(error)}
            ready = False
        else:
            roles[role] = {"status": "ready", "route": resolved}
    print(
        json.dumps(
            {"profile": args.profile, "status": "ready" if ready else "error", "roles": roles}
        )
    )
    return 0 if ready else 1


async def _run(args: argparse.Namespace) -> int:
    try:
        request = JobRequest(
            course_id=args.course_id,
            source_dir=args.source_dir,
            revision=args.revision,
            release_revision=args.release_revision,
            profile=args.profile,
            publish=args.publish,
        )
        service = build_runtime(
            args.data_dir, source_root=Path(request.source_dir), release_dir=args.release_dir
        )
        job = service.create_job(request.model_copy(update={"source_dir": "."}))
    except (JobConflictError, JobInputError, JobNotFoundError, PaidFallbackForbiddenError) as error:
        print(json.dumps({"status": "failed", "error": str(error)}))
        return 1
    except ValueError:
        print(json.dumps({"status": "failed", "error": "Invalid job inputs."}))
        return 1

    try:
        async for _ in service.subscribe_events(job.job_id):
            pass
        record = service.get_job(job.job_id)
        print(record.model_dump_json())
        return 0 if record.status == "completed" else 1
    finally:
        await service.shutdown()


def _canonical_json(data: object) -> str:
    return json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def _export_openapi() -> str:
    with TemporaryDirectory() as directory:
        root = Path(directory)
        service = build_runtime(root / "data", source_root=root)
        app = create_app(service, bearer_token=uuid4().hex)
        return _canonical_json(app.openapi())


def _export_griffe() -> str:
    try:
        from griffe import dump
    except ImportError as error:
        raise SystemExit("Install the docs dependency group to export Griffe.") from error

    source = Path(__file__).resolve().parent.parent
    output = StringIO()
    if dump(
        ["ai_tutor_content_agent"], output=output, search_paths=[source], allow_inspection=False
    ):
        raise SystemExit("Griffe could not export ai_tutor_content_agent.")

    def portable_path(filepath: str) -> str:
        path = Path(filepath)
        return (path.relative_to(source) if path.is_absolute() else path).as_posix()

    def portable_node(node: dict[str, object]) -> dict[str, object]:
        filepath = node.get("filepath")
        if isinstance(filepath, str):
            node["filepath"] = portable_path(filepath)
        elif isinstance(filepath, list):
            node["filepath"] = [portable_path(path) for path in filepath]
        node.pop("git_info", None)
        if node.get("kind") == "type alias":
            node.setdefault("type_parameters", [])
        return node

    return _canonical_json(json.loads(output.getvalue(), object_hook=portable_node))


def _write_export(output: Path, contents: str) -> int:
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(contents, encoding="utf-8", newline="\n")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run the requested command and return its process exit status."""
    args = _parser().parse_args(argv)
    match args.command:
        case "serve":
            return _serve(args)
        case "login":
            return _login(args)
        case "probe":
            return _probe(args)
        case "export-openapi":
            return _write_export(args.output, _export_openapi())
        case "export-griffe":
            return _write_export(args.output, _export_griffe())
        case _:
            return asyncio.run(_run(args))


if __name__ == "__main__":
    raise SystemExit(main())
