# Quickstart

Use Python 3.12 or later and run these commands from the repository root.

## Prepare a course from the command line

Install the project. For the default `codex-default` profile, set
`CONTENT_AGENT_CODEX_ACCESS_TOKEN`, `CONTENT_AGENT_CODEX_REFRESH_TOKEN` and
`CONTENT_AGENT_CODEX_ACCOUNT_ID` in your shell before running `login`.

```sh
uv sync
uv run ai-tutor-content-agent login
uv run ai-tutor-content-agent probe
```

For PDF sources, install the optional dependency with `uv sync --locked --extra pdf`.

Put your course files in `./course`. Once `probe` reports that the profile is ready,
run a job with publication enabled. This example writes the verified release to
`./data/releases/arithmetic/release-1`.

```sh
uv run ai-tutor-content-agent run --course-id arithmetic --source-dir ./course \
  --revision draft-1 --release-revision release-1 --publish
```

Use `run --release-dir` to choose the destination. It must be on the same
filesystem as the staging directory so publication can use an atomic rename.
Omit `--publish` to stop after staging. The `run` command exits with `0` for a
completed job and `1` for a blocked or failed job.

To submit jobs over HTTP, set `CONTENT_AGENT_BEARER_TOKEN` in your shell and start
the loopback server. HTTP requests resolve their source directories under
`--source-root`.

```sh
uv run ai-tutor-content-agent serve --source-root ./course
```

Open [Swagger UI](http://127.0.0.1:8000/docs) and authorize requests with your
Bearer token. See the [operations guide](guides/operations-and-contracts.md) for
credential handling, routing and release handoff.

## Run and publish an offline Python job

Run each Python example independently from the repository root with
`uv run python -B`. The [sample course](examples/offline_course.py) writes one lesson
and supplies a PydanticAI `FunctionModel` that scripts the tool calls. It needs
no provider credentials. `build_runtime` wires the production
`LocalSourceLoader` and `ContractABundleCompiler` around that model.

```python
import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory

from docs.examples.offline_course import offline_course

from ai_tutor_content_agent.__main__ import build_runtime


async def main():
    with TemporaryDirectory() as directory:
        root = Path(directory)
        sources, request, model = offline_course(root)
        release = root / "release"
        service = build_runtime(
            root / "data", source_root=sources, release_dir=release,
            override_models={"orchestrator": model},
        )
        try:
            job = service.create_job(request)
            async for event in service.subscribe_events(job.job_id):
                print(event.seq, event.event_type)
            record = service.get_job(job.job_id)
            assert record.status == "completed", record
            assert record.outcome is not None and record.outcome.verification_id
            assert {path.name for path in release.iterdir()} == {
                "manifest.json", "public.sqlite", "private.sqlite",
            }
        finally:
            await service.shutdown()


asyncio.run(main())
```

## Drive HTTP and SSE in process

FastAPI's `TestClient` drives the same service without a network listener.
Following the event stream to the terminal event gives you a completed job to
inspect.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi.testclient import TestClient

from docs.examples.offline_course import offline_course

from ai_tutor_content_agent.__main__ import build_runtime
from ai_tutor_content_agent.api.app import create_app

with TemporaryDirectory() as directory:
    root = Path(directory)
    sources, request, model = offline_course(root)
    service = build_runtime(
        root / "data", source_root=sources, override_models={"orchestrator": model},
    )
    token = "offline-example"
    app = create_app(service, bearer_token=token)
    with TestClient(app, headers={"Authorization": f"Bearer {token}"}) as client:
        profiles = client.get("/v1/profiles").raise_for_status()
        assert profiles.json() and profiles.headers["X-Request-ID"]
        payload = request.model_dump(mode="json")
        headers = {"Idempotency-Key": "publish-arithmetic"}
        queued = client.post("/v1/jobs", json=payload, headers=headers)
        assert queued.status_code == 202
        job_url = f"/v1/jobs/{queued.json()['job_id']}"
        assert client.post("/v1/jobs", json=payload, headers=headers).json()["job_id"] == (
            queued.json()["job_id"]
        )
        events = client.get(f"{job_url}/events").raise_for_status()
        assert events.headers["Content-Type"].startswith("text/event-stream")
        assert "event: job_completed" in events.text
        status = client.get(job_url).raise_for_status().json()
        bundle = client.get(f"{job_url}/bundle").raise_for_status()
        assert bundle.headers["X-Request-ID"] and status["status"] == "completed"
        assert bundle.json() == status["bundle"]
        assert bundle.json()["public_file"] == "public.sqlite"
        assert bundle.json()["private_file"] == "private.sqlite"
        assert {"source_dir", "release_dir"}.isdisjoint(bundle.json())
        assert str(root) not in bundle.text
```

## Read and grade a published release

The pinned `ai-tutor-core` dev dependency includes the read-only consumer.
Publish the sample again, then open its manifest and inspect the exercise.

```python
import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory

from ai_tutor_core.course.grader import SqliteCheckGrader
from ai_tutor_core.course.manifest import BundleManifest
from ai_tutor_core.course.material import SqliteCourseMaterialReader
from ai_tutor_core.tutor.types import EvidenceVerdict, HelpLevel, PracticeContext

from docs.examples.offline_course import offline_course

from ai_tutor_content_agent.__main__ import build_runtime


async def main():
    with TemporaryDirectory() as directory:
        root = Path(directory)
        sources, request, model = offline_course(root)
        release = root / "release"
        service = build_runtime(
            root / "data", source_root=sources, release_dir=release,
            override_models={"orchestrator": model},
        )
        try:
            job = service.create_job(request)
            async for _ in service.subscribe_events(job.job_id):
                pass
            assert service.get_job(job.job_id).status == "completed"
        finally:
            await service.shutdown()

        manifest = BundleManifest(release)
        manifest.verify_database("public")
        manifest.verify_database("private")
        reader = SqliteCourseMaterialReader(release)
        materials = reader.material(manifest.course, PracticeContext(ref="add"))
        assert isinstance(materials, tuple)
        assert {item.max_help: item.text for item in materials} == {
            HelpLevel(0): "What is 2 + 3?",
            HelpLevel(1): "Count on from the larger number.",
        }
        grader = SqliteCheckGrader(release)
        verdict = grader.check(manifest.course, "add", "5")
        assert verdict.verdict is EvidenceVerdict.VERIFIED_CORRECT


asyncio.run(main())
```
