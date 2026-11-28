# Documentation

The MkDocs Material site has four sections.

| Section | Page |
| --- | --- |
| Quickstart | [Run a job](quickstart.md) from the CLI or Python, follow its HTTP events and consume its release. |
| Concepts | [Architecture](concepts/architecture.md) defines module boundaries and Contract A v1. |
| Guides | [Operations and contracts](guides/operations-and-contracts.md) covers credentials, jobs and publication. |
| Reference | [Python API](reference/python-api.md) and [HTTP API](reference/http-api.md). |

Start at the [site overview](index.md). Use `uv run mkdocs serve` for local
preview and `uv run mkdocs build --strict` to check the site. Git ignores the
generated `site/` directory. The test suite runs the Python blocks in the
quickstart with the [offline course](examples/offline_course.py).
