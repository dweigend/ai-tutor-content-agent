# AI Tutor Content Agent

Prepare course material from local sources and publish an immutable release for
AI Tutor Core. The agent drafts in a persistent SQLite workspace. A deterministic
verification gate checks the draft before publication.

- [Quickstart](quickstart.md) prepares a course from the CLI and runs an offline job in Python.
- [Concepts](concepts/architecture.md) explains the workspace, module boundaries and release format.
- [Guides](guides/operations-and-contracts.md) covers credentials, model routing, job monitoring and release handoff.
- [Reference](reference/python-api.md) lists the public Python imports and links to the [HTTP endpoints](reference/http-api.md).
