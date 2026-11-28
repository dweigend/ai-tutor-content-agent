# Runtime source

The [architecture](../../docs/concepts/architecture.md) defines the import
boundaries and the release format. Each area exposes contracts in its
`contracts.py` where another area needs to use it.

| Area | Entry point |
| --- | --- |
| [`sources`](sources/) | `LocalSourceLoader` parses course files into source spans. |
| [`workspace`](workspace/) | `SqliteWorkspace` stores the draft graph, targets and operation history. |
| [`bundle`](bundle/) | `ContractABundleCompiler` verifies, stages and publishes releases. |
| [`agent`](agent/) | `run_orchestrator` runs the model-driven tool loop. |
| [`api`](api/) | `create_app` adapts an injected job service to FastAPI. |

[`__init__.py`](__init__.py) lists the public Python exports.
[`__main__.py`](__main__.py) wires concrete services and implements the CLI.
