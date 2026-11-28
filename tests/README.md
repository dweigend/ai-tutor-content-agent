# Tests

Run `uv run pytest -q` from the repository root. Tests disable external
PydanticAI requests at startup and use local model doubles for model-dependent
behavior. Verification requires no external API or GPU calls.

| Coverage | Files |
| --- | --- |
| Architecture and repository hygiene | [`test_architecture_boundaries.py`](test_architecture_boundaries.py), [`test_repo_hygiene.py`](test_repo_hygiene.py) |
| Runtime areas and CLI | `test_sources.py`, `test_workspace.py`, `test_bundle.py`, `test_agent_loop.py`, `test_agent_routing.py`, `test_api.py`, `test_cli_smoke.py` |
| Published releases and pinned consumer | [`test_contract_a_consumer.py`](test_contract_a_consumer.py), [`test_e2e_offline.py`](test_e2e_offline.py) |
| Runnable documentation | [`test_doc_examples.py`](test_doc_examples.py) |
| HTTP and Python compatibility | [`test_http_contract.py`](test_http_contract.py), [`test_griffe_compat.py`](test_griffe_compat.py) |

See the [contract directory](../contracts/README.md) for baseline regeneration
and compatibility checks against a Git ref.
