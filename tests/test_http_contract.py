import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from ai_tutor_content_agent.__main__ import build_runtime, main
from ai_tutor_content_agent.api.app import create_app

BASELINE = Path(__file__).resolve().parents[1] / "contracts/openapi-v1.json"


def test_live_openapi_matches_baseline_exactly(tmp_path: Path) -> None:
    service = build_runtime(tmp_path / "data", source_root=tmp_path)
    with TestClient(create_app(service, bearer_token="test-bearer")) as client:
        response = client.get("/openapi.json")
    assert response.status_code == 200
    schema = response.json()
    assert schema == json.loads(BASELINE.read_bytes())
    assert "ProblemDetails" in schema["components"]["schemas"]
    for path, operations in schema["paths"].items():
        assert path.startswith("/v1/")
        for operation in operations.values():
            for status in ("401", "422", "500"):
                problem = operation["responses"][status]["content"]["application/problem+json"]
                assert problem["schema"] == {"$ref": "#/components/schemas/ProblemDetails"}


@pytest.mark.parametrize(
    ("path", "marker"),
    [("/docs", "SwaggerUIBundle("), ("/redoc", '<redoc spec-url="/openapi.json"')],
)
def test_live_api_documentation_serves_html(tmp_path: Path, path: str, marker: str) -> None:
    service = build_runtime(tmp_path / "data", source_root=tmp_path)
    with TestClient(create_app(service, bearer_token="test-bearer")) as client:
        response = client.get(path)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert marker in response.text
    assert "/openapi.json" in response.text


def test_cli_exports_exact_openapi_baseline(tmp_path: Path) -> None:
    output = tmp_path / "export" / "openapi.json"
    assert main(["export-openapi", "--output", str(output)]) == 0
    assert output.read_bytes() == BASELINE.read_bytes()
