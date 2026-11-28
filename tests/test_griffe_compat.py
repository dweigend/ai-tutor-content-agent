import json
import os
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from griffe import (
    Alias,
    Attribute,
    Class,
    Expr,
    ExprCall,
    ExprKeyword,
    ExprName,
    Module,
    ModulesCollection,
    Object,
    find_breaking_changes,
    load,
)

from ai_tutor_content_agent import __all__ as live_exports
from ai_tutor_content_agent.__main__ import _export_griffe, build_runtime
from ai_tutor_content_agent.api.app import create_app

ROOT = Path(__file__).resolve().parents[1]
_ADDITIVE_MAPS = frozenset(
    {"paths", "schemas", "securitySchemes", "properties", "responses", "content", "headers"}
)
_DESCRIPTIVE_FIELDS = frozenset({"title", "summary", "description", "example", "examples"})
_ADDITIVE_METADATA = frozenset({"headers", "x-event-schema"})


def _assert_exports_preserved(previous: Module, current: list[str]) -> None:
    assert previous.exports is not None, "Baseline must declare __all__"
    missing = {str(export) for export in previous.exports} - set(current)
    assert not missing, f"Missing from __all__: {', '.join(sorted(missing))}"


def _baseline() -> str:
    return (ROOT / "contracts/griffe-baseline.json").read_text(encoding="utf-8")


def _previous_module(baseline: str) -> Module:
    previous = Module.from_json(json.dumps(json.loads(baseline)["ai_tutor_content_agent"]))
    ModulesCollection().set_member(previous.name, previous)
    _restore_model_scopes(previous)
    return previous


def _restore_scope(expression: str | Expr | None, scope: Class) -> None:
    if isinstance(expression, Expr):
        for part in expression.iterate():
            if isinstance(part, ExprName) and part.parent is None:
                part.parent = scope


def _restore_model_scopes(parent: Module | Class) -> None:
    # Griffe's JSON preserves the expressions, but drops their lexical scopes.
    for member in parent.members.values():
        if isinstance(member, Class):
            for base in member.bases:
                _restore_scope(base, member)
        if isinstance(member, Module | Class):
            _restore_model_scopes(member)
        elif isinstance(parent, Class) and isinstance(member, Attribute):
            _restore_scope(member.annotation, parent)
            _restore_scope(member.value, parent)


def _assert_python_compatible(previous: Module, current: Object | Alias) -> None:
    changes = [change.explain() for change in find_breaking_changes(previous, current)]
    assert not changes, "\n".join(changes)
    assert current.exports is not None, "Current package must declare __all__"
    _assert_exports_preserved(previous, [str(export) for export in current.exports])
    for export in sorted(map(str, previous.exports or ())):
        before = previous[export]
        if before.is_alias:
            before = before.final_target
        if isinstance(before, Class) and _is_pydantic_model(before):
            after = current[export]
            if after.is_alias:
                after = after.final_target
            assert isinstance(after, Class), f"{export}: no longer a class"
            _assert_model_fields_compatible(before, after)


def _is_pydantic_model(model: Class) -> bool:
    return any(
        (base if isinstance(base, str) else base.canonical_path).rsplit(".", 1)[-1]
        in {"BaseModel", "StrictModel"}
        for ancestor in (model, *model.mro())
        for base in ancestor.bases
    )


def _model_fields(model: Class) -> dict[str, Attribute]:
    fields: dict[str, Attribute] = {}
    for name, member in model.all_members.items():
        if name.startswith("_") or name == "model_config":
            continue
        target = member.final_target if isinstance(member, Alias) else member
        if (
            isinstance(target, Attribute)
            and "property" not in target.labels
            and target.annotation is not None
            and getattr(target.annotation, "canonical_path", None)
            not in {"typing.ClassVar", "typing_extensions.ClassVar"}
        ):
            fields[name] = target
    return fields


def _field_type_signature(field: Attribute) -> str:
    annotation = field.annotation
    if annotation is None:
        return ""
    if isinstance(annotation, Expr):
        return annotation.canonical_path if isinstance(annotation, ExprName) else str(annotation)
    return str(annotation)


def _is_required(field: Attribute) -> bool:
    value = field.value
    if not isinstance(value, ExprCall) or value.canonical_path != "pydantic.Field":
        return value is None or value == "..."
    for argument in value.arguments:
        if not isinstance(argument, ExprKeyword):
            return argument == "..."
        if argument.name == "default":
            return argument.value == "..."
        if argument.name == "default_factory":
            return False
    return True


def _assert_model_fields_compatible(before: Class, after: Class) -> None:
    old_fields, new_fields = _model_fields(before), _model_fields(after)
    removed = old_fields.keys() - new_fields.keys()
    assert not removed, f"{before.name}: removed fields {', '.join(sorted(removed))}"
    old_required = {name for name, field in old_fields.items() if _is_required(field)}
    new_required = {name for name, field in new_fields.items() if _is_required(field)}
    added = new_required - old_required
    assert not added, f"{before.name}: added required fields {', '.join(sorted(added))}"
    for name in sorted(old_fields):
        before_type = _field_type_signature(old_fields[name])
        after_type = _field_type_signature(new_fields[name])
        assert before_type == after_type, (
            f"{before.name}.{name}: field type changed from {before_type!r} to {after_type!r}"
        )


def _git_contract(commit: str, filename: str) -> str:
    path = f"{commit}:contracts/{filename}"
    if subprocess.run(["git", "cat-file", "-e", path], cwd=ROOT, capture_output=True).returncode:
        pytest.skip(f"Base commit {commit[:12]} predates contracts/{filename}.")
    return subprocess.run(
        ["git", "show", "--end-of-options", path],
        cwd=ROOT,
        check=True,
        capture_output=True,
        encoding="utf-8",
    ).stdout


def _assert_openapi_shape(
    old: object, new: object, path: str, *, additive_map: bool = False
) -> None:
    # Compare published wire shapes conservatively. Allow additive entries in
    # named maps and ignore descriptive metadata and its edits.
    if isinstance(old, dict) and isinstance(new, dict):
        ignored = frozenset() if additive_map else _DESCRIPTIVE_FIELDS
        _assert_openapi_mapping(old, new, path, ignored, additive_map)
    elif isinstance(old, list) and isinstance(new, list):
        if path.endswith("/required"):
            assert set(old) == set(new), f"{path}: required fields changed"
        else:
            assert len(old) == len(new), f"{path}: list length changed"
            for index, (before, after) in enumerate(zip(old, new, strict=True)):
                _assert_openapi_shape(before, after, f"{path}/{index}")
    else:
        assert type(old) is type(new) and old == new, f"{path}: {old!r} changed to {new!r}"


def _assert_openapi_mapping(
    old: dict[str, object],
    new: dict[str, object],
    path: str,
    ignored: frozenset[str],
    additive_map: bool,
) -> None:
    missing = old.keys() - new.keys() - ignored
    assert not missing, f"{path}: removed {', '.join(sorted(missing))}"
    if not additive_map:
        added = new.keys() - old.keys() - ignored - _ADDITIVE_METADATA
        assert not added, f"{path}: added {', '.join(sorted(added))}"
    for key in old.keys() - ignored:
        _assert_openapi_shape(
            old[key],
            new[key],
            f"{path}/{key}",
            additive_map=not additive_map and key in _ADDITIVE_MAPS,
        )


def _assert_openapi_compatible(old: dict[str, object], new: dict[str, object]) -> None:
    # OpenAPI info contains descriptive metadata and the API's version label.
    _assert_openapi_mapping(old, new, "#", frozenset({"info"}), False)


def test_public_python_api_is_compatible_with_baseline() -> None:
    baseline = _baseline()
    current = load("ai_tutor_content_agent", search_paths=[ROOT / "src"], allow_inspection=False)
    _assert_python_compatible(_previous_module(baseline), current)
    assert _export_griffe() == baseline


@pytest.fixture
def compat_base_ref() -> str:
    ref = os.getenv("AI_TUTOR_COMPAT_BASE_REF")
    if not ref:
        pytest.skip("Set AI_TUTOR_COMPAT_BASE_REF to compare against a Git baseline.")
    resolved = subprocess.run(
        ["git", "rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}"],
        cwd=ROOT,
        capture_output=True,
        encoding="utf-8",
    )
    assert resolved.returncode == 0, f"Invalid AI_TUTOR_COMPAT_BASE_REF: {ref!r}"
    return resolved.stdout.strip()


def test_public_python_api_is_compatible_with_git_base(compat_base_ref: str) -> None:
    previous = _previous_module(_git_contract(compat_base_ref, "griffe-baseline.json"))
    current = load("ai_tutor_content_agent", search_paths=[ROOT / "src"], allow_inspection=False)
    _assert_python_compatible(previous, current)


def test_live_openapi_is_compatible_with_git_base(compat_base_ref: str, tmp_path: Path) -> None:
    previous = json.loads(_git_contract(compat_base_ref, "openapi-v1.json"))
    service = build_runtime(tmp_path / "data", source_root=tmp_path)
    with TestClient(create_app(service, bearer_token="test-bearer")) as client:
        current = client.get("/openapi.json").raise_for_status().json()
    _assert_openapi_compatible(previous, current)


def test_removed_python_method_is_detected_against_previous_export() -> None:
    previous = _previous_module(_baseline())
    current = _previous_module(_export_griffe())
    current["agent"]["contracts"]["JobServicePort"].del_member("create_job")
    with pytest.raises(AssertionError, match=r"JobServicePort.create_job"):
        _assert_python_compatible(previous, current)


def test_added_required_pydantic_field_is_detected() -> None:
    previous = _previous_module(_baseline())
    current = _previous_module(_baseline())
    span = current["SourceSpan"].final_target
    span.set_member("new_required", Attribute("new_required", annotation="str"))
    with pytest.raises(AssertionError, match=r"SourceSpan: added required fields new_required"):
        _assert_python_compatible(previous, current)


def test_property_replaced_by_required_field_is_detected() -> None:
    previous = _previous_module(_baseline())
    current = _previous_module(_baseline())
    op_key = current["OpKey"].final_target
    op_key.set_member("canonical", Attribute("canonical", annotation="str"))
    with pytest.raises(AssertionError, match=r"OpKey: added required fields canonical"):
        _assert_python_compatible(previous, current)


def test_changed_pydantic_field_type_is_detected() -> None:
    previous = _previous_module(_baseline())
    current = _previous_module(_baseline())
    span = current["SourceSpan"].final_target
    span.set_member("text", Attribute("text", annotation="int"))
    with pytest.raises(AssertionError, match=r"SourceSpan\.text: field type changed"):
        _assert_python_compatible(previous, current)


def test_added_inherited_required_field_is_detected() -> None:
    previous = _previous_module(_baseline())
    current = _previous_module(_baseline())
    base = current["agent"]["contracts"]["_AgentModel"]
    base.set_member("tenant", Attribute("tenant", annotation="str"))
    with pytest.raises(AssertionError, match=r"added required fields tenant"):
        _assert_python_compatible(previous, current)


def test_added_required_few_shot_reference_field_is_detected() -> None:
    previous = _previous_module(_baseline())
    current = _previous_module(_baseline())
    ref = current["FewShotReference"].final_target
    ref.set_member("extra_required", Attribute("extra_required", annotation="str"))
    with pytest.raises(
        AssertionError, match=r"FewShotReference: added required fields extra_required"
    ):
        _assert_python_compatible(previous, current)


def test_removed_optional_pydantic_field_is_detected() -> None:
    previous = _previous_module(_baseline())
    current = _previous_module(_baseline())
    current["ModelProfile"].final_target.del_member("allow_paid_fallback")
    with pytest.raises(AssertionError, match=r"ModelProfile.allow_paid_fallback"):
        _assert_python_compatible(previous, current)


@pytest.mark.parametrize(
    ("path", "removed"),
    [
        (("components", "schemas", "JobEvent", "properties"), "payload"),
        (
            ("paths", "/v1/jobs/{job_id}/events", "get", "responses", "200", "headers"),
            "X-Request-ID",
        ),
    ],
)
def test_removed_sse_contract_is_detected(path: tuple[str, ...], removed: str) -> None:
    baseline = (ROOT / "contracts/openapi-v1.json").read_text(encoding="utf-8")
    old, new = json.loads(baseline), json.loads(baseline)
    parent = new
    for key in path:
        parent = parent[key]
    del parent[removed]
    with pytest.raises(AssertionError, match=f"removed {removed}"):
        _assert_openapi_compatible(old, new)


@pytest.mark.parametrize("removed", ["path", "type", "property"])
def test_breaking_openapi_change_is_detected_against_previous_export(removed: str) -> None:
    baseline = (ROOT / "contracts/openapi-v1.json").read_text(encoding="utf-8")
    old, new = json.loads(baseline), json.loads(baseline)
    record = new["components"]["schemas"]["JobRecord"]
    if removed == "path":
        del new["paths"]["/v1/jobs"]
    elif removed == "type":
        record["properties"]["workspace_revision"]["type"] = "string"
    else:
        del record["properties"]["workspace_revision"]
    with pytest.raises(AssertionError, match=r"/v1/jobs|/JobRecord/properties"):
        _assert_openapi_compatible(old, new)


def test_additive_openapi_changes_preserve_the_previous_export() -> None:
    baseline = (ROOT / "contracts/openapi-v1.json").read_text(encoding="utf-8")
    old, new = json.loads(baseline), json.loads(baseline)
    new["paths"]["/v1/new-route"] = new["paths"]["/v1/profiles"]
    new["components"]["schemas"]["JobRecord"]["properties"]["newOptionalField"] = {"type": "string"}
    _assert_openapi_compatible(old, new)


def test_missing_all_export_is_detected_even_when_alias_survives(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ai_tutor_content_agent

    previous = _previous_module(_baseline())
    alias = previous["JobServicePort"]
    assert (
        alias.is_alias
        and alias.final_target.path == "ai_tutor_content_agent.agent.contracts.JobServicePort"
    )
    monkeypatch.setattr(
        ai_tutor_content_agent, "__all__", [name for name in live_exports if name != alias.name]
    )
    assert ai_tutor_content_agent.JobServicePort is not None
    with pytest.raises(AssertionError, match="Missing from __all__: JobServicePort"):
        _assert_exports_preserved(previous, ai_tutor_content_agent.__all__)
