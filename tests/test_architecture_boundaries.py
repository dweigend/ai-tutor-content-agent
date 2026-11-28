import ast
from importlib.util import resolve_name
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
PACKAGE = "ai_tutor_content_agent"
PACKAGE_ROOT = SRC / PACKAGE

BASE_STDLIB = {
    "__future__",
    "abc",
    "collections",
    "contextlib",
    "dataclasses",
    "datetime",
    "decimal",
    "enum",
    "functools",
    "hashlib",
    "io",
    "json",
    "logging",
    "math",
    "operator",
    "pathlib",
    "re",
    "string",
    "typing",
    "unicodedata",
    "uuid",
}
STDLIB = {
    "__init__": {"__future__"},
    "__main__": BASE_STDLIB | {"argparse", "asyncio", "os", "signal", "sys", "tempfile"},
    "sources": BASE_STDLIB | {"os", "stat"},
    "workspace": BASE_STDLIB | {"sqlite3", "threading"},
    "bundle": BASE_STDLIB
    | {"ast", "fcntl", "graphlib", "os", "sqlite3", "stat", "tempfile", "xml"},
    "agent": BASE_STDLIB | {"asyncio", "os", "stat", "threading", "time"},
    "api": BASE_STDLIB | {"asyncio", "http", "ipaddress", "secrets"},
}
THIRD_PARTY = {
    "__init__": set(),
    "__main__": {"griffe", "uvicorn"},
    "sources": {"pydantic", "pypdf", "yaml"},
    "workspace": {"pydantic"},
    "bundle": {"pydantic"},
    "agent": {"pydantic", "pydantic_ai"},
    "api": {"fastapi", "pydantic"},
}
AREAS = {"sources", "workspace", "bundle", "agent", "api"}
INTERNAL = {
    "__init__": {"sources", "workspace", "bundle", "agent"},
    "__main__": AREAS,
    "sources": set(),
    "workspace": {"sources"},
    "bundle": {"sources", "workspace"},
    "agent": {"sources", "workspace", "bundle"},
    "api": {"workspace", "agent"},
}
DYNAMIC_EXECUTION = {"eval", "exec", "__import__", "import_module", "__builtins__"}
DYNAMIC_MODULES = {"builtins", "importlib"}


def _import_targets(node: ast.Import | ast.ImportFrom, package: str) -> list[tuple[str, str]]:
    if isinstance(node, ast.Import):
        return [(alias.name, "") for alias in node.names]
    module = node.module or ""
    if node.level:
        module = resolve_name("." * node.level + module, package)
    return [(module, alias.name) for alias in node.names]


def _allowed(area: str, module: str, member: str, *, is_contracts: bool = False) -> bool:
    root, _, submodule = module.partition(".")
    if root != PACKAGE:
        if area == "agent" and is_contracts and root == "pydantic_ai":
            return False
        return root in STDLIB[area] | THIRD_PARTY[area]
    if area == "__main__" and not submodule and member == "__version__":
        return True
    target, _, nested = submodule.partition(".")
    target = target or member
    if target == area and area in AREAS:
        if is_contracts:
            return nested == "contracts" and member.isidentifier() and not member.startswith("_")
        return True
    if target not in INTERNAL[area]:
        return False
    if area == "__main__":
        return True
    return nested == "contracts" and member.isidentifier() and not member.startswith("_")


def _forbidden_imports(
    tree: ast.AST, area: str, package: str, *, is_contracts: bool = False
) -> list[tuple[int, str, str]]:
    return [
        (node.lineno, module, member)
        for node in ast.walk(tree)
        if isinstance(node, ast.Import | ast.ImportFrom)
        for module, member in _import_targets(node, package)
        if not _allowed(area, module, member, is_contracts=is_contracts)
    ]


def _is_contracts_file(relative: Path) -> bool:
    return relative.stem == "contracts" or "contracts" in relative.parts[2:-1]


def _package_area(relative: Path) -> str | None:
    """Find the area of a Python file given its path relative to src."""
    if len(relative.parts) < 2 or relative.parts[0] != PACKAGE:
        return None
    if len(relative.parts) == 2:
        return relative.stem if relative.stem in {"__init__", "__main__"} else None
    area = relative.parts[1]
    return area if area in AREAS else None


def test_package_layout_and_import_boundaries() -> None:
    assert (PACKAGE_ROOT / "__init__.py").is_file()
    assert (PACKAGE_ROOT / "__main__.py").is_file()
    for area in AREAS:
        assert (PACKAGE_ROOT / area / "__init__.py").is_file()

    violations = []
    for path in sorted(SRC.rglob("*.py")):
        relative = path.relative_to(SRC)
        area = _package_area(relative)
        if area is None:
            violations.append(f"{relative}: outside the permitted package layout")
            continue
        package = ".".join(relative.parent.parts)
        tree = ast.parse(path.read_bytes(), filename=str(relative))
        violations.extend(
            f"{relative}:{line}: forbidden import {module} {member}".rstrip()
            for line, module, member in _forbidden_imports(
                tree, area, package, is_contracts=_is_contracts_file(relative)
            )
        )

    assert not violations, "\n".join(violations)


def test_package_exports_are_sorted_and_unique() -> None:
    from ai_tutor_content_agent import __all__

    assert __all__ == sorted(set(__all__))


def _dynamic_reference(node: ast.AST) -> tuple[int, str] | None:
    match node:
        case ast.Name(id=name) | ast.Attribute(attr=name) if name in DYNAMIC_EXECUTION:
            return node.lineno, name
        case ast.Call(
            func=ast.Name(id="getattr"), args=[_, ast.Constant(value=str() as name), *_]
        ) if name in DYNAMIC_EXECUTION:
            return node.lineno, name
        case ast.Import(names=names):
            for alias in names:
                if alias.name.split(".", 1)[0] in DYNAMIC_MODULES:
                    return node.lineno, alias.name
        case ast.ImportFrom(module=str() as module, level=0):
            if module.split(".", 1)[0] in DYNAMIC_MODULES:
                return node.lineno, module
    return None


def _dynamic_references(tree: ast.AST) -> list[tuple[int, str]]:
    """Flag direct AST references and literal getattr calls without tracking aliases or values."""
    return [reference for node in ast.walk(tree) if (reference := _dynamic_reference(node))]


def test_no_dynamic_execution() -> None:
    violations = []
    for path in sorted(SRC.rglob("*.py")):
        relative = path.relative_to(SRC)
        tree = ast.parse(path.read_bytes(), filename=str(relative))
        violations.extend(
            f"{relative}:{line}: forbidden dynamic execution reference {name}"
            for line, name in _dynamic_references(tree)
        )
    assert not violations, "\n".join(violations)


@pytest.mark.parametrize("relative", ["stray.py", "other_pkg/mod.py"])
def test_stray_source_file_is_outside_package_layout(relative: str) -> None:
    assert _package_area(Path(relative)) is None


@pytest.mark.parametrize(
    ("area", "statement"),
    [
        ("__init__", "from .sources.loader import LocalSourceLoader"),
        ("__init__", "from .workspace import contracts"),
        ("__init__", "from .bundle.contracts import *"),
        ("__init__", "from .agent.contracts import _AgentModel"),
        ("__init__", "from .api.contracts import JobService"),
        ("__init__", "import fastapi"),
        ("__init__", "import pydantic"),
        ("__init__", "import sqlite3"),
        ("sources", "from .. import workspace"),
        ("sources", "import ai_tutor_content_agent.bundle"),
        ("sources", "import fastapi"),
        ("sources", "from sqlite3 import connect"),
        ("workspace", "from ..bundle import compile_release"),
        ("workspace", "import ai_tutor_content_agent.agent as agent"),
        ("workspace", "from ai_tutor_content_agent import api"),
        ("workspace", "from fastapi import FastAPI"),
        ("workspace", "from ..sources.loader import load_sources"),
        ("workspace", "from ..sources import SourceSpan"),
        ("bundle", "from ai_tutor_core import course"),
        ("bundle", "from .. import agent"),
        ("bundle", "import ai_tutor_content_agent.api"),
        ("bundle", "import fastapi"),
        ("bundle", "from ..workspace.store import WorkspaceStore"),
        ("agent", "from ..workspace.store import WorkspaceStore"),
        ("agent", "import ai_tutor_content_agent.bundle.compiler"),
        ("agent", "import ai_tutor_content_agent.bundle.contracts"),
        ("agent", "from ..workspace import contracts"),
        ("agent", "from ..bundle.contracts.impl import BundleCompilerPort"),
        ("agent", "from ..bundle.contracts import *"),
        ("agent", "from ..bundle.contracts import _InternalCompiler as Compiler"),
        ("api", "from sqlite3 import connect"),
        ("api", "import pydantic_ai"),
        ("api", "from ai_tutor_core.course import grader"),
        ("api", "from ..bundle.contracts import PublishedRelease"),
        ("api", "from ..agent.orchestrator import run_orchestrator"),
        ("api", "from ..sources.contracts import SourceSpan"),
        ("api", "from .. import bundle"),
        ("api", "from ..workspace._store import Store"),
        ("api", "from ..agent.runner import run_job"),
        ("api", "from ..agent import JobService"),
        ("api", "from ..agent import _run_job"),
        ("api", "from ..agent import *"),
        ("api", "from .. import workspace"),
    ],
)
def test_forbidden_import_examples(area: str, statement: str) -> None:
    package = f"{PACKAGE}.{area}" if area in AREAS else PACKAGE
    assert _forbidden_imports(ast.parse(statement), area, package)


@pytest.mark.parametrize("area", sorted(INTERNAL.keys() - {"agent"}))
def test_only_agent_may_import_pydantic_ai(area: str) -> None:
    package = f"{PACKAGE}.{area}" if area in AREAS else PACKAGE
    assert _forbidden_imports(ast.parse("from pydantic_ai.models import Model"), area, package)


@pytest.mark.parametrize(
    ("area", "statement"),
    [
        ("sources", "import yaml"),
        ("sources", "from .loader import load_sources"),
        ("workspace", "from ..sources.contracts import SourceSpan"),
        ("bundle", "from ..sources.contracts import SourceSpan"),
        ("bundle", "from ..workspace.contracts import WorkspacePort"),
        ("agent", "import pydantic_ai"),
        ("agent", "from ..sources.contracts import SourceSpan"),
        ("agent", "from ..workspace.contracts import WorkspacePort"),
        ("agent", "from ..bundle.contracts import BundleCompilerPort"),
        ("api", "from ai_tutor_content_agent.workspace.contracts import WorkspacePort"),
        ("api", "from ..agent.contracts import JobService"),
        ("__init__", "from .sources.contracts import SourceSpan"),
        ("__main__", "from griffe import dump"),
        ("__main__", "from tempfile import TemporaryDirectory"),
        ("__main__", "from . import __version__"),
        ("__main__", "from __future__ import annotations"),
        ("__main__", "from .sources.loader import load_sources"),
        ("__main__", "from .workspace.store import WorkspaceStore"),
        ("__main__", "from .bundle.compiler import compile_release"),
        ("__main__", "from .agent.runner import run_job"),
        ("__main__", "from .api.server import create_app"),
    ],
)
def test_allowed_import_examples(area: str, statement: str) -> None:
    package = f"{PACKAGE}.{area}" if area in AREAS else PACKAGE
    assert not _forbidden_imports(ast.parse(statement), area, package)


@pytest.mark.parametrize(
    "statement",
    [
        "eval(expression)",
        "exec(code)",
        "__import__(module)",
        "builtins.eval(expression)",
        'getattr(builtins, "eval")',
        'getattr(builtins, "exec")',
        'getattr(builtins, "__import__")',
        'getattr(importlib, "import_module")',
        'importlib.import_module("os")',
        "import builtins as helpers",
        "import importlib.util as imports",
        "from importlib import import_module as load",
        '__builtins__["eval"](code)',
        'vars(__builtins__)["exec"](code)',
    ],
)
def test_dynamic_execution_examples(statement: str) -> None:
    assert _dynamic_references(ast.parse(statement))


@pytest.mark.parametrize(
    ("area", "sibling"),
    [
        ("workspace", "from .store import WorkspaceStore"),
        ("bundle", "from .compiler import Compiler"),
        ("agent", "from .routing import ModelRouteFactory"),
        ("agent", "from pydantic_ai.models import Model"),
    ],
)
def test_contracts_module_cannot_reexport_concrete_siblings(area: str, sibling: str) -> None:
    assert _forbidden_imports(
        ast.parse(sibling),
        area,
        f"{PACKAGE}.{area}",
        is_contracts=True,
    )
    assert not _forbidden_imports(
        ast.parse("from ..sources.contracts import SourceSpan"),
        area,
        f"{PACKAGE}.{area}",
        is_contracts=True,
    )


def test_regular_attribute_lookup_is_allowed() -> None:
    assert not _dynamic_references(ast.parse('getattr(item, "name")'))


@pytest.mark.parametrize("area", sorted(AREAS))
def test_contract_package_initializers_contain_only_docstrings(area: str) -> None:
    tree = ast.parse((PACKAGE_ROOT / area / "__init__.py").read_bytes())
    assert ast.get_docstring(tree)
    assert len(tree.body) == 1
