"""Lightweight distribution checks, independent of ML runtime dependencies."""

from __future__ import annotations

import ast
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def test_build_backend_is_explicit():
    assert PROJECT["build-system"]["build-backend"] == "setuptools.build_meta"
    assert PROJECT["build-system"]["requires"]


def test_packaged_modules_exist_and_are_unique():
    modules = PROJECT["tool"]["setuptools"]["py-modules"]
    assert len(modules) == len(set(modules))
    for module in modules:
        assert (ROOT / f"{module}.py").is_file(), module


def test_all_local_imports_of_packaged_modules_are_shipped():
    modules = set(PROJECT["tool"]["setuptools"]["py-modules"])
    sources = [ROOT / f"{module}.py" for module in modules]
    sources.extend((ROOT / "harness").rglob("*.py"))
    sources.extend((ROOT / "connectors").rglob("*.py"))
    for source in sources:
        tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports = [alias.name.split(".")[0] for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                imports = [node.module.split(".")[0]]
            else:
                continue
            for module in imports:
                if (ROOT / f"{module}.py").is_file():
                    assert module in modules, f"{source.name} imports unshipped {module}"


def test_package_discovery_excludes_research_and_artifacts():
    setuptools = PROJECT["tool"]["setuptools"]
    assert setuptools["include-package-data"] is False
    assert setuptools["packages"]["find"] == {
        "include": ["harness", "harness.*", "connectors", "connectors.*"],
        "namespaces": False,
    }


def test_distribution_name_remains_compatible():
    assert PROJECT["project"]["name"] == "absolver"
    modules = set(PROJECT["tool"]["setuptools"]["py-modules"])
    assert {"main", "run", "config", "graph", "state"} <= modules
