"""Enforce Law 2 (docs/architecture-principles.md): perf/ never imports torch or transformers."""

from __future__ import annotations

import ast
from pathlib import Path

PERF_DIR = Path(__file__).resolve().parents[1] / "src" / "hf_explorer" / "perf"
FORBIDDEN_TOP_MODULES = {"torch", "transformers", "huggingface_hub"}


def test_perf_never_imports_torch_or_transformers() -> None:
    py_files = sorted(PERF_DIR.rglob("*.py"))
    assert py_files, "Expected Python modules under src/hf_explorer/perf/"
    violations: list[str] = []
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".", 1)[0]
                    if top in FORBIDDEN_TOP_MODULES:
                        violations.append(f"{path.name}:{node.lineno}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".", 1)[0]
                if top in FORBIDDEN_TOP_MODULES:
                    violations.append(f"{path.name}:{node.lineno}: from {node.module} import ...")
    assert not violations, "Law 2 boundary violations in perf/:\n" + "\n".join(violations)
