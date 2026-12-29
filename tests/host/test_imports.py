"""The layout's import rules (ADR-0024, items 3 and 7)."""

from __future__ import annotations

import ast
import re
from importlib.util import resolve_name
from pathlib import Path

from engine.models.select import SETUPS

ROOT = Path(__file__).resolve().parents[2]


def imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(), str(path))
    out: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            out.add(node.module)
    return out


def test_the_front_end_never_imports_the_engine():
    offenders = {
        str(p.relative_to(ROOT)): sorted(m for m in imported_modules(p) if m == "engine" or m.startswith("engine."))
        for p in (ROOT / "frontend").rglob("*.py")
    }
    assert {k: v for k, v in offenders.items() if v} == {}


def model_names() -> list[str]:
    """Each architecture's folder under engine/models/ (excluding the shared package, ADR-0107)."""
    return sorted(p.parent.name for p in (ROOT / "engine" / "models").glob("*/setup.py"))


def test_the_engine_outside_models_names_no_model():
    names = model_names()
    assert names == sorted(SETUPS) == ["nemochonk", "qwen4", "qwen4exp"]
    offenders = {
        str(p.relative_to(ROOT)): found
        for p in (ROOT / "engine").rglob("*.py")
        if "models" not in p.relative_to(ROOT / "engine").parts and (found := [n for n in names if n in p.read_text()])
    }
    assert offenders == {}


def concrete_imports(text: str, package: str) -> set[str]:
    """Collect imports that cross from package into a model, including relative imports."""
    roots = {f"engine.models.{name}" for name in model_names()}
    found: set[str] = set()
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.Import):
            imports = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            prefix = "." * node.level + (node.module or "")
            source = resolve_name(prefix, package)
            imports = [f"{source}.{a.name}" for a in node.names]
        else:
            continue
        found.update(name for name in imports if ".".join(name.split(".")[:3]) in roots)
    return found


def test_shared_models_package_imports_no_concrete_model():
    for p in (ROOT / "engine/models/shared").rglob("*.py"):
        package = ".".join(p.parent.relative_to(ROOT).parts)
        assert not concrete_imports(p.read_text(), package), p


def test_import_check_sees_namespace_packages():
    for statement in (
        "import engine.models.nemochonk.tensors as t",
        "from engine.models import nemochonk",
        "from engine.models.nemochonk import setup",
        "from ..nemochonk.tensors import recognize",
        "from .. import nemochonk",
        "from ...models import nemochonk",
    ):
        assert concrete_imports(statement, "engine.models.shared"), statement
    assert not concrete_imports("from .. import shared", "engine.models.shared")


def test_protocol_imports_nothing_of_ours():
    ours = {"engine", "frontend", "tools", "tests"}
    assert {m.split(".")[0] for m in imported_modules(ROOT / "protocol.py")} & ours == set()


def test_shared_opencl_headers_do_not_define_kernel_entry_points():
    headers = [p for name in ("include", "shared", "arch") for p in (ROOT / "kernels" / name).rglob("*.h")]
    assert headers
    for header in headers:
        source = re.sub(r"/\*.*?\*/|//[^\n]*", "", header.read_text(), flags=re.DOTALL)
        assert not re.search(r"\b(?:__kernel|kernel)\b", source), header.relative_to(ROOT)
