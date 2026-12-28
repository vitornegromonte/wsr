"""The package's import rules, checked so that the layering cannot erode unnoticed.

core < stats < predictors, training < experiments: a module may import only from its own layer
or a lower one, an experiment may not import another experiment, and no module imports another
module's private (underscore) names.
"""

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1] / "src" / "weight_space"
RANK = {"core": 0, "stats": 1, "predictors": 2, "training": 2, "experiments": 3}
MODULES = sorted(p for p in ROOT.rglob("*.py") if len(p.relative_to(ROOT).parts) == 2)


def _imports(path: Path) -> list[tuple[str, str]]:
    out = []
    for node in ast.walk(ast.parse(path.read_text())):
        if (
            isinstance(node, ast.ImportFrom)
            and node.module
            and node.module.startswith("weight_space.")
        ):
            out += [(node.module, alias.name) for alias in node.names]
    return out


def test_every_module_sits_in_a_known_layer() -> None:
    assert MODULES
    assert {p.relative_to(ROOT).parts[0] for p in MODULES} <= set(RANK)


@pytest.mark.parametrize("path", MODULES, ids=lambda p: str(p.relative_to(ROOT)))
def test_imports_respect_the_layers(path: Path) -> None:
    layer, name = path.relative_to(ROOT).parts[0], path.stem
    for module, imported in _imports(path):
        parts = module.split(".")
        assert len(parts) == 3, f"import from a package, not a module: {module}"
        target_layer, target = parts[1], parts[2]
        assert RANK[target_layer] <= RANK[layer], f"{layer}/{name} imports upward from {module}"
        if layer == "experiments" and target_layer == "experiments":
            assert target == name, f"experiment {name} imports experiment {target}"
        assert not imported.startswith("_"), f"{name} imports private {module}.{imported}"
