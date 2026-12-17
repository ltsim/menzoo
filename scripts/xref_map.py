"""Cross-reference map for docstring link checking.

Builds ``{short name: full dotted path}`` for every template class,
operator mixin, operator function and subpackage in the collection.
"""

from __future__ import annotations

import ast
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC = ROOT / "src" / "menzoo"


def dotted(path: pathlib.Path) -> str:
    rel = path.relative_to(ROOT / "src").with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def build() -> dict[str, str]:
    known: dict[str, str] = {}
    for path in sorted(SRC.rglob("*.py")):
        try:
            tree = ast.parse(path.read_text())
        except SyntaxError:
            continue
        mod = dotted(path)
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                known.setdefault(node.name, f"{mod}.{node.name}")
            elif isinstance(node, ast.FunctionDef):
                if node.name.startswith("_") and not isinstance(node, ast.ClassDef):
                    continue
                known.setdefault(node.name, f"{mod}.{node.name}")
            elif isinstance(node, ast.ImportFrom):
                # package re-exports: names imported into an __init__
                # resolve through the package as well
                _parts = list(path.relative_to(ROOT / "src").with_suffix("").parts)
                if _parts[-1] == "__init__":
                    for alias in node.names:
                        local = alias.asname or alias.name
                        pkgmod = ".".join(_parts[:-1])
                        known.setdefault(local, f"{pkgmod}.{local}")
    return known


if __name__ == "__main__":
    import json

    print(json.dumps(build(), indent=0)[:400])
