"""Enforce Google-style docstrings across the collection.

Checks (AST-based, no imports):
- every public module, class and function/method has a docstring;
- ``Args:`` names are a subset of the signature parameters;
- every ``cm.Argument``/``cm.Variable``/``cm.Constant`` class field is
  documented in an ``Attributes:`` section;
- no Sphinx remnants (``:param:``, ``:returns:``, ``:ivar:``, roles...);
- ``[text][target]`` cross-reference targets resolve (project map + ``cmenpy.``).

Usage: ``python scripts/check_docstrings.py`` (non-zero exit on failure).
"""

from __future__ import annotations

import ast
import importlib
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC = ROOT / "src" / "menzoo"

SPHINX_TOKENS = (
    ":param ",
    ":returns:",
    ":return:",
    ":ivar ",
    ":cvar ",
    ":type ",
    ":rtype:",
    ":raises ",
    ":math:",
    ":meth:`",
    ":class:`",
    ":func:`",
    ":mod:`",
    ":attr:`",
    ".. note::",
    ".. warning::",
    ".. seealso::",
)

SECTION_RE = re.compile(r"^(\w+):\s*$")
ENTRY_RE = re.compile(r"^\s{4}(\w+):")


def section_entries(doc: str, section: str) -> list[str]:
    """Names listed under a Google section header (indent-relative)."""
    out: list[str] = []
    lines = doc.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.strip() == section + ":":
            base = len(line) - len(line.lstrip())
            i += 1
            while i < len(lines):
                follow = lines[i]
                if not follow.strip():
                    i += 1
                    continue
                ind = len(follow) - len(follow.lstrip())
                if ind <= base:
                    break
                m = re.match(r"\s*(\w+):", follow)
                if m:
                    out.append(m.group(1))
                # a deeper-indented line without a ``name:`` lead-in is a
                # continuation of the previous entry, not the end of the
                # section, so it is skipped rather than breaking the scan
                i += 1
        else:
            i += 1
    return out


def xref_targets(doc: str) -> list[str]:
    return re.findall(r"\[[^\]]+\]\[([^\]]+)\]", doc)


_resolved_cache: dict[str, bool] = {}


def resolvable(target: str, known: dict[str, str]) -> bool:
    """Check a ``menzoo.*`` link target by import + map fallback."""
    if target in known or target in known.values():
        return True
    if target in _resolved_cache:
        return _resolved_cache[target]
    ok = False
    try:
        parts = target.split(".")
        for i in range(len(parts), 1, -1):
            mod = ".".join(parts[:i])
            try:
                obj = importlib.import_module(mod)
                for attr in parts[i:]:
                    obj = getattr(obj, attr)
                ok = True
                break
            except (ImportError, AttributeError):
                continue
    except ValueError:
        ok = False
    _resolved_cache[target] = ok
    return ok


def main() -> int:
    import xref_map

    known = xref_map.build()
    errors: list[str] = []
    for path in sorted(SRC.rglob("*.py")):
        rel = path.relative_to(ROOT)
        try:
            tree = ast.parse(path.read_text())
        except SyntaxError as exc:
            errors.append(f"{rel}: syntax error {exc}")
            continue
        if ast.get_docstring(tree) is None:
            errors.append(f"{rel}: module has no docstring")
        for node in ast.walk(tree):
            if not isinstance(
                node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
            ):
                continue
            if node.name.startswith("_") and not isinstance(node, ast.ClassDef):
                continue
            doc = ast.get_docstring(node)
            where = f"{rel}:{node.lineno} {node.name}"
            if doc is None:
                errors.append(f"{where}: no docstring")
                continue
            for tok in SPHINX_TOKENS:
                if tok in doc:
                    errors.append(f"{where}: Sphinx remnant {tok!r}")
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                params = [
                    a.arg
                    for a in (
                        *node.args.posonlyargs,
                        *node.args.args,
                        *node.args.kwonlyargs,
                    )
                    if a.arg != "self"
                ]
                for name in section_entries(doc, "Args"):
                    if name not in params:
                        errors.append(f"{where}: Args entry {name!r} not in signature")
            if isinstance(node, ast.ClassDef):
                fields = []
                for sub in node.body:
                    if not (
                        isinstance(sub, ast.AnnAssign)
                        and isinstance(sub.target, ast.Name)
                    ):
                        continue
                    ann = ast.unparse(sub.annotation)
                    if "Argument" in ann or "Variable" in ann or "Constant" in ann:
                        fields.append(sub.target.id)
                attrs = section_entries(doc, "Attributes")
                for name in fields:
                    if name not in attrs:
                        errors.append(
                            f"{where}: field {name!r} missing from Attributes:"
                        )
            for target in xref_targets(doc):
                if target.startswith("menzoo"):
                    if not resolvable(target, known):
                        errors.append(f"{where}: unresolvable {target!r}")
                elif target.startswith("cmenpy."):
                    continue
    for err in errors:
        print(err)
    print(f"{len(errors)} docstring issue(s)")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
