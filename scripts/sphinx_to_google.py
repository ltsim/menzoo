"""Convert Sphinx-style docstrings to Google style (MkDocs-native).

Mechanical rules only; math judgment stays with reviewers:
- ``:param x:`` -> ``Args:`` / ``:returns:`` -> ``Returns:`` /
  ``:ivar x:`` -> ``Attributes:`` / ``:raises X:`` -> ``Raises:``
- ``:meth:`X``` / ``:class:`X``` / ``:func:`X``` / ``:mod:`X``` ->
  mkdocstrings links (resolved) or inline code (fallback)
- ``.. note::`` / ``.. warning::`` -> ``!!! note`` / ``!!! warning``
- ```code with =``` -> ``$math$`` (heuristic, reviewed in output)

Usage: ``python scripts/sphinx_to_google.py [--check] <paths...>``.
With ``--check``, exits non-zero if any Sphinx remnants remain.
"""

from __future__ import annotations

import ast
import json
import pathlib
import re
import sys

ROLE_RE = re.compile(r":(meth|class|func|mod|attr):`([^`]+)`")
NOTE_RE = re.compile(r"^(\s*)\.\.\s+(note|warning)::\s*$")
CODE_SPAN_RE = re.compile(r"``([^`]+)``")
FIELD_RE = re.compile(
    r"^(\s*):(param|ivar|cvar|returns?|raises|type|rtype)\b\s*([^:]*):\s*(.*)$"
)


def xref_map() -> dict[str, str]:
    try:
        return json.loads(pathlib.Path("/tmp/opencode/xref.json").read_text())
    except OSError:
        return {}


def mathify(span: str) -> str:
    """Turn an inline-code formula span into $math$ when it looks like one."""
    s = span.strip()
    if any(op in s for op in ("==", "<=", ">=", "!=", "->", "...", "import ")):
        return f"``{span}``"
    if re.fullmatch(r"[a-zA-Z_][\w.]*(\(.*\))?", s):
        # dotted path, identifier, or call: code, not math
        return f"``{span}``"
    spaced_eq = re.search(r"(?<![=!<>-])\s=\s(?![=>])", s) is not None
    spaced_cmp = re.search(r"\s[<>]\s", s) is not None
    op_and_operand = (
        re.search(r"[+\-*/^|]", s) is not None
        and re.search(r"[\d()\[\]]", s) is not None
    )
    if spaced_eq or spaced_cmp or op_and_operand:
        return f"${s}$"
    return f"``{span}``"


def convert_roles(text: str, known: dict[str, str], local: set[str]) -> str:
    def repl(m: re.Match) -> str:
        target = m.group(2).strip()
        base = target.split(".")[-1]
        if target in known.values():
            return f"[`{base}`][{target}]"
        if target in known:
            return f"[`{base}`][{known[target]}]"
        if base in local:
            return f"`{base}`"
        if "." in target:
            return f"[`{base}`][{target}]"
        return f"`{base}`"

    return ROLE_RE.sub(repl, text)


def convert_docstring(doc: str, known: dict[str, str], local: set[str]) -> str:
    import inspect

    lines = inspect.cleandoc(doc).splitlines()
    out: list[str] = []
    last_section: str | None = None

    def header(name: str) -> None:
        nonlocal last_section
        if last_section != name:
            if last_section is not None:
                out.append("")
            out.append(f"{name}:")
            last_section = name

    def close_section() -> None:
        nonlocal last_section
        if last_section is not None:
            out.append("")
            last_section = None

    i = 0
    while i < len(lines):
        line = lines[i]
        m = FIELD_RE.match(line)
        if m:
            indent, kind, name, rest = m.groups()
            name = name.strip()
            if kind == "param":
                header("Args")
                out.append(f"{indent}    {name}: {rest}".rstrip())
            elif kind in ("ivar", "cvar"):
                header("Attributes")
                out.append(f"{indent}    {name}: {rest}".rstrip())
            elif kind in ("return", "returns"):
                header("Returns")
                out.append(f"{indent}    {rest}".rstrip())
            elif kind == "raises":
                header("Raises")
                out.append(f"{indent}    {name}: {rest}".rstrip())
            else:  # type/rtype: dropped, annotations are the source of truth
                last_section = None
            i += 1
            # absorb continuation lines (more-indented, non-field, non-empty)
            base_indent = indent + "    "
            while (
                i < len(lines)
                and lines[i].strip()
                and (
                    lines[i].startswith(base_indent)
                    or lines[i].startswith(indent + "\t")
                )
            ):
                if FIELD_RE.match(lines[i]) or NOTE_RE.match(lines[i]):
                    break
                out.append(lines[i].rstrip())
                i += 1
            continue
        nm = NOTE_RE.match(line)
        if nm:
            close_section()
            out.append(f"{nm.group(1)}!!! {nm.group(2)}")
            i += 1
            continue
        if line.strip() == "":
            last_section = None
        else:
            close_section()
        out.append(line.rstrip())
        i += 1
    text = "\n".join(out)
    text = convert_roles(text, known, local)
    text = CODE_SPAN_RE.sub(lambda m: mathify(m.group(1)), text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip("\n")


def convert_file(path: pathlib.Path, known: dict[str, str]) -> bool:
    src = path.read_text()
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return False
    lines = src.splitlines(keepends=True)
    local: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            local.add(node.name)
    targets: list[tuple[ast.AST, str]] = []

    def grab(node: ast.AST) -> None:
        body: list[ast.stmt] = getattr(node, "body", [])
        if (
            body
            and isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, str)
        ):
            const = body[0].value
            assert isinstance(const.lineno, int) and isinstance(const.end_lineno, int)
            new = convert_docstring(const.value, known, local)
            if new != const.value:
                targets.append((const, new))

    if tree.body and isinstance(tree.body[0], ast.Expr):
        grab(tree)  # type: ignore[arg-type]
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            grab(node)
    if not targets:
        return False
    # rebuild: replace each constant span (process in reverse line order)
    spans = sorted(((c.lineno, c.end_lineno, new) for c, new in targets), reverse=True)
    # find each constant node again for column info
    result = list(lines)
    for start, end, new in spans:
        first = result[start - 1]
        indent = first[: len(first) - len(first.lstrip())]
        body_lines = new.split("\n")
        quoted = [indent + '"""' + body_lines[0]]
        quoted += [indent + ln if ln.strip() else ln for ln in body_lines[1:]]
        quoted[-1] = quoted[-1] + '"""'
        result[start - 1 : end] = [ln + "\n" for ln in quoted]
    path.write_text("".join(result))
    return True


def main() -> int:
    check = "--check" in sys.argv
    paths = [pathlib.Path(a) for a in sys.argv[1:] if not a.startswith("-")]
    if check:
        bad = []
        for p in paths:
            for f in sorted(p.rglob("*.py")) if p.is_dir() else [p]:
                s = f.read_text()
                toks = [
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
                ]
                hits = [t for t in toks if t in s]
                if hits:
                    bad.append(f"{f}: {hits}")
        for b in bad:
            print(b)
        return 1 if bad else 0
    known = xref_map()
    n = 0
    for p in paths:
        files = sorted(p.rglob("*.py")) if p.is_dir() else [p]
        for f in files:
            if convert_file(f, known):
                n += 1
    print(f"converted docstrings in {n} files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
