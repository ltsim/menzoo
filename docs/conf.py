"""Sphinx configuration for the menzoo documentation.

The docs are Markdown (MyST) except for the ``eval-rst`` blocks emitted by
``scripts/gen_docs.py``. Source docstrings keep their Google style with the
markdown-flavoured conventions enforced by ``scripts/check_docstrings.py``
(``[`text`][target]`` cross-references, ``$math$`` formulas, single-backtick
code); the ``autodoc-process-docstring`` hook below translates them to RST
at build time, so the rendered pages get real cross-references and math.
"""

import inspect
import re
import sys
from importlib.metadata import version
from pathlib import Path

from docutils import nodes
from sphinx import addnodes

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

project = "menzoo"
author = "LTSIM"
copyright = "2026, LTSIM"
version = version("menzoo")
release = version

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
]

source_suffix = {".rst": "restructuredtext", ".md": "markdown"}

exclude_patterns = ["_build"]

# -- theme -----------------------------------------------------------------
html_theme = "alabaster"
html_static_path = ["_static"]
html_baseurl = "https://ltsim.github.io/menzoo/"
html_theme_options = {
    "description": "Metaheuristic Evolutionary & Nature-inspired Zoo of Optimization",
    "fixed_sidebar": True,
    "page_width": "1100px",
    "sidebar_width": "260px",
}
html_sidebars = {
    "**": ["about.html", "searchfield.html", "navigation.html", "relations.html"],
}

# -- LaTeX / PDF -------------------------------------------------------------
# xelatex because the pages hold Unicode (Greek letters, arrows, daggers). The
# fonts are DejaVu, loaded by file name from the TeX tree: Sphinx's default
# FreeFont set is often not installed, and neither are xindy and fncychap.
latex_engine = "xelatex"
latex_use_xindy = False
# the title is raw LaTeX, hence the escaped ampersand
latex_title = (
    r"menzoo - Metaheuristic Evolutionary \& Nature-inspired Zoo of Optimization"
)
latex_documents = [("index", "menzoo.tex", latex_title, author, "manual")]
latex_elements = {
    "papersize": "a4paper",
    "pointsize": "10pt",
    "fncychap": "",
    # index entries carry long dotted module paths
    "printindex": r"\footnotesize\raggedright\printindex",
    "fontpkg": r"""
\setmainfont{DejaVuSerif.ttf}[
  BoldFont=DejaVuSerif-Bold.ttf,
  ItalicFont=DejaVuSerif-Italic.ttf,
  BoldItalicFont=DejaVuSerif-BoldItalic.ttf,
  Scale=0.9]
\setsansfont{DejaVuSans.ttf}[
  BoldFont=DejaVuSans-Bold.ttf,
  ItalicFont=DejaVuSans-Oblique.ttf,
  BoldItalicFont=DejaVuSans-BoldOblique.ttf,
  Scale=0.9]
\setmonofont{DejaVuSansMono.ttf}[
  BoldFont=DejaVuSansMono-Bold.ttf,
  ItalicFont=DejaVuSansMono-Oblique.ttf,
  BoldItalicFont=DejaVuSansMono-BoldOblique.ttf,
  Scale=0.85]
""",
}

# -- MyST ------------------------------------------------------------------
myst_enable_extensions = ["colon_fence", "dollarmath"]
# anchor slugs (lowercase, punctuation-stripped) match the links in
# docs/algorithms.md, e.g. api/bio.md#barnaclesmatingoptimizer
myst_heading_anchors = 4
default_role = "any"

# -- autodoc / napoleon ------------------------------------------------------
autodoc_member_order = "bysource"
autodoc_typehints = "signature"
autodoc_typehints_format = "short"
add_module_names = False
autodoc_default_options = {
    "show-inheritance": True,
    # the family ``__all__`` re-exports mixins/variants that each live in
    # their own module; documenting them under the package path too would
    # duplicate every object description.
    "ignore-module-all": True,
}
napoleon_google_docstring = True
napoleon_numpy_docstring = False

intersphinx_mapping = {"python": ("https://docs.python.org/3", None)}

# -- docstring translation (markdown conventions -> RST) --------------------
# sentinel stands in for a backtick that must survive the single-backtick
# pass below; it is swapped back before the text reaches the RST parser.
_SENTINEL = "\x00"
# [`text`][dotted.target] or [text][dotted.target]
_XREF = re.compile(
    r"\[`([^`\]]+)`\]\[([A-Za-z_][\w.]*)\]|\[([^\[\]`]+)\]\[([A-Za-z_][\w.]*)\]"
)
# $...$ math (a few formulas wrap across lines inside one paragraph)
_MATH = re.compile(r"\$([^$]+?)\$", re.DOTALL)
# `code` -> ``code`` (double-backtick spans are skipped by the look-around)
_SINGLE = re.compile(r"(?<![`])`([^`\n]+)`(?!`)")
# one literal span plus its optional neighbours: RST forbids certain
# characters right after the closing delimiter (notably word chars and
# opening brackets) and needs whitespace before an opening `` when the
# content holds ``|`` (else docutils scans it as a substitution
# reference); markdown does not care.
_SPAN = re.compile(r"([^\s`])?``([^`\n]+?)``([^\s]?)")
_CLOSE_OK = set("!\"'),-./:;?\\]}")
# setext-style section title + underline inside a docstring (the
# "Reference" blocks): docutils would emit real sections whose ids
# collide between the many docstrings sharing one page.
_SECTITLE = re.compile(
    r"(?m)^([ \t]*)([A-Za-z][^\n]*?)\n[ \t]*"
    r"[-=~^#*+:;,.!?/\\|_`{}()\[\]<%&$@\"']{3,}[ \t]*$"
)


_SECTIONS = {
    "Args:",
    "Arguments:",
    "Returns:",
    "Raises:",
    "Yields:",
    "Attributes:",
    "Note:",
    "Notes:",
    "Warning:",
    "Warnings:",
    "Examples:",
    "Example:",
    "References:",
    "See Also:",
}


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip())


def _reflow_block(block: list[str]) -> list[str]:
    """Fold a markdown soft-wrapped paragraph into one RST-safe block.

    Markdown joins every line of a block (whatever its stray indentation),
    so a block whose continuation lines mix column 0 and indented lines must
    be flattened for RST, which would otherwise see unterminated quotes or
    lists. Uniform blocks are left alone: ``Term`` + indented body stays a
    definition list, a flush paragraph stays a paragraph, and lists or
    section bodies keep their layout.
    """
    body = [ln for ln in block[1:] if ln.strip()]
    if not body:
        return block
    first = block[0].strip()
    if first.startswith((">>> ", ".. ")):
        return block
    base = _indent(block[0])
    if first in _SECTIONS:
        # raise lazy continuation lines that markdown folds into the body
        # but that sit at or below the section header's indent.
        if any(_indent(ln) <= base for ln in body):
            raised = [" " * (base + 4) + ln.strip() for ln in block[1:]]
            return [block[0], *raised]
        return block
    if re.match(r"^\s*[*+-]\s", block[0]):
        return block
    if base > 0 and any(_indent(ln) < base for ln in body):
        # lazy continuation lines below the first line's indent: markdown
        # folds them into the same paragraph, RST would see a block quote.
        words = " ".join(ln.strip() for ln in block if ln.strip())
        return [" " * base + words]
    if len(body) < 2:
        return block
    if any(re.match(r"^\s+[*+-]\s", ln) for ln in body):
        return block  # nested list: keep layout
    for idx, ln in enumerate(block):
        if idx and re.match(r"^[*+-]\s", ln):
            # a list interrupting a paragraph needs a blank line in RST
            return [*block[:idx], "", *block[idx:]]
    indents = {_indent(ln) for ln in body}
    if indents == {0} or (0 not in indents and len(indents) == 1):
        return block  # uniform paragraph or definition body
    words = " ".join(ln.strip() for ln in block if ln.strip())
    return [words]


def _fix_lists(text: str) -> str:
    """Normalize markdown lazy continuation into RST-valid blocks."""
    out: list[str] = []
    item_col: int | None = None
    for raw in text.split("\n"):
        stripped = raw.strip()
        if not stripped:
            item_col = None
            out.append(raw)
            continue
        bullet = re.match(r"^\s*[*+-]\s+\S", raw) or re.match(r"^\s*[*+-]\s*$", raw)
        indent = _indent(raw)
        if bullet:
            item_col = _indent(raw) + 2
        elif item_col is not None and indent < item_col:
            raw = " " * item_col + stripped
        out.append(raw)
    return "\n".join(out)


def _reflow(text: str) -> str:
    blocks: list[list[str]] = []
    current: list[str] = []
    for line in text.split("\n"):
        if line.strip():
            current.append(line)
        else:
            if current:
                blocks.append(current)
                current = []
            blocks.append([])  # keep the blank line itself
    if current:
        blocks.append(current)
    out: list[str] = []
    for block in blocks:
        if not block:
            out.append("")
        elif len(block) == 1:
            out.append(block[0])
        else:
            out.extend(_reflow_block(block))
    return "\n".join(out)


def _fix_bullets(text: str) -> str:
    """Space out glued markdown bullets, never touching ``*emphasis*``.

    ``*``clip``/…`` lines start a list item; ``*Numerische … *`` spans an
    italic phrase whose closer sits on a later line of the same block.
    """
    lines = text.split("\n")
    out = list(lines)
    n = len(lines)
    i = 0
    while i < n:
        m = re.match(r"^(\s*)\*(?!\s|\*)", lines[i])
        if m:
            j = i
            while j < n and lines[j].strip():
                j += 1
            rest = "\n".join(lines[i:j])[m.end(0) :]
            # emphasis opener: word char right after the star whose closing
            # ``*`` (preceded by a word char) lives later in the block
            if rest[:1].isalnum() and re.search(r"\w\*(?!\*)", rest):
                i += 1
                continue
            out[i] = f"{m.group(1)}* {rest.splitlines()[0]}"
        i += 1
    return "\n".join(out)


def _dedent_body(text: str) -> str:
    """Undo a whole-body indent shift relative to the summary line.

    Some docstrings (mangled by the earlier style conversions) keep the
    summary at column 0 while the body sits at +4; RST then reads it as a
    block quote and napoleon misses its sections. When the first body line
    is indented, remove exactly that margin from every body line (lazy
    continuation lines already at column 0 are clamped).
    """
    lines = text.split("\n")
    i = 0
    while i < len(lines) and lines[i].strip():
        i += 1
    if i == 0 or i >= len(lines) or _indent(lines[0]) != 0:
        return text
    rest = [ln for ln in lines[i:] if ln.strip()]
    if not rest:
        return text
    margin = _indent(rest[0])
    if margin < 4:
        return text
    fixed = lines[:i] + [
        (" " * max(0, _indent(ln) - margin) + ln.lstrip() if ln.strip() else ln)
        for ln in lines[i:]
    ]
    return "\n".join(fixed)


def _translate(text: str) -> str:
    def xref(match: re.Match[str]) -> str:
        title = match.group(1) or match.group(3)
        target = match.group(2) or match.group(4)
        return f":py:obj:{_SENTINEL}{title} <{target}>{_SENTINEL}"

    def math(match: re.Match[str]) -> str:
        content = re.sub(r"\s+", " ", match.group(1)).strip()
        return f":math:{_SENTINEL}{content}{_SENTINEL}"

    def literal(match: re.Match[str]) -> str:
        leader = match.group(1) or ""
        content = match.group(2).strip()
        follower = match.group(3)
        span = f"``{content}``"
        if leader and (leader.isalnum() or "|" in content):
            leader += " "
        if follower and follower not in _CLOSE_OK:
            follower = " " + follower
        return f"{leader}{span}{follower}"

    def demote(match: re.Match[str]) -> str:
        return f"{match.group(1)}**{match.group(2)}**"

    text = _dedent_body(text)
    text = _SECTITLE.sub(demote, text)
    text = _XREF.sub(xref, text)
    text = _MATH.sub(math, text)
    text = _SINGLE.sub(lambda m: f"``{m.group(1).strip()}``", text)
    text = _SPAN.sub(literal, text)
    text = _fix_bullets(text)
    text = _fix_lists(text)
    text = _reflow(text)
    return text.replace(_SENTINEL, "`")


def _process_docstring(app, what, name, obj, options, lines: list[str]) -> None:
    """Render-time conversion of the markdown-flavoured docstring style."""
    text = "\n".join(lines)
    if inspect.isclass(obj):
        text = "\n".join(_strip_constant_entries(lines, _constants_here(obj)))
    lines[:] = _translate(text).split("\n")


def _constants_here(klass: type) -> set[str]:
    """Constant names *declared* on this class, not inherited materialized.

    A ``#:`` comment only documents a constant when it sits in the same
    source file, and autodoc renders ``#:`` members only for the class that
    declares them; inherited copies (e.g. on a template class) must keep
    their ``Attributes:`` entry instead.
    """
    return {
        k
        for k, v in vars(klass).items()
        if _is_constant(v) and not any(k in vars(b) for b in klass.__mro__[1:])
    }


def _is_constant(obj: object) -> bool:
    """True for a ``cm.Constant`` declaration or its materialized value."""
    import cmenpy as cm

    cls = type(obj)
    return isinstance(obj, cm.Constant) or cls.__name__ == "_ConstantValue"


def _strip_constant_entries(lines: list[str], constants: set[str]) -> list[str]:
    """Drop ``Attributes:`` entries that autodoc renders from ``#:`` comments.

    The ``#:`` comment is the canonical description (it names the paper
    equation and shows the value), so a second napoleon entry for the same
    constant would register the same target twice. Argument/Variable
    entries stay; only names materialized as ``cm.Constant`` on this exact
    class are removed.
    """
    if not constants:
        return lines
    out: list[str] = []
    i, n = 0, len(lines)
    while i < n:
        line = lines[i]
        if line.strip() != "Attributes:":
            out.append(line)
            i += 1
            continue
        indent = len(line) - len(line.lstrip())
        j = i + 1
        block: list[str] = []
        while j < n:
            nxt = lines[j]
            ind = len(nxt) - len(nxt.lstrip())
            if nxt.strip() and ind <= indent:
                break
            block.append(nxt)
            j += 1
        base = None
        kept: list[str] = []
        dropping = False
        for bl in block:
            ind = len(bl) - len(bl.lstrip())
            header = (
                re.match(r"(\w+)(?:\([^)]*\))?:", bl.lstrip()) if bl.strip() else None
            )
            if header and (base is None or ind <= base):
                base = ind if base is None else base
                dropping = header.group(1) in constants
            if not dropping:
                kept.append(bl)
        if any(bl.strip() for bl in kept):
            out.append(line)
            out.extend(kept)
        i = j
    return out


def _unwrap_models() -> None:
    """Expose ``@cm.template`` classes to autodoc in place of their model.

    ``cmenpy`` replaces every decorated class with a
    ``TemplateOptimizerModel`` *instance* in the module namespace; autodoc
    (runtime introspection, not static analysis) would
    skip those instances and the optimizer pages would show only operator
    mixins. Swapping the attribute back to the wrapped class restores the
    per-optimizer entries for the docs build; the ``ALGORITHMS`` registry
    keeps the real models untouched.
    """
    import menzoo as mz

    model_type = type(mz.GreyWolfOptimizer)
    for modname, mod in list(sys.modules.items()):
        if not modname.startswith("menzoo"):
            continue
        for attr, value in list(vars(mod).items()):
            if isinstance(value, model_type):
                inner = getattr(value, "model_class", None)
                if inspect.isclass(inner):
                    setattr(mod, attr, inner)


def _lift_root_toctree(app, doctree) -> None:
    """Move the home page's toctree out of its last section.

    LaTeX nests the included pages under whatever heading holds the toctree,
    which would file the whole manual under "Next steps".
    """
    if app.env.docname != app.config.root_doc:
        return
    title_section = doctree.next_node(nodes.section)
    for toc in list(doctree.findall(addnodes.toctree)):
        wrapper = toc.parent
        wrapper.parent.remove(wrapper)
        title_section.append(wrapper)


def setup(app) -> dict[str, object]:
    _unwrap_models()
    app.connect("doctree-read", _lift_root_toctree)
    # priority < 500 runs the translation before napoleon re-formats the
    # Google sections, so the RST fixes apply to the raw markdown docstring.
    app.connect("autodoc-process-docstring", _process_docstring, priority=100)
    return {"version": 1, "parallel_read_safe": True, "parallel_write_safe": True}
