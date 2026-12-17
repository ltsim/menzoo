"""Generate docs/algorithms.md, docs/api/, and docs/operators.md.

Usage: ``python scripts/gen_docs.py [--check]``. With ``--check`` the
script exits non-zero when the generated pages differ (used in CI).
"""

from __future__ import annotations

import argparse
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
ALG = ROOT / "src" / "menzoo" / "algorithms"
DOCS = ROOT / "docs"

TITLES = {
    "evolutionary": "Evolutionary",
    "music": "Music",
    "sota": "SOTA (CEC winners)",
    "system": "System",
    "mathematics": "Mathematics",
    "physics": "Physics",
    "bio": "Bio-inspired",
    "human": "Human",
    "swarm": "Swarm",
    "quantum": "Quantum-inspired",
}

TAXONOMY_ORDER = [
    "evolutionary",
    "swarm",
    "physics",
    "human",
    "bio",
    "system",
    "mathematics",
    "music",
    "sota",
    "quantum",
]


def autodoc_block(mod: str) -> list[str]:
    """One module's rendered API page content (MyST + Sphinx autodoc)."""
    return [
        "```{eval-rst}",
        f".. automodule:: {mod}",
        "   :members:",
        "",
        "```",
        "",
    ]


def anchor(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", name.lower())


def module_files(tax: str, pkg: str) -> list[str]:
    """Module directives for one family package, original first."""
    base = f"menzoo.algorithms.{tax}.{pkg}"
    mods = [base, f"{base}.operators"]
    for f in sorted((ALG / tax / pkg).glob("*.py")):
        if f.name not in ("__init__.py", "operators.py"):
            mods.append(f"{base}.{f.stem}")
    return mods


FamilyRow = tuple[str, str, str, str, list[str], str, str]
"""One registry row: taxonomy, package, acronym, primary, variants, name, note."""

OPERATOR_SUMMARY = {
    "clip": "project a candidate block into its box",
    "oppose": "opposition-based jump",
    "bounds": "per-dimension `(low, high)` arrays",
    "levy": "Mantegna Levy-flight steps",
    "chaotic": "chaotic-map sequence",
    "perturb": "masked Gaussian perturbation",
    "binomial_xover": "binomial trial recombination",
    "arith_blend": "convex blend of two parents",
    "lehmer_mean": "weighted Lehmer mean of successful parameters",
    "uniform": "seed the population uniformly in the bounds",
    "greedy": "score aside and keep the winners (elitism)",
    "roulette": "fitness-proportionate sampling",
    "score": "snapshot scoring of a row block",
    "keep_winners": "snapshot selection returning the improvement mask",
    "cost": "fitness in minimization form",
    "beats": "strict sense-aware scalar comparison",
    "improves": "non-strict comparison (ties count as improvement)",
}


def operator_modules(ops_module) -> list[tuple[str, list[str], list[str]]]:
    """Return ``(module name, operators, constants)`` for each Operator Module.

    The order follows ``OperatorMixin``'s MRO, so the page cannot drift away
    from what ``OperatorMixin`` actually composes. A member is an operator when
    it is a kernel or a ``staticmethod``; anything else declared on the class
    (a ``cm.Constant`` descriptor) is a constant.
    """
    mixin = ops_module.OperatorMixin
    out: list[tuple[str, list[str], list[str]]] = []
    for klass in mixin.__mro__[1:]:
        if klass.__module__ != ops_module.__name__:
            continue
        members: list[str] = []
        constants: list[str] = []
        for name, value in vars(klass).items():
            if name.startswith("_"):
                continue
            if isinstance(value, staticmethod) or callable(value):
                members.append(name)
            else:
                constants.append(name)
        out.append((klass.__name__, sorted(members), sorted(constants)))
    return out


def render_operators(ops_module) -> str:
    """Render the operators page from the live module structure."""
    modules = operator_modules(ops_module)
    out = [
        "# Operators",
        "",
        "The global operator vocabulary shared by every algorithm, from",
        "`menzoo.operators`. Each operator has one implementation,",
        "usable as a plain function or as `self.<operator>` inside any template",
        "class.",
        "",
        "## Operator Modules",
        "",
        "The vocabulary is split into focused **Operator Modules** (`@cm.module`",
        "classes, the cmenpy 2026b1 term for a reusable mixin), and",
        "{py:obj}`OperatorMixin <menzoo.operators.OperatorMixin>` composes",
        "all of them:",
        "",
        "| Module | Operator | Meaning |",
        "| --- | --- | --- |",
    ]
    for name, members, _ in modules:
        if not members:
            out.append(f"| `{name}` | — | — |")
            continue
        for member in sorted(members):
            summary = OPERATOR_SUMMARY.get(member, "see the API reference below")
            out.append(f"| `{name}` | `{member}` | {summary} |")
    out += [
        "",
        "Composition is plain inheritance, so `cm.prepare(model)` walks",
        "`cls.__mro__` and compiles kernels declared at any level with the",
        "model's own options; a name collision resolves leftmost-base-wins. A",
        "model that needs one concern — say selection only — can mix in that",
        "module alone instead of the whole vocabulary.",
        "",
        "Each family adds its own Operator Module",
        "(`<Algorithm>OperatorMixin` in the family's `operators.py`), which",
        "inherits `OperatorMixin` and holds that algorithm's math only.",
        "",
        "## Constants",
        "",
        "A hyperparameter the paper fixes — not a tuning knob — is declared",
        "with `cm.Constant` on the owning module:",
        "",
        "```python",
        "@cm.module",
        "class GreyWolfOptimizerOperatorMixin(OperatorMixin):",
        "    #: start of the linear schedule taking ``a`` from 2 down to 0.",
        "    CONTROL_A_START: cm.Constant[float, 2.0]",
        "```",
        "",
        "Constants are read-only, materialized at import so they are reachable",
        "on the module before any model includes it, inherited by every variant,",
        "and never bound to the constructor (passing one raises `TypeError`).",
        "Values the user should tune stay `cm.Argument`. Because a constant is a",
        "Python descriptor, it is read in `evolve` and passed into kernels as an",
        "argument; kernel bodies never reference one.",
        "",
        "The global vocabulary contributes:",
        "",
    ]
    for name, _, constants in modules:
        for const in constants:
            value = getattr(getattr(ops_module, name), const)
            out.append(f"* `{name}.{const}` = `{value!r}`")
    out += [
        "",
        "so the shared defaults have one source.",
        "",
        "## Casting views",
        "",
        "`pop.X` / `pop.F` are live views. Read them with the explicit",
        '`cm.cast(value, dtype=None, layout="A")` API — an implicit',
        "`np.asarray` of a full view is deprecated in cmenpy 2026b1:",
        "",
        "```python",
        "x = cm.cast(pop.X[:n], float)  # solutions of the active rows",
        "f = cm.cast(pop.F[:n], float)  # their fitness column",
        "```",
        "",
        "Kernels already return ndarrays, so their results are used unwrapped:",
        "`self.clip(new_x, low, high)`, not `np.asarray(self.clip(...))`.",
        "",
        "Algorithm-specific operators live with their algorithm (see the [study",
        "guide](study-guide.md) and the per-taxonomy API pages).",
        "",
    ]
    out += autodoc_block("menzoo.operators")
    return "\n".join(out)


def render_algorithms(rows: list[FamilyRow]) -> str:
    groups: dict[str, list[FamilyRow]] = {}
    for r in rows:
        groups.setdefault(r[0], []).append(r)
    out = [
        "# Algorithms",
        "",
        "The collection implements **206 optimizers** in **123 families**,",
        "grouped by the MEALPY taxonomy. Every algorithm lives in its own package",
        "(`menzoo.algorithms.<taxonomy>.<abbrev>/`) with an",
        "`<Algorithm>OperatorMixin` (`operators.py`), the original in",
        "`__init__.py`, and one variant per file. Optimizers are addressed by",
        "**full class name**; the Acronym column is only a cross-reference",
        "to the literature (`*` marks paper-derived additions).",
        "",
        "```python",
        "import menzoo as mz",
        "",
        'gwo = mz.get_optimizer("GreyWolfOptimizer")  # or mz.GreyWolfOptimizer',
        'rw = mz.get_optimizer("RandomWalkGreyWolfOptimizer")',
        'swarm_gwo = mz.find_optimizers(family="GWO")',
        'adaptive = mz.find_optimizers("Adaptive", taxonomy="swarm")',
        "```",
        "",
    ]
    for tax in TAXONOMY_ORDER:
        items = groups[tax]
        n = sum(len(r[4]) for r in items)
        fam_word = "family" if len(items) == 1 else "families"
        out += [
            f"## {TITLES[tax]} ({len(items)} {fam_word}, {n} implementations)",
            "",
            # fixed widths: LaTeX otherwise crushes all but the Variants column
            "```{table}",
            ":class: algorithms-table",
            ":widths: 20 11 21 48",
            "",
            "| Family | Acronym | Module | Variants |",
            "| --- | --- | --- | --- |",
        ]
        for _, pkg, acr, _primary, variants, name, note in items:
            star = " *" if note == "paper-derived" else ""
            if note == "renamed":
                star = " †"
            link = f"[{tax}/{pkg}/](api/{tax}.md#{anchor(_primary)})"
            out.append(
                f"| {name}{star} | `{acr}` | {link} | "
                + ", ".join(f"`{c}`" for c in variants)
                + " |"
            )
        out += ["```", ""]
    out += [
        "\\* paper-derived: added from the papers list rather than the main",
        "reference catalogue.",
        "",
        "† `CircleSA` is listed as `OriginalCSA` in the references and renamed",
        "here to avoid colliding with Cuckoo Search.",
        "",
    ]
    return "\n".join(out)


def render_api_index() -> str:
    out = [
        "# API Reference",
        "",
        "The full catalogue, grouped by taxonomy. Every optimizer is",
        "addressed by its full class name:",
        "",
        "```python",
        "import menzoo as mz",
        "",
        'mz.ALGORITHMS["GreyWolfOptimizer"]',
        'mz.get_optimizer("ComprehensiveLearningParticleSwarmOptimization")',
        "mz.GreyWolfOptimizer  # class names resolve as attributes",
        "```",
        "",
        "```{toctree}",
        ":hidden:",
        ":maxdepth: 2",
        "",
        "registry",
        "runtime",
        *TAXONOMY_ORDER,
        "```",
        "",
        "## Package",
        "",
    ]
    out += autodoc_block("menzoo")
    return "\n".join(out)


def render_api(rows: list[FamilyRow]) -> dict[str, str]:
    groups: dict[str, list[FamilyRow]] = {}
    for r in rows:
        groups.setdefault(r[0], []).append(r)
    registry = [
        "# Registry",
        "",
        "`ALGORITHMS` maps every full class name to its optimizer,",
        "`GROUPS` maps each taxonomy to its primary classes,",
        "`get_optimizer(name)` resolves a class name or family acronym (e.g.",
        '`"GWO"`), `find_optimizers(...)` filters by taxonomy, family, or',
        "pattern, and `describe_optimizer(name)` returns catalogue metadata.",
        "",
    ]
    registry += autodoc_block("menzoo.algorithms")
    runtime = [
        "# Runtime helpers",
        "",
        "Kernel introspection forwarded to `cmenpy`: since 2026b1,",
        "`cm.kernels` and `cm.prepare` walk the class MRO, so operators",
        "inherited from operator mixins are reported as well.",
        "",
    ]
    runtime += autodoc_block("menzoo.runtime")
    pages = {
        "docs/api/index.md": render_api_index(),
        "docs/api/registry.md": "\n".join(registry),
        "docs/api/runtime.md": "\n".join(runtime),
    }
    for tax in TAXONOMY_ORDER:
        lines = [f"# {TITLES[tax]} algorithms", ""]
        for _, pkg, _acr, _primary, _variants, _name, _note in groups[tax]:
            lines += [f"## {_primary}", ""]
            for mod in module_files(tax, pkg):
                lines += autodoc_block(mod)
        pages[f"docs/api/{tax}.md"] = "\n".join(lines)
    return pages


def main() -> int:
    global _ROWS
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    sys.path.insert(0, str(ROOT / "src"))
    from menzoo import operators
    from menzoo.algorithms import _FAMILIES

    rows: list[FamilyRow] = list(_FAMILIES)
    pages = {"docs/algorithms.md": render_algorithms(rows), **render_api(rows)}
    pages["docs/operators.md"] = render_operators(operators)
    dirty = False
    for rel, text in pages.items():
        p = ROOT / rel
        if args.check:
            if not p.exists() or p.read_text() != text:
                print(f"stale: {rel}")
                dirty = True
        else:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text)
            print(f"wrote {rel}")
    return 1 if dirty else 0


if __name__ == "__main__":
    raise SystemExit(main())
