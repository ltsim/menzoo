# Contributing

## Templates and releases

GitHub issue forms, the pull-request template, and the release checklist live
in `.github/`. Use the issue forms for bug reports, feature and algorithm
requests, and release tracking; the release notes categories are configured in
`.github/release.yml`.

Publishing a GitHub Release triggers `.github/workflows/publish.yml`. The
workflow checks that the release tag matches `version` in `pyproject.toml` and
`__version__` in `src/menzoo/__init__.py`, runs the gates, builds the wheel and
sdist with `uv build`, and publishes to PyPI using Trusted Publishing (OIDC, no
API token).

One-time repository setup:

- Configure a Trusted Publisher on PyPI for owner `ltsim`, repository
  `menzoo`, workflow `publish.yml`, and environment `pypi`.
- Create the `pypi` GitHub environment (optionally with required reviewers).

`cmenpy>=2026b2` must be available on PyPI before releasing `menzoo` there.
Until then `[tool.uv.sources]` pulls `cmenpy` from Git, so a PyPI install cannot
resolve the dependency.

## Adding an algorithm

1. Create `src/menzoo/algorithms/<taxonomy>/<abbrev>/` with:
   - `operators.py` — an `@cm.module` Operator Module
     `<Name>OperatorMixin(OperatorMixin)` with the algorithm's kernels
     (methods) and helpers (`@staticmethod`), plus its fixed hyperparameters
     as `cm.Constant` fields. Reuse globals via `self.*`; never copy them.
   - `__init__.py` — family docstring, the original class, and re-exports
     of every variant.
   - `<variant>.py` — one variant class per file, named by its catalogue
     abbreviation in lowercase.
2. Register it in `src/menzoo/algorithms/__init__.py`
   (`_FAMILIES`) and run `python scripts/gen_docs.py` to refresh the
   catalogue and API pages.
3. Follow the docstring style below, then run the gates:
   `uv run ruff check .`, `uv run ruff format --check .`, `uv run ty check`,
   `uv run pytest`, `uv run python scripts/check_docstrings.py`,
   `uv run sphinx-build -W --keep-going -b html docs site`.

## Building the documentation

| Task | Command |
| --- | --- |
| Regenerate the catalogue, API and operator pages | `uv run python scripts/gen_docs.py` |
| Check they are current | `uv run python scripts/gen_docs.py --check` |
| HTML, as CI builds it | `uv run sphinx-build -W --keep-going -b html docs site` |
| Live rebuild while editing | `uv run sphinx-autobuild docs site --watch src` |
| PDF | `uv run sphinx-build -M latexpdf docs _build` |

Never edit `docs/algorithms.md`, `docs/operators.md` or `docs/api/` by hand;
change `scripts/gen_docs.py` or the docstrings. Live rebuilding does not run the
generator. The PDF needs a system TeX with `xelatex`, `latexmk` and the DejaVu
fonts, and CI does not build it.

The optimizer and family totals are written by hand in
`tests/test_algorithms.py`, `scripts/gen_docs.py`, `README.md`,
`docs/index.md` and `docs/usage.md`.

## Docstring style (Google, Sphinx)

Docstrings use [Google style](https://google.github.io/styleguide/pyguide.html#38-comments-and-docstrings),
rendered by Sphinx autodoc with `napoleon`; a build-time hook in `docs/conf.py`
translates the markdown-flavoured conventions below into RST roles. Conventions:

* Sections: `Args:` (names must match the signature), `Returns:`,
  `Attributes:` (every `cm.Argument` hyperparameter, every `cm.Variable`
  internal state **and** every `cm.Constant` fixed hyperparameter),
  `Raises:` where code raises.
* No type annotations in prose — annotations are the single source of
  truth, so there is no `:type:`/`:rtype:` equivalent.
* Cross-references use reference-style links to the full dotted target:
  `` [`hunt`][menzoo.algorithms.swarm.gwo.operators.GreyWolfOptimizerOperatorMixin.hunt] ``
  (the `docs/conf.py` hook renders these as Sphinx cross-references).
  Fall back to inline code when the target is not a documented object.
* Formulas use dollar delimiters: `$A = a(2r-1)$` inline (a few wrap across
  lines inside one paragraph). Keep parameter names in code style. Write Greek
  letters in plain words (`alpha`, `beta`, `epsilon`): inside a normal docstring
  Python reads `\alpha`, `\beta`, `\varepsilon` as escape sequences, which
  injects control characters and corrupts the rendered text.
* Each `cm.Constant` carries a `#:` comment naming the paper equation it
  comes from, and is repeated in the class `Attributes:` section.
* Admonitions use MyST syntax (`:::{note}` … `:::`).

Worked operator example:

```python
@cm.vectorize
def scale(r: ScalarFloat, a: ScalarFloat) -> ScalarFloat:
    """Encircling coefficient $A = a(2r-1)$ (elementwise).

    Args:
        r: Uniform random draw in `[0, 1]`.
        a: Control parameter decaying from 2 to 0 over the run.

    Returns:
        One `A` coefficient; values with $|A| > 1$ explore.
    """
    return float(a * (2.0 * r - 1.0))
```

`scripts/check_docstrings.py` enforces all of this in CI.
