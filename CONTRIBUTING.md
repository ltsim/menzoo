# Contributing to menzoo

Thanks for your interest in contributing to **menzoo**.

For the full, up-to-date guide (including docstring conventions and documentation build details), see [`docs/contributing.md`](docs/contributing.md).

## Development setup

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/ltsim/menzoo.git
cd menzoo
uv sync
```

> Note: `cmenpy>=2026b2` is currently sourced from Git (see `[tool.uv.sources]` in `pyproject.toml`) until it is published on PyPI.

## Issues, pull requests, and releases

Use the GitHub issue forms and PR template in [`.github/`](.github/). For the
release checklist and PyPI Trusted Publishing setup, see
[`docs/contributing.md`](docs/contributing.md#templates-and-releases).

## Common tasks

| Task | Command |
| --- | --- |
| Run tests | `uv run pytest` |
| Lint | `uv run ruff check .` |
| Format | `uv run ruff format .` |
| Format check | `uv run ruff format --check .` |
| Type check | `uv run ty check` |
| Regenerate generated docs | `uv run python scripts/gen_docs.py` |
| Check generated docs are current | `uv run python scripts/gen_docs.py --check` |
| Docstring checks | `uv run python scripts/check_docstrings.py` |
| Build docs (strict) | `uv run sphinx-build -W --keep-going -b html docs site` |

## Adding an algorithm

1. Create `src/menzoo/algorithms/<taxonomy>/<abbrev>/` with:
   - `operators.py` — an `@cm.module` operator mixin (`<Name>OperatorMixin(OperatorMixin)`) containing the algorithm's vectorized kernels/helpers and fixed hyperparameters as `cm.Constant` fields. Reuse shared operators via `self.*`; do not duplicate them.
   - `__init__.py` — family docstring, original class, and re-exports of every variant.
   - `<variant>.py` — one variant class per file, named by its catalogue abbreviation in lowercase.
2. Register the family in `src/menzoo/algorithms/__init__.py` (`_FAMILIES`).
3. Regenerate docs: `uv run python scripts/gen_docs.py`.
4. Update hand-maintained totals where applicable (`tests/test_algorithms.py`, `scripts/gen_docs.py`, `README.md`, `docs/index.md`, `docs/usage.md`).
5. Run the quality gates before opening a PR:

```bash
uv run ruff check .
uv run ruff format --check .
uv run ty check
uv run pytest
uv run python scripts/check_docstrings.py
uv run sphinx-build -W --keep-going -b html docs site
```

## Docstrings and generated files

- Docstrings follow Google style (rendered by Sphinx Napoleon). See `docs/contributing.md` for the project's conventions (cross-references, formulas, `cm.Constant` documentation, etc.).
- Do **not** edit generated files by hand: `docs/algorithms.md`, `docs/operators.md`, and `docs/api/` are produced by `scripts/gen_docs.py`.

## Reporting issues

- Use GitHub Issues for bugs and feature requests: <https://github.com/ltsim/menzoo/issues>
- For suspected algorithm/result issues, also check [`docs/known-issues.md`](docs/known-issues.md).

## License

By contributing, you agree that your contributions will be licensed under the repository's [GNU GPLv3](LICENSE.md) license.
