## Summary

<!-- Describe the change and why it is needed. -->

## Related issue

<!-- Closes #123 -->

## Type of change

- [ ] Bug fix
- [ ] New feature
- [ ] New algorithm family or variant
- [ ] Documentation update
- [ ] Tooling or CI
- [ ] Breaking change

## Verification

- [ ] `uv run ruff check .`
- [ ] `uv run ruff format --check .`
- [ ] `uv run ty check`
- [ ] `uv run pytest`
- [ ] `uv run python scripts/check_docstrings.py`
- [ ] `uv run python scripts/gen_docs.py --check`
- [ ] `uv run sphinx-build -W --keep-going -b html docs site`

## Checklist

- [ ] Generated docs were refreshed with `uv run python scripts/gen_docs.py` (if algorithms, operators, or docstrings changed).
- [ ] Hand-maintained counts were updated in `tests/test_algorithms.py`, `tests/test_operator_modules.py`, `scripts/gen_docs.py`, `README.md`, and `docs/index.md` (if families or optimizers changed).
- [ ] New public classes, arguments, variables, and constants have complete Google-style docstrings.
- [ ] No files in `docs/algorithms.md`, `docs/operators.md`, or `docs/api/` were edited by hand.
- [ ] Tests were added or updated for behavior changes.

## Notes for reviewers

<!-- Screenshots, benchmark results, or anything else. -->

## Breaking changes

<!-- Describe any breaking change and migration steps; write "None" otherwise. -->
