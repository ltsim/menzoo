# menzoo

[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg?style=flat-square)](https://www.gnu.org/licenses/gpl-3.0)
![PyPI - Version](https://img.shields.io/pypi/v/menzoo?style=flat-square)
![PyPI - Python Version](https://img.shields.io/pypi/pyversions/menzoo?style=flat-square)
![PyPI - Wheel](https://img.shields.io/pypi/wheel/menzoo?style=flat-square)
![PyPI - Downloads](https://img.shields.io/pypi/dm/menzoo?style=flat-square)
![Testing](https://img.shields.io/github/actions/workflow/status/ltsim/menzoo/test.yml?style=flat-square&logo=pytest&label=Testing)
![Docs](https://img.shields.io/github/actions/workflow/status/ltsim/menzoo/docs.yml?style=flat-square&logo=sphinx&label=Docs)

**Metaheuristic Evolutionary & Nature-inspired Zoo of Optimization**

`menzoo` collects **206 optimizers** across **123 families** on top of
[`cmenpy`](https://github.com/ltsim/cmenpy). Each algorithm sits in its own
package with an `<Algorithm>OperatorMixin` (`@cm.module` for vectorized
operators and `cm.Constant` hyperparameters) and one `@cm.template` class per
variant, addressed by full class name. Shared operators live in
`menzoo.operators`, where `OperatorMixin` composes `RepairOps`, `MutationOps`,
`CrossoverOps`, `SelectionOps`, and `ComparisonOps`.

The catalogue is implemented and tested, while the API
may still change. Read [Known issues](docs/known-issues.md) before trusting
results on unfamiliar families.

## Installation

```bash
uv add menzoo
# or: pip install menzoo
```

Needs Python 3.11+ and [`cmenpy`](https://pypi.org/project/cmenpy/) `>=2026b2`.

Kernels run as plain Python by default. Add the `numba` extra for compiled and
parallel execution:

```bash
uv add "menzoo[numba]"
# or: pip install "menzoo[numba]"
```

Benchmarks are separate packages:

```bash
uv add opfunu-core  # numerical functions
uv add enoppy-core  # engineering problems
```

## Quickstart

Look up optimizers by full class name (short acronyms are not in the API) and
call `solve` with any `cmenpy`-compatible objective:

```python
import opfunu

import menzoo as mz

quartic = opfunu.get_functions_by_classname("Quartic")[0](ndim=3)

gwo = mz.get_optimizer("GreyWolfOptimizer")(seed=1)  # or mz.GreyWolfOptimizer(seed=1)
best_fitness, best_point = gwo.solve(
    lambda x: float(quartic.evaluate(x)),
    [(-5.0, 5.0)] * 3,
    epochs=100,
    pop_size=30,
)
```

To inspect the compiled operators an optimizer inherits from its mixins:

```python
print(mz.prepare(gwo))
```

More examples sit in `examples/` (`basics/`, `combinatorial/`, `travels/`,
`images/`, `custom/`), and the full guide is in
[Usage](docs/usage.md) and the [API reference](docs/api/index.md).

## Catalogue

**206 implementations** across **10 taxonomy groups** (see
[Algorithms](docs/algorithms.md), [Study guide](docs/study-guide.md),
[References](docs/references.md), and [Papers](docs/papers.md)):

| Taxonomy     | Families | Implementations |
| ------------ | -------: | --------------: |
| Swarm        |       55 |              89 |
| Human        |       15 |              30 |
| Physics      |       11 |              20 |
| Bio-inspired |       11 |              16 |
| Mathematics  |       13 |              15 |
| Evolutionary |        8 |              20 |
| Quantum      |        4 |               4 |
| System       |        3 |               8 |
| SOTA         |        2 |               2 |
| Music        |        1 |               2 |

## Development

| Task            | Command                                                |
| --------------- | ------------------------------------------------------ |
| Install / sync  | `uv sync`                                              |
| Tests           | `uv run pytest`                                        |
| Type checking   | `uv run ty check`                                      |
| Lint            | `uv run ruff check .`                                  |
| Format          | `uv run ruff format .`                                 |
| Docs (build)    | `uv run sphinx-build -b html docs site`                |
| Docs (strict)   | `uv run sphinx-build -W --keep-going -b html docs site` |
| Docs (generate) | `uv run python scripts/gen_docs.py`                    |
| Docstring check | `uv run python scripts/check_docstrings.py`            |
| Docs (live)     | `uv run sphinx-autobuild docs site --watch src`        |
| Docs (PDF)      | `uv run sphinx-build -M latexpdf docs _build`          |

The PDF build requires a system TeX installation with `xelatex`, `latexmk`, and
the DejaVu fonts.

## License

[GNU GPLv3](LICENSE.md), matching `cmenpy`.
