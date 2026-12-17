# menzoo

**Metaheuristic Evolutionary & Nature-inspired Zoo of Optimization**

**206 optimizers** across **123 families** (grey wolf, particle swarm, differential evolution, and others), built on **[cmenpy](https://github.com/ltsim/cmenpy)** and benchmarked with **[opfunu-core](https://pypi.org/project/opfunu-core/)** and **[enoppy-core](https://pypi.org/project/enoppy-core/)**.

## Installation

```bash
uv add menzoo       # or: pip install menzoo
```

Requires **Python 3.11+** and **cmenpy `>=2026b2`**.

Numba is an **optional backend** for the compiled (and parallel) kernels —
without it the kernels run as plain Python. Install it with the `numba`
extra:

```bash
uv add "menzoo[numba]"   # or: pip install "menzoo[numba]"
```

## Layout

Each algorithm lives in its own module with an `<Algorithm>OperatorMixin` (a `cmenpy` `@cm.module` holding its vectorized operators and `cm.Constant` hyperparameters) and one `@cm.template` class per variant, addressed by full class name (`GreyWolfOptimizer`, `RandomWalkGreyWolfOptimizer`, …).

Shared operators (`clip`, `oppose`, `greedy`, `levy`, …) live in `menzoo.operators`, composed from `RepairOps`, `MutationOps`, `CrossoverOps`, `SelectionOps`, and `ComparisonOps` into `OperatorMixin`, so every algorithm calls them as `self.<operator>`.

Benchmarks are not vendored: install `opfunu-core` (numerical) or `enoppy-core` (engineering) as needed. Both expose plain callables that match `cmenpy`'s `Target` contract. The codebase is `ty check` clean and tested with `pytest`.

## Collection status

**Development status: 3 – Alpha.** The full catalogue is implemented and
tested:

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

## Next steps

- [Usage](usage.md) — run an optimizer against a benchmark.
- [Study guide](study-guide.md) — the operator model and kernel kinds.
- [Algorithms](algorithms.md) — the full catalogue by family and variant.
- [References](references.md) — the papers behind the catalogue.
- [Papers](papers.md) — the bibliography the catalogue was checked against.
- [API Reference](api/index.md) — generated from the source docstrings.
- [Known issues](known-issues.md) — read before trusting results.

```{toctree}
:maxdepth: 2
:hidden:

usage
known-issues
study-guide
operators
architecture
algorithms
api/index
references
papers
changelog
contributing
```
