# Architecture

## Layout

```text
src/menzoo/
  __init__.py          # ALGORITHMS, GROUPS, get_optimizer, prepare, kernels
  operators.py         # global vocabulary as composed Operator Modules
  typing.py            # FloatMatrix / FloatVector / ScalarFloat aliases
  runtime.py           # re-exports cm.kernels() / cm.prepare()
  algorithms/
    <taxonomy>/        # evolutionary, swarm, physics, human, bio,
                       # mathematics, system, music, sota, quantum
      <abbrev>/        # one package per algorithm, e.g. swarm/gwo/
        __init__.py    # family docstring + the original class + re-exports
        operators.py   # <Algorithm>OperatorMixin (family Operator Module)
        <variant>.py   # one variant class per file, e.g. rw_gwo.py
```

One algorithm always means three things: a package named by its catalogue
abbreviation, an operator mixin holding its vectorized math, and template
classes addressed by **full class name** (`GreyWolfOptimizer`, never `GWO`).

## The operator pattern

Each template class implements two hooks:

* `initialize(ctx)` — seed the population and set up state once.
* `evolve(e, ctx)` — advance one epoch: sample coefficients, call
  operators, select with `self.greedy(...)` using `ctx.sense`.

Operators come in three layers:

1. **Shared Operator Modules** (`menzoo.operators`): focused
   `@cm.module` classes — `RepairOps`, `MutationOps`, `CrossoverOps`,
   `SelectionOps`, `ComparisonOps` — each owning one concern.
2. **Global vocabulary** (`OperatorMixin`): those modules composed, so every
   algorithm inherits the same operators (`self.greedy(...)`, `self.clip(...)`).
3. **Family-specific** (`<Algorithm>OperatorMixin` in the package's
   `operators.py`, also an `@cm.module`): that algorithm's math only. Variants
   of another algorithm reuse its mixin (e.g. quantum-grey-wolf reuses the
   grey-wolf hunt) instead of copying kernels.

Composition is plain inheritance: `cm.prepare(model)` walks `cls.__mro__`, so
kernels declared in any of the three layers are compiled with the model's own
options, and name collisions resolve leftmost-base-wins.

## Constants and casts

* A hyperparameter the paper fixes is a `cm.Constant` on the family module
  (`CONTROL_A_START: cm.Constant[float, 2.0]`): read-only, inherited by every
  variant, and never constructor-bound. A parameter the user tunes stays a
  `cm.Argument`. Constants are Python-level descriptors, so they are read in
  `evolve` and passed *into* kernels; kernel bodies never reference one.
* Population views are read with `cm.cast(pop.X[:n], float)` rather than the
  deprecated implicit `np.asarray` cast, and kernels already return ndarrays,
  so their results are used unwrapped.

## Kernel policy

Random sampling stays in Python (`ctx.rng` cannot enter numba); kernels do
the deterministic math:

| Shape | Decorator |
| --- | --- |
| scalar → scalar | `@cm.vectorize` |
| one core axis (`'n'`) | `@cm.reduce` (last parameter is `out`) |
| cross-row / population-coupled | `@cm.precompile` (`parallel=True` + `cm.prange` when rows are independent) |

Numba is an **optional backend**: the kernels are compiled (and
`@cm.precompile(parallel=True)` runs them in parallel) when numba is
installed — through the `numba` extra — and otherwise run as plain Python.
`cm.prange` works in both modes: it is numba's `prange` when numba is
available and the builtin `range` otherwise.

## Verification story

* `tests/test_algorithms.py` runs every registered optimizer briefly on a
  benchmark and checks that it returns a finite fitness and a point inside the
  bounds, and pins the number of optimizers and families.
* `tests/test_operator_modules.py` pins the structure: every family mixin is an
  `@cm.module`, every `cm.Constant` is read-only and rejected by the
  constructor, no family shadows a base constant with a different value, and no
  deprecated full-view cast came back.
* `tests/test_cmenpy_2026b2.py` checks every optimizer for per-dimension
  bounds, identical search paths under `min` and `max`, exact evaluation
  budgets and combinatorial spaces.
* CI also runs `ruff`, `ruff format --check`, `ty check` (strict) and a strict
  Sphinx build.

The tests do not check solution quality or reproducibility against recorded
values.
