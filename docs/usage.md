# Usage

## Algorithms

Every optimizer is resolved by **full class name** (short acronyms are not in the public API):

```python
import numpy as np

import menzoo as mz


def objective(x):
    return float(np.sum(x * x))


bounds = [(-5.0, 5.0)] * 3

gwo = mz.get_optimizer("GreyWolfOptimizer")
cl = mz.get_optimizer("ComprehensiveLearningParticleSwarmOptimization")
rw = mz.get_optimizer("RandomWalkGreyWolfOptimizer")

best_fitness, best_point = gwo(seed=1).solve(objective, bounds, epochs=30, pop_size=15)
best_fitness, best_point = cl(seed=1).solve(objective, bounds, epochs=30, pop_size=15)
```

See [Algorithms](algorithms.md) for the full catalogue and the
[Study guide](study-guide.md) for the operator model. Class names also resolve
as package attributes (`mz.GreyWolfOptimizer`); `mz.ALGORITHMS` / `mz.GROUPS`
expose the registry for sweeps, and `mz.prepare(model)` reports an optimizer's
compiled operators, including those inherited from its mixins.

### Finding and filtering optimizers

Use `mz.find_optimizers(...)` to filter the catalogue by name pattern,
taxonomy, family/acronym, primary status, origin note, or a predicate, and
`mz.describe_optimizer(...)` to inspect an optimizer's metadata:

```python
import menzoo as mz

# Substring or glob pattern + taxonomy
swarm_adaptive = mz.find_optimizers("Adaptive", taxonomy="swarm")
pso_variants = mz.find_optimizers("*ParticleSwarm*")

# Filter by family acronym, package, or display name
gwo_family = mz.find_optimizers(family="GWO")

# Primary (original) implementations only
primaries = mz.find_optimizers(primary_only=True)

# Alias, case-insensitive lookup, and metadata inspection
gwo = mz.get_optimizer("GWO")
pso = mz.get_optimizer("pso", ignore_case=True)
info = mz.describe_optimizer("GreyWolfOptimizer")
print(info.taxonomy, info.acronym, info.is_primary)
```

## Options

Arguments to the model configure the optimizer; arguments to `solve` configure
the run:

| Where | Argument | Meaning |
| --- | --- | --- |
| model | `seed` | random seed |
| model | the optimizer's own parameters, e.g. `w`, `c1`, `c2` for PSO | tuning |
| model | `numba=False` | run the kernels as plain Python |
| model | `parallel=True` | compile parallel kernels; off unless set |
| `solve` | `epochs`, `pop_size` | length and size of the run |
| `solve` | `sense` | `"min"` (default) or `"max"` |
| `solve` | `terminator=cm.MaxEvaluation(nfe=...)` | stop on a budget or another condition |
| `solve` | `callback` | watch each epoch and stop on your own rule |
| `solve` | `history=cm.Tracker()` | record the run, read it back in `model.history` |
| `solve` | `space=cm.permutations(n)` and others | discrete or mixed variables, instead of `bounds` |

Calling a model returns a new configured model, so keep the result:
`model = mz.get_optimizer(name)(seed=1)`.

`parallel=True` has one caveat: forking a process after a parallel run kills the
child when numba uses its OpenMP threading layer. Use the `spawn` start method,
or set `NUMBA_THREADING_LAYER=workqueue`.

## Budgets, history and discrete problems

```python
import numpy as np

import cmenpy as cm

import menzoo as mz


def objective(x):
    return float(np.sum(x * x))


model = mz.get_optimizer("GreyWolfOptimizer")(seed=1)
fitness, point = model.solve(
    objective,
    [(-5.0, 5.0), (0.0, 1.0), (10.0, 20.0)],  # one interval per dimension
    epochs=1_000,
    pop_size=15,
    terminator=cm.MaxEvaluation(nfe=2_000),
    history=cm.Tracker(),
)
print(model.report.reason)

cost, order = mz.get_optimizer("GreyWolfOptimizer")(seed=1).solve(
    lambda p: float(np.sum(p * np.arange(8))),
    space=cm.permutations(8),
    epochs=50,
    pop_size=20,
)
```

`epochs` is still required with a terminator: many optimizers use it to schedule
their coefficients, so set it near the number of epochs the budget allows. See
the `cmenpy` guides on [stopping a run](https://ltsim.github.io/cmenpy/runs/)
and [combinatorial spaces](https://ltsim.github.io/cmenpy/spaces/). The
optimizers are continuous; on a discrete space they search random keys, which
works but is no substitute for a method built for the problem.

## Benchmarks

Benchmark functions are **not vendored** in this package. They come from the
optional suites:

- [`opfunu-core`](https://pypi.org/project/opfunu-core/) — numerical benchmark
  functions (CEC suites, classical functions).
- [`enoppy-core`](https://pypi.org/project/enoppy-core/) — real-world engineering
  optimization problems, some of them constrained.

```bash
uv add opfunu-core  # numerical
uv add enoppy-core  # engineering
```

A `opfunu` function is built for a given dimension and evaluated on a point of
the search space:

```python
import numpy as np
import opfunu

quartic = opfunu.get_functions_by_classname("Quartic")[0](ndim=3)

quartic.evaluate(np.zeros(3))
quartic.lb, quartic.ub  # search space limits of the function
```

`opfunu` also exposes the whole catalogue, which is handy when a function is
selected dynamically:

```python
opfunu.get_name_based_functions(ndim=3)  # every function defined for 3 dims
opfunu.get_functions_by_classname("Quartic")
```

## Optimizing a benchmark with cmenpy

Wrap the benchmark's `evaluate` method in a one-argument callable:

```python
import cmenpy as cm
import opfunu

import menzoo as mz

quartic = opfunu.get_functions_by_classname("Quartic")[0](ndim=3)


def objective(x):
    return float(quartic.evaluate(x))


best_fitness, best_point = mz.get_optimizer("GreyWolfOptimizer")(seed=1).solve(
    objective,
    cm.Bounds([(-1, 1), (-1, 1), (-1, 1)]),
    epochs=30,
    pop_size=15,
    pop_range=(1, 25),
)

print("Best fitness:", best_fitness)
print("Best point:", best_point)
```

`solve` returns a result that unpacks as `fitness, position`, the best point
scored during the run, so swapping the objective is a
one-line change:

```python
ackley = opfunu.get_functions_by_classname("Ackley01")[0](ndim=3)

best_fitness, best_point = mz.get_optimizer("GreyWolfOptimizer")(seed=1).solve(
    lambda x: float(ackley.evaluate(x)),
    cm.Bounds([(-1, 1), (-1, 1), (-1, 1)]),
    epochs=30,
    pop_size=15,
    pop_range=(1, 25),
)
```

## Writing your own algorithm

For quick prototypes without a `@cm.template` class and operator mixin, `cmenpy` lets you declare a standalone optimizer with `@cm.declare()`:

```python
import numpy as np

import cmenpy as cm


@cm.declare()
def my_algorithm(args, epoch, ctx):
    buff, bounds, rng = ctx.buff, ctx.bounds, ctx.rng

    pop = cm.PopulationSwarm(buff)

    pop.compute << bounds.sample(rng, pop.size)
    b_pop = pop.F[pop.best]

    for _ in epoch:
        pop.compute << bounds.clip(~pop.X + rng.uniform(-1, 1, (pop.size, bounds.ndim)))

        if pop.F[pop.best] < b_pop and pop.size > 1:
            w_pop = pop.F[pop.worst]

            pop.remove(pop.worst)
        else:
            if pop.free_space:
                pop.insert(bounds.sample(rng))
```

It is solved exactly like a catalogued optimizer:

```python
import opfunu

quartic = opfunu.get_functions_by_classname("Quartic")[0](ndim=3)

best_fitness, best_point = my_algorithm.solve(
    lambda x: float(quartic.evaluate(x)),
    cm.Bounds([(-1, 1), (-1, 1), (-1, 1)]),
    epochs=30,
    pop_size=15,
    pop_range=(1, 25),
)
```

See the [Study guide](study-guide.md) for the operator model the collection
follows.
