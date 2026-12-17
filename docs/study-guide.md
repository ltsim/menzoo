# Study guide

Every algorithm in the collection is a `cmenpy` *template model* whose math is split into named, individually documented **operators**.

## The three kernel kinds

`cmenpy` compiles operators with numba (when it is installed) through three
decorators (`menzoo` re-exports nothing of its own here — they are
the library's). Choosing the right one is a matter of *shape*:

| Kind | Decorator | Shape | Example |
| --- | --- | --- | --- |
| Elementwise | `@cm.vectorize` | scalar → scalar, broadcasts | `WhaleOptimization` spiral term, `Firefly` attraction, chaotic maps |
| Row reduction | `@cm.reduce` | one core axis (`'n'`), last param is `out` | bound repair (`clip`), opposition (`oppose`), row-wise reflection |
| Cross-row | `@cm.precompile` | whole matrix, often `parallel=True` + `cm.prange` | GWO `hunt`, PSO `phasor`, archive updates |
| Plain helper | `@staticmethod` | orchestration | `greedy`, `coefficients`, `roulette` (need `ctx.rng`) |

RNG sampling always stays in Python (`ctx.rng` cannot enter a numba kernel);
kernels implement the deterministic math only. Every operator docstring says
which kind it is and why.

## The shared operator vocabulary

`menzoo.operators` holds the operators reused across families.
They are grouped into focused **Operator Modules** (`@cm.module` classes),
and {py:obj}`OperatorMixin <menzoo.operators.OperatorMixin>` composes all
of them, so every operator is importable directly *and* available on any
template class as `self.<operator>`:

| Module | Operators |
| --- | --- |
| `RepairOps` | `clip`, `oppose`, `bounds` |
| `MutationOps` | `levy`, `chaotic`, `perturb` |
| `CrossoverOps` | `binomial_xover`, `arith_blend`, `lehmer_mean` |
| `SelectionOps` | `uniform`, `greedy`, `roulette`, `score`, `keep_winners` |
| `ComparisonOps` | `beats`, `improves`, `cost` |

The most common entry points and their kernel kinds (see [Operators](operators.md) for the full list):

| Operator | Meaning | Kind |
| --- | --- | --- |
| `clip` | project a candidate block into its box | `@cm.reduce` |
| `oppose` | opposition-based jump `low + high - x` | `@cm.reduce` |
| `greedy` | score aside, keep the winners (elitism) | `@staticmethod` |
| `uniform` | seed the population uniformly in the bounds | `@staticmethod` |
| `bounds` | per-dimension `(low, high)` arrays | `@staticmethod` |
| `levy`, `chaotic`, `roulette`, `score`, `beats`, `cost` | Levy steps, chaotic maps, weighted sampling, snapshot scoring, scalar comparison, sense-neutral fitness | mixed |
| `improves`, `perturb`, `binomial_xover`, `arith_blend`, `lehmer_mean`, `keep_winners` | shared verbatim across several families | kernel / helper |

Because each module is a separate Operator Module, a model can also mix in
just one concern instead of the whole vocabulary; collisions resolve through
the normal MRO, leftmost base winning.

Algorithm-specific operators live with their algorithm, on that family's
`<Algorithm>OperatorMixin`, so one file reads top to bottom: *operators,
then the classes that use them*.

## Fixed hyperparameters: `cm.Constant`

A parameter the paper fixes — not a tuning knob — is declared as a
`cm.Constant` on the family Operator Module, never as a bare literal in
`evolve`:

```python
@cm.module
class GreyWolfOptimizerOperatorMixin(OperatorMixin):
    #: start of the linear schedule taking ``a`` from 2 down to 0.
    CONTROL_A_START: cm.Constant[float, 2.0]
```

Constants are read-only, reachable on the module before any model includes
it (`GreyWolfOptimizerOperatorMixin.CONTROL_A_START`), inherited by every
variant through normal inheritance, and rejected by the model constructor
(passing one raises `TypeError`). Values that a user *should* tune stay
`cm.Argument`. A constant is a Python-level descriptor, so it is read in
`evolve` and passed into kernels as an argument — kernel bodies never
reference one.

## Casting population views

`pop.X` / `pop.F` are live views; reading them goes through the explicit
`cm.cast` API (`np.asarray` on a full view is deprecated):

```python
x = cm.cast(pop.X[:n], float)  # solutions of the active rows
f = cm.cast(pop.F[:n], float)  # their fitness column
```

Kernels return ndarrays themselves, so a kernel result needs no wrapper:
`self.greedy(ctx.buff, pop, self.clip(new_x, low, high), ctx.sense)`.

## The epoch structure

Every class implements the same two hooks:

* `initialize(ctx)` — run once: seed the population and set up state
  (`self.v`, `self.pbest`, archives, chaotic states).
* `evolve(e, ctx)` — run once per epoch: sample coefficients, call the
  operators, then select with `self.greedy(...)` using `ctx.sense`.

Selection is sense-aware (`"min"`/`"max"`). With `self.greedy(...)` a row is
replaced only by a better one, so the population best never degrades.
Optimizers that move particles freely (like PSO) keep their own best to steer
the swarm. `solve()` returns the best solution scored during the run.

Formulas that do arithmetic on fitness values (ratios, exponentials, roulette
weights) must go through `self.cost(f, ctx.sense)`, so that maximizing `f`
behaves exactly like minimizing `-f`.

## Worked example — `GreyWolfOptimizer`

`menzoo.algorithms.swarm.gwo` is the reference
file. Its mixin is an Operator Module: it pins the paper's fixed
coefficients as constants and declares three cross-row kernels and two
elementwise maps:

```python
@cm.module
class GreyWolfOptimizerOperatorMixin(OperatorMixin):
    #: start of the linear schedule taking ``a`` from 2 down to 0.
    CONTROL_A_START: cm.Constant[float, 2.0]
    #: coefficient multiplier, ``A = a(2r - 1)`` and ``C = 2r``.
    COEFFICIENT_SCALE: cm.Constant[float, 2.0]
    #: offset subtracted inside the ``A`` coefficient, ``2r - 1``.
    COEFFICIENT_CENTER: cm.Constant[float, 1.0]

    @cm.precompile(parallel=True)
    def hunt(x, leaders, a_mat, c_mat) -> FloatMatrix:
        """D = |C·L - X|; X' = mean_k( L_k - A_k·D )."""  # Eq. (3.5)-(3.7)

    @cm.precompile
    def weighted(x, leaders, a_mat, c_mat, weights) -> FloatMatrix: ...

    @cm.precompile
    def grouped(x, alpha, beta, guides, a_mat, c_mat) -> FloatMatrix: ...

    @cm.vectorize
    def scale(r, a) -> float:  # A = a(2r - 1); the 2.0 and 1.0 are the constants
        return float(a * (2.0 * r - 1.0))

    @cm.vectorize
    def sweep(r) -> float:  # C = 2r
        return float(2.0 * r)
```

and `GreyWolfOptimizer.evolve` reads as the algorithm's pseudocode, with the
fixed schedule named instead of hard-coded:

```python
def evolve(self, e, ctx):
    pop = cm.PopulationSwarm(ctx.buff)
    n = pop.size
    x = cm.cast(pop.X[:n], float)
    order = cm.cast(pop.sort[:n])
    leaders = x[order[:3]]  # alpha, beta, delta
    a = self.CONTROL_A_START - self.CONTROL_A_START * e / ctx.epochs
    a_mat, c_mat = self.coefficients(ctx.rng, n, 3, ctx.bounds.ndim, a)
    low, high = self.bounds(ctx.bounds)
    new_x = self.hunt(x, leaders, a_mat, c_mat)  # cross-row kernel
    self.greedy(ctx.buff, pop, self.clip(new_x, low, high), ctx.sense)
```

`RandomWalkGreyWolfOptimizer` subclasses the same mixin and only changes the
candidate perturbation, so the difference between variants is visible as a
small diff rather than a re-implementation.

## Reading a family

For any algorithm, in order: the **module docstring** (model, metaphor, and
where it sits on the exploration/exploitation spectrum), the **operator
mixins** (the math, each with its formula, paper equation, shapes and kernel
kind), then the **classes** (full name, citation, and what each variant
changes). `help(mz.get_optimizer("ParticleSwarmOptimization").model_class)` and the
[API reference](api/index.md) render the same text.
