# Operators

The global operator vocabulary shared by every algorithm, from
`menzoo.operators`. Each operator has one implementation,
usable as a plain function or as `self.<operator>` inside any template
class.

## Operator Modules

The vocabulary is split into focused **Operator Modules** (`@cm.module`
classes, the cmenpy 2026b1 term for a reusable mixin), and
{py:obj}`OperatorMixin <menzoo.operators.OperatorMixin>` composes
all of them:

| Module | Operator | Meaning |
| --- | --- | --- |
| `RepairOps` | `bounds` | per-dimension `(low, high)` arrays |
| `RepairOps` | `clip` | project a candidate block into its box |
| `RepairOps` | `oppose` | opposition-based jump |
| `MutationOps` | `chaotic` | chaotic-map sequence |
| `MutationOps` | `levy` | Mantegna Levy-flight steps |
| `MutationOps` | `perturb` | masked Gaussian perturbation |
| `CrossoverOps` | `arith_blend` | convex blend of two parents |
| `CrossoverOps` | `binomial_xover` | binomial trial recombination |
| `CrossoverOps` | `lehmer_mean` | weighted Lehmer mean of successful parameters |
| `SelectionOps` | `greedy` | score aside and keep the winners (elitism) |
| `SelectionOps` | `keep_winners` | snapshot selection returning the improvement mask |
| `SelectionOps` | `roulette` | fitness-proportionate sampling |
| `SelectionOps` | `score` | snapshot scoring of a row block |
| `SelectionOps` | `uniform` | seed the population uniformly in the bounds |
| `ComparisonOps` | `beats` | strict sense-aware scalar comparison |
| `ComparisonOps` | `cost` | fitness in minimization form |
| `ComparisonOps` | `finite_cost` | see the API reference below |
| `ComparisonOps` | `improves` | non-strict comparison (ties count as improvement) |

Composition is plain inheritance, so `cm.prepare(model)` walks
`cls.__mro__` and compiles kernels declared at any level with the
model's own options; a name collision resolves leftmost-base-wins. A
model that needs one concern — say selection only — can mix in that
module alone instead of the whole vocabulary.

Each family adds its own Operator Module
(`<Algorithm>OperatorMixin` in the family's `operators.py`), which
inherits `OperatorMixin` and holds that algorithm's math only.

## Constants

A hyperparameter the paper fixes — not a tuning knob — is declared
with `cm.Constant` on the owning module:

```python
@cm.module
class GreyWolfOptimizerOperatorMixin(OperatorMixin):
    #: start of the linear schedule taking ``a`` from 2 down to 0.
    CONTROL_A_START: cm.Constant[float, 2.0]
```

Constants are read-only, materialized at import so they are reachable
on the module before any model includes it, inherited by every variant,
and never bound to the constructor (passing one raises `TypeError`).
Values the user should tune stay `cm.Argument`. Because a constant is a
Python descriptor, it is read in `evolve` and passed into kernels as an
argument; kernel bodies never reference one.

The global vocabulary contributes:

* `MutationOps.CHAOTIC_DEFAULT` = `'chebyshev'`
* `MutationOps.LEVY_BETA` = `1.5`

so the shared defaults have one source.

## Casting views

`pop.X` / `pop.F` are live views. Read them with the explicit
`cm.cast(value, dtype=None, layout="A")` API — an implicit
`np.asarray` of a full view is deprecated in cmenpy 2026b1:

```python
x = cm.cast(pop.X[:n], float)  # solutions of the active rows
f = cm.cast(pop.F[:n], float)  # their fitness column
```

Kernels already return ndarrays, so their results are used unwrapped:
`self.clip(new_x, low, high)`, not `np.asarray(self.clip(...))`.

Algorithm-specific operators live with their algorithm (see the [study
guide](study-guide.md) and the per-taxonomy API pages).

```{eval-rst}
.. automodule:: menzoo.operators
   :members:

```
