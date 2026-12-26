# Known issues

Reproduced against `menzoo` 2026a2 with `cmenpy` 2026b2. Read this before
trusting results.

## Non-finite fitness

Selection that only replaces an agent with a better one never replaces an agent
scored `NaN`, so it stays in the population as dead weight. Differential
evolution and particle swarm runs show this.

**Workaround:** return `float("inf")` instead of `NaN` when minimising, except
with the optimizers below that fail on `inf`.

| Optimizer | Fault |
| --- | --- |
| `MultiVerseOptimizer`, `DevelopedMultiVerseOptimizer` | raise `ValueError` if part of the domain returns `NaN` or `inf` |
| `SuccessHistoryAdaptiveDifferentialEvolution`, `LinearPopulationReductionSuccessHistoryAdaptiveDifferentialEvolution` | never return if part of the domain returns `inf` |

The shared `clip` operator turns a `NaN` position into the centre of the box
without a warning.

## Multiobjective runs

`cmenpy` accepts a tuple `sense` for several objectives, but the optimizers here
need a single fitness and raise `ValueError`.

## Variant-specific faults

| Optimizer | Fault |
| --- | --- |
| `WeightedMeanOfVectors` | divides by zero on flat or integer-valued objectives (NumPy warns; the affected genes are left unchanged) |

## Fidelity to the published methods

Passing tests do not show that an optimizer matches its paper. An internal
review compared most of them with a third-party reference implementation
rather than the original publication, and found differences that have not been
corrected. Check an optimizer against its source before citing results as that
method's.
