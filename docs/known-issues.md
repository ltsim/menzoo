# Known issues

Reproduced against `menzoo` 2026a0 with `cmenpy` 2026b2. Read this before
trusting results.

## NaN fitness

A candidate scored `NaN` is never replaced by selection, and particle swarm
variants can lock their global best onto it.

**Workaround:** return `float("inf")` instead of `NaN` when minimising.
`GeneticAlgorithm(selection="roulette")` accepts neither.

## Multiobjective runs

`cmenpy` accepts a tuple `sense` for several objectives, but the optimizers here
need a single fitness and raise `ValueError`.

## Variant-specific faults

| Optimizer | Fault |
| --- | --- |
| `ArtificialBeeColony` | raises if every candidate scores exactly `0` |
| `WeightedMeanOfVectors` | divides by zero on flat or integer-valued objectives (NumPy warns; the affected genes are left unchanged) |
| `ChaoticGreyWolfOptimizer` | every wolf and dimension gets the same coefficients |
| `DiversityEnhancedGreyWolfOptimizer` | raises if `pop_size` is below `n_groups` |
| `MultiPointMutationGeneticAlgorithm` | `n_points=1` does no crossover; an odd last cut is ignored |
| `EliteMultiPointMutationGeneticAlgorithm` | `n_points` is ignored |

Only the grey wolf, particle swarm and genetic algorithm families have had a
line-by-line review; others may have faults not listed here.
