"""Genetic algorithm (GA) family.

A continuous (real-coded) genetic algorithm keeps a population of real-valued
chromosomes. Parents are chosen by tournament, roulette or random selection;
offspring come from uniform, one-point, multi-point or arithmetic crossover
plus masked Gaussian mutation; and the new generation replaces the parents
(canonical generational replacement). The single- and multi-point variants pin
the crossover scheme, while the elite variants preserve the top ``elite_best``
fraction of the current population without re-evaluating it and replace the
remaining slots unconditionally with the new offspring.

Balance
    Exploration comes from the selection pressure and the crossover and
    mutation operators; exploitation comes from selection pressure (and, in
    the elite variants, from preserving the best fraction so it can never be
    lost).

Operator inventory:

* `select_parents` — tournament, roulette or random parent selection
  (``@staticmethod``, needs ``ctx.rng``).
* `crossover_rows` — the configured crossover yielding two complementary
  children per parent pair.
* `children` — one breeding pass.
* ``arith_blend`` / ``perturb`` — inherited arithmetic crossover and masked
  Gaussian mutation kernels.
* ``clip`` / ``bounds`` / ``greedy`` — inherited bound repair, bound expansion
  and elitist selection from [`OperatorMixin`][menzoo.operators.OperatorMixin].

References
----------
    Holland, J. H. (1975). *Adaptation in Natural and Artificial Systems*.
    University of Michigan Press.
    Goldberg, D. E. (1989). *Genetic Algorithms in Search, Optimization, and
    Machine Learning*. Addison-Wesley.
    De Jong, K. A. (1975). *An Analysis of the Behavior of a Class of Genetic
    Adaptive Systems*. PhD thesis, University of Michigan.
    Michalewicz, Z. (1996). *Genetic Algorithms + Data Structures = Evolution
    Programs*. Springer."""

import cmenpy as cm
from cmenpy.context import Context

from menzoo.algorithms.evolutionary.ga.elitemultiga import (
    EliteMultiPointMutationGeneticAlgorithm,
)
from menzoo.algorithms.evolutionary.ga.elitesinglega import (
    EliteSinglePointMutationGeneticAlgorithm,
)
from menzoo.algorithms.evolutionary.ga.multiga import (
    MultiPointMutationGeneticAlgorithm,
)
from menzoo.algorithms.evolutionary.ga.operators import (
    CROSSOVER_DEFAULT,
    SELECTION_DEFAULT,
    GeneticAlgorithmOperatorMixin,
)
from menzoo.algorithms.evolutionary.ga.singlega import (
    SinglePointMutationGeneticAlgorithm,
)

__all__ = [
    "EliteMultiPointMutationGeneticAlgorithm",
    "EliteSinglePointMutationGeneticAlgorithm",
    "GeneticAlgorithm",
    "GeneticAlgorithmOperatorMixin",
    "MultiPointMutationGeneticAlgorithm",
    "SinglePointMutationGeneticAlgorithm",
]


@cm.template
class GeneticAlgorithm(GeneticAlgorithmOperatorMixin):
    """Continuous genetic algorithm with canonical generational replacement.

    Holland, J. H. (1975); Goldberg, D. E. (1989); Michalewicz, Z. (1996).

    The reference variant. Parents are chosen by ``selection``
    (tournament/roulette/random), offspring come from ``crossover``
    (uniform/one_point/multi_points/arithmetic) plus Gaussian mutation, and
    the clipped offspring replace the previous generation.

    Attributes:
        pc: pair crossover probability.
        pm: per-gene mutation probability.
        selection: parent-selection scheme (``tournament`` default).
        k_way: tournament size (integer ``>= 1``, or fraction of the
            population when ``< 1``).
        crossover: crossover scheme (``uniform`` default)."""

    pc: cm.Argument[float, (0.0, 1.0), 0.95]
    pm: cm.Argument[float, (0.0, 1.0), 0.025]
    selection: cm.Argument[str, SELECTION_DEFAULT]
    k_way: cm.Argument[float, (0.0, 1.0), 0.2]
    crossover: cm.Argument[str, CROSSOVER_DEFAULT]

    def initialize(self, ctx: Context) -> None:
        """Seed the population uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one genetic generation.

        Pipeline in order: select parents, cross the chosen pairs, mutate
        the chosen genes (`children`); clip into the bounds; replace the
        population generationally.

        Args:
            e: current epoch index.
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        x = cm.cast(pop.X[:n], float)
        f = cm.cast(pop.F[:n], float)
        low, high = self.bounds(bounds)
        kids = self.children(
            rng,
            x,
            f,
            ctx.sense,
            ndim,
            high - low,
            float(self.pc),
            float(self.pm),
            str(self.selection),
            float(self.k_way),
            str(self.crossover),
            n,
        )
        pop.compute << self.clip(kids, low, high)
