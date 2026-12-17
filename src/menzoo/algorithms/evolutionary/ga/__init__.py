"""Genetic algorithm (GA) family.

A continuous genetic algorithm keeps a population of real-valued
chromosomes. Parents are chosen by tournament, roulette or uniform random
selection; offspring come from uniform, one-point, multi-point or
arithmetic crossover plus masked Gaussian mutation; and children replace
their parents greedily per index, so the best fitness never degrades. The
single- and multi-point variants pin the crossover scheme, while the elite
variants always reserve the top ``elite_best`` fraction of slots for the
current elite and let children compete only for the rest.

Balance
    Exploration comes from the selection pressure and the crossover and
    mutation kicks; exploitation comes from the per-index greedy
    replacement (and, in the elite variants, from freezing the best
    fraction so it can never be lost).

Operator inventory (all vectorized):

* `select_parents`
  — tournament,
  roulette or random parent selection (``@staticmethod``, needs
``ctx.rng``).
* `crossover_rows`
  — the configured
  crossover applied row-wise (``@staticmethod``).
* `children`
  — one breeding pass
  (``@staticmethod``).
*``arith_blend``/``perturb``— inherited arithmetic crossover and
  masked Gaussian mutation kernels.
*``clip``/``bounds``/``greedy``— inherited bound repair, bound
  expansion and elitist selection from
  [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference
    Holland, J. H. (1992). *Adaptation in Natural and Artificial Systems*.
    MIT Press."""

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
    """Continuous genetic algorithm with generational replacement.

    Holland, J. H. (1992). *Adaptation in Natural and Artificial Systems*.
    MIT Press.

    The reference variant. Parents are chosen by ``selection``
    (tournament/roulette/random), offspring come from ``crossover``
    (uniform/one_point/multi_points/arithmetic) plus Gaussian mutation, and
    children replace their parents greedily per index (elitist).

    Attributes:
        pc: row crossover probability.
        pm: per-gene mutation probability.
        selection: parent-selection scheme (``tournament`` default).
        k_way: tournament size as a fraction of the population.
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

        Pipeline in order: select parents, cross the chosen rows, mutate
        the chosen genes (`children`
          );
        clip into the bounds; keep the greedy winners.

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
        self.greedy(ctx.buff, pop, self.clip(kids, low, high), ctx.sense)
