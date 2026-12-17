"""Equilibrium optimizer (EO) family.

**Model.** A population of particles (concentrations) moves toward an
equilibrium state built from the four best particles found plus their
mean (the equilibrium pool).

**Metaphor.** Dynamic mass balance: each particle is a control volume
whose concentration relaxes toward equilibrium through a generation
rate and a turnover term.

**Balance.** The decay $t = (1 - (e+1)/epochs) ** ((e+1)/epochs)$
starts near-exploratory and sharpens; ``gcp`` turns the generation-rate
term on or off at random, and the exponential term ``F`` weights how
strongly a particle is drawn to its pool member.

**Operators.** `equilibrium`
(the concentration update,``@cm.precompile(parallel=True)``),
`mutate`
  (Gaussian mutation,
``@cm.vectorize``), `candidates`
(the per-epoch sampler) and
`equilibrium_pool`
  (the pool builder),
plus the inherited globals ``self.uniform``,``self.clip``
and ``self.greedy``.

**Reference.** Faramarzi, A., Heidarinejad, M., Stephens, B., &
Mirjalili, S. (2020). Equilibrium optimizer: a novel optimization
algorithm. *Knowledge-Based Systems*, 191, 105190."""

import cmenpy as cm
from cmenpy.context import Context

from menzoo.algorithms.physics.eo.adaptiveeo import (
    AdaptiveEquilibriumOptimizer,
)
from menzoo.algorithms.physics.eo.modifiedeo import (
    ModifiedEquilibriumOptimizer,
)
from menzoo.algorithms.physics.eo.operators import (
    EquilibriumOptimizerOperatorMixin,
)

__all__ = [
    "AdaptiveEquilibriumOptimizer",
    "EquilibriumOptimizer",
    "EquilibriumOptimizerOperatorMixin",
    "ModifiedEquilibriumOptimizer",
]


@cm.template
class EquilibriumOptimizer(EquilibriumOptimizerOperatorMixin):
    """Equilibrium optimizer.

    Faramarzi, A., Heidarinejad, M., Stephens, B., & Mirjalili, S.
    (2020). Equilibrium optimizer: a novel optimization algorithm.
    *Knowledge-Based Systems*, 191, 105190."""

    def initialize(self, ctx: Context) -> None:
        """Seed the particles uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one equilibrium generation.

        In order: build the equilibrium pool from the four best rows,
        sample the candidates, then clip and greedily select.

        Args:
            e: current epoch index (drives the decay ``t``).
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n = pop.size
        t = (1.0 - (e + 1) / ctx.epochs) ** (self.DECAY_EXPONENT * (e + 1) / ctx.epochs)
        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        pool = self.equilibrium_pool(x, order)
        new_x = self.candidates(rng, x, pool, float(t))
        low, high = self.bounds(bounds)
        self.greedy(ctx.buff, pop, self.clip(new_x, low, high), ctx.sense)
