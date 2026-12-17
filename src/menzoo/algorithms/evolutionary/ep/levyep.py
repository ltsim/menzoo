"""LevyFlightEvolutionaryProgramming"""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.evolutionary.ep.operators import (
    EvolutionaryProgrammingOperatorMixin,
)

__all__ = ["LevyFlightEvolutionaryProgramming"]


@cm.template
class LevyFlightEvolutionaryProgramming(EvolutionaryProgrammingOperatorMixin):
    """Levy-flight evolutionary programming.

    Lee, C.-Y., & Yao, X. (2004). Evolutionary programming using mutations
    based on the Levy probability distribution. *IEEE Transactions on
    Evolutionary Computation*, 8(1), 1-13.

    As `EvolutionaryProgramming` but offspring take Levy steps
    instead of Gaussian ones; the strategy parameters are not re-adapted
    and selection stays tournament-based.

    Attributes:
        bout_size: tournament bouts as a fraction of the population.
        levy_beta: Levy stability exponent.
        sigma: per-gene mutation step sizes, carried with the survivors."""

    bout_size: cm.Argument[float, (0.0, 1.0), 0.05]
    levy_beta: cm.Argument[float, (0.0, 2.0), 1.5]

    sigma: cm.Variable[np.ndarray]

    def initialize(self, ctx: Context) -> None:
        """Seed the parents and their strategy parameters.

        Parents are uniform inside the bounds; each ``sigma`` gene is
        uniform in $[0, 0.05 * span]$.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)
        low, high = self.bounds(ctx.bounds)
        self.sigma = ctx.rng.uniform(
            0.0, self.SIGMA_INIT_SPAN * (high - low), (pop.size, ctx.bounds.ndim)
        )

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one Levy-flight EP generation.

        Pipeline in order: mutate parents with Levy steps
        (`offspring`
          ); clip the
        children; score them in a snapshot buffer; merge parents and
        children; keep the tournament winners.

        Args:
            e: current epoch index.
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        x = cm.cast(pop.X[:n], float)
        f = cm.cast(pop.F[:n], float)
        sig = cm.cast(self.sigma, float)
        if sig.shape != (n, ndim):
            low, high = self.bounds(bounds)
            sig = rng.uniform(0.0, self.SIGMA_INIT_SPAN * (high - low), (n, ndim))
        low, high = self.bounds(bounds)
        kids, kid_sig = self.offspring(rng, x, sig, ndim, True, float(self.levy_beta))
        kids = self.clip(kids, low, high)
        n_pop = cm.PopulationSwarm(ctx.buff.snapshot)
        n_pop.compute << kids
        kid_f = cm.cast(n_pop.F, float)
        all_x = np.vstack([x, kids])
        all_f = np.concatenate([f, kid_f])
        all_s = np.vstack([sig, kid_sig])
        keep = self.tournament_winners(
            rng, all_f, ctx.sense, max(1, int(float(self.bout_size) * n)), n
        )
        self.sigma = all_s[keep]
        pop.compute << all_x[keep]
