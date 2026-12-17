"""Evolutionary programming (EP) family.

Evolutionary programming drops recombination entirely: every parent spawns
one mutated child with self-adaptive strategy parameters (the per-gene
``sigma`` vector mutates alongside the solution), and the survivors of the
merged parent-plus-child pool are chosen by stochastic tournaments. The
Levy variant replaces the Gaussian mutation with heavy-tailed Levy steps,
so most children stay close while a few make long jumps.

Balance
    Exploration comes from the self-adapting ``sigma`` (which shrinks over
    the run) and, in the Levy variant, from the heavy-tailed steps;
    exploitation comes from tournament selection, which repeatedly favours
    the fitter of two random individuals and keeps the top half.

Operator inventory (all vectorized):

* `mutate`
  — self-adaptive
  Gaussian mutation (``@cm.vectorize``).
* `tournament_winners`
  — the
  stochastic-tournament tally and truncation (``@staticmethod``, needs
``ctx.rng``).
* `offspring`
  — one breeding
  epoch, mutating parents and adapting ``sigma`` (``@staticmethod``, needs
``ctx.rng``).
*``levy``/``clip``/``bounds``/``uniform``— inherited Levy steps,
  bound repair, bound expansion and seeding from
  [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference
    Fogel, L. J., Owens, A. J., & Walsh, M. J. (1966). *Artificial
    Intelligence through Simulated Evolution*. Wiley; Lee, C.-Y., & Yao, X.
    (2004). Evolutionary programming using mutations based on the Levy
    probability distribution. *IEEE Transactions on Evolutionary
    Computation*, 8(1), 1-13."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.evolutionary.ep.levyep import (
    LevyFlightEvolutionaryProgramming,
)
from menzoo.algorithms.evolutionary.ep.operators import (
    EvolutionaryProgrammingOperatorMixin,
)

__all__ = [
    "EvolutionaryProgramming",
    "EvolutionaryProgrammingOperatorMixin",
    "LevyFlightEvolutionaryProgramming",
]


@cm.template
class EvolutionaryProgramming(EvolutionaryProgrammingOperatorMixin):
    """Evolutionary programming with self-adaptive Gaussian mutation.

        Fogel, L. J., Owens, A. J., & Walsh, M. J. (1966). *Artificial
        Intelligence through Simulated Evolution*. Wiley.

        The reference variant: each parent spawns one child via
        $x + sigma * N(0, 1)$, the strategy vector mutates log-normally, and
        survivors emerge from stochastic tournaments with
    ``bout_size * pop`` bouts each.

        Attributes:
            bout_size: tournament bouts as a fraction of the population.
            sigma: per-gene mutation step sizes, adapted with the survivors."""

    bout_size: cm.Argument[float, (0.0, 1.0), 0.05]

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
        """Run one EP generation.

        Pipeline in order: mutate parents and adapt ``sigma``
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
        kids, kid_sig = self.offspring(rng, x, sig, ndim, False, 1.5)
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
