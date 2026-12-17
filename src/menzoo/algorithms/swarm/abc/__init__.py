"""Artificial bee colony (ABC) family.

Models the foraging of a honey bee swarm: employed bees exploit the food
sources they remember, onlookers choose sources by waggle-dance quality, and
scouts abandon exhausted sources. The metaphor is division of labour among
three bee castes; the balance comes from the trial counter, which lets
exploited sources persist while stale ones are re-randomised.

Operator inventory (all vectorized):

* `employed_step`
  -- the
  $x + phi (x - partner)$ nectar-source perturbation
  (``@cm.vectorize``).
* `greedy_mask`
  -- elitist selection
  that also reports the improving rows (``@staticmethod``, used to update
  the trial counters).
* `better_mask`
  -- median-relative
  quality mask feeding the onlooker fitness transform (``@staticmethod``).
*``clip``/``uniform``/``bounds``-- inherited bound repair, seeding and
  bound expansion from [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference: Karaboga, D. (2005). An idea based on honey bee swarm for
numerical optimization. Technical Report TR06, Erciyes University."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.swarm.abc.operators import (
    ArtificialBeeColonyOperatorMixin,
)

__all__ = [
    "ArtificialBeeColony",
    "ArtificialBeeColonyOperatorMixin",
]


@cm.template
class ArtificialBeeColony(ArtificialBeeColonyOperatorMixin):
    """Artificial bee colony (ABC).

    Karaboga, D. (2005). An idea based on honey bee swarm for numerical
    optimization. Technical Report TR06, Erciyes University. Employed bees
    perturb toward a random partner, onlookers pick sites proportional to
    fitness, and scouts reinitialise food sources whose trial counter
    exceeds ``limit``.

    Attributes:
        limit: trial count after which a source is abandoned by a scout.
        sf: scale factor multiplying the uniform perturbation weight.
        trials: per-source trial counter; a scout reinitialises past ``limit``."""

    limit: cm.Argument[int, (1, 1000), 50]
    sf: cm.Argument[float, (0.1, 3.0), 1.0]

    trials: cm.Variable[np.ndarray]

    def initialize(self, ctx: Context) -> None:
        """Seed the swarm uniformly and reset the trial counters.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)
        self.trials = np.zeros(pop.size, dtype=float)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one ABC epoch: employed, onlooker, then scout phase.

        Pipeline: employed bees perturb toward a random partner and update
        the trial counters; onlookers re-sample the highest-quality sources
        proportionally to a median-relative fitness; the worst source is
        re-randomised by a scout when its trial counter passes ``limit``.

        Args:
            e: current epoch index.
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        x = cm.cast(pop.X[:n], float)
        low, high = self.bounds(bounds)

        partner_idx = rng.integers(0, n, n)
        for i in range(n):
            if partner_idx[i] == i:
                partner_idx[i] = (i + 1) % n
        phi = rng.uniform(-1.0, 1.0, (n, ndim)) * float(self.sf)
        cand = self.clip(self.employed_step(x, x[partner_idx], phi), low, high)
        improved = self.greedy_mask(ctx.buff, pop, cand, ctx.sense)

        trials = cm.cast(self.trials, float)
        if trials.shape != (n,):
            trials = np.zeros(n, dtype=float)
        trials = np.where(improved, 0.0, trials + 1.0)

        f = cm.cast(pop.F[:n], float)
        mid = np.median(f)
        better_mid = self.better_mask(f, np.full_like(f, mid), ctx.sense)
        fit = np.where(better_mid, 1.0 / (1.0 + np.abs(f)), np.abs(f))
        prob = fit / (np.sum(fit) + 1e-12)
        pick = rng.choice(n, n, p=prob / (np.sum(prob) + 1e-12))
        phi2 = rng.uniform(-1.0, 1.0, (n, ndim)) * float(self.sf)
        cand2 = self.clip(self.employed_step(x[pick], x, phi2), low, high)
        full = cm.cast(pop.X[:n], float)
        full[pick] = cand2
        improved2 = self.greedy_mask(ctx.buff, pop, full, ctx.sense)
        for p in pick:
            trials[p] = 0.0 if improved2[p] else trials[p] + 1.0 / n

        worst = int(cm.worst_index(cm.cast(pop.F[:n], float), ctx.sense))
        if trials[worst] > int(self.limit):
            fresh = rng.uniform(low, high, (1, ndim))
            solo = cm.cast(pop.X[:n], float)
            solo[worst] = fresh[0]
            self.greedy(ctx.buff, pop, self.clip(solo, low, high), ctx.sense)
            trials[worst] = 0.0
        self.trials = trials
