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
        self.trials = np.zeros(pop.size, dtype=int)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one canonical ABC epoch: employed, onlooker, then scout phase.

        Pipeline: employed bees perturb one random dimension toward a random
        companion ``k != i`` and update trial counters; onlookers sequentially
        select food sources proportionally to canonical fitness, perturb one
        random dimension, evaluate a single row, and greedily update source
        and counter; the source with the highest trial count is abandoned and
        re-randomised unconditionally when it exceeds ``limit``.

        Args:
            e: current epoch index.
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        low, high = self.bounds(bounds)

        trials = cm.cast(self.trials, int).copy()
        if trials.shape != (n,):
            trials = np.zeros(n, dtype=int)

        # Employed bee phase: perturb one random dimension per food source.
        x = cm.cast(pop.X[:n], float).copy()
        idx = np.arange(n)
        if n > 1:
            k_idx = rng.integers(0, n - 1, n)
            k_idx = np.where(k_idx >= idx, k_idx + 1, k_idx)
        else:
            k_idx = np.zeros(n, dtype=int)
        j_idx = rng.integers(0, ndim, n)
        phi = rng.uniform(-1.0, 1.0, n) * float(self.sf)
        cand = x.copy()
        step = self.employed_step(x[idx, j_idx], x[k_idx, j_idx], phi)
        cand[idx, j_idx] = np.clip(step, low[j_idx], high[j_idx])
        improved = self.greedy_mask(ctx.buff, pop, cand, ctx.sense)
        trials = np.where(improved, 0, trials + 1)

        # Onlooker bee phase: canonical fitness and sequential selection.
        f = cm.cast(pop.F[:n], float)
        c = self.cost(f, ctx.sense)
        fit = np.where(c >= 0.0, 1.0 / (1.0 + c), 1.0 + np.abs(c))
        fit_sum = float(np.sum(fit))
        if not np.isfinite(fit_sum) or fit_sum <= 0.0:
            weights = np.full(n, 1.0 / n, dtype=float)
        else:
            weights = fit / fit_sum

        s_pop = cm.PopulationSwarm(ctx.buff.snapshot)
        for _ in range(n):
            i = self.roulette(rng, weights)
            k = int(rng.integers(0, n - 1)) if n > 1 else 0
            if n > 1 and k >= i:
                k += 1
            j = int(rng.integers(0, ndim))
            phi_i = float(rng.uniform(-1.0, 1.0)) * float(self.sf)
            row = cm.cast(pop.X[i], float).copy()
            xk_j = float(cm.cast(pop.X[k], float)[j])
            val = row[j] + phi_i * (row[j] - xk_j)
            row[j] = float(np.clip(val, low[j], high[j]))
            s_pop.compute[np.array([0])] << row[None, :]
            f_cand = float(s_pop.F[0])
            if self.beats(f_cand, float(pop.F[i]), ctx.sense):
                pop.assign[np.array([i])] << s_pop.access[np.array([0])]  # ty: ignore[invalid-argument-type]
                trials[i] = 0
                c_i = float(self.cost(np.asarray(f_cand, dtype=float), ctx.sense))
                fit[i] = 1.0 / (1.0 + c_i) if c_i >= 0.0 else 1.0 + abs(c_i)
                fit_sum = float(np.sum(fit))
                if not np.isfinite(fit_sum) or fit_sum <= 0.0:
                    weights = np.full(n, 1.0 / n, dtype=float)
                else:
                    weights = fit / fit_sum
            else:
                trials[i] += 1

        # Scout bee phase: abandon the source with highest trial count.
        max_idx = int(np.argmax(trials))
        if int(trials[max_idx]) > int(self.limit):
            fresh = rng.uniform(low, high, (1, ndim))
            pop.compute[np.array([max_idx])] << fresh
            trials[max_idx] = 0

        self.trials = trials
