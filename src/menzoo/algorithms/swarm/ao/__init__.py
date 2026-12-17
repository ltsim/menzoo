"""Aquila optimizer (AO) family.

Models the four hunting strategies of the Aquila eagle: high soar with a
vertical stoop, contour flight with a short glide, low flight with a slow
descent, and walking-and-grabbing prey. The implementation collapses these
into a Levy-flight exploration blend early in the run and a best-guided
exploitation step late, switching at the half-way point. The metaphor is the
eagle's soaring-and-diving pursuit; the balance is the early/vs late switch
plus the ``alpha``/``delta`` coefficients.

Operator inventory (all vectorized):

* `ao_blend`
  -- early exploration blend
  of best, mean and Levy steps (``@cm.vectorize``).
* `ao_exploit`
  -- late exploitation step
  toward the best (``@cm.vectorize``).
*``greedy``/``clip``/``levy``/``uniform``/``bounds``-- inherited
  elitist selection, bound repair, Levy steps, seeding and bound expansion
  from [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference: Abualigah, L., et al. (2021). Aquila optimizer: a novel
meta-heuristic optimization algorithm. *Computers & Industrial Engineering*,
157, 107250."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.swarm.ao.aao import AdaptiveAquilaOptimizer
from menzoo.algorithms.swarm.ao.operators import AquilaOptimizerOperatorMixin

__all__ = [
    "AdaptiveAquilaOptimizer",
    "AquilaOptimizer",
    "AquilaOptimizerOperatorMixin",
]


@cm.template
class AquilaOptimizer(AquilaOptimizerOperatorMixin):
    """Aquila optimizer (AO).

    Abualigah, L., et al. (2021). Aquila optimizer: a novel meta-heuristic
    optimization algorithm. *Computers & Industrial Engineering*, 157,
    107250. Four hunting phases collapse here into Levy exploration early
    and best-guided exploitation late."""

    def initialize(self, ctx: Context) -> None:
        """Seed the eagles uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one Aquila epoch: early blend or late dive.

        Pipeline: draw one Levy block, then either blend best/mean with the
        decaying exploration coefficient (first half of the run) or dive
        toward the best with a random perturbation (second half), and
        greedily keep the winners.

        Args:
            e: current epoch index (selects the phase).
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        t = e / ctx.epochs
        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        best = cm.cast(x[order[0]], float)
        mean = np.mean(x, axis=0)
        low, high = self.bounds(bounds)
        levy = self.levy(rng, (n, ndim))
        if t < self.PHASE_BOUNDARY:
            coef = (1.0 - t) * rng.random(
                n
            ) * self.STEP_RATE * self.SMALL_STEP_SCALE + self.STEP_RATE
            cand = self.ao_blend(best[None, :], mean[None, :], coef[:, None], levy)
        else:
            coef = rng.random(n) * self.STEP_RATE * self.WIDE_STEP_SCALE
            rand_step = (
                rng.uniform(-1.0, 1.0, (n, ndim)) * self.STEP_RATE * (high - low)
            )
            cand = self.ao_exploit(x, best[None, :], coef[:, None], rand_step)
        self.greedy(ctx.buff, pop, self.clip(cand, low, high), ctx.sense)
