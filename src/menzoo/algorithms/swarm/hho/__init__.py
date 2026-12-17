"""Harris hawks optimization (HHO) family.

Implements the Harris hawks optimizer of Heidari et al. (2019). A flock
of hawks chases a rabbit (the best solution). The *escaping energy*
$E = 2 E0 (1 - t)$ with $E0 ~ U(-1, 1)$ oscillates around zero and
selects between exploration (``|E| >= 1``) and four exploitation
strategies: soft besiege, hard besiege, soft besiege with rapid dives and
hard besiege with rapid dives. The random ``q`` picks perching versus
random-position exploration, and the per-hawk ``kind`` draw selects the
dive flavour.

Model: population-based predator with only the shared best as memory.

Metaphor: Harris hawks surround and exhaust a rabbit cooperatively, then
pounce; the energy of the prey controls how aggressively they close in.

Balance: exploration happens when ``|E| >= 1``(perching and random
perches); exploitation happens through the four besiege strategies as
``|E|`` falls, with the Levy dive term adding occasional long jumps.

Operator inventory:

* `besiege`
  — exploration
  perches plus the four besiege strategies
  (``@cm.precompile(parallel=True)``; rows are independent but the
  per-hawk energy/kind/q branches make it a branching kernel).
*``uniform``/``clip``/``greedy``/``levy``— inherited seeding,
  bound repair, elitist selection and Mantegna Levy steps from
  [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference: Heidari, A. A., Mirjalili, S., Faris, H., Aljarah, I.,
Mafarja, M., & Chen, H. (2019). Harris hawks optimization: Algorithm and
applications. *Future Generation Computer Systems*, 97, 849-872."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.swarm.hho.operators import (
    HarrisHawksOptimizationOperatorMixin,
)

__all__ = [
    "HarrisHawksOptimization",
    "HarrisHawksOptimizationOperatorMixin",
]


@cm.template
class HarrisHawksOptimization(HarrisHawksOptimizationOperatorMixin):
    """Harris hawks optimization.

    Heidari, A. A., et al. (2019). Harris hawks optimization: Algorithm
    and applications. *Future Generation Computer Systems*, 97, 849-872.

    The reference variant: the escaping energy $E = 2 E0 (1 - t)$ drives
    `besiege`
      , and the Levy
    dive term uses the ``levy_beta`` stability exponent.

    Attributes:
        levy_beta: Mantegna Levy stability exponent."""

    levy_beta: cm.Argument[float, (0.5, 2.0), 1.5]

    def initialize(self, ctx: Context) -> None:
        """Seed the flock uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one Harris hawks generation.

        Pipeline: sample the escaping energy, draw the Levy dives and the
        per-hawk ``q``/``kind``/``jump`` draws, apply
        `besiege`
          , clip and
        keep the elitist winners.

        Args:
            e: current epoch index (drives the energy decay).
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n = pop.size
        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        best = np.asarray(x[order[0]], dtype=float)
        mean = np.mean(x, axis=0)
        e0 = self.ENERGY_SCALE * rng.random(n) - 1.0
        energy = e0 * self.ENERGY_SCALE * (1.0 - e / ctx.epochs)
        levy = self.levy(rng, (n, bounds.ndim), float(self.levy_beta))
        low, high = self.bounds(bounds)
        new_x = self.besiege(
            x,
            best,
            mean,
            energy,
            rng.random(n),
            rng.random(n),
            self.ENERGY_SCALE * (1.0 - rng.random(n)),
            np.asarray(levy),
        )
        self.greedy(ctx.buff, pop, self.clip(new_x, low, high), ctx.sense)
