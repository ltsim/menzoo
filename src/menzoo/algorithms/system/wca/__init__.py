"""Water cycle algorithm (WCA) family.

Implements the water cycle algorithm of Eskandar et al. (2012). The
metaphor is the hydrological cycle: the best individual is the sea, the
next ``nsr`` individuals are rivers and the rest are streams. Each stream
flows toward its assigned river (or the sea), each river flows toward the
sea, and evaporation followed by raining re-initialises rivers that drift
too close to the sea. The balance leans on ``wc`` (flow intensity, the
exploitation pull) against the raining jumps (exploration).

Operator inventory (all vectorized):

* `flow`
  — the stream/river flow
  step (``@cm.vectorize``).
*``greedy``/``clip``/``bounds``/``uniform``— inherited elitist
  selection, bound repair, bound expansion and seeding from
  [`OperatorMixin`][menzoo.operators.OperatorMixin].

References:
Eskandar, H., Sadollah, A., Bahreininejad, A., & Hamdi, M. (2012). Water
cycle algorithm - a novel metaheuristic optimization method for solving
constrained engineering optimization problems. *Computers & Structures*,
110, 12-32."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.system.wca.operators import (
    WaterCycleAlgorithmOperatorMixin,
)

__all__ = [
    "WaterCycleAlgorithm",
    "WaterCycleAlgorithmOperatorMixin",
]


@cm.template
class WaterCycleAlgorithm(WaterCycleAlgorithmOperatorMixin):
    """Water cycle algorithm (WCA).

    Eskandar, H., Sadollah, A., Bahreininejad, A., & Hamdi, M. (2012).
    Water cycle algorithm - a novel metaheuristic optimization method for
    solving constrained engineering optimization problems. *Computers &
    Structures*, 110, 12-32.

    Streams flow toward their assigned river or the sea, rivers flow
    toward the sea, and evaporation rains new streams when a river
    approaches the sea.

    Attributes:
        nsr: number of rivers (the sea is added on top).
        wc: flow intensity ``C``.
        dmax: evaporation distance threshold.
        ecc: evaporation threshold, decaying each epoch from ``dmax``.
        assign: guide index per drop (``0`` the sea, ``k`` river ``k``)."""

    nsr: cm.Argument[int, (2, 10), 4]
    wc: cm.Argument[float, (1.0, 3.0), 2.0]
    dmax: cm.Argument[float, (0.0, 1.0), 1e-6]

    ecc: cm.Variable[float]
    assign: cm.Variable[np.ndarray]

    def initialize(self, ctx: Context) -> None:
        """Seed the drops and reset the evaporation threshold and rivers.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)
        self.ecc = float(self.dmax)
        self.assign = np.zeros(pop.size, dtype=np.int64)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one water-cycle epoch: flow, then evaporate and rain.

        Pipeline: assign every stream to a river (or the sea), flow all
        drops toward their guide and greedily accept the winners, then
        evaporate rivers that are too close to the sea (or, with
        probability ``RAIN_PROBABILITY``, any river) and replace them with
        random points, shrinking the evaporation threshold.

        Args:
            e: current epoch index (drives the ``ecc`` decay).
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        nsr = int(min(max(int(self.nsr), 2), n - 1))
        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        sea = x[order[0]]
        rivers = x[order[1:nsr]]

        members = cm.cast(self.assign)
        if members.shape != (n,):
            members = np.zeros(n, dtype=np.int64)
        stream_of = -np.ones(n, dtype=np.int64)
        stream_of[order[nsr:]] = members[order[nsr:]] % nsr
        stream_of[order[0]] = 0
        stream_of[order[1:nsr]] = np.arange(1, nsr)
        self.assign = stream_of

        guides = np.empty_like(x)
        guides[order[0]] = sea
        for k in range(1, nsr):
            guides[order[k]] = sea
        for idx in order[nsr:]:
            g = int(stream_of[idx])
            guides[idx] = sea if g == 0 else rivers[g - 1]

        low, high = self.bounds(bounds)
        rand = rng.random(n)
        new_x = self.flow(
            x,
            guides,
            np.broadcast_to(rand[:, None], (n, ndim)),
            float(self.wc),
        )
        self.greedy(ctx.buff, pop, self.clip(new_x, low, high), ctx.sense)

        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        sea = x[order[0]]
        rained = []
        for k in range(1, nsr):
            dist = float(np.sqrt(np.sum((sea - x[order[k]]) ** 2)))
            if dist < float(self.ecc) or rng.random() < self.RAIN_PROBABILITY:
                rained.append(int(order[k]))
        if rained:
            # rain replaces the river whether or not the new point is better
            pop.compute[np.array(rained)] << rng.uniform(low, high, (len(rained), ndim))

        self.ecc = float(self.ecc) - float(self.ecc) / float(ctx.epochs)
