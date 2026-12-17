"""Emperor Penguin Colony (EPC) family.

Implements the developed emperor-penguin optimizer of Dhiman & Kumar
(2018). The penguin metaphor: every penguin spirals toward warmer (better)
companions, with an attractiveness set by the heat radiation each penguin
emits. Heat decays over the run by ``heat_damping_factor`` and the
attractiveness saturates at one, so the colony converges; a mutation
relocates a random penguin with probability ``mutation_factor`` to keep
exploration alive.

Operator inventory (all vectorized):

* `epc_spiral`
  — the
  logarithmic-spiral movement toward a companion
  (``@cm.precompile``, parallel).
* `epc_attract`
  — heat-radiation
  attractiveness (``@cm.vectorize``).
*``beats``/``clip``/``bounds``/``uniform``— inherited
  sense-aware comparison, bound repair, box expansion and seeding from
  [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference: Dhiman, G., & Kumar, V. (2018). Emperor penguin optimizer: a
bio-inspired algorithm for engineering problems. *Knowledge-Based
Systems*, 159, 20-50."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.swarm.epc.operators import (
    EmperorPenguinsColonyOperatorMixin,
)

__all__ = [
    "EmperorPenguinsColony",
    "EmperorPenguinsColonyOperatorMixin",
]


@cm.template
class EmperorPenguinsColony(EmperorPenguinsColonyOperatorMixin):
    """Emperor Penguins Colony optimizer.

    Dhiman, G., & Kumar, V. (2018). Emperor penguin optimizer: a
    bio-inspired algorithm for engineering problems. *Knowledge-Based
    Systems*, 159, 20-50.

    Developed variant: each penguin spirals toward better companions with
    attractiveness set by the decaying ``heat_radiation``;
    ``mutation_factor`` drives random relocation of stagnated penguins.

    Attributes:
        heat_damping_factor: per-epoch heat decay.
        mutation_factor: initial random-relocation probability.
        spiral_a: spiral amplitude.
        spiral_b: spiral shape.
        heat: per-penguin heat value, damped each epoch."""

    heat_damping_factor: cm.Argument[float, (0.0, 1.0), 0.95]
    mutation_factor: cm.Argument[float, (0.0, 1.0), 0.5]
    spiral_a: cm.Argument[float, (0.0, 100.0), 1.0]
    spiral_b: cm.Argument[float, (0.0, 100.0), 0.5]

    heat: cm.Variable[np.ndarray]

    def initialize(self, ctx: Context) -> None:
        """Seed the colony and its initial heat values.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)
        self.heat = np.full(pop.size, self.INITIAL_HEAT, dtype=float)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one emperor-penguin generation: spiral then mutation.

        Args:
            e: current epoch index (drives the mutation probability).
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        heat = cm.cast(self.heat, float)
        if heat.shape != (n,):
            heat = np.full(n, self.INITIAL_HEAT, dtype=float)
        heat = heat * float(self.heat_damping_factor)
        x = cm.cast(pop.X[:n], float)
        f = cm.cast(pop.F[:n], float)
        low, high = self.bounds(bounds)

        # Each penguin spirals toward every better companion.
        for i in range(n):
            better = [
                j
                for j in range(n)
                if j != i and cm.cast(cm.is_best((f[j], f[i]), ctx.sense)).size > 0
            ]
            for j in better:
                dist = float(np.linalg.norm(x[j] - x[i]))
                attract = self.epc_attract(
                    np.array([heat[i]]),
                    np.array([dist / (np.linalg.norm(high - low) + 1e-12)]),
                )
                if float(attract[0]) > 1.0:
                    attract = np.array([1.0 / (1.0 + float(attract[0]))])
                cand = self.epc_spiral(
                    x[i : i + 1],
                    x[j : j + 1],
                    attract,
                    np.array([float(self.spiral_a)]),
                    np.array([float(self.spiral_b)]),
                    rng.random(1),
                    rng.random(1),
                )
                cand = self.clip(cand, low, high)
                s_pop = cm.PopulationSwarm(ctx.buff.snapshot)
                s_pop.compute[np.array([0])] << cand
                if self.beats(float(s_pop.F[0]), float(f[i]), ctx.sense):
                    pop.assign[np.array([i])] << s_pop.access[np.array([0])]  # ty: ignore[invalid-argument-type]
                    x[i] = cand[0]
                    f[i] = float(s_pop.F[0])

        # Mutation-driven relocation of a random penguin.
        cur_mut = float(self.mutation_factor) * (1.0 - e / ctx.epochs)
        if rng.random() < cur_mut:
            k = int(rng.integers(0, n))
            cand = self.clip(rng.uniform(low, high, (1, ndim)), low, high)
            s_pop = cm.PopulationSwarm(ctx.buff.snapshot)
            s_pop.compute[np.array([0])] << cand
            if self.beats(float(s_pop.F[0]), float(f[k]), ctx.sense):
                pop.assign[np.array([k])] << s_pop.access[np.array([0])]  # ty: ignore[invalid-argument-type]
        self.heat = heat
