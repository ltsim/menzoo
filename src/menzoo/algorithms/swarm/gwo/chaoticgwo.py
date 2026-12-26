"""ChaoticGreyWolfOptimizer"""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.swarm.gwo.operators import (
    CHAOTIC_DEFAULT,
    GreyWolfOptimizerOperatorMixin,
)

__all__ = ["ChaoticGreyWolfOptimizer"]


@cm.template
class ChaoticGreyWolfOptimizer(GreyWolfOptimizerOperatorMixin):
    """Chaotic grey wolf optimizer.

    Kohli, M., & Arora, S. (2018). Chaotic grey wolf optimization
    algorithm for constrained optimization problems. *Journal of
    Computational Design and Engineering*, 5(4), 458-472.

    The ``A``/``C`` random tensors are drawn from a chaotic map
    (``logistic_map``…``chebyshev_map``) instead of a uniform
    distribution; the map state persists across epochs.

    Attributes:
        chaotic_name: map name (``chebyshev`` default).
        initial_chaotic_value: seed state in ``(0, 1)``.
        cstate: persistent chaotic-map state feeding the ``A``/``C`` draws."""

    chaotic_name: cm.Argument[str, CHAOTIC_DEFAULT]
    initial_chaotic_value: cm.Argument[float, (0.0, 1.0), 0.7]

    cstate: cm.Variable[np.ndarray]

    @staticmethod
    def _seed_cstate(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
        state = rng.uniform(1e-3, 1.0 - 1e-3, shape)
        for fixed in (0.25, 0.5, 0.75):
            mask = np.isclose(state, fixed, atol=1e-6)
            if np.any(mask):
                state[mask] = np.clip(state[mask] + 1e-3, 1e-3, 1.0 - 1e-3)
        return state

    def initialize(self, ctx: Context) -> None:
        """Seed the pack and the chaotic state vector.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)
        n = pop.size
        self.cstate = self._seed_cstate(ctx.rng, (2, n, 3, ctx.bounds.ndim))

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one chaotic grey-wolf generation.

        Args:
            e: current epoch index.
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        bounds = ctx.bounds
        n = pop.size
        if self.cstate.shape != (2, n, 3, bounds.ndim):
            self.cstate = self._seed_cstate(ctx.rng, (2, n, 3, bounds.ndim))
        self.cstate = self.chaos(cm.cast(self.cstate), str(self.chaotic_name))

        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        idx = order[: min(3, n)]
        if idx.size < 3:
            idx = np.resize(idx, 3)
        leaders = x[idx]

        a = self.CONTROL_A_START * (1.0 - e / max(ctx.epochs - 1, 1))
        a_mat = a * (self.COEFFICIENT_SCALE * self.cstate[0] - self.COEFFICIENT_CENTER)
        c_mat = self.COEFFICIENT_SCALE * self.cstate[1]

        low, high = self.bounds(bounds)
        new_x = self.hunt(x, leaders, a_mat, c_mat)
        self.greedy(ctx.buff, pop, self.clip(new_x, low, high), ctx.sense)
