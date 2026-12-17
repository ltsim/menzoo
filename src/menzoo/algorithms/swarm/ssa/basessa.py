"""DevelopedSparrowSearchAlgorithm"""

import cmenpy as cm
from cmenpy.context import Context

from menzoo.algorithms.swarm.ssa.operators import (
    SparrowSearchAlgorithmOperatorMixin,
)

__all__ = ["DevelopedSparrowSearchAlgorithm"]


@cm.template
class DevelopedSparrowSearchAlgorithm(SparrowSearchAlgorithmOperatorMixin):
    """Developed sparrow search algorithm (mealpy DevSSA).

    Xue, J., & Shen, B. (2020). A novel swarm intelligence optimization
    approach: sparrow search algorithm. *Systems Science & Control
    Engineering*, 8(1), 22-34.

    Differs from
    `SparrowSearchAlgorithm` only in the developer
    refactor of the producer/scrounger/scout split; the update math,
    ``ST``/``PD``/``SD`` semantics and RNG draws are identical.

    Attributes:
        ST: safety threshold for alarm scattering.
        PD: producer discovery fraction (retained for parity).
        SD: scout fraction receiving the jitter."""

    ST: cm.Argument[float, (0.0, 1.0), 0.8]
    PD: cm.Argument[float, (0.0, 1.0), 0.2]
    SD: cm.Argument[float, (0.0, 1.0), 0.1]

    def initialize(self, ctx: Context) -> None:
        """Seed the flock uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one developed sparrow generation.

        As`evolve`: alarm draw,`forage`,
        Gaussian scout scatter, clip and ``greedy``.

        Args:
            e: current epoch index.
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        best, worst = x[order[0]], x[order[-1]]
        alarm = float(rng.random())
        low, high = self.bounds(bounds)
        new_x = self.forage(
            x, best, worst, rng.random((n, ndim)), alarm, float(self.ST)
        )
        n_scout = max(1, int(n * float(self.SD)))
        scouts = rng.choice(n, size=n_scout, replace=False)
        new_x[scouts] = x[scouts] + rng.standard_normal(
            (n_scout, ndim)
        ) * self.SCOUT_SCALE * (high - low)
        self.greedy(ctx.buff, pop, self.clip(new_x, low, high), ctx.sense)
