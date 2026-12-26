"""Bees algorithm (BeesA) family operators.

Vectorized operators shared by every variant in this family."""

from typing import Literal

import cmenpy as cm
import numpy as np
from numpy.typing import NDArray

from menzoo.operators import OperatorMixin
from menzoo.typing import ScalarFloat

__all__ = ["BeesAlgorithmOperatorMixin"]


@cm.module
class BeesAlgorithmOperatorMixin(OperatorMixin):
    """Vectorized operators shared by the bees algorithm variants.

        Inheriting this mixin gives a template class the neighbourhood search
        (`beesa_search`) plus every global operator (``greedy``,``clip``,
    ``uniform``,``bounds``, ...) from
        [`OperatorMixin`][menzoo.operators.OperatorMixin].

    Attributes:
        RADIUS_SHRINK: linear shrink rate of the scouting radius"""

    #: linear shrink rate of the scouting radius.
    RADIUS_SHRINK: cm.Constant[float, 0.5]

    @cm.vectorize
    def beesa_search(
        site: ScalarFloat, spread: ScalarFloat, noise: ScalarFloat
    ) -> ScalarFloat:
        """Neighbourhood search ``site + spread * noise``, one gene.

        A forager samples uniformly in a box of half-width ``spread`` around
        its site, $x' = x + spread * U(-1, 1)$. Pure per-element
        arithmetic, so a ``@cm.vectorize``ufunc with the per-site `` spread``
        broadcast as a column.

        Args:
            site: recruited-site coordinate (per forager and dimension).
            spread: search radius for this forager (row-constant).
            noise: uniform draw in $[-1, 1]$ (same shape as ``site``).

        Returns:
            one candidate coordinate; call with arrays for a block."""
        return site + spread * noise

    @staticmethod
    def settle_sites(
        buff: cm.KernelBuffer,
        pop: cm.PopulationSwarm,
        cand: NDArray[np.float64],
        owner: NDArray[np.int64],
        rows: NDArray[np.int64],
        sense: Literal["min", "max"],
    ) -> None:
        """Move each site to its best forager when that forager improves it.

        A plain helper: it scores the foragers aside, then compares each
        site with its own recruits only.

        Args:
            buff: the live kernel buffer (``ctx.buff``).
            pop: swarm handle over ``buff``.
            cand: forager positions ``(m, ndim)``.
            owner: site index of every forager ``(m,)``.
            rows: population row of every site.
            sense: ``"min"`` or ``"max"`` (``ctx.sense``)."""
        s_pop = cm.PopulationSwarm(buff.snapshot)
        size = int(s_pop.size)
        found, scored = [], []
        for start in range(0, len(cand), size):
            block = cand[start : start + size]
            k = len(block)
            s_pop.compute[np.arange(k)] << block
            raw = s_pop.access[np.arange(k)]  # ty: ignore[invalid-argument-type]
            found.append(np.array(cm.cast(raw)))
            scored.append(np.array(cm.cast(s_pop.F[:k], float)))

        def rank(fitness: NDArray[np.float64]) -> NDArray[np.float64]:
            """Order fitness for minimization, non-finite values last."""
            value = -fitness if sense == "max" else fitness
            return np.where(np.isfinite(value), value, np.inf)

        foragers, value = np.vstack(found), rank(np.concatenate(scored))
        current = rank(np.array(cm.cast(pop.F[: pop.size], float)))
        winners, targets = [], []
        for site, row in enumerate(rows):
            mine = np.flatnonzero(owner == site)
            if mine.size:
                best = mine[int(np.argmin(value[mine]))]
                if value[best] < current[row]:
                    winners.append(foragers[best])
                    targets.append(int(row))
        if targets:
            pop.assign[np.array(targets)] << np.vstack(winners)  # ty: ignore[invalid-argument-type]
