"""Brain Storm Optimization (BSO) family operators.

Vectorized operators shared by every variant in this family."""

from typing import Literal

import cmenpy as cm
import numpy as np
from numpy.typing import NDArray

from menzoo.operators import OperatorMixin
from menzoo.typing import ScalarFloat

__all__ = ["BrainStormOptimizationOperatorMixin"]


@cm.module
class BrainStormOptimizationOperatorMixin(OperatorMixin):
    """Vectorized operators shared by the brain storm family.

        Inheriting this mixin gives a template class the brainstorm
        perturbation (`perturb`) and the cluster-centre refresh
        (`refresh_centers`), plus every global operator (``uniform``,
    ``levy``,``bounds``,``clip``,``greedy``, ...) from
        [`OperatorMixin`][menzoo.operators.OperatorMixin].

        Attributes:
            BLEND_WEIGHT: weight $1/2$ of the two-idea and two-centre
                midpoint blends (paper)."""

    #: Weight 1/2 of the paper's two-idea and two-centre midpoint blends.
    BLEND_WEIGHT: cm.Constant[float, 0.5]

    @cm.vectorize
    def perturb(  # ty: ignore[missing-override-decorator]
        base: ScalarFloat, gauss: ScalarFloat, eps: ScalarFloat
    ) -> ScalarFloat:
        """Gaussian brainstorm perturbation ``base + eps * gauss``.

                The paper's idea-perturbation rule is elementwise, so a
        ``@cm.vectorize``kernel suffices:`` base``and `` gauss``are full
        `` (pop, ndim)``blocks while `` eps``is a scalar step.

                Args:
                    base: base idea coordinates.
                    gauss: standard normal draw per coordinate.
                    eps: perturbation step size in ``[0, 1]``.

                Returns:
                    one perturbed coordinate."""
        return base + eps * gauss

    @staticmethod
    def refresh_centers(
        x: NDArray[np.float64],
        f: NDArray[np.float64],
        m_sol: int,
        m_clusters: int,
        sense: Literal["min", "max"],
    ) -> NDArray[np.float64]:
        """Rebuild one cluster centre per cluster from its best member.

                The improved variant partitions the population into
        ``m_clusters`` groups of ``m_sol`` ideas (falling back to a strided
                slice for empty groups) and keeps each group's best idea as the new
                centre, $centre_c = x[argbest_{i in group c} f_i]$. A plain
                helper (not a kernel): it scans whole clusters.

                Args:
                    x: current ideas ``(pop, ndim)``.
                    f: current fitness values ``(pop,)``.
                    m_sol: ideas per cluster.
                    m_clusters: number of clusters.
                    sense:``"min"``or``"max"``(`` ctx.sense``).

                Returns:
                    cluster centres ``(m_clusters, ndim)``."""
        n = x.shape[0]
        out = np.empty((m_clusters, x.shape[1]), dtype=float)
        for c in range(m_clusters):
            members = [
                i
                for i in range(n)
                if i // m_sol % m_clusters == c % m_clusters and i // m_sol == c
            ] or list(range(n))[c::m_clusters]
            bi = members[int(cm.best_index(f[cm.cast(members)], sense))]
            out[c] = x[bi]
        return out
