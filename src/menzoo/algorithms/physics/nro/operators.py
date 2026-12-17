"""Nuclear reaction optimization (NRO) family operators.

Vectorized operators shared by every variant in this family."""

from typing import Annotated

import cmenpy as cm
import numpy as np
from numpy.typing import NDArray

from menzoo.operators import OperatorMixin

__all__ = ["NuclearReactionOptimizationOperatorMixin"]


@cm.module
class NuclearReactionOptimizationOperatorMixin(OperatorMixin):
    """Vectorized operators shared by every nuclear reaction variant.

        Inheriting this mixin gives a template class the fission and fusion
        steps (`fission`,`fusion`) and the mate sampler
        (`distinct`) plus every global operator (``uniform``,``clip``,
    ``greedy``,``bounds``,``levy``, ...) from
        [`OperatorMixin`][menzoo.operators.OperatorMixin]."""

    @cm.reduce
    def fission(
        rows: Annotated[np.ndarray, cm.Array[float, "n"]],
        gbest: Annotated[np.ndarray, cm.Array[float, "n"]],
        neutron: Annotated[np.ndarray, cm.Array[float, "n"]],
        rand_s: Annotated[np.ndarray, cm.Array[float, "n"]],
        coef: Annotated[np.ndarray, cm.Array[float, "n"]],
        out: Annotated[np.ndarray, cm.Array[float, "n"]],
    ) -> None:
        """Fission update $X' = gauss + s gbest - coef neutron$, one row.

                The Gaussian cloud ``gauss`` is scattered towards the best
                nucleus by the uniform draw ``s`` and pulled back by
        ``coef`` times the neutron midpoint (paper fission phase,
                Eqs. 6-8). A ``@cm.reduce``generalized ufunc over the row axis
                with `` (n)``core dimensions: the per-row draws `` rand_s``and
        `` coef``are broadcast to full rows by the caller,`` gbest``is
                shared, and numba allocates the output.

                Args:
                    rows: Gaussian cloud `` (pop, ndim)``.
                    gbest: current best nucleus ``(ndim,)``.
                    neutron: neutron midpoints ``(pop, ndim)``.
                    rand_s: per-row uniform scatter draw ``(pop, ndim)``.
                    coef: per-row pull coefficient ``(pop, ndim)``.
                    out: output row written by numba (omit to auto-allocate).

                Returns:
                    the fission matrix (same shape as ``rows``)."""
        for j in range(rows.shape[0]):
            out[j] = rows[j] + rand_s[j] * gbest[j] - coef[j] * neutron[j]

    @cm.reduce
    def fusion(
        rows: Annotated[np.ndarray, cm.Array[float, "n"]],
        gbest: Annotated[np.ndarray, cm.Array[float, "n"]],
        mate1: Annotated[np.ndarray, cm.Array[float, "n"]],
        mate2: Annotated[np.ndarray, cm.Array[float, "n"]],
        rand_a: Annotated[np.ndarray, cm.Array[float, "n"]],
        rand_b: Annotated[np.ndarray, cm.Array[float, "n"]],
        out: Annotated[np.ndarray, cm.Array[float, "n"]],
    ) -> None:
        """Fusion update with exponential decay of the mate separation.

                The mate separation $dist = ||mate1 - mate2||$ drives the decay
        ``exp(-dist)``; the row then moves
                $X' = X + r_a (mate1 - gbest) + r_b (mate2 - gbest)
                - decay (mate1 - mate2)$ (paper fusion phase, Eq. 17). The
                separation is reduced within the row, so a ``@cm.reduce``
                generalized ufunc over the row axis with ``(n)`` core
                dimensions:``rand_a`` and ``rand_b`` are broadcast to full rows
                by the caller,``gbest`` is shared, and numba allocates the
                output.

                Args:
                    rows: current nuclei ``(pop, ndim)``.
                    gbest: current best nucleus ``(ndim,)``.
                    mate1: first fusion mate per row ``(pop, ndim)``.
                    mate2: second fusion mate per row ``(pop, ndim)``.
                    rand_a: per-row uniform draw ``(pop, ndim)``.
                    rand_b: per-row uniform draw ``(pop, ndim)``.
                    out: output row written by numba (omit to auto-allocate).

                Returns:
                    the fused matrix (same shape as ``rows``)."""
        dist = 0.0
        for j in range(rows.shape[0]):
            d = mate1[j] - mate2[j]
            dist += d * d
        decay = np.exp(-np.sqrt(dist))
        for j in range(rows.shape[0]):
            t1 = rand_a[j] * (mate1[j] - gbest[j])
            t2 = rand_b[j] * (mate2[j] - gbest[j])
            out[j] = rows[j] + t1 + t2 - decay * (mate1[j] - mate2[j])

    @staticmethod
    def distinct(rng: np.random.Generator, n: int, i: int, k: int) -> NDArray[np.intp]:
        """Draw ``k`` indices from ``[0, n)``excluding `` i``.

                A plain helper (not a kernel): the without-replacement draw needs
        ``ctx.rng``. Kept so the mate-selection draw order of the
                original implementation is preserved exactly.

                Args:
                    rng: the run's random generator (``ctx.rng``).
                    n: population size.
                    i: the index to exclude.
                    k: number of indices to draw.

                Returns:
                    drawn indices ``(k,)``."""
        pool = np.delete(np.arange(n), i)
        return np.asarray(rng.choice(pool, k, replace=False))
