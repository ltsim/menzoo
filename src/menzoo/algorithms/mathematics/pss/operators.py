"""Pareto-like sequential sampling (PSS) family operators.

Vectorized operators shared by every variant in this family."""

from typing import Annotated

import cmenpy as cm
import numpy as np
from numpy.typing import NDArray

from menzoo.operators import OperatorMixin

__all__ = ["ParetoLikeSequentialSamplingOperatorMixin"]


@cm.module
class ParetoLikeSequentialSamplingOperatorMixin(OperatorMixin):
    """Vectorized operators for Pareto-like sequential sampling.

        Inheriting this mixin gives a template class the lattice quantizer
        (`discretize`) and the Latin-hypercube sampler
        (`latin_hypercube`), plus every global operator (``greedy``,
    ``clip``, ...) from
        [`OperatorMixin`][menzoo.operators.OperatorMixin].

    Attributes:
        DEVIATION_FRACTION: half-factor turning the acceptance gap into a deviation"""

    #: half-factor turning the acceptance gap into a deviation.
    DEVIATION_FRACTION: cm.Constant[float, 0.5]

    @cm.reduce
    def discretize(
        rows: Annotated[np.ndarray, cm.Array[float, "n"]],
        steps: Annotated[np.ndarray, cm.Array[float, "n"]],
        out: Annotated[np.ndarray, cm.Array[float, "n"]],
    ) -> None:
        """Snap each gene of a row to its step-size lattice.

                Implements $round(x_j / step_j) * step_j$ elementwise. A
        ``@cm.reduce``generalized ufunc over the row axis with `` (n)``
                core dimensions: the per-dimension ``steps`` vector broadcasts
                over rows and numba allocates the output.

                Args:
                    rows: candidate matrix ``(pop, ndim)``.
                    steps: per-dimension lattice spacing ``(ndim,)``.
                    out: output row written by numba (omit to auto-allocate).

                Returns:
                    the quantized matrix (same shape as ``rows``)."""
        for j in range(rows.shape[0]):
            out[j] = np.round(rows[j] / steps[j]) * steps[j]

    @staticmethod
    def latin_hypercube(
        rng: np.random.Generator, n: int, d: int
    ) -> NDArray[np.float64]:
        """Draw Latin-hypercube samples in ``[0, 1)``without SciPy.

        A plain helper (not a kernel): sampling needs `` ctx.rng``. Each
        dimension is split into ``n`` equal strata, randomly permuted,
        and jittered inside its stratum.

        Args:
            rng: the run's random generator (``ctx.rng``).
            n: number of samples.
            d: number of dimensions.

        Returns:
            the sample matrix ``(n, d)`` in ``[0, 1)``."""
        cut = np.linspace(0.0, 1.0, n + 1)
        out = np.empty((n, d), dtype=float)
        for j in range(d):
            perm = rng.permutation(n)
            out[:, j] = cut[perm] + rng.random(n) / n
        return out
