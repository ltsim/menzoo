"""Grid search (GS) family operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm
import numpy as np
from numpy.typing import NDArray

from menzoo.operators import OperatorMixin
from menzoo.typing import ScalarFloat

__all__ = ["GridSearchOperatorMixin"]


@cm.module
class GridSearchOperatorMixin(OperatorMixin):
    """Vectorized operators for the grid-search family.

    Inheriting this mixin gives a template class the coordinate
    interpolation (`interpolate`) and the grid batch generator
    (`grid_batch`), plus every global operator of
    [`OperatorMixin`][menzoo.operators.OperatorMixin]."""

    @cm.vectorize
    def interpolate(
        unit: ScalarFloat, low: ScalarFloat, high: ScalarFloat
    ) -> ScalarFloat:
        """Map a unit grid coordinate into its box interval.

        Implements $low + unit (high - low)$ elementwise. Pure scalar
        arithmetic, so a ``@cm.vectorize`` ufunc.

        Args:
            unit: grid level fraction in ``[0, 1]``.
            low: lower bound for this dimension.
            high: upper bound for this dimension.

        Returns:
            the grid coordinate inside the box."""
        return low + unit * (high - low)

    @staticmethod
    def grid_batch(
        start: int,
        count: int,
        levels: int,
        low: NDArray[np.float64],
        high: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Return ``count`` consecutive points of the Cartesian grid.

        A plain helper (not a kernel): a flat grid index is decoded into
        base-``levels`` per-dimension digits, dimension 0 varying fastest,
        and interpolated into the bounds.

        Args:
            start: first flat grid index to emit.
            count: number of consecutive grid points to emit.
            levels: grid levels per dimension, endpoints included.
            low: per-dimension lower bounds ``(ndim,)``.
            high: per-dimension upper bounds ``(ndim,)``.

        Returns:
            grid points ``(count, ndim)`` in bounded coordinates."""
        ndim = low.size
        total = int(levels) ** ndim
        # Python integers: ``levels ** ndim`` overflows int64 in high dimensions.
        rem = np.array([(int(start) + k) % total for k in range(count)], dtype=object)
        digits = np.empty((count, ndim), dtype=float)
        for j in range(ndim):
            digits[:, j] = (rem % levels).astype(float)
            rem //= levels
        units = digits / float(levels - 1)
        return np.asarray(
            GridSearchOperatorMixin.interpolate(units, low, high), dtype=float
        )
