"""Bald eagle search (BES) family operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm
import numpy as np

from menzoo.operators import OperatorMixin
from menzoo.typing import ScalarFloat

__all__ = ["BaldEagleSearchOperatorMixin"]


@cm.module
class BaldEagleSearchOperatorMixin(OperatorMixin):
    """Vectorized operators shared by the bald eagle search optimizer.

    Inheriting this mixin gives a template class the spiral-search
    (`bes_spiral`) and swoop (`bes_swoop`) phases, plus every
    global operator (``greedy``,``clip``,``uniform``,``bounds``, ...)
    from [`OperatorMixin`][menzoo.operators.OperatorMixin]."""

    @cm.vectorize
    def bes_spiral(
        x: ScalarFloat,
        best: ScalarFloat,
        mean: ScalarFloat,
        theta: ScalarFloat,
        rad: ScalarFloat,
        a: ScalarFloat,
        r_mult: ScalarFloat,
    ) -> ScalarFloat:
        """Spiral-search step $x + dx (x - mean) + dy (x - best)$.

        Paper Eq. 1: the eagle spirals with $dx = r cos(theta)$ and
        $dy = r sin(theta)$, moving toward the mean and the best solution.
        Pure per-element arithmetic, so a ``@cm.vectorize``ufunc with the
        shared `` best``/``mean`` broadcast over rows and the per-eagle angle
        and radius broadcast over columns.

        Args:
            x: current coordinate ``x(i,j)``.
            best: best-solution coordinate (broadcast over rows).
            mean: population-mean coordinate (broadcast over rows).
            theta: spiral angle for this eagle (row-constant).
            rad: spiral radius for this eagle (row-constant).
            a: angle scaling factor ``a`` in ``[0.1, 20]``.
            r_mult: radius scaling factor ``r in [0.1, 5]``.

        Returns:
            one candidate coordinate; call with arrays for a block."""
        th = theta * a
        rr = rad * r_mult
        dx = rr * np.sin(th)
        dy = rr * np.cos(th)
        return float(x + dx * (x - mean) + dy * (x - best))

    @cm.vectorize
    def bes_swoop(
        x: ScalarFloat,
        best: ScalarFloat,
        mean: ScalarFloat,
        c1: ScalarFloat,
        c2: ScalarFloat,
        rnd1: ScalarFloat,
        rnd2: ScalarFloat,
    ) -> ScalarFloat:
        """Swoop step $(rnd1 best + x + rnd2 c1 (mean - x) + rnd2 c2 (best - x))/2$.

        Paper Eq. 2: the eagle curves from the best point toward the centroid
        of the flock and the prey, with random weights ``rnd1``/``rnd2``.
        Pure per-element arithmetic mixing shared ``best``/``mean`` rows and
        per-eagle random columns, so a ``@cm.vectorize``ufunc.

        Args:
            x: current coordinate `` x(i,j)``.
            best: best-solution coordinate (broadcast over rows).
            mean: population-mean coordinate (broadcast over rows).
            c1: attraction weight toward the mean.
            c2: attraction weight toward the best.
            rnd1: random weight for this eagle (row-constant).
            rnd2: random weight for this eagle (row-constant).

        Returns:
            one candidate coordinate; call with arrays for a block."""
        return (rnd1 * best + x + rnd2 * c1 * (mean - x) + rnd2 * c2 * (best - x)) / 2.0
