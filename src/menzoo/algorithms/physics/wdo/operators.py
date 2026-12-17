"""Wind driven optimization (WDO) family operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm
import numpy as np

from menzoo.operators import OperatorMixin
from menzoo.typing import FloatMatrix, FloatVector, ScalarFloat

__all__ = ["WindDrivenOptimizationOperatorMixin"]


@cm.module
class WindDrivenOptimizationOperatorMixin(OperatorMixin):
    """Vectorized operators shared by every wind driven variant.

        Inheriting this mixin gives a template class the pressure-gradient
        update (`push`) plus every global operator (``uniform``,
    ``clip``,``greedy``,``bounds``, ...) from
        [`OperatorMixin`][menzoo.operators.OperatorMixin]."""

    @cm.precompile
    def push(
        x: FloatMatrix,
        vel: FloatMatrix,
        gbest: FloatVector,
        rand_dim_vel: FloatVector,
        coef_a: FloatVector,
        coef_b: FloatVector,
        alp: ScalarFloat,
        grav: ScalarFloat,
        cor: ScalarFloat,
        max_v: ScalarFloat,
        new_vel: FloatMatrix,
    ) -> FloatMatrix:
        """Pressure-gradient velocity update with ``max_v`` clamping.

                The new velocity is
                $V' = (1 - alpha) V - g x + coef_a (gbest - x) + cor V_rand / coef_b$
                clamped into $[-max_v, max_v]$; the parcel then drifts by
                $X' = X + V'$ (paper Eqs. 3-4). The kernel writes the stored
                velocity ``new_vel`` alongside the returned position, so it stays
                a ``@cm.precompile``kernel (a second output array has no
        ``@cm.reduce``core-axis form); rows are independent.

                Args:
                    x: current positions `` (pop, ndim)``.
                    vel: stored velocities ``(pop, ndim)``.
                    gbest: current best position ``(ndim,)``.
                    rand_dim_vel: per-row velocity of a random dimension
        ``(pop,)`` (the Coriolis coupling).
                    coef_a: pressure-gradient coefficients ``(pop,)``.
                    coef_b: friction/rank coefficients ``(pop,)``.
                    alp: inertia-loss coefficient ``alpha``.
                    grav: gravitational constant ``g``.
                    cor: Coriolis coefficient ``c``.
                    max_v: velocity clamp.
                    new_vel: output velocity buffer written by numba.

                Returns:
                    candidate positions ``(pop, ndim)``."""
        out = np.empty_like(x)
        for i in range(x.shape[0]):
            for j in range(x.shape[1]):
                v = (
                    (1.0 - alp) * vel[i, j]
                    - grav * x[i, j]
                    + coef_a[i] * (gbest[j] - x[i, j])
                    + cor * rand_dim_vel[i] / coef_b[i]
                )
                v = max(v, -max_v)
                v = min(v, max_v)
                new_vel[i, j] = v
                out[i, j] = x[i, j] + v
        return out
