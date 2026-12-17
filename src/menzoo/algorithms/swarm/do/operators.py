"""Dragonfly Optimization (DO) family operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm
import numpy as np

from menzoo.operators import OperatorMixin
from menzoo.typing import FloatMatrix, FloatVector

__all__ = ["DragonflyOptimizationOperatorMixin"]


@cm.module
class DragonflyOptimizationOperatorMixin(OperatorMixin):
    """Vectorized operators shared by every dragonfly variant.

        Inheriting this mixin gives a template class the five-factor step
        (`do_step`) plus every global operator (``levy``,``greedy``,
    ``clip``,``bounds``,``uniform``, ...) from
        [`OperatorMixin`][menzoo.operators.OperatorMixin].

        Attributes:
            RADIUS_START_DIVISOR: divisor giving the initial neighbourhood
                radius as a fraction of the box span (paper Eq. 9).
            RADIUS_GROWTH: radius growth factor across the run (paper Eq. 9).
            INERTIA_MAX: initial inertia weight (paper: $w = 0.9 - 0.5t$).
            INERTIA_DECAY: inertia decay across the run (paper: $w = 0.9 - 0.5t$).
            COHESION_START: initial cohesion weight (paper: $c = 0.1 - 0.1t/2$).
            COHESION_DECAY: cohesion decay across the run (paper: $c = 0.1 - 0.1t/2$).
            COHESION_HALF_RUN: half-run divisor of the cohesion decay.
            BEHAVIOUR_SCALE: scale of the random behaviour weights (paper: $2rc$).
            DELTA_MAX_DIVISOR: divisor giving the step cap as a fraction of
                the box span (paper Eq. 11)."""

    #: Divisor giving the initial radius $r = (ub - lb)/4$ (paper Eq. 9).
    RADIUS_START_DIVISOR: cm.Constant[float, 4.0]

    #: Radius growth factor $r = (ub - lb)/4 + 2(ub - lb)t$ (paper Eq. 9).
    RADIUS_GROWTH: cm.Constant[float, 2.0]

    #: Initial inertia weight $w = 0.9 - 0.5t$ (paper Eq. 10).
    INERTIA_MAX: cm.Constant[float, 0.9]

    #: Inertia decay $w = 0.9 - 0.5t$ (paper Eq. 10).
    INERTIA_DECAY: cm.Constant[float, 0.5]

    #: Initial cohesion weight $c = 0.1 - 0.1t/2$ (paper Eq. 10).
    COHESION_START: cm.Constant[float, 0.1]

    #: Cohesion decay $c = 0.1 - 0.1t/2$ (paper Eq. 10).
    COHESION_DECAY: cm.Constant[float, 0.1]

    #: Half-run divisor of the cohesion decay (paper: $c = 0.1 - 0.1t/2$).
    COHESION_HALF_RUN: cm.Constant[float, 2.0]

    #: Scale of the random behaviour weights $2rc$ (paper Eq. 10).
    BEHAVIOUR_SCALE: cm.Constant[float, 2.0]

    #: Divisor giving the step cap $0.1(ub - lb)$ (paper Eq. 11).
    DELTA_MAX_DIVISOR: cm.Constant[float, 10.0]

    @cm.precompile
    def do_step(
        delta: FloatMatrix,
        sep: FloatMatrix,
        ali: FloatMatrix,
        coh: FloatMatrix,
        food: FloatMatrix,
        enemy: FloatMatrix,
        w: FloatVector,
        s: FloatVector,
        a: FloatVector,
        c: FloatVector,
        f: FloatVector,
        e: FloatVector,
    ) -> FloatMatrix:
        """Dragonfly step update from the five behaviour components.

        $d' = w delta + s sep + a ali + c coh + f food + e enemy$
        (Mirjalili 2016, the step vector). A ``@cm.precompile``kernel:
        the row is independent, but the caller invokes it one dragonfly at
        a time (`` delta``is a single row), so parallelising it buys
        nothing.

        Args:
            delta: current step vectors `` (pop, ndim)``.
            sep: separation contributions ``(pop, ndim)``.
            ali: alignment contributions ``(pop, ndim)``.
            coh: cohesion contributions ``(pop, ndim)``.
            food: food-attraction contributions ``(pop, ndim)``.
            enemy: enemy-distraction contributions ``(pop, ndim)``.
            w: inertia weights ``(pop,)``.
            s: separation weights ``(pop,)``.
            a: alignment weights ``(pop,)``.
            c: cohesion weights ``(pop,)``.
            f: food weights ``(pop,)``.
            e: enemy weights ``(pop,)``.

        Returns:
            step vectors ``(pop, ndim)``."""
        out = np.empty_like(delta)
        for i in range(delta.shape[0]):
            for j in range(delta.shape[1]):
                out[i, j] = (
                    w[i] * delta[i, j]
                    + s[i] * sep[i, j]
                    + a[i] * ali[i, j]
                    + c[i] * coh[i, j]
                    + f[i] * food[i, j]
                    + e[i] * enemy[i, j]
                )
        return out
