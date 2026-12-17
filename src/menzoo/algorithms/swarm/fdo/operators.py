"""Fitness Dependent Optimizer (FDO) family operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm
import numpy as np

from menzoo.operators import OperatorMixin
from menzoo.typing import FloatMatrix, FloatVector

__all__ = ["FitnessDependentOptimizerOperatorMixin"]


@cm.module
class FitnessDependentOptimizerOperatorMixin(OperatorMixin):
    """Vectorized operators shared by every FDO variant.

        Inheriting this mixin gives a template class the pace selection
        (`fdo_pace`), the fitness weight (`fit_weight`) plus every
        global operator (``levy``,``beats``,``clip``,``bounds``,
    ``uniform``, ...) from
        [`OperatorMixin`][menzoo.operators.OperatorMixin].

        Attributes:
            LEVY_STEP_SCALE: distance scale multiplying each Levy pace
                (Abdullah & Ahmed 2019, distance-weighted pace)."""

    #: Distance scale multiplying each Levy pace (Abdullah & Ahmed 2019).
    LEVY_STEP_SCALE: cm.Constant[float, 0.01]

    @cm.precompile(parallel=True)
    def fdo_pace(
        dist: FloatMatrix,
        x: FloatMatrix,
        levy: FloatMatrix,
        fw: FloatVector,
        mode: FloatVector,
    ) -> FloatMatrix:
        """Pace vectors: Levy-scaled steps selected by fitness-weight regime.

        For each scout:``x * levy`` when ``fw >= 1`` (mode 0),``dist *
        levy`` when ``fw == 0`` (mode 1), and $dist * fw * sign(levy)$
        otherwise (mode 2) — Abdullah & Ahmed (2019), the pace rule. Rows
        are independent, so it is a ``@cm.precompile(parallel=True)``
        kernel.

        Args:
            dist: distance to the best ``(pop, ndim)``.
            x: current positions ``(pop, ndim)``.
            levy: Levy step samples ``(pop, ndim)``.
            fw: clipped fitness weights ``(pop,)`` in ``[0, 1]``.
            mode: regime selector ``(pop,)`` in ``{0, 1, 2}``.

        Returns:
            pace vectors ``(pop, ndim)``."""
        out = np.empty_like(x)
        for i in cm.prange(x.shape[0]):
            for j in range(x.shape[1]):
                if mode[i] < 0.5:
                    out[i, j] = x[i, j] * levy[i, j]
                elif mode[i] < 1.5:
                    out[i, j] = dist[i, j] * levy[i, j]
                else:
                    s = 1.0 if levy[i, j] >= 0.0 else -1.0
                    out[i, j] = dist[i, j] * fw[i] * s
        return out

    @staticmethod
    def fit_weight(fbest: float, f: float, wf: float, sense: str) -> float:
        """Fitness weight of one scout relative to the best.

        ``|fbest / f| - wf`` (Abdullah & Ahmed 2019), with both values in
                minimization form. A plain helper, not a kernel.

                Args:
                    fbest: best fitness so far.
                    f: scout fitness.
                    wf: weight factor.
                    sense:``"min"``or``"max"``.

                Returns:
                    relative fitness weight."""
        sign = 1.0 if sense == "min" else -1.0
        return float(abs(sign * fbest / (sign * f + 1e-12))) - wf
