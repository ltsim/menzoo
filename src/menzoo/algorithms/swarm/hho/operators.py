"""Harris hawks optimization (HHO) family operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm
import numpy as np

from menzoo.operators import OperatorMixin
from menzoo.typing import FloatMatrix, FloatVector

__all__ = ["HarrisHawksOptimizationOperatorMixin"]


@cm.module
class HarrisHawksOptimizationOperatorMixin(OperatorMixin):
    """Vectorized operators shared by every Harris hawks optimizer.

        Inheriting this mixin gives a template class the besiege update
        (`besiege`) plus every global operator (``uniform``,``clip``,
    ``greedy``,``levy``, ...) from
        [`OperatorMixin`][menzoo.operators.OperatorMixin].

    Attributes:
        ENERGY_SCALE: scale ``2`` of the initial and escaping energy and
            of the rabbit jump strength.
    """

    #: Scale ``2`` of the initial energy ``E0 = 2r - 1``, the escaping
    #: energy ``E = 2 E0 (1 - t)`` and the jump ``2 (1 - r)``
    #: (Heidari et al. 2019, Eq. 2-4).
    ENERGY_SCALE: cm.Constant[float, 2.0]

    @cm.precompile(parallel=True)
    def besiege(
        x: FloatMatrix,
        best: FloatVector,
        mean: FloatVector,
        energy: FloatVector,
        kind: FloatVector,
        q: FloatVector,
        jump: FloatVector,
        levy: FloatMatrix,
    ) -> FloatMatrix:
        r"""Harris hawks exploration perches and besiege strategies.

        With $ae = |energy_i|$ the rule is:

        * $ae \ge 1$ and $q < 0.5$: perch on the family mean,
          $(best + mean)/2 - X$ (perch formula);
        * $ae \ge 1$ and $q \ge 0.5$: random perch relative to `best`,
          $best - mean - 0.1 X + jump (best - X)$;
        * $ae \ge 0.5$: soft besiege
          $best - X - E |jump * best - X|$ (with a Levy dive when
          $kind \ge 0.5$);
        * $ae < 0.5$: hard besiege around the mean
          $best - mean - E |jump * best - mean|$ (with a Levy dive when
          $kind \ge 0.5$).

        A `@cm.precompile(parallel=True)` kernel: rows are independent
        (`cm.prange` over the flock), but the per-hawk `energy`,
        `kind` and `q` branches are not expressible as an elementwise
        ufunc.

                        Args:
                            x: current positions ``(pop, ndim)``.
                            best: rabbit (best) position ``(ndim,)``.
                            mean: flock mean position ``(ndim,)``.
                            energy: signed escaping energy per hawk ``(pop,)``.
                            kind: dive-flavour selector per hawk ``(pop,)`` in
                ``[0, 1]``.
                            q: perch selector per hawk ``(pop,)`` in ``[0, 1]``.
                            jump: rabbit jump strength per hawk ``(pop,)`` in
                ``[0, 2]``.
                            levy: Mantegna Levy steps ``(pop, ndim)``.

                        Returns:
                            candidate positions ``(pop, ndim)``."""
        out = np.empty_like(x)
        for i in cm.prange(x.shape[0]):
            for j in range(x.shape[1]):
                ae = energy[i] if energy[i] >= 0.0 else -energy[i]
                if ae >= 1.0:
                    if q[i] < 0.5:
                        out[i, j] = (
                            x[i, j]
                            + (best[j] - x[i, j]) * 0.5
                            + (mean[j] - x[i, j]) * 0.5
                        )
                    else:
                        out[i, j] = (
                            best[j]
                            - mean[j]
                            - x[i, j] * 0.1
                            + jump[i] * (best[j] - x[i, j])
                        )
                elif ae >= 0.5 and kind[i] < 0.5:
                    out[i, j] = (
                        best[j] - x[i, j] - energy[i] * abs(jump[i] * best[j] - x[i, j])
                    )
                elif ae >= 0.5:
                    out[i, j] = (
                        best[j]
                        - x[i, j]
                        - energy[i] * abs(jump[i] * best[j] - x[i, j])
                        + levy[i, j] * 0.1
                    )
                elif kind[i] < 0.5:
                    out[i, j] = (
                        best[j] - mean[j] - energy[i] * abs(jump[i] * best[j] - mean[j])
                    )
                else:
                    out[i, j] = (
                        best[j]
                        - mean[j]
                        - energy[i] * abs(jump[i] * best[j] - mean[j])
                        + levy[i, j] * 0.1
                    )
        return out
