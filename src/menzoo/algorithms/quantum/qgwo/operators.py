"""Quantum-inspired grey wolf optimizer (QGWO) family operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm
import numpy as np

from menzoo.algorithms.swarm.gwo.operators import (
    GreyWolfOptimizerOperatorMixin,
)
from menzoo.typing import FloatMatrix, FloatVector, ScalarFloat

__all__ = ["QuantumInspiredGreyWolfOptimizerOperatorMixin"]


@cm.module
class QuantumInspiredGreyWolfOptimizerOperatorMixin(GreyWolfOptimizerOperatorMixin):
    r"""Operators for the quantum-inspired grey wolf optimizer.

        Inheriting this mixin gives a template class the quantum rotation gate
        (`rotate`) plus the grey-wolf operators (``hunt``,
    ``coefficients``,``scale``,``sweep``, ...) from
        `GreyWolfOptimizerOperatorMixin` and every global operator from
        [`OperatorMixin`][menzoo.operators.OperatorMixin].

    Attributes:
        QUBIT_AMPLITUDE: Hadamard ground amplitude $1/\sqrt{2}$ of a fresh qubit
        LEADER_PERTURBATION: scale of the quantum perturbation applied to the leaders"""

    #: Hadamard ground amplitude $1/\sqrt{2}$ of a fresh qubit.
    QUBIT_AMPLITUDE: cm.Constant[float, 1.0 / np.sqrt(2.0)]
    #: scale of the quantum perturbation applied to the leaders.
    LEADER_PERTURBATION: cm.Constant[float, 0.05]

    @cm.precompile(parallel=True)
    def rotate(
        alpha: FloatMatrix,
        beta: FloatMatrix,
        best: FloatVector,
        x: FloatMatrix,
        delta: ScalarFloat,
    ) -> tuple[FloatMatrix, FloatMatrix]:
        """Quantum rotation gate steering amplitudes toward the best.

                For each gene the gate rotates by ``+delta``when the current
                value sits below the best ($x < best$) and ``-delta``otherwise,
                updating the amplitudes through the Givens rotation
                $(alpha', beta') = (c alpha - s beta, s alpha + c beta)$ with
                $(c, s) = (cos theta, sin theta)$. A
        ``@cm.precompile(parallel=True)``kernel over the population: each
                row is independent, so the `` cm.prange``loop preserves the exact
                arithmetic of the sequential form.

                Args:
                    alpha: qubit `` alpha``amplitudes `` (pop, ndim)``.
                    beta: qubit ``beta`` amplitudes ``(pop, ndim)``.
                    best: best individual so far ``(ndim,)``.
                    x: current positions ``(pop, ndim)``.
                    delta: rotation step size in ``[0, 1]``.

                Returns:
                    the rotated ``(alpha, beta)`` amplitude pair, each of
                    shape ``(pop, ndim)``."""
        n_alpha = np.empty_like(alpha)
        n_beta = np.empty_like(beta)
        for i in cm.prange(alpha.shape[0]):
            for j in range(alpha.shape[1]):
                theta = delta if x[i, j] < best[j] else -delta
                c, s = np.cos(theta), np.sin(theta)
                n_alpha[i, j] = c * alpha[i, j] - s * beta[i, j]
                n_beta[i, j] = s * alpha[i, j] + c * beta[i, j]
        return n_alpha, n_beta
