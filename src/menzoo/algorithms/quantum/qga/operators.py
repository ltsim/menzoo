"""Quantum genetic algorithm (QGA) family operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm
import numpy as np

from menzoo.operators import OperatorMixin
from menzoo.typing import FloatMatrix, ScalarFloat

__all__ = ["QuantumGeneticAlgorithmOperatorMixin"]


@cm.module
class QuantumGeneticAlgorithmOperatorMixin(OperatorMixin):
    r"""Vectorized operators shared by every quantum genetic algorithm.

        Inheriting this mixin gives a template class the quantum rotation
        gate (`rotate`) plus every global operator (``greedy``,
    ``clip``,``bounds``,``uniform``, ...) from
        [`OperatorMixin`][menzoo.operators.OperatorMixin].

    Attributes:
        QUBIT_AMPLITUDE: Hadamard ground amplitude $1/\sqrt{2}$ of a fresh qubit"""

    #: Hadamard ground amplitude $1/\sqrt{2}$ of a fresh qubit.
    QUBIT_AMPLITUDE: cm.Constant[float, 1.0 / np.sqrt(2.0)]

    @cm.precompile(parallel=True)
    def rotate(
        alpha: FloatMatrix,
        beta: FloatMatrix,
        target: FloatMatrix,
        delta: ScalarFloat,
    ) -> tuple[FloatMatrix, FloatMatrix]:
        """Quantum rotation gate driving $beta**2$ toward ``target``.

                For each gene the observation probability is $b2 = beta**2$.
                Since $d(beta**2)/d(theta) = 2 alpha beta$ at $theta = 0$, the
                rotation $+delta * sign(alpha * beta)$ grows ``b2`` and its
                negation shrinks it (Han & Kim direction rule); when ``b2`` is
                already below ``target`` the gate rotates toward it, otherwise
                away. The new amplitudes are the Givens rotation
                $(alpha', beta') = (c alpha - s beta, s alpha + c beta)$ with
                $(c, s) = (cos theta, sin theta)$. A
        ``@cm.precompile(parallel=True)``kernel over the population: the
                gate is computed elementwise but each row is independent, so the
        `` cm.prange``parallel loop preserves the exact arithmetic.

                Args:
                    alpha: qubit `` alpha``amplitudes `` (pop, ndim)``.
                    beta: qubit ``beta`` amplitudes ``(pop, ndim)``.
                    target: desired observation probability per gene
        ``(pop, ndim)`` in ``[0, 1]``.
                    delta: rotation step size in ``[0, 1]``(Han-Kim rule).

                Returns:
                    the rotated `` (alpha, beta)``amplitude pair, each of
                    shape `` (pop, ndim)``."""
        n_alpha = np.empty_like(alpha)
        n_beta = np.empty_like(beta)
        for i in cm.prange(alpha.shape[0]):
            for j in range(alpha.shape[1]):
                b2 = beta[i, j] * beta[i, j]
                sgn = 1.0
                if alpha[i, j] * beta[i, j] < 0.0:
                    sgn = -1.0
                theta = delta * sgn if b2 < target[i, j] else -delta * sgn
                c, s = np.cos(theta), np.sin(theta)
                n_alpha[i, j] = c * alpha[i, j] - s * beta[i, j]
                n_beta[i, j] = s * alpha[i, j] + c * beta[i, j]
        return n_alpha, n_beta
