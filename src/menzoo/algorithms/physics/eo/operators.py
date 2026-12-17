"""Equilibrium optimizer (EO) family operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm
import numpy as np
from numpy.typing import NDArray

from menzoo.operators import OperatorMixin
from menzoo.typing import FloatMatrix, FloatVector, ScalarFloat

__all__ = ["EquilibriumOptimizerOperatorMixin"]


@cm.module
class EquilibriumOptimizerOperatorMixin(OperatorMixin):
    """Vectorized operators shared by every equilibrium optimizer variant.

    Inheriting this mixin gives a template class the concentration
    update (`equilibrium`), the mutation step (`mutate`),
    the per-epoch sampler and pool builder (`candidates`,
    `equilibrium_pool`) plus every global operator (``uniform``,
    ``clip``,``greedy``, ...) from
    [`OperatorMixin`][menzoo.operators.OperatorMixin].

    Attributes:
        FORCE_AMPLITUDE: amplitude $a_1$ of the generation-rate term.
        GENERATION_RATE_PROBABILITY: threshold $GP$ of the generation-rate switch.
        DECAY_EXPONENT: exponent $a_2$ of the turnover decay."""

    #: Amplitude $a_1$ of $G_0 = a_1 sign(r - 0.5)(e^{-lambda t} - 1)$.
    FORCE_AMPLITUDE: cm.Constant[float, 2.0]

    #: Threshold $GP$ of the generation-rate switch.
    GENERATION_RATE_PROBABILITY: cm.Constant[float, 0.5]

    #: Exponent $a_2$ of the turnover decay $t = (1 - T)^{a_2 T}$.
    DECAY_EXPONENT: cm.Constant[float, 1.0]

    @cm.precompile(parallel=True)
    def equilibrium(
        x: FloatMatrix,
        ceq: FloatMatrix,
        lam: FloatMatrix,
        rr: FloatMatrix,
        gcp: FloatVector,
        force: FloatMatrix,
    ) -> FloatMatrix:
        """Equilibrium concentration update (paper Eq. 11).

        For particle ``i``, $G0 = gcp (Ceq - lam X)$,
        $G = G0 F$ and
        $X' = Ceq + (X - Ceq) F + (G / lam)(1 - F)$ with ``lam``
        floored at $1e-12$. A ``@cm.precompile(parallel=True)``kernel
        (each row uses only its own `` ceq``/``lam``/``force``).

        Args:
            x: current concentrations ``(pop, ndim)``.
            ceq: selected pool member per row ``(pop, ndim)``.
            lam: random ``lambda`` draws ``(pop, ndim)`` in ``[0, 1]``.
            rr: random draws ``(pop, ndim)`` (carried through).
            gcp: generation-rate switch per row ``(pop,)``.
            force: exponential term ``F`` ``(pop, ndim)``.

        Returns:
            candidate concentrations ``(pop, ndim)``."""
        out = np.empty_like(x)
        for i in cm.prange(x.shape[0]):
            for j in range(x.shape[1]):
                g0 = gcp[i] * (ceq[i, j] - lam[i, j] * x[i, j])
                g = g0 * force[i, j]
                lam_safe = max(1e-12, lam[i, j])
                out[i, j] = (
                    ceq[i, j]
                    + (x[i, j] - ceq[i, j]) * force[i, j]
                    + (g * 1.0 / lam_safe) * (1.0 - force[i, j])
                )
        return out

    @cm.vectorize
    def mutate(x: ScalarFloat, noise: ScalarFloat) -> ScalarFloat:
        """Gaussian mutation $X' = X (1 + N(0, 1))$ (elementwise).

        Perturbs the elite third of the population in the modified
        variant.

        Args:
            x: current coordinate.
            noise: standard-normal draw.

        Returns:
            mutated coordinate."""
        return x * (1.0 + noise)

    @staticmethod
    def equilibrium_pool(
        x: NDArray[np.float64], order: NDArray[np.intp]
    ) -> NDArray[np.float64]:
        """Build the equilibrium pool: four best rows plus their mean.

        A plain helper (not a kernel): pure row gathering plus one
        column mean, giving a ``(5, ndim)`` pool.

        Args:
            x: current population ``(pop, ndim)``.
            order: fitness-sorted row indices ``(pop,)``.

        Returns:
            pool matrix ``(5, ndim)``."""
        best4 = np.asarray(x[order[:4]], dtype=float)
        mean = np.mean(best4, axis=0, keepdims=True)
        return np.vstack([best4, mean])

    @staticmethod
    def candidates(
        rng: np.random.Generator,
        x: NDArray[np.float64],
        pool: NDArray[np.float64],
        t: float,
    ) -> NDArray[np.float64]:
        """Draw one equilibrium candidate per row.

                Plain orchestration (needs ``ctx.rng``): samples ``lam``,``rr``
                and a pool member per row, then dispatches to
        `equilibrium`.

                Args:
                    rng: the run's random generator (``ctx.rng``).
                    x: current concentrations ``(pop, ndim)``.
                    pool: equilibrium pool ``(5, ndim)``.
                    t: decay factor for this epoch.

                Returns:
                    candidate concentrations ``(pop, ndim)``."""
        n, ndim = x.shape
        lam = np.asarray(rng.random((n, ndim)), dtype=float)
        rr = np.asarray(rng.random((n, ndim)), dtype=float)
        ceq = np.asarray(pool[rng.integers(0, pool.shape[0], n)], dtype=float)
        force = (
            EquilibriumOptimizerOperatorMixin.FORCE_AMPLITUDE
            * np.sign(rr - 0.5)
            * (np.exp(-lam * t) - 1.0)
        )
        gen_rate = EquilibriumOptimizerOperatorMixin.GENERATION_RATE_PROBABILITY
        gcp = 0.5 * rng.random(n) * (rng.random(n) >= gen_rate)
        return np.asarray(
            EquilibriumOptimizerOperatorMixin.equilibrium(
                x, ceq, lam, rr, np.asarray(gcp), np.asarray(force)
            )
        )
