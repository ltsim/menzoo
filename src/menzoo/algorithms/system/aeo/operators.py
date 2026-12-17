"""Artificial ecosystem-based optimization (AEO) family operators.

Vectorized operators shared by every variant in this family."""

from typing import Annotated

import cmenpy as cm
import numpy as np
from numpy.typing import NDArray

from menzoo.operators import OperatorMixin
from menzoo.typing import ScalarFloat

__all__ = ["ArtificialEcosystemBasedOptimizationOperatorMixin"]


@cm.module
class ArtificialEcosystemBasedOptimizationOperatorMixin(OperatorMixin):
    """Vectorized operators for the artificial ecosystem-based optimizers.

        Inheriting this mixin gives a template class the consumption move
        (`consume`) and the decomposition move (`decompose`), the
        RNG-driven samplers (``production``,``consumption_inputs``,
    ``decompose_inputs``), plus every global operator (``greedy``,
    ``clip``,``bounds``,``uniform``,``levy``, ...) from
        [`OperatorMixin`][menzoo.operators.OperatorMixin].

    Attributes:
        CONSUMPTION_FACTOR: factor of the consumption equation $C = 0.5 v_1 / |v_2|$
        DECOMPOSITION_D: weight $D$ of the decomposition
        DECOMPOSITION_H: weight $H$ of the decomposition
        BRANCH_COIN: coin selecting between the two branches
        ACTIVATION_SCALE: scale of the $2(1 - t)$ activation factor
        LEVY_SCALE: scale of the Levy perturbation of the augmented variant
        BETA_MIN: lower bound of the augmented blend weights"""

    #: factor of the consumption equation $C = 0.5 v_1 / |v_2|$.
    CONSUMPTION_FACTOR: cm.Constant[float, 0.5]
    #: weight $D$ of the decomposition.
    DECOMPOSITION_D: cm.Constant[float, 3.0]
    #: weight $H$ of the decomposition.
    DECOMPOSITION_H: cm.Constant[float, 2.0]
    #: coin selecting between the two branches.
    BRANCH_COIN: cm.Constant[float, 0.5]
    #: scale of the $2(1 - t)$ activation factor.
    ACTIVATION_SCALE: cm.Constant[float, 2.0]
    #: scale of the Levy perturbation of the augmented variant.
    LEVY_SCALE: cm.Constant[float, 0.001]
    #: lower bound of the augmented blend weights.
    BETA_MIN: cm.Constant[float, 0.01]

    @cm.reduce
    def consume(
        rows: Annotated[np.ndarray, cm.Array[float, "n"]],
        best: Annotated[np.ndarray, cm.Array[float, "n"]],
        mates: Annotated[np.ndarray, cm.Array[float, "n"]],
        c_vec: Annotated[np.ndarray, cm.Array[float, "n"]],
        r2_vec: Annotated[np.ndarray, cm.Array[float, "n"]],
        kinds: Annotated[np.ndarray, cm.Array[float, "n"]],
        out: Annotated[np.ndarray, cm.Array[float, "n"]],
    ) -> None:
        """Move one consumer towards the producer, a mate, or both.

                With $C = 0.5 v1 / |v2|$ (Eq. 7) the herbivore ($kinds = 0$)
                step is $x + C (x - best)$, the carnivore ($kinds = 1$) step is
                $x + C (x - mate)$ and the omnivore ($kinds = 2$) step blends
                both as $x + C (r2 (x - best) + (1 - r2) (x - mate))$ (Eqs.
                4-6). A ``@cm.reduce``generalized ufunc over the row axis with
        `` (n)``core dimensions: every row is independent,`` best``is
                broadcast from a shared vector and the per-row scalars
                (`` c_vec``,``r2_vec``,``kinds``) are broadcast to full rows by
                the caller, so numba allocates the output.

                Args:
                    rows: current positions ``(pop, ndim)``.
                    best: current best solution ``(ndim,)`` (the producer).
                    mates: consumption partner per row ``(pop, ndim)``.
                    c_vec: consumption factor ``C`` per row ``(pop, ndim)``.
                    r2_vec: omnivore blend draws per row ``(pop, ndim)``.
                    kinds: behaviour code per row ``(pop, ndim)``
                    (``0`` herbivore,``1`` carnivore,``2`` omnivore).
                    out: output row written by numba (omit to auto-allocate).

                Returns:
                    the updated matrix (same shape as ``rows``)."""
        for j in range(rows.shape[0]):
            if kinds[j] == 0.0:
                out[j] = rows[j] + c_vec[j] * (rows[j] - best[j])
            elif kinds[j] == 1.0:
                out[j] = rows[j] + c_vec[j] * (rows[j] - mates[j])
            else:
                out[j] = rows[j] + c_vec[j] * (
                    r2_vec[j] * (rows[j] - best[j])
                    + (1.0 - r2_vec[j]) * (rows[j] - mates[j])
                )

    @cm.vectorize
    def decompose(
        x: ScalarFloat,
        best: ScalarFloat,
        d: ScalarFloat,
        e: ScalarFloat,
        h: ScalarFloat,
    ) -> ScalarFloat:
        """Decomposition move $best + D (e best - h x)$, one gene.

        The decomposer drift $D = 3 v3$ plus the decomposition weight
        $e = r3 floor(1 + r4) - 1$ and $h = 2 r3 - 1$ scale the pull
        back towards the producer (Eqs. 10-12). Pure per-element
        arithmetic, so a ``@cm.vectorize``ufunc.

        Args:
            x: current coordinate.
            best: best-solution coordinate (same shape).
            d: decomposition drift `` D``(same shape).
            e: decomposition weight `` e``(same shape).
            h: decomposition weight `` h``(same shape).

        Returns:
            one candidate coordinate; call with arrays for a block."""
        return best + d * (e * best - h * x)

    @staticmethod
    def production(
        rng: np.random.Generator,
        worst: NDArray[np.float64],
        low: NDArray[np.float64],
        high: NDArray[np.float64],
        t: float,
        scale: float = 1.0,
    ) -> NDArray[np.float64]:
        """Refresh the worst individual as the new producer (Eqs. 1-3).

        A plain helper (not a kernel): the uniform draw needs `` ctx.rng``.
        $a = (1 - t) r1 * scale$ interpolates between the old worst and a
        random point, so production explores more at the start of the run.

        Args:
            rng: the run's random generator (``ctx.rng``).
            worst: current worst solution ``(ndim,)``.
            low: per-dimension lower bounds ``(ndim,)``.
            high: per-dimension upper bounds ``(ndim,)``.
            t: normalized epoch fraction ``e / epochs``.
            scale: production rate multiplier
                (`2` for the enhanced variant).

        Returns:
            the new producer position ``(ndim,)``."""
        a = (1.0 - t) * float(rng.random()) * scale
        return np.asarray((1.0 - a) * worst + a * rng.uniform(low, high), dtype=float)

    @staticmethod
    def consumption_inputs(
        rng: np.random.Generator, n: int
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.int64]]:
        """Draw the consumption factor, blend weights and behaviour codes.

                A plain helper: the standard-normal and integer draws need
        ``ctx.rng``. $C = 0.5 v1 / (|v2| + eps)$ (Eq. 7); the first
                consumer is forced herbivore ($kinds[0] = min(kinds[0], 1)$).

                Args:
                    rng: the run's random generator (``ctx.rng``).
                    n: population size.

                Returns:
        ``(c_vec, r2_vec, kinds)`` of shape ``(n,)``."""
        v1 = rng.standard_normal(n)
        v2 = rng.standard_normal(n)
        c_vec = (
            ArtificialEcosystemBasedOptimizationOperatorMixin.CONSUMPTION_FACTOR
            * v1
            / (np.abs(v2) + 1e-12)
        )
        r2_vec = rng.random(n)
        kinds = rng.integers(0, 3, n).astype(np.int64)
        kinds[0] = min(int(kinds[0]), 1)
        return c_vec, r2_vec, kinds

    @staticmethod
    def decompose_inputs(
        rng: np.random.Generator, n: int
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """Draw the decomposition weights ``(D, e, h)`` (Eqs. 10-12).

                A plain helper: the draws need ``ctx.rng``. Unlike
        `consumption_inputs`,``r2_vec`` here is drawn *after*
        ``kinds`` in the original, so the two helpers are kept separate to
                preserve the global draw order.

                Args:
                    rng: the run's random generator (``ctx.rng``).
                    n: population size.

                Returns:
        ``(d_vec, e_vec, h_vec)`` of shape ``(n,)``."""
        r3 = rng.random(n)
        d_vec = (
            ArtificialEcosystemBasedOptimizationOperatorMixin.DECOMPOSITION_D
            * rng.standard_normal(n)
        )
        e_vec = r3 * rng.integers(1, 3, n) - 1.0
        h_vec = (
            ArtificialEcosystemBasedOptimizationOperatorMixin.DECOMPOSITION_H * r3 - 1.0
        )
        return d_vec, e_vec, h_vec
