"""Tug of war optimization (TWO) family operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm
import numpy as np
from numpy.typing import NDArray

from menzoo.operators import OperatorMixin, finite_cost
from menzoo.typing import FloatMatrix, FloatVector, ScalarFloat

_MUY_K: float = 1.0
_MUY_S: float = 1.0


_ALPHA: float = 0.99
_BETA: float = 0.1

__all__ = ["TugOfWarOptimizationOperatorMixin"]


@cm.module
class TugOfWarOptimizationOperatorMixin(OperatorMixin):
    """Vectorized operators shared by every tug of war variant.

    Inheriting this mixin gives a template class the population-coupled
    tug step (`pull`) and the weight and tug helpers
    (`friction_weights`,`tug`) plus every global operator
    (``uniform``,``clip``,``greedy``,``bounds``,``oppose``,``levy``,
    ...) from [`OperatorMixin`][menzoo.operators.OperatorMixin].

    Attributes:
        FRICTION_FLOOR: floor added to the normalised friction weights
        JUMP_COIN: coin deciding the Levy jump branch"""

    #: floor added to the normalised friction weights.
    FRICTION_FLOOR: cm.Constant[float, 0.1]
    #: coin deciding the Levy jump branch.
    JUMP_COIN: cm.Constant[float, 0.5]

    @cm.precompile(parallel=True)
    def pull(
        x: FloatMatrix,
        w: FloatVector,
        noise: FloatMatrix,
        alpha_pw: ScalarFloat,
        beta: ScalarFloat,
        span: FloatVector,
        muy_s: ScalarFloat,
        muy_k: ScalarFloat,
    ) -> FloatMatrix:
        """Tug-of-war pull: heavier teams drag lighter ones plus noise.

                For team ``i``, every heavier team ``k`` ($w[i] < w[k]$) exerts
                $force = max(w[i] muy_s, w[k] muy_s)$ against the friction
        ``w[i] muy_k``, dragging ``i`` by
                $0.5 (force - w[i] muy_k)(x[k] - x[i]) / (w[i] muy_k)$ plus the
                wobble ``alpha beta span noise`` (paper Eqs. 3-6). Each output
                row reads the whole population but writes only itself, so a
        ``@cm.precompile(parallel=True)``kernel over `` cm.prange``is
                exact (the per-row accumulation is unchanged).

                Args:
                    x: current teams `` (pop, ndim)``.
                    w: team weights ``(pop,)`` (heavier is worse).
                    noise: standard-normal wobble ``(pop, ndim)``.
                    alpha_pw: decaying pull factor $alpha ** (e + 1)$.
                    beta: wobble amplitude.
                    span: per-dimension search span ``(ndim,)``.
                    muy_s: static friction coefficient.
                    muy_k: kinetic friction coefficient.

                Returns:
                    pulled teams ``(pop, ndim)``."""
        out = np.empty_like(x)
        for i in cm.prange(x.shape[0]):
            for j in range(x.shape[1]):
                delta = 0.0
                for k in range(x.shape[0]):
                    if w[i] < w[k]:
                        force = w[i] * muy_s
                        force = max(force, w[k] * muy_s)
                        res = force - w[i] * muy_k
                        acc = res * (x[k, j] - x[i, j]) / (w[i] * muy_k + 1e-12)
                        delta += 0.5 * acc + alpha_pw * beta * span[j] * noise[i, j]
                out[i, j] = x[i, j] + delta
        return out

    @staticmethod
    def friction_weights(
        rng: np.random.Generator, f: NDArray[np.float64], n: int
    ) -> NDArray[np.float64]:
        """Friction weights ``exp(-(F - max) / (max - min))`` normalized + 0.1.

        A plain helper (not a kernel): the degenerate-spread fallback
        needs ``ctx.rng``. Kept so mealpy's convention (heavier weight =
        worse fitness) and the draw order are preserved exactly.

        Args:
            rng: the run's random generator (``ctx.rng``).
            f: fitness values ``(pop,)``.
            n: population size.

        Returns:
            friction weights ``(pop,)``."""
        f = finite_cost(f, "min")
        spread = float(np.max(f) - np.min(f))
        if spread <= 0.0:
            raw = np.asarray(rng.random(n), dtype=float)
        else:
            raw = np.exp(-(f - np.max(f)) / (spread + 1e-12))
        raw = raw / (np.sum(raw) + 1e-12) + 0.1
        return np.asarray(raw, dtype=float)

    @staticmethod
    def tug(
        rng: np.random.Generator,
        x: NDArray[np.float64],
        w: NDArray[np.float64],
        e: int,
        low: NDArray[np.float64],
        high: NDArray[np.float64],
        gbest: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Apply the tug step plus boundary repair toward ``gbest``.

                Plain orchestration (needs ``ctx.rng``): dispatches to
        `pull`, then repairs every out-of-bounds gene either by a
                best-anchored Gaussian reflection (half the time) or a plain
                clamp.

                Args:
                    rng: the run's random generator (``ctx.rng``).
                    x: current teams ``(pop, ndim)``.
                    w: team weights ``(pop,)``.
                    e: current epoch index (drives the pull factor).
                    low: per-dimension lower bounds ``(ndim,)``.
                    high: per-dimension upper bounds ``(ndim,)``.
                    gbest: current best team ``(ndim,)``.

                Returns:
                    pulled and repaired teams ``(pop, ndim)``."""
        n, ndim = x.shape
        pulled = TugOfWarOptimizationOperatorMixin.pull(
            np.asarray(x, dtype=float),
            np.asarray(w, dtype=float),
            np.asarray(rng.standard_normal((n, ndim)), dtype=float),
            float(_ALPHA ** (e + 1)),
            _BETA,
            np.asarray(high - low, dtype=float),
            _MUY_S,
            _MUY_K,
        )
        for i in range(n):
            for j in range(ndim):
                if pulled[i, j] < low[j] or pulled[i, j] > high[j]:
                    if rng.random() <= 0.5:
                        v = gbest[j] + rng.standard_normal() / (e + 1) * (
                            gbest[j] - pulled[i, j]
                        )
                        pulled[i, j] = (
                            float(np.clip(v, low[j], high[j]))
                            if low[j] <= v <= high[j]
                            else x[i, j]
                        )
                    else:
                        pulled[i, j] = float(np.clip(pulled[i, j], low[j], high[j]))
        return np.asarray(pulled, dtype=float)
