"""Grey wolf optimizer (GWO) family operators.

Vectorized operators shared by every variant in this family."""

from typing import Annotated, Final

import cmenpy as cm
import numpy as np
from numpy.typing import NDArray

from menzoo.operators import CHAOTIC_DEFAULT, OperatorMixin
from menzoo.typing import FloatMatrix, ScalarFloat

#: Default fuzzy hierarchy mode for the fuzzy grey wolf variant.
FUZZY_DEFAULT: Final = "increase"

__all__ = ["CHAOTIC_DEFAULT", "FUZZY_DEFAULT", "GreyWolfOptimizerOperatorMixin"]


@cm.module
class GreyWolfOptimizerOperatorMixin(OperatorMixin):
    """Vectorized operators shared by every grey wolf optimizer variant.

    Inheriting this mixin gives a template class the hunt math
    (``hunt``,``weighted``,``grouped``), the coefficient maps
    (``scale``,``sweep``), the chaotic generators, and coefficient
    sampling (``coefficients``), plus every global operator
    (``greedy``,``clip``,``oppose``, ...) from
    [`OperatorMixin`][menzoo.operators.OperatorMixin].

    Attributes:
        CONTROL_A_START: start of the linear schedule that takes ``a``
            from 2 down to 0 (Eqs. 3.7-3.9).
        COEFFICIENT_SCALE: encircling coefficient multiplier, ``A = a(2r - 1)``
            and ``C = 2r`` (Eqs. 3.7-3.8).
        COEFFICIENT_CENTER: offset subtracted inside the ``A`` coefficient."""

    #: Start of the linear schedule ``a = a0 - a0 * t`` (Eqs. 3.7-3.9).
    CONTROL_A_START: cm.Constant[float, 2.0]
    #: Encircling coefficient multiplier in ``A = a(2r - 1)`` and ``C = 2r``.
    COEFFICIENT_SCALE: cm.Constant[float, 2.0]
    #: Offset subtracted inside the ``A`` coefficient, ``2r - 1``.
    COEFFICIENT_CENTER: cm.Constant[float, 1.0]

    # REVIEW(cmenlab): parallel=True is ignored unless the model is also built with
    # REVIEW(cmenlab): parallel=True. With it, a fork after a parallel run aborts the
    # REVIEW(cmenlab): child on the omp layer; tbb and workqueue passed. tbb is not a
    # REVIEW(cmenlab): project dependency -> set NUMBA_THREADING_LAYER explicitly,
    # REVIEW(cmenlab): keep serial in pools, or use spawn.
    @cm.precompile(parallel=True)
    def hunt(
        x: FloatMatrix,
        leaders: FloatMatrix,
        a_mat: Annotated[np.ndarray, cm.Array[float, 3]],
        c_mat: Annotated[np.ndarray, cm.Array[float, 3]],
    ) -> FloatMatrix:
        """Classic grey-wolf position update toward ``leaders``.

        For wolf ``i`` and leader ``k``, the distance is
        $D = |C[i,k] * L[k] - X[i]|$ and the leader's pull is
        $L[k] - A[i,k] * D$; the new position averages the pulls of
        all leaders. A ``@cm.precompile(parallel=True)``kernel over the
        pack (each row is independent).

        Args:
            x: current positions `(pop, ndim)`.
            leaders: leader positions `(n_leaders, ndim)`, i.e. alpha, beta, delta.
            a_mat: `A` coefficients `(pop, n_leaders, ndim)`.
            c_mat: `C` coefficients `(pop, n_leaders, ndim)`.

        Returns:
            candidate positions ``(pop, ndim)``."""
        out = np.empty_like(x)
        n_leaders = leaders.shape[0]
        for i in cm.prange(x.shape[0]):
            for j in range(x.shape[1]):
                acc = 0.0
                for k in range(n_leaders):
                    d = abs(c_mat[i, k, j] * leaders[k, j] - x[i, j])
                    acc += leaders[k, j] - a_mat[i, k, j] * d
                out[i, j] = acc / n_leaders
        return out

    @cm.precompile
    def weighted(
        x: FloatMatrix,
        leaders: FloatMatrix,
        a_mat: Annotated[np.ndarray, cm.Array[float, 3]],
        c_mat: Annotated[np.ndarray, cm.Array[float, 3]],
        weights: Annotated[np.ndarray, cm.Array[float, 1]],
    ) -> FloatMatrix:
        """Grey-wolf update with per-leader ``weights`` (fuzzy hierarchy).

                Same pull as`hunt`, but leader ``k`` contributes
        ``weights[k]`` instead of $1 / n_leaders$. A ``@cm.precompile``
                kernel.

                Args:
                    x: current positions ``(pop, ndim)``.
                    leaders: leader positions ``(n_leaders, ndim)``.
                    a_mat:``A`` coefficients ``(pop, n_leaders, ndim)``.
                    c_mat: `C` coefficients `(pop, n_leaders, ndim)`.
                    weights: leader weights ``(n_leaders,)`` summing to one.

                Returns:
                    candidate positions ``(pop, ndim)``."""
        out = np.empty_like(x)
        for i in range(x.shape[0]):
            for j in range(x.shape[1]):
                acc = 0.0
                for k in range(leaders.shape[0]):
                    d = abs(c_mat[i, k, j] * leaders[k, j] - x[i, j])
                    acc += weights[k] * (leaders[k, j] - a_mat[i, k, j] * d)
                out[i, j] = acc
        return out

    @cm.precompile
    def grouped(
        x: FloatMatrix,
        alpha: Annotated[np.ndarray, cm.Array[float, 1]],
        beta: Annotated[np.ndarray, cm.Array[float, 1]],
        guides: FloatMatrix,
        a_mat: Annotated[np.ndarray, cm.Array[float, 3]],
        c_mat: Annotated[np.ndarray, cm.Array[float, 3]],
    ) -> FloatMatrix:
        """Grey-wolf update guided by $(alpha, own-group best, beta)$.

        The diversity-enhanced variant splits the pack into competing
        groups; each wolf follows the global alpha and beta plus its own
        group's best. A ``@cm.precompile``kernel.

        Args:
            x: current positions `` (pop, ndim)``.
            alpha: alpha position ``(ndim,)``.
            beta: beta position ``(ndim,)``.
            guides: per-wolf group best ``(pop, ndim)``.
            a_mat:``A`` coefficients ``(pop, 3, ndim)``.
            c_mat:``C`` coefficients ``(pop, 3, ndim)``.

        Returns:
            candidate positions ``(pop, ndim)``."""
        out = np.empty_like(x)
        for i in range(x.shape[0]):
            for j in range(x.shape[1]):
                d0 = abs(c_mat[i, 0, j] * alpha[j] - x[i, j])
                d1 = abs(c_mat[i, 1, j] * guides[i, j] - x[i, j])
                d2 = abs(c_mat[i, 2, j] * beta[j] - x[i, j])
                out[i, j] = (
                    alpha[j]
                    - a_mat[i, 0, j] * d0
                    + guides[i, j]
                    - a_mat[i, 1, j] * d1
                    + beta[j]
                    - a_mat[i, 2, j] * d2
                ) / 3.0
        return out

    @cm.vectorize
    def scale(r: ScalarFloat, a: ScalarFloat) -> ScalarFloat:
        """Encircling coefficient $A = a * (2r - 1)$ (elementwise).

        Args:
            r: uniform random draw in ``[0, 1]``.
            a: control parameter decaying from 2 to 0.

        Returns:
            one ``A`` coefficient; $|A| > 1$ explores."""
        return a * (2.0 * r - 1.0)

    @cm.vectorize
    def sweep(r: ScalarFloat) -> ScalarFloat:
        """Prey-weight coefficient $C = 2r$ (elementwise).

        Args:
            r: uniform random draw in ``[0, 1]``.

        Returns:
            one ``C`` coefficient in ``[0, 2]``."""
        return 2.0 * r

    @cm.vectorize
    def logistic_map(x: ScalarFloat) -> ScalarFloat:
        """Logistic chaotic map $4x(1 - x)$ (elementwise).

        Args:
            x: current chaotic state in ``(0, 1)``.

        Returns:
            next chaotic state."""
        return 4.0 * x * (1.0 - x)

    @cm.vectorize
    def sine_map(x: ScalarFloat) -> ScalarFloat:
        """Sine chaotic map ``sin(pi x)`` (elementwise).

        Args:
            x: current chaotic state in ``(0, 1)``.

        Returns:
            next chaotic state."""
        return float(np.sin(np.pi * x))

    @cm.vectorize
    def tent_map(x: ScalarFloat) -> ScalarFloat:
        """Tent chaotic map ``2x``/ $2(1 - x)$ (elementwise).

        Args:
            x: current chaotic state in ``(0, 1)``.

        Returns:
            next chaotic state."""
        return 2.0 * x if x < 0.5 else 2.0 * (1.0 - x)

    @cm.vectorize
    def circle_map(x: ScalarFloat) -> ScalarFloat:
        """Circle chaotic map (elementwise).

        Args:
            x: current chaotic state in ``(0, 1)``.

        Returns:
            next chaotic state."""
        return float((x + 0.2 - 0.5 / np.pi * np.sin(2.0 * np.pi * x)) % 1.0)

    @cm.vectorize
    def chebyshev_map(x: ScalarFloat) -> ScalarFloat:
        """Chebyshev chaotic map $(cos(2 acos(2x - 1)) + 1) / 2$.

        Args:
            x: current chaotic state in ``(0, 1)``.

        Returns:
            next chaotic state."""
        return float((np.cos(2.0 * np.arccos(2.0 * x - 1.0)) + 1.0) / 2.0)

    @staticmethod
    def coefficients(
        rng: np.random.Generator, n: int, n_leaders: int, ndim: int, a: float
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Sample the ``A`` and ``C`` coefficient tensors for one epoch.

                A plain helper (not a kernel): sampling needs ``ctx.rng``.
                $A = a(2r - 1)$ and $C = 2r$ from uniform draws.

                Args:
                    rng: the run's random generator (``ctx.rng``).
                    n: population size.
                    n_leaders: leaders per wolf (usually 3).
                    ndim: problem dimensions.
                    a: control parameter for this epoch.

                Returns:
        ``(a_mat, c_mat)`` tensors of shape
        ``(n, n_leaders, ndim)``."""
        r1 = rng.random((n, n_leaders, ndim))
        r2 = rng.random((n, n_leaders, ndim))
        return (a * (2.0 * r1 - 1.0), 2.0 * r2)

    @staticmethod
    def chaos(state: NDArray[np.float64], name: str) -> NDArray[np.float64]:
        """Advance a chaotic state vector by one map step (elementwise).

        Dispatches to the matching ``*_map``kernel so the map math
        itself stays compiled; unknown names fall back to Chebyshev.

        Args:
            state: chaotic states in `` (0, 1)``(any shape).
            name:`` logistic``,``sine``,``tent``,``circle``.

        Returns:
            next states, clipped into $[1e-12, 1 - 1e-12]$."""
        if name == "logistic":
            # REVIEW(cmenlab): a kernel called through the class name ignores the
            # REVIEW(cmenlab): model's numba/fastmath/parallel options (tested for
            # REVIEW(cmenlab): numba=False) -> call it through self, or pass the
            # REVIEW(cmenlab): kernel in.
            out = GreyWolfOptimizerOperatorMixin.logistic_map(state)
        elif name == "sine":
            out = GreyWolfOptimizerOperatorMixin.sine_map(state)
        elif name == "tent":
            out = GreyWolfOptimizerOperatorMixin.tent_map(state)
        elif name == "circle":
            out = GreyWolfOptimizerOperatorMixin.circle_map(state)
        else:
            out = GreyWolfOptimizerOperatorMixin.chebyshev_map(state)
        result: NDArray[np.float64] = out
        return np.clip(result, 1e-12, 1.0 - 1e-12)
