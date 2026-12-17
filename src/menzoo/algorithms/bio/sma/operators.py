"""Slime mould algorithm (SMA) family operators.

Vectorized operators shared by every variant in this family."""

from typing import Annotated

import cmenpy as cm
import numpy as np
from numpy.typing import NDArray

from menzoo.operators import OperatorMixin
from menzoo.typing import ScalarFloat

__all__ = ["SlimeMouldAlgorithmOperatorMixin"]


@cm.module
class SlimeMouldAlgorithmOperatorMixin(OperatorMixin):
    """Vectorized operators shared by every SMA variant.

        Inheriting this mixin gives a template class the forage step, the
        weight tensor and the oscillation schedules, plus the global ``clip``,
    ``bounds`` and ``greedy`` operators from
        [`OperatorMixin`][menzoo.operators.OperatorMixin]."""

    @cm.vectorize
    def forage(
        x: ScalarFloat,
        gbest: ScalarFloat,
        xa: ScalarFloat,
        xb: ScalarFloat,
        w: ScalarFloat,
        vb: ScalarFloat,
        vc: ScalarFloat,
        pick: Annotated[bool, cm.Scalar[bool]],
    ) -> ScalarFloat:
        """Forage one mould gene (oscillatory blend or shrink).

                When ``pick`` is set the gene wraps around the best toward a random
                mate: $gbest + vb * (w * xa - xb)$; otherwise it shrinks with
        ``vc * x``. Pure elementwise selection and arithmetic, hence
        ``@cm.vectorize``(`` gbest``broadcasts along the gene axis).

                Args:
                    x: incumbent gene.
                    gbest: global-best gene.
                    xa: first random mate gene.
                    xb: second random mate gene.
                    w: fitness weight for this gene.
                    vb: oscillation coefficient for this gene.
                    vc: shrink coefficient for this gene.
                    pick: whether to forage around the best.

                Returns:
                    the updated gene."""
        if pick:
            return gbest + vb * (w * xa - xb)
        return vc * x

    @staticmethod
    def fitness_weights(
        rng: np.random.Generator,
        n: int,
        ndim: int,
        f: NDArray[np.float64],
        gb_f: float,
    ) -> NDArray[np.float64]:
        """Return the SMA weight tensor `` W``of Eq. (2.5).

                A plain helper (needs `` ctx.rng``): for the fitter half
                $W = 1 + u * log10((gb_f - f_i) / ss + 1)$ and for the rest
        `` W = 1 - u * (...)`with $ss = gb_f - f[-1]$; the log argument
                is guarded to $1e-12$.

                Args:
                    rng: the run's random generator (``ctx.rng``).
                    n: population size.
                    ndim: problem dimensions.
                    f: sorted fitness values (best first), shape ``(n,)``.
                    gb_f: global-best fitness.

                Returns:
                    weights of shape ``(n, ndim)``."""
        ss = float(gb_f - f[-1]) + 1e-12
        w = np.empty((n, ndim), dtype=float)
        for i in range(n):
            u = cm.cast(rng.uniform(0.0, 1.0, ndim), dtype=float)
            term = float(np.log10(max((gb_f - f[i]) / ss + 1.0, 1e-12)))
            w[i] = 1.0 + u * term if i <= n // 2 else 1.0 - u * term
        return w

    @staticmethod
    def schedules(e: int, epochs: int) -> tuple[float, float]:
        """Return the oscillation bounds ``(a, b)`` for one epoch.

        A plain helper: $a = arctanh(1 - t)$ (clipped to a finite range)
        and $b = 1 - t$ with $t = e / epochs$ in ``[0, 1)``.

        Args:
            e: current epoch index.
            epochs: total epochs.

        Returns:
            the pair ``(a, b)``."""
        t = min(max(e / max(epochs, 1), 0.0), 1.0 - 1e-6)
        return (
            float(np.arctanh(min(1.0 - t, 1.0 - 1e-6))),
            float(1.0 - e / max(epochs, 1)),
        )
