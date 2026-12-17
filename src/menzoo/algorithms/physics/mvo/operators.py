"""Multi-verse optimizer (MVO) family operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm
import numpy as np
from numpy.typing import NDArray

from menzoo.operators import OperatorMixin
from menzoo.typing import ScalarFloat

__all__ = ["MultiVerseOptimizerOperatorMixin"]


@cm.module
class MultiVerseOptimizerOperatorMixin(OperatorMixin):
    """Vectorized operators shared by every multi-verse variant.

    Inheriting this mixin gives a template class the wormhole blend
    (`wormhole`), the per-dimension tunnel (`tunnel`) and
    the selection weights (`selection_weights`) plus every global
    operator (``uniform``,``clip``,``greedy``, ...) from
    [`OperatorMixin`][menzoo.operators.OperatorMixin].

    Attributes:
        TDR_EXPONENT: exponent of the travelling-distance rate decay."""

    #: Exponent of $TDR = 1 - (t / T)^{1/6}$.
    TDR_EXPONENT: cm.Constant[float, 1.0 / 6.0]

    @cm.vectorize
    def wormhole(
        x: ScalarFloat,
        gbest: ScalarFloat,
        white: ScalarFloat,
        tdr: ScalarFloat,
        gauss: ScalarFloat,
        pick: ScalarFloat,
    ) -> ScalarFloat:
        """Developed-MVO wormhole: blend white-hole and best-universe tunnels.

                $c1 = X + TDR tau (W - X)$ tunnels toward the white-hole
                companion and $c2 = G + TDR tau (G - X)$ toward the global
                best; $pick < 0.5$ selects ``c1`` else ``c2`` (mealpy
        ``DevMVO``). A pure elementwise ``@cm.vectorize``kernel.

                Args:
                    x: current coordinate.
                    gbest: global-best coordinate.
                    white: white-hole companion coordinate.
                    tdr: travelling-distance rate.
                    gauss: standard-normal draw.
                    pick: uniform draw in ``[0, 1]``.

                Returns:
                    tunnelled coordinate."""
        c1 = x + tdr * gauss * (white - x)
        c2 = gbest + tdr * gauss * (gbest - x)
        return c1 if pick < 0.5 else c2

    @cm.vectorize
    def tunnel(
        x: ScalarFloat,
        white: ScalarFloat,
        gbest: ScalarFloat,
        tdr: ScalarFloat,
        step: ScalarFloat,
        go_white: ScalarFloat,
        go_worm: ScalarFloat,
        upper: ScalarFloat,
    ) -> ScalarFloat:
        """Original-MVO per-dimension exchange and wormhole tunnel.

                With $go_white > 0.5$ the object is exchanged with the
                black/white-hole partner; with $go_worm > 0.5$ it tunnels
        ``G +/- TDR step`` around the global best, the sign chosen by
        ``upper`` (paper Eqs. 3.2-3.4). A pure elementwise
        ``@cm.vectorize``kernel.

                Args:
                    x: current coordinate.
                    white: white-hole partner coordinate.
                    gbest: global-best coordinate.
                    tdr: travelling-distance rate.
                    step: random tunnel step in the bounds.
                    go_white: exchange switch in ``[0, 1]``.
                    go_worm: wormhole switch in ``[0, 1]``.
                    upper: tunnel-direction switch in ``[0, 1]``.

                Returns:
                    updated coordinate."""
        v = x
        if go_white > 0.5:
            v = white
        if go_worm > 0.5:
            v = gbest + tdr * step if upper > 0.5 else gbest - tdr * step
        return v

    @staticmethod
    def selection_weights(f: NDArray[np.float64], sense: str) -> NDArray[np.float64]:
        """Sense-aware roulette weights favouring better fitness.

        A plain helper (not a kernel): $max(f) - f$ for ``"min"``and
        $f - min(f)$ for``"max"``, shifted by $1e-12$ and
        normalized. Kept so the legacy``rng.choice(..., p=...) ``
        sampling and its draw order are preserved exactly.

        Args:
            f: fitness values``(pop,) ``.
            sense:``"min"``or``"max"``(`` ctx.sense``).

        Returns:
            normalized selection weights ``(pop,)``."""
        w = np.max(f) - f + 1e-12 if sense == "min" else f - np.min(f) + 1e-12
        total = float(np.sum(w))
        if total <= 0.0:
            return np.full_like(f, 1.0 / len(f))
        return np.asarray(w / total, dtype=float)
