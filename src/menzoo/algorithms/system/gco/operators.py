"""Germinal center optimization (GCO) family operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm
import numpy as np
from numpy.typing import NDArray

from menzoo.operators import OperatorMixin
from menzoo.typing import ScalarFloat

__all__ = ["GerminalCenterOptimizationOperatorMixin"]


@cm.module
class GerminalCenterOptimizationOperatorMixin(OperatorMixin):
    """Vectorized operators for the germinal center optimizers.

        Inheriting this mixin gives a template class the binomial crossover
        (`mutate`) and the developed dark-zone donor builder
        (`dark_zone_donors`), plus every global operator (``greedy``,
    ``clip``,``bounds``,``uniform``, ...) from
        [`OperatorMixin`][menzoo.operators.OperatorMixin].

    Attributes:
        LIFE_INIT: initial B-cell life
        LIFE_DRAW_MAX: upper bound of the life draw
        LIFE_BOOST: life gained/lost on selection"""

    #: initial B-cell life.
    LIFE_INIT: cm.Constant[float, 70.0]
    #: upper bound of the life draw.
    LIFE_DRAW_MAX: cm.Constant[float, 100.0]
    #: life gained/lost on selection.
    LIFE_BOOST: cm.Constant[float, 10.0]

    @cm.vectorize
    def mutate(x: ScalarFloat, donor: ScalarFloat, keep: ScalarFloat) -> ScalarFloat:
        """Binomial crossover $keep < 0.5 ? donor : x$, one gene.

                The dark-zone hypermutation keeps the donor mutant where the
                crossover mask is set ($keep = 1$) and the incumbent elsewhere,
                the classic binomial trial of differential evolution. Pure
                per-element selection arithmetic, so a ``@cm.vectorize``ufunc; the
                caller broadcasts the boolean `` keep``mask to a float array.

                Args:
                    x: incumbent coordinate.
                    donor: donor mutant coordinate (same shape).
                    keep: crossover mask as a float (`` 1``keep donor,
        `` 0``keep incumbent), same shape.

                Returns:
                    one trial coordinate; call with arrays for a block."""
        return donor if keep > 0.5 else x

    @staticmethod
    def dark_zone_donors(
        rng: np.random.Generator,
        x: NDArray[np.float64],
        best: NDArray[np.float64],
        wf: float,
    ) -> NDArray[np.float64]:
        """Build developed dark-zone donors around the global best.

                A plain helper (not a kernel): the distinct pair draws need
        `` ctx.rng``. Donor ``i`` is $best + wf (x[r2] - x[r1])$ with
        ``r1 != r2 != i`` sampled without replacement.

                Args:
                    rng: the run's random generator (``ctx.rng``).
                    x: current positions ``(pop, ndim)``.
                    best: current best solution ``(ndim,)``.
                    wf: mutation weight scaling the difference vector.

                Returns:
                    donor mutants ``(pop, ndim)``."""
        n = x.shape[0]
        donors = np.empty_like(x)
        for i in range(n):
            r1, r2 = rng.choice([k for k in range(n) if k != i], 2, replace=False)
            donors[i] = best + wf * (x[r2] - x[r1])
        return donors
