"""Ensemble sinusoidal differential covariance matrix adaptation operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm

from menzoo.operators import OperatorMixin
from menzoo.typing import ScalarFloat

__all__ = ["EnsembleSinusoidalDifferentialCovarianceMatrixAdaptationOperatorMixin"]


@cm.module
class EnsembleSinusoidalDifferentialCovarianceMatrixAdaptationOperatorMixin(
    OperatorMixin
):
    """Vectorized operators for the LSHADE-cnEpSin family.

        Inheriting this mixin gives a template class the current-to-
        ``p``-best mutation (`mutate`), plus every global operator —
        binomial recombination (`binomial_xover`), the weighted Lehmer
        mean (`lehmer_mean`) and snapshot selection (`keep_winners`)
        among them — from
        [`OperatorMixin`][menzoo.operators.OperatorMixin].

    Attributes:
        SUCCESS_EPS: smoothing of the success ratio
        SIN_OFFSET: offset of the sinusoidal F schedule
        SIN_PERIOD: period factor of the sinusoid
        CAUCHY_SCALE: scale of the Cauchy memory draws
        FREQ_MIN: floor of the frequency memory
        FREQ_MAX: cap of the frequency memory
        F_MIN: floor of the clipped F vector
        PBEST_FRACTION: size of the p-best pool"""

    #: smoothing of the success ratio.
    SUCCESS_EPS: cm.Constant[float, 0.01]
    #: offset of the sinusoidal F schedule.
    SIN_OFFSET: cm.Constant[float, 0.5]
    #: period factor of the sinusoid.
    SIN_PERIOD: cm.Constant[float, 2.0]
    #: scale of the Cauchy memory draws.
    CAUCHY_SCALE: cm.Constant[float, 0.1]
    #: floor of the frequency memory.
    FREQ_MIN: cm.Constant[float, 0.1]
    #: cap of the frequency memory.
    FREQ_MAX: cm.Constant[float, 2.0]
    #: floor of the clipped F vector.
    F_MIN: cm.Constant[float, 0.1]
    #: size of the p-best pool.
    PBEST_FRACTION: cm.Constant[float, 0.1]

    @cm.vectorize
    def mutate(
        current: ScalarFloat,
        pbest: ScalarFloat,
        r1: ScalarFloat,
        r2: ScalarFloat,
        f: ScalarFloat,
    ) -> ScalarFloat:
        """Current-to-``p``-best/1 mutation $x + F (pbest - x) + F (r1 - r2)$.

                Eq. 6 of the LSHADE lineage: the incumbent steps toward the
        ``p``-best anchor and adds a scaled difference of two random
                members. Pure elementwise arithmetic with the per-row ``F``
                broadcast along the gene axis, hence ``@cm.vectorize``.

                Args:
                    current: incumbent gene ``x``.
                    pbest:``p``-best anchor gene.
                    r1: first donor gene.
                    r2: second donor gene.
                    f: scale factor for this row.

                Returns:
                    the mutant gene."""
        return current + f * (pbest - current) + f * (r1 - r2)
