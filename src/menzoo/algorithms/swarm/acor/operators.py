"""Continuous ant colony optimization (ACOR) family operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm

from menzoo.operators import OperatorMixin
from menzoo.typing import ScalarFloat

__all__ = ["ContinuousAntColonyOptimizationOperatorMixin"]


@cm.module
class ContinuousAntColonyOptimizationOperatorMixin(OperatorMixin):
    """Vectorized operators shared by the continuous ant colony optimizer.

        Inheriting this mixin gives a template class the Gaussian-kernel sampler
        (`acor_sample`) plus every global operator (``greedy``,``clip``,
    ``uniform``,``bounds``, ...) from
        [`OperatorMixin`][menzoo.operators.OperatorMixin]."""

    @cm.vectorize
    def acor_sample(
        means: ScalarFloat, sigmas: ScalarFloat, standard: ScalarFloat
    ) -> ScalarFloat:
        """Sample one Gaussian kernel element ``mean + sigma * z``.

                A kernel ``g_l`` is a Gaussian ``N(mu_l, sigma_l^2)`` (paper
                Eqs. (2)-(3); Eq. (4) is ``p_l = omega_l / sum_r omega_r``)
                and a fresh ant draws $x = mu_l + sigma_l * z$ with ``z`` a
                standard normal; the block of draws is a pure per-element
                combination of the centres, widths and normal steps, hence a
        ``@cm.vectorize``ufunc that broadcasts `` (m, ndim)``arrays.

                Args:
                    means: kernel centres `` mu_l``(per sample and dimension).
                    sigmas: kernel widths `` sigma_l``(per sample and dimension).
                    standard: standard-normal draws `` z`` (same shape).

                Returns:
                    one sampled coordinate; call with arrays for a block."""
        return means + sigmas * standard
