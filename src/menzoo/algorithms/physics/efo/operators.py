"""Electromagnetic field optimization (EFO) family operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm
import numpy as np

from menzoo.operators import OperatorMixin
from menzoo.typing import ScalarFloat

__all__ = ["ElectromagneticFieldOptimizationOperatorMixin"]


@cm.module
class ElectromagneticFieldOptimizationOperatorMixin(OperatorMixin):
    r"""Vectorized operators shared by every EFO variant.

    Inheriting this mixin gives a template class the field-combination
    step (`attract`) and every global operator (``uniform``,
    ``clip``,``greedy``, ...) from
    [`OperatorMixin`][menzoo.operators.OperatorMixin].

    Attributes:
        GOLDEN_RATIO: golden-ratio pull strength $\phi$ (paper Eq. 7)."""

    #: Golden-ratio pull strength $\phi = (1 + \sqrt{5}) / 2$ (paper Eq. 7).
    GOLDEN_RATIO: cm.Constant[float, (1.0 + np.sqrt(5.0)) / 2.0]

    @cm.vectorize
    def attract(
        top: ScalarFloat,
        mid: ScalarFloat,
        bot: ScalarFloat,
        gbest: ScalarFloat,
        rand_a: ScalarFloat,
        rand_b: ScalarFloat,
        phi: ScalarFloat,
    ) -> ScalarFloat:
        """Rebuild one particle from positive/neutral/negative field poles.

                $X' = T + phi r_a (G - M) + r_b (G - B)$ where ``T``,``M``
                and ``B`` are the positive, neutral and negative field members
                and ``G`` is the global best (paper Eq. 7). A pure elementwise
        ``@cm.vectorize``kernel.

                Args:
                    top: positive-field member coordinate.
                    mid: neutral-field member coordinate.
                    bot: negative-field member coordinate.
                    gbest: global-best coordinate.
                    rand_a: uniform draw in ``[0, 1]``.
                    rand_b: uniform draw in ``[0, 1]``.
                    phi: golden-ratio pull strength.

                Returns:
                    rebuilt coordinate."""
        return top + phi * rand_a * (gbest - mid) + rand_b * (gbest - bot)
