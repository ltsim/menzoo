"""Sea lion optimization (SLO) family operators.

Vectorized operators shared by every variant in this family."""

from typing import Annotated

import cmenpy as cm

from menzoo.operators import OperatorMixin
from menzoo.typing import ScalarFloat

__all__ = ["SeaLionOptimizationAlgorithmOperatorMixin"]


@cm.module
class SeaLionOptimizationAlgorithmOperatorMixin(OperatorMixin):
    """Vectorized operators shared by the sea lion optimization variants.

        Inheriting this mixin gives a template class the whisker tracking step
        (`whisker`) plus every global operator (``uniform``,``bounds``,
    ``clip``,``greedy``, ...) from
        [`OperatorMixin`][menzoo.operators.OperatorMixin]."""

    @cm.vectorize
    def whisker(
        x: ScalarFloat,
        best: ScalarFloat,
        c1: ScalarFloat,
        c2: ScalarFloat,
        r1: ScalarFloat,
        r2: ScalarFloat,
        levy: ScalarFloat,
        use_levy: Annotated[bool, cm.Scalar[bool]],
    ) -> ScalarFloat:
        """Whisker tracking of the leading sea lion, optionally Levy-scaled.

        $step = c1 r1 (best - X) + c2 r2 (best - 2 X)$ and
        $X' = X + step$; when ``use_levy`` the step is multiplied by
        $1 + 0.1 levy$. Pure elementwise arithmetic with a scalar flag,
        so a ``@cm.vectorize``kernel.

        Args:
            x: one sea lion coordinate.
            best: leading sea lion coordinate.
            c1: first tracking coefficient.
            c2: second tracking coefficient.
            r1: uniform draw for the first term.
            r2: uniform draw for the second term.
            levy: Levy-flight sample for this element.
            use_levy: whether to scale the step by `` levy``.

        Returns:
            one candidate coordinate."""
        step = c1 * r1 * (best - x) + c2 * r2 * (best - 2.0 * x)
        if use_levy:
            step = step * (1.0 + 0.1 * levy)
        return x + step
