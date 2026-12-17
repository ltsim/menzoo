"""Artificial gorilla troops optimizer (AGTO) family operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm

from menzoo.operators import OperatorMixin
from menzoo.typing import ScalarFloat

__all__ = ["ArtificialGorillaTroopsOptimizationOperatorMixin"]


@cm.module
class ArtificialGorillaTroopsOptimizationOperatorMixin(OperatorMixin):
    """Vectorized operators shared by the gorilla troops optimizer.

        Inheriting this mixin gives a template class the troop update
        (`agto_step`) plus every global operator (``greedy``,``clip``,
    ``uniform``,``bounds``, ...) from
        [`OperatorMixin`][menzoo.operators.OperatorMixin]."""

    @cm.vectorize
    def agto_step(
        x: ScalarFloat,
        silverback: ScalarFloat,
        mates: ScalarFloat,
        coeff_a: ScalarFloat,
        coeff_c: ScalarFloat,
        use_follow: ScalarFloat,
    ) -> ScalarFloat:
        """Follow-the-silverback versus contest update, one gene at a time.

        Paper Eqs. 3-5: a gorilla either follows the silverback,
        $GX = (C * X_r + A * (X_i - X_silverback))$ (here ``X_r`` is the
        companion ``mates``), or contests him,
        $GX = X_i + A * (X_silverback - X_r)$. The phase is constant within
        a row, so the branch lives inside a ``@cm.vectorize``ufunc fed with
        column-broadcast `` A``/``C``/phase vectors.

        Args:
            x: current gorilla coordinate ``X_i``.
            silverback: troop-best coordinate ``X_silverback``.
            mates: random companion coordinate ``X_r``.
            coeff_a: coefficient ``A`` for this gorilla (row-constant).
            coeff_c: coefficient ``C`` for this gorilla (row-constant).
            use_follow: phase flag;``> 0.5`` follows the silverback.

        Returns:
            one candidate coordinate; call with arrays for a block."""
        if use_follow > 0.5:
            return coeff_c * mates + coeff_a * (x - silverback)
        return x + coeff_a * (silverback - mates)
