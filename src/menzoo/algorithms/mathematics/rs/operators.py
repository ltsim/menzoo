"""Random search (RS) family operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm

from menzoo.operators import OperatorMixin

__all__ = ["RandomSearchOperatorMixin"]


@cm.module
class RandomSearchOperatorMixin(OperatorMixin):
    """Operator module for the random-search family.

    Random search needs no family-specific math: it draws uniform points
    with the inherited [`uniform`][menzoo.operators.uniform] operator and
    keeps the other global operators of
    [`OperatorMixin`][menzoo.operators.OperatorMixin]."""
