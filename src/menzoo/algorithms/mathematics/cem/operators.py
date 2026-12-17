"""Cross-entropy method (CEM) family operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm

from menzoo.operators import OperatorMixin
from menzoo.typing import ScalarFloat

__all__ = ["CrossEntropyMethodOperatorMixin"]


@cm.module
class CrossEntropyMethodOperatorMixin(OperatorMixin):
    """Vectorized operators for the cross-entropy method.

        Inheriting this mixin gives a template class the Gaussian resampling
        operator (`gaussian`) plus every global operator (``greedy``,
    ``clip``, ...) from
        [`OperatorMixin`][menzoo.operators.OperatorMixin]."""

    @cm.vectorize
    def gaussian(mean: ScalarFloat, stdev: ScalarFloat, z: ScalarFloat) -> ScalarFloat:
        """Resample one gene from ``N(mean, stdev)`` as ``mean + stdev * z``.

        Pure elementwise math, so a ``@cm.vectorize``ufunc: the caller
        draws the standard normal `` z`` and passes the broadcast mean and
        standard-deviation matrices.

        Args:
            mean: distribution mean for this gene.
            stdev: distribution standard deviation for this gene.
            z: standard normal draw for this gene.

        Returns:
            the resampled gene value."""
        return mean + stdev * z
