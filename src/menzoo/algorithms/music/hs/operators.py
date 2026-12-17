"""Harmony search (HS) family operators.

Vectorized operators shared by every variant in this family."""

from typing import Annotated

import cmenpy as cm
import numpy as np
from numpy.typing import NDArray

from menzoo.operators import OperatorMixin
from menzoo.typing import ScalarFloat

__all__ = ["HarmonySearchOperatorMixin"]


@cm.module
class HarmonySearchOperatorMixin(OperatorMixin):
    """Vectorized operators shared by the harmony search variants.

        Inheriting this mixin gives a template class the harmony improvisation
        step (`improvise`) and the truncated-memory helper
        (`top_n`), plus every global operator (``uniform``,``clip``,
    ``bounds``, ...) from
        [`OperatorMixin`][menzoo.operators.OperatorMixin].

    Attributes:
        PITCH_WIDTH: reference pitch width of the jitter
        FRET_WIDTH_INIT: initial fret width of the developed variant
        FRET_DAMPING: damping applied to the fret width each epoch"""

    #: reference pitch width of the jitter.
    PITCH_WIDTH: cm.Constant[float, 0.01]
    #: initial fret width of the developed variant.
    FRET_WIDTH_INIT: cm.Constant[float, 0.0001]
    #: damping applied to the fret width each epoch.
    FRET_DAMPING: cm.Constant[float, 0.9995]

    @cm.vectorize
    def improvise(
        guide: ScalarFloat,
        fresh: ScalarFloat,
        jitter: ScalarFloat,
        take_memory: Annotated[bool, cm.Scalar[bool]],
        take_pitch: Annotated[bool, cm.Scalar[bool]],
    ) -> ScalarFloat:
        """Improvise one gene from memory consideration and pitch adjustment.

        $v = guide$ when ``take_memory`` else the fresh uniform draw;
        then ``v += jitter`` when ``take_pitch``. Pure elementwise
        selection and arithmetic, hence ``@cm.vectorize``.

        Args:
            guide: memory-consideration gene (a memory member or best).
            fresh: uniform random gene.
            jitter: pitch-adjustment offset for this gene.
            take_memory: whether memory consideration is used here.
            take_pitch: whether pitch adjustment is applied here.

        Returns:
            the improvised gene."""
        v = guide if take_memory else fresh
        if take_pitch:
            v = v + jitter
        return v

    @staticmethod
    def top_n(
        x: NDArray[np.float64],
        f: NDArray[np.float64],
        n: int,
        sense: str,
    ) -> NDArray[np.float64]:
        """Return the ``n`` best rows of ``x`` according to ``sense``.

                A plain helper (not a kernel): it sorts by fitness under the run's
        ``sense`` and keeps the head, the truncation step of the merged
                memory-plus-candidates pool.

                Args:
                    x: candidate matrix ``(m, ndim)``.
                    f: fitness values ``(m,)``.
                    n: number of rows to keep.
                    sense:``"min"``or``"max"``(`` ctx.sense``).

                Returns:
                    the ``n`` best rows, shape ``(n, ndim)``."""
        order = np.argsort(OperatorMixin.cost(f, sense), kind="stable")  # ty: ignore[invalid-argument-type]
        return np.asarray(x[order[:n]])
