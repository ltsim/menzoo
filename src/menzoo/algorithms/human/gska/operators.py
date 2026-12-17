"""Gaining-sharing knowledge based algorithm (GSKA) family operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm
import numpy as np

from menzoo.operators import OperatorMixin
from menzoo.typing import ScalarFloat

__all__ = ["GainingSharingKnowledgeBasedAlgorithmOperatorMixin"]


@cm.module
class GainingSharingKnowledgeBasedAlgorithmOperatorMixin(OperatorMixin):
    """Vectorized operators for the gaining-sharing knowledge optimizers.

        Inheriting this mixin gives a template class the knowledge-sharing step
        (`share`) plus every global operator (``greedy``,``clip``,
    ``bounds``,``uniform``, ...) from
        [`OperatorMixin`][menzoo.operators.OperatorMixin].

    Attributes:
        KNOWLEDGE_FACTOR: full-share knowledge factor of the developed variant"""

    #: full-share knowledge factor of the developed variant.
    KNOWLEDGE_FACTOR: cm.Constant[float, 1.0]

    @cm.vectorize
    def share(
        x: ScalarFloat,
        guide: ScalarFloat,
        rand: ScalarFloat,
        kf: ScalarFloat,
    ) -> ScalarFloat:
        """Knowledge-sharing step $x + kf * rand * (guide - x)$, one gene.

                A learner moves a random fraction of the distance toward its guide
                (a neighbour, a random individual or the global best) scaled by the
                knowledge factor ``kf``. Pure per-element arithmetic, so a
        ``@cm.vectorize``ufunc.

                Args:
                    x: current coordinate.
                    guide: guide coordinate (same shape).
                    rand: per-gene uniform draw (same shape).
                    kf: knowledge factor scaling the move.

                Returns:
                    one updated coordinate; call with arrays for a block."""
        return x + kf * rand * (guide - x)

    @staticmethod
    def senior_neighbours(r: int, n: int) -> tuple[int, int]:
        """Return the previous/next senior indices of learner `` r``.

                A plain helper (no RNG): the wrapped neighbourhood used by both
                variants when a senior gains knowledge from its neighbours.

                Args:
                    r: learner rank in the fitness-sorted order.
                    n: population size.

                Returns:
        ``(previ, nexti)`` neighbour ranks."""
        if r == 0:
            return r + 2, r + 1
        if r == n - 1:
            return r - 2, r - 1
        return r - 1, r + 1

    @staticmethod
    def random_unrelated(
        rng: np.random.Generator, n: int, exclude: tuple[int, ...]
    ) -> int:
        """Draw a rank uniformly from ``[0, n)``excluding `` exclude``.

        A plain helper (the draw needs ``ctx.rng``); the pool always keeps
        at least one candidate because ``exclude`` never covers ``[0, n)``.

        Args:
            rng: the run's random generator (``ctx.rng``).
            n: population size.
            exclude: ranks that must not be drawn.

        Returns:
            the drawn rank."""
        pool = [k for k in range(n) if k not in exclude]
        return int(rng.choice(pool))
