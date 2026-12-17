"""Bird swarm algorithm (BSA) family operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm

from menzoo.operators import OperatorMixin
from menzoo.typing import ScalarFloat

__all__ = ["BirdSwarmAlgorithmOperatorMixin"]


@cm.module
class BirdSwarmAlgorithmOperatorMixin(OperatorMixin):
    """Vectorized operators shared by the bird swarm algorithm.

    Inheriting this mixin gives a template class the foraging
    (`bsa_forage`) and vigilance (`bsa_vigilance`) updates, plus
    every global operator (``greedy``,``clip``,``uniform``,``bounds``, ...)
    from [`OperatorMixin`][menzoo.operators.OperatorMixin].

    Attributes:
        BEHAVIOUR_COIN: coin choosing foraging over flight"""

    #: coin choosing foraging over flight.
    BEHAVIOUR_COIN: cm.Constant[float, 0.5]

    @cm.vectorize
    def bsa_forage(
        x: ScalarFloat,
        best: ScalarFloat,
        mate: ScalarFloat,
        c1: ScalarFloat,
        c2: ScalarFloat,
        r1: ScalarFloat,
        r2: ScalarFloat,
    ) -> ScalarFloat:
        """Foraging update $x + c1 r1 (best - x) + c2 r2 (mate - x)$.

        Paper Eq. 3: a bird blends its own experience (the flock best) with
        social information from a companion. Pure per-element arithmetic with
        the shared ``best`` broadcast over rows and the per-bird ``r1``/``r2``
        broadcast over columns, so a ``@cm.vectorize``ufunc.

        Args:
            x: current coordinate.
            best: flock-best coordinate (broadcast over rows).
            mate: companion coordinate (same shape).
            c1: cognitive foraging weight.
            c2: social foraging weight.
            r1: random weight for this bird (row-constant).
            r2: random weight for this bird (row-constant).

        Returns:
            one candidate coordinate; call with arrays for a block."""
        return x + c1 * r1 * (best - x) + c2 * r2 * (mate - x)

    @cm.vectorize
    def bsa_vigilance(
        x: ScalarFloat,
        mean: ScalarFloat,
        mate: ScalarFloat,
        a1: ScalarFloat,
        a2: ScalarFloat,
        rnd: ScalarFloat,
    ) -> ScalarFloat:
        """Vigilance update $x + a1 rnd (mean - x) + a2 (rnd - 1/2) (mate - x)$.

                Paper Eq. 4: a vigilant bird is drawn toward the flock centre while a
                signed random term lets it approach or avoid a companion. Pure
                per-element arithmetic with the shared `` mean``broadcast over rows
                and the per-bird `` rnd``broadcast over columns, so a
        ``@cm.vectorize`` ufunc.

                Args:
                    x: current coordinate.
                    mean: flock-mean coordinate (broadcast over rows).
                    mate: companion coordinate (same shape).
                    a1: centre-attraction weight.
                    a2: companion-attraction weight.
                    rnd: random weight for this bird (row-constant).

                Returns:
                    one candidate coordinate; call with arrays for a block."""
        return x + a1 * rnd * (mean - x) + a2 * (rnd - 0.5) * (mate - x)
