"""Tunicate swarm algorithm (TSA) operators.

Vectorized operators shared by every variant in this family."""

from typing import Annotated

import cmenpy as cm

from menzoo.operators import OperatorMixin
from menzoo.typing import ScalarFloat

__all__ = ["TunicateSwarmAlgorithmOperatorMixin"]


@cm.module
class TunicateSwarmAlgorithmOperatorMixin(OperatorMixin):
    """Vectorized operators shared by the tunicate swarm algorithm.

    Inheriting this mixin gives a template class the jet-propulsion move
    plus the global ``clip`` and ``bounds`` operators from
    [`OperatorMixin`][menzoo.operators.OperatorMixin].

    Attributes:
        SOCIAL_FORCE_MIN: lower end 1 of the social-force draw $M$, the
            paper's fixed range $[1, 4)$.
        SOCIAL_FORCE_MAX: upper end 4 of the social-force draw $M$.
        APPROACH_THRESHOLD: coin 0.5 selecting a toward-the-best versus
            away-from-the-best jet, Equation (3)."""

    #: Lower end 1 of the social-force draw M, fixed range [1, 4).
    SOCIAL_FORCE_MIN: cm.Constant[float, 1.0]
    #: Upper end 4 of the social-force draw M.
    SOCIAL_FORCE_MAX: cm.Constant[float, 4.0]
    #: Coin 0.5 selecting a toward-the-best versus away jet, Eq. (3).
    APPROACH_THRESHOLD: cm.Constant[float, 0.5]

    @cm.vectorize
    def swarm(
        gb: ScalarFloat,
        x: ScalarFloat,
        c2: ScalarFloat,
        avec: ScalarFloat,
        toward: Annotated[bool, cm.Scalar[bool]],
    ) -> ScalarFloat:
        """Jet-propel one tunicate gene toward or away from the best.

                With distance $d = |gb - c2 * x|$ the gene moves to
        ``gb + A * d`` when ``toward`` else ``gb - A * d``. Pure
                elementwise selection and arithmetic, hence ``@cm.vectorize``
                (``gb`` broadcasts along the gene axis as ``np.tile``).

                Args:
                    gb: global-best gene.
                    x: incumbent gene.
                    c2: second random coefficient for this gene.
                    avec: social-force coefficient for this gene.
                    toward: whether the jet propels toward the best.

                Returns:
                    the propelled gene."""
        dist = abs(gb - c2 * x)
        if toward:
            return gb + avec * dist
        return gb - avec * dist
