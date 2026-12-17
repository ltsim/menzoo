"""African vultures optimization algorithm (AVOA) family operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm

from menzoo.operators import OperatorMixin
from menzoo.typing import ScalarFloat

__all__ = ["AfricanVulturesOptimizationAlgorithmOperatorMixin"]


@cm.module
class AfricanVulturesOptimizationAlgorithmOperatorMixin(OperatorMixin):
    """Vectorized operators shared by the African vultures optimizer.

        Inheriting this mixin gives a template class the vulture update
        (`avoa_step`) plus every global operator (``greedy``,``clip``,
    ``levy``,``uniform``,``bounds``, ...) from
        [`OperatorMixin`][menzoo.operators.OperatorMixin].

        Attributes:
            HUNGER_SCALE: coefficient of the starvation rate
                $F = (2r + 1)(1 - t) + t$ (paper Eq. 4)."""

    #: Coefficient of the starvation rate $F = (2r + 1)(1 - t) + t$
    #: (paper Eq. 4).
    HUNGER_SCALE: cm.Constant[float, 2.0]

    @cm.vectorize
    def avoa_step(
        x: ScalarFloat,
        guide: ScalarFloat,
        hunger: ScalarFloat,
        coef: ScalarFloat,
        levy: ScalarFloat,
        siege: ScalarFloat,
    ) -> ScalarFloat:
        """Siege flight versus Levy-rotated approach to a guide, one gene.

                Paper Eqs. 10-11: a vulture within a distance ``|guide - x|``of its
                guide either sieges,`` guide - F |guide - x| coef``, or rotates
                around it with a Levy step, $guide - |guide - x| L / 2$. The phase
                is constant within a row, so the branch lives inside a
        ``@cm.vectorize``ufunc fed with column-broadcast `` F``/``coef``/
        ``siege`` vectors.

                Args:
                    x: current vulture coordinate.
                    guide: chosen guide coordinate (same shape).
                    hunger: starvation rate ``F`` for this vulture (row-constant).
                    coef: siege coefficient ``coef`` for this vulture (row-const).
                    levy: Levy step ``L`` for this vulture and dimension.
                    siege: phase flag;``> 0.5`` selects the siege flight.

                Returns:
                    one candidate coordinate; call with arrays for a block."""
        dist = abs(guide - x)
        if siege > 0.5:
            return guide - hunger * dist * coef
        return guide - dist * levy * 0.5
