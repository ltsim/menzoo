"""Social spider algorithm (SSpiderA) family operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm

from menzoo.operators import OperatorMixin
from menzoo.typing import ScalarFloat

__all__ = ["SocialSpiderAlgorithmOperatorMixin"]


@cm.module
class SocialSpiderAlgorithmOperatorMixin(OperatorMixin):
    """Vectorized operators shared by the social spider algorithm.

        Inheriting this mixin gives a template class the vibration step
        (`vibrate`) plus every global operator (``uniform``,``bounds``,
    ``clip``,``greedy``, ...) from
        [`OperatorMixin`][menzoo.operators.OperatorMixin]."""

    @cm.vectorize
    def vibrate(
        x: ScalarFloat,
        best: ScalarFloat,
        r1: ScalarFloat,
        r_a: ScalarFloat,
        p_m: ScalarFloat,
        mut: ScalarFloat,
    ) -> ScalarFloat:
        """Vibration attraction to the best with mating perturbation.

                $step = r_a r1 (best - X)$; if $r1 < p_m$ a mating term
                $(mut - X) r1$ is added, and $X' = X + step$. Pure elementwise
                arithmetic with a per-element mating branch, so a
        ``@cm.vectorize``kernel.

                Args:
                    x: one spider coordinate.
                    best: best-spider coordinate.
                    r1: uniform draw for the step and the mating test.
                    r_a: vibration attenuation `` r_a``.
                    p_m: mating probability ``p_m``.
                    mut: random mate coordinate.

                Returns:
                    one candidate coordinate."""
        step = r_a * r1 * (best - x)
        if r1 < p_m:
            step = step + (mut - x) * r1
        return x + step
