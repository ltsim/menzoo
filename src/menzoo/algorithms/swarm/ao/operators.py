"""Aquila optimizer (AO) family operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm

from menzoo.operators import OperatorMixin
from menzoo.typing import ScalarFloat

__all__ = ["AquilaOptimizerOperatorMixin"]


@cm.module
class AquilaOptimizerOperatorMixin(OperatorMixin):
    """Vectorized operators shared by the Aquila optimizer variants.

        Inheriting this mixin gives a template class the exploration blend
        (`ao_blend`) and the exploitation step (`ao_exploit`), plus
        every global operator (``greedy``,``clip``,``levy``,``uniform``,
    ``bounds``, ...) from
        [`OperatorMixin`][menzoo.operators.OperatorMixin].

    Attributes:
        STEP_RATE: base rate of the aquila step coefficients
        SMALL_STEP_SCALE: scale of the small-step coefficient
        WIDE_STEP_SCALE: scale of the wide-step coefficient
        PHASE_BOUNDARY: progress split of the two phases"""

    #: base rate of the aquila step coefficients.
    STEP_RATE: cm.Constant[float, 0.1]
    #: scale of the small-step coefficient.
    SMALL_STEP_SCALE: cm.Constant[float, 10.0]
    #: scale of the wide-step coefficient.
    WIDE_STEP_SCALE: cm.Constant[float, 2.0]
    #: progress split of the two phases.
    PHASE_BOUNDARY: cm.Constant[float, 0.5]

    @cm.vectorize
    def ao_blend(
        best: ScalarFloat,
        mean: ScalarFloat,
        coef: ScalarFloat,
        levy: ScalarFloat,
    ) -> ScalarFloat:
        """Exploration blend $best (1 - coef) + (mean - best) coef + 0.1 L$.

        Paper Eqs. 3-4 (expanded-exploration and narrowed-exploration): the
        candidate interpolates between the best solution and the population
        mean, then takes a scaled Levy step. Pure per-element arithmetic with
        the shared ``best``/``mean`` broadcast over rows and ``coef`` over
        columns, so a ``@cm.vectorize``ufunc.

        Args:
            best: best-solution coordinate (broadcast over rows).
            mean: population-mean coordinate (broadcast over rows).
            coef: interpolation weight for this eagle (row-constant).
            levy: scaled Levy step for this eagle and dimension.

        Returns:
            one candidate coordinate; call with arrays for a block."""
        return best * (1.0 - coef) + (mean - best) * coef + levy * 0.1

    @cm.vectorize
    def ao_exploit(
        x: ScalarFloat,
        best: ScalarFloat,
        coef: ScalarFloat,
        rand_step: ScalarFloat,
    ) -> ScalarFloat:
        """Exploitation step `` best - coef x + rand_step``.

        Paper Eqs. 5-6 (low flight and walking-and-grabbing): the eagle dives
        toward the best solution from its current position, perturbed by a
        random step. Pure per-element arithmetic, so a ``@cm.vectorize``
        ufunc with the shared ``best`` broadcast over rows.

        Args:
            x: current coordinate.
            best: best-solution coordinate (broadcast over rows).
            coef: approach weight for this eagle (row-constant).
            rand_step: random perturbation for this eagle and dimension.

        Returns:
            one candidate coordinate; call with arrays for a block."""
        return best - coef * x + rand_step
