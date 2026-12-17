"""Marine predators algorithm (MPA) family operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm

from menzoo.operators import OperatorMixin
from menzoo.typing import ScalarFloat

__all__ = ["MarinePredatorsAlgorithmOperatorMixin"]


@cm.module
class MarinePredatorsAlgorithmOperatorMixin(OperatorMixin):
    """Vectorized operators shared by every marine predators optimizer.

        Inheriting this mixin gives a template class the predator move
        (`forage`) plus every global operator (``uniform``,``clip``,
    ``greedy``,``levy``, ...) from
        [`OperatorMixin`][menzoo.operators.OperatorMixin].

    Attributes:
        CF_EXPONENT: exponent multiplying ``t`` in the adaptive step size.
        PHASE_ONE_END: end of the Brownian predator phase.
        PHASE_TWO_END: end of the mixed phase.
        LEVY_STEP_SCALE: scale of the Mantegna Levy prey step.
    """

    #: Exponent ``2.0`` multiplying ``t`` in the step size $CF$ (Faramarzi
    #: et al. 2020, Eq. 6).
    CF_EXPONENT: cm.Constant[float, 2.0]

    #: End ``1/3`` of the first velocity-ratio phase (Faramarzi et al.
    #: 2020, phase schedule).
    PHASE_ONE_END: cm.Constant[float, 1.0 / 3.0]

    #: End ``2/3`` of the second velocity-ratio phase (Faramarzi et al.
    #: 2020, phase schedule).
    PHASE_TWO_END: cm.Constant[float, 2.0 / 3.0]

    #: Scale ``0.05`` of the Mantegna Levy prey step (Faramarzi et al.
    #: 2020, Eq. 5).
    LEVY_STEP_SCALE: cm.Constant[float, 0.05]

    @cm.vectorize
    def forage(
        base: ScalarFloat,
        step: ScalarFloat,
        scale: ScalarFloat,
    ) -> ScalarFloat:
        """Memory-less predator move $X' = base + scale * step$.

        The three velocity-ratio phases all reduce to a base position
        (the predator itself or the elite) plus a scaled movement step.
        Every gene depends only on its own base, step and scale genes, so
        a ``@cm.vectorize``kernel applies the blend elementwise.

        Args:
            base: base positions `` (pop, ndim)``(self or elite).
            step: movement step `` (pop, ndim)``.
            scale: per-gene scale ``(pop, ndim)``.

        Returns:
            candidate positions ``(pop, ndim)``."""
        return float(base + scale * step)
