"""Horse herd optimization algorithm (HHOA) family operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm

from menzoo.operators import OperatorMixin
from menzoo.typing import FloatMatrix, FloatVector, ScalarFloat

__all__ = ["HorseHerdOptimizationAlgorithmOperatorMixin"]


@cm.module
class HorseHerdOptimizationAlgorithmOperatorMixin(OperatorMixin):
    """Vectorized operators shared by the horse herd optimizer.

        Inheriting this mixin gives a template class the herd velocity blend
        (`herd`) plus every global operator (``uniform``,``clip``,
    ``greedy``,``oppose``, ...) from
        [`OperatorMixin`][menzoo.operators.OperatorMixin].

    Attributes:
        GRAZE_WEIGHTS: grazing weight per age class.
        HIERARCHY_WEIGHTS: hierarchy weight per age class.
        GRAZE_FACTOR: multiplier of the grazing displacement.
        HIERARCHY_FACTOR: multiplier of the hierarchy displacement.
        SOCIAL_FACTOR: multiplier of the sociability displacement.
    """

    #: Grazing weight by age class, youngest first
    #: (MiarNaeimi et al. 2021, age-class table).
    GRAZE_WEIGHTS: cm.Constant[tuple[float, ...], (0.9, 0.6, 0.3, 0.1)]

    #: Hierarchy weight by age class, youngest first
    #: (MiarNaeimi et al. 2021, age-class table).
    HIERARCHY_WEIGHTS: cm.Constant[tuple[float, ...], (0.1, 0.3, 0.6, 0.9)]

    #: Multiplier ``0.1`` of the grazing displacement
    #: (MiarNaeimi et al. 2021, Eq. 4).
    GRAZE_FACTOR: cm.Constant[float, 0.1]

    #: Multiplier ``0.4`` of the hierarchy displacement
    #: (MiarNaeimi et al. 2021, Eq. 5).
    HIERARCHY_FACTOR: cm.Constant[float, 0.4]

    #: Multiplier ``0.2`` of the sociability displacement
    #: (MiarNaeimi et al. 2021, Eq. 6).
    SOCIAL_FACTOR: cm.Constant[float, 0.2]

    @cm.vectorize
    def herd(
        x: FloatMatrix,
        best: FloatVector,
        worst: FloatVector,
        mean: FloatVector,
        vel: FloatMatrix,
        w_graze: ScalarFloat,
        w_hier: ScalarFloat,
        w_soc: ScalarFloat,
        w_imit: ScalarFloat,
        w_def: ScalarFloat,
        w_roam: ScalarFloat,
        r: FloatMatrix,
    ) -> ScalarFloat:
        """Six-behaviour horse herd velocity blend.

        With random ``r`` the candidate is

        $X' = X + V
              + w_graze * r * (X - mean)
              + w_hier * (best - X)
              + w_soc * (mean - X)
              + w_imit * (best - X) / 2
              + w_def * (X - worst) / 5
              + w_roam * r * X / 20$.

        Every term is a scalar function of the current gene, the
        per-dimension anchors (``best``,``worst``,``mean``) and the
        scalar behaviour weights, so a ``@cm.vectorize``kernel applies
        the formula elementwise over the herd block.

        Args:
            x: current positions `` (pop, ndim)``.
            best: best herd position ``(ndim,)``.
            worst: worst herd position ``(ndim,)``.
            mean: herd mean position ``(ndim,)``.
            vel: damped herd velocities ``(pop, ndim)``.
            w_graze: grazing weight (scalar).
            w_hier: hierarchy weight (scalar).
            w_soc: sociability weight (scalar).
            w_imit: imitation weight (scalar).
            w_def: defence weight (scalar).
            w_roam: roaming weight (scalar).
            r: random matrix ``(pop, ndim)`` in $[-1, 1]$.

        Returns:
            candidate positions ``(pop, ndim)``."""
        graze = w_graze * r * (x - mean)
        hier = w_hier * (best - x)
        soc = w_soc * (mean - x)
        imit = w_imit * (best - x) * 0.5
        defe = w_def * (x - worst) * 0.2
        roam = w_roam * r * x * 0.05
        return float(x + vel + graze + hier + soc + imit + defe + roam)
