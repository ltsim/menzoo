"""Pathfinder algorithm (PFA) family operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm

from menzoo.operators import OperatorMixin
from menzoo.typing import FloatMatrix, FloatVector, ScalarFloat

__all__ = ["PathfinderAlgorithmOperatorMixin"]


@cm.module
class PathfinderAlgorithmOperatorMixin(OperatorMixin):
    """Vectorized operators shared by every pathfinder optimizer.

        Inheriting this mixin gives a template class the follower update
        (`follow`) plus every global operator (``uniform``,``clip``,
    ``greedy``,``oppose``, ...) from
        [`OperatorMixin`][menzoo.operators.OperatorMixin].

    Attributes:
        PATHFINDER_SCALE: amplification of the pathfinder vibration step.
    """

    #: Factor ``2.0`` amplifying the pathfinder vibration step (Yapici &
    #: Cetinkaya 2019, pathfinder update equation).
    PATHFINDER_SCALE: cm.Constant[float, 2.0]

    @cm.vectorize
    def follow(
        x: FloatMatrix,
        pathfinder: FloatVector,
        alpha: ScalarFloat,
        beta: ScalarFloat,
        r1: FloatMatrix,
        r2: FloatMatrix,
        vib: FloatMatrix,
    ) -> ScalarFloat:
        """Follower update toward the pathfinder with a vibration term.

        For follower ``i`` and dimension ``j``:

        $X' = X + alpha * r1 * (pathfinder - X) + beta * r2 * vib$.

        Every gene depends only on the follower and pathfinder genes, its
        vibrations and the two scalar strengths, so a ``@cm.vectorize``
        kernel applies the update elementwise.

        Args:
            x: current positions ``(pop, ndim)``.
            pathfinder: pathfinder (best) position ``(ndim,)``.
            alpha: cognitive-step strength (scalar).
            beta: vibration-step strength (scalar).
            r1: first random matrix ``(pop, ndim)`` in ``[0, 1]``.
            r2: second random matrix ``(pop, ndim)`` in ``[0, 1]``.
            vib: decaying vibrations ``(pop, ndim)``.

        Returns:
            candidate positions ``(pop, ndim)``."""
        return float(x + alpha * r1 * (pathfinder - x) + beta * r2 * vib)
