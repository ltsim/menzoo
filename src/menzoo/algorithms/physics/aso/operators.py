"""Atom search optimization (ASO) family operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm

from menzoo.operators import OperatorMixin
from menzoo.typing import ScalarFloat

__all__ = ["AtomSearchOptimizationOperatorMixin"]


@cm.module
class AtomSearchOptimizationOperatorMixin(OperatorMixin):
    """Vectorized operators shared by every atom search variant.

    Inheriting this mixin gives a template class the atomic motion math
    (`drift`,`velocity_update`) plus every global operator
    (``uniform``,``clip``,``greedy``, ...) from
    [`OperatorMixin`][menzoo.operators.OperatorMixin].

    Attributes:
        GRAVITY_DECAY: decay constant of the gravitational factor $G$ (Eq. 9).
        COMPRESSIBILITY_EXPONENT: exponent of the interaction strength $c$
            (Eq. 11).
        RS_MIN_BASE: base value of the geometric-constraint lower clamp ``rsmin``.
        RS_MIN_SWING: sine swing added to the lower clamp ``rsmin``.
        RS_MAX: upper clamp ``rsmax`` of the geometric constraint.
        LJ_REPULSION: Lennard-Jones repulsion exponent.
        LJ_ATTRACTION: Lennard-Jones attraction exponent."""

    #: Decay constant of $G = exp(-20 t)$ (paper Eq. 9).
    GRAVITY_DECAY: cm.Constant[float, 20.0]

    #: Exponent of the interaction strength $c = (1 - t)^3$ (paper Eq. 11).
    COMPRESSIBILITY_EXPONENT: cm.Constant[int, 3]

    #: Base value of ``rsmin = 1.1 + 0.1 sin(pi t / 2)``.
    RS_MIN_BASE: cm.Constant[float, 1.1]

    #: Sine swing of ``rsmin``.
    RS_MIN_SWING: cm.Constant[float, 0.1]

    #: Upper clamp ``rsmax = 1.24`` of the geometric constraint.
    RS_MAX: cm.Constant[float, 1.24]

    #: Lennard-Jones repulsion exponent in $12 inv^13 - 6 inv^7$.
    LJ_REPULSION: cm.Constant[int, 12]

    #: Lennard-Jones attraction exponent in $12 inv^13 - 6 inv^7$.
    LJ_ATTRACTION: cm.Constant[int, 6]

    @cm.vectorize
    def drift(
        x: ScalarFloat, vel: ScalarFloat, acc: ScalarFloat, u: ScalarFloat
    ) -> ScalarFloat:
        """Position drift $X' = X + (u V + A)$ (elementwise).

        The atom advances by one damped-velocity step: the stored
        velocity is relaxed by the uniform factor ``u`` then the
        acceleration is added (paper Eq. 10).

        Args:
            x: current coordinate.
            vel: current velocity component.
            acc: acceleration component.
            u: uniform damping draw in ``[0, 1]``.

        Returns:
            candidate coordinate."""
        return x + (u * vel + acc)

    @cm.vectorize
    def velocity_update(
        vel: ScalarFloat, acc: ScalarFloat, u: ScalarFloat
    ) -> ScalarFloat:
        """Store the updated velocity $V' = u V + A$ (elementwise).

        The same damped-velocity expression as`drift`, kept as
        the persistent state for the next epoch (paper Eq. 9).

        Args:
            vel: current velocity component.
            acc: acceleration component.
            u: uniform damping draw in ``[0, 1]``.

        Returns:
            updated velocity component."""
        return u * vel + acc
