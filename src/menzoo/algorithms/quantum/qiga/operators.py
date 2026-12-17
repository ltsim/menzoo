"""Quantum-inspired genetic algorithm (QIGA) family operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm

from menzoo.algorithms.quantum.qga.operators import (
    QuantumGeneticAlgorithmOperatorMixin,
)

__all__ = ["QuantumInspiredGeneticAlgorithmOperatorMixin"]


@cm.module
class QuantumInspiredGeneticAlgorithmOperatorMixin(
    QuantumGeneticAlgorithmOperatorMixin
):
    """Operators for the dynamic quantum-inspired genetic algorithm.

    Inheriting this mixin gives a template class the quantum rotation gate
    (`rotate`
      ) plus the dynamic
    rotation-step schedule (`decay`), which is the only addition of
    this family, and every global operator from
    [`OperatorMixin`][menzoo.operators.OperatorMixin].

    Attributes:
        DECAY: rate of the dynamic rotation-step decay"""

    #: rate of the dynamic rotation-step decay.
    DECAY: cm.Constant[float, 0.5]

    @staticmethod
    def decay(rotation_angle: float, t: float) -> float:
        """Dynamic rotation step $rotation_angle (1 - t / 2)$.

        A plain helper (not a kernel): the shrink factor is a single
        scalar computed once per epoch in Python and then passed to the
        compiled rotation gate, so no vectorized kernel is warranted.

        Args:
            rotation_angle: base rotation step ``delta``.
            t: normalized run progress ``e / epochs`` in ``[0, 1]``.

        Returns:
            the decayed rotation step for this epoch."""
        return float(
            rotation_angle
            * (1.0 - QuantumInspiredGeneticAlgorithmOperatorMixin.DECAY * t)
        )
