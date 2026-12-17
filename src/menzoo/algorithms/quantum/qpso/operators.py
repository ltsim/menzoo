"""Quantum-behaved particle swarm optimization (QPSO) family operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm
import numpy as np

from menzoo.operators import OperatorMixin
from menzoo.typing import ScalarFloat

__all__ = ["QuantumBehavedParticleSwarmOptimizationOperatorMixin"]


@cm.module
class QuantumBehavedParticleSwarmOptimizationOperatorMixin(OperatorMixin):
    r"""Vectorized operators for the quantum-behaved PSO family.

    Inheriting this mixin gives a template class the quantum-behaved
    position sample (`sample`) plus every global operator
    (``greedy``,``clip``,``bounds``,``uniform``, ...)
    from [`OperatorMixin`][menzoo.operators.OperatorMixin].

    Attributes:
        BETA_DECAY: linear decay rate of the contraction factor
        SIGN_COIN: fair coin selecting the $\pm$ sign"""

    #: linear decay rate of the contraction factor.
    BETA_DECAY: cm.Constant[float, 0.5]
    #: fair coin selecting the $\pm$ sign.
    SIGN_COIN: cm.Constant[float, 0.5]

    @cm.vectorize
    def sample(
        x: ScalarFloat,
        attract: ScalarFloat,
        mbest: ScalarFloat,
        u: ScalarFloat,
        sign: ScalarFloat,
        beta: ScalarFloat,
    ) -> ScalarFloat:
        """Quantum-behaved position sample around an attractor.

        $x' = attract +- beta |mbest - x| ln(1 / u)$ (Sun et al.): the
        logarithmic distance term gives the quantum wave-function spread
        and ``sign`` picks the branch per gene. Every output gene depends
        only on the matching input genes, so it is a ``@cm.vectorize``
        kernel (scalar in, scalar out).

        Args:
            x: current gene value.
            attract: attractor gene $p = phi pbest + (1 - phi) gbest$.
            mbest: mean-best gene ``mbest``.
            u: uniform draw in ``(0, 1)`` for this gene.
            sign: branch sign $+1$ or $-1$ for this gene.
            beta: contraction-expansion coefficient ``beta``.

        Returns:
            the sampled gene value."""
        return float(attract + sign * beta * abs(mbest - x) * np.log(1.0 / (u + 1e-12)))
