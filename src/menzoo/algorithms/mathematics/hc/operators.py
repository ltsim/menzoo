"""Hill climbing (HC) family operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm
import numpy as np
from numpy.typing import NDArray

from menzoo.operators import OperatorMixin
from menzoo.typing import ScalarFloat

__all__ = ["HillClimbingOperatorMixin"]


@cm.module
class HillClimbingOperatorMixin(OperatorMixin):
    """Vectorized operators for the hill-climbing family.

    Inheriting this mixin gives a template class the neighbour offset
    (`offset`) and the chunked scorer/selector
    (`evaluate`,`select`), plus every global operator
    (``greedy``,``clip``, ...) from
    [`OperatorMixin`][menzoo.operators.OperatorMixin].

    Attributes:
        STEP_DECAY: exponential decay rate of the climbing step"""

    #: exponential decay rate of the climbing step.
    STEP_DECAY: cm.Constant[float, 2.0]

    @cm.vectorize
    def offset(centre: ScalarFloat, span: ScalarFloat) -> ScalarFloat:
        """Offset one gene by a sampled step:``centre + span``.

        Pure elementwise math, so a ``@cm.vectorize``ufunc: the caller
        draws the full offset matrix and passes the broadcast centres.

        Args:
            centre: base gene value.
            span: sampled offset for this gene.

        Returns:
            the neighbouring gene value."""
        return centre + span

    @staticmethod
    def evaluate(
        buff: cm.KernelBuffer, candidates: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Score an arbitrary row block in population-sized chunks.

        A plain helper (not a kernel): ``self.score`` runs batch by batch.

        Args:
            buff: the live kernel buffer (`` ctx.buff``).
            candidates:``(m, ndim)`` block of positions.

        Returns:
            fitness array of shape ``(m,)``."""
        candidates = np.asarray(candidates, dtype=float)
        n = cm.PopulationSwarm(buff).size
        fits = np.empty(candidates.shape[0], dtype=float)
        for s in range(0, candidates.shape[0], n):
            chunk = candidates[s : s + n]
            m = chunk.shape[0]
            fits[s : s + m] = np.asarray(OperatorMixin.score(buff, chunk))
        return fits

    @staticmethod
    def select(
        buff: cm.KernelBuffer,
        pop: cm.PopulationSwarm,
        candidates: NDArray[np.float64],
        sense: str,
    ) -> None:
        """Score ``candidates`` and keep the best population against ``pop``.

                A plain helper (not a kernel). When more than a population of
                neighbours was sampled, the ``n`` fittest are first reduced by
        `evaluate`; the survivors then go through the shared
                elitist [`greedy`][menzoo.operators.greedy].

                Args:
                    buff: the live kernel buffer (``ctx.buff``).
                    pop: swarm handle over ``buff``.
                    candidates:``(m, ndim)`` neighbour block,``m`` any size.
                    sense:``"min"``or``"max"``(`` ctx.sense``)."""
        candidates = np.asarray(candidates, dtype=float)
        n = pop.size
        if candidates.shape[0] > n:
            fits = HillClimbingOperatorMixin.evaluate(buff, candidates)
            order = np.argsort(OperatorMixin.cost(fits, sense), kind="stable")  # ty: ignore[invalid-argument-type]
            candidates = np.asarray(candidates[order[:n]])
        else:
            candidates = np.asarray(candidates[:n])
        OperatorMixin.greedy(buff, pop, candidates, sense)  # ty: ignore[invalid-argument-type]
