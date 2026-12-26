"""Virus colony search (VCS) family operators.

Vectorized operators shared by every variant in this family."""

import math
from typing import Annotated

import cmenpy as cm
import numpy as np
from numpy.typing import NDArray

from menzoo.operators import OperatorMixin
from menzoo.typing import ScalarFloat

__all__ = ["VirusColonySearchOperatorMixin"]


@cm.module
class VirusColonySearchOperatorMixin(OperatorMixin):
    """Vectorized operators shared by every VCS variant.

        Inheriting this mixin gives a template class the diffusion and immune
        steps plus the colony-mean helper, and the global ``clip``,
    ``bounds`` and ``greedy`` operators from
        [`OperatorMixin`][menzoo.operators.OperatorMixin]."""

    @cm.vectorize
    def diffuse(
        gbest: ScalarFloat,
        x: ScalarFloat,
        sig: ScalarFloat,
        u1: ScalarFloat,
        u2: ScalarFloat,
        z: ScalarFloat,
    ) -> ScalarFloat:
        """Diffuse one virus gene around the best colony member.

        With $s = |sig|$ the Gaussian term is ``gbest + s * z`` and the
        update is $gbest + s * z + u1 * gbest - u2 * x$. Pure elementwise
        arithmetic, hence ``@cm.vectorize``;``gbest`` broadcasts along the
        gene axis and ``u1``/``u2`` along the colony axis.

        Args:
            gbest: global-best gene.
            x: incumbent gene.
            sig: diffusion scale for this gene.
            u1: first random weight for this colony member.
            u2: second random weight for this colony member.
            z: standard-normal diffusion sample for this gene.

        Returns:
            the diffused gene."""
        s = sig if sig >= 0.0 else -sig
        return gbest + s * z + u1 * gbest - u2 * x

    @cm.vectorize
    def immune(
        x: ScalarFloat,
        xa: ScalarFloat,
        xb: ScalarFloat,
        uvec: ScalarFloat,
        pick: Annotated[bool, cm.Scalar[bool]],
    ) -> ScalarFloat:
        """Immune-response crossover of one gene with random members.

        Keeps ``x`` when ``pick`` is set, otherwise recomputes
        $xa - (xb - x) * uvec$. Pure elementwise selection and
        arithmetic, hence ``@cm.vectorize``(`` uvec``broadcasts along the
        gene axis).

        Args:
            x: incumbent gene.
            xa: first random member gene.
            xb: second random member gene.
            uvec: random weight for this gene.
            pick: whether the gene is kept unchanged.

        Returns:
            the recombined gene."""
        if pick:
            return x
        return xa - (xb - x) * uvec

    @staticmethod
    def xmean(sorted_x: NDArray[np.float64], n_best: int) -> NDArray[np.float64]:
        """Return the log-weighted mean of the `` n_best``best members.

        A plain helper: $w = (log1p(n_best + 1) / factor) / n_best$ with
        $factor = n_best * log1p(n_best + 1) - log1p(n_best!)$, applied
        to the sum of the best rows.

        Args:
            sorted_x: colony positions best-first, shape `` (pop, ndim)``.
            n_best: number of best members to average.

        Returns:
            weighted mean position, shape ``(ndim,)``."""
        n_best = max(1, min(n_best, sorted_x.shape[0]))
        factor = n_best * math.log1p(n_best + 1) - float(
            np.logaddexp(0.0, math.lgamma(n_best + 1))
        )
        w = (math.log1p(n_best + 1) / (factor + 1e-12)) / n_best
        return np.asarray(w * np.sum(sorted_x[:n_best], axis=0), dtype=float)
