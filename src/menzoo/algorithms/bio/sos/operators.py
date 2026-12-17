"""Symbiotic organisms search (SOS) operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm
import numpy as np
from numpy.typing import NDArray

from menzoo.operators import OperatorMixin
from menzoo.typing import ScalarFloat

__all__ = ["SymbioticOrganismsSearchOperatorMixin"]


@cm.module
class SymbioticOrganismsSearchOperatorMixin(OperatorMixin):
    """Vectorized operators shared by the symbiotic organisms search.

    Inheriting this mixin gives a template class the mutualism and
    commensalism updates and the partner sampler, plus the global
    ``clip``,``bounds`` and ``greedy`` operators from
    [`OperatorMixin`][menzoo.operators.OperatorMixin].

    Attributes:
        COMMENSAL_SPAN: half-width 1 of the commensal random weight range
            $(-1, 1)$, Cheng & Prayogo (2014) commensalism phase."""

    #: Half-width 1 of the commensal random weight range (-1, 1).
    COMMENSAL_SPAN: cm.Constant[float, 1.0]

    @cm.vectorize
    def mutual(
        x: ScalarFloat,
        partner: ScalarFloat,
        gbest: ScalarFloat,
        bf: ScalarFloat,
        rvec: ScalarFloat,
    ) -> ScalarFloat:
        """Mutualism update through the mutual vector.

        $x' = x + r * (gbest - bf * (x + partner) / 2)$ with benefit
        factors ``bf`` typically one or two. Pure elementwise arithmetic,
        hence ``@cm.vectorize``;``gbest`` broadcasts along the gene axis
        and ``bf``/``rvec`` along the organism axis.

        Args:
            x: incumbent gene.
            partner: partner organism gene.
            gbest: global-best gene.
            bf: benefit factor for this organism.
            rvec: random weight for this organism.

        Returns:
            the updated gene."""
        return x + rvec * (gbest - bf * (x + partner) / 2.0)

    @cm.vectorize
    def commensal(
        x: ScalarFloat,
        partner: ScalarFloat,
        gbest: ScalarFloat,
        rvec: ScalarFloat,
    ) -> ScalarFloat:
        """Commensalism update: gain from the best, partner unaffected.

        $x' = x + r * (gbest - partner)$. Pure elementwise arithmetic,
        hence ``@cm.vectorize``(`` gbest``broadcasts along the gene axis).

        Args:
            x: incumbent gene.
            partner: partner organism gene.
            gbest: global-best gene.
            rvec: random weight for this gene.

        Returns:
            the updated gene."""
        return x + rvec * (gbest - partner)

    @staticmethod
    def partners(rng: np.random.Generator, n: int) -> NDArray[np.int64]:
        """Draw one distinct random partner index per organism.

        A plain helper (needs `` ctx.rng``): a uniform draw in
        $[0, n - 1)$ is shifted past ``i`` so no organism partners
        itself.

        Args:
            rng: the run's random generator (``ctx.rng``).
            n: number of organisms.

        Returns:
            partner indices, shape ``(n,)``."""
        out = np.empty(n, dtype=np.int64)
        for i in range(n):
            j = int(rng.integers(0, n - 1))
            out[i] = j if j < i else j + 1
        return out
