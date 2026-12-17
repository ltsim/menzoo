"""Symbiotic organisms search (SOS).

Implements the symbiotic organisms search of Cheng & Prayogo (2014). Each
generation runs three phases population-wide: mutualism (both organisms
move toward the best through the mutual vector), commensalism (one gains
from the best, the partner is unaffected) and parasitism (a mutated
parasite challenges a random host). Every phase generates candidates that
replace their hosts greedily.

Model/metaphor
    Organisms in an ecosystem interact symbiotically: mutual benefit,
    one-sided benefit, and parasitic exploitation drive adaptation.

Balance
    The mutual vector and the decreasing sense of best-guided moves give
    exploitation, while the random commensal/parasitic draws keep
    exploration alive.

Operator inventory (family-specific):

* `mutual`
  — mutualism
  update through the mutual vector (``@cm.vectorize``).
* `commensal`
  —
  commensalism update (``@cm.vectorize``).
* `partners`
  — one distinct
  random partner per organism (``@staticmethod``).
*``clip``/``bounds``/``greedy``— inherited bound repair, bound
  expansion and elitist selection from
  [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference
    Cheng, M. Y., & Prayogo, D. (2014). Symbiotic organisms search.
    *Computers & Structures*, 139, 98-112."""

import cmenpy as cm
from cmenpy.context import Context

from menzoo.algorithms.bio.sos.operators import (
    SymbioticOrganismsSearchOperatorMixin,
)

__all__ = [
    "SymbioticOrganismsSearch",
    "SymbioticOrganismsSearchOperatorMixin",
]


@cm.template
class SymbioticOrganismsSearch(SymbioticOrganismsSearchOperatorMixin):
    """Symbiotic organisms search.

    Cheng, M. Y., & Prayogo, D. (2014). Symbiotic organisms search.
    *Computers & Structures*, 139, 98-112.

    The reference variant: phases run population-wide per epoch (mealpy
    updates agents sequentially in place), each followed by a greedy
    snapshot evaluation."""

    def initialize(self, ctx: Context) -> None:
        """Seed the organisms uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one symbiotic generation: mutualism, commensalism, parasitism.

        Pipeline: mutualism for each organism and its partner, greedily
        accept; greedily accept the co-mutualism updates; commensalism,
        greedily accept; then parasitism by mutating one random gene of a
        random host, greedily accept.

        Args:
            e: current epoch index (SOS is epoch-independent).
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        low, high = self.bounds(bounds)

        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        gbest = cm.cast(x[order[0]], dtype=float)
        js = self.partners(rng, n)
        bf = cm.cast(rng.integers(1, 3, n), dtype=float)
        bf2 = cm.cast(rng.integers(1, 3, n), dtype=float)
        xi = self.mutual(x, x[js], gbest, bf[:, None], rng.random(n)[:, None])

        xj = self.mutual(x[js], x, gbest, bf2[:, None], rng.random(n)[:, None])

        self.greedy(ctx.buff, pop, self.clip(xi, low, high), ctx.sense)
        x = cm.cast(pop.X[:n], float)
        aligned = cm.cast(x, dtype=float).copy()
        for i in range(n):
            aligned[int(js[i])] = xj[i]
        self.greedy(ctx.buff, pop, self.clip(aligned, low, high), ctx.sense)
        x = cm.cast(pop.X[:n], float)
        xc = self.commensal(
            x,
            x[js],
            gbest,
            rng.uniform(-self.COMMENSAL_SPAN, self.COMMENSAL_SPAN, (n, ndim)),
        )
        self.greedy(ctx.buff, pop, self.clip(xc, low, high), ctx.sense)

        x = cm.cast(pop.X[:n], float)
        js = self.partners(rng, n)
        parasite = cm.cast(x[js], dtype=float).copy()
        uni = rng.uniform(low, high, (n, ndim))
        dims = cm.cast(rng.integers(0, ndim, n))
        for i in range(n):
            parasite[i, int(dims[i])] = uni[i, int(dims[i])]
        self.greedy(ctx.buff, pop, self.clip(parasite, low, high), ctx.sense)
