"""Bees algorithm (BeesA) family.

Models the foraging of a honey bee colony after Pham et al.: the best
"elite" sites and a set of "selected" sites each recruit a number of
foragers for a neighbourhood search, while the remaining bees scout
randomly. The metaphor is elite-site recruitment; the balance is the search
radius, which shrinks over the run (exploitation) while scouting keeps the
colony exploring new sites.

Operator inventory (all vectorized):

* `beesa_search`
  -- neighbourhood search
  around recruited sites (``@cm.vectorize``).
*``greedy``/``clip``/``uniform``/``bounds``-- inherited elitist
  selection, bound repair, seeding and bound expansion from
  [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference: Pham, D. T., et al. (2005). The bees algorithm. Technical Report,
Cardiff University."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.swarm.beesa.operators import (
    BeesAlgorithmOperatorMixin,
)
from menzoo.algorithms.swarm.beesa.probbeesa import (
    ProbabilisticBeesAlgorithm,
)

__all__ = [
    "BeesAlgorithm",
    "BeesAlgorithmOperatorMixin",
    "ProbabilisticBeesAlgorithm",
]


@cm.template
class BeesAlgorithm(BeesAlgorithmOperatorMixin):
    """Bees algorithm (BeesA).

    Pham, D. T., et al. (2005). The bees algorithm. Technical Report,
    Cardiff University. Elite and selected sites recruit foragers for
    neighbourhood search; the rest scout randomly.

    Attributes:
        n_elite: number of elite sites.
        n_selected: number of additional selected sites.
        n_bees_elite: foragers recruited per elite site.
        n_bees_selected: foragers recruited per selected site.
        radius: initial neighbourhood-search radius."""

    n_elite: cm.Argument[int, (1, 20), 2]
    n_selected: cm.Argument[int, (1, 50), 3]
    n_bees_elite: cm.Argument[int, (1, 50), 4]
    n_bees_selected: cm.Argument[int, (1, 50), 2]
    radius: cm.Argument[float, (0.01, 5.0), 0.5]

    def initialize(self, ctx: Context) -> None:
        """Seed the colony uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one BeesA epoch: recruit, search, accept.

                Pipeline: pick elite and selected sites from the ranked colony, send
        ``n_bees_elite``/``n_bees_selected`` foragers to each with a shrinking
        radius, move each site to its best forager when it improves, and send
        the remaining bees to random positions.

        Args:
                    e: current epoch index (sets the search radius).
                    ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        n_el = min(int(self.n_elite), n)
        n_sel = min(int(self.n_elite) + int(self.n_selected), n)
        n_be_el = int(self.n_bees_elite)
        n_be_sel = int(self.n_bees_selected)
        elite = x[order[:n_el]]
        selected = x[order[n_el:n_sel]]
        shrink = 1.0 - self.RADIUS_SHRINK * e / ctx.epochs
        rows = []
        spreads = []
        rows.append(np.repeat(elite, n_be_el, axis=0))
        spreads.append(np.full(n_el * n_be_el, float(self.radius) * shrink))
        if selected.shape[0] > 0:
            rows.append(np.repeat(selected, n_be_sel, axis=0))
            spreads.append(
                np.full(selected.shape[0] * n_be_sel, float(self.radius) * shrink)
            )
        sites = np.vstack(rows)
        owner = np.concatenate(
            [
                np.repeat(np.arange(n_el), n_be_el),
                n_el + np.repeat(np.arange(len(selected)), n_be_sel),
            ]
        )
        noise = rng.uniform(-1.0, 1.0, sites.shape)
        cand = self.beesa_search(sites, np.concatenate(spreads)[:, None], noise)
        low, high = self.bounds(bounds)
        cand = self.clip(cand, low, high)
        self.settle_sites(ctx.buff, pop, cand, owner, order[:n_sel], ctx.sense)
        rest = np.asarray(order[n_sel:])
        if rest.size:  # the bees left without a site scout at random
            pop.compute[rest] << rng.uniform(low, high, (rest.size, ndim))
