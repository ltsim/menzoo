"""ProbabilisticBeesAlgorithm"""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.swarm.beesa.operators import (
    BeesAlgorithmOperatorMixin,
)

__all__ = ["ProbabilisticBeesAlgorithm"]


@cm.template
class ProbabilisticBeesAlgorithm(BeesAlgorithmOperatorMixin):
    """Probabilistic bees algorithm (ProbBeesA).

    Pham, D. T., et al. (2005). The bees algorithm. Probabilistic variant
    recruiting elite-site foragers proportional to site quality: better elite
    sites receive more foragers instead of an equal share.

    Attributes:
        n_elite: number of elite sites.
        n_selected: number of additional selected sites.
        n_bees_elite: foragers recruited (in total) across elite sites.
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
        """Run one probabilistic BeesA epoch: recruit, search, accept.

        Pipeline: as
        `BeesAlgorithm`, but elite-site foragers are
        drawn with fitness-proportional probabilities over the elite sites.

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
        owners = []
        if n_el > 0:
            f = self.finite_cost(cm.cast(pop.F[:n], float)[order[:n_el]], ctx.sense)
            span = float(np.max(f) - np.min(f)) + 1e-12
            w = (np.max(f) - f + 1e-12) / span
            w = w / (np.sum(w) + 1e-12)
            picks = rng.choice(n_el, n_el * n_be_el, p=w)
            rows.append(elite[picks])
            owners.append(picks)
            spreads.append(np.full(len(picks), float(self.radius) * shrink))
        if selected.shape[0] > 0:
            rows.append(np.repeat(selected, n_be_sel, axis=0))
            owners.append(n_el + np.repeat(np.arange(len(selected)), n_be_sel))
            spreads.append(
                np.full(selected.shape[0] * n_be_sel, float(self.radius) * shrink)
            )
        sites = np.vstack(rows)
        owner = np.concatenate(owners)
        noise = rng.uniform(-1.0, 1.0, sites.shape)
        cand = self.beesa_search(sites, np.concatenate(spreads)[:, None], noise)
        low, high = self.bounds(bounds)
        cand = self.clip(cand, low, high)
        self.settle_sites(ctx.buff, pop, cand, owner, order[:n_sel], ctx.sense)
        rest = np.asarray(order[n_sel:])
        if rest.size:  # the bees left without a site scout at random
            pop.compute[rest] << rng.uniform(low, high, (rest.size, ndim))
