"""Henry gas solubility optimization (HGSO) family.

**Model.** Agents are gas particles partitioned into ``n_clusters``
clusters; each cluster tracks its own best positions while a global
best couples the clusters.

**Metaphor.** Henry's law: gas solubility in a liquid is proportional to
the partial pressure, so particles are attracted toward their cluster
best scaled by a solubility factor and toward the global best scaled by
the current Henry coefficient.

**Balance.** The Henry coefficient decays with ``exp(-(e+1)/epochs)``
and the solubility constant $sol = K hj pij$ shapes the global pull,
while the worst ``Nw`` particles are randomly restarted to keep
exploration alive.

**Operators.** `solubility`
(the Henry-law update,``@cm.precompile(parallel=True)``) plus the
inherited globals ``self.uniform``,``self.clip``
and ``self.greedy``.

**Reference.** Hashim, F. A., Houssein, E. H., Mabrouk, M. S.,
Al-Atabany, W., & Mirjalili, S. (2019). Henry gas solubility
optimization: a novel physics-based algorithm. *Future Generation
Computer Systems*, 101, 646-667."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.physics.hgso.operators import (
    HenryGasSolubilityOptimizationOperatorMixin,
)

__all__ = [
    "HenryGasSolubilityOptimization",
    "HenryGasSolubilityOptimizationOperatorMixin",
]


@cm.template
class HenryGasSolubilityOptimization(HenryGasSolubilityOptimizationOperatorMixin):
    """Henry gas solubility optimization.

    Hashim, F. A., Houssein, E. H., Mabrouk, M. S., Al-Atabany, W., &
    Mirjalili, S. (2019). Henry gas solubility optimization: a novel
    physics-based algorithm. *Future Generation Computer Systems*, 101,
    646-667. Gas clusters track their own best while Henry solubility
    couples them to the global best; the worst ``Nw`` agents restart.

    Attributes:
        n_clusters: number of gas clusters.
        hj: Henry coefficient of the gas, decayed each epoch.
        pij: Partial pressure of the gas.
        cj: Henry's-law temperature constant.
        pbest_x: Personal-best position of each particle.
        pbest_f: Personal-best fitness of each particle.
        REFERENCE_TEMPERATURE: reference temperature $T_0 = 298.15$.
        HENRY_CONSTANT: Henry-law constant $K$.
        GLOBAL_PULL_WEIGHT: global-pull weight $alpha$.
        SOLUBILITY_FACTOR: solubility factor $beta$.
        SOLUBILITY_EPSILON: epsilon of the solubility ratio.
        INITIAL_HENRY_COEFFICIENT: scale of the initial Henry coefficient.
        INITIAL_PARTIAL_PRESSURE: scale of the initial partial pressure.
        INITIAL_TEMPERATURE_CONSTANT: scale of the initial $c_j$.
        WORST_RESTART_FRACTION: fraction of the worst agents restarted."""

    #: Reference temperature $T_0 = 298.15$ of the Henry update.
    REFERENCE_TEMPERATURE: cm.Constant[float, 298.15]

    #: Henry-law constant $K$ in $sol = K hj pij$.
    HENRY_CONSTANT: cm.Constant[float, 1.0]

    #: Global-pull weight $alpha$ (paper Eq. 12).
    GLOBAL_PULL_WEIGHT: cm.Constant[float, 1.0]

    #: Solubility factor $beta$ (paper Eq. 11).
    SOLUBILITY_FACTOR: cm.Constant[float, 1.0]

    #: Epsilon of the solubility ratio $(beta + \epsilon)/(C_i + \epsilon)$.
    SOLUBILITY_EPSILON: cm.Constant[float, 0.05]

    #: Scale of the initial Henry coefficient $hj = 5e-2 U(0, 1)$.
    INITIAL_HENRY_COEFFICIENT: cm.Constant[float, 5e-2]

    #: Scale of the initial partial pressure $pij = 100 U(0, 1)$.
    INITIAL_PARTIAL_PRESSURE: cm.Constant[float, 100.0]

    #: Scale of the initial temperature constant $cj = 1e-2 U(0, 1)$.
    INITIAL_TEMPERATURE_CONSTANT: cm.Constant[float, 1e-2]

    #: Fraction of the worst agents restarted each epoch.
    WORST_RESTART_FRACTION: cm.Constant[float, 0.1]

    n_clusters: cm.Argument[int, (2, 10), 2]

    hj: cm.Variable[float]
    pij: cm.Variable[float]
    cj: cm.Variable[float]
    pbest_x: cm.Variable[np.ndarray]
    pbest_f: cm.Variable[np.ndarray]

    def initialize(self, ctx: Context) -> None:
        """Seed the gas and its Henry constants.

        The population is sampled uniformly, then the base Henry
        coefficient ``hj``, partial pressure ``pij`` and constant ``cj``
        are drawn; the personal-best arrays are copied from the swarm.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        n = pop.size
        self.uniform(pop, ctx)
        self.hj = float(self.INITIAL_HENRY_COEFFICIENT * ctx.rng.random())
        self.pij = float(self.INITIAL_PARTIAL_PRESSURE * ctx.rng.random())
        self.cj = float(self.INITIAL_TEMPERATURE_CONSTANT * ctx.rng.random())
        self.pbest_x = cm.cast(pop.X[:n], float).copy()
        self.pbest_f = np.full(n, np.nan, dtype=float)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one gas-solubility generation.

                In order: update the personal bests, refresh the Henry
                coefficients, pick the best member of each cluster, take the
        `solubility`step, greedy-select, then randomly restart
                the worst ``Nw`` particles.

                Args:
                    e: current epoch index (drives the Henry decay).
                    ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        low, high = self.bounds(bounds)
        n_cl = int(min(max(int(self.n_clusters), 1), n))
        n_el = max(n // n_cl, 1)

        x = cm.cast(pop.X[:n], float)
        f = cm.cast(pop.F[:n], float)
        order = cm.cast(pop.sort[:n])
        gbest = np.asarray(x[int(order[0])], dtype=float)

        pbest_x = cm.cast(self.pbest_x, float)
        pbest_f = cm.cast(self.pbest_f, float)
        if pbest_x.shape != (n, ndim):
            pbest_x = x.copy()
        if pbest_f.shape != (n,):
            pbest_f = np.full(n, np.nan, dtype=float)
        better = np.array(
            [
                bool(
                    np.isnan(pbest_f[i])
                    or self.improves(float(f[i]), float(pbest_f[i]), ctx.sense)
                )
                for i in range(n)
            ]
        )
        pbest_x[better] = x[better]
        pbest_f[better] = f[better]

        raw = float(np.exp(-(e + 1) / ctx.epochs))
        inv_raw = 1.0 / max(raw, 1e-12)
        hj = float(self.hj) * float(
            np.exp(
                -float(self.cj)
                * np.clip(inv_raw - 1.0 / self.REFERENCE_TEMPERATURE, -50.0, 50.0)
            )
        )
        sol = self.HENRY_CONSTANT * hj * float(self.pij)
        self.hj = hj

        cluster_of = np.minimum(np.arange(n) // max(n_el, 1), n_cl - 1)
        leaders = np.empty(n_cl, dtype=int)
        for c in range(n_cl):
            members = np.where(cluster_of == c)[0]
            vals = pbest_f[members]
            if np.all(np.isnan(vals)):
                leaders[c] = int(members[0])
            else:
                filled = np.where(
                    np.isnan(vals), np.inf if ctx.sense == "min" else -np.inf, vals
                )
                leaders[c] = int(members[int(cm.best_index(filled, ctx.sense))])
        pbest = pbest_x[leaders[cluster_of]]
        leader_value = self.cost(pbest_f[leaders[cluster_of]], ctx.sense)
        gama = self.SOLUBILITY_FACTOR * np.exp(
            -(
                (leader_value + self.SOLUBILITY_EPSILON)
                / (self.cost(f, ctx.sense) + self.SOLUBILITY_EPSILON)
            )
        )
        gama = np.where(np.isnan(gama), 1.0, gama)

        new_x = self.solubility(
            x,
            np.asarray(pbest, dtype=float),
            np.asarray(gbest, dtype=float),
            np.asarray(np.where(rng.random(n) < 0.5, -1.0, 1.0), dtype=float),
            np.asarray(rng.random(n), dtype=float),
            np.asarray(rng.random(n), dtype=float),
            np.asarray(gama, dtype=float),
            float(sol),
            self.GLOBAL_PULL_WEIGHT,
        )
        self.greedy(ctx.buff, pop, self.clip(new_x, low, high), ctx.sense)

        frac = self.WORST_RESTART_FRACTION
        n_w = int(n * (float(rng.random(1)[0]) * frac + frac))
        if n_w > 0:
            x = cm.cast(pop.X[:n], float)
            order = cm.cast(pop.sort[:n])
            full = x.copy()
            full[order[-n_w:]] = rng.uniform(low, high, (n_w, ndim))
            self.greedy(ctx.buff, pop, self.clip(full, low, high), ctx.sense)
        self.pbest_x = pbest_x
        self.pbest_f = pbest_f
