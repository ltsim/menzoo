"""AdaptiveDifferentialEvolution"""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.evolutionary.de.operators import (
    DifferentialEvolutionOperatorMixin,
)

__all__ = ["AdaptiveDifferentialEvolution"]


@cm.template
class AdaptiveDifferentialEvolution(DifferentialEvolutionOperatorMixin):
    """JADE: adaptive DE with an optional external archive.

    Zhang, J., & Sanderson, A. C. (2009). JADE: Adaptive differential
    evolution with optional external archive. *IEEE Transactions on
    Evolutionary Computation*, 13(5), 945-958.

    As `DifferentialEvolution` with current-to-pbest/1 mutation,
    but ``F``/``CR`` are sampled around decaying means and the means are
    updated from the successful trials; replaced vectors are archived and
    resampled as donors.

    Attributes:
        miu_f: initial mean mutation factor.
        miu_cr: initial mean crossover rate.
        pt: top fraction treated as "pbest".
        ap: adaptation learning rate.
        JADE_CR_SIGMA: standard deviation of the normal ``CR`` draw.
        JADE_F_CAUCHY_SCALE: scale of the Cauchy ``F`` draw.
        JADE_RESET_MEAN: mean ``F``/``CR`` target when a generation has no
            success or the Lehmer denominator vanishes (Zhang & Sanderson
            2009).
        dyn_miu_f: current mean of ``F``, kept near the successful factors.
        dyn_miu_cr: current mean of ``CR``, kept near the successful rates.
        archive: external archive of replaced parents for donor sampling."""

    #: Standard deviation of the normal ``CR`` draw (Zhang & Sanderson 2009).
    JADE_CR_SIGMA: cm.Constant[float, 0.1]
    #: Scale of the Cauchy ``F`` draw (Zhang & Sanderson 2009).
    JADE_F_CAUCHY_SCALE: cm.Constant[float, 0.1]
    #: Reset target of the adaptive ``F``/``CR`` means
    #: (Zhang & Sanderson 2009).
    JADE_RESET_MEAN: cm.Constant[float, 0.5]

    miu_f: cm.Argument[float, (0.0, 1.0), 0.5]
    miu_cr: cm.Argument[float, (0.0, 1.0), 0.5]
    pt: cm.Argument[float, (0.0, 1.0), 0.1]
    ap: cm.Argument[float, (0.0, 1.0), 0.1]

    dyn_miu_f: cm.Variable[float]
    dyn_miu_cr: cm.Variable[float]
    archive: cm.Variable[np.ndarray]

    def initialize(self, ctx: Context) -> None:
        """Seed the population, the adaptive means and an empty archive.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)
        self.dyn_miu_f = float(self.miu_f)
        self.dyn_miu_cr = float(self.miu_cr)
        self.archive = np.empty((0, ctx.bounds.ndim), dtype=float)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one JADE generation.

        Pipeline in order: draw per-individual ``CR`` (Normal) and ``F``
        (Cauchy, resampled until non-negative); build current-to-pbest/1
        mutants from the population plus archive; cross and clip; score;
        archive replaced vectors; update the means from the winners.

        Args:
            e: current epoch index.
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        x = cm.cast(pop.X[:n], float)
        f = cm.cast(pop.F[:n], float)
        order = np.argsort(f) if ctx.sense == "min" else np.argsort(-f)
        top = max(2, int(n * float(self.pt)))
        crs = np.clip(
            rng.normal(float(self.dyn_miu_cr), self.JADE_CR_SIGMA, n), 0.0, 1.0
        )
        fs = np.empty(n, dtype=float)
        for i in range(n):
            while True:
                cand = float(
                    rng.standard_cauchy() * self.JADE_F_CAUCHY_SCALE
                    + float(self.dyn_miu_f)
                )
                if cand >= 0.0:
                    fs[i] = min(cand, 1.0)
                    break
        mutants = np.empty_like(x)
        arch = cm.cast(self.archive)
        union = x if arch.shape[0] == 0 else np.vstack([x, arch])
        for i in range(n):
            xb = x[order[int(rng.integers(0, top))]]
            r1 = int(rng.integers(0, n))
            r2 = int(rng.integers(0, union.shape[0]))
            mutants[i] = x[i] + fs[i] * (xb - x[i]) + fs[i] * (x[r1] - union[r2])
        take = self.binomial_mask(rng, n, ndim, crs)
        low, high = self.bounds(bounds)
        trial = self.crossover(x, mutants, take)
        trial = self.clip(trial, low, high)
        n_pop = cm.PopulationSwarm(ctx.buff.snapshot)
        n_pop.compute << trial
        mask = cm.is_best((n_pop.F, pop.F), ctx.sense)
        succ_f = fs[mask]
        succ_cr = crs[mask]
        if mask.size > 0:
            arch = np.vstack([arch, x[mask]]) if arch.size else x[mask]
            if arch.shape[0] > n:
                keep = rng.choice(arch.shape[0], n, replace=False)
                arch = arch[np.sort(keep)]
            self.archive = arch
            pop.assign[mask] << n_pop.access[mask]  # ty: ignore[invalid-argument-type]
        ap = float(self.ap)
        if succ_cr.size == 0:
            self.dyn_miu_cr = (1.0 - ap) * float(self.dyn_miu_cr) + ap * (
                self.JADE_RESET_MEAN
            )
            self.dyn_miu_f = (1.0 - ap) * float(self.dyn_miu_f) + ap * (
                self.JADE_RESET_MEAN
            )
        else:
            self.dyn_miu_cr = (1.0 - ap) * float(self.dyn_miu_cr) + ap * float(
                np.mean(succ_cr)
            )
            num = float(np.sum(succ_f**2))
            den = float(np.sum(succ_f))
            lehmer = num / den if den > 0.0 else self.JADE_RESET_MEAN
            self.dyn_miu_f = (1.0 - ap) * float(self.dyn_miu_f) + ap * lehmer
