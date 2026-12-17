"""LevyFlightEvolutionStrategies"""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.evolutionary.es.operators import (
    EvolutionStrategiesOperatorMixin,
)

__all__ = ["LevyFlightEvolutionStrategies"]


@cm.template
class LevyFlightEvolutionStrategies(EvolutionStrategiesOperatorMixin):
    """Levy-flight $(mu + lambda)$ evolution strategy.

        Rechenberg, I. (1973). *Evolutionsstrategie*; Schwefel, H.-P. (1977).
        *Numerische Optimierung von Computer-Modellen mittels der
        Evolutionsstrategie*; Lee, C.-Y., & Yao, X. (2004). Evolutionary
        programming using mutations based on the Levy probability
        distribution. *IEEE Transactions on Evolutionary Computation*, 8(1),
        1-13.

        As `EvolutionStrategies`, but each epoch also breeds
    ``n_child`` Levy-mutated offspring scaled by ``levy_multiplier``; the
        best of parents, Gaussian children and Levy children survive.

        Attributes:
            lamda: number of children as a fraction of the population.
            levy_beta: Levy stability exponent.
            levy_multiplier: scale applied to the Levy steps.
            sigma: per-gene mutation step sizes, adapted lognormally
                with the survivors."""

    lamda: cm.Argument[float, (0.0, 1.0), 0.75]
    levy_beta: cm.Argument[float, (0.0, 2.0), 1.5]
    levy_multiplier: cm.Argument[float, (0.0, 10.0), 0.001]

    sigma: cm.Variable[np.ndarray]

    def initialize(self, ctx: Context) -> None:
        """Seed the parents and their strategy parameters.

        Parents are uniform inside the bounds;``sigma`` starts at
        $0.05 * span$ for every gene.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)
        low, high = self.bounds(ctx.bounds)
        span = high - low
        self.sigma = np.tile(self.SIGMA_INIT_SPAN * span, (pop.size, 1))

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one Levy-flight evolution-strategy generation.

        Pipeline in order: pick parents; adapt ``sigma`` and breed Gaussian
        children; breed a second Levy-mutated stream; clip and score both;
        merge parents and both streams; keep the best ``mu``.

        Args:
            e: current epoch index.
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        x = cm.cast(pop.X[:n], float)
        f = cm.cast(pop.F[:n], float)
        sig = cm.cast(self.sigma, float)
        if sig.shape != (n, ndim):
            low, high = self.bounds(bounds)
            sig = np.tile(self.SIGMA_INIT_SPAN * (high - low), (n, 1))
        n_child = max(2, int(float(self.lamda) * n))
        parents = rng.integers(0, n, n_child)
        px, psig = x[parents], self.adapt_sigma(rng, sig[parents], ndim)
        steps = rng.normal(0.0, 1.0, (n_child, ndim))
        low, high = self.bounds(bounds)
        kids = self.clip(self.mutate(px, psig, steps), low, high)
        levy_steps = self.levy(rng, (n_child, ndim), float(self.levy_beta))
        mult = float(self.levy_multiplier)
        levy_kids = self.clip(px + mult * np.abs(psig) * levy_steps, low, high)
        both = np.vstack([kids, levy_kids])
        both_f = self.score_batch(ctx.buff, both)
        both_sig = np.vstack([psig, psig])
        all_x = np.vstack([x, both])
        all_f = np.concatenate([f, both_f])
        all_s = np.vstack([sig, both_sig])
        keep = self.mu_plus_lambda(pop, all_x, all_f, ctx.sense)
        self.sigma = all_s[keep]
        pop.compute << all_x[keep]
