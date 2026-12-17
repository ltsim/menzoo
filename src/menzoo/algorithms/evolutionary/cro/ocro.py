"""OppositionBasedCoralReefsOptimization"""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.evolutionary.cro.operators import (
    CoralReefsOptimizationOperatorMixin,
)

__all__ = ["OppositionBasedCoralReefsOptimization"]


@cm.template
class OppositionBasedCoralReefsOptimization(CoralReefsOptimizationOperatorMixin):
    """Opposition-based coral reefs optimization (OCRO).

        Salcedo-Sanz, S., et al. (2017). An opposition-based coral reefs
        optimization algorithm with a novel larva set distribution for
        parameter estimation in mining. *Journal of Heuristics*, 23, 1-27.

        As `CoralReefsOptimization` but the worst half of the reef is
        opposed against the bounds whenever the best fitness stalls for
    ``restart_count`` epochs, injecting fresh exploration.

        Attributes:
            po: reserved for the paper's parameter (unused by this variant).
            fb: broadcast-spawner fraction.
            fa: brooder (budding) fraction.
            fd: depredation fraction.
            pd: final depredation probability.
            gcr: per-gene mutation probability.
            gamma_min: final mutation strength.
            gamma_max: initial mutation strength.
            n_trials: settling attempts per larva.
            restart_count: stalled epochs before the opposition restart.
            OPPOSE_DIVISOR: the stalled restart opposes the reef's
                worst ``n // OPPOSE_DIVISOR`` rows.
            gain: current mutation strength, decayed toward ``gamma_min``.
            dyn_pd: current depredation probability, ramped toward ``pd``.
            best_f: best fitness recorded so far, used to detect stagnation.
            stall: consecutive epochs since the last best-fitness improvement."""

    #: Divisor selecting the worst fraction opposed on restart
    #: (Salcedo-Sanz et al. 2017).
    OPPOSE_DIVISOR: cm.Constant[int, 2]

    po: cm.Argument[float, (0.0, 1.0), 0.4]
    fb: cm.Argument[float, (0.0, 1.0), 0.9]
    fa: cm.Argument[float, (0.0, 1.0), 0.1]
    fd: cm.Argument[float, (0.0, 1.0), 0.1]
    pd: cm.Argument[float, (0.0, 1.0), 0.5]
    gcr: cm.Argument[float, (0.0, 1.0), 0.1]
    gamma_min: cm.Argument[float, (0.0, 0.15), 0.02]
    gamma_max: cm.Argument[float, (0.15, 1.0), 0.2]
    n_trials: cm.Argument[int, (2, 50), 3]
    restart_count: cm.Argument[int, (2, 500), 20]

    gain: cm.Variable[float]
    dyn_pd: cm.Variable[float]
    best_f: cm.Variable[float]
    stall: cm.Variable[int]

    def initialize(self, ctx: Context) -> None:
        """Seed the reef, the schedules and the stagnation counter.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)
        self.gain = float(self.gamma_max)
        self.dyn_pd = 0.0
        self.best_f = float(cm.cast(pop.F[: pop.size], float).min())
        self.stall = 0

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one opposition-based coral-reefs generation.

                Pipeline in order: the same spawning, settling, budding,
                depredation and schedule updates as
        `evolve`; then compare the current
                best against ``best_f``, increment or reset ``stall``, and oppose
                the worst half of the reef when the stall reaches
        ``restart_count``.

                Args:
                    e: current epoch index.
                    ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        low, high = self.bounds(bounds)
        span = high - low
        reef_x = cm.cast(pop.X[:n], float)
        reef_f = cm.cast(pop.F[:n], float)

        n_broadcast = int(n * float(self.fb))
        larvae = self.spawn_larvae(
            rng, reef_x, n_broadcast, float(self.gcr), float(self.gain), span
        )
        larvae = self.clip(larvae, low, high)
        larvae_f = self.score_rows(ctx.buff, larvae)
        improved = self.settle_larvae(
            rng, reef_x, reef_f, larvae, larvae_f, ctx.sense, int(self.n_trials)
        )

        n_bud = max(1, int(n * float(self.fa)))
        order = np.argsort(reef_f) if ctx.sense == "min" else np.argsort(-reef_f)
        buds = reef_x[order[:n_bud]]
        noise = rng.normal(0.0, 1.0, buds.shape) * (float(self.gain) * span)
        gate = np.asarray(rng.random(buds.shape) < float(self.gcr))
        buds = self.clip(self.mutate(buds, noise, gate), low, high)
        buds_f = self.score_rows(ctx.buff, buds)
        improved |= self.settle_larvae(
            rng, reef_x, reef_f, buds, buds_f, ctx.sense, int(self.n_trials)
        )

        if rng.random() < float(self.dyn_pd):
            n_dep = max(1, int(n * float(self.fd)))
            order = np.argsort(reef_f) if ctx.sense == "min" else np.argsort(-reef_f)
            reef_x[order[-n_dep:]] = rng.uniform(low, high, (n_dep, ndim))
            improved[order[-n_dep:]] = True

        alpha = self.SCHEDULE_RAMP * float(self.pd) / ctx.epochs
        if float(self.dyn_pd) <= float(self.pd):
            self.dyn_pd = float(self.dyn_pd) + alpha
        gama = (
            self.SCHEDULE_RAMP
            * (float(self.gamma_max) - float(self.gamma_min))
            / ctx.epochs
        )
        if float(self.gain) >= float(self.gamma_min):
            self.gain = float(self.gain) - gama

        cur_best = float(reef_f.min() if ctx.sense == "min" else reef_f.max())
        better = bool(
            cm.is_best(
                (np.array([cur_best]), np.array([float(self.best_f)])), ctx.sense
            ).size
            > 0
        )
        if better:
            self.best_f = cur_best
            self.stall = 0
        else:
            self.stall = int(self.stall) + 1
        if int(self.stall) >= int(self.restart_count):
            half = max(1, n // self.OPPOSE_DIVISOR)
            order = np.argsort(reef_f) if ctx.sense == "min" else np.argsort(-reef_f)
            reef_x[order[-half:]] = self.oppose(reef_x[order[-half:]], low, high)
            improved[order[-half:]] = True
            self.stall = 0

        if np.any(improved):
            pop.compute << self.clip(reef_x, low, high)
