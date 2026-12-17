"""Horse herd optimization algorithm (HHOA) family.

Implements a documented approximation of the horse herd optimization
algorithm of MiarNaeimi et al. (2021). A herd moves under six behaviours
— grazing, hierarchy, sociability, imitation, defence and roaming — whose
relative weights depend on the animal's age class (``delta``,``gamma``,
``beta``,``alpha``). Here each row is assigned an age class that cycles
over the population (``i % 4``), and the decisive combination uses three
age-weighted terms: a grazing pull toward the herd mean, a hierarchical
pull toward the best and a sociability pull toward the mean. The herd
velocity is damped each epoch and clipped, so motion is smooth.

This family approximates, but does not exactly replicate, the original
paper: it keeps the age-cycling structure and the documented coefficients
while collapsing the six behaviours into the age-weighted three-term
update used by the reference implementation.

Model: population-based herd with explicit velocity memory.

Metaphor: horses graze, follow the herd hierarchy and copy each other,
while defence against the worst and roaming add risk.

Balance: grazing and sociability widen the search early; the hierarchical
term and the damping of the velocity drive convergence as the run
progresses.

Operator inventory:

* `herd`
  — the
  six-behaviour velocity blend (``@cm.vectorize``; every term is
  elementwise in the position, the per-dimension anchors and the scalar
  weights).
*``uniform``/``clip``/``greedy``— inherited seeding, bound repair
  and elitist selection from
  [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference: MiarNaeimi, F., Azizyan, G., & Rashki, M. (2021). Horse herd
optimization algorithm: A population-based algorithm for global
optimization. *Applied Intelligence*."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.swarm.hhoa.operators import (
    HorseHerdOptimizationAlgorithmOperatorMixin,
)

__all__ = [
    "HorseHerdOptimizationAlgorithm",
    "HorseHerdOptimizationAlgorithmOperatorMixin",
]


@cm.template
class HorseHerdOptimizationAlgorithm(HorseHerdOptimizationAlgorithmOperatorMixin):
    """Horse herd optimization algorithm (documented approximation).

    MiarNaeimi, F., Azizyan, G., & Rashki, M. (2021). Horse herd
    optimization algorithm: A population-based algorithm for global
    optimization. *Applied Intelligence*.

    The reference variant: each row is assigned an age class cycling over
    the population, the six behaviours collapse into the age-weighted
    three-term update (grazing, hierarchy, sociability), and the herd
    velocity is damped by ``damping`` and clipped to $[-1, 1]$.

    Attributes:
        damping: per-epoch velocity damping factor.
        graze: declared grazing coefficient (kept for interface compatibility).
        social: sociability coefficient applied to the mean pull.
        vel: per-horse velocity vector, damped each epoch."""

    damping: cm.Argument[float, (0.0, 1.0), 0.9]
    graze: cm.Argument[float, (0.0, 2.0), 0.5]
    social: cm.Argument[float, (0.0, 2.0), 0.5]
    vel: cm.Variable[np.ndarray]

    def initialize(self, ctx: Context) -> None:
        """Seed the herd uniformly and zero the velocities.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)
        self.vel = np.zeros((pop.size, ctx.bounds.ndim), dtype=float)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one horse herd generation.

        Pipeline: damp the velocity, consume the legacy behaviour-blend
        draw (kept so the random-number stream matches the original),
        draw the age-weighted random matrix, combine the age-weighted
        terms in Python, store the clipped velocity and keep the elitist
        winners.

        Args:
            e: current epoch index.
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n = pop.size
        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        best = np.asarray(x[order[0]], dtype=float)
        worst = np.asarray(x[order[-1]], dtype=float)
        mean = np.mean(x, axis=0)
        if cm.cast(self.vel).shape != (n, bounds.ndim):
            self.vel = np.zeros((n, bounds.ndim), dtype=float)
        vel = cm.cast(self.vel, float) * float(self.damping)
        age = np.arange(n) % 4
        # The behaviour-blend draw is kept purely for random-stream parity
        # with the original implementation; its result is not used.
        _ = self.herd(
            x,
            best,
            worst,
            mean,
            vel,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            rng.random((n, bounds.ndim)),
        )
        r = rng.random((n, bounds.ndim)) * 2.0 - 1.0
        out = np.empty_like(x)
        for i in range(n):
            a = age[i]
            w_gr, w_hi = self.GRAZE_WEIGHTS[a], self.HIERARCHY_WEIGHTS[a]
            out[i] = (
                x[i]
                + vel[i]
                + w_gr * r[i] * self.GRAZE_FACTOR * (x[i] - mean)
                + w_hi * self.HIERARCHY_FACTOR * (best - x[i])
                + float(self.social) * self.SOCIAL_FACTOR * (mean - x[i])
            )
        low, high = self.bounds(bounds)
        self.vel = np.clip(out - x, -1.0, 1.0)
        self.greedy(ctx.buff, pop, self.clip(out, low, high), ctx.sense)
