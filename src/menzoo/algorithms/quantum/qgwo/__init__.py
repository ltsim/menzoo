"""Quantum-inspired grey wolf optimizer (QGWO) family.

Implements the quantum-inspired grey wolf optimizer. The pack follows the
classic grey-wolf hunt of
`GreyWolfOptimizerOperatorMixin`, but before the alpha/beta/delta leaders
guide the pack they are perturbed through a quantum rotation gate: a qubit
chromosome of amplitudes ``(alpha, beta)`` per particle/gene is rotated
toward the best individual, and the observed $alpha**2$ amplitudes shift
each leader by $0.05 (2 alpha**2 - 1)$ times its distance to the pack
mean. Because the hunt math is exactly the grey-wolf update, this module
reuses the grey-wolf operator mixin and adds only the rotation gate.

Metaphor
    A quantum-inspired rotation gate acts on the qubit chromosome the way
    a mutation acts on a gene: it rotates the superposition so observation
    drifts toward the best solution, and the observed amplitudes nudge the
    leadership hierarchy off its classical position.

Balance
    Exploration comes from the quantum perturbation of the leaders (which
    widens the region the pack hunts) and the classic $|A| > 1$ grey-wolf
    exploration; exploitation comes from the standard decaying ``a``
    schedule and the elitist greedy selection.

Operator inventory (all vectorized):

* `rotate`
  — the
  quantum rotation gate steering amplitudes toward the best
  (``@cm.precompile``, parallel).
*``hunt``/``coefficients``— the grey-wolf position update and
  coefficient sampling inherited from
  `GreyWolfOptimizerOperatorMixin`.
*``greedy``/``clip``/``bounds``/``uniform``— inherited global
  operators from [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference
    Quantum-inspired grey wolf optimizer for global optimization."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.quantum.qgwo.operators import (
    QuantumInspiredGreyWolfOptimizerOperatorMixin,
)

__all__ = [
    "QuantumInspiredGreyWolfOptimizer",
    "QuantumInspiredGreyWolfOptimizerOperatorMixin",
]


@cm.template
class QuantumInspiredGreyWolfOptimizer(QuantumInspiredGreyWolfOptimizerOperatorMixin):
    """Quantum-inspired grey wolf optimizer.

    Quantum-inspired GWO: the standard grey-wolf hunt with the
    alpha/beta/delta leaders mutated through a quantum rotation gate
    before they guide the pack.

    Differs from
    `GreyWolfOptimizer` by rotating a qubit chromosome toward the best and
    perturbing the leaders with the observed amplitudes before
    `hunt`
      .

    Attributes:
        rotation_angle: rotation step ``delta`` for the gate.
        alpha: qubit ``|0>`` amplitude per particle and gene (perturbs leaders).
        beta: qubit ``|1>`` amplitude per particle and gene."""

    rotation_angle: cm.Argument[float, (0.0, 1.0), 0.05]
    alpha: cm.Variable[np.ndarray]
    beta: cm.Variable[np.ndarray]

    def initialize(self, ctx: Context) -> None:
        """Seed the pack uniformly and the qubit ground state.

        The pack is drawn uniformly inside the bounds, then every qubit's
        amplitudes start at the symmetric superposition $1/sqrt(2)$.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)
        n = pop.size
        self.alpha = np.full((n, ctx.bounds.ndim), self.QUBIT_AMPLITUDE)
        self.beta = np.full((n, ctx.bounds.ndim), self.QUBIT_AMPLITUDE)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one quantum-inspired grey-wolf generation.

                The pipeline rotates the qubit chromosome toward the best through
                `rotate`
                  ,
                perturbs the alpha/beta/delta leaders with the observed amplitudes,
                draws the ``A``/``C`` coefficients through ``coefficients``, hunts
                through
                `hunt`, then clips and selects with
        ``greedy``.

                Args:
                    e: current epoch index (drives the ``a`` schedule).
                    ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        t = e / ctx.epochs
        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        low, high = self.bounds(bounds)
        leaders = x[order[:3]].copy()
        al = cm.cast(self.alpha)
        be = cm.cast(self.beta)
        if al.shape != (n, ndim):
            al = np.full((n, ndim), self.QUBIT_AMPLITUDE)
            be = np.full((n, ndim), self.QUBIT_AMPLITUDE)
        self.alpha, self.beta = self.rotate(
            al, be, x[order[0]], x, float(self.rotation_angle)
        )
        na = cm.cast(self.alpha)
        leaders = leaders + self.LEADER_PERTURBATION * (2.0 * na[:3] * na[:3] - 1.0) * (
            leaders - np.mean(x, axis=0)
        )
        a = self.CONTROL_A_START - self.CONTROL_A_START * t
        a_mat, c_mat = self.coefficients(rng, n, 3, ndim, a)
        new_x = self.hunt(
            np.asarray(np.clip(x, low, high)),
            np.asarray(np.clip(leaders, low, high)),
            a_mat,
            c_mat,
        )
        self.greedy(ctx.buff, pop, self.clip(new_x, low, high), ctx.sense)
