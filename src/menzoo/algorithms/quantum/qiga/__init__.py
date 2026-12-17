"""Quantum-inspired genetic algorithm (QIGA) family.

Implements the dynamic quantum-inspired genetic algorithm of Hakemi et
al. (2022). QIGA keeps the qubit chromosome and rotation gate of
`QuantumGeneticAlgorithm` but makes the evolution dynamic: the rotation
step shrinks linearly over the run ($delta = rotation_angle (1 - t/2)$),
so early generations explore the superposition widely and later ones fine
tune, while an elite fraction of the best individuals is copied through
unchanged.

Metaphor
    The qubit chromosome carries the same superposition as QGA, but the
    gate aperture closes as the run progresses — a rotating knob that
    starts loose and ends tight, mirroring a temperature schedule.

Balance
    Exploration comes from the wide early rotation and the symmetric
    superposition; exploitation comes from the shrinking rotation step
    plus the elite carry-over of the best fraction of the population.

Operator inventory:

* `rotate`
  — the
  quantum rotation gate, inherited from
  `QuantumGeneticAlgorithmOperatorMixin`.
* `decay`
  — the
  dynamic rotation-step schedule (``@staticmethod``).
*``greedy``/``clip``/``bounds``/``uniform``— inherited global
  operators from [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference
    Hakemi, S., et al. (2022). A dynamic quantum-inspired genetic
    algorithm."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.quantum.qiga.operators import (
    QuantumInspiredGeneticAlgorithmOperatorMixin,
)

__all__ = [
    "QuantumInspiredGeneticAlgorithm",
    "QuantumInspiredGeneticAlgorithmOperatorMixin",
]


@cm.template
class QuantumInspiredGeneticAlgorithm(QuantumInspiredGeneticAlgorithmOperatorMixin):
    """Dynamic quantum-inspired genetic algorithm.

    Hakemi, S., et al. (2022). A dynamic quantum-inspired genetic
    algorithm. Qubit chromosomes (alpha/beta amplitudes), observation by
    collapse, rotation-gate update toward the best, elitism.

    Differs from
    `QuantumGeneticAlgorithm` by shrinking the rotation step over the run
    through `decay`
      and
    by preserving the top $1/5$ of the population unchanged each epoch.

    Attributes:
        rotation_angle: base rotation step ``delta`` for the gate.
        alpha: qubit ``|0>`` amplitude per particle and gene.
        beta: qubit ``|1>`` amplitude per particle and gene, observed as ``beta**2``."""

    rotation_angle: cm.Argument[float, (0.0, 1.0), 0.05]
    alpha: cm.Variable[np.ndarray]
    beta: cm.Variable[np.ndarray]

    def initialize(self, ctx: Context) -> None:
        """Seed the population uniformly and the qubit ground state.

        The population is drawn uniformly inside the bounds, then every
        gene's amplitudes start at the symmetric superposition
        $1/sqrt(2)$ (unbiased observation).

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)
        n = pop.size
        self.alpha = np.full((n, ctx.bounds.ndim), 1.0 / np.sqrt(2.0))
        self.beta = np.full((n, ctx.bounds.ndim), 1.0 / np.sqrt(2.0))

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one dynamic quantum-inspired generation.

                The pipeline normalizes the best individual into ``[0, 1]``, decays
                the rotation step through
                `decay`, advances the amplitudes through
                `rotate`
                  , observes
                $beta**2$ as the new normalized position, copies the elite
                fraction of the best rows unchanged, then keeps the winners with
        ``greedy`` after clipping into the box.

                Args:
                    e: current epoch index (drives the rotation-step decay).
                    ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        bounds = ctx.bounds
        n, ndim = pop.size, bounds.ndim
        t = e / ctx.epochs
        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        best = x[order[0]]
        al = cm.cast(self.alpha)
        be = cm.cast(self.beta)
        if al.shape != (n, ndim):
            al = np.full((n, ndim), 1.0 / np.sqrt(2.0))
            be = np.full((n, ndim), 1.0 / np.sqrt(2.0))
        low, high = self.bounds(bounds)
        span = high - low
        target = np.broadcast_to((best - low) / span, (n, ndim)).copy()
        delta = self.decay(float(self.rotation_angle), t)
        self.alpha, self.beta = self.rotate(al, be, target, delta)
        prob = cm.cast(self.beta) ** 2
        new_x = low + np.asarray(prob) * span
        elite = max(1, n // 5)
        new_x[order[:elite]] = x[order[:elite]]
        self.greedy(ctx.buff, pop, self.clip(new_x, low, high), ctx.sense)
