"""Quantum genetic algorithm (QGA) family.

Implements the quantum-inspired genetic algorithm of Han & Kim (2002),
adapted to continuous search. Each candidate carries a qubit chromosome
of amplitudes ``(alpha, beta)`` per gene; a quantum rotation gate steers
$beta**2$ (the observation probability of the ``1`` state) toward the
normalized position of the best individual, and the next generation is
obtained by observing the amplitudes directly. The direction of the
rotation follows the Han-Kim look-up rule:``+delta``when
$alpha * beta > 0$ and ``-delta`` otherwise.

Metaphor
    A qubit gene is a superposition $alpha |0> + beta |1>$ with
    $alpha**2 + beta**2 = 1$. The rotation gate is the analogue of a
    mutation operator: it nudges the superposition so that observing the
    gene becomes more likely to reproduce the best-so-far solution.

Balance
    Exploration comes from the population-wide superposition (many genes
    start at the symmetric ground state $1/sqrt(2)$, so observation is
    unbiased); exploitation comes from the rotation angle steering every
    amplitude toward the best individual's normalized position.

Operator inventory (all vectorized):

* `rotate`
  — the quantum
  rotation gate applied to ``(alpha, beta)`` (``@cm.precompile``,
  parallel).
*``greedy``/``clip``/``bounds``/``uniform``— inherited elitist
  selection, bound repair, bound expansion and seeding from
  [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference
    Han, K.-H., & Kim, J.-H. (2002). Quantum-inspired evolutionary
    algorithm for a class of combinatorial optimization. *IEEE
    Transactions on Evolutionary Computation*, 6(6), 580-593."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.quantum.qga.operators import (
    QuantumGeneticAlgorithmOperatorMixin,
)

__all__ = [
    "QuantumGeneticAlgorithm",
    "QuantumGeneticAlgorithmOperatorMixin",
]


@cm.template
class QuantumGeneticAlgorithm(QuantumGeneticAlgorithmOperatorMixin):
    """Quantum genetic algorithm.

    Han, K.-H., & Kim, J.-H. (2002). Quantum-inspired evolutionary
    algorithm for a class of combinatorial optimization. *IEEE
    Transactions on Evolutionary Computation*, 6(6), 580-593, adapted to
    continuous search: qubit amplitudes per gene, rotation gate driving
    $beta**2$ toward the best's normalized position (Han-Kim direction
    rule), and direct amplitude observation.

    Attributes:
        rotation_angle: rotation step ``delta`` for the gate.
        alpha: qubit ``|0>`` amplitude per particle and gene.
        beta: qubit ``|1>`` amplitude per particle and gene, observed as ``beta**2``."""

    rotation_angle: cm.Argument[float, (0.0, 1.0), 0.02]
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
        self.alpha = np.full((n, ctx.bounds.ndim), self.QUBIT_AMPLITUDE)
        self.beta = np.full((n, ctx.bounds.ndim), self.QUBIT_AMPLITUDE)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one quantum genetic generation: rotate, observe, select.

        The pipeline normalizes the best individual into ``[0, 1]`` as the
        rotation target, advances the amplitudes through`rotate`,
        observes $beta**2$ as the new normalized position, and keeps the
        winners with ``greedy`` after clipping into the box.

        Args:
            e: current epoch index
                (unused here; common `evolve` signature).
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        bounds = ctx.bounds
        n, ndim = pop.size, bounds.ndim
        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        best = x[order[0]]
        al = cm.cast(self.alpha)
        be = cm.cast(self.beta)
        if al.shape != (n, ndim):
            al = np.full((n, ndim), self.QUBIT_AMPLITUDE)
            be = np.full((n, ndim), self.QUBIT_AMPLITUDE)
        low, high = self.bounds(bounds)
        span = high - low
        target = np.broadcast_to((best - low) / span, (n, ndim)).copy()
        self.alpha, self.beta = self.rotate(al, be, target, float(self.rotation_angle))
        prob = cm.cast(self.beta) ** 2
        new_x = low + np.asarray(prob) * span
        self.greedy(ctx.buff, pop, self.clip(new_x, low, high), ctx.sense)
