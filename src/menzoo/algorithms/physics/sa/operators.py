"""Simulated annealing (SA) family operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm
import numpy as np
from numpy.typing import NDArray

from menzoo.operators import OperatorMixin
from menzoo.typing import ScalarFloat

__all__ = ["SimulatedAnnealingOperatorMixin"]


@cm.module
class SimulatedAnnealingOperatorMixin(OperatorMixin):
    """Vectorized operators shared by every simulated annealing variant.

    Inheriting this mixin gives a template class the span-scaled mutation
    (`mutate`) and the single-candidate Metropolis rule
    (`accept_single`) plus every global operator
    (``uniform``,``clip``,``bounds``, ...) from
    [`OperatorMixin`][menzoo.operators.OperatorMixin]."""

    @cm.vectorize
    def mutate(
        x: ScalarFloat,
        span: ScalarFloat,
        sigma: ScalarFloat,
        rate: ScalarFloat,
        keep: ScalarFloat,
    ) -> ScalarFloat:
        """Swarm mutation: span-scaled step kept with probability ``rate``.

                One gene proposes ``x + sigma * span``; when the uniform draw
        ``keep`` is below the mutation ``rate`` the original value is
                retained instead (mealpy ``SwarmSA`` mutation). Pure
                per-element arithmetic, so a ``@cm.vectorize``kernel.

                Args:
                    x: current coordinate.
                    span: spanning vector coordinate (a random point).
                    sigma: current mutation step size.
                    rate: mutation probability.
                    keep: uniform draw in ``[0, 1]``.

                Returns:
                    mutated or retained coordinate."""
        step = x + sigma * span
        return x if keep < rate else step

    @staticmethod
    def accept_single(
        buff: cm.KernelBuffer,
        cand: NDArray[np.float64],
        cur_f: float,
        temp: float,
        sense: str,
        rng: np.random.Generator,
    ) -> tuple[NDArray[np.float64] | None, float]:
        """Score one candidate and apply the Metropolis acceptance rule.

                A plain helper (not a kernel): the acceptance draw needs
        ``ctx.rng``. A candidate at least as good as the incumbent is
                always accepted; otherwise it is accepted with probability
        ``exp(-|cur_f - new_f| / max(temp, 1e-12))``.

                Args:
                    buff: the live kernel buffer (``ctx.buff``).
                    cand: candidate solution ``(ndim,)``.
                    cur_f: current solution fitness.
                    temp: current temperature.
                    sense:``"min"``or``"max"``(`` ctx.sense``).
                    rng: the run's random generator (``ctx.rng``).

                Returns:
        ``(accepted solution or None, resulting fitness)``."""
        n_pop = cm.PopulationSwarm(buff.snapshot)
        n_pop.compute << np.asarray(cand)
        new_f = float(cm.cast(n_pop.F[:1], float)[0])
        if SimulatedAnnealingOperatorMixin.improves(new_f, cur_f, sense):  # ty: ignore[invalid-argument-type]
            return np.asarray(cand, dtype=float).reshape(-1), new_f
        prob = float(np.exp(-abs(cur_f - new_f) / max(temp, 1e-12)))
        if float(rng.random()) < prob:
            return np.asarray(cand, dtype=float).reshape(-1), new_f
        return None, cur_f
