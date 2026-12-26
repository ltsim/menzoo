"""Simulated annealing (SA) family operators.

Vectorized operators shared by every variant in this family."""

from typing import Literal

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
        """Swarm mutation: span-scaled step applied with probability ``rate``.

        One gene proposes ``x + sigma * span``; when the uniform draw
        ``keep`` is below the mutation ``rate`` the mutated step is
        applied, otherwise the original value is retained (mealpy
        ``SwarmSA`` mutation). Pure per-element arithmetic, so a
        ``@cm.vectorize`` kernel.

        Args:
            x: current coordinate.
            span: spanning vector coordinate (a random perturbation).
            sigma: current mutation step size.
            rate: mutation probability.
            keep: uniform draw in ``[0, 1]``.

        Returns:
            mutated or retained coordinate."""
        step = x + sigma * span
        return step if keep < rate else x

    @staticmethod
    def accept_single(
        buff: cm.KernelBuffer,
        cand: NDArray[np.float64],
        cur_f: float,
        temp: float,
        sense: Literal["min", "max"],
        rng: np.random.Generator,
    ) -> tuple[NDArray[np.float64] | None, float, NDArray[np.float64] | None]:
        """Score one candidate and apply the Metropolis acceptance rule.

        A plain helper (not a kernel): the acceptance draw needs
        ``ctx.rng``. Evaluates only row 0 of a snapshot buffer. A
        non-finite candidate is rejected; a finite candidate that beats
        or ties the incumbent (or replaces a non-finite incumbent) is
        accepted; otherwise it is accepted with probability
        ``exp(-min(delta / temp, 709.0))`` when ``temp > 0``.

        Args:
            buff: the live kernel buffer (``ctx.buff``).
            cand: candidate solution ``(ndim,)`` or ``(1, ndim)``.
            cur_f: current solution fitness.
            temp: current temperature.
            sense: ``"min"`` or ``"max"`` (``ctx.sense``).
            rng: the run's random generator (``ctx.rng``).

        Returns:
            ``(accepted solution or None, resulting fitness, accepted row or None)``."""
        cand_row = np.asarray(cand, dtype=float).reshape(1, -1)
        n_pop = cm.PopulationSwarm(buff.snapshot)
        n_pop.compute[np.array([0])] << cand_row
        new_f = float(cm.cast(n_pop.F[:1], float)[0])
        new_row = np.array(n_pop.access[0], dtype=np.float64, copy=True)
        if not np.isfinite(new_f):
            return None, cur_f, None
        if not np.isfinite(cur_f):
            return cand_row.reshape(-1), new_f, new_row
        delta = float(
            SimulatedAnnealingOperatorMixin.cost(np.array([new_f]), sense)[0]
            - SimulatedAnnealingOperatorMixin.cost(np.array([cur_f]), sense)[0]
        )
        if delta <= 0.0:
            return cand_row.reshape(-1), new_f, new_row
        if temp <= 0.0:
            return None, cur_f, None
        if float(rng.random()) < float(np.exp(-min(delta / temp, 709.0))):
            return cand_row.reshape(-1), new_f, new_row
        return None, cur_f, None
