"""Memetic algorithm (MA) family operators.

Vectorized operators shared by every variant in this family."""

from typing import Literal

import cmenpy as cm
import numpy as np
from numpy.typing import NDArray

from menzoo.operators import OperatorMixin

__all__ = ["MemeticAlgorithmOperatorMixin"]


@cm.module
class MemeticAlgorithmOperatorMixin(OperatorMixin):
    """Vectorized operators shared by every memetic variant.

    Inheriting this mixin gives a template class the local-search helper
    (`local_search`) and the inherited arithmetic-crossover and masked
    perturbation kernels (`arith_blend`,`perturb`), plus every global
    operator (``clip``,``bounds``,``greedy``, ...) from
    [`OperatorMixin`][menzoo.operators.OperatorMixin].

    Attributes:
        LOCAL_STEP_INIT: initial hill-climb step relative to the bound span.
        LOCAL_STEP_DECAY: per-generation shrink factor of the hill-climb step.
        MUTATION_SCALE: Gaussian mutation scale relative to the bound span."""

    #: Initial hill-climb step relative to the bound span (Moscato 1989).
    LOCAL_STEP_INIT: cm.Constant[float, 0.01]
    #: Per-generation shrink factor of the hill-climb step (Moscato 1989).
    LOCAL_STEP_DECAY: cm.Constant[float, 0.9]
    #: Gaussian mutation scale relative to the bound span (Moscato 1989).
    MUTATION_SCALE: cm.Constant[float, 0.1]

    @staticmethod
    def local_search(
        rng: np.random.Generator,
        buff: cm.KernelBuffer,
        x: NDArray[np.float64],
        f: NDArray[np.float64],
        sense: Literal["min", "max"],
        span: NDArray[np.float64],
        low: NDArray[np.float64],
        high: NDArray[np.float64],
        p_local: float,
        max_local_gens: int,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Hill-climb each agent with probability `` p_local``.

                A chosen agent proposes $x + N(0, step)$ with ``step`` starting at
                $0.01 * span$ and multiplied by ``0.9`` every generation; only
                improving proposals are kept. A plain helper because the draws and
                per-row scoring need ``ctx.rng`` and the snapshot buffer.

                Args:
                    rng: the run's random generator (``ctx.rng``).
                    buff: the live kernel buffer (``ctx.buff``).
                    x: agent positions ``(pop, ndim)``.
                    f: agent fitnesses ``(pop,)``.
                    sense:``"min"``or``"max"``(`` ctx.sense``).
                    span: per-dimension bound width ``(ndim,)``.
                    low: per-dimension lower bounds ``(ndim,)``.
                    high: per-dimension upper bounds ``(ndim,)``.
                    p_local: probability that an agent hill-climbs.
                    max_local_gens: maximum hill-climb generations per agent.

                Returns:
        ``(refined_x, refined_f)`` after local search."""
        s_pop = cm.PopulationSwarm(buff.snapshot)
        cap = max(1, s_pop.size)
        out_x, out_f = x.copy(), f.copy()

        def eval_candidate(row: NDArray[np.float64]) -> float:
            """Score one local-search candidate through the snapshot buffer."""
            batch = np.repeat(row.reshape(1, -1), cap, axis=0)
            s_pop.compute << np.asarray(batch)
            return float(cm.cast(s_pop.F[:1])[0])

        for i in range(x.shape[0]):
            if rng.random() >= p_local:
                continue
            step = MemeticAlgorithmOperatorMixin.LOCAL_STEP_INIT * span
            cur_x, cur_f = x[i].copy(), float(f[i])
            for _ in range(max_local_gens):
                cand = np.clip(
                    cur_x + rng.normal(0.0, 1.0, x.shape[1]) * step, low, high
                )
                cand_f = eval_candidate(cand)
                if cm.is_best((np.array([cand_f]), np.array([cur_f])), sense).size > 0:
                    cur_x, cur_f = cand, cand_f
                step = step * MemeticAlgorithmOperatorMixin.LOCAL_STEP_DECAY
            out_x[i], out_f[i] = cur_x, cur_f
        return out_x, out_f
