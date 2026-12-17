"""Ali Baba and the Forty Thieves (AFT) optimizer family operators.

Vectorized operators shared by every variant in this family."""

from typing import Annotated

import cmenpy as cm
import numpy as np
from numpy.typing import NDArray

from menzoo.operators import OperatorMixin
from menzoo.typing import FloatMatrix, FloatVector, ScalarFloat

__all__ = ["AliBabaAndTheFortyThievesOperatorMixin"]


@cm.module
class AliBabaAndTheFortyThievesOperatorMixin(OperatorMixin):
    """Vectorized operators shared by the Ali Baba and the Forty Thieves family.

        Inheriting this mixin gives a template class the thief movement
        (`thief_step`) and the per-thief branch lottery
        (`choose_branches`), plus every global operator (``uniform``,
    ``score``,``bounds``,``clip``,``greedy``, ...) from
        [`OperatorMixin`][menzoo.operators.OperatorMixin].

        Attributes:
            FOLLOW_BEST_RATE: weight 0.1 of the follow-best probability
                $0.1 * log(2.75 t^0.1)$ (paper).
            FOLLOW_BEST_SCALE: scale 2.75 inside that logarithm (paper).
            FOLLOW_BEST_EXPONENT: exponent 0.1 of the normalized epoch (paper).
            STEP_AMPLITUDE: amplitude 2 of the step schedule
                $2 exp(-2 t^2)$ (paper).
            STEP_DECAY: decay 2 in that exponential (paper).
            STEP_POWER: power 2 on the normalized epoch (paper).
            EXPLORE_THRESHOLD: coin $1/2$ that starts the branch lottery (paper)."""

    #: Weight 0.1 of the follow-best probability 0.1 * log(2.75 t^0.1).
    FOLLOW_BEST_RATE: cm.Constant[float, 0.1]
    #: Scale 2.75 inside the follow-best probability logarithm.
    FOLLOW_BEST_SCALE: cm.Constant[float, 2.75]
    #: Exponent 0.1 of the normalized epoch in the follow-best probability.
    FOLLOW_BEST_EXPONENT: cm.Constant[float, 0.1]
    #: Amplitude 2 of the step schedule 2 * exp(-2 t^2).
    STEP_AMPLITUDE: cm.Constant[float, 2.0]
    #: Decay 2 in the exponential of the step schedule.
    STEP_DECAY: cm.Constant[float, 2.0]
    #: Power 2 on the normalized epoch in the step schedule.
    STEP_POWER: cm.Constant[int, 2]
    #: Coin 1/2 that opens the thief branch lottery.
    EXPLORE_THRESHOLD: cm.Constant[float, 0.5]

    @cm.precompile(parallel=True)
    def thief_step(
        x: FloatMatrix,
        pbest: FloatMatrix,
        prand: FloatMatrix,
        gbest: FloatVector,
        rmat: FloatMatrix,
        dirs: FloatVector,
        td: ScalarFloat,
        branch: Annotated[np.ndarray, cm.Array[np.int64, 1]],
        explore: FloatMatrix,
    ) -> FloatMatrix:
        """Follow-best, explore, or mirrored bandit step for every thief.

                For thief ``i`` with branch ``0`` the move is
                $gbest + td * ((pbest - x) + (x - prand)) * rmat * dirs$
                (paper Equations 4-6); branch ``2`` mirrors the signed direction,
                and branch ``1`` copies the exploration draw
                $explore = low + td * (high - low) * r$. A
        ``@cm.precompile(parallel=True)``kernel: each thief row is
                independent and the branch is fixed per row.

                Args:
                    x: current thief positions `` (pop, ndim)``.
                    pbest: personal-best plan per thief ``(pop, ndim)``.
                    prand: random peer plan per thief ``(pop, ndim)``.
                    gbest: best plan found ``(ndim,)``.
                    rmat: per-gene random weights ``(pop, ndim)``.
                    dirs: signed direction per thief ``(pop,)``.
                    td: decaying step size $2 * exp(-2 ((e+1)/epochs)^2)$.
                    branch: per-thief mode ``0``,``1`` or ``2`` ``(pop,)``.
                    explore: uniform exploration draws ``(pop, ndim)``.

                Returns:
                    candidate positions ``(pop, ndim)``."""
        out = np.empty_like(x)
        for i in cm.prange(x.shape[0]):
            for j in range(x.shape[1]):
                if branch[i] == 1:
                    out[i, j] = explore[i, j]
                else:
                    mv = (
                        td * (pbest[i, j] - x[i, j]) * rmat[i, j]
                        + td * (x[i, j] - prand[i, j]) * rmat[i, j]
                    )
                    if branch[i] == 0:
                        out[i, j] = gbest[j] + mv * dirs[i]
                    else:
                        out[i, j] = gbest[j] - mv * dirs[i]
        return out

    @staticmethod
    def choose_branches(
        rng: np.random.Generator, n: int, pp: float
    ) -> NDArray[np.int64]:
        """Draw the per-thief branch code (paper thief plan lottery).

        With probability $1/2$ a thief explores: it follows the best plan
        with probability ``pp`` (branch ``0``) or jumps to a random point
        (branch ``1``); otherwise it mirrors the bandit move (branch ``2``).
        A plain helper (not a kernel): the lottery needs ``ctx.rng``.

        Args:
            rng: the run's random generator (``ctx.rng``).
            n: population size.
            pp: follow-best probability $0.1 * log(2.75 t^0.1)$.

        Returns:
            branch codes ``(n,)`` in ``{0, 1, 2}``."""
        branch = np.empty(n, dtype=np.int64)
        for i in range(n):
            if rng.random() >= AliBabaAndTheFortyThievesOperatorMixin.EXPLORE_THRESHOLD:
                branch[i] = 1 if rng.random() <= pp else 0
            else:
                branch[i] = 2
        return branch
