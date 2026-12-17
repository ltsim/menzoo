"""Life choice-based optimization (LCO) operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm
import numpy as np
from numpy.typing import NDArray

from menzoo.operators import OperatorMixin
from menzoo.typing import ScalarFloat

__all__ = ["LifeChoiceBasedOptimizationOperatorMixin"]


@cm.module
class LifeChoiceBasedOptimizationOperatorMixin(OperatorMixin):
    """Vectorized operators shared by every LCO variant.

        Inheriting this mixin gives a template class the learning update
        (`lco_learn`), the shared-choice pipeline (`lco_step`),
        plus every global operator (``greedy``,``clip``,``bounds``,
    ``uniform``, ...) from
        [`OperatorMixin`][menzoo.operators.OperatorMixin].

    Attributes:
        ELITE_THRESHOLD: upper life-choice band: imitate the elite
        LEARN_THRESHOLD: lower life-choice band: learn from the best"""

    #: upper life-choice band: imitate the elite.
    ELITE_THRESHOLD: cm.Constant[float, 0.875]
    #: lower life-choice band: learn from the best.
    LEARN_THRESHOLD: cm.Constant[float, 0.7]

    @cm.vectorize
    def lco_learn(
        x: ScalarFloat,
        best: ScalarFloat,
        prev: ScalarFloat,
        f1: ScalarFloat,
        f2: ScalarFloat,
        r1: ScalarFloat,
        r2: ScalarFloat,
        r1_coeff: ScalarFloat,
    ) -> ScalarFloat:
        """Learn-from-best-and-better update (LCO Eq. 2-6).

        $best_diff = f1 * c * (best - x)$ and
        $better_diff = f2 * c * (prev - x)$; the result is
        $x + r1 * better_diff + r2 * best_diff$. A ``@cm.vectorize``
        kernel because it is pure elementwise arithmetic.

        Args:
            x: current agent gene value.
            best: best-agent gene value.
            prev: previous agent's gene value.
            f1: time weight applied to the best pull.
            f2: time weight applied to the previous pull.
            r1: random weight for the previous pull.
            r2: random weight for the best pull.
            r1_coeff: learning coefficient.

        Returns:
            the learned gene value."""
        best_diff = f1 * r1_coeff * (best - x)
        better_diff = f2 * r1_coeff * (prev - x)
        return x + r1 * better_diff + r2 * best_diff

    @staticmethod
    def lco_step(
        x: NDArray[np.float64],
        order: NDArray[np.int64],
        rng: np.random.Generator,
        e: int,
        epochs: int,
        r1_coeff: float | None,
        prob: NDArray[np.float64],
        low: NDArray[np.float64],
        high: NDArray[np.float64],
        ndim: int,
    ) -> NDArray[np.float64]:
        """One shared LCO choice among the Eq.1 / Eq.2-6 / random branches.

        A plain helper: it draws the branch randoms from ``rng`` and
        dispatches the compiled learning step.

        Args:
            x: current positions ``(pop, ndim)``.
            order: population order (best first).
            rng: the run's random generator (``ctx.rng``).
            e: current epoch index.
            epochs: total epochs.
            r1_coeff: learning coefficient
                (`None` folds randoms into diffs).
            prob: per-agent branch choice ``(pop,)``.
            low: per-dimension lower bounds.
            high: per-dimension upper bounds.
            ndim: problem dimensions.

        Returns:
            candidate positions ``(pop, ndim)``."""
        cls = LifeChoiceBasedOptimizationOperatorMixin
        n = x.shape[0]
        n_agents = int(np.ceil(np.sqrt(n)))
        f = e / epochs
        best = x[order[0]]
        prev = np.vstack([best, x[:-1]])
        r1 = cm.cast(rng.random(n))
        r2 = cm.cast(rng.random(n))
        learn = cm.cast(
            cls.lco_learn(
                x,
                best,
                prev,
                ((1.0 - f) * np.ones(n))[:, None],
                (f * np.ones(n))[:, None],
                r1[:, None],
                r2[:, None],
                r1_coeff or 1.0,
            )
        )
        if r1_coeff is None:  # ImprovedLCO: fold randoms into the diffs
            learn = x + (learn - x) * rng.random((n, ndim))
        elite = np.mean(
            rng.random((n, n_agents, ndim)) * x[order[:n_agents]][None], axis=1
        )
        mirror = high - (x - low) * rng.random((n, ndim))
        return np.where(
            (prob > LifeChoiceBasedOptimizationOperatorMixin.ELITE_THRESHOLD)[:, None],
            elite,
            np.where(
                (prob < LifeChoiceBasedOptimizationOperatorMixin.LEARN_THRESHOLD)[
                    :, None
                ],
                learn,
                mirror,
            ),
        )
