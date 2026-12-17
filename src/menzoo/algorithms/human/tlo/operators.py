"""Teaching-learning-based optimization (TLO) operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm
import numpy as np
from numpy.typing import NDArray

from menzoo.operators import OperatorMixin
from menzoo.typing import ScalarFloat

__all__ = ["TeachingLearningBasedOptimizationOperatorMixin"]


@cm.module
class TeachingLearningBasedOptimizationOperatorMixin(OperatorMixin):
    """Vectorized operators shared by every TLO variant.

    Inheriting this mixin gives a template class the teacher/learner
    steps (`teacher_step`,`learner_step`), the combined
    pipeline (`teach_learn`), plus every global operator
    (``greedy``,``clip``,``bounds``,``uniform``, ...) from
    [`OperatorMixin`][menzoo.operators.OperatorMixin]."""

    @cm.vectorize
    def teacher_step(
        x: ScalarFloat,
        teacher: ScalarFloat,
        mean: ScalarFloat,
        tf: ScalarFloat,
        r1: ScalarFloat,
    ) -> ScalarFloat:
        """Teacher phase: move one learner gene toward the teacher.

        Implements $x' = x + r1 (teacher - tf * mean)$ where ``tf`` is
        the teaching factor (1 or 2). A ``@cm.vectorize``kernel because
        it is pure elementwise arithmetic.

        Args:
            x: current learner gene value.
            teacher: teacher (class-best) gene value.
            mean: class-mean gene value.
            tf: teaching factor for this learner.
            r1: uniform draw for this gene.

        Returns:
            the teacher-phase gene value."""
        return x + r1 * (teacher - tf * mean)

    @cm.vectorize
    def learner_step(
        x: ScalarFloat,
        peer: ScalarFloat,
        better: ScalarFloat,
        r1: ScalarFloat,
    ) -> ScalarFloat:
        """Learner phase: move toward (or away from) a random peer.

        When $better > 0.5$ the learner moves away from the better peer
        ($x + r1 (x - peer)$); otherwise it moves toward it
        ($x + r1 (peer - x)$). A ``@cm.vectorize``kernel because it is
        pure elementwise arithmetic selected by a scalar flag.

        Args:
            x: current learner gene value.
            peer: peer gene value.
            better: whether the learner is better than the peer.
            r1: uniform draw for this gene.

        Returns:
            the learner-phase gene value."""
        if better > 0.5:
            return x + r1 * (x - peer)
        return x + r1 * (peer - x)

    @staticmethod
    def teach_learn(
        pop: cm.PopulationSwarm,
        rng: np.random.Generator,
        ndim: int,
        low: NDArray[np.float64],
        high: NDArray[np.float64],
        sense: str,
        buff: cm.KernelBuffer,
        teacher: NDArray[np.float64],
    ) -> None:
        """Run one teacher phase then one learner phase with greedy keeps.

                A plain helper: it draws the teaching factors and peers from
        `` rng``and dispatches the compiled steps.

                Args:
                    pop: swarm handle over `` buff``.
                    rng: the run's random generator (``ctx.rng``).
                    ndim: problem dimensions.
                    low: per-dimension lower bounds.
                    high: per-dimension upper bounds.
                    sense:``"min"``or``"max"``(`` ctx.sense``).
                    buff: the live kernel buffer (``ctx.buff``).
                    teacher: teacher solution ``(ndim,)``."""
        cls = TeachingLearningBasedOptimizationOperatorMixin
        n = pop.size
        x = cm.cast(pop.X[:n], float)
        mean = np.mean(x, axis=0)
        tf = rng.integers(1, 3, n).astype(float)
        t_new = cm.cast(
            cls.teacher_step(
                x, teacher, mean, tf[:, None], rng.uniform(0.0, 1.0, (n, ndim))
            )
        )
        cls.greedy(buff, pop, cm.cast(cls.clip(t_new, low, high)), sense)  # ty: ignore[invalid-argument-type]
        x = cm.cast(pop.X[:n], float)
        f = cm.cast(pop.F[:n], float)
        pidx = rng.integers(0, n, n)
        peers = x[pidx]
        cmp = (
            (f[np.arange(n)] < f[pidx])
            if sense == "min"
            else (f[np.arange(n)] > f[pidx])
        )
        better = np.where(cmp, 1.0, 0.0)
        l_new = cm.cast(
            cls.learner_step(
                x, peers, better[:, None], rng.uniform(0.0, 1.0, (n, ndim))
            )
        )
        cls.greedy(buff, pop, cm.cast(cls.clip(l_new, low, high)), sense)  # ty: ignore[invalid-argument-type]
