"""Queuing search algorithm (QSA) operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm
import numpy as np
from numpy.typing import NDArray

from menzoo.operators import OperatorMixin
from menzoo.typing import ScalarFloat

__all__ = ["QueuingSearchAlgorithmOperatorMixin"]


@cm.module
class QueuingSearchAlgorithmOperatorMixin(OperatorMixin):
    """Vectorized operators shared by every QSA variant.

        Inheriting this mixin gives a template class the business-1 update
        (`business_one`), the queue split (`queue_lengths`), the
        service businesses and crossover variants (``business1``…
    ``business3_dev``), the pipeline (`run_epoch`), plus every
        global operator (``greedy``,``clip``,``bounds``,``oppose``,
    ``levy``,``uniform``, ...) from
        [`OperatorMixin`][menzoo.operators.OperatorMixin].

    Attributes:
        SERVICE_MEAN: mean of the exponential service times
        BETA_EXPONENT: exponent of the queue-time beta factor
        CV_FALLBACK: coefficient-of-variation fallback
        LEVY_SCALE: scale of the Levy perturbation"""

    #: mean of the exponential service times.
    SERVICE_MEAN: cm.Constant[float, 0.5]
    #: exponent of the queue-time beta factor.
    BETA_EXPONENT: cm.Constant[float, 0.5]
    #: coefficient-of-variation fallback.
    CV_FALLBACK: cm.Constant[float, 0.5]
    #: scale of the Levy perturbation.
    LEVY_SCALE: cm.Constant[float, 0.001]

    @cm.vectorize
    def business_one(
        x: ScalarFloat,
        guide: ScalarFloat,
        beta: ScalarFloat,
        alpha: ScalarFloat,
        e1: ScalarFloat,
        e2: ScalarFloat,
        first: ScalarFloat,
    ) -> ScalarFloat:
        """QSA business-1 queue update with exponential perturbations.

        With $diff = |guide - x|$ the perturbation is
        $f1 = beta * alpha * e1 * diff + e2 * (guide - x)$ and
        $f2 = beta * alpha * e1 * diff$; the first agent of a queue
        moves from the guide ($guide + f1$), the rest from itself
        ($x + f2$). A ``@cm.vectorize``kernel because it is pure
        elementwise arithmetic selected by a scalar flag.

        Args:
            x: current agent gene value.
            guide: queue-leader gene value.
            beta: service-rate coefficient for this agent.
            alpha: uniform perturbation for this gene.
            e1: exponential service draw for this gene.
            e2: exponential service draw for this agent.
            first: whether this agent leads its queue (0 or 1).

        Returns:
            the business-1 gene value."""
        diff = abs(guide - x)
        f1 = beta * alpha * (e1 * diff) + e2 * (guide - x)
        f2 = beta * alpha * (e1 * diff)
        if first > 0.5:
            return guide + f1
        return x + f2

    @staticmethod
    def queue_lengths(f3: NDArray[np.float64], n: int) -> tuple[int, int, int]:
        """Split the population into three queues from top-3 fitnesses.

                A plain helper: pure arithmetic on the top-three fitness values.

                Args:
                    f3: fitness of the three best agents `` (3,)``.
                    n: population size.

                Returns:
        ``(q1, q2, q3)`` queue lengths summing to ``n``."""
        t1, t2, t3 = (float(v) for v in f3)
        if t1 > 1e-6:
            inv = (
                1.0 / (abs(t1) + 1e-12)
                + 1.0 / (abs(t2) + 1e-12)
                + 1.0 / (abs(t3) + 1e-12)
            )
            q1 = int((1.0 / (abs(t1) + 1e-12)) / inv * n)
            q2 = int((1.0 / (abs(t2) + 1e-12)) / inv * n)
        else:
            q1 = q2 = n // 3
        return q1, q2, n - q1 - q2

    @staticmethod
    def top_three(order: NDArray[np.int64]) -> NDArray[np.int64]:
        """Pick the three best agents, repeating the last when fewer exist.

        Args:
            order: population order (best first).

        Returns:
            index array of shape ``(3,)``."""
        ranks = np.minimum(np.arange(3), len(order) - 1)
        return np.asarray(order)[ranks]

    @staticmethod
    def business1(
        x: NDArray[np.float64],
        f: NDArray[np.float64],
        order: NDArray[np.int64],
        rng: np.random.Generator,
        e: int,
        epochs: int,
        ndim: int,
    ) -> NDArray[np.float64]:
        """Business-1: queue leaders guide exponential service updates.

        A plain helper: it builds the queue guides, draws the service
        coeficients from ``rng`` and dispatches the compiled update.

        Args:
            x: current positions ``(pop, ndim)``.
            f: current fitness ``(pop,)``.
            order: population order (best first).
            rng: the run's random generator (``ctx.rng``).
            e: current epoch index.
            epochs: total epochs.
            ndim: problem dimensions.

        Returns:
            business-1 candidates ``(pop, ndim)``."""
        cls = QueuingSearchAlgorithmOperatorMixin
        n = x.shape[0]
        q1, q2, _ = cls.queue_lengths(f[cls.top_three(order)], n)
        guides = np.empty_like(x)
        leaders = x[cls.top_three(order)]
        for i in range(n):
            guides[i] = (
                leaders[0] if i < q1 else (leaders[1] if i < q1 + q2 else leaders[2])
            )
        beta = cm.cast(
            np.power(
                max(e, 1),
                np.power(
                    max(e, 1) / epochs,
                    QueuingSearchAlgorithmOperatorMixin.BETA_EXPONENT,
                ),
            )
            * np.ones(n)
        )
        alpha = rng.uniform(-1.0, 1.0, (n, ndim))
        e1 = rng.exponential(
            QueuingSearchAlgorithmOperatorMixin.SERVICE_MEAN, (n, ndim)
        )
        e2 = cm.cast(
            rng.exponential(QueuingSearchAlgorithmOperatorMixin.SERVICE_MEAN, n)
        )
        first = cm.cast(np.zeros(n))
        seen: set[int] = set()
        for i in range(n):
            key = 0 if i < q1 else (1 if i < q1 + q2 else 2)
            if key not in seen:
                first[i] = 1.0
                seen.add(key)
        return np.asarray(
            cls.business_one(
                x, guides, beta[:, None], alpha, e1, e2[:, None], first[:, None]
            )
        )

    @staticmethod
    def business2(
        x: NDArray[np.float64],
        f: NDArray[np.float64],
        order: NDArray[np.int64],
        rng: np.random.Generator,
        low: NDArray[np.float64],
        high: NDArray[np.float64],
        levy: bool,
    ) -> NDArray[np.float64]:
        """Business-2: exponential crossover with queue leaders or restart.

        A plain helper (cross-row): it samples peer indices and random
        companions from ``rng`` and optionally calls the Levy helper.

        Args:
            x: current positions ``(pop, ndim)``.
            f: current fitness ``(pop,)``.
            order: population order (best first).
            rng: the run's random generator (``ctx.rng``).
            low: per-dimension lower bounds.
            high: per-dimension upper bounds.
            levy: use Levy jumps instead of exponential peer steps.

        Returns:
            business-2 candidates ``(pop, ndim)``."""
        cls = QueuingSearchAlgorithmOperatorMixin
        n, ndim = x.shape
        q1, q2, _ = cls.queue_lengths(f[cls.top_three(order)], n)
        pr = (np.arange(n) + 1) / n
        t1, t2, t3 = (float(v) for v in f[cls.top_three(order)])
        cv = (
            t1 / (t2 + t3 + 1e-12)
            if t1 > 1e-5
            else QueuingSearchAlgorithmOperatorMixin.CV_FALLBACK
        )
        leaders = x[cls.top_three(order)]
        out = x.copy()
        for i in range(n):
            a = leaders[0] if i < q1 else (leaders[1] if i < q1 + q2 else leaders[2])
            if rng.random() < pr[i]:
                i1, i2 = rng.choice(n, 2, replace=False)
                if rng.random() < cv:
                    if levy:
                        out[i] = (
                            x[i]
                            + rng.standard_normal(ndim)
                            * cls.levy(rng, (ndim,), 1.0)
                            * QueuingSearchAlgorithmOperatorMixin.LEVY_SCALE
                        )
                    else:
                        out[i] = x[i] + rng.exponential(
                            QueuingSearchAlgorithmOperatorMixin.SERVICE_MEAN
                        ) * (x[int(i1)] - x[int(i2)])
                else:
                    out[i] = x[i] + rng.exponential(
                        QueuingSearchAlgorithmOperatorMixin.SERVICE_MEAN
                    ) * (a - x[int(i1)])
            else:
                out[i] = rng.uniform(low, high)
        return out

    @staticmethod
    def business3_dev(
        x: NDArray[np.float64],
        rng: np.random.Generator,
        gbest: NDArray[np.float64],
        n: int,
        ndim: int,
    ) -> NDArray[np.float64]:
        """Business-3 (dev): crossover toward the global best.

        A plain helper (cross-row): per agent it draws a random companion
        and per-gene keep masks from ``rng``.

        Args:
            x: current positions ``(pop, ndim)``.
            rng: the run's random generator (``ctx.rng``).
            gbest: global-best solution ``(ndim,)``.
            n: population size.
            ndim: problem dimensions.

        Returns:
            business-3 candidates ``(pop, ndim)``."""
        pr = (np.arange(n) + 1) / n
        out = x.copy()
        for i in range(n):
            i1 = int(rng.integers(0, n))
            temp = gbest + rng.exponential(
                QueuingSearchAlgorithmOperatorMixin.SERVICE_MEAN, ndim
            ) * (x[i1] - x[i])
            keep = rng.random(ndim) > pr[i]
            out[i] = np.where(keep, temp, x[i])
        return out

    @staticmethod
    def business3_orig(
        x: NDArray[np.float64],
        rng: np.random.Generator,
        n: int,
        ndim: int,
    ) -> NDArray[np.float64]:
        """Business-3 (original): per-dimension exponential peer crossover.

        A plain helper (cross-row): per gene it draws two peer indices
        and a step from ``rng``.

        Args:
            x: current positions ``(pop, ndim)``.
            rng: the run's random generator (``ctx.rng``).
            n: population size.
            ndim: problem dimensions.

        Returns:
            business-3 candidates ``(pop, ndim)``."""
        pr = (np.arange(n) + 1) / n
        out = x.copy()
        for i in range(n):
            for j in range(ndim):
                if rng.random() > pr[i]:
                    i1, i2 = rng.choice(n, 2, replace=False)
                    out[i, j] = x[int(i1), j] + rng.exponential(
                        QueuingSearchAlgorithmOperatorMixin.SERVICE_MEAN
                    ) * (x[int(i2), j] - x[i, j])
        return out

    @staticmethod
    def run_epoch(
        pop: cm.PopulationSwarm,
        rng: np.random.Generator,
        e: int,
        epochs: int,
        ndim: int,
        low: NDArray[np.float64],
        high: NDArray[np.float64],
        sense: str,
        buff: cm.KernelBuffer,
        orig_b3: bool,
        levy: bool,
        oppo: bool,
    ) -> None:
        """Run one full QSA epoch: business 1 → 2 → 3 (plus optional OBL).

        A plain helper orchestrating the businesses with greedy keeps.

        Args:
            pop: swarm handle over ``buff``.
            rng: the run's random generator (``ctx.rng``).
            e: current epoch index.
            epochs: total epochs.
            ndim: problem dimensions.
            low: per-dimension lower bounds.
            high: per-dimension upper bounds.
            sense:``"min"``or``"max"``(`` ctx.sense``).
            buff: the live kernel buffer (``ctx.buff``).
            orig_b3: use the original per-dimension business-3.
            levy: use Levy jumps in business-2.
            oppo: append an opposition-based learning stage."""
        cls = QueuingSearchAlgorithmOperatorMixin
        n = pop.size
        x = cm.cast(pop.X[:n], float)
        f = cls.cost(cm.cast(pop.F[:n], float), sense)  # ty: ignore[invalid-argument-type]
        order = cm.cast(pop.sort[:n])
        b1 = cls.business1(x, f, order, rng, e, epochs, ndim)
        cls.greedy(buff, pop, cm.cast(cls.clip(b1, low, high)), sense)  # ty: ignore[invalid-argument-type]
        x = cm.cast(pop.X[:n], float)
        f = cls.cost(cm.cast(pop.F[:n], float), sense)  # ty: ignore[invalid-argument-type]
        order = cm.cast(pop.sort[:n])
        b2 = cls.business2(x, f, order, rng, low, high, levy)
        cls.greedy(buff, pop, cm.cast(cls.clip(b2, low, high)), sense)  # ty: ignore[invalid-argument-type]
        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        gbest = x[order[0]]
        b3 = (
            cls.business3_orig(x, rng, n, ndim)
            if orig_b3
            else cls.business3_dev(x, rng, gbest, n, ndim)
        )
        cls.greedy(buff, pop, cm.cast(cls.clip(b3, low, high)), sense)  # ty: ignore[invalid-argument-type]
        if oppo:
            x = cm.cast(pop.X[:n], float)
            order = cm.cast(pop.sort[:n])
            opp = cm.cast(cls.oppose(x, low, high))
            cls.greedy(buff, pop, cm.cast(cls.clip(opp, low, high)), sense)  # ty: ignore[invalid-argument-type]
