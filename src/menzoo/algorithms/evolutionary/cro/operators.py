"""Coral reefs optimization (CRO) family operators.

Vectorized operators shared by every variant in this family."""

from typing import Annotated, Literal

import cmenpy as cm
import numpy as np
from numpy.typing import NDArray

from menzoo.operators import OperatorMixin
from menzoo.typing import ScalarFloat

__all__ = ["CoralReefsOptimizationOperatorMixin"]


@cm.module
class CoralReefsOptimizationOperatorMixin(OperatorMixin):
    """Vectorized operators shared by every coral-reefs variant.

    Inheriting this mixin gives a template class the gated mutation kernel
    (`mutate`) and the spawning, settling and scoring helpers
    (`spawn_larvae`,`settle_larvae`,`score_rows`), plus
    every global operator (``clip``,``oppose``,``bounds``, ...) from
    [`OperatorMixin`][menzoo.operators.OperatorMixin].

    Attributes:
        BROADCAST_CUTS: number of cut points in broadcast-spawning
            crossover (Salcedo-Sanz et al. 2014).
        SCHEDULE_RAMP: epochs factor scaling the linear depredation and
            mutation schedules (Salcedo-Sanz et al. 2014)."""

    #: Number of cut points of the broadcast-spawning crossover
    #: (Salcedo-Sanz et al. 2014).
    BROADCAST_CUTS: cm.Constant[int, 2]
    #: Ramp factor of the linear ``dyn_pd``/``gain`` schedules
    #: (Salcedo-Sanz et al. 2014).
    SCHEDULE_RAMP: cm.Constant[float, 10.0]

    @cm.vectorize
    def mutate(
        x: ScalarFloat,
        noise: ScalarFloat,
        gate: Annotated[bool, cm.Scalar[bool]],
    ) -> ScalarFloat:
        """Gated Gaussian mutation:``x + noise`` where ``gate`` opens.

        Brooding adds Gaussian noise only to the genes flagged by ``gate``;
        gated-off genes copy ``x`` unchanged. Pure elementwise arithmetic,
        so it is a ``@cm.vectorize``kernel (scalar in, scalar out).

        Args:
            x: gene value before mutation.
            noise: Gaussian perturbation for this gene.
            gate:`` True``when this gene mutates.

        Returns:
            the mutated gene value."""
        return x + noise if gate else x

    @staticmethod
    def spawn_larvae(
        rng: np.random.Generator,
        x: NDArray[np.float64],
        n_broadcast: int,
        gcr: float,
        gain: float,
        span: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Build larvae: multi-point crossover pairs plus mutated brooders.

                Shuffles the reef, crossing $n_broadcast // 2$ pairs with two cut
                points (or averaging in one dimension), copies the remaining corals
                as brooders, then applies gated Gaussian mutation with standard
                deviation `` gain * span``. A plain helper because the draws need
        ``ctx.rng``.

                Args:
                    rng: the run's random generator (``ctx.rng``).
                    x: reef positions ``(n, ndim)``.
                    n_broadcast: number of broadcast spawners.
                    gcr: per-gene mutation probability.
                    gain: mutation strength for this epoch.
                    span: per-dimension bound width ``(ndim,)``.

                Returns:
                    the larva matrix ``(n, ndim)``."""
        n, ndim = x.shape
        larvae = []
        order = rng.permutation(n)
        n_pairs = n_broadcast // 2
        for k in range(n_pairs):
            a, b = x[order[2 * k]], x[order[2 * k + 1]]
            if ndim > 1:
                p1, p2 = np.sort(
                    rng.choice(
                        ndim,
                        CoralReefsOptimizationOperatorMixin.BROADCAST_CUTS,
                        replace=False,
                    )
                )
                child = np.concatenate([a[:p1], b[p1:p2], a[p2:]])
            else:
                child = (a + b) / 2.0
            larvae.append(child)
        larvae.extend(x[i].copy() for i in order[2 * n_pairs :])
        young = cm.cast(larvae, float)
        noise = rng.normal(0.0, 1.0, young.shape) * (gain * span)
        gate = np.asarray(rng.random(young.shape) < gcr)
        return np.asarray(
            CoralReefsOptimizationOperatorMixin.mutate(young, noise, gate)
        )

    @staticmethod
    def settle_larvae(
        rng: np.random.Generator,
        reef_x: NDArray[np.float64],
        reef_f: NDArray[np.float64],
        larvae_x: NDArray[np.float64],
        larvae_f: NDArray[np.float64],
        sense: Literal["min", "max"],
        n_trials: int,
    ) -> NDArray[np.bool_]:
        """Try settling each larva in ``n_trials`` random slots.

        A larva occupies the first slot it beats under ``sense`` and stops
        trying; slots that received a new occupant are reported as
        improved. A plain helper because the slot draws need ``ctx.rng``.

        Args:
            rng: the run's random generator (``ctx.rng``).
            reef_x: live reef positions ``(n, ndim)`` (updated in place).
            reef_f: live reef fitnesses ``(n,)`` (updated in place).
            larvae_x: larva positions ``(m, ndim)``.
            larvae_f: larva fitnesses ``(m,)``.
            sense:``"min"``or``"max"``(`` ctx.sense``).
            n_trials: settling attempts per larva.

        Returns:
            boolean mask ``(n,)`` marking improved slots."""
        n = reef_x.shape[0]
        improved = np.zeros(n, dtype=bool)
        for k in range(larvae_x.shape[0]):
            for _ in range(n_trials):
                slot = int(rng.integers(0, n))
                better = bool(
                    cm.is_best(
                        (larvae_f[k : k + 1], reef_f[slot : slot + 1]), sense
                    ).size
                    > 0
                )
                if better:
                    reef_x[slot] = larvae_x[k]
                    reef_f[slot] = larvae_f[k]
                    improved[slot] = True
                    break
        return improved

    @staticmethod
    def score_rows(
        buff: cm.KernelBuffer, rows: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Score ``rows`` through the snapshot buffer in capacity-sized batches.

        The larva matrix can exceed the snapshot capacity, so it is scored
        chunk by chunk, one evaluation per row. A plain helper.

        Args:
            buff: the live kernel buffer (``ctx.buff``).
            rows: candidate matrix ``(m, ndim)``.

        Returns:
            fitness array of shape ``(m,)``."""
        s_pop = cm.PopulationSwarm(buff.snapshot)
        cap = s_pop.size
        out = np.empty(rows.shape[0], dtype=float)
        for start in range(0, rows.shape[0], cap):
            chunk = rows[start : start + cap]
            s_pop.compute[np.arange(chunk.shape[0])] << chunk
            out[start : start + chunk.shape[0]] = cm.cast(s_pop.F[: chunk.shape[0]])
        return out
