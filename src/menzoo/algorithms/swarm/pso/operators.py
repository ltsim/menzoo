"""Particle swarm optimization (PSO) family operators.

Vectorized operators shared by every variant in this family."""

import math
from typing import Literal

import cmenpy as cm
import numpy as np
from numpy.typing import NDArray

from menzoo.operators import OperatorMixin
from menzoo.typing import FloatMatrix, FloatVector, ScalarFloat

__all__ = ["ParticleSwarmOptimizationOperatorMixin"]


@cm.module
class ParticleSwarmOptimizationOperatorMixin(OperatorMixin):
    """Vectorized operators shared by every particle swarm optimizer.

        Inheriting this mixin gives a template class the velocity updates
        (`velocity`,`phasor`), the personal-best tracker
        (`_track_bests`) plus every global operator (``uniform``,
    ``clip``,``greedy``,``beats``, ...) from
        [`OperatorMixin`][menzoo.operators.OperatorMixin].

    Attributes:
        VELOCITY_CLAMP: share of the search span allowed per velocity component
        CHAOS_SEED: initial state of the logistic map"""

    #: share of the search span allowed per velocity component.
    VELOCITY_CLAMP: cm.Constant[float, 0.2]
    #: initial state of the logistic map.
    CHAOS_SEED: cm.Constant[float, 0.7]

    @cm.vectorize
    def velocity(
        x: FloatMatrix,
        v: FloatMatrix,
        pb: FloatMatrix,
        gb: FloatVector,
        w: ScalarFloat,
        c1: ScalarFloat,
        c2: ScalarFloat,
        r1: FloatMatrix,
        r2: FloatMatrix,
    ) -> ScalarFloat:
        """Compute the standard PSO velocity update.

        For particle ``i`` and dimension ``j``:

        $V' = w * V + c1 * r1 * (pbest - X) + c2 * r2 * (gbest - X)$.

        The inertia ``w``, the cognitive/social coefficients ``c1``/``c2``
        and the two random matrices set the flight. Every gene is a scalar
        function of its own position, velocity, personal best and the
        per-dimension global best, so a ``@cm.vectorize``kernel applies
        the update elementwise.

        Args:
            x: current positions `` (pop, ndim)``.
            v: current velocities ``(pop, ndim)``.
            pb: personal bests ``(pop, ndim)``.
            gb: global best position ``(ndim,)``.
            w: inertia weight (scalar).
            c1: cognitive acceleration coefficient (scalar).
            c2: social acceleration coefficient (scalar).
            r1: cognitive random matrix ``(pop, ndim)`` in ``[0, 1]``.
            r2: social random matrix ``(pop, ndim)`` in ``[0, 1]``.

        Returns:
            candidate velocities ``(pop, ndim)``."""
        return float(w * v + c1 * r1 * (pb - x) + c2 * r2 * (gb - x))

    @cm.vectorize
    def velocity_cognitive(
        x: FloatMatrix,
        v: FloatMatrix,
        exempl: FloatMatrix,
        w: ScalarFloat,
        c: ScalarFloat,
        r: FloatMatrix,
    ) -> ScalarFloat:
        """Compute the exemplar-only (CL-PSO) velocity update.

        For particle ``i`` and dimension ``j``:

        $V' = w * V + c * r * (exempl - X)$.

        Omits the global-best term (Liang et al., 2006, Eq. 5).

        Args:
            x: current positions ``(pop, ndim)``.
            v: current velocities ``(pop, ndim)``.
            exempl: per-dimension exemplar positions ``(pop, ndim)``.
            w: inertia weight (scalar).
            c: acceleration coefficient (scalar).
            r: random matrix ``(pop, ndim)`` in ``[0, 1]``.

        Returns:
            candidate velocities ``(pop, ndim)``."""
        return float(w * v + c * r * (exempl - x))

    # REVIEW(cmenlab): parallel=True only applies when the model sets it too; see the
    # REVIEW(cmenlab): note on GWO hunt about fork safety.
    @cm.precompile(parallel=True)
    def phasor(
        x: FloatMatrix,
        pb: FloatMatrix,
        gb: FloatVector,
        ee: FloatVector,
        tt: FloatVector,
        vmax: FloatMatrix,
    ) -> FloatMatrix:
        """Phasor PSO velocity update with per-gene clamping.

                For particle ``i`` and dimension ``j`` the raw velocity is

                $V = ee_i * (pbest - X) + tt_i * (gbest - X)$,

                then clamped gene-wise into $[-vmax, vmax]$. Here ``ee`` and
        ``tt`` are the phasor coefficients ``|cos d|^aa``and
        ``|sin d|^bb``. A ``@cm.precompile(parallel=True)``kernel
                (`` cm.prange``over the swarm): rows are independent, but the
                per-particle phasor coefficients and the per-gene clamp cannot be
                expressed as a single elementwise ufunc.

                Args:
                    x: current positions `` (pop, ndim)``.
                    pb: personal bests ``(pop, ndim)``.
                    gb: global best position ``(ndim,)``.
                    ee: cognitive phasor coefficient per particle ``(pop,)``.
                    tt: social phasor coefficient per particle ``(pop,)``.
                    vmax: per-gene velocity limit ``(pop, ndim)``.

                Returns:
                    candidate velocities ``(pop, ndim)``."""
        out = np.empty_like(x)
        for i in cm.prange(x.shape[0]):
            for j in range(x.shape[1]):
                v = ee[i] * (pb[i, j] - x[i, j]) + tt[i] * (gb[j] - x[i, j])
                if math.isnan(v):
                    v = 0.0
                v = max(v, -vmax[i, j])
                v = min(v, vmax[i, j])
                out[i, j] = v
        return out

    @staticmethod
    def safe_best_index(
        f: NDArray[np.float64],
        sense: Literal["min", "max"],
    ) -> int:
        """Return the index of the best finite fitness, ignoring ``NaN``/``inf``.

        Non-finite values are mapped to the worst value for ``sense`` so they
        cannot poison ``gbest`` selection.

        Args:
            f: fitness vector ``(pop,)``.
            sense: ``"min"`` or ``"max"`` (``ctx.sense``).

        Returns:
            index of the best entry."""
        arr = np.asarray(f, dtype=float)
        worst = np.inf if sense == "min" else -np.inf
        clean = np.where(np.isfinite(arr), arr, worst)
        return int(cm.best_index(clean, sense))

    @staticmethod
    def _track_bests(
        pop: cm.PopulationSwarm,
        new_x: NDArray[np.float64],
        pb: NDArray[np.float64],
        pbf: NDArray[np.float64],
        sense: Literal["min", "max"],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Score a moved block and update the personal bests.

        Particles move unconditionally; the personal bests track history.
        The moved block is scored in the live buffer, then the personal
        best position/fitness of every improving particle is overwritten.
        Non-finite fitnesses are mapped to the worst value for ``sense`` so
        they cannot overwrite a valid personal best or poison ``gbest``.

        Args:
            pop: swarm handle over the live buffer.
            new_x: clipped moved positions ``(pop, ndim)``.
            pb: current personal bests ``(pop, ndim)``.
            pbf: current personal best fitnesses ``(pop,)``.
            sense:``"min"``or``"max"``(`` ctx.sense``).

        Returns:
            the updated ``(pb, pbf)`` pair."""
        pop.compute << new_x
        moved = cm.cast(pop.X[: pop.size], float)
        f = cm.cast(pop.F[: pop.size], float)
        pb = np.asarray(pb)
        pbf = np.asarray(pbf)
        worst = np.inf if sense == "min" else -np.inf
        f_clean = np.where(np.isfinite(f), f, worst)
        pbf_clean = np.where(np.isfinite(pbf), pbf, worst)
        pbmask = cm.is_best((f_clean, pbf_clean), sense)
        pb[pbmask] = moved[pbmask]
        pbf[pbmask] = f_clean[pbmask]
        return pb, pbf
