"""Dwarf Mongoose Optimization Algorithm (DMOA) family operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context
from numpy.typing import NDArray

from menzoo.operators import OperatorMixin
from menzoo.typing import FloatMatrix

__all__ = ["DwarfMongooseOptimizationAlgorithmOperatorMixin"]


@cm.module
class DwarfMongooseOptimizationAlgorithmOperatorMixin(OperatorMixin):
    """Vectorized operators shared by every dwarf mongoose variant.

    Inheriting this mixin gives a template class the forage/scout
    operators (`dmoa_forage`,`dmoa_scout`), the cycle
    orchestration (`dmoa_cycle`) plus every global operator
    (``roulette``,``greedy``,``clip``,``bounds``,``uniform``, ...)
    from [`OperatorMixin`][menzoo.operators.OperatorMixin].

    Attributes:
        CF_EXPONENT: exponent shaping the time-varying sleeping-mound factor
            $c_f = (1 - t)^{2t}$ (Agbaje et al. 2022, cycle factor).
        VOCALIZATION_DIVISOR: half-width divisor of the peep perturbation
            $phi = peep / 2$ (Agbaje et al. 2022, vocalization)."""

    #: Exponent shaping the time-varying sleeping-mound factor
    #: $c_f = (1 - t)^{2t}$ (Agbaje et al. 2022, cycle factor).
    CF_EXPONENT: cm.Constant[float, 2.0]

    #: Half-width divisor of the peep perturbation $\phi = peep / 2$
    #: (Agbaje et al. 2022, vocalization).
    VOCALIZATION_DIVISOR: cm.Constant[float, 2.0]

    @cm.precompile(parallel=True)
    def dmoa_forage(
        alpha: FloatMatrix,
        other: FloatMatrix,
        phi: FloatMatrix,
    ) -> FloatMatrix:
        """Vocalization-driven forage step from ``alpha`` away/toward ``other``.

                $alpha' = alpha + phi * (alpha - other)$ (Agbaje et al. 2022,
                the peep vocalization move). Rows are independent, so it is a
        ``@cm.precompile(parallel=True)``kernel.

                Args:
                    alpha: leading positions `` (pop, ndim)``.
                    other: companion positions ``(pop, ndim)``.
                    phi: vocalization perturbations ``(pop, ndim)``.

                Returns:
                    candidate positions ``(pop, ndim)``."""
        out = np.empty_like(alpha)
        for i in cm.prange(alpha.shape[0]):
            for j in range(alpha.shape[1]):
                out[i, j] = alpha[i, j] + phi[i, j] * (alpha[i, j] - other[i, j])
        return out

    @cm.precompile(parallel=True)
    def dmoa_scout(
        x: FloatMatrix,
        guide: FloatMatrix,
        phi: FloatMatrix,
        cf: FloatMatrix,
        sign: FloatMatrix,
    ) -> FloatMatrix:
        """Scout movement of ``x`` around ``guide`` scaled by ``cf``.

        $x' = x + sign * cf * phi * (x - guide)$ (Agbaje et al. 2022,
        the sleeping-mound scouting move). Rows are independent, so it is
        a ``@cm.precompile(parallel=True)``kernel.

        Args:
            x: current positions `` (pop, ndim)``.
            guide: reference (guide or mound) positions ``(pop, ndim)``.
            phi: random perturbations ``(pop, ndim)``.
            cf: movement scaling ``(pop, ndim)``.
            sign: movement directions ``(pop, ndim)`` in ${-1, +1}$.

        Returns:
            candidate positions ``(pop, ndim)``."""
        out = np.empty_like(x)
        for i in cm.prange(x.shape[0]):
            for j in range(x.shape[1]):
                out[i, j] = x[i, j] + sign[i, j] * cf[i, j] * phi[i, j] * (
                    x[i, j] - guide[i, j]
                )
        return out

    def dmoa_cycle(
        self,
        e: int,
        ctx: Context,
        peep: float,
        abandon_limit: float,
        counter: NDArray[np.float64],
        tau: float,
        best_guided: bool,
        baby_range: int,
    ) -> tuple[NDArray[np.float64], float]:
        """Run one DMOA foraging/scouting cycle; return ``(counter, tau)``.

        Orchestrates the three phases: alpha-led foraging
        (`dmoa_forage`), sleeping-mound scouting with babysitter
        replacement, and collective movement around the sleeping mound
        (`dmoa_scout`).

        Args:
            e: current epoch index.
            ctx: run context.
            peep: vocalization coefficient.
            abandon_limit: stagnation trials before relocation.
            counter: per-agent stagnation counters ``(pop,)``.
            tau: previous pack sleeping-mound quality.
            best_guided: use the global best (developed variant).
            baby_range: babysitter prefix length (0 = whole pack).

        Returns:
            updated ``(counter, tau)``."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        if counter.shape != (n,):
            counter = np.zeros(n, dtype=float)
        x = cm.cast(pop.X[:n], float)
        f = cm.cast(pop.F[:n], float)
        low, high = self.bounds(bounds)
        t = e / ctx.epochs
        cf = (1.0 - t) ** (self.CF_EXPONENT * t)
        value = np.array(f) if ctx.sense == "min" else -np.array(f)
        weights = np.exp(-value / (float(np.mean(value)) + 1e-12))

        # Phase 1: alpha-led foraging.
        alpha_idx = np.array([self.roulette(rng, weights) for _ in range(n)])
        kvals = np.array(
            [rng.choice([k for k in range(n) if k != i]) for i in range(n)]
        )
        phi = (peep / self.VOCALIZATION_DIVISOR) * rng.uniform(-1.0, 1.0, (n, ndim))
        c1 = self.dmoa_forage(x[alpha_idx], x[kvals], phi)
        self.greedy(ctx.buff, pop, self.clip(c1, low, high), ctx.sense)

        # Phase 2: sleeping-mound scouting.
        x = cm.cast(pop.X[:n], float)
        kvals = np.array(
            [rng.choice([k for k in range(n) if k != i]) for i in range(n)]
        )
        phi = (peep / self.VOCALIZATION_DIVISOR) * rng.uniform(-1.0, 1.0, (n, ndim))
        c2 = self.clip(self.dmoa_forage(x, x[kvals], phi), low, high)
        s_pop = cm.PopulationSwarm(ctx.buff.snapshot)
        s_pop.compute << c2
        sf = cm.cast(s_pop.F[:n], float)
        sign = 1.0 if ctx.sense == "min" else -1.0
        denom = np.maximum(np.maximum(sign * sf, sign * f), 1e-12)
        sm = sign * (sf - f) / denom
        mask = cm.is_best((sf, f), ctx.sense)
        pop.assign[mask] << s_pop.access[mask]  # ty: ignore[invalid-argument-type]
        won = np.zeros(n, dtype=bool)
        won[cm.cast(mask, int)] = True
        counter = counter.copy()
        counter[~won] += 1.0

        # Babysitters: reinitialize stagnated agents.
        x = cm.cast(pop.X[:n], float)
        fresh = rng.uniform(low, high, (n, ndim))
        stuck = counter >= abandon_limit
        if best_guided:
            x = np.where(stuck[:, None], fresh, x)
        else:
            lim = min(baby_range, n)
            seg = np.where(stuck[:lim, None], fresh[:lim], x[:lim])
            x = x.copy()
            x[:lim] = seg
        counter = np.where(stuck, 0.0, counter)
        self.greedy(ctx.buff, pop, self.clip(x, low, high), ctx.sense)

        # Phase 3: collective movement around the sleeping mound.
        new_tau = float(np.mean(sm))
        phi = (peep / self.VOCALIZATION_DIVISOR) * rng.uniform(-1.0, 1.0, (n, ndim))
        cfmat = np.full((n, ndim), float(cf)) * rng.random((n, ndim))
        x = cm.cast(pop.X[:n], float)
        if best_guided:
            gbest = x[int(cm.best_index(cm.cast(pop.F[:n]), ctx.sense))]
            guide = np.repeat(gbest[None, :], n, axis=0)
            up = np.repeat(np.where(new_tau > sm, -1.0, 1.0)[:, None], ndim, axis=1)
            # step around gbest: leading rows start there, the others at x
            step = self.dmoa_scout(guide, sm[:, None] * x, phi, cfmat, up) - guide
            c3 = np.where(up < 0, guide, x) + step
        else:
            mound = sm[:, None] * np.ones_like(x)
            up = np.full((n, ndim), -1.0 if new_tau > tau else 1.0)
            c3 = self.dmoa_scout(x, mound, phi, cfmat, up)
        self.greedy(ctx.buff, pop, self.clip(c3, low, high), ctx.sense)
        return counter, new_tau
