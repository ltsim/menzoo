"""Coronavirus Herd Immunity Optimization (CHIO) family operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context
from numpy.typing import NDArray

from menzoo.operators import OperatorMixin
from menzoo.typing import ScalarFloat

__all__ = ["CoronavirusHerdImmunityOptimizationOperatorMixin"]


@cm.module
class CoronavirusHerdImmunityOptimizationOperatorMixin(OperatorMixin):
    """Vectorized operators shared by the CHIO family.

    Inheriting this mixin gives a template class the social-distancing
    kernel (`spread`), the donor lottery (`pick_donors`) and the
    immunity/age selection step (`select`), plus every global operator
    (``uniform``,``bounds``,``clip``, ...) from
    [`OperatorMixin`][menzoo.operators.OperatorMixin].

    Attributes:
        INFECTED_DIVISOR: divisor $3$ of the infected-pool threshold
            $brr/3$ (paper).
        SUSCEPTIBLE_FACTOR: factor $2$ of the susceptible-pool threshold
            $2 brr/3$ (paper).
        RESEED_FRACTION: fraction $0.33$ of the population reseeded when a
            donor pool is empty (developed variant)."""

    #: Divisor 3 of the paper's infected-pool threshold brr/3.
    INFECTED_DIVISOR: cm.Constant[float, 3.0]
    #: Factor 2 of the paper's susceptible-pool threshold 2 brr/3.
    SUSCEPTIBLE_FACTOR: cm.Constant[float, 2.0]
    #: Fraction 0.33 of the population reseeded from an empty donor pool.
    RESEED_FRACTION: cm.Constant[float, 0.33]

    @cm.vectorize
    def spread(x: ScalarFloat, donor: ScalarFloat, rate: ScalarFloat) -> ScalarFloat:
        """Social-distancing step $x + r * (x - donor)$.

                The paper's normalized social distance is elementwise, so a
        ``@cm.vectorize``kernel suffices:`` x``,``donor`` and the per-gene
                distancing ``rate`` are all ``(pop, ndim)`` blocks.

                Args:
                    x: current gene.
                    donor: donor gene copied by the individual.
                    rate: social-distancing factor for this gene.

                Returns:
                    one distanced gene."""
        return x + rate * (x - donor)

    @staticmethod
    def pick_donors(
        rng: np.random.Generator,
        n: int,
        ndim: int,
        sense: str,
        brr: float,
        immunity: NDArray[np.int64],
        x: NDArray[np.float64],
        f: NDArray[np.float64],
        reseed_empty: bool,
    ) -> tuple[
        NDArray[np.float64], NDArray[np.float64], NDArray[np.bool_], NDArray[np.int64]
    ]:
        """Draw a donor gene for every individual (paper distancing rule).

                For each gene a uniform draw ``r`` selects the donor pool: infected
                when $r < brr/3$, susceptible when $r < 2 brr/3$ and immune
                otherwise. The immune pool donates its best member. If a pool is
                empty it is reseeded (developed variant) or the gene is skipped. A
                plain helper (not a kernel): it needs ``ctx.rng`` and scans pools.

                Args:
                    rng: the run's random generator (``ctx.rng``).
                    n: population size.
                    ndim: problem dimensions.
                    sense:``"min"``or``"max"``(`` ctx.sense``).
                    brr: basic reproduction rate in ``[0, 1]``.
                    immunity: per-individual state ``0``/``1``/``2`` ``(n,)``.
                    x: current positions ``(n, ndim)``.
                    f: current fitness values ``(n,)``.
                    reseed_empty: reseed an empty donor pool instead of skipping.

                Returns:
        ``(donor, rate, corona, immunity)``."""
        cls = CoronavirusHerdImmunityOptimizationOperatorMixin
        donor = x.copy()
        rate = np.zeros_like(x)
        corona = np.zeros(n, dtype=bool)
        for i in range(n):
            for j in range(ndim):
                r = float(rng.random())
                if r < brr / cls.INFECTED_DIVISOR:
                    cand = np.where(immunity == 1)[0]
                    if cand.size == 0:
                        if reseed_empty:
                            pick = rng.choice(
                                n,
                                max(
                                    1,
                                    int(cls.RESEED_FRACTION * n),
                                ),
                                replace=False,
                            )
                            immunity[pick] = 1
                            cand = np.where(immunity == 1)[0]
                        else:
                            continue
                    s = int(rng.choice(cand))
                    donor[i, j] = x[s, j]
                    rate[i, j] = float(rng.random())
                    corona[i] = True
                elif r < cls.SUSCEPTIBLE_FACTOR * brr / cls.INFECTED_DIVISOR:
                    cand = np.where(immunity == 0)[0]
                    if cand.size == 0:
                        if reseed_empty:
                            pick = rng.choice(
                                n,
                                max(
                                    1,
                                    int(cls.RESEED_FRACTION * n),
                                ),
                                replace=False,
                            )
                            immunity[pick] = 0
                            cand = np.where(immunity == 0)[0]
                        else:
                            continue
                    s = int(rng.choice(cand))
                    donor[i, j] = x[s, j]
                    rate[i, j] = float(rng.random())
                elif r < brr:
                    cand = np.where(immunity == 2)[0]
                    if cand.size == 0:
                        continue
                    s = (
                        int(cand[int(np.argmin(f[cand]))])
                        if sense == "min"
                        else int(cand[int(np.argmax(f[cand]))])
                    )
                    donor[i, j] = x[s, j]
                    rate[i, j] = float(rng.random())
        return donor, rate, corona, immunity

    @staticmethod
    def select(
        ctx: Context,
        pop: cm.PopulationSwarm,
        new_x: NDArray[np.float64],
        immunity: NDArray[np.int64],
        age: NDArray[np.float64],
        max_age: int,
        corona: NDArray[np.bool_],
    ) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
        """Keep improving rows, then advance immunity and age.

        Survivors replace their parents through ``cm.is_best``; then an
        infected individual whose fitness beats the herd mean recovers
        (state ``1``), a recovered one that loses to the mean becomes immune
        (state ``2``), and an aged infected individual dies and respawns
        inside the bounds. The current best is never killed so ``solve()``
        reports the best solution found. A plain helper: it mutates the
        live population and needs ``ctx.rng``.

        Args:
            ctx: run context (buffer, bounds, RNG and sense).
            pop: swarm handle over ``ctx.buff``.
            new_x: distanced candidates ``(n, ndim)``.
            immunity: per-individual state ``(n,)`` updated in place.
            age: per-individual age ``(n,)`` updated in place.
            max_age: infected lifetime before death/respawn.
            corona: which individuals copied an infected donor ``(n,)``.

        Returns:
            updated ``(immunity, age)``."""
        n = pop.size
        n_pop = cm.PopulationSwarm(ctx.buff.snapshot)
        n_pop.compute << cm.cast(new_x)
        nf = cm.cast(n_pop.F[:n], dtype=float)
        f = cm.cast(pop.F[:n], float)
        won = np.zeros(n, dtype=bool)
        won[cm.is_best((nf, f), ctx.sense)] = True
        pop.assign[won] << n_pop.access[won]  # ty: ignore[invalid-argument-type]
        f2 = cm.cast(pop.F[:n], float)
        best_idx = int(cm.best_index(f2, ctx.sense))
        mean = float(np.mean(f2))
        for i in range(n):
            if won[i]:
                pass
            else:
                age[i] += 1.0
            if (
                bool(corona[i])
                and int(cm.best_index([nf[i], mean], ctx.sense)) == 0
                and immunity[i] == 0
            ):
                immunity[i] = 1
                age[i] = 1.0
            if int(cm.best_index([mean, nf[i]], ctx.sense)) == 0 and immunity[i] == 1:
                immunity[i] = 2
                age[i] = 0.0
            # Never kill the current best: solve() reports the buffer best,
            # so a fatality must not destroy the best solution found.
            if age[i] >= max_age and immunity[i] == 1 and i != best_idx:
                immunity[i] = 0
                age[i] = 0.0
                rr = ctx.bounds.sample(ctx.rng, 1)
                b2 = cm.PopulationSwarm(ctx.buff.snapshot)
                b2.compute << cm.cast(rr)
                pop.assign[cm.cast([i])] << b2.access[cm.cast([0])]
        return immunity, age
