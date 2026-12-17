"""Biogeography-based optimization (BBO) family operators.

Vectorized operators shared by every variant in this family."""

from typing import Annotated

import cmenpy as cm
import numpy as np
from numpy.typing import NDArray

from menzoo.operators import OperatorMixin
from menzoo.typing import ScalarFloat

__all__ = ["BiogeographyBasedOptimizationOperatorMixin"]


@cm.module
class BiogeographyBasedOptimizationOperatorMixin(OperatorMixin):
    """Vectorized operators shared by every BBO variant.

    Inheriting this mixin gives a template class the migration/mutation
    blend, the migration-rate profile and the elite restore helper, plus
    every global operator (``clip``,``bounds``,``roulette``,``greedy``,
    ...) from [`OperatorMixin`][menzoo.operators.OperatorMixin]."""

    @cm.vectorize
    def blend(
        x: ScalarFloat,
        donor: ScalarFloat,
        immigrate: Annotated[bool, cm.Scalar[bool]],
        mutate_to: ScalarFloat,
        do_mutate: Annotated[bool, cm.Scalar[bool]],
    ) -> ScalarFloat:
        """Migrate then mutate one SIV of a habitat.

                First the immigration decision selects $x' = donor$ when
        ``immigrate`` else the incumbent ``x``; then the mutation
                decision selects ``mutate_to`` when ``do_mutate`` else ``x'``.
                This is pure elementwise selection, hence``@cm.vectorize ``:
                passing a``(pop, ndim) `` block broadcasts to a matrix.

                Args:
                    x: incumbent SIV value.
                    donor: emigrating donor SIV value.
                    immigrate: whether this SIV immigrates.
                    mutate_to: uniform mutation sample for this SIV.
                    do_mutate: whether this SIV mutates.

                Returns:
                    the migrated and possibly mutated SIV."""
        value = donor if immigrate else x
        return mutate_to if do_mutate else value

    @staticmethod
    def migration_rates(n: int, order: NDArray[np.int64]) -> NDArray[np.float64]:
        """Return the rank-linear emigration profile``mu ``.

                        A plain helper (no numeric kernel needed): the habitat at rank
        ``k `` (worst first) emigrates with $mu_k = (n + 1 - k) / (n + 1)$
                        and immigrates with $1 - mu_k$.

                        Args:
                            n: number of habitats.
                            order: fitness order (best first), shape``(n,) ``.

                        Returns:
                            per-habitat emigration rates, shape``(n,) ``."""
        ranks = np.empty(n, dtype=float)
        ranks[order] = np.arange(1, n + 1, dtype=float)
        return (n + 1.0 - ranks) / (n + 1.0)

    @staticmethod
    def restore_elites(
        buff: cm.KernelBuffer,
        n: int,
        n_elites: int,
        elites: NDArray[np.float64],
    ) -> None:
        """Copy the saved elites over the current worst habitats.

        A plain helper (population bookkeeping, not elementwise math):
        the current population is written into a snapshot buffer with the
        worst``n_elites `` rows replaced by``elites ``, and those rows are
        then assigned back in place.

        Args:
            buff: the live kernel buffer (``ctx.buff``).
            n: population size.
            n_elites: number of elites to restore.
            elites: elite positions, shape ``(n_elites, ndim)``."""
        pop = cm.PopulationSwarm(buff)
        worst = cm.cast(pop.sort[:n])[-n_elites:]
        mask = np.zeros(n, dtype=bool)
        mask[worst] = True
        n_el = cm.PopulationSwarm(buff.snapshot)
        aligned = cm.cast(pop.X[:n], float)
        aligned[worst] = elites
        n_el.compute << aligned
        pop.assign[mask] << n_el.access[mask]  # ty: ignore[invalid-argument-type]
