"""Evolutionary programming (EP) family operators.

Vectorized operators shared by every variant in this family."""

from typing import Literal

import cmenpy as cm
import numpy as np
from numpy.typing import NDArray

from menzoo.operators import OperatorMixin
from menzoo.typing import ScalarFloat

__all__ = ["EvolutionaryProgrammingOperatorMixin"]


@cm.module
class EvolutionaryProgrammingOperatorMixin(OperatorMixin):
    """Vectorized operators shared by every evolutionary-programming variant.

        Inheriting this mixin gives a template class the self-adaptive
        mutation kernel (`mutate`), the tournament tally
        (`tournament_winners`) and the breeding epoch
        (`offspring`), plus every global operator (``levy``,``clip``,
    ``bounds``, ...) from
        [`OperatorMixin`][menzoo.operators.OperatorMixin].

        Attributes:
            SIGMA_INIT_SPAN: initial ``sigma`` width as a fraction of the
                bound span (Fogel et al. 1966)."""

    #: Initial ``sigma`` width as a fraction of the bound span
    #: (Fogel et al. 1966).
    SIGMA_INIT_SPAN: cm.Constant[float, 0.05]

    @cm.vectorize
    def mutate(x: ScalarFloat, sigma: ScalarFloat, steps: ScalarFloat) -> ScalarFloat:
        """Self-adaptive mutation:``x + sigma * steps`` (elementwise).

                Each child gene is the parent gene plus its own strategy parameter
                times a unit step. Pure elementwise arithmetic, so it is a
        ``@cm.vectorize``kernel (scalar in, scalar out).

                Args:
                    x: parent gene value.
                    sigma: strategy parameter (step size) for this gene.
                    steps: unit Gaussian draw for this gene.

                Returns:
                    the child gene value."""
        return x + sigma * steps

    @staticmethod
    def tournament_winners(
        rng: np.random.Generator,
        fit: NDArray[np.float64],
        sense: Literal["min", "max"],
        n_bouts: int,
        n_keep: int,
    ) -> NDArray[np.int64]:
        """Rank a pool by stochastic-tournament wins and keep the best.

        Every individual meets `` n_bouts``random foes; each bout awards a
        win to the better of the pair under `` sense``. The ``n_keep``
        highest win counts survive (stable order breaks ties). A plain
        helper because the pairing needs ``ctx.rng``.

        Args:
            rng: the run's random generator (``ctx.rng``).
            fit: fitness of the merged pool ``(m,)``.
            sense:``"min"``or``"max"``(`` ctx.sense``).
            n_bouts: tournament bouts per individual.
            n_keep: number of survivors to return.

        Returns:
            indices of the surviving rows, best first."""
        m = fit.shape[0]
        wins = np.zeros(m, dtype=float)
        foe = rng.integers(0, m, (m, max(1, n_bouts)))
        for i in range(m):
            for k in range(foe.shape[1]):
                j = int(foe[i, k])
                if i == j:
                    continue
                if cm.is_best((fit[i : i + 1], fit[j : j + 1]), sense).size > 0:
                    wins[i] += 1.0
                else:
                    wins[j] += 1.0
        return np.asarray(np.argsort(-wins, kind="stable")[:n_keep])

    @staticmethod
    def offspring(
        rng: np.random.Generator,
        x: NDArray[np.float64],
        sigma: NDArray[np.float64],
        _ndim: int,
        use_levy: bool,
        levy_beta: float,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Mutate parents and adapt their strategy parameters for one epoch.

                With ``use_levy`` the children take Levy steps and ``sigma`` is left
                unchanged; otherwise the children take Gaussian steps and ``sigma``
                itself mutates log-normally, $sigma' = |sigma + N(0, 1) sqrt|sigma||$
                floored at $1e-12$. A plain helper (the draws need ``ctx.rng``).

                Args:
                    rng: the run's random generator (``ctx.rng``).
                    x: parent positions ``(pop, ndim)``.
                    sigma: parent strategy parameters ``(pop, ndim)``.
                    _ndim: problem dimensions (kept for signature parity).
                    use_levy: use Levy steps instead of Gaussian ones.
                    levy_beta: Levy stability exponent (when ``use_levy``).

                Returns:
        ``(children, child_sigma)`` matrices."""
        if use_levy:
            steps = EvolutionaryProgrammingOperatorMixin.levy(rng, x.shape, levy_beta)
            children = x + np.abs(sigma) * steps
            child_sig = np.abs(sigma)
        else:
            steps = rng.normal(0.0, 1.0, x.shape)
            children = EvolutionaryProgrammingOperatorMixin.mutate(
                x, np.abs(sigma), steps
            )
            child_sig = np.abs(sigma) + rng.normal(0.0, 1.0, x.shape) * np.sqrt(
                np.abs(sigma)
            )
            child_sig = np.maximum(child_sig, 1e-12)
        return children, child_sig
