"""Evolution strategy (ES) family operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm
import numpy as np
from numpy.typing import NDArray

from menzoo.operators import OperatorMixin
from menzoo.typing import ScalarFloat

__all__ = ["EvolutionStrategiesOperatorMixin"]


@cm.module
class EvolutionStrategiesOperatorMixin(OperatorMixin):
    """Vectorized operators shared by every evolution-strategy variant.

        Inheriting this mixin gives a template class the isotropic mutation
        kernel (`mutate`), lognormal adaptation (`adapt_sigma`),
        chunked scoring (`score_batch`) and truncation selection
        (`mu_plus_lambda`), plus every global operator (``levy``,
    ``clip``,``bounds``, ...) from
        [`OperatorMixin`][menzoo.operators.OperatorMixin].

        Attributes:
            SIGMA_INIT_SPAN: initial ``sigma`` width as a fraction of the
                bound span (Rechenberg 1973; Schwefel 1977).
            SCHWEFEL_TAU_SCALE: denominator factor of Schwefel's global and
                local learning rates (Schwefel 1977)."""

    #: Initial ``sigma`` width as a fraction of the bound span
    #: (Rechenberg 1973; Schwefel 1977).
    SIGMA_INIT_SPAN: cm.Constant[float, 0.05]
    #: Denominator factor of Schwefel's tau/tau' learning rates
    #: (Schwefel 1977).
    SCHWEFEL_TAU_SCALE: cm.Constant[float, 2.0]

    @cm.vectorize
    def mutate(x: ScalarFloat, sigma: ScalarFloat, steps: ScalarFloat) -> ScalarFloat:
        """Isotropic mutation:``x + sigma * steps`` (elementwise).

                Each child gene is the parent gene plus its own strategy parameter
                times a unit Gaussian step. Pure elementwise arithmetic, so it is a
        ``@cm.vectorize``kernel (scalar in, scalar out).

                Args:
                    x: parent gene value.
                    sigma: strategy parameter (step size) for this gene.
                    steps: unit Gaussian draw for this gene.

                Returns:
                    the child gene value."""
        return x + sigma * steps

    @staticmethod
    def adapt_sigma(
        rng: np.random.Generator,
        sigma: NDArray[np.float64],
        ndim: int,
    ) -> NDArray[np.float64]:
        """Adapt strategy parameters by Schwefel's lognormal rule.

        $sigma' = |sigma| exp(tau_p N(0, 1) + tau N(0, 1))$ with a single
        global draw per row and one local draw per gene,
        $tau = 1 / sqrt(2 sqrt(ndim))$ and $tau_p = 1 / sqrt(2 ndim)$.
        A plain helper because the draws need `` ctx.rng``.

        Args:
            rng: the run's random generator (``ctx.rng``).
            sigma: strategy parameters to adapt ``(rows, ndim)``.
            ndim: problem dimensions (sets the learning rates).

        Returns:
            the adapted ``sigma`` floored at $1e-12$."""
        tau = 1.0 / np.sqrt(EvolutionStrategiesOperatorMixin.SCHWEFEL_TAU_SCALE * ndim)
        tau_p = 1.0 / np.sqrt(
            EvolutionStrategiesOperatorMixin.SCHWEFEL_TAU_SCALE * np.sqrt(ndim)
        )
        global_step = rng.normal(0.0, 1.0, (sigma.shape[0], 1))
        local_step = rng.normal(0.0, 1.0, sigma.shape)
        adapted = np.abs(sigma) * np.exp(tau_p * global_step + tau * local_step)
        return np.asarray(np.maximum(adapted, 1e-12))

    @staticmethod
    def score_batch(
        buff: cm.KernelBuffer, rows: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Score ``rows`` through the snapshot buffer in capacity-sized batches.

        One evaluation per row. A plain helper.

        Args:
            buff: the live kernel buffer (``ctx.buff``).
            rows: candidate matrix ``(m, ndim)``.

        Returns:
            fitness array of shape ``(m,)``."""
        s_pop = cm.PopulationSwarm(buff.snapshot)
        cap = max(1, s_pop.size)
        out = np.empty(rows.shape[0], dtype=float)
        for start in range(0, rows.shape[0], cap):
            chunk = rows[start : start + cap]
            s_pop.compute[np.arange(chunk.shape[0])] << chunk
            out[start : start + chunk.shape[0]] = cm.cast(s_pop.F[: chunk.shape[0]])
        return out

    @staticmethod
    def mu_plus_lambda(
        pop: cm.PopulationSwarm,
        _all_x: NDArray[np.float64],
        all_f: NDArray[np.float64],
        sense: str,
    ) -> NDArray[np.int64]:
        """Return indices of the best ``pop.size`` rows of the merged pool.

        $(mu + lambda)$ truncation: parents and children compete on equal
        terms, so an improving child always displaces the worst survivor.
        A plain helper over the fitness ordering.

        Args:
            pop: swarm handle whose ``size`` sets ``mu``.
            _all_x: merged parent-plus-child matrix,
                unused (signature parity).
            all_f: merged fitness vector.
            sense:``"min"``or``"max"``(`` ctx.sense``).

        Returns:
            indices of the surviving rows, best first."""
        order = np.argsort(all_f) if sense == "min" else np.argsort(-all_f)
        return np.asarray(order[: pop.size])
