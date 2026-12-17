"""Tabu search (TS) family operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm
import numpy as np
from numpy.typing import NDArray

from menzoo.operators import OperatorMixin
from menzoo.typing import ScalarFloat

__all__ = ["TabuSearchOperatorMixin"]


@cm.module
class TabuSearchOperatorMixin(OperatorMixin):
    """Vectorized operators for the tabu-search family.

    Inheriting this mixin gives a template class the Gaussian neighbour
    offset (`offset`) and the tabu-aware neighbour sampler (`draw`), plus
    every global operator (``uniform``, ``clip``, ``bounds``, ...) from
    [`OperatorMixin`][menzoo.operators.OperatorMixin].

    Attributes:
        MIN_STEP: floor of the neighbourhood step after the patience
            halvings.
        REDRAW_ATTEMPTS: cap on redrawing candidates inside the tabu
            radius."""

    #: floor of the neighbourhood step after the patience halvings
    #: (Glover 1989).
    MIN_STEP: cm.Constant[float, 1e-6]

    #: cap on redrawing candidates inside the tabu radius
    #: (Chelouah & Siarry 2000).
    REDRAW_ATTEMPTS: cm.Constant[int, 5]

    @cm.vectorize
    def offset(centre: ScalarFloat, span: ScalarFloat) -> ScalarFloat:
        """Offset one gene by a sampled Gaussian step: ``centre + span``.

        Pure elementwise arithmetic, so a ``@cm.vectorize`` ufunc.

        Args:
            centre: base gene value.
            span: sampled offset for this gene.

        Returns:
            the neighbouring gene value."""
        return centre + span

    @staticmethod
    def draw(
        rng: np.random.Generator,
        cur: NDArray[np.float64],
        step: float,
        span: NDArray[np.float64],
        low: NDArray[np.float64],
        high: NDArray[np.float64],
        size: int,
        tabu: NDArray[np.float64],
        tabu_radius: float,
        attempts: int,
    ) -> NDArray[np.float64]:
        """Sample Gaussian neighbours around ``cur`` and redraw tabu hits.

        A plain helper (not a kernel): sampling and redrawing need
        ``ctx.rng``. Candidates within ``tabu_radius`` of any point in
        ``tabu`` (normalized by the per-dimension box span) are redrawn,
        at most ``attempts`` times.

        Args:
            rng: the run's random generator (``ctx.rng``).
            cur: current point ``(ndim,)``.
            step: neighbourhood step as a fraction of the box span.
            span: per-dimension box spans ``(ndim,)``.
            low: per-dimension lower bounds ``(ndim,)``.
            high: per-dimension upper bounds ``(ndim,)``.
            size: number of neighbours to draw.
            tabu: recently visited points ``(m, ndim)``.
            tabu_radius: forbidden normalized radius around ``tabu``.
            attempts: cap on redraw rounds.

        Returns:
            clipped neighbour block ``(size, ndim)``."""
        safe_span = np.where(span > 0.0, span, 1.0)

        def sample(k: int) -> NDArray[np.float64]:
            """Draw and clip ``k`` Gaussian neighbours around ``cur``."""
            noise = rng.standard_normal((k, cur.size)) * step * span
            centre = np.broadcast_to(cur, (k, cur.size))
            return np.asarray(
                OperatorMixin.clip(
                    TabuSearchOperatorMixin.offset(centre, noise), low, high
                ),
                dtype=float,
            )

        cand = sample(size)
        for _ in range(attempts):
            if tabu.shape[0] == 0:
                break
            gap = np.abs((cand[:, None, :] - tabu[None, :, :]) / safe_span)
            banned = (gap.max(axis=2) < tabu_radius).any(axis=1)
            if not banned.any():
                break
            cand[banned] = sample(int(banned.sum()))
        return cand
