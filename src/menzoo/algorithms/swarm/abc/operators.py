"""Artificial bee colony (ABC) family operators.

Vectorized operators shared by every variant in this family."""

from typing import Literal

import cmenpy as cm
import numpy as np
from numpy.typing import NDArray

from menzoo.operators import OperatorMixin
from menzoo.typing import ScalarFloat

__all__ = ["ArtificialBeeColonyOperatorMixin"]


@cm.module
class ArtificialBeeColonyOperatorMixin(OperatorMixin):
    """Vectorized operators shared by the artificial bee colony optimizer.

        Inheriting this mixin gives a template class the employed-bee
        perturbation (`employed_step`), the mask-returning elitist
        selection (`greedy_mask`) and the onlooker quality mask
        (`better_mask`), plus every global operator (``clip``,``uniform``,
    ``bounds``, ...) from
        [`OperatorMixin`][menzoo.operators.OperatorMixin]."""

    @cm.vectorize
    def employed_step(
        x: ScalarFloat, partner: ScalarFloat, phi: ScalarFloat
    ) -> ScalarFloat:
        """Nectar-source perturbation $x + phi (x - partner)$.

        Paper Eq. 1: an employed bee moves from its source ``x_i`` toward a
        randomly chosen companion ``x_k`` according to
        $v_i = x_i + phi_ij (x_i - x_k)$, with ``phi_ij`` uniform in
        $[-1, 1]$. A pure per-element combination of the current source,
        the partner and the step weight, so a ``@cm.vectorize``ufunc that
        broadcasts `` (pop, ndim)``blocks.

        Args:
            x: current source coordinates (per bee and dimension).
            partner: companion-source coordinates (same shape).
            phi: perturbing weight `` phi_ij``(same shape).

        Returns:
            one candidate coordinate; call with arrays for a block."""
        return x + phi * (x - partner)

    @staticmethod
    def better_mask(
        new_f: NDArray[np.float64],
        old_f: NDArray[np.float64],
        sense: Literal["min", "max"],
    ) -> NDArray[np.bool_]:
        """Boolean per-row mask where `` new_f``beats `` old_f``.

                A plain helper (not a kernel): it only turns the index array from
        ``cm.is_best`` into a dense mask. Used to build the onlooker
                fitness transform relative to the median source quality.

                Args:
                    new_f: candidate fitness vector ``(pop,)``.
                    old_f: reference fitness vector ``(pop,)``.
                    sense:``"min"``or``"max"``(`` ctx.sense``).

                Returns:
                    boolean mask of rows where ``new_f`` wins."""
        idx = cm.cast(cm.is_best((new_f, old_f), sense), int)
        mask = np.zeros(np.asarray(new_f).shape[0], dtype=bool)
        mask[idx] = True
        return mask

    @staticmethod
    def greedy_mask(
        buff: cm.KernelBuffer,
        pop: cm.PopulationSwarm,
        candidates: NDArray[np.float64],
        sense: Literal["min", "max"],
    ) -> NDArray[np.bool_]:
        """Elitist selection that also reports which rows improved.

        Identical update to [`greedy`][menzoo.operators.greedy] -- the
        candidates are scored in a snapshot buffer and the winners replace
        their parents -- but the winning mask is returned so the caller can
        reset the per-source trial counters.

        Args:
            buff: the live kernel buffer (``ctx.buff``).
            pop: swarm handle over ``buff``.
            candidates:``(pop, ndim)`` challenger matrix.
            sense:``"min"``or``"max"``(`` ctx.sense``).

        Returns:
            boolean mask of rows whose candidate won."""
        n_pop = cm.PopulationSwarm(buff.snapshot)
        n_pop.compute << np.asarray(candidates)
        idx = cm.cast(cm.is_best((n_pop.F, pop.F), sense), int)
        mask = np.zeros(cm.cast(pop.F).shape[0], dtype=bool)
        mask[idx] = True
        pop.assign[idx] << n_pop.access[idx]
        return mask
