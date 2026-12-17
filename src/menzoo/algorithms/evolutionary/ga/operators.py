"""Genetic algorithm (GA) family operators.

Vectorized operators shared by every variant in this family."""

from typing import Final, Literal

import cmenpy as cm
import numpy as np
from numpy.typing import NDArray

from menzoo.operators import OperatorMixin

__all__ = [
    "CROSSOVER_DEFAULT",
    "SELECTION_DEFAULT",
    "GeneticAlgorithmOperatorMixin",
]

#: Default parent-selection scheme shared by every GA variant.
SELECTION_DEFAULT: Final = "tournament"
#: Default crossover scheme shared by the generic GA variant.
CROSSOVER_DEFAULT: Final = "uniform"


@cm.module
class GeneticAlgorithmOperatorMixin(OperatorMixin):
    """Vectorized operators shared by every genetic-algorithm variant.

    Inheriting this mixin gives a template class the breeding helpers
    (`select_parents`,`crossover_rows`,`children`) and the inherited
    crossover/mutation kernels (`arith_blend`,`perturb`), plus
    every global operator (``clip``,``bounds``,``greedy``, ...) from
    [`OperatorMixin`][menzoo.operators.OperatorMixin].

    Attributes:
        UNIFORM_COIN: per-gene fair coin of uniform crossover.
        MUTATION_SCALE: Gaussian mutation scale relative to the bound span."""

    #: Fair coin of uniform crossover (Holland 1992).
    UNIFORM_COIN: cm.Constant[float, 0.5]
    #: Gaussian mutation scale relative to the bound span (Holland 1992).
    MUTATION_SCALE: cm.Constant[float, 0.1]

    @staticmethod
    def select_parents(
        rng: np.random.Generator,
        f: NDArray[np.float64],
        sense: Literal["min", "max"],
        n_children: int,
        selection: str,
        k_way: float,
    ) -> NDArray[np.int64]:
        """Choose parent pairs under tournament, roulette or random selection.

        Roulette weights fitness by merit (inverted for minimisation);
        random draws uniform indices; tournament samples `` k_way * pop``
        candidates per slot and keeps the best under ``sense``. A plain
        helper because the draws need ``ctx.rng``.

        Args:
            rng: the run's random generator (``ctx.rng``).
            f: parent fitnesses ``(pop,)``.
            sense:``"min"``or``"max"``(`` ctx.sense``).
            n_children: number of pairs to draw.
            selection:``tournament``,``roulette`` or ``random``.
            k_way: tournament size as a fraction of the population.

        Returns:
            parent indices ``(n_children, 2)``."""
        n = f.shape[0]
        # REVIEW(cmenlab): unknown selection/crossover names silently fall back to
        # REVIEW(cmenlab): tournament/uniform -> raise ValueError. Roulette also fails
        # REVIEW(cmenlab): on NaN or inf fitness.
        if selection == "roulette":
            merit = f.max() - f + 1e-12 if sense == "min" else f - f.min() + 1e-12
            prob = merit / merit.sum()
            return np.asarray(rng.choice(n, (n_children, 2), p=prob))
        if selection == "random":
            return np.asarray(rng.integers(0, n, (n_children, 2)))
        k = max(2, int(k_way * n))
        out = np.empty((n_children, 2), dtype=np.int64)
        # REVIEW(cmenlab): tournament (and the crossover loops below) run in pure
        # REVIEW(cmenlab): Python, so numba does not speed up GA's hot path -> write
        # REVIEW(cmenlab): them as kernels over pre-drawn random indices.
        for c in range(n_children):
            for p in range(2):
                cand = rng.integers(0, n, k)
                out[c, p] = cand[int(cm.best_index(f[cand], sense))]
        return out

    @staticmethod
    def crossover_rows(
        rng: np.random.Generator,
        pa: NDArray[np.float64],
        pb: NDArray[np.float64],
        crossover: str,
        pc_row: NDArray[np.bool_],
        n_points: int = 3,
    ) -> NDArray[np.float64]:
        """Apply the configured crossover row-wise.

                Arithmetic crossover blends whole rows
                (`arith_blend`); one-point and
                multi-point crossover splice real-valued segments at one or
        ``n_points`` cut positions; uniform crossover flips a coin per gene.
                Rows failing ``pc_row`` copy ``pa`` unchanged. A plain helper
                because the cut points need ``ctx.rng``.

                Args:
                    rng: the run's random generator (``ctx.rng``).
                    pa: first-parent rows ``(m, ndim)``.
                    pb: second-parent rows ``(m, ndim)``.
                    crossover:``arithmetic``,``one_point``,``multi_points`` or
        ``uniform``.
                    pc_row: per-row crossover decision ``(pop,)``.
                    n_points: cut count for multi-point crossover.

                Returns:
                    offspring rows ``(pop, ndim)`` (non-crossed rows copy
        ``pa``)."""
        kids = pa.copy()
        use = np.nonzero(pc_row)[0]
        if use.size == 0:
            return kids
        a, b = pa[use], pb[use]
        if crossover == "arithmetic":
            alpha = rng.random(a.shape)
            # REVIEW(cmenlab): a kernel called through the class name ignores the
            # REVIEW(cmenlab): model's numba/fastmath/parallel options (tested for
            # REVIEW(cmenlab): numba=False) -> call it through self, or pass the
            # REVIEW(cmenlab): kernel in.
            kids[use] = GeneticAlgorithmOperatorMixin.arith_blend(a, b, alpha)
        elif crossover == "one_point":
            for k, i in enumerate(use):
                cut = int(rng.integers(1, a.shape[1])) if a.shape[1] > 1 else 0
                row = a[k].copy()
                row[cut:] = b[k][cut:]
                kids[i] = row
        elif crossover == "multi_points":
            n_cuts = max(1, min(n_points, a.shape[1]))
            for k, i in enumerate(use):
                cuts = np.sort(rng.choice(a.shape[1] + 1, n_cuts, replace=False))
                row = a[k].copy()
                other = b[k].copy()
                # REVIEW(cmenlab): an odd last cut is dropped: n_points=1 does no
                # REVIEW(cmenlab): crossover at all and 3 acts like 2 cuts (tested) ->
                # REVIEW(cmenlab): append ndim as the closing cut when the count is
                # REVIEW(cmenlab): odd.
                for c in range(0, len(cuts) - 1, 2):
                    row[cuts[c] : cuts[c + 1]] = other[cuts[c] : cuts[c + 1]]
                kids[i] = row
        else:  # uniform
            mask = rng.random(a.shape) < GeneticAlgorithmOperatorMixin.UNIFORM_COIN
            kids[use] = np.where(mask, a, b)
        return kids

    @staticmethod
    def children(
        rng: np.random.Generator,
        x: NDArray[np.float64],
        f: NDArray[np.float64],
        sense: Literal["min", "max"],
        ndim: int,
        span: NDArray[np.float64],
        pc: float,
        pm: float,
        selection: str,
        k_way: float,
        crossover: str,
        n_children: int,
        n_points: int = 3,
    ) -> NDArray[np.float64]:
        """Build ``n_children`` offspring via selection, crossover, mutation.

                One breeding pass: select parent pairs
                (`select_parents`), cross the
                rows that pass ``pc`` (`crossover_rows`),
                then add Gaussian noise (scale $0.1 * span$) to the genes that pass
        ``pm`` (`perturb`). A plain
                helper because the draws need ``ctx.rng``.

                Args:
                    rng: the run's random generator (``ctx.rng``).
                    x: parent positions ``(pop, ndim)``.
                    f: parent fitnesses ``(pop,)``.
                    sense:``"min"``or``"max"``(`` ctx.sense``).
                    ndim: problem dimensions.
                    span: per-dimension bound width ``(ndim,)``.
                    pc: row crossover probability.
                    pm: per-gene mutation probability.
                    selection: parent-selection scheme.
                    k_way: tournament size as a fraction of the population.
                    crossover: crossover scheme.
                    n_children: number of offspring to build.
                    n_points: cut count for multi-point crossover.

                Returns:
                    offspring rows ``(n_children, ndim)``."""
        pairs = GeneticAlgorithmOperatorMixin.select_parents(
            rng, f, sense, n_children, selection, k_way
        )
        kids = GeneticAlgorithmOperatorMixin.crossover_rows(
            rng,
            x[pairs[:, 0]],
            x[pairs[:, 1]],
            crossover,
            rng.random(n_children) < pc,
            n_points,
        )
        noise = rng.normal(0.0, 1.0, (n_children, ndim)) * (
            GeneticAlgorithmOperatorMixin.MUTATION_SCALE * span
        )
        # REVIEW(cmenlab): a kernel called through the class name ignores the model's
        # REVIEW(cmenlab): numba/fastmath/parallel options (tested for numba=False) ->
        # REVIEW(cmenlab): call it through self, or pass the kernel in.
        kids = GeneticAlgorithmOperatorMixin.perturb(
            kids, noise, np.asarray(rng.random((n_children, ndim)) < pm)
        )
        return np.asarray(kids)
