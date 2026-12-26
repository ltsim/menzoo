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

_VALID_SELECTIONS: Final = frozenset({"tournament", "roulette", "random"})
_VALID_CROSSOVERS: Final = frozenset(
    {"arithmetic", "one_point", "multi_points", "uniform"}
)


@cm.module
class GeneticAlgorithmOperatorMixin(OperatorMixin):
    """Operators shared by every genetic-algorithm variant.

    Inheriting this mixin gives a template class the breeding helpers
    (`select_parents`, `crossover_rows`, `children`) and the inherited
    crossover/mutation kernels (`arith_blend`, `perturb`), plus
    every global operator (``clip``, ``bounds``, ``greedy``, ...) from
    [`OperatorMixin`][menzoo.operators.OperatorMixin].

    Attributes:
        UNIFORM_COIN: per-gene fair coin of uniform crossover (Syswerda 1989).
        MUTATION_SCALE: Gaussian mutation scale relative to the bound span
            (real-coded GA, Michalewicz 1996)."""

    #: Fair coin of uniform crossover (Syswerda 1989).
    UNIFORM_COIN: cm.Constant[float, 0.5]
    #: Gaussian mutation scale relative to the bound span (Michalewicz 1996).
    MUTATION_SCALE: cm.Constant[float, 0.1]

    @staticmethod
    def select_parents(
        rng: np.random.Generator,
        f: NDArray[np.float64],
        sense: Literal["min", "max"],
        n_pairs: int,
        selection: str,
        k_way: float,
    ) -> NDArray[np.int64]:
        """Choose parent pairs under tournament, roulette or random selection.

        Roulette weights fitness by merit (inverted for minimisation) with
        ``NaN``/``±inf`` fitnesses sanitised; random draws distinct uniform
        indices; tournament samples ``k`` candidates without replacement
        (integer ``k = int(k_way)`` when ``k_way >= 1``, else
        ``max(2, int(k_way * pop))``) and keeps the best under ``sense``.
        When ``pop >= 2``, self-mating (``pa == pb``) is avoided.

        Args:
            rng: the run's random generator (``ctx.rng``).
            f: parent fitnesses ``(pop,)``.
            sense: ``"min"`` or ``"max"`` (``ctx.sense``).
            n_pairs: number of parent pairs to draw.
            selection: ``tournament``, ``roulette`` or ``random``.
            k_way: tournament size (integer ``>= 1``, or fraction of ``pop``
                when ``< 1``).

        Returns:
            parent indices ``(n_pairs, 2)``.

        Raises:
            ValueError: if ``selection`` is not a known scheme."""
        if selection not in _VALID_SELECTIONS:
            raise ValueError(
                f"Unknown selection scheme {selection!r}; "
                f"expected one of {sorted(_VALID_SELECTIONS)}"
            )
        n = f.shape[0]
        if selection == "roulette":
            finite = np.isfinite(f)
            if not np.any(finite):
                prob = np.full(n, 1.0 / n)
            else:
                safe = f.copy()
                if sense == "min":
                    worst = float(np.max(f[finite]))
                    safe[~finite] = worst
                    merit = np.where(finite, worst - safe, 0.0)
                else:
                    worst = float(np.min(f[finite]))
                    safe[~finite] = worst
                    merit = np.where(finite, safe - worst, 0.0)
                total = float(merit.sum())
                if total <= 0.0 or not np.isfinite(total):
                    prob = np.where(finite, 1.0 / float(np.sum(finite)), 0.0)
                else:
                    prob = merit / total
            out = np.empty((n_pairs, 2), dtype=np.int64)
            pa = np.asarray(rng.choice(n, n_pairs, p=prob), dtype=np.int64)
            out[:, 0] = pa
            if n < 2:
                out[:, 1] = pa
            else:
                for i in range(n_pairs):
                    p_other = prob.copy()
                    p_other[pa[i]] = 0.0
                    s = float(p_other.sum())
                    if s <= 0.0 or not np.isfinite(s):
                        p_other = np.full(n, 1.0 / (n - 1))
                        p_other[pa[i]] = 0.0
                    else:
                        p_other /= s
                    out[i, 1] = int(rng.choice(n, p=p_other))
            return out
        if selection == "random":
            pa = np.asarray(rng.integers(0, n, n_pairs), dtype=np.int64)
            if n < 2:
                pb = pa.copy()
            else:
                pb = (pa + np.asarray(rng.integers(1, n, n_pairs), dtype=np.int64)) % n
            return np.column_stack((pa, pb))
        k = int(k_way) if k_way >= 1.0 else max(2, int(k_way * n))
        k = max(1, min(k, n))
        out = np.empty((n_pairs, 2), dtype=np.int64)
        for c in range(n_pairs):
            cand_a = rng.choice(n, k, replace=False)
            pa_i = int(cand_a[int(cm.best_index(f[cand_a], sense))])
            out[c, 0] = pa_i
            if n < 2:
                out[c, 1] = pa_i
            else:
                others = np.delete(np.arange(n), pa_i)
                kb = min(k, others.size)
                cand_b = rng.choice(others, kb, replace=False)
                out[c, 1] = int(cand_b[int(cm.best_index(f[cand_b], sense))])
        return out

    def crossover_rows(
        self,
        rng: np.random.Generator,
        pa: NDArray[np.float64],
        pb: NDArray[np.float64],
        crossover: str,
        pc_row: NDArray[np.bool_],
        n_points: int = 3,
    ) -> NDArray[np.float64]:
        """Apply the configured crossover to parent pairs, yielding 2 children each.

        Arithmetic crossover (Michalewicz 1996) blends each pair with a single
        scalar ``alpha ~ U(0, 1)`` via `arith_blend`; one-point (Holland 1975)
        and multi-point (De Jong 1975) crossover splice complementary segments
        at interior cut positions; uniform crossover (Syswerda 1989) flips a
        fair coin per gene. Pairs failing ``pc_row`` pass ``pa`` and ``pb``
        through unchanged.

        Args:
            rng: the run's random generator (``ctx.rng``).
            pa: first-parent rows ``(m, ndim)``.
            pb: second-parent rows ``(m, ndim)``.
            crossover: ``arithmetic``, ``one_point``, ``multi_points`` or
                ``uniform``.
            pc_row: per-pair crossover decision ``(m,)``.
            n_points: cut count for multi-point crossover.

        Returns:
            offspring rows ``(2 * m, ndim)`` with complementary pairs interleaved.

        Raises:
            ValueError: if ``crossover`` is not a known scheme."""
        if crossover not in _VALID_CROSSOVERS:
            raise ValueError(
                f"Unknown crossover scheme {crossover!r}; "
                f"expected one of {sorted(_VALID_CROSSOVERS)}"
            )
        m, ndim = pa.shape
        c1 = pa.copy()
        c2 = pb.copy()
        use = np.nonzero(pc_row)[0]
        if use.size > 0:
            a, b = pa[use], pb[use]
            if crossover == "arithmetic":
                alpha = rng.random((use.size, 1))
                c1[use] = self.arith_blend(a, b, alpha)
                c2[use] = self.arith_blend(b, a, alpha)
            elif crossover == "one_point":
                if ndim > 1:
                    for k, i in enumerate(use):
                        cut = int(rng.integers(1, ndim))
                        row1 = a[k].copy()
                        row2 = b[k].copy()
                        row1[cut:] = b[k][cut:]
                        row2[cut:] = a[k][cut:]
                        c1[i] = row1
                        c2[i] = row2
            elif crossover == "multi_points":
                if ndim > 1:
                    n_cuts = max(1, min(n_points, ndim - 1))
                    interior = np.arange(1, ndim)
                    for k, i in enumerate(use):
                        cuts = np.sort(rng.choice(interior, n_cuts, replace=False))
                        if cuts.size % 2 == 1:
                            cuts = np.append(cuts, ndim)
                        row1 = a[k].copy()
                        row2 = b[k].copy()
                        for c in range(0, cuts.size, 2):
                            s, e = int(cuts[c]), int(cuts[c + 1])
                            row1[s:e] = b[k][s:e]
                            row2[s:e] = a[k][s:e]
                        c1[i] = row1
                        c2[i] = row2
            else:  # uniform
                mask = rng.random(a.shape) < self.UNIFORM_COIN
                c1[use] = np.where(mask, a, b)
                c2[use] = np.where(mask, b, a)
        out = np.empty((2 * m, ndim), dtype=pa.dtype)
        out[0::2] = c1
        out[1::2] = c2
        return out

    def children(
        self,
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

        One breeding pass: select ``ceil(n_children / 2)`` parent pairs
        (`select_parents`), produce two complementary children per pair for
        rows passing ``pc`` (`crossover_rows`), trim to ``n_children``, then
        add Gaussian noise (scale ``MUTATION_SCALE * span``) to genes passing
        ``pm`` (`perturb`).

        Args:
            rng: the run's random generator (``ctx.rng``).
            x: parent positions ``(pop, ndim)``.
            f: parent fitnesses ``(pop,)``.
            sense: ``"min"`` or ``"max"`` (``ctx.sense``).
            ndim: problem dimensions.
            span: per-dimension bound width ``(ndim,)``.
            pc: pair crossover probability.
            pm: per-gene mutation probability.
            selection: parent-selection scheme.
            k_way: tournament size (integer ``>= 1``, or fraction of ``pop``
                when ``< 1``).
            crossover: crossover scheme.
            n_children: number of offspring to build.
            n_points: cut count for multi-point crossover.

        Returns:
            offspring rows ``(n_children, ndim)``."""
        n_pairs = (n_children + 1) // 2
        pairs = self.select_parents(rng, f, sense, n_pairs, selection, k_way)
        kids = self.crossover_rows(
            rng,
            x[pairs[:, 0]],
            x[pairs[:, 1]],
            crossover,
            rng.random(n_pairs) < pc,
            n_points,
        )[:n_children]
        noise = rng.normal(0.0, 1.0, (n_children, ndim)) * (self.MUTATION_SCALE * span)
        kids = self.perturb(
            kids, noise, np.asarray(rng.random((n_children, ndim)) < pm)
        )
        return np.asarray(kids)
