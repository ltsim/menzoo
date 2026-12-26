"""Global operator vocabulary shared by every algorithm in the collection.

Each operator has exactly one implementation here. Algorithm files import
the functions they need, and template classes access them as
``self.<operator>`` through
[`OperatorMixin`][menzoo.operators.OperatorMixin]. Only operators that are
genuinely reusable across families live here; algorithm-specific math stays
in the family operator mixin.

The vocabulary is a set of small Operator Modules composed by inheritance:

* [`RepairOps`][menzoo.operators.RepairOps] — box repair and
  opposition jumps;
* [`MutationOps`][menzoo.operators.MutationOps] — Levy-flight,
  chaotic and Gaussian mutation;
* [`CrossoverOps`][menzoo.operators.CrossoverOps] — recombination
  and blending;
* [`SelectionOps`][menzoo.operators.SelectionOps] — sampling,
  scoring and survivor selection;
* [`ComparisonOps`][menzoo.operators.ComparisonOps] — sense-aware
  fitness comparisons.

Operator kinds follow the ``cmenpy`` vectorization policy:

*``@cm.vectorize``— pure elementwise math (scalar in, scalar out).
*``@cm.reduce``— one core axis (``'n'``), e.g. row-wise repair.
*``@cm.precompile``— cross-row or population-coupled algebra.
* plain ``@staticmethod``— orchestration (snapshots, RNG, comparisons)."""

import math
from typing import Annotated, Final, Literal

import cmenpy as cm
import numpy as np
from cmenpy.context import Context
from numpy.typing import NDArray

from menzoo.typing import FloatVector, ScalarFloat

__all__ = [
    "CHAOTIC_DEFAULT",
    "LEVY_BETA",
    "ComparisonOps",
    "CrossoverOps",
    "MutationOps",
    "OperatorMixin",
    "RepairOps",
    "SelectionOps",
    "arith_blend",
    "beats",
    "binomial_xover",
    "bounds",
    "chaotic",
    "clip",
    "cost",
    "finite_cost",
    "greedy",
    "improves",
    "keep_winners",
    "lehmer_mean",
    "levy",
    "oppose",
    "perturb",
    "roulette",
    "score",
    "uniform",
]

#: Stability exponent of the standard Mantegna Levy-flight construction.
LEVY_BETA: Final[float] = 1.5

#: Chaotic map used when the requested map name is unknown.
CHAOTIC_DEFAULT: Final[str] = "chebyshev"


@cm.reduce
def clip(
    rows: Annotated[np.ndarray, cm.Array[float, "n"]],
    low: Annotated[np.ndarray, cm.Array[float, "n"]],
    high: Annotated[np.ndarray, cm.Array[float, "n"]],
    out: Annotated[np.ndarray, cm.Array[float, "n"]],
) -> None:
    """Project every gene of each candidate row into its box.

    Implements the bound repair $x' = min(max(x, low), high)$
    elementwise. A ``@cm.reduce``generalized ufunc over the row axis
    with `` (n)``core dimensions: a `` (pop, ndim)``block broadcasts
    against the per-dimension bound vectors, and numba allocates the
    output itself.

    Args:
        rows: candidate matrix `` (pop, ndim)``.
        low: per-dimension lower bounds ``(ndim,)`` (see`bounds`).
        high: per-dimension upper bounds ``(ndim,)`` (see`bounds`).
        out: output row written by numba (omit to auto-allocate).

    Returns:
        the clipped matrix (same shape as ``rows``)."""
    for i in range(rows.shape[0]):
        v = rows[i]
        if np.isnan(v):
            out[i] = 0.5 * (low[i] + high[i])
        else:
            v = max(v, low[i])
            v = min(v, high[i])
            out[i] = v


@cm.reduce
def oppose(
    rows: Annotated[np.ndarray, cm.Array[float, "n"]],
    low: Annotated[np.ndarray, cm.Array[float, "n"]],
    high: Annotated[np.ndarray, cm.Array[float, "n"]],
    out: Annotated[np.ndarray, cm.Array[float, "n"]],
) -> None:
    """Oppose each gene inside its range: $x' = low + high - x$.

    A ``@cm.reduce``generalized ufunc over the row axis with `` (n)``
    core dimensions, so a ``(pop, ndim)`` block broadcasts against
    per-dimension bound vectors. The building block of
    opposition-based learning jumps.

    Args:
        rows: candidate matrix ``(pop, ndim)``.
        low: per-dimension lower bounds ``(ndim,)``.
        high: per-dimension upper bounds ``(ndim,)``.
        out: output row written by numba (omit to auto-allocate).

    Returns:
        the mirrored matrix (same shape as ``rows``)."""
    for i in range(rows.shape[0]):
        out[i] = low[i] + high[i] - rows[i]


def levy(
    rng: np.random.Generator, shape: tuple[int, ...], beta: float = LEVY_BETA
) -> NDArray[np.float64]:
    """Draw Mantegna Levy-flight steps with exponent ``beta``.

    A plain helper (not a kernel) because the draws need ``ctx.rng``,
    which cannot enter numba. Heavy-tailed steps: mostly small moves
    with rare long jumps, the exploration engine of cuckoo search,
    flower pollination, moth search and others.

    Args:
        rng: the run's random generator (``ctx.rng``).
        shape: output shape, e.g.``(pop, ndim)``.
        beta: stability exponent in ``(0, 2]``;``1.5`` is standard.

    Returns:
        Levy-distributed step array of ``shape``."""
    sigma = (
        math.gamma(1.0 + beta)
        * math.sin(math.pi * beta / 2.0)
        / (math.gamma((1.0 + beta) / 2.0) * beta * 2.0 ** ((beta - 1.0) / 2.0))
    ) ** (1.0 / beta)
    u = rng.standard_normal(shape) * sigma
    v = rng.standard_normal(shape)
    steps: NDArray[np.float64] = cm.cast(u / (np.abs(v) ** (1.0 / beta) + 1e-12))
    return steps


def chaotic(name: str, n: int, x0: float) -> NDArray[np.float64]:
    """Generate ``n`` chaotic values in ``(0, 1)`` from state ``x0``.

        A plain helper: chaotic maps are sequential recurrences
        ($x[k+1]$ depends on ``x[k]``), so there is no data-parallel
        kernel to write. Selects ``logistic``,``sine``,``tent``,
    ``circle``, or ``chebyshev`` (default) dynamics.

        Args:
            name: map name; unknown names fall back to ``chebyshev``.
            n: number of values to generate.
            x0: seed state, clipped into ``(0, 1)``.

        Returns:
            chaotic sequence of length ``n``."""
    if name not in {"logistic", "sine", "tent", "circle", CHAOTIC_DEFAULT}:
        name = CHAOTIC_DEFAULT
    out = np.empty(n, dtype=float)
    x = min(max(x0, 1e-12), 1.0 - 1e-12)
    for k in range(n):
        if name == "logistic":
            x = 4.0 * x * (1.0 - x)
        elif name == "sine":
            x = np.sin(np.pi * x)
        elif name == "tent":
            x = 2.0 * x if x < 0.5 else 2.0 * (1.0 - x)
        elif name == "circle":
            x = (x + 0.2 - 0.5 / np.pi * np.sin(2.0 * np.pi * x)) % 1.0
        else:  # chebyshev
            x = (np.cos(2.0 * np.arccos(2.0 * x - 1.0)) + 1.0) / 2.0
        x = min(max(x, 1e-12), 1.0 - 1e-12)
        out[k] = x
    return out


def bounds(bounds_obj: cm.Bounds) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return writable per-dimension ``(low, high)`` arrays.

    ``cm.Bounds.lows``/``ups`` are read-only; kernels and operators that
    update the box in place need their own copy.

    Args:
        bounds_obj: the run's search-space bounds (``ctx.bounds``).

    Returns:
        ``(low, high)`` float arrays of shape ``(ndim,)``."""
    return np.array(bounds_obj.lows), np.array(bounds_obj.ups)


def uniform(pop: cm.PopulationSwarm, ctx: Context) -> cm.PopulationSwarm:
    """Seed the population uniformly inside the bounds (scored).

    The standard ``initialize`` body shared by nearly every algorithm.

    Args:
        pop: swarm handle over ``ctx.buff``.
        ctx: run context (bounds and RNG come from here).

    Returns:
        the same ``pop`` handle, now scored."""
    pop.compute << ctx.bounds.sample(ctx.rng, pop.size)
    return pop


def greedy(
    buff: cm.KernelBuffer,
    pop: cm.PopulationSwarm,
    candidates: NDArray[np.float64],
    sense: Literal["min", "max"],
) -> None:
    """Elitist selection: score ``candidates`` aside, keep the winners.

        Candidates are evaluated in a snapshot buffer (the live population
        is untouched), then row-by-row winners replace their parents via
    ``cm.is_best`` with the run's ``sense``. The population best never
        degrades, so the population stays elitist.

        Args:
            buff: the live kernel buffer (``ctx.buff``).
            pop: swarm handle over ``buff``.
            candidates:``(pop, ndim)`` challenger matrix.
            sense:``"min"``or``"max"``(`` ctx.sense``)."""
    n_pop = cm.PopulationSwarm(buff.snapshot)
    rows = cm.cast(candidates)
    m = rows.shape[0]
    if m < pop.size:
        n_pop.compute[np.arange(m)] << rows
    else:
        n_pop.compute << rows
    worst = np.inf if sense == "min" else -np.inf
    cand_raw = cm.cast(n_pop.F[:m], float)
    curr_raw = cm.cast(pop.F[:m], float)
    cand_f = np.where(np.isfinite(cand_raw), cand_raw, worst)
    curr_f = np.where(np.isfinite(curr_raw), curr_raw, worst)
    mask = cm.is_best((cand_f, curr_f), sense)
    pop.assign[mask] << n_pop.access[mask]  # ty: ignore[invalid-argument-type]


def roulette(rng: np.random.Generator, weights: NDArray[np.float64]) -> int:
    """Sample one index proportionally to ``weights`` (fitness-proportionate).

    Args:
        rng: the run's random generator (``ctx.rng``).
        weights: non-negative selection weights.

    Returns:
        sampled index; falls back to uniform on degenerate weights."""
    total = float(np.sum(weights))
    if not np.isfinite(total) or total <= 0.0:
        return int(rng.integers(0, weights.size))
    pick = rng.random() * total
    return int(np.searchsorted(np.cumsum(weights), pick, side="right") % weights.size)


def score(buff: cm.KernelBuffer, rows: NDArray[np.float64]) -> NDArray[np.float64]:
    """Score a block of rows aside, one evaluation per row.

    The live population is not touched.

    Args:
        buff: the live kernel buffer (``ctx.buff``).
        rows: ``(m, ndim)`` block; blocks larger than the population are
            scored in population-sized chunks.

    Returns:
        fitness array of shape ``(m,)``."""
    rows = cm.cast(rows, float)
    m = rows.shape[0]
    s_pop = cm.PopulationSwarm(buff.snapshot)
    size = int(s_pop.size)
    fitness: NDArray[np.float64] = np.empty(m, dtype=float)
    for start in range(0, m, size):
        block = rows[start : start + size]
        k = block.shape[0]
        s_pop.compute[np.arange(k)] << block
        fitness[start : start + k] = cm.cast(s_pop.F[:k], float)
    return fitness


def cost(
    fitness: NDArray[np.float64], sense: Literal["min", "max"]
) -> NDArray[np.float64]:
    """Fitness in minimization form: ``fitness`` or ``-fitness``.

    Use it in formulas that do arithmetic on fitness values (ratios,
    exponentials, roulette weights), so that maximizing ``f`` behaves exactly
    like minimizing ``-f``. Rankings and comparisons take ``ctx.sense``
    directly and do not need it.

    Args:
        fitness: fitness values or a scalar.
        sense: ``"min"`` or ``"max"`` (``ctx.sense``).

    Returns:
        ``fitness`` as floats, negated when maximizing."""
    values = np.asarray(fitness, dtype=float)
    return -values if sense == "max" else values


def finite_cost(
    fitness: NDArray[np.float64], sense: Literal["min", "max"]
) -> NDArray[np.float64]:
    """`cost` with every non-finite entry replaced by the worst finite one.

    For formulas that normalise fitness: a single ``NaN`` or ``inf`` would
    otherwise turn every weight into ``NaN``. Returns zeros when no entry is
    finite.

    Args:
        fitness: fitness values.
        sense: ``"min"`` or ``"max"`` (``ctx.sense``).

    Returns:
        finite fitness in minimization form."""
    values = cost(fitness, sense)
    finite = np.isfinite(values)
    if not finite.any():
        return np.zeros_like(values)
    return np.where(finite, values, values[finite].max())


def beats(new_fitness: float, old_fitness: float, sense: Literal["min", "max"]) -> bool:
    """Sense-aware scalar improvement test.

    Args:
        new_fitness: challenger fitness.
        old_fitness: incumbent fitness.
        sense:``"min"``or``"max"``(`` ctx.sense``).

    Returns:
        True when the challenger is better."""
    return bool(cm.cast(cm.is_best((new_fitness, old_fitness), sense)).size > 0)


@cm.vectorize
def perturb(
    x: ScalarFloat,
    noise: ScalarFloat,
    mask: Annotated[bool, cm.Scalar[bool]],
) -> ScalarFloat:
    """Masked Gaussian perturbation:`` x + noise``where `` mask``opens.

    The mutation step is applied only to the genes flagged by `` mask``;
    masked-off genes copy ``x``. Pure elementwise arithmetic, so it is
    a ``@cm.vectorize``kernel.

    Args:
        x: gene value before mutation.
        noise: Gaussian perturbation for this gene.
        mask:`` True``when this gene mutates.

    Returns:
        the mutated gene value."""
    return x + noise if mask else x


@cm.vectorize
def arith_blend(pa: ScalarFloat, pb: ScalarFloat, alpha: ScalarFloat) -> ScalarFloat:
    """Arithmetic crossover: $alpha pa + (1 - alpha) pb$ (elementwise).

            Each child gene is a convex blend of the two parents' genes with a
            per-gene mixing weight. Pure elementwise arithmetic, so it is a
    ``@cm.vectorize``kernel (scalar in, scalar out).

            Args:
                pa: first parent's gene.
                pb: second parent's gene.
                alpha: mixing weight in ``[0, 1]``for this gene.

            Returns:
                the child gene value."""
    return alpha * pa + (1.0 - alpha) * pb


@cm.vectorize
def binomial_xover(
    current: ScalarFloat,
    mutant: ScalarFloat,
    take: Annotated[bool, cm.Scalar[bool]],
) -> ScalarFloat:
    """Binomial crossover: take the mutant gene where ``take`` is true.

    $x' = u$ if ``take`` else ``x``. Pure elementwise selection,
    hence ``@cm.vectorize``.

    Args:
        current: incumbent gene ``x``.
        mutant: mutant gene ``u``.
        take: crossover mask value for this gene.

    Returns:
        the recombined gene."""
    return mutant if take else current


@cm.precompile
def lehmer_mean(vals: FloatVector, weights: FloatVector) -> ScalarFloat:
    """Weighted Lehmer mean ``sum(w v^2) / sum(w v)`` of ``vals``.

            The success-history memory update: it favours the larger
            successful parameters, so later draws skew toward them. A
    ``@cm.precompile``reduction to a single scalar (it folds the
            whole vector, which has no ``@cm.reduce``core-axis output).

            Args:
                vals: successful parameter values `` (m,)``.
                weights: improvement-proportional weights ``(m,)``.

            Returns:
                the weighted Lehmer mean, or ``0.5`` on zero weights."""
    num, den = 0.0, 0.0
    for i in range(vals.shape[0]):
        num += weights[i] * vals[i] * vals[i]
        den += weights[i] * vals[i]
    if den == 0.0:
        return 0.5
    return float(num / den)


def keep_winners(
    buff: cm.KernelBuffer,
    pop: cm.PopulationSwarm,
    candidates: NDArray[np.float64],
    sense: Literal["min", "max"],
) -> NDArray[np.bool_]:
    """Score ``candidates`` in a snapshot, keep winners, return the mask.

            A plain helper (not a kernel): it orchestrates snapshot scoring,
    ``cm.is_best`` selection and the ``pop.assign`` write, and needs
            the live buffer. The returned mask drives the memory/archive
            bookkeeping.

            Args:
                buff: the live kernel buffer (``ctx.buff``).
                pop: swarm handle over ``buff``.
                candidates:``(pop, ndim)`` challenger matrix.
                sense:``"min"``or``"max"``(`` ctx.sense``).

            Returns:
                boolean mask of the rows that improved, shape ``(pop,)``."""
    n_pop = cm.PopulationSwarm(buff.snapshot)
    rows = cm.cast(candidates)
    m = rows.shape[0]
    if m < pop.size:
        n_pop.compute[np.arange(m)] << rows
    else:
        n_pop.compute << rows
    idx = cm.cast(cm.is_best((n_pop.F, pop.F), sense))
    mask = np.zeros(len(cm.cast(pop.F[: pop.size])), dtype=bool)
    mask[idx] = True
    pop.assign[mask] << n_pop.access[mask]  # ty: ignore[invalid-argument-type]
    return mask


def improves(
    new_fitness: float, old_fitness: float, sense: Literal["min", "max"]
) -> bool:
    """Sense-aware non-strict improvement test (legacy comparator).

    Returns ``best_index([new, old]) == 0``, i.e. ties count as
    improvement. The shared [`beats`][menzoo.operators.beats]
    is strict on ties, so this helper preserves the original acceptance
    decisions of the physics family exactly.

    Args:
        new_fitness: challenger fitness.
        old_fitness: incumbent fitness.
        sense:``"min"``or``"max"``(`` ctx.sense``).

    Returns:
        True when the challenger is not worse than the incumbent."""
    return int(cm.best_index([new_fitness, old_fitness], sense)) == 0


@cm.module
class RepairOps:
    """Bound repair operators: clipping and opposition.

    [`clip`][menzoo.operators.clip] projects each candidate row
    into its box, [`oppose`][menzoo.operators.oppose] mirrors a
    row inside its range, and
    [`bounds`][menzoo.operators.bounds] expands the run's bounds
    into per-dimension arrays.
    """

    clip = clip
    oppose = oppose
    bounds = staticmethod(bounds)


@cm.module
class MutationOps:
    """Mutation operators: Levy flights, chaotic maps and Gaussian noise.

    [`levy`][menzoo.operators.levy] draws heavy-tailed Mantegna
    steps, [`chaotic`][menzoo.operators.chaotic] expands a seed
    state through a chaotic map, and
    [`perturb`][menzoo.operators.perturb] applies a masked
    Gaussian step gene by gene.

    Attributes:
        LEVY_BETA: standard Mantegna stability exponent used as ``levy``'s
            default.
        CHAOTIC_DEFAULT: map ``chaotic`` falls back to for an unknown name.
    """

    LEVY_BETA: cm.Constant[float, LEVY_BETA]
    CHAOTIC_DEFAULT: cm.Constant[str, CHAOTIC_DEFAULT]

    levy = staticmethod(levy)
    chaotic = staticmethod(chaotic)
    perturb = perturb


@cm.module
class CrossoverOps:
    """Recombination operators: binomial selection and blending.

    [`binomial_xover`][menzoo.operators.binomial_xover] takes the
    donor gene where the mask opens,
    [`arith_blend`][menzoo.operators.arith_blend] forms a convex
    blend of two parents, and
    [`lehmer_mean`][menzoo.operators.lehmer_mean] folds the
    successful parameters into the success-history memory.
    """

    binomial_xover = binomial_xover
    arith_blend = arith_blend
    lehmer_mean = lehmer_mean


@cm.module
class SelectionOps:
    """Sampling, scoring and survivor selection.

    [`uniform`][menzoo.operators.uniform] seeds the population,
    [`score`][menzoo.operators.score] evaluates arbitrary row
    blocks, [`roulette`][menzoo.operators.roulette] draws a
    fitness-proportionate index, and
    [`greedy`][menzoo.operators.greedy] and
    [`keep_winners`][menzoo.operators.keep_winners] keep the population
    on its best solutions.
    """

    uniform = staticmethod(uniform)
    greedy = staticmethod(greedy)
    roulette = staticmethod(roulette)
    score = staticmethod(score)
    keep_winners = staticmethod(keep_winners)


@cm.module
class ComparisonOps:
    """Sense-aware fitness comparisons.

    [`beats`][menzoo.operators.beats] is strict on ties, while
    [`improves`][menzoo.operators.improves] is the legacy
    non-strict comparator that counts a tie as an improvement.
    [`cost`][menzoo.operators.cost] turns fitness values into minimization
    form for formulas that do arithmetic on them.
    """

    cost = staticmethod(cost)
    finite_cost = staticmethod(finite_cost)
    beats = staticmethod(beats)
    improves = staticmethod(improves)


@cm.module
class OperatorMixin(RepairOps, MutationOps, CrossoverOps, SelectionOps, ComparisonOps):
    """Expose the global operators as ``self.<operator>`` on template classes.

    Inheriting this mixin gives every``initialize ``/``evolve`` body the
    shared vocabulary (``self.greedy(...)``,``self.clip(...)``, ...),
    while the same functions stay importable for scripts and tests.

    This is a cmenpy Operator Module: a reusable mixin shared by every
    algorithm in the collection, so all of them inherit the same global
    operator vocabulary. It composes the five focused Operator Modules
    ([`RepairOps`][menzoo.operators.RepairOps],
    [`MutationOps`][menzoo.operators.MutationOps],
    [`CrossoverOps`][menzoo.operators.CrossoverOps],
    [`SelectionOps`][menzoo.operators.SelectionOps] and
    [`ComparisonOps`][menzoo.operators.ComparisonOps]) so each
    concept can be reused on its own."""
