"""Grey wolf optimizer (GWO) family.

Implements the grey wolf optimizer of Mirjalili et al. (2014) and its
twelve variants. The pack follows three leaders (alpha, beta, delta):
each wolf encircles every leader with coefficients $A = a(2r - 1)$ and
$C = 2r$ and steps toward their mean, while ``a`` decays from 2 to 0 so
the search shifts from exploration to exploitation. Variants reshape the
``a`` schedule (IGWO, IncrementalGWO, ER_GWO), the randomness (ChaoticGWO),
the leader blend (FuzzyGWO, ExGWO, GWO_WOA), the pack structure (DS_GWO),
or add opposition and mutation stages (OGWO, IOBL_GWO, RW_GWO, CG_GWO).

Operator inventory (all vectorized):

* `hunt`
  — classic three-leader
  update (``@cm.precompile``, parallel).
* `weighted`
  — leader-weighted
  update (``@cm.precompile``).
* `grouped`
  — group-best guided
  update (``@cm.precompile``).
* `scale`
  /``sweep``— the ``A``
  and ``C`` coefficient maps (``@cm.vectorize``).
*``logistic_map``/``sine_map``/``tent_map``/``circle_map``/
``chebyshev_map``— chaotic generators (``@cm.vectorize``).
* `coefficients`
  — coefficient
  tensor sampling (``@staticmethod``, needs ``ctx.rng``).
*``greedy``/``clip``— inherited elitist selection and bound repair
  from [`OperatorMixin`][menzoo.operators.OperatorMixin]."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.swarm.gwo.cg_gwo import (
    CauchyGaussianGreyWolfOptimizer,
)
from menzoo.algorithms.swarm.gwo.chaoticgwo import ChaoticGreyWolfOptimizer
from menzoo.algorithms.swarm.gwo.ds_gwo import (
    DiversityEnhancedGreyWolfOptimizer,
)
from menzoo.algorithms.swarm.gwo.er_gwo import (
    EfficientRobustGreyWolfOptimizer,
)
from menzoo.algorithms.swarm.gwo.exgwo import ExpandedGreyWolfOptimizer
from menzoo.algorithms.swarm.gwo.fuzzygwo import FuzzyGreyWolfOptimizer
from menzoo.algorithms.swarm.gwo.gwo_woa import (
    HybridGreyWolfWhaleOptimization,
)
from menzoo.algorithms.swarm.gwo.igwo import ImprovedGreyWolfOptimizer
from menzoo.algorithms.swarm.gwo.incrementalgwo import (
    IncrementalGreyWolfOptimizer,
)
from menzoo.algorithms.swarm.gwo.iobl_gwo import (
    ImprovedOppositionBasedLearningGreyWolfOptimizer,
)
from menzoo.algorithms.swarm.gwo.ogwo import (
    OppositionBasedLearningGreyWolfOptimizer,
)
from menzoo.algorithms.swarm.gwo.operators import (
    GreyWolfOptimizerOperatorMixin,
)
from menzoo.algorithms.swarm.gwo.rw_gwo import RandomWalkGreyWolfOptimizer

__all__ = [
    "CauchyGaussianGreyWolfOptimizer",
    "ChaoticGreyWolfOptimizer",
    "DiversityEnhancedGreyWolfOptimizer",
    "EfficientRobustGreyWolfOptimizer",
    "ExpandedGreyWolfOptimizer",
    "FuzzyGreyWolfOptimizer",
    "GreyWolfOptimizer",
    "GreyWolfOptimizerOperatorMixin",
    "HybridGreyWolfWhaleOptimization",
    "ImprovedGreyWolfOptimizer",
    "ImprovedOppositionBasedLearningGreyWolfOptimizer",
    "IncrementalGreyWolfOptimizer",
    "OppositionBasedLearningGreyWolfOptimizer",
    "RandomWalkGreyWolfOptimizer",
]


@cm.template
class GreyWolfOptimizer(GreyWolfOptimizerOperatorMixin):
    """Grey wolf optimizer.

    Mirjalili, S., Mirjalili, S. M., & Lewis, A. (2014). Grey wolf
    optimizer. *Advances in Engineering Software*, 69, 46-61.

    The reference variant: three leaders (alpha, beta, delta) guide the
    pack through `hunt` with the control parameter decaying
    $a = 2 - 2t$ over $[2, 0]$, keeping elitist historical memory of
    the top three wolves.

    Attributes:
        leaders_x: positions of the top three leader wolves ``(3, ndim)``.
        leaders_f: fitness values of the top three leader wolves ``(3,)``."""

    leaders_x: cm.Variable[np.ndarray]
    leaders_f: cm.Variable[np.ndarray]

    def initialize(self, ctx: Context) -> None:
        """Seed the pack uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)
        n = pop.size
        x = cm.cast(pop.X[:n], float)
        f = cm.cast(pop.F[:n], float)
        order = cm.cast(pop.sort[:n])
        idx = order[: min(3, n)]
        if idx.size < 3:
            idx = np.resize(idx, 3)
        self.leaders_x = np.array(x[idx], dtype=float, copy=True)
        self.leaders_f = np.array(f[idx], dtype=float, copy=True)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one grey-wolf generation: update leaders, hunt, clip, replace.

        Args:
            e: current epoch index (drives the ``a`` schedule).
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n = pop.size
        x = cm.cast(pop.X[:n], float)
        f = cm.cast(pop.F[:n], float)

        if self.leaders_x.shape != (3, bounds.ndim) or self.leaders_f.shape != (3,):
            order = cm.cast(pop.sort[:n])
            idx = order[: min(3, n)]
            if idx.size < 3:
                idx = np.resize(idx, 3)
            self.leaders_x = np.array(x[idx], dtype=float, copy=True)
            self.leaders_f = np.array(f[idx], dtype=float, copy=True)
        else:
            all_x = np.vstack([cm.cast(self.leaders_x, float), x])
            all_f = np.concatenate([cm.cast(self.leaders_f, float), f])
            order = np.argsort(self.cost(all_f, ctx.sense), kind="stable")[:3]
            self.leaders_x = np.array(all_x[order], dtype=float, copy=True)
            self.leaders_f = np.array(all_f[order], dtype=float, copy=True)

        leaders = cm.cast(self.leaders_x, float)

        a = self.CONTROL_A_START * (1.0 - e / max(ctx.epochs - 1, 1))
        r1 = rng.random((n, 3, bounds.ndim))
        r2 = rng.random((n, 3, bounds.ndim))
        a_mat = self.scale(r1, a)
        c_mat = self.sweep(r2)

        low, high = self.bounds(bounds)
        new_x = self.hunt(x, leaders, a_mat, c_mat)
        pop.compute << self.clip(new_x, low, high)
