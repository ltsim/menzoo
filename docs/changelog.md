# Changelog

## v2026a2 (2026-12-26)

* Refined operators in `menzoo.operators` and across:
    * Mathematics: `rs`.
    * Physics: `sa` (`gaussiansa`, `swarmsa`, `operators`).
    * Swarm: `aco`, `acor`, and `bfo` (`abfo`).

## v2026a1 (2026-12-25)

* Refined attributes, defaults, and operators across the Differential Evolution
  family (`de`, `jade`, `shade`, `l_shade`, `sade`, `sap_de`), including
  updating `wf` bounds to `(0.0, 2.0)`, skipping binomial crossover for
  `DE/current-to-rand/1` (strategy 5), aligning `L-SHADE` defaults
  (`memory_size=6`, `arc_rate=2.6`), driving linear population reduction from
  `ctx.target.nfe / ctx.target.max` when finite, and trimming the external
  archive to `round(arc_rate * pop.size)`.
* Refined attributes and operators across classic evolutionary and swarm
  families:
    * `ga` (`singlega`, `multiga`, `elitesinglega`, `elitemultiga`,
      `operators`): canonical generational replacement and elite preservation
      with two complementary children per parent pair.
    * `abc`, `gwo` (and variants), and `pso` (and variants including `cl_pso`,
      `c_pso`, `hpso_tvac`, `ppso`).

## v2026a0 (2026-12-17)

* **Breaking:** the project is renamed from `cmenpy-collection` to `menzoo`
  (Metaheuristic Evolutionary & Nature-inspired Zoo of Optimization). Install
  `menzoo` and `import menzoo`; the public names are unchanged.
* Algorithm packages: every family lives in `algorithms/<taxonomy>/<abbrev>/`
  with an operator mixin, the original in `__init__.py`, and one variant per
  file.
* Full class names everywhere (`GreyWolfOptimizer`); short acronyms removed
  from the public API.
* Global operator vocabulary (`menzoo.operators`) with
  `OperatorMixin`, typing aliases, and MRO-aware `prepare()`.
* Google-style docstrings with dollar-delimited formulas; new study guide, operators
  reference, architecture, and contributing pages.
* Documentation built with Sphinx and the Alabaster theme (replacing MkDocs),
  with live rebuilding (`sphinx-autobuild`) and PDF output through LaTeX.
* Docs CI: strict Sphinx build plus generated-docs sync check.
* GitHub issue forms (bug, feature, algorithm, release), pull-request
  template, release checklist, and categorized release notes configuration.
* New `publish` workflow: publishing a GitHub Release checks the version/tag,
  runs the gates, builds the sdist and wheel with `uv build`, and publishes to
  PyPI via Trusted Publishing.
* New [Known issues](known-issues.md) page.
* New mathematics families: `RandomSearch`, `TabuSearch`, and `GridSearch`
  (one implementation each), bringing the collection to 206 optimizers in
  123 families.
* **Requires `cmenpy>=2026b2`**. Adapted to its behaviour:
    * Every optimizer samples and clips each dimension within its own bounds,
      including `Bounds` that differ per dimension and combinatorial spaces.
    * Maximizing `f` now follows the same path as minimizing `-f` in all 206
      optimizers. Formulas that use fitness values arithmetically take
      `self.cost(f, ctx.sense)`.
    * Fewer objective evaluations: no more padded blocks, no re-scoring of
      already scored rows in several optimizers, and no final-epoch copy of the
      best in particle swarm. `menzoo.operators.preserve` is removed and
      `score(buff, rows)` no longer takes a population size.
* Fixed `WeightedMeanOfVectors` passing `NaN` positions to the objective.
* Because of those changes, and because `cmenpy` now orders ties stably and
  scores snapshots with the current population, a seed does not always give the
  same result as before.
* Numba is now an optional backend, installed with the `numba` extra
  (`menzoo[numba]`); without it the kernels run as plain Python.
* Kernels use `cm.prange` — numba's `prange` when numba is installed, the
  builtin `range` otherwise — instead of importing numba directly.
* Population views are cast explicitly with `cm.cast(...)`; kernels already
  return ndarrays, so their results are used unwrapped instead of being
  re-wrapped in `np.asarray(...)`.
* Every family operator mixin is a cmenpy Operator Module (`@cm.module`), and
  the global vocabulary is composed from focused modules — `RepairOps`,
  `MutationOps`, `CrossoverOps`, `SelectionOps` and `ComparisonOps` — which
  `OperatorMixin` combines. Duplicated operators (`improves`, `perturb`,
  `arith_blend`, `binomial_xover`, `lehmer_mean`, `keep_winners`) now have a
  single shared implementation.
* Fixed, never-tunable hyperparameters are declared with `cm.Constant` on the
  owning module (read-only, inherited, and rejected by the constructor) rather
  than repeated as literals or module-level `Final` values; `cm.Argument`
  tuning parameters are unchanged, so the public constructor signature is
  untouched.
* `scripts/check_docstrings.py` now enforces the `Attributes:` entry for
  `cm.Constant` fields and no longer stops at a wrapped entry line.
* New `tests/test_operator_modules.py` pins the Operator Module structure,
  constant read-only/constructor behaviour, and the absence of deprecated
  full-view casts.
* `menzoo.kernels` / `menzoo.prepare` now forward to
  `cmenpy`'s MRO-aware introspection.


## 0.1.0

* Initial benchmarks (`sphere`, `rastrigin`, `ackley`) and the first
  algorithm implementations.
