"""Guardrails for the cmenpy 2026b1 surface used by the collection.

The collection builds on three 2026b1 features:

* every family operator mixin is an **Operator Module** (``@cm.module``);
* fixed hyperparameters are declared with **``cm.Constant``**, so they are
  read-only, never constructor-bound, and inherited through the MRO;
* population views are read through the explicit **``cm.cast``** API instead
  of the deprecated implicit ``np.asarray`` cast of a full view.

These tests check those invariants structurally; ``test_algorithms.py`` covers
behaviour.
"""

from __future__ import annotations

import pathlib
import re
import typing

import pytest

from menzoo import ALGORITHMS, prepare
from menzoo.operators import (
    ComparisonOps,
    CrossoverOps,
    MutationOps,
    OperatorMixin,
    RepairOps,
    SelectionOps,
)

ALGORITHMS_PACKAGE = "menzoo.algorithms"


def _constant_fields(cls: type) -> dict[str, typing.Any]:
    """Return ``{name: value}`` for the ``cm.Constant`` fields declared on ``cls``."""
    out: dict[str, typing.Any] = {}
    for klass, hints in (
        (c, typing.get_type_hints(c, include_extras=True)) for c in cls.__mro__
    ):
        for name, hint in hints.items():
            if name not in vars(klass):
                continue  # inherited annotation, declared elsewhere
            args = typing.get_args(hint)
            if len(args) >= 2 and isinstance(args[1], dict) and "constant" in args[1]:
                out[name] = args[1]["constant"]
    return out


def family_mixins() -> dict[str, type]:
    """Every family Operator Module reachable from the registry."""
    found: dict[str, type] = {}
    for model in ALGORITHMS.values():
        for klass in model.model_class.__mro__:
            if klass.__module__.startswith(
                ALGORITHMS_PACKAGE
            ) and klass.__name__.endswith("OperatorMixin"):
                found[klass.__name__] = klass
    return found


def test_every_family_mixin_is_an_operator_module() -> None:
    """``@cm.module`` materialized every declared constant on the mixin itself."""
    mixins = family_mixins()
    assert len(mixins) == 123, "one Operator Module per family"
    with_module = 0
    for name, cls in mixins.items():
        declared = _constant_fields(cls)
        if not declared:
            continue
        with_module += 1
        for field in declared:
            assert field in vars(cls), f"{name}.{field} was not materialized"
    assert with_module > 70, "the constants pass should cover most families"


def test_operator_mixin_composes_the_shared_modules() -> None:
    """The global vocabulary is split into focused Operator Modules."""
    mro = OperatorMixin.__mro__
    for module in (RepairOps, MutationOps, CrossoverOps, SelectionOps, ComparisonOps):
        assert module in mro, f"{module.__name__} is not composed by OperatorMixin"
        assert vars(module) is not None
    assert MutationOps.LEVY_BETA == 1.5
    assert MutationOps.CHAOTIC_DEFAULT == "chebyshev"


def test_constants_are_reachable_through_the_model_class() -> None:
    """A model inherits its family constants and reads them as ``self.NAME``."""
    gwo: typing.Any = ALGORITHMS["GreyWolfOptimizer"].model_class
    family: typing.Any = family_mixins()["GreyWolfOptimizerOperatorMixin"]
    # declared on the family Operator Module, materialized at import
    assert family.CONTROL_A_START == 2.0
    assert gwo.CONTROL_A_START == 2.0
    # inherited from the global vocabulary through ``OperatorMixin``
    assert gwo.LEVY_BETA == MutationOps.LEVY_BETA


@pytest.mark.parametrize("name", sorted(ALGORITHMS))
def test_constants_are_never_constructor_bound(name: str) -> None:
    """Passing a constant to the model constructor raises ``TypeError``."""
    model_class = ALGORITHMS[name].model_class
    constants = _constant_fields(model_class)
    for field in constants:
        with pytest.raises(TypeError, match=field):
            ALGORITHMS[name](seed=1, **{field: 0.42})


@pytest.mark.parametrize("name", sorted(ALGORITHMS))
def test_constants_are_read_only(name: str) -> None:
    """A constant cannot be reassigned on a model instance."""
    model_class = ALGORITHMS[name].model_class
    instance = model_class.__new__(model_class)  # skip argument binding
    for field, value in _constant_fields(model_class).items():
        assert getattr(instance, field) == value
        with pytest.raises(AttributeError):
            setattr(instance, field, 0.42)


def test_no_family_shadows_a_base_constant_with_a_different_value() -> None:
    """Composite families (WOG, QGWO, QIGA) must not redeclare a base constant."""
    for name, model in sorted(ALGORITHMS.items()):
        seen: dict[str, object] = {}
        for klass in reversed(model.model_class.__mro__):
            for field, value in _constant_fields(klass).items():
                if field in seen and seen[field] != value:
                    pytest.fail(
                        f"{name}: {klass.__name__}.{field} = {value!r} shadows "
                        f"{seen[field]!r} declared by a base class"
                    )
                seen[field] = value


def test_inherited_kernels_are_reported_by_prepare() -> None:
    """``cm.prepare`` walks the MRO, so module kernels are compiled and listed."""
    # `clip` comes from RepairOps, `hunt` from the GWO family module
    kernels = prepare(ALGORITHMS["RandomWalkGreyWolfOptimizer"](seed=1))
    assert "clip" in kernels
    assert "hunt" in kernels


def test_no_deprecated_full_view_casts() -> None:
    """No ``np.asarray`` of a full ``pop.X``/``pop.F`` view remains in the tree."""
    root = pathlib.Path(__file__).resolve().parent.parent / "src" / "menzoo"
    pattern = re.compile(r"np\.asarray\(\s*\w+\.(?:X|F)\s*\)")
    offenders = [
        f"{path}:{lineno}"
        for path in sorted(root.rglob("*.py"))
        for lineno, line in enumerate(path.read_text().splitlines(), 1)
        if pattern.search(line)
    ]
    assert not offenders, "deprecated full-view casts: " + ", ".join(offenders)
