"""Shared typing aliases for kernel signatures.

These ``Annotated`` markers describe how ``cmenpy`` casts and
types each kernel argument (equivalent to the ``"Array[float, 2]"`` string
form, while remaining valid under static type checking)."""

from typing import Annotated

import cmenpy as cm
import numpy as np

__all__ = ["FloatMatrix", "FloatVector", "ScalarFloat"]

#: Two-dimensional float array, e.g. a``(pop_size, ndim) `` population block.
FloatMatrix = Annotated[np.ndarray, cm.Array[float, 2]]

#: One-dimensional float array, e.g. a fitness vector or one solution.
FloatVector = Annotated[np.ndarray, cm.Array[float, 1]]

#: A single float scalar, e.g. a coefficient or bound.
ScalarFloat = Annotated[float, cm.Scalar[float]]
