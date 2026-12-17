"""Kernel introspection for template models.

Since ``cmenpy`` 2026b1, ``cm.kernels`` and ``cm.prepare`` walk the class
MRO, so kernels inherited from operator mixins are reported by the engine
itself. These helpers forward to it and keep the collection's public names.
"""

from cmenpy import prepare
from cmenpy.compile import kernels

__all__ = ["kernels", "prepare"]
