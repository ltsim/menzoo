# Runtime helpers

Kernel introspection forwarded to `cmenpy`: since 2026b1,
`cm.kernels` and `cm.prepare` walk the class MRO, so operators
inherited from operator mixins are reported as well.

```{eval-rst}
.. automodule:: menzoo.runtime
   :members:

```
