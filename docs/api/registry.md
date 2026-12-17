# Registry

`ALGORITHMS` maps every full class name to its optimizer,
`GROUPS` maps each taxonomy to its primary classes,
`get_optimizer(name)` resolves a class name or family acronym (e.g.
`"GWO"`), `find_optimizers(...)` filters by taxonomy, family, or
pattern, and `describe_optimizer(name)` returns catalogue metadata.

```{eval-rst}
.. automodule:: menzoo.algorithms
   :members:

```
