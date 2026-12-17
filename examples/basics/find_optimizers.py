"""Filter and inspect registered optimizers with find_optimizers."""

import menzoo as mz

swarm_adaptive = mz.find_optimizers("Adaptive", taxonomy="swarm")
print("Swarm adaptive:", list(swarm_adaptive))

gwo_family = mz.find_optimizers(family="GWO")
print(f"GWO family ({len(gwo_family)}):", list(gwo_family))

primary = mz.find_optimizers(primary_only=True)
print("Primary optimizers:", len(primary))

info = mz.describe_optimizer("GWO")
print(f"Info: {info.name} -> taxonomy={info.taxonomy}, acronym={info.acronym}")
