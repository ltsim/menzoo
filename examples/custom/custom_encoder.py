"""Custom encoder/decoder subclassing cmenpy.BaseDecoder for task assignment."""

import cmenpy as cm
import numpy as np
from numpy.typing import NDArray

import menzoo as mz


class MachineAssignmentDecoder(cm.BaseDecoder):
    """Map continuous keys in [0, 1] to discrete machine IDs in 0..n_machines-1."""

    name = "machine_assignment"

    def __init__(self, n_tasks: int, n_machines: int, mode: str = "keys") -> None:
        up_val = 1.0 if mode == "keys" else float(n_machines - 1)
        super().__init__(
            np.zeros(n_tasks, dtype=float),
            np.full(n_tasks, up_val, dtype=float),
            mode=mode,
        )
        self.n_machines = n_machines

    def _repair(self, rows: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.clip(np.rint(rows), 0, self.n_machines - 1).astype(float)

    def _sample(self, rng: np.random.Generator, size: int) -> NDArray[np.float64]:
        return rng.integers(0, self.n_machines, size=(size, self.n_vars)).astype(float)

    def decode(self, x: NDArray[np.float64]) -> NDArray[np.intp]:
        arr = np.asarray(x, dtype=float)
        if self.mode == "keys":
            scaled = np.floor(np.clip(arr, 0.0, 1.0 - 1e-12) * self.n_machines)
            return scaled.astype(np.intp)
        return np.clip(np.rint(arr), 0, self.n_machines - 1).astype(np.intp)

    def encode(self, x: NDArray[np.intp]) -> NDArray[np.float64]:
        arr = np.asarray(x, dtype=float)
        return (arr + 0.5) / self.n_machines if self.mode == "keys" else arr


durations = np.array(
    [
        [4.0, 7.0, 5.0],
        [6.0, 2.0, 8.0],
        [3.0, 5.0, 4.0],
        [8.0, 4.0, 3.0],
        [5.0, 6.0, 2.0],
        [2.0, 5.0, 6.0],
    ]
)
n_tasks, n_machines = durations.shape
decoder = MachineAssignmentDecoder(n_tasks, n_machines, mode="keys")

best_makespan, best_assignment = mz.get_optimizer("GreyWolfOptimizer")(seed=1).solve(
    lambda assign: float(
        np.bincount(
            assign, weights=durations[np.arange(n_tasks), assign], minlength=n_machines
        ).max()
    ),
    space=decoder,
    epochs=60,
    pop_size=20,
)

print(f"Best makespan:   {best_makespan:.2f}")
print(f"Task assignment: {best_assignment.tolist()}")
print(f"Encoded keys:    {np.round(decoder.encode(best_assignment), 3).tolist()}")
