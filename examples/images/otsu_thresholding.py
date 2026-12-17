"""Multi-level Otsu image thresholding using scikit-image and menzoo.

Usage::

    uv run --with scikit-image --with matplotlib \\
        python examples/images/otsu_thresholding.py
"""

import cmenpy as cm
import matplotlib.pyplot as plt
import numpy as np
from skimage import data

import menzoo as mz

image = data.camera()
hist, _ = np.histogram(image, bins=256, range=(0, 256))
probs = hist.astype(float) / hist.sum()
levels = np.arange(256, dtype=float)
global_mean = float(np.dot(probs, levels))


def otsu_between_variance(thresholds: np.ndarray) -> float:
    cuts = np.sort(thresholds)
    boundaries = [0, int(cuts[0]), int(cuts[1]), int(cuts[2]), 256]
    variance = 0.0
    for i in range(4):
        start, end = boundaries[i], boundaries[i + 1]
        w = float(probs[start:end].sum())
        if w > 0.0:
            mean_k = float(np.dot(probs[start:end], levels[start:end])) / w
            variance += w * (mean_k - global_mean) ** 2
    return variance


best_var, best_cuts = mz.get_optimizer("GreyWolfOptimizer")(seed=1).solve(
    otsu_between_variance,
    space=cm.integers(1, 254, n_vars=3),
    sense="max",
    epochs=50,
    pop_size=20,
)

cuts = np.sort(best_cuts)
segmented = np.digitize(image, bins=cuts)
print(f"Best variance: {best_var:.2f}")
print(f"Thresholds:    {cuts.tolist()}")

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].imshow(image, cmap="gray")
axes[0].set_title("Original (camera)")
axes[0].axis("off")
axes[1].imshow(segmented, cmap="viridis")
axes[1].set_title(f"4-level Otsu ({cuts.tolist()})")
axes[1].axis("off")

plt.show()
