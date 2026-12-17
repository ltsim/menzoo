"""Tune Gaussian denoising sigma on a noisy image using scikit-image and menzoo.

Usage::

    uv run --with scikit-image --with matplotlib \\
        python examples/images/image_denoising.py
"""

import matplotlib.pyplot as plt
from skimage import data, filters, metrics, util

import menzoo as mz

clean = util.img_as_float(data.coins())
noisy = util.random_noise(clean, mode="gaussian", var=0.01, rng=1)

best_psnr, best_params = mz.get_optimizer("ParticleSwarmOptimization")(seed=1).solve(
    lambda params: float(
        metrics.peak_signal_noise_ratio(
            clean,
            filters.gaussian(noisy, sigma=float(params[0])),
            data_range=1.0,
        )
    ),
    bounds=[(0.1, 4.0)],
    sense="max",
    epochs=30,
    pop_size=12,
)

sigma = float(best_params[0])
denoised = filters.gaussian(noisy, sigma=sigma)
print(f"Best PSNR: {best_psnr:.2f} dB (sigma={sigma:.3f})")

fig, axes = plt.subplots(1, 3, figsize=(12, 4))
for ax, img, title in zip(
    axes,
    [clean, noisy, denoised],
    ["Clean", "Noisy", f"Denoised (sigma={sigma:.2f}, {best_psnr:.1f} dB)"],
    strict=True,
):
    ax.imshow(img, cmap="gray")
    ax.set_title(title)
    ax.axis("off")

plt.show()
