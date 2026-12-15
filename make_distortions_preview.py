#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Генерирует наглядную полосу из 4 кадров одного QR-кода для README.md:
Оригинал -> Смаз k=11 px -> 3D-перспектива 40° -> Контраст α=0.12 + шум σ=12.

Запуск:
    python make_distortions_preview.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from qr_benchmark import (
    NOISE_SIGMA,
    SEED,
    apply_contrast_noise,
    apply_motion_blur,
    apply_perspective_3d,
    generate_synthetic_base_dataset,
)


def main() -> None:
    samples = generate_synthetic_base_dataset(1, seed=SEED)
    s = samples[0]
    rng = np.random.default_rng(SEED + 100)

    img_clean = s["image"]
    img_blur = apply_motion_blur(img_clean, kernel_size=11, angle_deg=25.0)
    img_persp, _ = apply_perspective_3d(img_clean, s["gt_poly"], angle_deg=40.0, sign=1.0)
    img_noise = apply_contrast_noise(img_clean, alpha=0.12, noise_sigma=NOISE_SIGMA, rng=rng)

    panels = [
        (img_clean, "1. Оригинал (512×512)", "OpenCV: 100%  |  WeChat: 100%"),
        (img_blur, "2. Смаз движения (k = 11 px)", "OpenCV: 10.0%  |  WeChat: 82.5%"),
        (img_persp, "3. 3D-перспектива (θ = 40°)", "OpenCV: 72.5%  |  WeChat: 95.0%"),
        (img_noise, "4. Контраст α=0.12 + шум σ=12", "OpenCV: 0.0%  |  WeChat: 100.0%"),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(15.0, 4.15))
    for ax, (img, title, sub) in zip(axes, panels):
        ax.imshow(img)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#CBD5E1")
            sp.set_linewidth(1.1)
        ax.set_title(f"{title}\n{sub}", fontsize=10.2, fontweight="bold", color="#1B3A5C", pad=8)

    fig.tight_layout()
    out_path = Path("outputs/figures/fig0_distortions_preview.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Превью искажений сохранено: {out_path}")


if __name__ == "__main__":
    main()