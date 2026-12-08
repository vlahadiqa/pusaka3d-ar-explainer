"""Experiment: sweep initial sigma_raw values (-5, -2, 0, 2) to demonstrate
the crushed-gradient pitfall when sigma_raw starts too negative.

Saves a train MSE vs iteration plot to docs/figures/sigma_init_sweep.png
and prints the MSE table at iterations 0, 200, 400, and 800.
Deterministic (fixed seed=0, same 8-view capture).
"""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from fit_nerf_toy import load_capture
from nerf_toy import VoxelGrid, render_analytic, render_grid, train, ring_camera, psnr

INIT_VALUES = [-5.0, -2.0, 0.0, 2.0]
RESOLUTION = 12
LR = 100.0
N_ITERS = 801  # logs at 0, 20, ..., 800
LOG_EVERY = 20
NOVEL_ANGLE_DEG = 22.5


def run_sweep():
    manifest, views, targets = load_capture()
    W, H, FOV = manifest["width"], manifest["height"], manifest["fov_deg"]
    near, far, n_samples = manifest["near"], manifest["far"], manifest["n_samples"]

    novel_cam, novel_c2w = ring_camera(
        NOVEL_ANGLE_DEG, radius=manifest["radius"], height=manifest["camera_height"]
    )
    novel_target = render_analytic(W, H, FOV, novel_cam, novel_c2w, near, far, n_samples)

    results = {}
    for init_val in INIT_VALUES:
        grid = VoxelGrid(resolution=RESOLUTION, seed=0)
        grid.sigma_raw.fill(init_val)
        history = train(
            grid, views, W, H, FOV, targets,
            near, far, n_samples, lr=LR, n_iters=N_ITERS, log_every=LOG_EVERY,
        )
        novel_pred, _ = render_grid(grid, W, H, FOV, novel_cam, novel_c2w, near, far, n_samples)
        novel_psnr = psnr(novel_pred, novel_target)
        hist_dict = dict(history)
        results[init_val] = {
            "history": history,
            "mse_0": hist_dict[0],
            "mse_200": hist_dict[200],
            "mse_400": hist_dict[400],
            "mse_800": hist_dict[800],
            "novel_psnr": novel_psnr,
        }
    return results


def main():
    results = run_sweep()

    print("| sigma_raw init | iter 0 MSE | iter 200 MSE | iter 400 MSE | iter 800 MSE | novel PSNR (22.5 deg) |")
    print("|---|---|---|---|---|---|")
    for init_val in INIT_VALUES:
        r = results[init_val]
        print(
            f"| {init_val:>4.1f} | {r['mse_0']:.5f} | {r['mse_200']:.5f} | "
            f"{r['mse_400']:.5f} | {r['mse_800']:.5f} | {r['novel_psnr']:.2f} dB |"
        )

    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "docs", "figures")
    os.makedirs(out_dir, exist_ok=True)
    fig_path = os.path.join(out_dir, "sigma_init_sweep.png")

    plt.figure(figsize=(7.5, 4.5))
    for init_val in INIT_VALUES:
        hist = results[init_val]["history"]
        iters = [it for it, _ in hist]
        mses = [m for _, m in hist]
        plt.plot(iters, mses, linewidth=2, label=f"sigma_raw = {init_val:g}")
    plt.xlabel("Iteration")
    plt.ylabel("Train MSE")
    plt.title("Crushed-Gradient Pitfall: Effect of Initial sigma_raw on Training")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_path, dpi=150)
    plt.close()
    print(f"saved {fig_path}")


if __name__ == "__main__":
    main()
