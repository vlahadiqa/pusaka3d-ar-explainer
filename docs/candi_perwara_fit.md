# Candi Perwara Scene Reconstruction Results

Added an analytic **candi perwara** (companion shrine flanking Candi Siwa on the eastern `+x` terrace) in `nerf_toy.scene_density_color`:
- Cylinder body: center `(0.80, y, 0.0)`, radius `0.16`, `y in [-0.60, 0.05]`, colour `(0.72, 0.36, 0.24)`
- Conical roof: center `(0.80, y, 0.0)`, base radius `0.16` tapering to `0` over `y in (0.05, 0.40]`, colour `(0.84, 0.48, 0.28)`

## `fit_nerf_toy.py` Results (12^3 VoxelGrid, 8 views, 20x16 px, 32 samples/ray, lr=100.0, 800 iters)

| Iteration | Starter Train MSE | New Scene Train MSE |
|---|---|---|
| 0 | 0.13714 | 0.13619 |
| 200 | 0.02095 | 0.02289 |
| 400 | 0.01390 | 0.01554 |
| 600 | 0.01083 | 0.01228 |
| 799 | 0.00912 | 0.01046 |

- **Mean training-view PSNR:** `20.00 dB` (starter: `20.69 dB`)
- **Held-out novel view (22.5 deg) PSNR:** `14.64 dB` (starter: `14.44 dB`)
- Figures: `docs/figures/novel_view_target.png`, `docs/figures/novel_view_predicted.png`, `docs/figures/novel_view_diff_x4.png`
