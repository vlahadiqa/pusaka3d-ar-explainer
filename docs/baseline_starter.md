# Baseline Starter Numbers (Before Any Modification)

Recorded on commit `af67afa` using Python 3.12.6, NumPy 2.4.3.

## 1. `fit_nerf_toy.py` (12^3 VoxelGrid, 8 views, 20x16 px, 32 samples/ray, lr=100.0, 800 iters)

| Iteration | Train MSE |
|---|---|
| 0 | 0.13714 |
| 200 | 0.02095 |
| 400 | 0.01390 |
| 600 | 0.01083 |
| 799 | 0.00912 |

- **Mean training-view PSNR:** `20.69 dB`
- **Held-out novel view (22.5 deg) PSNR:** `14.44 dB`

## 2. `nerf_bug.py` (12^3 VoxelGrid, 20x16 px, 32 samples/ray, lr=100.0, 500 iters)

| Condition | Views | Iter 0 MSE | Iter 499 MSE | Mean Train PSNR | Held-out Novel View (190.0 deg) PSNR |
|---|---|---|---|---|---|
| BUGGY | 2 views `[0, 20]` deg | 0.14053 | 0.00866 | 21.03 dB | 9.30 dB |
| FIXED | 8 views `[0..315]` deg | 0.13714 | 0.01214 | 19.49 dB | 12.02 dB |

- **Novel-view PSNR gap (FIXED - BUGGY):** `+2.71 dB`
