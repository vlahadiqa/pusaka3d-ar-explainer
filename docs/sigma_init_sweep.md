# Pitfall Experiment: `sigma_raw` Initialization Sweep

Script: [`experiment_sigma_init.py`](../experiment_sigma_init.py) (12^3 `VoxelGrid`, 8 views, 20x16 px, 32 samples/ray, `lr=100.0`, `seed=0`, 800 iterations).

| `sigma_raw` init | iter 0 MSE | iter 200 MSE | iter 400 MSE | iter 800 MSE | novel PSNR (22.5 deg) |
|---|---|---|---|---|---|
| -5.0 | 0.11185 | 0.07973 | 0.05700 | 0.04974 | 9.72 dB |
| -2.0 | 0.07109 | 0.02987 | 0.01613 | 0.00873 | 19.23 dB |
| 0.0 | 0.13619 | 0.02289 | 0.01554 | 0.01045 | 14.64 dB |
| 2.0 | 0.15151 | 0.02963 | 0.02445 | 0.02049 | 11.31 dB |

- Plot: `docs/figures/sigma_init_sweep.png`
- At `sigma_raw = -5.0`, `softplus'(-5) = sigmoid(-5) ≈ 0.0067`, crushing the density gradient from step 0.
- At `sigma_raw = 2.0`, initial density `softplus(2) ≈ 2.13` makes outer voxels overly opaque, attenuating transmittance `T` to interior voxels.
