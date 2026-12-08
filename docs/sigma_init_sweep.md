# Pitfall Experiment: `sigma_raw` Initialization Sweep

Script: [`experiment_sigma_init.py`](../experiment_sigma_init.py) (12^3 `VoxelGrid`, 8 views, 20x16 px, 32 samples/ray, `lr=100.0`, `seed=0`, 800 iterations).

| `sigma_raw` init | iter 0 MSE | iter 200 MSE | iter 400 MSE | iter 800 MSE | novel PSNR (22.5 deg) |
|---|---|---|---|---|---|
| -5.0 | 0.11185 | 0.07973 | 0.05700 | 0.04974 | 9.72 dB |
| -2.0 | 0.07109 | 0.02987 | 0.01613 | 0.00873 | 19.23 dB |
| 0.0 | 0.13619 | 0.02289 | 0.01554 | 0.01045 | 14.64 dB |
| 2.0 | 0.15151 | 0.02963 | 0.02445 | 0.02049 | 11.31 dB |

- Plot: `docs/figures/sigma_init_sweep.png`

## Temuan

- Inisialisasi `sigma_raw = -5.0` terbukti macet (*crushed gradient*): `softplus'(-5) = sigmoid(-5) ≈ 0.0067`, sehingga MSE hanya turun dari `0.11185` ke `0.04974` pada iterasi 800 (novel PSNR `9.72 dB`).
- Pada scene ini, `sigma_raw = -2.0` justru mencapai hasil lebih baik daripada `sigma_raw = 0.0` (MSE akhir `0.00873` vs `0.01045`; novel PSNR `19.23 dB` vs `14.64 dB`). Artinya, pitfall *crushed gradient* berlaku untuk nilai negatif ekstrem (`-5.0`), bukan berarti `-2.0` selalu gagal.
- Pada `sigma_raw = 2.0`, densitas awal `softplus(2) ≈ 2.13` membuat voxel luar terlalu opak dan menahan transmisi gradien ke bagian dalam (MSE akhir `0.02049`, novel `11.31 dB`).
- **Keterbatasan:** eksperimen ini hanya diuji pada satu scene (`candi + perwara`), satu `seed=0`, dan satu sudut novel view (`22.5 deg`).

## Interpretasi Pribadi

Karena aktivasi densitas menggunakan `sigma = softplus(sigma_raw)`, besar gradien awal bergantung langsung pada turunannya `softplus'(x) = sigmoid(x)`. Pada `init = -5.0`, `sigmoid(-5) ≈ 0.0067` menyebabkan *crushed gradient* sehingga pembaruan densitas nyaris terhenti (MSE akhir `0.0497`, novel PSNR `9.72 dB`). Sebaliknya, pada `init = +2.0` (`sigmoid(2) ≈ 0.8808`), densitas awal terlalu pekat sehingga *transmittance* runtuh di lapisan terluar grid dan menutupi bagian dalam objek (MSE akhir `0.0205`, novel PSNR `11.31 dB`). Pada scene ini `init = -2.0` (`sigmoid(-2) ≈ 0.1192`) justru mengungguli `init = 0.0` (`sigmoid(0) = 0.5`) dengan MSE akhir `0.0087` vs `0.0105` dan novel PSNR `19.23 dB` vs `14.64 dB`, karena ruang kosong mendominasi volume sehingga `init = -2.0` sudah dekat dengan target `sigma ≈ 0` tanpa mematikan gradien. Batasan: hasil ini berasal dari satu scene, satu seed, dan satu sudut novel view.
