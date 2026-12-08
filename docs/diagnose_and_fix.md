# Diagnose-and-Fix: View Coverage (`nerf_bug.py`)

## Prediksi Sebelum Melihat Angka Novel-View

TODO (mahasiswa): Tuliskan hipotesis awalmu sebelum melihat hasil PSNR novel-view—apa yang kamu duga akan terjadi ketika model dilatih hanya dengan 2 view berdekatan (`0 deg` dan `20 deg`) dibandingkan 8 view mengelilingi objek?

## Hasil Aktual (`python nerf_bug.py`)

Konfigurasi: `12^3` VoxelGrid, resolusi `20x16` px, `32` samples/ray, `lr=100.0`, `500` iterasi, novel view held-out di `190.0 deg`.

| Kondisi | Jumlah & Sudut View | Iter 0 MSE | Iter 499 MSE | Mean Train PSNR | Held-out Novel View (190.0 deg) PSNR |
|---|---|---|---|---|---|
| BUGGY | 2 views `[0, 20]` deg | 0.14246 | 0.00922 | 20.74 dB | 9.30 dB |
| FIXED | 8 views `[0, 45, 90, 135, 180, 225, 270, 315]` deg | 0.13619 | 0.01367 | 18.87 dB | 12.01 dB |

- **Selisih Novel-View PSNR (FIXED - BUGGY):** `+2.71 dB` (syarat `> 1.0 dB` terpenuhi).
- Gambar perbandingan:
  - `docs/figures/bug_novel_target.png`
  - `docs/figures/bug_novel_buggy.png`
  - `docs/figures/bug_novel_fixed.png`

## Mengapa PSNR Training Saja Tidak Cukup?

TODO (mahasiswa): Jelaskan dengan bahasamu sendiri mengapa kondisi BUGGY memiliki mean training PSNR lebih tinggi (`20.74 dB` vs `18.87 dB`) namun gagal total pada novel view (`9.30 dB`), serta hubungannya dengan *overfitting* / *floaters* pada NeRF.
