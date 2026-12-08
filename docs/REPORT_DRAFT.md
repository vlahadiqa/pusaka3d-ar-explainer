# Module 5 Analysis Report Draft (A1–A5)

> Dokumen ini adalah kerangka laporan praktikum Modul 5. Angka dan hasil verifikasi berasal dari eksekusi nyata di repositori; bagian bertanda `TODO (mahasiswa)` wajib diisi sendiri oleh mahasiswa.

---

## A1 — Pinhole Ray Generation & Phone Camera Calculation

### Verifikasi Numerik E1 (`python ray_generator.py`)
- Input: `f = 100 px`, principal point `(320, 240)`, pixel `(400, 240)`.
- Output aktual:
  - Unnormalised camera-space direction: `(0.800, -0.000, -1.000)`
  - Normalised direction: `(0.625, -0.000, -0.781)` (exact float: `(0.6246950475544243, -0.0, -0.7808688094430303)`, norm `1.0`).

### Perhitungan Ray Manual dengan Focal Length HP Sendiri
- `TODO (mahasiswa): Catat resolusi foto dan focal length (dalam piksel atau ekuivalen sensor) dari kamera HP yang kamu gunakan, lalu hitung arah ray ter-normalisasi untuk satu piksel non-pusat secara manual.`

---

## A2 — Volume Rendering, Analytic Gradient, & Pitfall Sweep

### Verifikasi Numerik E2 (`python volume_render.py`)
- Sample 1 (red): `T = 1.000`, `alpha = 0.500`, `weight = 0.500`
- Sample 2 (green): `T = 0.500`, `alpha = 0.500`, `weight = 0.250`
- Sample 3 (blue, opaque): `T = 0.250`, `alpha = 1.000`, `weight = 0.250`
- Background weight: `0.000`; total weights + background = `1.000`
- Final pixel colour: `(0.500, 0.250, 0.250)`

### Rekonstruksi Scene dengan *Candi Perwara* (`fit_nerf_toy.py`)
- Scene diperluas dengan bentuk analitik *candi perwara* (silinder + kerucut atap di `(0.80, y, 0.0)`, warna terakota).
- Hasil training `12^3` VoxelGrid (8 views, `20x16 px`, 32 samples/ray, `lr=100.0`, 800 iterasi):
  - Iter 0 MSE: `0.13619` → Iter 200: `0.02289` → Iter 400: `0.01554` → Iter 600: `0.01228` → Iter 799: `0.01046`
  - Mean training-view PSNR: `20.00 dB` (starter: `20.69 dB`)
  - Held-out novel view (`22.5 deg`) PSNR: `14.64 dB` (starter: `14.44 dB`)

### Verifikasi Gradien Finite-Difference & Break-It-on-Purpose (`tests.py`)
- Gradien analitik vs central finite-difference (`eps = 1e-4`):
  - Density (`sigma_raw`) worst mismatch: `1.48e-11`
  - Color (`color_raw`) worst mismatch: `4.89e-11` (batas `< 1e-6`)
- Break-it-on-purpose (menghapus *suffix term* pada salinan fungsi backward): gagal keras dengan `max|err| = 1.59e-01` (`>> 1e-6`).
- Break-it-on-purpose (menghapus guard `alpha == 1`): menghasilkan `inf` akibat pembagian `1 - alpha = 0`.

### Eksperimen Sweep `sigma_raw` (`experiment_sigma_init.py`)
| `sigma_raw` init | iter 0 MSE | iter 200 MSE | iter 400 MSE | iter 800 MSE | novel PSNR (`22.5 deg`) |
|---|---|---|---|---|---|
| `-5.0` | `0.11185` | `0.07973` | `0.05700` | `0.04974` | `9.72 dB` |
| `-2.0` | `0.07109` | `0.02987` | `0.01613` | `0.00873` | `19.23 dB` |
| `0.0` | `0.13619` | `0.02289` | `0.01554` | `0.01045` | `14.64 dB` |
| `2.0` | `0.15151` | `0.02963` | `0.02445` | `0.02049` | `11.31 dB` |

- `TODO (mahasiswa): Tuliskan interpretasi pribadimu mengenai mengapa init -5.0 mengalami crushed gradient, mengapa -2.0 unggul pada scene/seed ini, dan keterbatasan eksperimen (1 scene, 1 seed, 1 novel view).`

---

## A3 — Diagnose-and-Fix: View Coverage (`nerf_bug.py`)

### Prediksi Sebelum Melihat Angka Novel-View
- `TODO (mahasiswa): Tuliskan prediksimu sebelum menjalankan atau melihat hasil novel-view PSNR.`

### Hasil Aktual
| Kondisi | Views | Iter 0 MSE | Iter 499 MSE | Mean Train PSNR | Held-out Novel (`190.0 deg`) PSNR |
|---|---|---|---|---|---|
| BUGGY | 2 views `[0, 20]` deg | `0.14246` | `0.00922` | `20.74 dB` | `9.30 dB` |
| FIXED | 8 views `[0..315]` deg | `0.13619` | `0.01367` | `18.87 dB` | `12.01 dB` |

- Selisih Novel-View PSNR: `+2.71 dB` (`FIXED - BUGGY`).
- Catatan visibilitas *candi perwara*: pada sudut `190.0 deg`, selisih piksel ground truth sebelum vs sesudah penambahan perwara hanya `1/320` (`max_abs_diff = 0.00185`) karena teroklusi candi utama; pada sudut `22.5 deg`, perwara terlihat jelas (`18/320` piksel berubah, `max_abs_diff = 0.38173`).

### Mengapa PSNR Training Saja Tidak Cukup?
- `TODO (mahasiswa): Jelaskan dengan bahasamu sendiri mengapa model 2-view mencapai train PSNR lebih tinggi (20.74 dB) tetapi gagal di sudut baru (9.30 dB).`

---

## A4 — AR App, Occlusion, Limitasi, & Integrasi Capstone

### Prediksi, Pengukuran Oklusi, & Hasil Uji Perangkat Fisik
- **Prediksi & Pengukuran Oklusi:** Lihat [`docs/occlusion_prediction.md`](occlusion_prediction.md) dan [`docs/occlusion_test_log.md`](occlusion_test_log.md) (skrip uji: [`docs/occlusion_test.js`](occlusion_test.js)).
- **Hasil Uji HP Fisik:** `TODO (mahasiswa): Catat perangkat, OS, browser, dan hasil pengamatan skala/anchoring/occlusion setelah membuka URL GitHub Pages di HP fisik.`

### Verifikasi Otomatis Sebelum Handoff AR (`verify_ar_app.py`)
- Playwright headless Chromium (`159.0.8154.6`, `--use-gl=swiftshader`): **`ALL CHECKS PASSED (10 ok)`** (WebGL canvas aktif, 5 hotspot terinjeksi, panel info + sumber terbuka, toggle EN/ID bekerja, quiz mode memilih target, 0 JS errors).
- `tests.py`: **`ALL CHECKS PASSED (68 ok)`**, termasuk verifikasi GLB (`0.45 m`, `min_y = 0.0`, 1 tekstur, 1 material) dan jarak seluruh 5 hotspot ke permukaan mesh (`0.00400 m <= 0.01 m`).

### Limitasi Teknis
- Model adalah rekonstruksi sederhana 34 balok (bukan replika detail Prambanan).
- Sesi AR membutuhkan HTTPS (GitHub Pages); `file://` memblokir `fetch("assets/hotspots.json")`.
- iOS Quick Look membutuhkan file `.usdz` melalui atribut `ios-src` pada `<model-viewer>`.

### Integrasi Capstone *(DRAF - tulis ulang dengan katamu sendiri)*
> Aset Candi Prambanan dari modul sebelumnya diintegrasikan ke Modul 5 dengan mengonversi `mymodel.obj` (Modul 3/4, 272 verteks, 408 segitiga, tinggi `1.49` unit) dan tekstur relief `mytex.png` (256×256, CC BY 4.0 oleh Indonesiagood) menjadi satu berkas biner `pusaka_temple.glb` (`162.3 KB`) melalui `ar_app/make_prambanan_glb.py`. Dalam proses konversi, koordinat V tekstur dibalik (`1 - v`) agar sesuai konvensi glTF, dan geometri diskalakan sebesar `SCALE_FACTOR = 0.45 / 1.49 = 0.302013` sehingga tinggi model menjadi `0.45 m` dengan alas tepat di `y = 0` untuk skala meja (`ar-scale="fixed"`). Lima titik *hotspot* dihitung langsung dari segitiga permukaan mesh hasil skala dengan offset `0.004 m` sepanjang normalnya. Sementara itu, kerangka antarmuka `<model-viewer>` di `index.html` dan logika interaksi di `app.js` tetap dipertahankan dengan penambahan tampilan daftar sumber pada panel informasi.

---

## A5 — Reproducibility & Etika AI Graphics

### Reproducibility
- Seluruh pipeline dari-nol (`ray_generator.py`, `volume_render.py`, `capture.py`, `fit_nerf_toy.py`, `nerf_bug.py`, `experiment_sigma_init.py`, `make_prambanan_glb.py`) deterministik dan terverifikasi oleh `python tests.py` (`68 ok`) serta `python ar_app/verify_ar_app.py` (`10 ok`).

### Refleksi Etika (Insiden ArtStation Des 2022 & Nefertiti 2016)
- `TODO (mahasiswa): Tulis refleksi mengenai protes seniman di ArtStation (Desember 2022) terkait dataset pelatihan AI generatif dan kontroversi pemindaian 3D/kepemilikan data Nefertiti (2016), lengkap dengan sumber tepercaya yang kamu rujuk.`
