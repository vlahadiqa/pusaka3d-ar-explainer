# Module 5 Analysis Report Draft (A1–A5)

> Dokumen ini berisi laporan analisis praktikum Modul 5 (A1–A5). Angka dan hasil verifikasi berasal dari eksekusi nyata di repositori serta uji perangkat fisik oleh mahasiswa.

---

## A1 — Pinhole Ray Generation & Phone Camera Calculation

### Verifikasi Numerik E1 (`python ray_generator.py`)
- Input: `f = 100 px`, principal point `(320, 240)`, pixel `(400, 240)`.
- Output aktual:
  - Unnormalised camera-space direction: `(0.800, -0.000, -1.000)`
  - Normalised direction: `(0.625, -0.000, -0.781)` (exact float: `(0.6246950475544243, -0.0, -0.7808688094430303)`, norm `1.0`).

### Perhitungan Ray Manual dengan Focal Length HP Sendiri
- Perangkat: **Apple iPhone XR** (kamera utama 12 MP, resolusi `W = 4032`, `H = 3024`, principal point `cx = 2016`, `cy = 1512`, focal length fisik `4.25 mm`, pixel pitch `1.4 um` → `f = 4.25 / 0.0014 = 3035.7143 px`).
- Sampel piksel non-pusat `(u, v) = (2500, 1000)`:
  - Arah kamera belum ternormalisasi: `((2500 - 2016) / 3035.7143, -(1000 - 1512) / 3035.7143, -1.0) = (0.159435, 0.168659, -1.0)`
  - Norma: `1.026579`
  - Arah satuan kamera: `d_hat = (0.155307, 0.164292, -0.974109)`
  - Transformasi ke ruang dunia: `d_w = R * d_hat`, `o_w = t`.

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

- **Interpretasi:** Turunan aktivasi densitas adalah `softplus'(x) = sigmoid(x)`. Pada `init = -5.0`, `sigmoid(-5) ≈ 0.0067` menyebabkan *crushed gradient* (MSE akhir `0.04974`, novel PSNR `9.72 dB`). Pada `init = +2.0` (`sigmoid(2) ≈ 0.8808`), densitas awal terlalu pekat sehingga *transmittance* runtuh di lapisan terluar grid (MSE `0.02049`, novel PSNR `11.31 dB`). Pada scene ini `init = -2.0` (`sigmoid(-2) ≈ 0.1192`) mengungguli `init = 0.0` (`sigmoid(0) = 0.5`) dengan MSE akhir `0.00873` vs `0.01045` dan novel PSNR `19.23 dB` vs `14.64 dB`, karena ruang kosong mendominasi volume sehingga `init = -2.0` sudah dekat target `sigma ≈ 0` tanpa mematikan gradien. **Batasan:** eksperimen ini hanya menguji satu scene, satu seed (`seed=0`), dan satu novel view (`22.5 deg`).

---

## A3 — Diagnose-and-Fix: View Coverage (`nerf_bug.py`)

### Prediksi Sebelum Melihat Angka Novel-View
- Dengan hanya 2 view berdekatan (`0 deg` dan `20 deg`), model diprediksi mengalami *view overfitting* pada sisi depan dan gagal merekonstruksi sisi belakang pada sudut baru (`190 deg`), sehingga novel-view PSNR akan jauh lebih rendah dibanding pelatihan 8 view melingkar.

### Hasil Aktual
| Kondisi | Views | Iter 0 MSE | Iter 499 MSE | Mean Train PSNR | Held-out Novel (`190.0 deg`) PSNR |
|---|---|---|---|---|---|
| BUGGY | 2 views `[0, 20]` deg | `0.14246` | `0.00922` | `20.74 dB` | `9.30 dB` |
| FIXED | 8 views `[0..315]` deg | `0.13619` | `0.01367` | `18.87 dB` | `12.01 dB` |

- Selisih Novel-View PSNR: `+2.71 dB` (`FIXED - BUGGY`).
- Catatan visibilitas *candi perwara*: pada sudut `190.0 deg`, selisih piksel ground truth sebelum vs sesudah penambahan perwara hanya `1/320` (`max_abs_diff = 0.00185`) karena teroklusi candi utama; pada sudut `22.5 deg`, perwara terlihat jelas (`18/320` piksel berubah, `max_abs_diff = 0.38173`).

### Mengapa PSNR Training Saja Tidak Cukup?
- Pada kondisi BUGGY (2 view berdekatan di `0 deg` dan `20 deg`), mean training PSNR tinggi (`20.74 dB` vs FIXED `18.87 dB`), tetapi novel-view PSNR di `190 deg` jatuh ke `9.30 dB` karena *view overfitting* dan *depth ambiguity* (*floaters* di dekat kamera, sisi belakang tidak pernah diamati). Menambah cakupan ke 8 view melingkar (`0..315 deg`) menaikkan novel PSNR ke `12.01 dB` (`+2.71 dB`). Selain itu, pada sudut `190 deg` *candi perwara* hampir tertutup penuh oleh candi utama (`1/320` piksel berbeda), menjelaskan mengapa novel PSNR BUGGY tetap `9.30 dB` sebelum dan sesudah *shape* perwara ditambahkan.

---

## A4 — AR App, Occlusion, Limitasi, & Integrasi Capstone

### Prediksi, Pengukuran Oklusi, & Hasil Uji Perangkat Fisik
- **Prediksi & Pengukuran Oklusi:** Secara kronologis, prediksi awal ditulis pukul 16:37 WIB sebelum memeriksa `hotspots.json`, direvisi pukul 16:4x WIB setelah pengecekan posisi/normal di `hotspots.json`, lalu diukur dengan skrip raycast terkalibrasi ([`docs/occlusion_test.js`](occlusion_test.js)): `selasar` terhalang `0.270 m` pada sudut `180/30` deg, `atap` (`0.103 m`) dan `tubuh_pintu` (`0.053 m`) terhalang pada `0/10` deg, ambang batas `kaki_candi` terukur di `81-82 deg` (vs teori `80.69 deg`), dan `ratna` aman (`0.004-0.005 m`). Rekonsiliasi lengkap merujuk [`docs/occlusion_prediction.md`](occlusion_prediction.md) dan [`docs/occlusion_test_log.md`](occlusion_test_log.md).
- **Hasil Uji HP Fisik:** Diuji pada **Apple iPhone XR** (iOS 18.7.12, Safari) pada 8 Desember 2026 pukul 20.04-20.05 WIB di `https://vlahadiqa.github.io/pusaka3d-ar-explainer/`. Tampilan 3D, tekstur batu, 5 hotspot dwibahasa, panel info + sumber terbaru, dan tombol AR berfungsi. Mengetuk `'View in your space (AR)'` berhasil meluncurkan iOS AR Quick Look via konversi GLB->USDZ otomatis di sisi klien oleh `<model-viewer>`; candi berhasil ditempatkan di atas permukaan bangku dengan skala meja (~0.45 m proporsional), dan sesuai dokumentasi, hotspot tidak tampil di dalam mode Quick Look. Belum diuji pada perangkat Android (Scene Viewer / WebXR).

### Verifikasi Otomatis Sebelum Handoff AR (`verify_ar_app.py`)
- Playwright headless Chromium (`159.0.8154.6`, `--use-gl=swiftshader`): **`ALL CHECKS PASSED (10 ok)`** (WebGL canvas aktif, 5 hotspot terinjeksi, panel info + sumber terbuka, toggle EN/ID bekerja, quiz mode memilih target, 0 JS errors).
- `tests.py`: **`ALL CHECKS PASSED (68 ok)`**, termasuk verifikasi GLB (`0.45 m`, `min_y = 0.0`, 1 tekstur, 1 material) dan jarak seluruh 5 hotspot ke permukaan mesh (`0.00400 m <= 0.01 m`).

### Limitasi Teknis
- Model adalah rekonstruksi sederhana 34 balok (bukan replika detail Prambanan).
- Sesi AR membutuhkan HTTPS (GitHub Pages); `file://` memblokir `fetch("assets/hotspots.json")`.
- iOS Quick Look membutuhkan file `.usdz` melalui atribut `ios-src` pada `<model-viewer>`.

### Integrasi Capstone
Aset Candi Prambanan dari Modul 1–4 (`mymodel.obj`: 34 balok, 272 verteks, 408 segitiga, tinggi `1.49` unit; serta tekstur relief `mytex.png`: crop `256×256` dari foto Indonesiagood berlisensi CC BY 4.0) dikonversi melalui `ar_app/make_prambanan_glb.py`. Skrip menormalisasi alas model ke `y = 0`, memusatkan XZ, membalik koordinat V UV (`1 - v`), dan menskalakan geometri ke `TARGET_HEIGHT_M = 0.45 m` (`ar-scale="fixed"`), sekaligus menghitung posisi dan normal 5 hotspot langsung dari geometri yang sama (`offset 0.004 m`). Hasilnya adalah `pusaka_temple.glb` dan `hotspots.json` yang disajikan oleh shell HTML/JS/CSS (`index.html`, `app.js`, `style.css`) dengan toggle dwibahasa EN/ID, Quiz mode, serta daftar sumber pada panel informasi.

---

## A5 — Reproducibility & Etika AI Graphics

### Reproducibility
- Seluruh pipeline dari-nol (`ray_generator.py`, `volume_render.py`, `capture.py`, `fit_nerf_toy.py`, `nerf_bug.py`, `experiment_sigma_init.py`, `make_prambanan_glb.py`) deterministik dan terverifikasi oleh `python tests.py` (`68 ok`) serta `python ar_app/verify_ar_app.py` (`10 ok`).

### Refleksi Etika (Insiden ArtStation Des 2022 & Nefertiti 2016)
- **ArtStation (Desember 2022):** Protes seniman *"No to AI-Generated Images"* (13 Desember 2022) memicu kontroversi penyembunyian gambar protes oleh platform; praktik yang diadopsi adalah penyediaan tag opt-in `"NoAI"` dan pembaruan *Terms of Service*. Sumber: [Kotaku](https://kotaku.com/artstation-ai-art-generated-images-epic-games-protest-1849891085), [PC Gamer](https://www.pcgamer.com/worlds-biggest-art-portfolio-site-embroiled-in-user-protest-against-ai-art/), [80 Level](https://80.lv/articles/artstation-responds-to-the-no-to-ai-generated-images-protest).
- **Nefertiti (2016 & 2019):** Rilis mesh 3D oleh Nora Al-Badri & Jan Nikolai Nelles (Februari 2016) dengan klaim pemindaian diam-diam di Neues Museum yang kemudian diperdebatkan (Maret 2016). Setelah kampanye freedom of information tiga tahun oleh Cosmo Wenman, SPK merilis scan 3D resmi Nefertiti pada November 2019. Berkas itu memuat lisensi CC BY-NC-SA yang terukir di dasarnya. Keabsahan klaim hak cipta atas scan tersebut masih diperdebatkan: Slate (2019) berargumen bahwa tanpa hak cipta atas scan, museum tidak dapat membatasi pemakaian lewat lisensi. Praktik yang diadopsi dalam proyek ini adalah mencatat sumber, lisensi, dan atribusi setiap aset di tabel Provenance README, dengan pemeriksaan otomatis di tests.py yang gagal bila bagian Provenance hilang. Sumber: Hyperallergic ([rilis 2016](https://hyperallergic.com/artists-covertly-scan-bust-of-nefertiti-and-release-the-data-for-free-online/), [rilis resmi 2019](https://hyperallergic.com/530400/official-3d-scans-of-nefertiti-bust-are-released-after-three-year-battle/)), [pernyataan museum, 9 Maret 2016](https://www.preussischer-kulturbesitz.de/en/news-detail/article/2016/03/09/the-nefertiti-hack-is-it-a-hoax.html), [Smithsonian Magazine](https://www.smithsonianmag.com/smart-news/3-d-scans-bust-nefertiti-are-now-available-online-180973628/), dan [Slate](https://slate.com/technology/2019/11/nefertiti-bust-neues-museum-3d-printing.html).
