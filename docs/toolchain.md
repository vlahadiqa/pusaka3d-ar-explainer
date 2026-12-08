# Toolchain & Verification Environment

| Komponen | Versi / Nilai Terukur |
|---|---|
| OS | Windows 11 Home Single Language (build 26200) |
| Python | 3.12.6 |
| NumPy | 2.4.3 |
| pygltflib | 1.16.5 |
| matplotlib | 3.10.9 |
| Pillow | 12.1.1 |
| Playwright | 1.65.3 |
| Browser verify otomatis | Chromium 159.0.8154.6 (Playwright headless shell, `--use-gl=swiftshader`) |
| Tanggal verifikasi | 2026-12-08 |
| Browser HP + perangkat | Apple iPhone XR, iOS 18.7.12, Safari (diuji 8 Desember 2026 pukul 20.04-20.05 WIB pada https://vlahadiqa.github.io/pusaka3d-ar-explainer/). Tampilan 3D, tekstur batu, 5 hotspot dwibahasa, panel info + sumber terbaru, dan tombol AR berfungsi. |
| Mode AR yang terbuka (Scene Viewer / WebXR) | iOS AR Quick Look via konversi GLB->USDZ otomatis di sisi klien oleh `<model-viewer>` (mengetuk 'View in your space (AR)'). Candi berhasil ditempatkan di atas permukaan bangku dengan skala meja (~0.45 m proporsional), dan sesuai dokumentasi, hotspot tidak tampil di dalam mode Quick Look. Belum diuji pada perangkat Android (Scene Viewer / WebXR). |

## Verifikasi Atribusi Tekstur

Diverifikasi sendiri oleh mahasiswa pada 8 Desember 2026 langsung di halaman Wikimedia Commons (File:Candi_Prambanan_-_Kompleks_Candi_Prambanan_23.jpg): judul file, penulis (Indonesiagood, Own work), foto relief batu, dan lisensi Creative Commons Attribution 4.0 International (CC BY 4.0) cocok dengan README dan footer aplikasi.
