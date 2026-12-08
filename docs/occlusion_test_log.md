# Log Mentah Uji Oklusi Hotspot

- **Tanggal Uji:** 8 Desember 2026
- **URL:** `https://vlahadiqa.github.io/pusaka3d-ar-explainer/`
- **Parameter Kamera:** `radius = 1.9584698913946055 m`, `target.z = 0`
- **Estimasi Teori Ambang `kaki_candi` (`hz = 0.30601 m`, `phi = 75deg`):** `80.69085005658366 deg`

Catatan: log di bawah disalin dari console browser. Isinya tidak diubah; hanya dipisah menjadi tiga bagian dan baris yang menyatu diberi baris baru.

## 1. Status `facingCamera` per Sudut Utama
```text
180deg 30deg auto {"kaki_candi":false,"selasar":true,"tubuh_pintu":false,"atap":false,"ratna":true}
90deg 75deg auto {"kaki_candi":false,"selasar":true,"tubuh_pintu":false,"atap":false,"ratna":true}
60deg 75deg auto {"kaki_candi":true,"selasar":true,"tubuh_pintu":true,"atap":true,"ratna":true}
0deg 10deg auto {"kaki_candi":true,"selasar":true,"tubuh_pintu":true,"atap":true,"ratna":true}
```

## 2. Sweep Ambang `kaki_candi` (azimuth, elevasi `75deg`)
```text
70 true
80 true
80.5 true
80.6 true
80.8 true
81 true
82 false
83 false
84 false
85 false
89 false
90 false
91 false
95 false
```

## 3. Raycast (dengan dan tanpa offset)

Keterangan: kolom **tanpa offset diabaikan (artefak, lihat kalibrasi)**. Hanya kolom **dengan offset** yang dipakai dalam analisis. Kalibrasi: pada `0deg 75deg`, jarak `kaki_candi`, `tubuh_pintu`, dan `atap` dengan offset adalah `0.004 m`, sesuai offset yang dipasang skrip generator.

```text
0deg 75deg auto kaki_candi facing: true | tanpa offset: 0.213 | dengan offset: 0.004
0deg 75deg auto selasar facing: true | tanpa offset: 0.206 | dengan offset: 0.073
0deg 75deg auto tubuh_pintu facing: true | tanpa offset: 0.182 | dengan offset: 0.004
0deg 75deg auto atap facing: true | tanpa offset: null | dengan offset: 0.004
0deg 75deg auto ratna facing: true | tanpa offset: null | dengan offset: null
180deg 30deg auto kaki_candi facing: false | tanpa offset: null | dengan offset: 0.405
180deg 30deg auto selasar facing: true | tanpa offset: null | dengan offset: 0.270
180deg 30deg auto tubuh_pintu facing: false | tanpa offset: null | dengan offset: 0.249
180deg 30deg auto atap facing: false | tanpa offset: null | dengan offset: null
180deg 30deg auto ratna facing: true | tanpa offset: null | dengan offset: 0.005
0deg 10deg auto kaki_candi facing: true | tanpa offset: 0.207 | dengan offset: null
0deg 10deg auto selasar facing: true | tanpa offset: 0.289 | dengan offset: 0.189
0deg 10deg auto tubuh_pintu facing: true | tanpa offset: 0.240 | dengan offset: 0.053
0deg 10deg auto atap facing: true | tanpa offset: 0.198 | dengan offset: 0.103
0deg 10deg auto ratna facing: true | tanpa offset: null | dengan offset: 0.004
70deg 75deg auto kaki_candi facing: true | tanpa offset: null | dengan offset: null
70deg 75deg auto selasar facing: true | tanpa offset: 0.205 | dengan offset: 0.078
70deg 75deg auto tubuh_pintu facing: true | tanpa offset: null | dengan offset: 0.015
70deg 75deg auto atap facing: true | tanpa offset: null | dengan offset: 0.016
70deg 75deg auto ratna facing: true | tanpa offset: null | dengan offset: null
```

Catatan: nilai raycast pada baris `facing: false` (mis. `0.405` dan `0.249` di `180deg 30deg`) tidak dipakai dalam analisis karena hotspotnya sudah tersembunyi.
