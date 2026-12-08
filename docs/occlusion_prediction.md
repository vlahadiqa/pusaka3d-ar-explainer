# Prediksi, Pengukuran, dan Rekonsiliasi Oklusi Hotspot

## 1. Prediksi Awal (Sebelum Memutar Model)
- **Tanggal & Jam:** 8 Desember 2026, 16:37 WIB
- **URL Uji:** `https://vlahadiqa.github.io/pusaka3d-ar-explainer/`
- **Catatan Kejujuran:** Tampilan depan default sudah sempat terlihat saat pengecekan deploy. Prediksi di bawah ditulis sebelum kamera diputar ke sudut belakang, samping, dan atas.

### Sudut Kamera yang Diprediksi Bermasalah
- Sudut belakang agak ke atas (sisi `-z`, elevasi kamera tinggi).
- Sudut samping ekstrem (sekitar `80°–90°` dari depan, sisi `+x` atau `-x`).

### Prediksi 1 (Utama) — Hotspot Paling Bawah di Tepi Alas
- **Dugaan masalah:** Tetap muncul seolah menembus badan candi saat dilihat dari belakang agak ke atas, serta tampak sedikit melayang/lepas dari tepi balok saat dilihat dari sudut samping.
- **Alasan teknis:** `<model-viewer>` memakai *normal-based culling* (memeriksa dot product antara vektor normal hotspot dan arah kamera) tanpa melakukan *raycast* terhadap mesh candi. Jika normal hotspot alas mengarah ke atas (`+y`) atau miring ke atas, dot product tetap positif meski garis pandang dari belakang terhalang badan candi. Selain itu, offset kecil keluar permukaan di tepi alas berisiko tampak menggantung dari samping.

### Prediksi 2 — Tiga Hotspot Berdekatan di Badan Candi (termasuk `tubuh_pintu`)
- **Dugaan masalah:** Saling menumpuk secara visual saat dilihat dari sudut serong samping, lalu memudar mendekati sudut `90°`. Jika ada balok bertingkat yang menonjol di sekitarnya, hotspot di ceruk tetap menyala sebelum normalnya benar-benar membelakangi kamera.
- **Alasan teknis:** Jarak vertikal ketiganya cukup rapat sehingga proyeksi layarnya menyempit saat kamera miring. Karena normalnya menghadap dinding depan (`+z`), dot product turun ke nol di sudut samping, sementara tonjolan balok candi tidak ikut meng-cull hotspot.

---

## 2. Revisi Sebelum Pengukuran (Setelah Mengecek `hotspots.json`)
- **Tanggal & Jam:** 8 Desember 2026, sekitar 16:4x WIB
- **Temuan Data:** Pemeriksaan `ar_app/assets/hotspots.json` menunjukkan dua kelompok arah normal:
  - Normal `+z` `(0, 0, 1)`: `kaki_candi`, `tubuh_pintu`, `atap`
  - Normal `+y` `(0, 1, 0)`: `selasar`, `ratna`
- **Revisi:** Karena `kaki_candi` bernormal `+z` (bukan `+y`), hotspot ini seharusnya memudar (`facing: false`) saat kamera berada di belakang. Berdasarkan diskusi analisis dengan asisten AI sebelum pengukuran sudut dijalankan, kandidat paling berisiko tampak menembus badan dari belakang-atas bergeser ke `selasar` yang bernormal `+y`.

---

## 3. Ringkasan Hasil Pengukuran Terkalibrasi
- **Metode:** Pembacaan `mv.queryHotspot(slot).facingCamera` dan jarak raycast `mv.positionAndNormalFromPoint(rect.left + x, rect.top + y)` pada radius kamera `r = 1,958 m`, target `z = 0`.
- **Kalibrasi Offset:** Pada sudut depan `0deg 75deg`, jarak terukur untuk `kaki_candi`, `tubuh_pintu`, dan `atap` adalah `0,004 m` (cocok dengan offset `4 mm` dari mesh pada skrip generator). Pengukuran tanpa offset viewport dibuang karena meleset akibat tinggi header halaman.
- **Definisi Ambang:** Jarak raycast ke permukaan terlihat `> 0,05 m` dikategorikan sebagai terhalang permukaan lain (perkiraan sendiri untuk model setinggi `0,45 m`, bukan standar resmi); rentang `0,010–0,030 m` dicatat sebagai meragukan/efek tepi; nilai `null` berarti sinar tidak mengenai mesh.

| Sudut (`orbit`) | `kaki_candi` (`+z`) | `selasar` (`+y`) | `tubuh_pintu` (`+z`) | `atap` (`+z`) | `ratna` (`+y`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `0deg 75deg` (depan) | menempel (`0,004 m`) | terhalang (`0,073 m`) | menempel (`0,004 m`) | menempel (`0,004 m`) | tidak terukur (`null`) |
| `180deg 30deg` (belakang-atas) | tersembunyi (`false`) | terhalang (`0,270 m`) | tersembunyi (`false`) | tersembunyi (`false`) | menempel (`0,005 m`) |
| `0deg 10deg` (depan-atas) | tidak terukur (`null`) | terhalang (`0,189 m`) | tipis di atas ambang (`0,053 m`) | terhalang (`0,103 m`) | menempel (`0,004 m`) |
| `70deg 75deg` (samping) | tidak terukur (`null`) | terhalang (`0,078 m`) | meragukan (`0,015 m`) | meragukan (`0,016 m`) | tidak terukur (`null`) |

- **Ambang Pemudaran `kaki_candi` (`z = 0,306 m`, `phi = 75deg`):** `facingCamera` bernilai `true` pada `80°–81°` dan berubah menjadi `false` pada `82°–84°`.

---

## 4. Rekonsiliasi

### (a) Apa yang Benar
- Pola status `facingCamera` di seluruh sudut uji konsisten dengan *normal-based culling*, sesuai dokumentasi `<model-viewer>`.
- Pada sudut depan-atas (`0deg 10deg`), hotspot tetap berstatus `facing: true` meskipun terhalang undakan atap di atasnya. Dengan batas terhalang `> 0,05 m`, bukti paling jelas terlihat pada `atap` (`0,103 m`) dan `selasar` (`0,189 m`), sedangkan `tubuh_pintu` (`0,053 m`) berada tipis di atas batas tersebut. Ini mendukung dugaan bahwa tonjolan balok bertingkat tidak ikut meng-cull hotspot.
- Bagian pertama dari Prediksi 2 terbukti sebagian. Untuk `kaki_candi`, ambang pemudaran terukur tepat di antara `81°` dan `82°`. Untuk `tubuh_pintu` dan `atap`, yang terukur hanya `true` pada `60°` dan `false` pada `90°`, sehingga ambang tepatnya belum diketahui.

### (b) Apa yang Meleset dan Kenapa
- Prediksi 1 bahwa `kaki_candi` akan tampak menembus badan dari belakang-atas meleset. Pada `180deg 30deg`, `kaki_candi` berstatus `facing: false` sehingga tersembunyi dengan benar. Penyebabnya adalah kekeliruan asumsi awal bahwa normal `kaki_candi` mengarah ke `+y`, padahal di `hotspots.json` normalnya adalah `+z`.
- Masalah tembus badan paling parah justru terjadi pada `selasar` (`+y`), yang baru teridentifikasi setelah mengecek `hotspots.json`. Pada `180deg 30deg`, `selasar` tetap `facing: true` dengan jarak permukaan penghalang `0,270 m` (~60% dari tinggi model `0,45 m`).
- Perkiraan bahwa pemudaran terjadi tepat di `90°` terlalu kasar. Pergeseran ambang `kaki_candi` ke `81°–82°` konsisten dengan perhitungan geometris posisi titik di tepi depan alas (`z = 0,306 m`, perkiraan teori `80,69°` pada radius `1,958 m`), sementara selisih kecil `< 1,5°` antara hasil ukur dan perkiraan teori belum terjelaskan.
- Dua dugaan visual lain belum terkonfirmasi secara objektif: kesan `kaki_candi` melayang dari samping menghasilkan `null` pada raycast (`70deg 75deg`), dan dugaan tiga hotspot badan saling menumpuk secara visual dari sudut serong samping belum diuji dalam pengukuran ini.

### (c) Artinya bagi Desain Hotspot
- Normal vertikal murni (`+y`) hanya aman untuk puncak tertinggi yang tidak dikelilingi struktur lain, seperti `ratna` (`0,004–0,005 m`). Jika dipasang pada permukaan horizontal di bagian bawah struktur bertingkat seperti `selasar`, hotspot tidak pernah ter-cull dari sudut kamera atas mana pun.
- Memiringkan normal `selasar` ke depan hanya merupakan hipotesis perbaikan parsial (**hasil perhitungan dot product, belum diukur**): kemiringan `45°` seperti `(0, 0.7, 0.7)` menghasilkan dot product positif (`~ +0,26`) di `180deg 30deg` sehingga diperkirakan tetap menyala; agar memudar di sudut tersebut diperlukan rasio `z/y > 1,73` (misalnya `(0, 0.4, 0.92)`), dan itu pun tidak mengatasi oklusi dari arah depan (`0deg 75deg`, `0,073 m`).
- **Hipotesis, belum diuji:** memindahkan titik `selasar` ke tepi luar undakan yang lebih terbuka, atau menambahkan pengecekan oklusi berbasis raycast di `app.js` menggunakan `positionAndNormalFromPoint`, mungkin lebih andal daripada hanya mengandalkan normal.
- Posisi hotspot relatif terhadap pusat model turut menggeser sudut ambang culling (titik di tepi luar seperti `z = 0,306 m` memudar lebih awal dibanding titik di dekat pusat), sehingga jarak kamera dan letak koordinat perlu diperhitungkan.

---

## 5. Batasan Pengukuran
- Pengujian raycast mengukur keberadaan permukaan lain di depan proyeksi hotspot, bukan persepsi visual langsung (nilai `0,015–0,016 m` di `70deg 75deg` dapat dipengaruhi sudut tepi).
- Nilai raycast untuk hotspot yang berstatus `facing: false` (misalnya `0,405 m` dan `0,249 m` di `180deg 30deg`) tidak dipakai dalam analisis, karena hotspot tersebut sudah tersembunyi.
- Pengukuran hanya dilakukan pada satu perangkat desktop, satu versi `<model-viewer>`, dan satu radius kamera (`1,958 m`), serta memiliki beberapa sel `null` (tidak terukur).
- Sebagaimana tercatat dalam dokumentasi `<model-viewer>`, hotspot hanya tampil pada mode pratinjau 3D dan WebXR *in-page*, dan tidak diteruskan ke Android Scene Viewer maupun iOS Quick Look.
