// Cara pakai:
// 1. Buka URL GitHub Pages (https://vlahadiqa.github.io/pusaka3d-ar-explainer/) di browser desktop/HP dalam mode non-AR (preview 3D).
// 2. Tekan F12 > tab Console, lalu tempel dan jalankan seluruh skrip ini.
// 3. Catat keluaran `facing` dan `jarak ke permukaan terlihat (m)` untuk setiap sudut kamera.

(async () => {
  const mv = document.querySelector('model-viewer');
  const rect = mv.getBoundingClientRect();
  const angles = ['0deg 75deg auto', '180deg 30deg auto', '0deg 10deg auto', '70deg 75deg auto'];
  const dist = (hit, p) => hit ? Math.hypot(hit.position.x - p.x, hit.position.y - p.y, hit.position.z - p.z).toFixed(3) : 'null';
  for (const a of angles) {
    mv.cameraOrbit = a;
    await new Promise(r => setTimeout(r, 1500));
    for (const h of document.querySelectorAll('[slot^="hotspot"]')) {
      const q = mv.queryHotspot(h.slot);
      const hit = mv.positionAndNormalFromPoint(rect.left + q.canvasPosition.x, rect.top + q.canvasPosition.y);
      console.log(a, h.slot.replace('hotspot-', ''), 'facing:', q.facingCamera, '| jarak ke permukaan terlihat (m):', dist(hit, q.position));
    }
  }
})();
