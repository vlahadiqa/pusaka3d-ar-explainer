"""Convert Module 3/4's mymodel.obj + mytex.png into ar_app/assets/pusaka_temple.glb
and compute geometry-anchored bilingual hotspots in ar_app/assets/hotspots.json.

Deterministic (no RNG), pure Python (pygltflib + numpy + Pillow, no Blender).
Scale: TARGET_HEIGHT_M = 0.45 m (tabletop AR scale, ar-scale="fixed"), base at y=0,
centered at X/Z origin.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pygltflib as gltf

HERE = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(HERE, "source_assets")
OUT_DIR = os.path.join(HERE, "assets")

OBJ_PATH = os.path.join(SRC_DIR, "mymodel.obj")
TEX_PATH = os.path.join(SRC_DIR, "mytex.png")
GLB_PATH = os.path.join(OUT_DIR, "pusaka_temple.glb")
HOTSPOTS_PATH = os.path.join(OUT_DIR, "hotspots.json")

TARGET_HEIGHT_M = 0.45
HOTSPOT_SURFACE_OFFSET_M = 0.004


def parse_obj(path: str):
    """Parse Wavefront OBJ (v, vt, vn, f, g/o) into unshared triangle arrays."""
    raw_v, raw_vt, raw_vn = [], [], []
    groups = []
    faces = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split()
            tag = parts[0]
            if tag == "v":
                raw_v.append([float(x) for x in parts[1:4]])
            elif tag == "vt":
                raw_vt.append([float(x) for x in parts[1:3]])
            elif tag == "vn":
                raw_vn.append([float(x) for x in parts[1:4]])
            elif tag in ("g", "o"):
                groups.append(" ".join(parts[1:]))
            elif tag == "f":
                verts = []
                for tok in parts[1:]:
                    idx_parts = tok.split("/")
                    vi = int(idx_parts[0]) - 1
                    vti = int(idx_parts[1]) - 1 if len(idx_parts) > 1 and idx_parts[1] else -1
                    vni = int(idx_parts[2]) - 1 if len(idx_parts) > 2 and idx_parts[2] else -1
                    verts.append((vi, vti, vni))
                for i in range(1, len(verts) - 1):
                    faces.append((verts[0], verts[i], verts[i + 1]))

    raw_v = np.array(raw_v, dtype=np.float32)
    raw_vt = np.array(raw_vt, dtype=np.float32) if raw_vt else np.zeros((1, 2), dtype=np.float32)
    raw_vn = np.array(raw_vn, dtype=np.float32) if raw_vn else None

    positions, uvs, normals = [], [], []
    for tri in faces:
        p0, p1, p2 = [raw_v[v[0]] for v in tri]
        e1, e2 = p1 - p0, p2 - p0
        face_n = np.cross(e1, e2)
        n_len = float(np.linalg.norm(face_n))
        face_n = face_n / n_len if n_len > 1e-12 else np.array([0.0, 1.0, 0.0], dtype=np.float32)

        for vi, vti, vni in tri:
            positions.append(raw_v[vi])
            if vti >= 0:
                u, v = raw_vt[vti]
                # glTF uses top-left (0,0) while OBJ uses bottom-left (0,0)
                uvs.append([u, 1.0 - v])
            else:
                uvs.append([0.0, 0.0])
            if raw_vn is not None and vni >= 0:
                n = raw_vn[vni]
                nl = float(np.linalg.norm(n))
                normals.append(n / nl if nl > 1e-12 else face_n)
            else:
                normals.append(face_n)

    pos_arr = np.array(positions, dtype=np.float32)
    uv_arr = np.array(uvs, dtype=np.float32)
    norm_arr = np.array(normals, dtype=np.float32)
    indices = np.arange(len(pos_arr), dtype=np.uint16)
    return pos_arr, uv_arr, norm_arr, indices, groups


def scale_and_center(positions: np.ndarray, target_height_m: float = TARGET_HEIGHT_M):
    """Scale model so total height == target_height_m, base at y=0, centered at XZ=0."""
    vmin = positions.min(axis=0)
    vmax = positions.max(axis=0)
    raw_height = float(vmax[1] - vmin[1])
    scale_factor = target_height_m / raw_height
    cx = 0.5 * float(vmin[0] + vmax[0])
    cz = 0.5 * float(vmin[2] + vmax[2])
    min_y = float(vmin[1])

    scaled = positions.copy()
    scaled[:, 0] = (scaled[:, 0] - cx) * scale_factor
    scaled[:, 1] = (scaled[:, 1] - min_y) * scale_factor
    scaled[:, 2] = (scaled[:, 2] - cz) * scale_factor
    return scaled, scale_factor, raw_height


def pick_surface_hotspot(
    positions: np.ndarray,
    normals: np.ndarray,
    y_frac_range: tuple[float, float],
    dir_pref: tuple[float, float, float],
    offset: float = HOTSPOT_SURFACE_OFFSET_M,
):
    """Compute a hotspot (position, normal) from actual scaled mesh triangles."""
    tri_pos = positions.reshape(-1, 3, 3)
    tri_norm = normals.reshape(-1, 3, 3).mean(axis=1)
    tri_norm = tri_norm / np.clip(np.linalg.norm(tri_norm, axis=1, keepdims=True), 1e-12, None)
    centroids = tri_pos.mean(axis=1)

    total_h = float(positions[:, 1].max() - positions[:, 1].min())
    y_lo, y_hi = y_frac_range[0] * total_h, y_frac_range[1] * total_h
    pref = np.array(dir_pref, dtype=np.float32)
    pref = pref / np.linalg.norm(pref)

    dots = tri_norm @ pref
    mask = (centroids[:, 1] >= y_lo) & (centroids[:, 1] <= y_hi) & (dots > 0.7)
    idxs = np.where(mask)[0]
    if len(idxs) == 0:
        raise ValueError(f"No triangles found in y_frac={y_frac_range} facing {dir_pref}")

    # Pick the outermost triangle along dir_pref
    scores = centroids[idxs] @ pref
    best_idx = int(idxs[int(np.argmax(scores))])
    c = centroids[best_idx]
    n = tri_norm[best_idx]
    pos = c + offset * n
    return [round(float(v), 5) for v in pos], [round(float(v), 5) for v in n]


def write_glb(
    glb_path: str,
    positions: np.ndarray,
    normals: np.ndarray,
    uvs: np.ndarray,
    indices: np.ndarray,
    tex_path: str,
):
    with open(tex_path, "rb") as f:
        tex_bytes = f.read()

    pos_bytes = positions.astype("<f4").tobytes()
    norm_bytes = normals.astype("<f4").tobytes()
    uv_bytes = uvs.astype("<f4").tobytes()
    idx_bytes = indices.astype("<u2").tobytes()

    def pad4(b: bytes) -> bytes:
        rem = len(b) % 4
        return b + (b"\x00" * (4 - rem) if rem else b"")

    blob = b""
    pos_off = len(blob); blob += pos_bytes
    norm_off = len(blob); blob += norm_bytes
    uv_off = len(blob); blob += uv_bytes
    idx_off = len(blob); blob += pad4(idx_bytes)
    tex_off = len(blob); blob += pad4(tex_bytes)

    doc = gltf.GLTF2()
    doc.asset = gltf.Asset(
        version="2.0",
        generator="Module5 make_prambanan_glb.py (from Module 3/4 mymodel.obj + mytex.png)",
    )
    doc.scenes = [gltf.Scene(nodes=[0])]
    doc.scene = 0

    doc.bufferViews = [
        gltf.BufferView(buffer=0, byteOffset=pos_off, byteLength=len(pos_bytes), target=gltf.ARRAY_BUFFER),
        gltf.BufferView(buffer=0, byteOffset=norm_off, byteLength=len(norm_bytes), target=gltf.ARRAY_BUFFER),
        gltf.BufferView(buffer=0, byteOffset=uv_off, byteLength=len(uv_bytes), target=gltf.ARRAY_BUFFER),
        gltf.BufferView(buffer=0, byteOffset=idx_off, byteLength=len(idx_bytes), target=gltf.ELEMENT_ARRAY_BUFFER),
        gltf.BufferView(buffer=0, byteOffset=tex_off, byteLength=len(tex_bytes)),
    ]

    doc.accessors = [
        gltf.Accessor(
            bufferView=0, componentType=gltf.FLOAT, count=len(positions),
            type=gltf.VEC3, min=positions.min(axis=0).tolist(), max=positions.max(axis=0).tolist(),
        ),
        gltf.Accessor(bufferView=1, componentType=gltf.FLOAT, count=len(normals), type=gltf.VEC3),
        gltf.Accessor(bufferView=2, componentType=gltf.FLOAT, count=len(uvs), type=gltf.VEC2),
        gltf.Accessor(bufferView=3, componentType=gltf.UNSIGNED_SHORT, count=len(indices), type=gltf.SCALAR),
    ]

    doc.images = [gltf.Image(bufferView=4, mimeType="image/png", name="mytex")]
    doc.samplers = [gltf.Sampler(magFilter=gltf.LINEAR, minFilter=gltf.LINEAR_MIPMAP_LINEAR)]
    doc.textures = [gltf.Texture(sampler=0, source=0)]
    doc.materials = [
        gltf.Material(
            name="andesite_relief",
            pbrMetallicRoughness=gltf.PbrMetallicRoughness(
                baseColorTexture=gltf.TextureInfo(index=0),
                metallicFactor=0.05,
                roughnessFactor=0.88,
            ),
        )
    ]

    doc.meshes = [
        gltf.Mesh(
            name="candi_prambanan_blockout",
            primitives=[
                gltf.Primitive(
                    attributes=gltf.Attributes(POSITION=0, NORMAL=1, TEXCOORD_0=2),
                    indices=3,
                    material=0,
                )
            ],
        )
    ]
    doc.nodes = [gltf.Node(mesh=0, name="CandiPrambanan")]
    doc.buffers = [gltf.Buffer(byteLength=len(blob))]
    doc.set_binary_blob(blob)

    os.makedirs(os.path.dirname(glb_path), exist_ok=True)
    doc.save_binary(glb_path)


def build_hotspots(positions: np.ndarray, normals: np.ndarray) -> list[dict]:
    """Compute 5 Prambanan (Candi Siwa) hotspots anchored to mymodel.obj geometry."""
    p_base, n_base = pick_surface_hotspot(positions, normals, (0.00, 0.16), (0.0, 0.0, 1.0))
    p_gallery, n_gallery = pick_surface_hotspot(positions, normals, (0.14, 0.28), (0.0, 1.0, 0.0))
    p_body, n_body = pick_surface_hotspot(positions, normals, (0.25, 0.52), (0.0, 0.0, 1.0))
    p_roof, n_roof = pick_surface_hotspot(positions, normals, (0.55, 0.90), (0.0, 0.0, 1.0))
    p_ratna, n_ratna = pick_surface_hotspot(positions, normals, (0.92, 1.00), (0.0, 1.0, 0.0))

    return [
        {
            "id": "kaki_candi",
            "part": "Stepped base / Kaki candi (y frac 0.00-0.16, +z face)",
            "position": p_base,
            "normal": n_base,
            "name_en": "Base / Kaki Candi (Bhurloka)",
            "name_id": "Kaki Candi (Bhurloka)",
            "text_en": (
                "The stepped stone base of Candi Siwa represents Bhurloka, the earthly realm "
                "of mortals in Hindu cosmology [PERLU VERIFIKASI SUMBER: association of the temple base with Bhurloka]. "
                "At Prambanan, this lower tier forms the broad structural plinth supporting the upper shrine."
            ),
            "text_id": (
                "Kaki candi berundak pada Candi Siwa melambangkan Bhurloka, alam kehidupan "
                "manusia fana dalam kosmologi Hindu [PERLU VERIFIKASI SUMBER: kaitan kaki candi dengan Bhurloka]. "
                "Pada Candi Prambanan, bagian dasar ini menjadi landasan struktural yang menopang seluruh bangunan utama."
            ),
            "source": [
                "UNESCO World Heritage Centre - Prambanan Temple Compounds: https://whc.unesco.org/en/list/642/",
                "Encyclopaedia Britannica - Prambanan: https://www.britannica.com/place/Prambanan",
            ],
        },
        {
            "id": "selasar",
            "part": "Circumambulatory terrace / Selasar (y frac 0.14-0.28, +y face)",
            "position": p_gallery,
            "normal": n_gallery,
            "name_en": "Gallery & Balustrade (Selasar)",
            "name_id": "Selasar & Langkan",
            "text_en": (
                "Surrounding the temple body is an elevated walkway (selasar) enclosed by a "
                "balustrade. At Prambanan, the inner wall of this gallery carries carved "
                "bas-reliefs narrating the Ramayana epic."
            ),
            "text_id": (
                "Mengelilingi tubuh candi terdapat selasar berpagar langkan tempat pengunjung "
                "berjalan mengelilingi candi. Di Prambanan, dinding langkan "
                "memuat pahatan relief kisah epik Ramayana."
            ),
            "source": [
                "Encyclopaedia Britannica - Prambanan: https://www.britannica.com/place/Prambanan",
                "UNESCO World Heritage Centre - Prambanan Temple Compounds: https://whc.unesco.org/en/list/642/",
                "World History Encyclopedia - Prambanan: https://www.worldhistory.org/Prambanan/",
            ],
        },
        {
            "id": "tubuh_pintu",
            "part": "Temple body & entrance niche (y frac 0.25-0.52, +z face)",
            "position": p_body,
            "normal": n_body,
            "name_en": "Temple Body & Sanctum (Bhuvarloka)",
            "name_id": "Tubuh Candi & Bilik Utama (Bhuvarloka)",
            "text_en": (
                "The cubic body represents Bhuvarloka, the middle realm [PERLU VERIFIKASI SUMBER: association with Bhuvarloka]. "
                "Built in the 9th to 10th century (sources vary), Candi Siwa's central chamber (garbhagriha) "
                "houses the main Shiva statue, alongside chambers for Durga (often linked to the Lara Jonggrang legend), "
                "Agastya (labeled Batara Guru in some sources), and Ganesha. "
                "[PERLU VERIFIKASI SUMBER: exact chamber orientations]"
            ),
            "text_id": (
                "Tubuh candi melambangkan Bhuvarloka, alam pertengahan [PERLU VERIFIKASI SUMBER: kaitan dengan Bhuvarloka]. "
                "Dibangun pada abad ke-9 hingga ke-10 (sumber berbeda), bilik utama (garbhagriha) Candi Siwa "
                "menyimpan arca Siwa, disertai bilik untuk Durga (yang sering dikaitkan dengan legenda Lara Jonggrang), "
                "Agastya (disebut Batara Guru di beberapa sumber), dan Ganesha. "
                "[PERLU VERIFIKASI SUMBER: orientasi pasti tiap bilik]"
            ),
            "source": [
                "Encyclopaedia Britannica - Prambanan: https://www.britannica.com/place/Prambanan",
                "UNESCO World Heritage Centre - Prambanan Temple Compounds: https://whc.unesco.org/en/list/642/",
                "Lonely Planet - Prambanan Temple Compounds: https://www.lonelyplanet.com/pois/1189508",
            ],
        },
        {
            "id": "atap",
            "part": "Tiered receding roof (y frac 0.55-0.90, +z face)",
            "position": p_roof,
            "normal": n_roof,
            "name_en": "Tiered Roof (Svarloka)",
            "name_id": "Atap Bertingkat (Svarloka)",
            "text_en": (
                "Candi Siwa rises to 47 meters in height, crowned by a receding multi-tiered roof. "
                "Its stepped levels are often interpreted as representing Svarloka, the celestial realm of the "
                "Hindu gods, and Mount Meru [PERLU VERIFIKASI SUMBER: association of the roof with Svarloka and Mount Meru]."
            ),
            "text_id": (
                "Candi Siwa menjulang setinggi 47 meter dengan atap bertingkat yang mengecil ke atas. "
                "Tingkatan atapnya kerap dimaknai melambangkan Svarloka, alam para dewa dalam kosmologi Hindu, "
                "serta Gunung Meru [PERLU VERIFIKASI SUMBER: kaitan atap dengan Svarloka dan Gunung Meru]."
            ),
            "source": [
                "UNESCO World Heritage Centre - Prambanan Temple Compounds: https://whc.unesco.org/en/list/642/",
                "Lonely Planet - Prambanan Temple Compounds: https://www.lonelyplanet.com/pois/1189508",
                "World History Encyclopedia - Prambanan: https://www.worldhistory.org/Prambanan/",
            ],
        },
        {
            "id": "ratna",
            "part": "Crowning pinnacle / Kemuncak ratna (y frac 0.92-1.00, +y face)",
            "position": p_ratna,
            "normal": n_ratna,
            "name_en": "Ratna Pinnacle (Kemuncak)",
            "name_id": "Kemuncak Ratna (Puncak Candi)",
            "text_en": (
                "Unlike Buddhist temples such as Borobudur that are crowned with stupas, Hindu "
                "shrines at Prambanan are topped by a ratna (Sanskrit for 'jewel') finial, "
                "representing the sacred summit of Mount Meru "
                "[PERLU VERIFIKASI SUMBER: ratna finial terminology/symbolism and comparison with Borobudur stupas]."
            ),
            "text_id": (
                "Berbeda dengan candi Buddha seperti Borobudur yang berpuncak stupa, candi "
                "Hindu di Prambanan dimahkotai kemuncak berbentuk ratna (bermakna 'permata'), "
                "melambangkan puncak suci Gunung Meru "
                "[PERLU VERIFIKASI SUMBER: istilah/simbolisme kemuncak ratna dan perbandingan dengan stupa Borobudur]."
            ),
            "source": [
                "UNESCO World Heritage Centre - Prambanan Temple Compounds: https://whc.unesco.org/en/list/642/",
            ],
        },
    ]


def main():
    pos, uv, norm, idx, groups = parse_obj(OBJ_PATH)
    scaled_pos, scale_factor, raw_height = scale_and_center(pos, TARGET_HEIGHT_M)

    write_glb(GLB_PATH, scaled_pos, norm, uv, idx, TEX_PATH)
    hotspots = build_hotspots(scaled_pos, norm)

    payload = {
        "model": "pusaka_temple.glb",
        "subject": "Candi Prambanan (Candi Siwa) -- simplified 34-block reconstruction from Module 3/4",
        "scale": {
            "target_height_m": TARGET_HEIGHT_M,
            "raw_height_units": round(raw_height, 6),
            "scale_factor": round(scale_factor, 6),
        },
        "hotspots": hotspots,
    }
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(HOTSPOTS_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print(f"OBJ groups: {groups if groups else 'NONE (single unnamed mesh)'}")
    print(f"raw_height={raw_height:.4f}, scale_factor={scale_factor:.6f}, target_height_m={TARGET_HEIGHT_M}")
    print(f"wrote {GLB_PATH} ({os.path.getsize(GLB_PATH) / 1024:.1f} KB)")
    print(f"wrote {HOTSPOTS_PATH} ({len(hotspots)} hotspots)")


if __name__ == "__main__":
    main()
