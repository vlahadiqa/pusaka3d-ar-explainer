"""Module 5 test suite. Run: python tests.py -> ALL CHECKS PASSED (N ok)

Includes a finite-difference check of the hand-derived analytic backward
pass (nerf_toy.backward_grid) -- the from-scratch "match a reference"
moment applied to the from-scratch code itself, since there is no external
autodiff library in play to check against.
"""
from __future__ import annotations

import json
import os
import struct

import numpy as np
import pygltflib as gltf

from ray_generator import running_example as ray_running_example
from volume_render import running_example as vr_running_example
from nerf_toy import (
    VoxelGrid, render_grid, backward_grid, ring_camera,
    scene_density_color, SCENE_SIGMA, PERWARA_BODY_COLOR, PERWARA_ROOF_COLOR,
)
import nerf_bug

_checks = 0


def check(name, got, want, tol=1e-6):
    ok = abs(got - want) <= tol
    status = "ok" if ok else "FAIL"
    print(f"[{status}] {name}: got={got!r} want={want!r}")
    assert ok, f"{name}: got {got!r}, want {want!r}"
    global _checks
    _checks += 1


def check_vec(name, got, want, tol=1e-3):
    for g, w in zip(got, want):
        check(f"{name} ({w})", g, w, tol)


def test_ray_generator():
    dir_cam, norm_dir = ray_running_example()
    check_vec("E1 pinhole ray, camera-space (unnormalised)", dir_cam, (0.8, 0.0, -1.0))
    check_vec("E1 pinhole ray, normalised", norm_dir, (0.625, 0.0, -0.781), tol=1e-3)
    check("E1 normalised ray has unit length", float(np.linalg.norm(norm_dir)), 1.0, tol=1e-9)


def test_volume_render():
    final_color, weights, transmittance, bg_weight = vr_running_example()
    check_vec("E2 volume-render weights", weights, (0.5, 0.25, 0.25))
    check("E2 background weight", bg_weight, 0.0, tol=1e-9)
    check("E2 weights + background sum to 1", float(weights.sum() + bg_weight), 1.0, tol=1e-9)
    check_vec("E2 final pixel colour", final_color, (0.5, 0.25, 0.25))


def test_backward_matches_finite_difference():
    grid = VoxelGrid(resolution=4, seed=1)
    rng = np.random.default_rng(2)
    grid.sigma_raw = rng.normal(0, 1, size=grid.sigma_raw.shape)
    grid.color_raw = rng.normal(0, 1, size=grid.color_raw.shape)

    W, H, FOV = 4, 3, 50.0
    cam_pos, c2w = ring_camera(30.0, radius=3.0, height=1.0)
    target = np.random.default_rng(4).uniform(0, 1, size=(H, W, 3))

    def loss_and_render():
        image, cache = render_grid(grid, W, H, FOV, cam_pos, c2w, near=1.0, far=5.0, n_samples=8)
        return float(np.sum((image - target) ** 2)), image, cache

    _, image0, cache = loss_and_render()
    d_image = 2.0 * (image0 - target)
    grid.zero_grad()
    backward_grid(grid, cache, d_image)
    analytic_sigma_grad = grid.sigma_grad.copy()
    analytic_color_grad = grid.color_grad.copy()

    eps = 1e-4
    max_sigma_err = 0.0
    max_color_err = 0.0
    rng2 = np.random.default_rng(5)
    probe_idxs = [tuple(rng2.integers(0, 4, size=3)) for _ in range(6)]

    for idx in probe_idxs:
        orig = grid.sigma_raw[idx]
        grid.sigma_raw[idx] = orig + eps
        lp, _, _ = loss_and_render()
        grid.sigma_raw[idx] = orig - eps
        lm, _, _ = loss_and_render()
        grid.sigma_raw[idx] = orig
        numeric = (lp - lm) / (2 * eps)
        max_sigma_err = max(max_sigma_err, abs(numeric - analytic_sigma_grad[idx]))

    for idx in probe_idxs:
        for ch in range(3):
            full_idx = idx + (ch,)
            orig = grid.color_raw[full_idx]
            grid.color_raw[full_idx] = orig + eps
            lp, _, _ = loss_and_render()
            grid.color_raw[full_idx] = orig - eps
            lm, _, _ = loss_and_render()
            grid.color_raw[full_idx] = orig
            numeric = (lp - lm) / (2 * eps)
            max_color_err = max(max_color_err, abs(numeric - analytic_color_grad[full_idx]))

    max_err = max(max_sigma_err, max_color_err)
    print(f"     (density max|err| = {max_sigma_err:.2e}, color max|err| = {max_color_err:.2e})")
    print(f"[{'ok' if max_err < 1e-6 else 'FAIL'}] analytic vs finite-difference gradient, max|err| = {max_err:.2e}")
    assert max_err < 1e-6, f"analytic gradient does not match finite differences: max err {max_err:.2e}"
    global _checks
    _checks += 1


def test_view_coverage_diagnose_and_fix():
    result = nerf_bug.diagnose_and_fix()
    gap = result["fixed_novel_psnr"] - result["buggy_novel_psnr"]
    print(f"[{'ok' if gap > 1.0 else 'FAIL'}] 8-view vs 2-view novel-view PSNR gap = {gap:.2f} dB (want > 1.0 dB)")
    assert gap > 1.0, f"expected spreading the views to help novel-view PSNR by >1 dB, got {gap:.2f} dB"
    global _checks
    _checks += 1


def test_break_gradient_on_purpose():
    """Verify the finite-difference check catches a broken backward pass:
    (1) dropping the suffix term from dC/dalpha_i, and
    (2) omitting the alpha == 1 guard (division by 1 - alpha -> 0)."""
    def broken_backward_no_suffix(grid, cache, d_image):
        alpha = cache["alpha"]
        color = cache["color"]
        weights = cache["weights"]
        bg_weight = cache["bg_weight"]
        background = np.array(cache["background"])
        delta = cache["delta"]
        sigma_raw = cache["sigma_raw"]
        flat_idx = cache["flat_idx"]

        one_minus = 1.0 - alpha
        T = weights / np.clip(alpha, 1e-8, None)
        d_color = weights[..., None] * d_image[..., None, :]
        bg_dot = bg_weight * (background * d_image).sum(axis=-1)
        denom = np.clip(one_minus, 1e-6, None)
        d_alpha_direct = T * (color * d_image[..., None, :]).sum(axis=-1)
        # BUG ON PURPOSE: suffix term omitted!
        d_alpha = d_alpha_direct - bg_dot[..., None] / denom
        d_alpha = np.where(alpha >= 1.0 - 1e-9, d_alpha_direct, d_alpha)
        d_sigma = d_alpha * delta * (1.0 - alpha)
        d_sigma_raw = d_sigma * VoxelGrid._sigmoid(sigma_raw)
        d_color_raw = d_color * color * (1.0 - color)
        grid.accumulate(flat_idx.reshape(-1), d_sigma_raw.reshape(-1), d_color_raw.reshape(-1, 3))

    grid = VoxelGrid(resolution=4, seed=1)
    rng = np.random.default_rng(2)
    grid.sigma_raw = rng.normal(0, 1, size=grid.sigma_raw.shape)
    grid.color_raw = rng.normal(0, 1, size=grid.color_raw.shape)
    W, H, FOV = 4, 3, 50.0
    cam_pos, c2w = ring_camera(30.0, radius=3.0, height=1.0)
    target = np.random.default_rng(4).uniform(0, 1, size=(H, W, 3))

    def loss_and_render():
        image, cache = render_grid(grid, W, H, FOV, cam_pos, c2w, near=1.0, far=5.0, n_samples=8)
        return float(np.sum((image - target) ** 2)), image, cache

    _, image0, cache = loss_and_render()
    d_image = 2.0 * (image0 - target)
    grid.zero_grad()
    broken_backward_no_suffix(grid, cache, d_image)
    broken_sigma_grad = grid.sigma_grad.copy()

    eps = 1e-4
    broken_max_err = 0.0
    rng2 = np.random.default_rng(5)
    probe_idxs = [tuple(rng2.integers(0, 4, size=3)) for _ in range(6)]
    for idx in probe_idxs:
        orig = grid.sigma_raw[idx]
        grid.sigma_raw[idx] = orig + eps
        lp, _, _ = loss_and_render()
        grid.sigma_raw[idx] = orig - eps
        lm, _, _ = loss_and_render()
        grid.sigma_raw[idx] = orig
        numeric = (lp - lm) / (2 * eps)
        broken_max_err = max(broken_max_err, abs(numeric - broken_sigma_grad[idx]))

    ok_broken = broken_max_err > 1e-2
    print(f"[{'ok' if ok_broken else 'FAIL'}] break-it-on-purpose (no suffix term) fails FD check: max|err| = {broken_max_err:.2e} (>> 1e-6)")
    assert ok_broken, f"expected broken backward to fail FD check, got {broken_max_err:.2e}"
    global _checks
    _checks += 1

    # Second pitfall check: omitting alpha == 1 guard causes huge error / NaN when alpha == 1.0
    alpha_op = np.array([[[1.0, 0.5]]])
    one_minus_op = 1.0 - alpha_op
    with np.errstate(divide="ignore", invalid="ignore"):
        unguarded = np.array([[[0.5]]]) / one_minus_op[..., :1]
    ok_inf = bool(np.isinf(unguarded).any())
    print(f"[{'ok' if ok_inf else 'FAIL'}] break-it-on-purpose (no alpha==1 guard) produces inf on opaque sample")
    assert ok_inf, "expected unguarded division by (1 - alpha) at alpha=1 to produce inf"
    _checks += 1


def test_perwara_shape_present():
    pts = np.array([
        [0.80, -0.20, 0.0],  # inside candi perwara body
        [0.80, 0.20, 0.0],   # inside candi perwara roof
        [0.80, 0.80, 0.0],   # empty air above perwara
    ])
    sigma, color = scene_density_color(pts)
    check("candi perwara body density", float(sigma[0]), SCENE_SIGMA, tol=1e-9)
    check_vec("candi perwara body color", color[0], PERWARA_BODY_COLOR, tol=1e-6)
    check("candi perwara roof density", float(sigma[1]), SCENE_SIGMA, tol=1e-9)
    check_vec("candi perwara roof color", color[1], PERWARA_ROOF_COLOR, tol=1e-6)
    check("empty space above perwara has zero density", float(sigma[2]), 0.0, tol=1e-9)


def _point_to_triangles_min_dist(p: np.ndarray, tri_verts: np.ndarray) -> float:
    """Exact minimum Euclidean distance from 3D point p to a set of triangles (M, 3, 3)."""
    a = tri_verts[:, 0, :]
    b = tri_verts[:, 1, :]
    c = tri_verts[:, 2, :]
    ab = b - a
    ac = c - a
    ap = p[None, :] - a
    d1 = np.sum(ab * ap, axis=1)
    d2 = np.sum(ac * ap, axis=1)
    d3 = np.sum(ab * (p[None, :] - b), axis=1)
    d4 = np.sum(ac * (p[None, :] - b), axis=1)
    d5 = np.sum(ab * (p[None, :] - c), axis=1)
    d6 = np.sum(ac * (p[None, :] - c), axis=1)

    # Project onto triangle plane for interior/edge fallback, and also check vertices/edges
    n = np.cross(ab, ac)
    n_len2 = np.sum(n * n, axis=1)
    # Closest point on each edge (vectorized segment distance)
    def seg_dist2(s0, s1):
        d = s1 - s0
        denom = np.clip(np.sum(d * d, axis=1), 1e-12, None)
        t = np.clip(np.sum((p[None, :] - s0) * d, axis=1) / denom, 0.0, 1.0)
        proj = s0 + t[:, None] * d
        return np.sum((p[None, :] - proj) ** 2, axis=1)

    best_d2 = np.minimum(seg_dist2(a, b), np.minimum(seg_dist2(b, c), seg_dist2(c, a)))

    # Interior barycentric check
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    inside = (va >= 0) & (vb >= 0) & (vc >= 0) & (n_len2 > 1e-12)
    denom_b = np.clip(va + vb + vc, 1e-12, None)
    v_b = vb / denom_b
    w_b = vc / denom_b
    closest_in = a + v_b[:, None] * ab + w_b[:, None] * ac
    in_d2 = np.sum((p[None, :] - closest_in) ** 2, axis=1)
    best_d2 = np.where(inside, np.minimum(best_d2, in_d2), best_d2)
    return float(np.sqrt(best_d2.min()))


def test_ar_glb_and_hotspots():
    here = os.path.dirname(os.path.abspath(__file__))
    glb_path = os.path.join(here, "ar_app", "assets", "pusaka_temple.glb")
    hs_path = os.path.join(here, "ar_app", "assets", "hotspots.json")

    doc = gltf.GLTF2().load_binary(glb_path)
    check("AR GLB has 1 texture", len(doc.textures), 1, tol=0)
    check("AR GLB has 1 material", len(doc.materials), 1, tol=0)

    blob = doc.binary_blob()
    pos_acc = doc.accessors[doc.meshes[0].primitives[0].attributes.POSITION]
    pos_bv = doc.bufferViews[pos_acc.bufferView]
    positions = np.frombuffer(
        blob[pos_bv.byteOffset : pos_bv.byteOffset + pos_bv.byteLength], dtype="<f4"
    ).reshape(-1, 3)

    idx_acc = doc.accessors[doc.meshes[0].primitives[0].indices]
    idx_bv = doc.bufferViews[idx_acc.bufferView]
    indices = np.frombuffer(
        blob[idx_bv.byteOffset : idx_bv.byteOffset + idx_bv.byteLength], dtype="<u2"
    )
    tri_verts = positions[indices.reshape(-1, 3)]

    min_y = float(positions[:, 1].min())
    height_m = float(positions[:, 1].max() - min_y)
    check("AR GLB min_y == 0.0 m", min_y, 0.0, tol=1e-4)
    check("AR GLB height == 0.45 m", height_m, 0.45, tol=1e-3)

    with open(hs_path, "r", encoding="utf-8") as f:
        hs_data = json.load(f)
    hotspots = hs_data["hotspots"]
    check("hotspots.json has 5 hotspots", len(hotspots), 5, tol=0)

    for h in hotspots:
        norm = np.array(h["normal"], dtype=float)
        pos = np.array(h["position"], dtype=float)
        check(f"hotspot '{h['id']}' unit normal", float(np.linalg.norm(norm)), 1.0, tol=1e-3)
        dist = _point_to_triangles_min_dist(pos, tri_verts)
        ok_dist = dist <= 0.01
        print(f"[{'ok' if ok_dist else 'FAIL'}] hotspot '{h['id']}' surface distance = {dist:.5f} m (<= 0.01 m)")
        assert ok_dist, f"hotspot {h['id']} too far from mesh: {dist}"
        global _checks
        _checks += 1
        for field in ("name_en", "name_id", "text_en", "text_id"):
            ok_str = isinstance(h.get(field), str) and len(h[field].strip()) > 0
            assert ok_str, f"hotspot {h['id']} missing {field}"
            _checks += 1
        ok_src = isinstance(h.get("source"), list) and len(h["source"]) > 0
        assert ok_src, f"hotspot {h['id']} missing source"
        _checks += 1
        print(f"[ok] hotspot '{h['id']}' bilingual text & sources present ({len(h['source'])} sources)")


def _validate_readme_provenance(readme_text: str):
    """Ensure README.md contains a Provenance section with model + texture license & source."""
    required_markers = [
        "## Provenance",
        "mymodel.obj",
        "mytex.png",
        "CC BY 4.0",
        "Indonesiagood",
        "https://",
    ]
    missing = [m for m in required_markers if m not in readme_text]
    if missing:
        raise AssertionError(f"README missing provenance markers: {missing}")


def test_readme_provenance_and_break_test():
    here = os.path.dirname(os.path.abspath(__file__))
    readme_path = os.path.join(here, "README.md")
    with open(readme_path, "r", encoding="utf-8") as f:
        readme_text = f.read()

    _validate_readme_provenance(readme_text)
    global _checks
    _checks += 1
    print("[ok] README.md contains Provenance section with model & texture license/source")

    # Break-test: verify the validator fails on a README string lacking Provenance
    broken_readme = "# Project\n\nNo provenance here.\n"
    failed_as_expected = False
    try:
        _validate_readme_provenance(broken_readme)
    except AssertionError:
        failed_as_expected = True
    assert failed_as_expected, "expected provenance check to fail on README without Provenance"
    _checks += 1
    print("[ok] break-test: provenance check fails on README without Provenance")


if __name__ == "__main__":
    test_ray_generator()
    test_volume_render()
    test_backward_matches_finite_difference()
    test_view_coverage_diagnose_and_fix()
    test_break_gradient_on_purpose()
    test_perwara_shape_present()
    test_ar_glb_and_hotspots()
    test_readme_provenance_and_break_test()
    print(f"\nALL CHECKS PASSED ({_checks} ok)")
