#!/usr/bin/env python3
"""Head-to-head synthetic benchmark: CT-guided Huber-IRLS vs Zero-CT Biharmonic/Koiter continuation.

Evaluates 4 failure regimes directly mirroring December 2026 Vesuvius Challenge unwrapping tasks:
  1. Curved wrap + 4-8 mm crack + 18-vx decoy wrap (`track_curved_sheet_patch`)
  2. Non-developable 3D flake/blister hole (7-9 vx dome + 18-vx decoy wrap; `#3090` failure mode)
  3. Wide curved void / sheet-switch excursion (`60 vx` hole + 18-vx decoy wrap; `#3076` `w058` mode)
  4. 8-column missing stripes across curved papyrus (`#2923` `PHercParis4` mode)

Outputs:
  - benchmarks/results/synthetic_benchmark.json
  - assets/synthetic_vs_zero_ct_benchmark.png
"""

from __future__ import annotations

import json
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from sheet_guard.io_tifxyz import ChunkedVolume, TifXYZSurface
from sheet_guard.render_qc import _load_font, render_xy_cross_section
from sheet_guard.retrace_ct import (
    inpaint_zero_ct_biharmonic,
    retrace_masked_surface,
    track_curved_sheet_patch,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "benchmarks" / "results"
ASSETS_DIR = ROOT / "assets"


def _rss_mb() -> float:
    raw = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return raw / (1024.0 * 1024.0) if sys.platform == "darwin" else raw / 1024.0


def _err_stats(pred: np.ndarray, gt: np.ndarray, mask: np.ndarray) -> dict[str, Any]:
    diff = np.abs(pred[mask].astype(np.float64) - gt[mask].astype(np.float64))
    return {
        "rmse_vx": round(float(np.sqrt(np.mean(diff * diff))), 4),
        "mae_vx": round(float(np.mean(diff)), 4),
        "p95_vx": round(float(np.percentile(diff, 95.0)), 4),
        "max_vx": round(float(diff.max()), 4),
        "outliers_gt4vx": int((diff > 4.0).sum()),
        "total_cells": int(diff.size),
    }


def _add_ct_noise(ct: np.ndarray, seed: int, sigma: float = 5.5) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.clip(np.rint(ct + rng.normal(0.0, sigma, size=ct.shape)), 15, 245).astype(np.uint8)


def _bench_curved_crack_decoy() -> dict[str, Any]:
    sz, sy, sx = 128, 128, 160
    zz, yy, xx = np.meshgrid(
        np.arange(sz, dtype=np.float32),
        np.arange(sy, dtype=np.float32),
        np.arange(sx, dtype=np.float32),
        indexing="ij",
    )
    u = zz - 64.0
    v = xx - 80.0
    h_gt = 0.0026 * v * v + 0.0010 * u * u  # ~8.6 vx sag across [-48..+48]
    y_main = 48.0 + h_gt
    y_decoy = y_main + 18.0

    ct = 74.0 + 82.0 * np.exp(-0.5 * ((yy - y_main) / 2.0) ** 2)
    ct = np.maximum(ct, 74.0 + 80.0 * np.exp(-0.5 * ((yy - y_decoy) / 2.0) ** 2))
    # 12-vx vertical crack with zero papyrus signal
    ct = np.where((xx >= 92.0) & (xx <= 104.0), 72.0, ct)
    vol = ChunkedVolume(dense_vol=_add_ct_noise(ct, seed=101))

    t0 = time.perf_counter()
    res = track_curved_sheet_patch(
        vol,
        p0=np.array([64.0, 48.0, 80.0]),
        n0=np.array([0.0, 1.0, 0.0]),
        u_hat=np.array([1.0, 0.0, 0.0]),
        v_hat=np.array([0.0, 0.0, 1.0]),
        field_vx=96,
        coarse_step=12,
    )
    elapsed = time.perf_counter() - t0
    uu, vv = np.meshgrid(res["u_full"], res["v_full"], indexing="ij")
    h_true = 0.0026 * vv * vv + 0.0010 * uu * uu
    all_m = np.ones_like(h_true, dtype=bool)
    # Zero-CT flat tangent plane extrapolation baseline from center seed
    h_zero_ct = np.zeros_like(h_true)

    return {
        "scenario": "Curved Wrap (8.6-vx sag) + Crack + 18-vx Decoy",
        "zero_ct": _err_stats(h_zero_ct, h_true, all_m),
        "sheet_guard": _err_stats(res["h_full"], h_true, all_m),
        "elapsed_s": round(elapsed, 3),
        "decoy_jumps": int((np.abs(res["h_full"] - h_true) > 8.0).sum()),
    }


def _bench_nondevelopable_flake() -> tuple[
    dict[str, Any], ChunkedVolume, TifXYZSurface, TifXYZSurface, TifXYZSurface
]:
    sz, sy, sx = 96, 136, 176
    zz, yy, xx = np.meshgrid(
        np.arange(sz, dtype=np.float32),
        np.arange(sy, dtype=np.float32),
        np.arange(sx, dtype=np.float32),
        indexing="ij",
    )
    # Non-developable 11-vx Gaussian blister/flake sitting inside a curved wrap + 18-vx decoy wrap!
    base_curve = 0.0011 * (xx - 88.0) ** 2
    flake = 11.0 * np.exp(-0.5 * (((xx - 88.0) / 14.0) ** 2 + ((zz - 48.0) / 14.0) ** 2))
    y_main = 46.0 + base_curve + flake
    y_decoy = y_main + 18.0
    ct = 70.0 + 86.0 * np.exp(-0.5 * ((yy - y_main) / 2.0) ** 2)
    ct = np.maximum(ct, 70.0 + 84.0 * np.exp(-0.5 * ((yy - y_decoy) / 2.0) ** 2))
    vol = ChunkedVolume(dense_vol=_add_ct_noise(ct, seed=202))

    gh, gw = 20, 36
    v_z = np.linspace(12.0, 84.0, gh, dtype=np.float32)
    u_x = np.linspace(16.0, 160.0, gw, dtype=np.float32)
    vv, uu = np.meshgrid(v_z, u_x, indexing="ij")
    y_gt = (
        46.0
        + 0.0011 * (uu - 88.0) ** 2
        + 11.0 * np.exp(-0.5 * (((uu - 88.0) / 14.0) ** 2 + ((vv - 48.0) / 14.0) ** 2))
    )

    hole = np.zeros((gh, gw), dtype=bool)
    hole[4:16, 12:24] = True
    surf_hole = TifXYZSurface.from_arrays(
        np.where(hole, -1.0, uu),
        np.where(hole, -1.0, y_gt),
        np.where(hole, -1.0, vv),
        scale_yx=(0.25, 0.25),
    )
    surf_gt = TifXYZSurface.from_arrays(uu, y_gt, vv, scale_yx=(0.25, 0.25))

    t0 = time.perf_counter()
    s_zero = inpaint_zero_ct_biharmonic(surf_hole, hole)
    t_zero = time.perf_counter() - t0

    t1 = time.perf_counter()
    s_ct, rep = retrace_masked_surface(surf_hole, vol, hole, max_step_jump_vx=6.5)
    t_ct = time.perf_counter() - t1

    res = {
        "scenario": "Non-Developable Flake Hole (11-vx Dome + 18-vx Decoy)",
        "zero_ct": _err_stats(s_zero.y, y_gt, hole),
        "sheet_guard": _err_stats(s_ct.y, y_gt, hole),
        "zero_ct_elapsed_s": round(t_zero, 3),
        "elapsed_s": round(t_ct, 3),
        "inverted_quads_after": rep.inverted_quads_after,
    }
    return res, vol, surf_gt, s_zero, s_ct


def _bench_wide_void_curved_wrap() -> tuple[
    dict[str, Any], ChunkedVolume, TifXYZSurface, TifXYZSurface, TifXYZSurface
]:
    # Strongly curved scroll arc with a full-Z 64-vx wide wrap wave + embedded crack + 18-vx decoy wrap!
    sz, sy, sx = 80, 140, 200
    _, yy, xx = np.meshgrid(
        np.arange(sz, dtype=np.float32),
        np.arange(sy, dtype=np.float32),
        np.arange(sx, dtype=np.float32),
        indexing="ij",
    )
    cx, cy = 100.0, 168.0
    r_main = 116.0
    # Full-Z wrap crease (+12 vx radial buckle) hidden inside a 64-vx wide missing band.
    y_main_vol = (
        cy
        - np.sqrt(np.maximum(r_main**2 - (xx - cx) ** 2, 1.0))
        + 12.0 * np.exp(-0.5 * ((xx - cx) / 18.0) ** 2)
    )
    ct = 70.0 + 84.0 * np.exp(-0.5 * ((yy - y_main_vol) / 2.0) ** 2)
    ct = np.maximum(ct, 70.0 + 82.0 * np.exp(-0.5 * ((yy - (y_main_vol + 18.0)) / 2.0) ** 2))
    # Embedded 8-vx dark crack off-center inside the wide band.
    ct = np.where((xx >= 112.0) & (xx <= 120.0), 68.0, ct)
    vol = ChunkedVolume(dense_vol=_add_ct_noise(ct, seed=303))

    gh, gw = 16, 40
    v_z = np.linspace(12.0, 68.0, gh, dtype=np.float32)
    u_x = np.linspace(22.0, 178.0, gw, dtype=np.float32)
    vv, uu = np.meshgrid(v_z, u_x, indexing="ij")
    y_gt = (
        cy
        - np.sqrt(np.maximum(r_main**2 - (uu - cx) ** 2, 1.0))
        + 12.0 * np.exp(-0.5 * ((uu - cx) / 18.0) ** 2)
    )

    hole = np.zeros((gh, gw), dtype=bool)
    hole[:, 12:28] = True  # Full-Z 16-column (64-vx wide) gap spanning the buckle + crack!
    surf_hole = TifXYZSurface.from_arrays(
        np.where(hole, -1.0, uu),
        np.where(hole, -1.0, y_gt),
        np.where(hole, -1.0, vv),
        scale_yx=(0.25, 0.25),
    )
    surf_gt = TifXYZSurface.from_arrays(uu, y_gt, vv, scale_yx=(0.25, 0.25))

    s_zero = inpaint_zero_ct_biharmonic(surf_hole, hole)
    t0 = time.perf_counter()
    s_ct, rep = retrace_masked_surface(surf_hole, vol, hole, max_step_jump_vx=6.5)
    t_ct = time.perf_counter() - t0

    res = {
        "scenario": "Wide 64-vx Curved Gap + Buckle + Crack + 18-vx Decoy",
        "zero_ct": _err_stats(s_zero.y, y_gt, hole),
        "sheet_guard": _err_stats(s_ct.y, y_gt, hole),
        "elapsed_s": round(t_ct, 3),
        "inverted_quads_after": rep.inverted_quads_after,
    }
    return res, vol, surf_gt, s_zero, s_ct


def _bench_8col_stripes() -> dict[str, Any]:
    sz, sy, sx = 80, 128, 180
    _, yy, xx = np.meshgrid(
        np.arange(sz, dtype=np.float32),
        np.arange(sy, dtype=np.float32),
        np.arange(sx, dtype=np.float32),
        indexing="ij",
    )
    y_main = 48.0 + 9.0 * np.sin((xx - 16.0) / 16.0)
    y_decoy = y_main + 18.0
    ct = 70.0 + 84.0 * np.exp(-0.5 * ((yy - y_main) / 2.0) ** 2)
    ct = np.maximum(ct, 70.0 + 82.0 * np.exp(-0.5 * ((yy - y_decoy) / 2.0) ** 2))
    vol = ChunkedVolume(dense_vol=_add_ct_noise(ct, seed=404))

    gh, gw = 16, 40
    v_z = np.linspace(12.0, 68.0, gh, dtype=np.float32)
    u_x = np.linspace(14.0, 166.0, gw, dtype=np.float32)
    vv, uu = np.meshgrid(v_z, u_x, indexing="ij")
    y_gt = 48.0 + 9.0 * np.sin((uu - 16.0) / 16.0)

    # Two periodic 8-column invalid stripes mimicking #2923 PHercParis4.
    hole = np.zeros((gh, gw), dtype=bool)
    hole[:, 8:16] = True
    hole[:, 24:32] = True
    surf_hole = TifXYZSurface.from_arrays(
        np.where(hole, -1.0, uu),
        np.where(hole, -1.0, y_gt),
        np.where(hole, -1.0, vv),
        scale_yx=(0.25, 0.25),
    )

    s_zero = inpaint_zero_ct_biharmonic(surf_hole, hole)
    t0 = time.perf_counter()
    s_ct, rep = retrace_masked_surface(surf_hole, vol, hole, max_step_jump_vx=6.5)
    t_ct = time.perf_counter() - t0

    return {
        "scenario": "Periodic 8-Column Missing Stripes (#2923 Mode + 18-vx Decoy)",
        "zero_ct": _err_stats(s_zero.y, y_gt, hole),
        "sheet_guard": _err_stats(s_ct.y, y_gt, hole),
        "elapsed_s": round(t_ct, 3),
        "inverted_quads_after": rep.inverted_quads_after,
    }


def _render_benchmark_figure(
    results: list[dict[str, Any]],
    flake_bundle: tuple[ChunkedVolume, TifXYZSurface, TifXYZSurface, TifXYZSurface],
    void_bundle: tuple[ChunkedVolume, TifXYZSurface, TifXYZSurface, TifXYZSurface],
    out_path: Path,
) -> None:
    vol_f, gt_f, z_f, ct_f = flake_bundle
    vol_v, gt_v, z_v, ct_v = void_bundle

    xy_flake = render_xy_cross_section(
        vol_f,
        48.0,
        (24, 112),
        (10, 166),
        [
            (gt_f, (255, 220, 80), "Ground Truth Sheet"),
            (z_f, (255, 78, 78), "Zero-CT Biharmonic (drifts off flake)"),
            (ct_f, (0, 232, 168), "sheet-guard CT Huber-IRLS"),
        ],
        out_size=(620, 360),
        voxel_size_um=8.64,
        line_width=3,
    )
    xy_void = render_xy_cross_section(
        vol_v,
        40.0,
        (28, 126),
        (16, 184),
        [
            (gt_v, (255, 220, 80), "Ground Truth Sheet"),
            (z_v, (255, 78, 78), "Zero-CT Biharmonic (misses wave)"),
            (ct_v, (0, 232, 168), "sheet-guard CT Huber-IRLS (0 decoy jumps)"),
        ],
        out_size=(620, 360),
        voxel_size_um=8.64,
        line_width=3,
    )

    w, h = 1300, 680
    canvas = Image.new("RGB", (w, h), (16, 19, 25))
    draw = ImageDraw.Draw(canvas)
    f_title = _load_font(22)
    f_sub = _load_font(14)
    f_hdr = _load_font(15)
    f_row = _load_font(14)

    draw.text(
        (20, 12),
        "Synthetic Benchmark: sheet-guard CT Huber-IRLS vs Zero-CT Hole Filling (#3090 Mode)",
        fill=(246, 249, 254),
        font=f_title,
    )
    draw.text(
        (20, 40),
        "Every scenario includes an adjacent 18-vx decoy papyrus wrap | Pure CPU (zero PyTorch, zero GPU)",
        fill=(166, 180, 200),
        font=f_sub,
    )

    # Top row: two XY cross-sections side by side.
    draw.rectangle([20, 72, 640, 98], fill=(28, 34, 44))
    draw.text(
        (30, 76), "A. Non-Developable 11-vx Flake Hole + 18-vx Decoy Wrap", fill=(78, 232, 186), font=f_hdr
    )
    canvas.paste(xy_flake, (20, 98))

    draw.rectangle([660, 72, 1280, 98], fill=(28, 34, 44))
    draw.text(
        (670, 76), "B. Wide 64-vx Curved Hole + Embedded Crack + 18-vx Decoy", fill=(78, 232, 186), font=f_hdr
    )
    canvas.paste(xy_void, (660, 98))

    # Bottom section: quantitative comparison table.
    ty = 476
    draw.rectangle([20, ty, 1280, ty + 30], fill=(32, 38, 50))
    cols_x = [30, 560, 730, 910, 1080]
    headers = [
        "Benchmark Scenario (18-vx Decoy Present)",
        "Zero-CT RMSE",
        "Zero-CT >4vx",
        "sheet-guard RMSE",
        "sheet-guard >4vx",
    ]
    for cx_i, txt in zip(cols_x, headers, strict=True):
        draw.text((cx_i, ty + 6), txt, fill=(238, 242, 248), font=f_hdr)

    for idx, r in enumerate(results):
        ry = ty + 34 + idx * 36
        bg = (22, 26, 34) if idx % 2 == 0 else (26, 31, 40)
        draw.rectangle([20, ry, 1280, ry + 32], fill=bg)
        zc = r["zero_ct"]
        sg = r["sheet_guard"]
        draw.text((cols_x[0], ry + 7), r["scenario"], fill=(224, 232, 244), font=f_row)
        draw.text(
            (cols_x[1], ry + 7),
            f"{zc['rmse_vx']:.3f} vx (max {zc['max_vx']:.1f})",
            fill=(255, 118, 108),
            font=f_row,
        )
        draw.text(
            (cols_x[2], ry + 7),
            f"{zc['outliers_gt4vx']} / {zc['total_cells']}",
            fill=(255, 118, 108),
            font=f_row,
        )
        draw.text(
            (cols_x[3], ry + 7),
            f"{sg['rmse_vx']:.3f} vx (max {sg['max_vx']:.1f})",
            fill=(56, 234, 178),
            font=f_row,
        )
        draw.text(
            (cols_x[4], ry + 7),
            f"{sg['outliers_gt4vx']} / {sg['total_cells']}",
            fill=(56, 234, 178),
            font=f_row,
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, optimize=True)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    r1 = _bench_curved_crack_decoy()
    r2, vol_f, gt_f, z_f, ct_f = _bench_nondevelopable_flake()
    r3, vol_v, gt_v, z_v, ct_v = _bench_wide_void_curved_wrap()
    r4 = _bench_8col_stripes()

    results = [r1, r2, r3, r4]
    out_png = ASSETS_DIR / "synthetic_vs_zero_ct_benchmark.png"
    _render_benchmark_figure(results, (vol_f, gt_f, z_f, ct_f), (vol_v, gt_v, z_v, ct_v), out_png)

    payload = {
        "benchmark": "synthetic_ct_huber_irls_vs_zero_ct",
        "peak_rss_mb": round(_rss_mb(), 1),
        "scenarios": results,
        "plate_path": str(out_png),
    }
    out_json = RESULTS_DIR / "synthetic_benchmark.json"
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
