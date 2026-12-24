"""Unit tests for sheet-guard v0.2.0 abrupt and gradual sheet-switch detection."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from sheet_guard.cli import main as cli_main
from sheet_guard.io_tifxyz import ChunkedVolume, TifXYZSurface
from sheet_guard.switch_detect import (
    compute_3strip_sonogram_flow,
    detect_sheet_switches_ct,
    detect_sheet_switches_geometry,
)


def _make_cylindrical_scroll_vol(
    shape: tuple[int, int, int] = (140, 140, 140),
    r0: float = 95.0,
    spacing: float = 14.0,
    crack_z: tuple[float, float] | None = None,
) -> tuple[ChunkedVolume, float, float]:
    """Synthesize a clean multi-wrap concentric cylindrical papyrus CT volume."""
    sz, sy, sx = shape
    zz, yy, xx = np.meshgrid(
        np.arange(sz, dtype=np.float32),
        np.arange(sy, dtype=np.float32),
        np.arange(sx, dtype=np.float32),
        indexing="ij",
    )
    cx, cy = 70.0, 165.0
    rr = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    # Periodic concentric wraps around r0
    vol = np.full(shape, 55.0, dtype=np.float32)
    for k in (-2, -1, 0, 1, 2):
        rk = r0 + k * spacing
        wrap = 95.0 * np.exp(-0.5 * ((rr - rk) / 2.2) ** 2)
        if k == 0 and crack_z is not None:
            wrap = np.where((zz >= crack_z[0]) & (zz <= crack_z[1]), 0.0, wrap)
        vol = np.maximum(vol, 55.0 + wrap)
    return ChunkedVolume(dense_vol=np.clip(np.rint(vol), 20, 240).astype(np.uint8)), cx, cy


def _make_cylindrical_surface(
    cx: float,
    cy: float,
    r_grid: np.ndarray,
    *,
    step_vx: float = 4.0,
) -> TifXYZSurface:
    gh, gw = r_grid.shape
    z_1d = np.linspace(18.0, 18.0 + (gh - 1) * step_vx, gh, dtype=np.float32)
    ang_1d = np.linspace(-0.28, 0.28, gw, dtype=np.float32)
    zz = np.broadcast_to(z_1d[:, None], (gh, gw)).copy()
    ang = np.broadcast_to(ang_1d[None, :], (gh, gw))
    xx = (cx + r_grid * np.sin(ang)).astype(np.float32)
    yy = (cy - r_grid * np.cos(ang)).astype(np.float32)
    return TifXYZSurface.from_arrays(xx, yy, zz, scale_yx=(1.0 / step_vx, 1.0 / step_vx))


def test_clean_curved_wrap_raises_zero_alarms() -> None:
    vol, cx, cy = _make_cylindrical_scroll_vol()
    r_clean = np.full((26, 26), 95.0, dtype=np.float32)
    surf = _make_cylindrical_surface(cx, cy, r_clean)

    rep_g = detect_sheet_switches_geometry(surf)
    assert len(rep_g.alarms) == 0

    rep_ct = detect_sheet_switches_ct(surf, vol, coord_scale=1.0)
    assert len(rep_ct.alarms) == 0


def test_sonogram_flow_detects_gradual_ramp_and_rejects_crack() -> None:
    # Synthetic (s, t) sonogram of 3 parallel wraps: clean horizontal vs gradual 16-vx diagonal slip vs crack!
    ns = 21
    s = np.arange(ns, dtype=np.float64)[:, None]
    t = np.arange(-20, 21, dtype=np.float64)[None, :]

    # Clean horizontal wraps + localized dark crack on center wrap (t=0, s in [8..12])
    clean = 60.0 + 90.0 * np.cos(2.0 * np.pi * t / 15.0)
    cracked = clean.copy()
    cracked[8:13, 17:24] = 40.0
    st1_c, st2_c, _ = compute_3strip_sonogram_flow([cracked, cracked, cracked])
    assert st1_c < 1.5 and st2_c < 2.0

    # Gradual sheet switch: wrap drifts smoothly by +15 vx across 12 columns (smooth sigmoid!)
    shift = 15.0 / (1.0 + np.exp(-0.5 * (s - 10.0)))
    switched = 60.0 + 90.0 * np.cos(2.0 * np.pi * (t - shift) / 15.0)
    st1_s, st2_s, lc_s = compute_3strip_sonogram_flow([switched, switched, switched])
    assert lc_s > 40.0
    assert st2_s > 7.5  # strongly crosses 6.4 vx threshold!
    assert st2_s > 4.0 * st2_c


def test_gradual_axial_ramp_switch_caught_by_geometry_and_ct(tmp_path: Path) -> None:
    # Realistic 20-vx grid spacing with 16-vx wrap spacing (1/4-scale dense test CT volume -> coord_scale=0.25)
    vol, cx_v, cy_v = _make_cylindrical_scroll_vol(shape=(200, 160, 160), r0=100.0, spacing=8.0)
    cx, cy, r0_surf = cx_v * 4.0, cy_v * 4.0, 100.0 * 4.0
    gh, gw = 36, 30
    rows = np.arange(gh, dtype=np.float32)[:, None]
    # Gradual 4-step axial sheet switch across rows 15..20 (32 vx = 1 wrap at 4x scale = 8 vol vx)
    ramp = 32.0 / (1.0 + np.exp(-0.9 * (rows - 17.5)))
    col_win = np.exp(-0.5 * ((np.arange(gw, dtype=np.float32)[None, :] - 15.0) / 8.0) ** 2)
    r_grid = (r0_surf + ramp * np.clip(1.6 * col_win, 0.0, 1.0)).astype(np.float32)
    z_1d = np.linspace(40.0, 40.0 + (gh - 1) * 20.0, gh, dtype=np.float32)
    ang_1d = np.linspace(-0.35, 0.35, gw, dtype=np.float32)
    zz = np.broadcast_to(z_1d[:, None], (gh, gw)).copy()
    ang = np.broadcast_to(ang_1d[None, :], (gh, gw))
    xx = (cx + r_grid * np.sin(ang)).astype(np.float32)
    yy = (cy - r_grid * np.cos(ang)).astype(np.float32)
    surf = TifXYZSurface.from_arrays(xx, yy, zz, scale_yx=(0.05, 0.05))

    rep_g = detect_sheet_switches_geometry(surf)
    assert len(rep_g.alarms) >= 1
    assert any(13 <= a.row <= 22 for a in rep_g.alarms)

    rep_ct = detect_sheet_switches_ct(surf, vol, coord_scale=0.25)
    assert len(rep_ct.alarms) >= 1
    assert any(13 <= a.row <= 22 for a in rep_ct.alarms)

    # CLI smoke test (geometry-only mode)
    mesh_dir = tmp_path / "gradual.tifxyz"
    surf.to_dir(mesh_dir)
    rc_path = tmp_path / "receipt.json"
    code = cli_main(["detect-switches", "--mesh", str(mesh_dir), "--receipt-json", str(rc_path)])
    assert code == 0
    receipt = json.loads(rc_path.read_text(encoding="utf-8"))
    assert receipt["version"] == "0.2.1"
    assert receipt["num_alarms"] >= 1
