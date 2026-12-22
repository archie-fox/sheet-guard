"""Tests for CT-guided expanding-ring Huber-IRLS retracing and zero-CT baseline comparison."""

from __future__ import annotations

import numpy as np

from sheet_guard.io_tifxyz import ChunkedVolume, TifXYZSurface
from sheet_guard.retrace_ct import (
    inpaint_zero_ct_biharmonic,
    retrace_masked_surface,
    track_curved_sheet_patch,
)


def _build_curved_decoy_volume() -> tuple[ChunkedVolume, np.ndarray]:
    """Curved cylindrical papyrus wrap (`~8.6 vx` sag) + dark crack + 18-vx decoy wrap."""
    sz, sy, sx = 128, 128, 160
    zz, yy, xx = np.meshgrid(
        np.arange(sz, dtype=np.float32),
        np.arange(sy, dtype=np.float32),
        np.arange(sx, dtype=np.float32),
        indexing="ij",
    )
    u = zz - 64.0
    v = xx - 80.0
    h_true = 0.0012 * v * v + 0.0004 * u * u  # ~8.6 vx curved dome across [-64..+64]
    y_main = 56.0 + h_true
    y_decoy = y_main + 18.0  # Decoy wrap 18 vx away

    ct = 76.0 + 76.0 * np.exp(-0.5 * ((yy - y_main) / 2.1) ** 2)
    ct = np.maximum(ct, 76.0 + 74.0 * np.exp(-0.5 * ((yy - y_decoy) / 2.1) ** 2))
    # Inject a 12-vx vertical crack right through the sheet!
    crack = (xx >= 92.0) & (xx <= 104.0)
    ct = np.where(crack, 74.0, ct)
    vol_u8 = np.clip(np.rint(ct), 15, 245).astype(np.uint8)
    return ChunkedVolume(dense_vol=vol_u8), y_main


def test_track_curved_sheet_patch_subvoxel_rmse_with_crack_and_18vx_decoy() -> None:
    vol, _ = _build_curved_decoy_volume()
    p0 = np.array([64.0, 56.0, 80.0], dtype=np.float64)
    n0 = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    u_hat = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    v_hat = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    res = track_curved_sheet_patch(vol, p0, n0, u_hat, v_hat, field_vx=96, coarse_step=12)
    uu, vv = np.meshgrid(res["u_full"], res["v_full"], indexing="ij")
    h_gt = 0.0012 * vv * vv + 0.0004 * uu * uu
    err = np.abs(res["h_full"] - h_gt)
    rmse = float(np.sqrt(np.mean(err**2)))
    max_err = float(err.max())
    assert rmse < 0.50, f"Expected RMSE < 0.50 vx across crack + 18-vx decoy, got {rmse:.4f}"
    assert max_err < 1.50, f"Expected max error < 1.50 vx (zero decoy jump!), got {max_err:.4f}"


def test_retrace_masked_surface_bridges_8col_stripes_and_beats_zero_ct_on_nondevelopable_bump() -> None:
    # Build a non-developable 3D bump (gaussian blister / flake of height 7 vx) + 18-vx decoy wrap.
    sz, sy, sx = 96, 128, 160
    zz, yy, xx = np.meshgrid(
        np.arange(sz, dtype=np.float32),
        np.arange(sy, dtype=np.float32),
        np.arange(sx, dtype=np.float32),
        indexing="ij",
    )
    bump = 7.0 * np.exp(-0.5 * (((xx - 80.0) / 14.0) ** 2 + ((zz - 48.0) / 14.0) ** 2))
    y_main = 52.0 + bump
    y_decoy = y_main + 18.0
    ct = 72.0 + 82.0 * np.exp(-0.5 * ((yy - y_main) / 2.0) ** 2)
    ct = np.maximum(ct, 72.0 + 80.0 * np.exp(-0.5 * ((yy - y_decoy) / 2.0) ** 2))
    vol = ChunkedVolume(dense_vol=np.clip(np.rint(ct), 15, 245).astype(np.uint8))

    gh, gw = 20, 32
    v_z = np.linspace(12.0, 84.0, gh, dtype=np.float32)
    u_x = np.linspace(16.0, 144.0, gw, dtype=np.float32)
    vv, uu = np.meshgrid(v_z, u_x, indexing="ij")
    y_gt = 52.0 + 7.0 * np.exp(-0.5 * (((uu - 80.0) / 14.0) ** 2 + ((vv - 48.0) / 14.0) ** 2))

    # Mask an 8-column stripe directly across the non-developable bump!
    hole = np.zeros((gh, gw), dtype=bool)
    hole[3:17, 12:20] = True
    surf_hole = TifXYZSurface.from_arrays(
        np.where(hole, -1.0, uu),
        np.where(hole, -1.0, y_gt),
        np.where(hole, -1.0, vv),
        scale_yx=(0.25, 0.25),
    )

    zero_ct = inpaint_zero_ct_biharmonic(surf_hole, hole)
    ct_rep, rep = retrace_masked_surface(surf_hole, vol, hole, max_step_jump_vx=6.5)

    rmse_zero_ct = float(np.sqrt(np.mean((zero_ct.y[hole] - y_gt[hole]) ** 2)))
    rmse_ct = float(np.sqrt(np.mean((ct_rep.y[hole] - y_gt[hole]) ** 2)))

    assert rep.cells_retraced == int(hole.sum())
    assert rep.inverted_quads_after == 0
    assert rmse_ct < 0.50, f"CT-guided Huber-IRLS RMSE should be < 0.5 vx, got {rmse_ct:.4f}"
    assert rmse_zero_ct > 2.5 * rmse_ct, (
        f"CT-guided ({rmse_ct:.3f}) should decisively beat zero-CT ({rmse_zero_ct:.3f})"
    )


def test_retrace_masked_surface_bridges_dark_crack_without_decoy_jump() -> None:
    vol, _ = _build_curved_decoy_volume()
    gh, gw = 18, 28
    v_z = np.linspace(20.0, 108.0, gh, dtype=np.float32)
    u_x = np.linspace(24.0, 136.0, gw, dtype=np.float32)
    vv, uu = np.meshgrid(v_z, u_x, indexing="ij")
    y_gt = 56.0 + 0.0012 * (uu - 80.0) ** 2 + 0.0004 * (vv - 64.0) ** 2

    # Corrupt a block spanning the dark crack (x in [92..104]) onto the 18-vx decoy wrap!
    q_mask = np.zeros((gh, gw), dtype=bool)
    q_mask[4:14, 14:22] = True
    y_bad = np.where(q_mask, y_gt + 18.0, y_gt)
    surf_bad = TifXYZSurface.from_arrays(uu, y_bad, vv, scale_yx=(0.25, 0.25))

    repaired, rep = retrace_masked_surface(surf_bad, vol, q_mask, max_step_jump_vx=6.5)
    rmse = float(np.sqrt(np.mean((repaired.y[q_mask] - y_gt[q_mask]) ** 2)))
    assert rep.void_bridged_cells > 0
    assert rep.inverted_quads_after == 0
    assert rmse < 0.75, f"Crack bridge should stay locked on main wrap (<0.75 vx), got {rmse:.4f}"


def test_retrace_masked_surface_empty_quarantine_is_noop() -> None:
    vol, _ = _build_curved_decoy_volume()
    vv, uu = np.meshgrid(
        np.linspace(20.0, 80.0, 8, dtype=np.float32),
        np.linspace(20.0, 80.0, 8, dtype=np.float32),
        indexing="ij",
    )
    surf = TifXYZSurface.from_arrays(uu, np.full_like(uu, 56.0), vv)
    out, rep = retrace_masked_surface(surf, vol, np.zeros(surf.shape, dtype=bool))
    assert rep.cells_retraced == 0
    np.testing.assert_array_equal(out.y, surf.y)
