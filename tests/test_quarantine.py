"""Tests for jump-seam detection, largest jump-free CC, fold-back pruning, void & overlap auditing."""

from __future__ import annotations

import numpy as np

from sheet_guard.io_tifxyz import ChunkedVolume, TifXYZSurface, compute_quad_metrics
from sheet_guard.quarantine import (
    detect_jump_and_collapse,
    detect_multi_mesh_overlaps,
    detect_off_sheet_voids,
    extract_largest_jump_free_cc,
    prune_exterior_phantoms,
    prune_folded_quads,
)


def _plane_surface(gh: int = 24, gw: int = 24, y_const: float = 50.0, step: float = 4.0) -> TifXYZSurface:
    vv, uu = np.meshgrid(
        np.arange(gh, dtype=np.float32) * step + 10.0,
        np.arange(gw, dtype=np.float32) * step + 10.0,
        indexing="ij",
    )
    yy = np.full_like(uu, y_const)
    return TifXYZSurface.from_arrays(uu, yy, vv, scale_yx=(1.0 / step, 1.0 / step))


def test_jump_and_collapse_detection_and_largest_cc() -> None:
    surf = _plane_surface(gh=24, gw=30, y_const=50.0, step=4.0)
    # Inject a 25-vx wrap jump after column 22 (splits mesh into 22-col and 8-col halves).
    surf.y[:, 22:] += 25.0
    # Inject a collapsed edge at (3, 4)-(3, 5).
    surf.x[3, 5] = surf.x[3, 4] + 0.1

    rep = detect_jump_and_collapse(surf)
    assert rep.jump_thresh_vx == 8.0
    assert rep.min_step_vx == 1.0
    assert bool(rep.jump_mask[:, 21].all())
    assert bool(rep.jump_mask[:, 22].all())
    assert bool(rep.collapse_mask[3, 4]) and bool(rep.collapse_mask[3, 5])
    assert rep.raw_jump_frac > 0.05

    clean, cc_mask, _ = extract_largest_jump_free_cc(surf)
    assert bool(cc_mask[12, 10])
    assert not bool(cc_mask[12, 25])
    # Resulting CC must have zero jump edges!
    rep_after = detect_jump_and_collapse(clean)
    assert rep_after.raw_jump_frac == 0.0
    assert rep_after.collapse_frac == 0.0


def test_prune_folded_quads_achieves_zero_inversions() -> None:
    surf = _plane_surface(gh=16, gw=16, y_const=50.0, step=4.0)
    # Fold columns 7 and 8 backward over each other to create inverted quads.
    surf.x[:, 7] = surf.x[:, 9] + 2.0
    assert compute_quad_metrics(surf)["inverted_quad_pairs"] > 0

    pruned, stats = prune_folded_quads(surf)
    assert stats["pruned_vertices"] > 0
    assert stats["remaining_inverted_quads"] == 0
    assert compute_quad_metrics(pruned)["inverted_quad_pairs"] == 0


def test_detect_off_sheet_voids_catches_dark_void_excursion() -> None:
    sz, sy, sx = 120, 120, 120
    _, yy, _ = np.meshgrid(
        np.arange(sz, dtype=np.float32),
        np.arange(sy, dtype=np.float32),
        np.arange(sx, dtype=np.float32),
        indexing="ij",
    )
    vol_u8 = np.clip(np.rint(70.0 + 85.0 * np.exp(-0.5 * ((yy - 50.0) / 2.2) ** 2)), 20, 240).astype(np.uint8)
    vol = ChunkedVolume(dense_vol=vol_u8)

    surf = _plane_surface(gh=20, gw=20, y_const=50.0, step=4.0)
    # Drift a 6x6 block 14 vx into dark air (off-sheet void).
    surf.y[7:13, 7:13] = 64.0
    vrep = detect_off_sheet_voids(surf, vol, ct_void_thresh=105.0)
    assert vrep.void_frac > 0.05
    assert float(vrep.void_mask[8:12, 8:12].mean()) == 1.0
    assert float(vrep.on_sheet_mask[:5, :5].mean()) == 1.0


def test_detect_multi_mesh_overlaps_duplicate_vs_sheet_switch_vs_clean() -> None:
    s_a = _plane_surface(gh=24, gw=24, y_const=40.0, step=4.0)
    # Coincident duplicate within 1.2 vx (#3060).
    s_dup = _plane_surface(gh=24, gw=24, y_const=41.2, step=4.0)
    # Clean adjacent wrap 20 vx away.
    s_adj = _plane_surface(gh=24, gw=24, y_const=60.0, step=4.0)
    # Partial sheet-switch: sits 20 vx away on left half, jumps onto s_a on right third (#3076).
    s_sw = _plane_surface(gh=24, gw=24, y_const=60.0, step=4.0)
    s_sw.y[:, 16:] = 40.5

    reps = detect_multi_mesh_overlaps(
        [s_a, s_dup, s_adj, s_sw], names=["w45", "w46_dup", "w47_clean", "w48_switch"]
    )
    by_pair = {(r.name_a, r.name_b): r for r in reps}
    assert by_pair[("w45", "w46_dup")].classification == "duplicate"
    assert by_pair[("w45", "w47_clean")].classification == "adjacent_clean"
    assert by_pair[("w45", "w48_switch")].classification == "sheet_switch"
    assert bool(by_pair[("w45", "w48_switch")].switch_mask_b[:, 17:].mean() > 0.8)


def test_scale_aware_jump_thresholds_hxm7_vs_hx5() -> None:
    s8 = _plane_surface(gh=12, gw=12, y_const=50.0, step=8.0)
    s16 = _plane_surface(gh=12, gw=12, y_const=50.0, step=16.0)
    r8 = detect_jump_and_collapse(s8)
    r16 = detect_jump_and_collapse(s16)
    assert r8.jump_thresh_vx == 16.0 and r8.min_step_vx == 2.0 and r8.raw_jump_frac == 0.0
    assert r16.jump_thresh_vx == 32.0 and r16.min_step_vx == 4.0 and r16.raw_jump_frac == 0.0


def test_prune_exterior_phantoms_strips_boundary_zero_wings_and_preserves_interior_cracks() -> None:
    vol_u8 = np.full((120, 120, 120), 120, dtype=np.uint8)
    # Masked-out exterior air outside x < 26 (touches left boundary of surface)
    vol_u8[:, :, :26] = 0
    # Enclosed interior dark crack strictly inside papyrus (x in [54, 62], z in [42, 54])
    vol_u8[42:54, :, 54:62] = 0
    vol = ChunkedVolume(dense_vol=vol_u8)

    surf = _plane_surface(gh=20, gw=20, y_const=50.0, step=4.0)
    pruned, stats = prune_exterior_phantoms(surf, vol, ct_zero_thresh=0.5)

    assert stats["pruned_exterior_vertices"] > 0
    # Exterior left wing (cols 0..3 -> x = 10..22 < 26) must be pruned
    assert not bool(pruned.valid[:, :4].any())
    # Interior crack cells (row 9..10, col 11..12 -> z=46..50, x=54..58) must be preserved
    assert bool(pruned.valid[9:11, 11:13].all())


def test_prune_exterior_phantoms_noop_when_all_papyrus() -> None:
    vol = ChunkedVolume(dense_vol=np.full((120, 120, 120), 130, dtype=np.uint8))
    surf = _plane_surface(gh=12, gw=12, y_const=50.0, step=4.0)
    pruned, stats = prune_exterior_phantoms(surf, vol)
    assert stats["pruned_exterior_vertices"] == 0
    assert stats["remaining_valid_vertices"] == int(surf.valid.sum())
    assert bool(np.array_equal(pruned.valid, surf.valid))
