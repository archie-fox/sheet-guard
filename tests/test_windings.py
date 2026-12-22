"""Tests for adjacent-winding resolution, CT-verified interleaf extraction, and relative_windings.json."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from sheet_guard.io_tifxyz import ChunkedVolume, TifXYZSurface
from sheet_guard.windings import (
    export_relative_windings_json,
    extract_interleaf_sheet,
    resolve_winding_pair,
)


def _three_wrap_volume() -> ChunkedVolume:
    """Three parallel curved papyrus wraps at y=38, y=54 (interleaf), and y=70."""
    sz, sy, sx = 80, 110, 128
    _, yy, xx = np.meshgrid(
        np.arange(sz, dtype=np.float32),
        np.arange(sy, dtype=np.float32),
        np.arange(sx, dtype=np.float32),
        indexing="ij",
    )
    curve = 0.001 * (xx - 64.0) ** 2
    ct = np.full((sz, sy, sx), 70.0, dtype=np.float32)
    for y0 in (38.0, 54.0, 70.0):
        ct = np.maximum(ct, 70.0 + 84.0 * np.exp(-0.5 * ((yy - (y0 + curve)) / 2.0) ** 2))
    return ChunkedVolume(dense_vol=np.clip(np.rint(ct), 15, 245).astype(np.uint8))


def _make_wrap_surface(y0: float, gh: int = 18, gw: int = 24) -> TifXYZSurface:
    v = np.linspace(12.0, 68.0, gh, dtype=np.float32)
    u = np.linspace(14.0, 114.0, gw, dtype=np.float32)
    vv, uu = np.meshgrid(v, u, indexing="ij")
    yy = y0 + 0.001 * (uu - 64.0) ** 2
    return TifXYZSurface.from_arrays(uu, yy, vv, scale_yx=(0.25, 0.25))


def test_resolve_winding_pair_repairs_sheet_switch_to_zero_coincidence() -> None:
    vol = _three_wrap_volume()
    w_a = _make_wrap_surface(38.0)
    w_b = _make_wrap_surface(54.0)
    # Inject a realistic sheet switch where w_b jumps onto w_a in the middle columns.
    w_b.y[4:14, 9:15] = w_a.y[4:14, 9:15] + 0.4

    out_a, out_b, rep = resolve_winding_pair(w_a, w_b, vol, name_a="w032", name_b="w033")
    assert rep.classification_before == "sheet_switch"
    assert rep.classification_after == "adjacent_clean"
    assert rep.coincident_cells_before > 30
    assert rep.coincident_cells_after == 0
    assert rep.inverted_quads_a == 0
    assert rep.inverted_quads_b == 0
    # Verify repaired w_b returned onto y=54 wrap!
    gt_b = _make_wrap_surface(54.0)
    rmse = float(np.sqrt(np.mean((out_b.y[4:14, 9:15] - gt_b.y[4:14, 9:15]) ** 2)))
    assert rmse < 1.0


def test_extract_interleaf_sheet_discovers_hidden_middle_wrap() -> None:
    vol = _three_wrap_volume()
    w_in = _make_wrap_surface(38.0)
    w_out = _make_wrap_surface(70.0)
    gt_mid = _make_wrap_surface(54.0)

    inter, rep = extract_interleaf_sheet(w_in, w_out, vol, name_inner="w046", name_outer="w047")
    assert rep.valid_quads > 200
    assert rep.inverted_quad_pairs == 0
    assert rep.min_clearance_to_neighbors_vx >= 4.0
    rmse_mid = float(np.sqrt(np.mean((inter.y[inter.valid] - gt_mid.y[inter.valid]) ** 2)))
    assert rmse_mid < 1.2


def test_export_relative_windings_json_vc3d_schema(tmp_path: Path) -> None:
    w1 = _make_wrap_surface(38.0)
    w2 = _make_wrap_surface(54.0)
    w2_dup = _make_wrap_surface(54.8)

    rel_p = tmp_path / "relative_windings.json"
    same_p = tmp_path / "same_windings.json"
    payload = export_relative_windings_json(
        [w1, w2, w2_dup],
        rel_p,
        names=["w045", "w046", "w046_dup"],
        umbilicus_xy=(64.0, 0.0),
        sample_stride=3,
        same_windings_path=same_p,
    )
    assert payload["vc_point_collections_json_version"] == "1"
    assert payload["total_collections"] > 0
    loaded = json.loads(rel_p.read_text(encoding="utf-8"))
    first_col = next(iter(loaded["collections"].values()))
    assert first_col["metadata"]["winding_is_absolute"] is False
    assert first_col["points"]["0"]["wind_a"] == 0.0
    assert first_col["points"]["1"]["wind_a"] == 1.0
    # Outward ordering from umbilicus (64, 0) means point 1 has larger y than point 0.
    assert first_col["points"]["1"]["p"][1] > first_col["points"]["0"]["p"][1]

    same_loaded = json.loads(same_p.read_text(encoding="utf-8"))
    assert same_loaded["total_collections"] > 0
