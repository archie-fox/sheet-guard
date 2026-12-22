"""Tests for crest-to-recto open-air auto-snapping (both +n and -n orientations)."""

from __future__ import annotations

import numpy as np

from sheet_guard.io_tifxyz import ChunkedVolume, TifXYZSurface
from sheet_guard.recto_snap import snap_crest_to_recto


def _make_asymmetric_recto_volume() -> tuple[ChunkedVolume, float, float]:
    """Papyrus sheet centered at y=60 (crest), open air at y<56 (CT=70), fused verso at y>63 (CT=118)."""
    sz, sy, sx = 64, 120, 64
    _, yy, _ = np.meshgrid(
        np.arange(sz, dtype=np.float32),
        np.arange(sy, dtype=np.float32),
        np.arange(sx, dtype=np.float32),
        indexing="ij",
    )
    # Sharp air->papyrus recto wall at y=57, bright crest at y=60, high-CT fused verso behind y>63.
    air_wall = 70.0 + 78.0 / (1.0 + np.exp(-(yy - 57.0) / 0.85))
    verso_drop = np.where(yy > 64.0, -26.0 / (1.0 + np.exp(-(yy - 66.0) / 1.2)), 0.0)
    vol_u8 = np.clip(np.rint(air_wall + verso_drop), 20, 235).astype(np.uint8)
    return ChunkedVolume(dense_vol=vol_u8), 60.0, 57.0


def test_snap_crest_to_recto_both_orientations() -> None:
    vol, y_crest, y_recto = _make_asymmetric_recto_volume()
    vv, uu = np.meshgrid(
        np.linspace(12.0, 52.0, 16, dtype=np.float32),
        np.linspace(12.0, 52.0, 16, dtype=np.float32),
        indexing="ij",
    )
    yy = np.full_like(uu, y_crest)

    # Case 1: Normal points +Y (air -> papyrus), mesh sits on crest 3 vx inside papyrus.
    surf_pos = TifXYZSurface.from_arrays(
        uu,
        yy,
        vv,
        nx=np.zeros_like(uu),
        ny=np.ones_like(uu),
        nz=np.zeros_like(uu),
    )
    snapped_pos, rep_pos = snap_crest_to_recto(surf_pos, vol, t_air=86.0, t_pap=135.0, max_snap_vx=6)
    assert rep_pos.flipped_normal is False
    assert abs(float(snapped_pos.y.mean()) - y_recto) <= 1.2
    assert rep_pos.wall_contrast_after_ct > rep_pos.wall_contrast_before_ct + 15.0
    assert rep_pos.open_air_after > 0.9

    # Case 2: Normal points -Y (flipped initial normal!) -> snapper detects flip & lands on same recto wall.
    surf_neg = TifXYZSurface.from_arrays(
        uu,
        yy,
        vv,
        nx=np.zeros_like(uu),
        ny=-np.ones_like(uu),
        nz=np.zeros_like(uu),
    )
    snapped_neg, rep_neg = snap_crest_to_recto(surf_neg, vol, t_air=86.0, t_pap=135.0, max_snap_vx=6)
    assert rep_neg.flipped_normal is True
    assert abs(float(snapped_neg.y.mean()) - y_recto) <= 1.2
    assert rep_neg.wall_contrast_after_ct > rep_neg.wall_contrast_before_ct + 15.0
    # Output normals are consistently oriented air -> papyrus (+Y).
    assert float(snapped_neg.ny.mean()) > 0.99  # type: ignore[union-attr]


def test_snap_crest_to_recto_auto_calibrated_thresholds_and_empty_guard() -> None:
    vol, y_crest, y_recto = _make_asymmetric_recto_volume()
    vv, uu = np.meshgrid(
        np.linspace(12.0, 52.0, 12, dtype=np.float32),
        np.linspace(12.0, 52.0, 12, dtype=np.float32),
        indexing="ij",
    )
    surf = TifXYZSurface.from_arrays(uu, np.full_like(uu, y_crest), vv)
    snapped, rep = snap_crest_to_recto(surf, vol, max_snap_vx=6)
    assert rep.t_pap_used > rep.t_air_used
    assert abs(float(snapped.y.mean()) - y_recto) <= 1.5
    assert rep.wall_contrast_gain_ct > 10.0

    empty = TifXYZSurface.from_arrays(np.full((4, 4), -1.0), np.full((4, 4), -1.0), np.full((4, 4), -1.0))
    _, rep_e = snap_crest_to_recto(empty, vol)
    assert rep_e.shift_vx == 0.0
