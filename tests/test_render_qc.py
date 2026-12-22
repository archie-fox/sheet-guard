"""Tests for Before/After Unwrapping Plate and XY Cross-Section QC rendering."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from sheet_guard.io_tifxyz import ChunkedVolume, TifXYZSurface
from sheet_guard.render_qc import (
    compose_before_after_plate,
    compose_hero_multiscroll_plate,
    render_flattened_ct,
    render_xy_cross_section,
)


def test_render_flattened_xy_and_hero_plates(tmp_path: Path) -> None:
    sz, sy, sx = 64, 96, 96
    zz, yy, xx = np.meshgrid(
        np.arange(sz, dtype=np.float32),
        np.arange(sy, dtype=np.float32),
        np.arange(sx, dtype=np.float32),
        indexing="ij",
    )
    ct = 70.0 + (75.0 + 10.0 * np.sin(0.5 * zz)) * np.exp(-0.5 * ((yy - 48.0) / 2.2) ** 2)
    vol = ChunkedVolume(dense_vol=np.clip(np.rint(ct), 10, 240).astype(np.uint8))

    vv, uu = np.meshgrid(
        np.linspace(8.0, 56.0, 16, dtype=np.float32),
        np.linspace(8.0, 88.0, 20, dtype=np.float32),
        indexing="ij",
    )
    surf_after = TifXYZSurface.from_arrays(uu, np.full_like(uu, 48.0), vv, scale_yx=(0.25, 0.25))
    surf_before = surf_after.copy()
    surf_before.y[:, 8:12] += 12.0

    flat_b, _ = render_flattened_ct(surf_before, vol, max_uv=256)
    flat_a, _ = render_flattened_ct(surf_after, vol, max_uv=256)
    assert flat_b.size == flat_a.size
    assert np.asarray(flat_a).std() > 5.0

    xy_b = render_xy_cross_section(
        vol, 32.0, (16, 80), (4, 92), [(surf_before, (255, 77, 77), "Raw")], out_size=(320, 240)
    )
    xy_a = render_xy_cross_section(
        vol, 32.0, (16, 80), (4, 92), [(surf_after, (0, 232, 168), "Repaired")], out_size=(320, 240)
    )
    assert xy_b.size == (320, 240)
    assert xy_a.size == (320, 240)

    plate = compose_before_after_plate(
        title="Unit Test Plate",
        subtitle="Synthetic curved sheet",
        flat_before=flat_b,
        flat_after=flat_a,
        xy_before=xy_b,
        xy_after=xy_a,
        footer_metrics="RMSE: 12.0 -> 0.25 vx",
        output_path=tmp_path / "plate.png",
        panel_size=(320, 240),
    )
    assert plate.is_file()
    im = Image.open(plate)
    assert im.size[0] >= 640 and im.size[1] >= 480

    hero = compose_hero_multiscroll_plate(
        [plate, plate],
        ["Scroll A", "Scroll B"],
        tmp_path / "hero.png",
        tile_size=(360, 280),
    )
    assert hero.is_file()
