"""Tests for VC3D .tifxyz I/O, zero-gap chunk boundary planning, LRU cache, and GP2027 Z guard."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from sheet_guard.io_tifxyz import (
    ChunkedVolume,
    TifXYZSurface,
    check_gp2027_z_limit,
    compute_exact_z_chunk_requests,
    compute_quad_metrics,
    verify_vc3d_tifxyz,
)


def _make_curved_surface(gh: int = 24, gw: int = 32, step: float = 4.0) -> TifXYZSurface:
    v = np.arange(gh, dtype=np.float32) * step + 20.0
    u = np.arange(gw, dtype=np.float32) * step + 20.0
    vv, uu = np.meshgrid(v, u, indexing="ij")
    yy = 60.0 + 0.002 * (uu - 80.0) ** 2
    surf = TifXYZSurface.from_arrays(
        uu, yy, vv, scale_yx=(1.0 / step, 1.0 / step), meta={"name": "unit_curved"}
    )
    n_zyx = surf.compute_normals()
    surf.nz, surf.ny, surf.nx = n_zyx[0], n_zyx[1], n_zyx[2]
    return surf


def test_tifxyz_roundtrip_and_vc3d_verification(tmp_path: Path) -> None:
    surf = _make_curved_surface()
    surf.valid[5:8, 10:13] = False
    surf.x[5:8, 10:13] = -1.0
    surf.y[5:8, 10:13] = -1.0
    surf.z[5:8, 10:13] = -1.0

    out_dir = tmp_path / "roundtrip.tifxyz"
    meta = surf.to_dir(out_dir, voxel_size_um=8.64, name="roundtrip_mesh")
    assert meta["format"] == "tifxyz"
    assert (out_dir / "nx.tif").is_file()
    assert (out_dir / "mask.tif").is_file()

    loaded = TifXYZSurface.from_dir(out_dir)
    assert loaded.shape == surf.shape
    assert loaded.has_normals
    assert np.array_equal(loaded.valid, surf.valid)
    np.testing.assert_allclose(loaded.x[loaded.valid], surf.x[surf.valid], atol=1e-5)
    np.testing.assert_allclose(loaded.y[loaded.valid], surf.y[surf.valid], atol=1e-5)
    np.testing.assert_allclose(loaded.z[loaded.valid], surf.z[surf.valid], atol=1e-5)

    rep = verify_vc3d_tifxyz(out_dir, voxel_size_um=8.64, scroll_id="PHerc1447")
    assert rep["vc3d_valid"] is True
    assert rep["inverted_quad_pairs"] == 0
    assert rep["valid_quads"] == compute_quad_metrics(surf, voxel_size_um=8.64)["valid_quads"]


def test_upsample_valid_aware_never_dips_toward_sentinel() -> None:
    surf = _make_curved_surface(gh=16, gw=16, step=4.0)
    surf.valid[6:10, 6:10] = False
    surf.x[6:10, 6:10] = -1.0
    surf.y[6:10, 6:10] = -1.0
    surf.z[6:10, 6:10] = -1.0

    gx, gy, gz, v_up, n_zyx = surf.upsample_valid_aware(order=1)
    assert gx.shape == (64, 64)
    assert np.all(gx[v_up] >= 19.5)
    assert np.all(gy[v_up] >= 59.0)
    assert np.all(gz[v_up] >= 19.5)
    n_mag = np.sqrt(n_zyx[0] ** 2 + n_zyx[1] ** 2 + n_zyx[2] ** 2)
    assert float(np.median(n_mag[v_up])) == pytest.approx(1.0, abs=1e-3)


def test_compute_exact_z_chunk_requests_zero_missed_boundary_voxels() -> None:
    # Tilted sheet crossing Z=128, Y=128, X=128 chunk boundaries simultaneously.
    h, w = 64, 64
    uu, vv = np.meshgrid(
        np.linspace(90.0, 170.0, w, dtype=np.float32), np.linspace(90.0, 170.0, h, dtype=np.float32)
    )
    z_2d = (0.7 * vv + 0.3 * uu).astype(np.float32)
    y_2d = (120.0 + 0.4 * uu - 0.2 * vv).astype(np.float32)
    x_2d = uu.astype(np.float32)
    nz_2d = np.full((h, w), 0.3, dtype=np.float32)
    ny_2d = np.full((h, w), 0.9, dtype=np.float32)
    nx_2d = np.full((h, w), -0.316, dtype=np.float32)
    nrm = np.sqrt(nz_2d**2 + ny_2d**2 + nx_2d**2)
    nz_2d, ny_2d, nx_2d = nz_2d / nrm, ny_2d / nrm, nx_2d / nrm

    vol_shape = (512, 512, 512)
    chunks = (128, 128, 128)
    d_lo, d_hi = -16.0, 16.0
    reqs = compute_exact_z_chunk_requests(
        z_2d, y_2d, x_2d, nz_2d, ny_2d, nx_2d, d_lo, d_hi, vol_shape, chunks
    )

    # Verify every single trilinear corner of every pixel across d in [d_lo, d_hi] is covered!
    missed = 0
    for dp in (-16.0, -8.0, 0.0, 8.0, 16.0):
        zf = np.clip(z_2d + dp * nz_2d, 0.0, vol_shape[0] - 1.001)
        yf = np.clip(y_2d + dp * ny_2d, 0.0, vol_shape[1] - 1.001)
        xf = np.clip(x_2d + dp * nx_2d, 0.0, vol_shape[2] - 1.001)
        for oz in (0, 1):
            zz = np.minimum(np.floor(zf).astype(np.int32) + oz, vol_shape[0] - 1)
            for oy in (0, 1):
                yy = np.minimum(np.floor(yf).astype(np.int32) + oy, vol_shape[1] - 1)
                for ox in (0, 1):
                    xx = np.minimum(np.floor(xf).astype(np.int32) + ox, vol_shape[2] - 1)
                    cz, lz = zz // 128, zz % 128
                    cy, cx = yy // 128, xx // 128
                    for k0, k1, k2, lv in zip(cz.ravel(), cy.ravel(), cx.ravel(), lz.ravel(), strict=True):
                        rng = reqs.get((int(k0), int(k1), int(k2)))
                        if rng is None or not (rng[0] <= int(lv) < rng[1]):
                            missed += 1
    assert missed == 0


def test_gp2027_z_limit_firewall() -> None:
    assert check_gp2027_z_limit("PHerc1447", 13_626.0, strict=True) is True
    assert check_gp2027_z_limit("PHerc0139", 19_500.0, strict=True) is True
    assert check_gp2027_z_limit("PHerc1447", 16_500.0, strict=False) is False
    with pytest.raises(ValueError, match="GP2027"):
        check_gp2027_z_limit("PHerc1447", 16_000.0, strict=True)


def test_chunked_volume_dense_and_lru_eviction() -> None:
    vol_arr = np.arange(32 * 32 * 32, dtype=np.uint32).reshape(32, 32, 32) % 251
    vol = ChunkedVolume(dense_vol=vol_arr.astype(np.uint8), origin_zyx=(100, 200, 300))
    sub = vol.read_subvolume(104, 205, 306, 8, 8, 8)
    np.testing.assert_array_equal(sub, vol_arr[4:12, 5:13, 6:14].astype(np.uint8))

    # Exercise LRU eviction cap directly.
    vol.max_cache_bytes = 2048
    for i in range(6):
        vol._put_cache((i, 0, 0), np.zeros((16, 16, 4), dtype=np.uint8))  # 1024 bytes each
    assert vol.cached_bytes <= 2048


def test_surface_crop_and_bicubic_upsample() -> None:
    surf = _make_curved_surface(gh=20, gw=24, step=4.0)
    cropped = surf.crop(4, 14, 6, 18)
    assert cropped.shape == (10, 12)
    assert cropped.has_normals
    gx, gy, gz, v_up, _ = cropped.upsample_valid_aware(out_hw=(40, 48), order=3)
    assert gx.shape == (40, 48)
    assert bool(v_up.all())
    assert float(gy.min()) >= 59.5
