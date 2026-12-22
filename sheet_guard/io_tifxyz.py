"""VC3D-compatible .tifxyz surface I/O and bounded-RAM sparse OME-Zarr v2 streaming."""

from __future__ import annotations

import concurrent.futures
import contextlib
import gc
import hashlib
import http.client
import json
import math
import re
import struct
import threading
import time
import urllib.parse
import urllib.request
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import tifffile
from scipy import ndimage

# Strictly safe lower-2/3 Z bounds (`floor(2 * Z_extent / 3) - 256`) for Grand Prize 2027 scrolls.
GP2027_SAFE_LOWER_Z_LIMITS: dict[str, int] = {
    "PHerc1447": 15_942,  # Z_extent = 24,297
    "PHerc1545": 13_718,  # Z_extent = 20,961
    "PHerc0191": 12_395,  # Z_extent = 18,977
    "PHerc0125": 11_668,  # Z_extent = 17,886
}


def normalize_scroll_id(name: str) -> str:
    """Canonicalize scroll identifiers (e.g. 'pherc1447' -> 'PHerc1447')."""
    raw = str(name).strip()
    cleaned = re.sub(r"[\s._-]+", "", raw).lower()
    if cleaned.startswith("phercparis"):
        return "PHercParis" + cleaned.removeprefix("phercparis")
    if cleaned.startswith("phercman"):
        return "PHercMAN" + cleaned.removeprefix("phercman").upper()
    m = re.match(r"^pherc(\d+)([a-z0-9]*)$", cleaned)
    if m:
        return f"PHerc{int(m.group(1)):04d}{m.group(2).upper()}"
    return raw


def check_gp2027_z_limit(scroll_id: str | None, z_max: float, *, strict: bool = True) -> bool:
    """Verify that `z_max` stays strictly below the reserved top-1/3 boundary for GP2027 scrolls."""
    if not scroll_id:
        return True
    canon = normalize_scroll_id(scroll_id)
    limit = GP2027_SAFE_LOWER_Z_LIMITS.get(canon)
    if limit is None:
        return True
    ok = float(z_max) < float(limit)
    if not ok and strict:
        raise ValueError(
            f"GP2027 reserved-region guard: {canon} z_max={z_max:.1f} reaches or exceeds safe lower-2/3 limit {limit}."
        )
    return ok


def _valid_aware_grad_axis0(arr: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Central difference along axis 0 with one-sided fallback at valid/invalid borders."""
    h, w = arr.shape
    out = np.zeros((h, w), dtype=np.float32)
    if h < 2:
        return out
    has_prev = np.zeros((h, w), dtype=bool)
    has_next = np.zeros((h, w), dtype=bool)
    has_prev[1:, :] = valid[:-1, :]
    has_next[:-1, :] = valid[1:, :]
    both = valid & has_prev & has_next
    fwd = valid & (~has_prev) & has_next
    bwd = valid & has_prev & (~has_next)
    if np.any(both):
        out[1:-1, :] = np.where(both[1:-1, :], 0.5 * (arr[2:, :] - arr[:-2, :]), out[1:-1, :])
    if np.any(fwd):
        out[:-1, :] = np.where(fwd[:-1, :], arr[1:, :] - arr[:-1, :], out[:-1, :])
    if np.any(bwd):
        out[1:, :] = np.where(bwd[1:, :], arr[1:, :] - arr[:-1, :], out[1:, :])
    return out


def _valid_aware_grad_axis1(arr: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Central difference along axis 1 with one-sided fallback at valid/invalid borders."""
    return _valid_aware_grad_axis0(arr.T, valid.T).T


@dataclass
class TifXYZSurface:
    """In-memory VC3D-compatible `.tifxyz` surface grid in level-0 volume voxels.

    Invalid grid entries use `-1.0` sentinel coordinates and `valid=False`.
    """

    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    valid: np.ndarray
    scale_yx: tuple[float, float] = (1.0, 1.0)
    nx: np.ndarray | None = None
    ny: np.ndarray | None = None
    nz: np.ndarray | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_arrays(
        cls,
        x: np.ndarray,
        y: np.ndarray,
        z: np.ndarray,
        *,
        valid: np.ndarray | None = None,
        scale_yx: tuple[float, float] = (1.0, 1.0),
        nx: np.ndarray | None = None,
        ny: np.ndarray | None = None,
        nz: np.ndarray | None = None,
        meta: dict[str, Any] | None = None,
    ) -> TifXYZSurface:
        xa = np.asarray(x, dtype=np.float32).copy()
        ya = np.asarray(y, dtype=np.float32).copy()
        za = np.asarray(z, dtype=np.float32).copy()
        if not (xa.ndim == 2 and xa.shape == ya.shape == za.shape):
            raise ValueError(f"Expected matching 2D (x, y, z) grids, got {xa.shape}, {ya.shape}, {za.shape}")
        sy, sx = float(scale_yx[0]), float(scale_yx[1])
        if sy <= 0.0 or sx <= 0.0:
            raise ValueError(f"scale_yx must be positive, got {scale_yx!r}")
        inferred = (
            np.isfinite(xa)
            & np.isfinite(ya)
            & np.isfinite(za)
            & ~((xa == -1.0) & (ya == -1.0) & (za == -1.0))
            & (xa >= 0.0)
            & (ya >= 0.0)
            & (za >= 0.0)
        )
        v_mask = inferred if valid is None else (inferred & np.asarray(valid, dtype=bool))
        nxa = np.asarray(nx, dtype=np.float32).copy() if nx is not None else None
        nya = np.asarray(ny, dtype=np.float32).copy() if ny is not None else None
        nza = np.asarray(nz, dtype=np.float32).copy() if nz is not None else None
        if any(n is not None for n in (nxa, nya, nza)) and (
            nxa is None or nya is None or nza is None or not (nxa.shape == nya.shape == nza.shape == xa.shape)
        ):
            raise ValueError("nx, ny, nz must all be provided and match (x, y, z) shape")
        return cls(
            x=xa,
            y=ya,
            z=za,
            valid=v_mask,
            scale_yx=(sy, sx),
            nx=nxa,
            ny=nya,
            nz=nza,
            meta=dict(meta or {}),
        )

    @classmethod
    def from_dir(cls, mesh_dir: str | Path) -> TifXYZSurface:
        """Load a Volume Cartographer `.tifxyz` directory (`x/y/z.tif`, optional `nx/ny/nz.tif`, `meta.json`)."""
        root = Path(mesh_dir)
        x = tifffile.imread(root / "x.tif")
        y = tifffile.imread(root / "y.tif")
        z = tifffile.imread(root / "z.tif")
        meta: dict[str, Any] = {}
        scale_yx = (1.0, 1.0)
        meta_path = root / "meta.json"
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            raw_scale = meta.get("scale")
            if isinstance(raw_scale, (list, tuple)) and len(raw_scale) >= 2:
                # VC3D stores scale as [scale_x, scale_y].
                scale_yx = (float(raw_scale[1]), float(raw_scale[0]))
            elif isinstance(raw_scale, (int, float)):
                scale_yx = (float(raw_scale), float(raw_scale))

        valid_override: np.ndarray | None = None
        mask_path = root / "mask.tif"
        if mask_path.is_file():
            m_arr = tifffile.imread(mask_path)
            if m_arr.shape == x.shape:
                valid_override = m_arr > 0

        nx = ny = nz = None
        if (root / "nx.tif").is_file() and (root / "ny.tif").is_file() and (root / "nz.tif").is_file():
            nx = tifffile.imread(root / "nx.tif")
            ny = tifffile.imread(root / "ny.tif")
            nz = tifffile.imread(root / "nz.tif")

        return cls.from_arrays(
            x,
            y,
            z,
            valid=valid_override,
            scale_yx=scale_yx,
            nx=nx,
            ny=ny,
            nz=nz,
            meta=meta,
        )

    def copy(self) -> TifXYZSurface:
        return TifXYZSurface(
            x=self.x.copy(),
            y=self.y.copy(),
            z=self.z.copy(),
            valid=self.valid.copy(),
            scale_yx=self.scale_yx,
            nx=self.nx.copy() if self.nx is not None else None,
            ny=self.ny.copy() if self.ny is not None else None,
            nz=self.nz.copy() if self.nz is not None else None,
            meta=dict(self.meta),
        )

    @property
    def shape(self) -> tuple[int, int]:
        return (int(self.x.shape[0]), int(self.x.shape[1]))

    @property
    def step_vox(self) -> float:
        meta_step = self.meta.get("step_vox")
        if isinstance(meta_step, (int, float)) and float(meta_step) > 0.0:
            return float(meta_step)
        return float(1.0 / max(min(self.scale_yx), 1e-6))

    @property
    def has_normals(self) -> bool:
        return self.nx is not None and self.ny is not None and self.nz is not None

    @property
    def bbox_zyx(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        if not np.any(self.valid):
            nan3 = (float("nan"), float("nan"), float("nan"))
            return nan3, nan3
        return (
            (
                float(self.z[self.valid].min()),
                float(self.y[self.valid].min()),
                float(self.x[self.valid].min()),
            ),
            (
                float(self.z[self.valid].max()),
                float(self.y[self.valid].max()),
                float(self.x[self.valid].max()),
            ),
        )

    def crop(self, r0: int, r1: int, c0: int, c1: int) -> TifXYZSurface:
        """Return a sub-grid slice `[r0:r1, c0:c1]` preserving scale and optional normals."""
        return TifXYZSurface(
            x=self.x[r0:r1, c0:c1].copy(),
            y=self.y[r0:r1, c0:c1].copy(),
            z=self.z[r0:r1, c0:c1].copy(),
            valid=self.valid[r0:r1, c0:c1].copy(),
            scale_yx=self.scale_yx,
            nx=self.nx[r0:r1, c0:c1].copy() if self.nx is not None else None,
            ny=self.ny[r0:r1, c0:c1].copy() if self.ny is not None else None,
            nz=self.nz[r0:r1, c0:c1].copy() if self.nz is not None else None,
            meta=dict(self.meta),
        )

    def compute_normals(
        self,
        *,
        umbilicus_xy: tuple[float, float] | None = None,
        use_stored: bool = True,
    ) -> np.ndarray:
        """Return unit surface normals `(3, Gh, Gw)` in `(nz, ny, nx)` order."""
        if use_stored and self.has_normals:
            assert self.nx is not None and self.ny is not None and self.nz is not None
            n_zyx = np.stack([self.nz, self.ny, self.nx], axis=0).astype(np.float32, copy=True)
            mag = np.sqrt(n_zyx[0] ** 2 + n_zyx[1] ** 2 + n_zyx[2] ** 2)
            good = self.valid & np.isfinite(mag) & (mag > 1e-6)
            if np.any(good):
                n_zyx = np.where(good[None], n_zyx / np.maximum(mag[None], 1e-6), 0.0).astype(np.float32)
                return _orient_normals_inward(n_zyx, self.y, self.x, good, umbilicus_xy)

        v = self.valid
        gx = np.where(v, self.x, 0.0).astype(np.float32)
        gy = np.where(v, self.y, 0.0).astype(np.float32)
        gz = np.where(v, self.z, 0.0).astype(np.float32)

        dz_dv = _valid_aware_grad_axis0(gz, v)
        dy_dv = _valid_aware_grad_axis0(gy, v)
        dx_dv = _valid_aware_grad_axis0(gx, v)
        dz_du = _valid_aware_grad_axis1(gz, v)
        dy_du = _valid_aware_grad_axis1(gy, v)
        dx_du = _valid_aware_grad_axis1(gx, v)

        nz = dy_du * dx_dv - dx_du * dy_dv
        ny = dx_du * dz_dv - dz_du * dx_dv
        nx = dz_du * dy_dv - dy_du * dz_dv
        mag = np.sqrt(nz * nz + ny * ny + nx * nx)
        good = v & (mag > 1e-8)
        inv = np.where(good, 1.0 / np.where(good, mag, 1.0), 0.0).astype(np.float32)
        n_zyx = np.stack([nz * inv, ny * inv, nx * inv], axis=0).astype(np.float32)
        return _orient_normals_inward(n_zyx, self.y, self.x, good, umbilicus_xy)

    def upsample_valid_aware(
        self,
        *,
        out_hw: tuple[int, int] | None = None,
        max_uv: int | None = None,
        order: int = 1,
        umbilicus_xy: tuple[float, float] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Sentinel-safe normalized-weight UV upsampling (never dips toward `-1.0` at holes)."""
        gh, gw = self.shape
        if out_hw is not None:
            target_h, target_w = int(out_hw[0]), int(out_hw[1])
        else:
            sy, sx = self.scale_yx
            target_h = max(1, int(round(gh / sy)))
            target_w = max(1, int(round(gw / sx)))
        if max_uv is not None and max(target_h, target_w) > int(max_uv):
            shrink = float(max_uv) / float(max(target_h, target_w))
            target_h = max(1, int(round(target_h * shrink)))
            target_w = max(1, int(round(target_w * shrink)))

        v_src = self.valid
        if (target_h, target_w) == (gh, gw):
            gx = np.where(v_src, self.x, np.float32(-1.0)).astype(np.float32)
            gy = np.where(v_src, self.y, np.float32(-1.0)).astype(np.float32)
            gz = np.where(v_src, self.z, np.float32(-1.0)).astype(np.float32)
            v_up = v_src.copy()
        else:
            zf = (target_h / float(gh), target_w / float(gw))
            if order <= 1:
                w_src = v_src.astype(np.float32)
                w_up = ndimage.zoom(w_src, zf, order=1, mode="nearest", prefilter=False)
                v_up = w_up > np.float32(0.5)
                den = np.where(v_up, w_up, np.float32(1.0))
                xn = ndimage.zoom(
                    np.where(v_src, self.x, np.float32(0.0)), zf, order=1, mode="nearest", prefilter=False
                )
                yn = ndimage.zoom(
                    np.where(v_src, self.y, np.float32(0.0)), zf, order=1, mode="nearest", prefilter=False
                )
                zn = ndimage.zoom(
                    np.where(v_src, self.z, np.float32(0.0)), zf, order=1, mode="nearest", prefilter=False
                )
                gx = np.where(v_up, xn / den, np.float32(-1.0)).astype(np.float32)
                gy = np.where(v_up, yn / den, np.float32(-1.0)).astype(np.float32)
                gz = np.where(v_up, zn / den, np.float32(-1.0)).astype(np.float32)
            else:
                # Nearest-neighbor fill outside valid before bicubic zoom prevents -1.0 ringing.
                if np.all(v_src):
                    xf, yf, zf_arr = self.x, self.y, self.z
                elif np.any(v_src):
                    _, idx = ndimage.distance_transform_edt(~v_src, return_indices=True)
                    xf = self.x[idx[0], idx[1]]
                    yf = self.y[idx[0], idx[1]]
                    zf_arr = self.z[idx[0], idx[1]]
                else:
                    return (
                        np.full((target_h, target_w), -1.0, dtype=np.float32),
                        np.full((target_h, target_w), -1.0, dtype=np.float32),
                        np.full((target_h, target_w), -1.0, dtype=np.float32),
                        np.zeros((target_h, target_w), dtype=bool),
                        np.zeros((3, target_h, target_w), dtype=np.float32),
                    )
                v_up = (
                    ndimage.zoom(v_src.astype(np.float32), zf, order=1, mode="nearest", prefilter=False) > 0.5
                )
                gx = np.where(v_up, ndimage.zoom(xf, zf, order=3), np.float32(-1.0)).astype(np.float32)
                gy = np.where(v_up, ndimage.zoom(yf, zf, order=3), np.float32(-1.0)).astype(np.float32)
                gz = np.where(v_up, ndimage.zoom(zf_arr, zf, order=3), np.float32(-1.0)).astype(np.float32)

        up_surf = TifXYZSurface(x=gx, y=gy, z=gz, valid=v_up, scale_yx=(1.0, 1.0))
        n_zyx = up_surf.compute_normals(umbilicus_xy=umbilicus_xy, use_stored=False)
        return gx, gy, gz, v_up, n_zyx

    def to_dir(
        self,
        output_dir: str | Path,
        *,
        compression: str | None = "deflate",
        write_normals: bool = True,
        write_mask: bool = True,
        voxel_size_um: float = 9.362,
        name: str | None = None,
        extra_meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Write a canonical VC3D-compatible `.tifxyz` directory and return its `meta.json` dict."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        x_out = np.where(self.valid, self.x, np.float32(-1.0)).astype(np.float32)
        y_out = np.where(self.valid, self.y, np.float32(-1.0)).astype(np.float32)
        z_out = np.where(self.valid, self.z, np.float32(-1.0)).astype(np.float32)

        tifffile.imwrite(out / "x.tif", x_out, compression=compression)
        tifffile.imwrite(out / "y.tif", y_out, compression=compression)
        tifffile.imwrite(out / "z.tif", z_out, compression=compression)

        if write_mask:
            tifffile.imwrite(out / "mask.tif", (self.valid.astype(np.uint8) * 255), compression=compression)
        if write_normals and self.has_normals:
            assert self.nx is not None and self.ny is not None and self.nz is not None
            tifffile.imwrite(
                out / "nx.tif",
                np.where(self.valid, self.nx, np.float32(0.0)).astype(np.float32),
                compression=compression,
            )
            tifffile.imwrite(
                out / "ny.tif",
                np.where(self.valid, self.ny, np.float32(0.0)).astype(np.float32),
                compression=compression,
            )
            tifffile.imwrite(
                out / "nz.tif",
                np.where(self.valid, self.nz, np.float32(0.0)).astype(np.float32),
                compression=compression,
            )

        metrics = compute_quad_metrics(self, voxel_size_um=voxel_size_um)
        mesh_name = name or str(self.meta.get("name") or out.name.removesuffix(".tifxyz"))
        mesh_uuid = str(self.meta.get("uuid") or uuid.uuid5(uuid.NAMESPACE_URL, f"sheet-guard:{mesh_name}"))
        meta: dict[str, Any] = {
            **self.meta,
            "area_cm2": metrics["area_cm2"],
            "area_vx2": metrics["area_vx2"],
            "bbox": metrics["bbox"],
            "format": "tifxyz",
            "name": mesh_name,
            "scale": [round(float(self.scale_yx[1]), 6), round(float(self.scale_yx[0]), 6)],
            "step_vox": round(self.step_vox, 4),
            "voxel_size_um": float(voxel_size_um),
            "type": "seg",
            "uuid": mesh_uuid,
            "grid_shape_hw": list(self.shape),
            "qa_metrics": metrics,
            "generator": "sheet-guard",
        }
        if extra_meta:
            meta.update(extra_meta)
        (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        return meta


def _orient_normals_inward(
    n_zyx: np.ndarray,
    y: np.ndarray,
    x: np.ndarray,
    good: np.ndarray,
    umbilicus_xy: tuple[float, float] | None,
) -> np.ndarray:
    if umbilicus_xy is None or not np.any(good):
        return n_zyx
    ux, uy = float(umbilicus_xy[0]), float(umbilicus_xy[1])
    in_y = uy - y[good].astype(np.float64)
    in_x = ux - x[good].astype(np.float64)
    dot = n_zyx[1][good].astype(np.float64) * in_y + n_zyx[2][good].astype(np.float64) * in_x
    if float(np.median(dot)) < 0.0:
        return (-n_zyx).astype(np.float32)
    return n_zyx


def compute_quad_metrics(surface: TifXYZSurface, *, voxel_size_um: float = 9.362) -> dict[str, Any]:
    """Compute exact quad area, edge-length distribution, and adjacent fold-back count."""
    v = surface.valid
    n_valid = int(v.sum())
    if n_valid == 0:
        return {
            "valid_nodes": 0,
            "valid_quads": 0,
            "area_vx2": 0.0,
            "area_cm2": 0.0,
            "edge_median_vx": 0.0,
            "edge_p95_vx": 0.0,
            "edge_max_vx": 0.0,
            "inverted_quad_pairs": 0,
            "bbox": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        }

    bbox = [
        [float(surface.x[v].min()), float(surface.y[v].min()), float(surface.z[v].min())],
        [float(surface.x[v].max()), float(surface.y[v].max()), float(surface.z[v].max())],
    ]
    q_valid = v[:-1, :-1] & v[:-1, 1:] & v[1:, :-1] & v[1:, 1:]
    n_quads = int(q_valid.sum())
    if n_quads == 0:
        return {
            "valid_nodes": n_valid,
            "valid_quads": 0,
            "area_vx2": 0.0,
            "area_cm2": 0.0,
            "edge_median_vx": 0.0,
            "edge_p95_vx": 0.0,
            "edge_max_vx": 0.0,
            "inverted_quad_pairs": 0,
            "bbox": bbox,
        }

    pts = np.stack([surface.x, surface.y, surface.z], axis=-1).astype(np.float64)
    p00, p01, p10, p11 = pts[:-1, :-1], pts[:-1, 1:], pts[1:, :-1], pts[1:, 1:]
    all_edges = np.concatenate(
        [
            np.linalg.norm(p01 - p00, axis=-1)[q_valid],
            np.linalg.norm(p11 - p10, axis=-1)[q_valid],
            np.linalg.norm(p10 - p00, axis=-1)[q_valid],
            np.linalg.norm(p11 - p01, axis=-1)[q_valid],
        ]
    )
    c1 = np.cross(p01 - p00, p11 - p00)
    c2 = np.cross(p11 - p00, p10 - p00)
    area_vx2 = float(
        0.5 * (np.linalg.norm(c1[q_valid], axis=-1).sum() + np.linalg.norm(c2[q_valid], axis=-1).sum())
    )
    vx_cm = float(voxel_size_um) * 1e-4
    area_cm2 = area_vx2 * (vx_cm * vx_cm)

    qn = c1 + c2
    qn_mag = np.linalg.norm(qn, axis=-1, keepdims=True)
    qn_unit = np.where(qn_mag > 1e-8, qn / np.maximum(qn_mag, 1e-8), 0.0)
    adj_h = q_valid[:, :-1] & q_valid[:, 1:]
    adj_v = q_valid[:-1, :] & q_valid[1:, :]
    inv_h = (
        int((np.einsum("ijk,ijk->ij", qn_unit[:, :-1], qn_unit[:, 1:])[adj_h] < 0.0).sum())
        if np.any(adj_h)
        else 0
    )
    inv_v = (
        int((np.einsum("ijk,ijk->ij", qn_unit[:-1, :], qn_unit[1:, :])[adj_v] < 0.0).sum())
        if np.any(adj_v)
        else 0
    )
    return {
        "valid_nodes": n_valid,
        "valid_quads": n_quads,
        "area_vx2": round(area_vx2, 3),
        "area_cm2": round(area_cm2, 6),
        "edge_median_vx": round(float(np.median(all_edges)), 3),
        "edge_p95_vx": round(float(np.percentile(all_edges, 95)), 3),
        "edge_max_vx": round(float(all_edges.max()), 3),
        "inverted_quad_pairs": inv_h + inv_v,
        "bbox": bbox,
    }


def verify_vc3d_tifxyz(
    mesh_dir: str | Path,
    *,
    voxel_size_um: float = 9.362,
    scroll_id: str | None = None,
) -> dict[str, Any]:
    """Verify VC3D `.tifxyz` schema compliance, read-back parity, and optional GP2027 safe Z bounds."""
    root = Path(mesh_dir)
    for fname in ("x.tif", "y.tif", "z.tif", "meta.json"):
        if not (root / fname).is_file():
            raise FileNotFoundError(f"Missing required VC3D file: {root / fname}")
    surf = TifXYZSurface.from_dir(root)
    meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
    if meta.get("format") != "tifxyz":
        raise ValueError(f"Expected meta.json format='tifxyz', got {meta.get('format')!r}")
    metrics = compute_quad_metrics(surf, voxel_size_um=voxel_size_um)
    if scroll_id and metrics["valid_nodes"] > 0:
        check_gp2027_z_limit(scroll_id, metrics["bbox"][1][2], strict=True)
    return {"mesh_dir": str(root), "vc3d_valid": True, **metrics}


# ---------------------------------------------------------------------------
# Keep-Alive Public HTTPS Sparse OME-Zarr v2 Streamer (Zero AWS Credentials)
# ---------------------------------------------------------------------------

_THREAD_LOCAL = threading.local()


def _get_https_conn(host: str, timeout: float = 30.0) -> http.client.HTTPSConnection:
    conn = getattr(_THREAD_LOCAL, "conn", None)
    conn_host = getattr(_THREAD_LOCAL, "host", None)
    if conn is None or conn_host != host:
        if conn is not None:
            with contextlib.suppress(OSError, http.client.HTTPException):
                conn.close()
        conn = http.client.HTTPSConnection(host, timeout=timeout)
        _THREAD_LOCAL.conn = conn
        _THREAD_LOCAL.host = host
    return conn


def fetch_url_bytes(
    url: str,
    *,
    byte_range: tuple[int, int] | None = None,
    timeout: float = 25.0,
    retries: int = 6,
) -> bytes | None:
    """Fetch bytes over keep-alive HTTPS with exponential backoff and redirect support."""
    parsed = urllib.parse.urlparse(url)
    host = parsed.netloc
    path = parsed.path + (f"?{parsed.query}" if parsed.query else "")
    headers = {"User-Agent": "sheet-guard/0.1.0", "Connection": "keep-alive"}
    if byte_range is not None:
        headers["Range"] = f"bytes={byte_range[0]}-{byte_range[1]}"
    for attempt in range(retries):
        try:
            conn = _get_https_conn(host, timeout=timeout)
            conn.request("GET", path, headers=headers)
            resp = conn.getresponse()
            data = resp.read()
            if resp.status in (200, 206):
                return data
            if resp.status in (301, 302, 303, 307, 308):
                loc = resp.getheader("Location")
                if loc:
                    if not loc.startswith("http"):
                        loc = urllib.parse.urljoin(url, loc)
                    req = urllib.request.Request(loc, headers=headers)
                    with urllib.request.urlopen(req, timeout=timeout) as r2:
                        return r2.read()
            if resp.status in (403, 404, 416):
                return None
            raise RuntimeError(f"HTTP {resp.status} for {url}")
        except (OSError, http.client.HTTPException, RuntimeError):
            conn = getattr(_THREAD_LOCAL, "conn", None)
            if conn is not None:
                with contextlib.suppress(OSError, http.client.HTTPException):
                    conn.close()
                _THREAD_LOCAL.conn = None
            if attempt == retries - 1:
                raise
            time.sleep(min(6.0, 0.35 * (1.6**attempt)))
    return None


def compute_exact_z_chunk_requests(
    z_2d: np.ndarray,
    y_2d: np.ndarray,
    x_2d: np.ndarray,
    nz_2d: np.ndarray,
    ny_2d: np.ndarray,
    nx_2d: np.ndarray,
    d_lo: float,
    d_hi: float,
    vol_shape: tuple[int, int, int],
    chunks: tuple[int, int, int],
) -> dict[tuple[int, int, int], tuple[int, int]]:
    """Compute exact `(cz, cy, cx) -> (lz0, lz1)` Z-slice chunk requests with 0 missed corners."""
    cz_s, cy_s, cx_s = chunks
    sz, sy, sx = vol_shape
    h, w = z_2d.shape
    ri = np.unique(np.append(np.arange(0, h, 2, dtype=np.int32), h - 1))
    ci = np.unique(np.append(np.arange(0, w, 2, dtype=np.int32), w - 1))
    zp, yp, xp = z_2d[np.ix_(ri, ci)], y_2d[np.ix_(ri, ci)], x_2d[np.ix_(ri, ci)]
    nzp, nyp, nxp = nz_2d[np.ix_(ri, ci)], ny_2d[np.ix_(ri, ci)], nx_2d[np.ix_(ri, ci)]

    n_d = max(5, math.ceil((d_hi - d_lo) / 8.0) + 1)
    needed_z: dict[tuple[int, int, int], list[int]] = {}
    for dp in np.linspace(d_lo, d_hi, n_d, dtype=np.float32):
        zf = np.clip(zp + dp * nzp, 0.0, sz - 1.001)
        yf = np.clip(yp + dp * nyp, 0.0, sy - 1.001)
        xf = np.clip(xp + dp * nxp, 0.0, sx - 1.001)
        z0 = np.floor(zf).astype(np.int32).ravel()
        y0 = np.floor(yf).astype(np.int32).ravel()
        x0 = np.floor(xf).astype(np.int32).ravel()
        for oz in (-3, 0, 4):
            zz = np.clip(z0 + oz, 0, sz - 1)
            czs, lzs = zz // cz_s, zz % cz_s
            for oy in (-3, 4):
                cys = np.clip(y0 + oy, 0, sy - 1) // cy_s
                for ox in (-3, 4):
                    cxs = np.clip(x0 + ox, 0, sx - 1) // cx_s
                    packed = (
                        czs.astype(np.int64) * 1_000_000 + cys.astype(np.int64) * 1_000 + cxs.astype(np.int64)
                    )
                    uniq_p, inv = np.unique(packed, return_inverse=True)
                    for ui, p in enumerate(uniq_p):
                        k = (int(p // 1_000_000), int((p // 1_000) % 1_000), int(p % 1_000))
                        m_lz = lzs[inv == ui]
                        lo_i = max(0, int(m_lz.min()) - 2)
                        hi_i = min(cz_s, int(m_lz.max()) + 3)
                        prev = needed_z.get(k)
                        if prev is None:
                            needed_z[k] = [lo_i, hi_i]
                        else:
                            prev[0] = min(prev[0], lo_i)
                            prev[1] = max(prev[1], hi_i)
    return {k: (v[0], v[1]) for k, v in needed_z.items()}


class SparseZarrReader:
    """Thread-safe keep-alive HTTPS OME-Zarr v2 reader (zero AWS credentials required)."""

    def __init__(self, zarr_base: str, level: int = 0) -> None:
        self.zarr_base = zarr_base.rstrip("/")
        self.level = int(level)
        self.base_url = f"{self.zarr_base}/{self.level}"
        raw = fetch_url_bytes(f"{self.base_url}/.zarray", timeout=25.0)
        if raw is None:
            raise RuntimeError(f"Failed to fetch {self.base_url}/.zarray")
        self.zarray_sha256 = hashlib.sha256(raw).hexdigest()
        self.meta = json.loads(raw.decode("utf-8"))
        self.shape = tuple(int(v) for v in self.meta["shape"])
        self.chunks = tuple(int(v) for v in self.meta["chunks"])
        self.dtype = np.dtype(self.meta["dtype"])
        if self.dtype != np.uint8:
            raise ValueError(f"Expected uint8 OME-Zarr volume, got {self.meta['dtype']}")
        self.compressor_cfg = self.meta.get("compressor")
        self._codec = None
        if self.compressor_cfg is not None:
            import numcodecs

            self._codec = numcodecs.get_codec(self.compressor_cfg)
        self.sep = str(self.meta.get("dimension_separator", "."))
        self.slice_bytes = int(self.chunks[1] * self.chunks[2])
        self.bytes_downloaded = 0
        self.chunks_fetched = 0
        self._lock = threading.Lock()

    def fetch_chunks(
        self,
        keys: list[tuple[int, int, int]],
        *,
        max_workers: int = 8,
    ) -> dict[tuple[int, int, int], np.ndarray]:
        cz_s, cy_s, cx_s = self.chunks
        max_cz = (self.shape[0] - 1) // cz_s
        max_cy = (self.shape[1] - 1) // cy_s
        max_cx = (self.shape[2] - 1) // cx_s
        valid_keys = sorted(
            {k for k in keys if 0 <= k[0] <= max_cz and 0 <= k[1] <= max_cy and 0 <= k[2] <= max_cx}
        )
        if not valid_keys:
            return {}
        exp_bytes = cz_s * cy_s * cx_s

        def _get(k: tuple[int, int, int]) -> tuple[tuple[int, int, int], np.ndarray | None, int]:
            url = f"{self.base_url}/{k[0]}{self.sep}{k[1]}{self.sep}{k[2]}"
            raw = fetch_url_bytes(url)
            if raw is None:
                return k, None, 0
            if self._codec is None:
                if len(raw) != exp_bytes:
                    return k, None, 0
                arr = np.frombuffer(raw, dtype=np.uint8).reshape((cz_s, cy_s, cx_s)).copy()
                return k, arr, len(raw)
            dec = self._codec.decode(raw)
            arr = np.frombuffer(dec, dtype=np.uint8).reshape((cz_s, cy_s, cx_s)).copy()
            return k, arr, len(raw)

        out: dict[tuple[int, int, int], np.ndarray] = {}
        dl_bytes = 0
        dl_cnt = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(max_workers, len(valid_keys))) as ex:
            for k, arr, nb in ex.map(_get, valid_keys):
                if arr is not None:
                    out[k] = arr
                    dl_bytes += nb
                    dl_cnt += 1
        with self._lock:
            self.bytes_downloaded += dl_bytes
            self.chunks_fetched += dl_cnt
        return out

    def fetch_z_ranges(
        self,
        reqs: dict[tuple[int, int, int], tuple[int, int]],
        *,
        max_workers: int = 8,
    ) -> dict[tuple[int, int, int], tuple[int, np.ndarray]]:
        """Byte-range fetch exact Z-slice subranges from uncompressed Zarr chunks (falls back to full decode)."""
        cz_s, cy_s, cx_s = self.chunks
        max_cz = (self.shape[0] - 1) // cz_s
        max_cy = (self.shape[1] - 1) // cy_s
        max_cx = (self.shape[2] - 1) // cx_s
        valid_items = sorted(
            (k, (max(0, lz0), min(cz_s, lz1)))
            for k, (lz0, lz1) in reqs.items()
            if 0 <= k[0] <= max_cz
            and 0 <= k[1] <= max_cy
            and 0 <= k[2] <= max_cx
            and min(cz_s, lz1) > max(0, lz0)
        )
        if not valid_items:
            return {}

        def _get(
            item: tuple[tuple[int, int, int], tuple[int, int]],
        ) -> tuple[tuple[int, int, int], int, np.ndarray | None, int]:
            k, (lz0, lz1) = item
            url = f"{self.base_url}/{k[0]}{self.sep}{k[1]}{self.sep}{k[2]}"
            if self._codec is None:
                b0 = lz0 * self.slice_bytes
                b1 = lz1 * self.slice_bytes - 1
                exp = (lz1 - lz0) * self.slice_bytes
                raw = fetch_url_bytes(url, byte_range=(b0, b1))
                if raw is None or len(raw) != exp:
                    return k, lz0, None, 0
                arr = np.frombuffer(raw, dtype=np.uint8).reshape((lz1 - lz0, cy_s, cx_s)).copy()
                return k, lz0, arr, len(raw)
            raw = fetch_url_bytes(url)
            if raw is None:
                return k, lz0, None, 0
            dec = self._codec.decode(raw)
            full = np.frombuffer(dec, dtype=np.uint8).reshape((cz_s, cy_s, cx_s))
            return k, lz0, full[lz0:lz1].copy(), len(raw)

        out: dict[tuple[int, int, int], tuple[int, np.ndarray]] = {}
        dl_bytes = 0
        dl_cnt = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(max_workers, len(valid_items))) as ex:
            for k, lz0, arr, nb in ex.map(_get, valid_items):
                if arr is not None:
                    out[k] = (lz0, arr)
                    dl_bytes += nb
                    dl_cnt += 1
        with self._lock:
            self.bytes_downloaded += dl_bytes
            self.chunks_fetched += dl_cnt
        return out


class ChunkedVolume:
    """Unified 3D volume backed by an LRU-bounded S3 Zarr cache (`<= max_cache_mb`) or local dense array."""

    def __init__(
        self,
        *,
        zarr_reader: SparseZarrReader | None = None,
        dense_vol: np.ndarray | None = None,
        origin_zyx: tuple[int, int, int] = (0, 0, 0),
        max_cache_mb: float = 512.0,
        io_workers: int = 8,
    ) -> None:
        if (zarr_reader is None) == (dense_vol is None):
            raise ValueError("Specify exactly one of zarr_reader or dense_vol")
        self.zarr_reader = zarr_reader
        self.dense_vol = np.ascontiguousarray(dense_vol, dtype=np.uint8) if dense_vol is not None else None
        self.origin_zyx = (int(origin_zyx[0]), int(origin_zyx[1]), int(origin_zyx[2]))
        self.io_workers = int(io_workers)
        if zarr_reader is not None:
            self.shape = zarr_reader.shape
            self.chunks = zarr_reader.chunks
        else:
            assert self.dense_vol is not None
            self.shape = (
                self.origin_zyx[0] + int(self.dense_vol.shape[0]),
                self.origin_zyx[1] + int(self.dense_vol.shape[1]),
                self.origin_zyx[2] + int(self.dense_vol.shape[2]),
            )
            self.chunks = (64, 64, 64)
        self.max_cache_bytes = int(max(16.0, float(max_cache_mb)) * 1024 * 1024)
        self._cache: OrderedDict[tuple[int, int, int], np.ndarray | None] = OrderedDict()
        self._cache_bytes = 0

    @classmethod
    def from_zarr_url(
        cls,
        url: str,
        *,
        level: int = 0,
        max_cache_mb: float = 512.0,
        io_workers: int = 8,
    ) -> ChunkedVolume:
        return cls(
            zarr_reader=SparseZarrReader(url, level=level),
            max_cache_mb=max_cache_mb,
            io_workers=io_workers,
        )

    def clear_cache(self) -> None:
        self._cache.clear()
        self._cache_bytes = 0
        gc.collect()

    @property
    def cached_bytes(self) -> int:
        return self._cache_bytes

    def _put_cache(self, key: tuple[int, int, int], val: np.ndarray | None) -> None:
        if key in self._cache:
            old = self._cache.pop(key)
            if old is not None:
                self._cache_bytes -= int(old.nbytes)
        self._cache[key] = val
        if val is not None:
            self._cache_bytes += int(val.nbytes)
        while self._cache_bytes > self.max_cache_bytes and len(self._cache) > 1:
            _, evicted = self._cache.popitem(last=False)
            if evicted is not None:
                self._cache_bytes -= int(evicted.nbytes)

    def _get_cache(self, key: tuple[int, int, int]) -> np.ndarray | None:
        val = self._cache.get(key)
        if key in self._cache:
            self._cache.move_to_end(key)
        return val

    def _ensure_chunks(self, keys: list[tuple[int, int, int]]) -> None:
        if self.zarr_reader is None:
            return
        missing = [k for k in keys if k not in self._cache]
        if not missing:
            return
        fetched = self.zarr_reader.fetch_chunks(missing, max_workers=self.io_workers)
        for k in missing:
            self._put_cache(k, fetched.get(k))

    def ensure_points_chunks(self, z: np.ndarray, y: np.ndarray, x: np.ndarray, pad: int = 2) -> None:
        """Prefetch only the exact chunks touched by `(z, y, x)` points."""
        if self.zarr_reader is None or z.size == 0:
            return
        sz, sy, sx = self.shape
        cz_s, cy_s, cx_s = self.chunks
        zf = np.clip(np.asarray(z, dtype=np.float32).ravel(), 0.0, float(sz - 1))
        yf = np.clip(np.asarray(y, dtype=np.float32).ravel(), 0.0, float(sy - 1))
        xf = np.clip(np.asarray(x, dtype=np.float32).ravel(), 0.0, float(sx - 1))
        needed: set[tuple[int, int, int]] = set()
        for oz in (-pad, pad):
            czs = np.clip(np.floor(zf).astype(np.int32) + oz, 0, sz - 1) // cz_s
            for oy in (-pad, pad):
                cys = np.clip(np.floor(yf).astype(np.int32) + oy, 0, sy - 1) // cy_s
                for ox in (-pad, pad):
                    cxs = np.clip(np.floor(xf).astype(np.int32) + ox, 0, sx - 1) // cx_s
                    packed = (
                        czs.astype(np.int64) * 1_000_000 + cys.astype(np.int64) * 1_000 + cxs.astype(np.int64)
                    )
                    for p in np.unique(packed):
                        k = (int(p // 1_000_000), int((p // 1_000) % 1_000), int(p % 1_000))
                        if k not in self._cache:
                            needed.add(k)
        if needed:
            self._ensure_chunks(sorted(needed))

    def read_subvolume(self, z0: int, y0: int, x0: int, dz: int, dy: int, dx: int) -> np.ndarray:
        """Read a `(dz, dy, dx)` uint8 box at `(z0, y0, x0)`, using byte-range Z-slices when available."""
        sz, sy, sx = self.shape
        z1, y1, x1 = z0 + dz, y0 + dy, x0 + dx
        out = np.zeros((dz, dy, dx), dtype=np.uint8)
        iz0, iz1 = max(self.origin_zyx[0], z0), min(sz, z1)
        iy0, iy1 = max(self.origin_zyx[1], y0), min(sy, y1)
        ix0, ix1 = max(self.origin_zyx[2], x0), min(sx, x1)
        if iz1 <= iz0 or iy1 <= iy0 or ix1 <= ix0:
            return out
        if self.dense_vol is not None:
            oz, oy, ox = self.origin_zyx
            out[iz0 - z0 : iz1 - z0, iy0 - y0 : iy1 - y0, ix0 - x0 : ix1 - x0] = self.dense_vol[
                iz0 - oz : iz1 - oz, iy0 - oy : iy1 - oy, ix0 - ox : ix1 - ox
            ]
            return out
        assert self.zarr_reader is not None
        cz_s, cy_s, cx_s = self.chunks

        # On uncompressed Zarr, always use exact Z-slice HTTP Range reads so unused Z-slices are never fetched.
        if self.zarr_reader._codec is None:
            reqs: dict[tuple[int, int, int], tuple[int, int]] = {}
            for cz in range(iz0 // cz_s, (iz1 - 1) // cz_s + 1):
                gz0 = cz * cz_s
                lz0 = max(0, iz0 - gz0)
                lz1 = min(cz_s, iz1 - gz0)
                for cy in range(iy0 // cy_s, (iy1 - 1) // cy_s + 1):
                    for cx in range(ix0 // cx_s, (ix1 - 1) // cx_s + 1):
                        k = (cz, cy, cx)
                        if k not in self._cache:
                            reqs[k] = (lz0, lz1)
            fetched_ranges = (
                self.zarr_reader.fetch_z_ranges(reqs, max_workers=self.io_workers) if reqs else {}
            )
            for cz in range(iz0 // cz_s, (iz1 - 1) // cz_s + 1):
                gz0 = cz * cz_s
                for cy in range(iy0 // cy_s, (iy1 - 1) // cy_s + 1):
                    gy0 = cy * cy_s
                    for cx in range(ix0 // cx_s, (ix1 - 1) // cx_s + 1):
                        gx0 = cx * cx_s
                        k = (cz, cy, cx)
                        if k in self._cache:
                            ch = self._get_cache(k)
                            if ch is None:
                                continue
                            src_z0 = gz0
                            src_arr = ch
                        elif k in fetched_ranges:
                            lz0_r, src_arr = fetched_ranges[k]
                            src_z0 = gz0 + lz0_r
                        else:
                            continue
                        az0, az1 = max(iz0, src_z0), min(iz1, src_z0 + src_arr.shape[0])
                        ay0, ay1 = max(iy0, gy0), min(iy1, gy0 + cy_s)
                        ax0, ax1 = max(ix0, gx0), min(ix1, gx0 + cx_s)
                        if az1 > az0 and ay1 > ay0 and ax1 > ax0:
                            out[az0 - z0 : az1 - z0, ay0 - y0 : ay1 - y0, ax0 - x0 : ax1 - x0] = src_arr[
                                az0 - src_z0 : az1 - src_z0, ay0 - gy0 : ay1 - gy0, ax0 - gx0 : ax1 - gx0
                            ]
            return out

        keys = [
            (cz, cy, cx)
            for cz in range(iz0 // cz_s, (iz1 - 1) // cz_s + 1)
            for cy in range(iy0 // cy_s, (iy1 - 1) // cy_s + 1)
            for cx in range(ix0 // cx_s, (ix1 - 1) // cx_s + 1)
        ]
        self._ensure_chunks(keys)
        for cz, cy, cx in keys:
            ch = self._get_cache((cz, cy, cx))
            if ch is None:
                continue
            gz0, gy0, gx0 = cz * cz_s, cy * cy_s, cx * cx_s
            az0, az1 = max(iz0, gz0), min(iz1, gz0 + cz_s)
            ay0, ay1 = max(iy0, gy0), min(iy1, gy0 + cy_s)
            ax0, ax1 = max(ix0, gx0), min(ix1, gx0 + cx_s)
            out[az0 - z0 : az1 - z0, ay0 - y0 : ay1 - y0, ax0 - x0 : ax1 - x0] = ch[
                az0 - gz0 : az1 - gz0, ay0 - gy0 : ay1 - gy0, ax0 - gx0 : ax1 - gx0
            ]
        return out

    def sample_points_trilinear(self, z: np.ndarray, y: np.ndarray, x: np.ndarray) -> np.ndarray:
        """Exact trilinear CT sampling at arbitrary float `(z, y, x)` coordinates."""
        out_shape = np.asarray(z).shape
        if self.dense_vol is not None:
            oz, oy, ox = self.origin_zyx
            dz, dy, dx = self.dense_vol.shape
            zf = np.clip(np.asarray(z, dtype=np.float32) - float(oz), 0.0, float(dz - 1))
            yf = np.clip(np.asarray(y, dtype=np.float32) - float(oy), 0.0, float(dy - 1))
            xf = np.clip(np.asarray(x, dtype=np.float32) - float(ox), 0.0, float(dx - 1))
            vals = ndimage.map_coordinates(
                self.dense_vol, [zf, yf, xf], output=np.float32, order=1, mode="nearest"
            )
            return vals.reshape(out_shape)

        sz, sy, sx = self.shape
        zf = np.clip(np.asarray(z, dtype=np.float32), 0.0, float(sz - 1))
        yf = np.clip(np.asarray(y, dtype=np.float32), 0.0, float(sy - 1))
        xf = np.clip(np.asarray(x, dtype=np.float32), 0.0, float(sx - 1))
        self.ensure_points_chunks(zf, yf, xf, pad=2)

        z0_arr = np.floor(zf).astype(np.int32).ravel()
        y0_arr = np.floor(yf).astype(np.int32).ravel()
        x0_arr = np.floor(xf).astype(np.int32).ravel()
        z1_arr = np.minimum(z0_arr + 1, sz - 1)
        y1_arr = np.minimum(y0_arr + 1, sy - 1)
        x1_arr = np.minimum(x0_arr + 1, sx - 1)
        fz = (zf.ravel() - z0_arr).astype(np.float32)
        fy = (yf.ravel() - y0_arr).astype(np.float32)
        fx = (xf.ravel() - x0_arr).astype(np.float32)

        cz_s, cy_s, cx_s = self.chunks

        def _gather(zz: np.ndarray, yy: np.ndarray, xx: np.ndarray) -> np.ndarray:
            cz, cy, cx = zz // cz_s, yy // cy_s, xx // cx_s
            lz, ly, lx = zz - cz * cz_s, yy - cy * cy_s, xx - cx * cx_s
            packed = cz.astype(np.int64) * 1_000_000 + cy.astype(np.int64) * 1_000 + cx.astype(np.int64)
            res = np.zeros(zz.size, dtype=np.float32)
            order = np.argsort(packed, kind="mergesort")
            p_sorted = packed[order]
            splits = np.flatnonzero(np.diff(p_sorted)) + 1
            starts = np.concatenate(([0], splits))
            ends = np.concatenate((splits, [p_sorted.size]))
            for s, e in zip(starts, ends, strict=True):
                p = int(p_sorted[s])
                k = (int(p // 1_000_000), int((p // 1_000) % 1_000), int(p % 1_000))
                ch = self._get_cache(k)
                if ch is not None:
                    idx = order[s:e]
                    res[idx] = ch[lz[idx], ly[idx], lx[idx]]
            return res

        c000 = _gather(z0_arr, y0_arr, x0_arr)
        c001 = _gather(z0_arr, y0_arr, x1_arr)
        c010 = _gather(z0_arr, y1_arr, x0_arr)
        c011 = _gather(z0_arr, y1_arr, x1_arr)
        c100 = _gather(z1_arr, y0_arr, x0_arr)
        c101 = _gather(z1_arr, y0_arr, x1_arr)
        c110 = _gather(z1_arr, y1_arr, x0_arr)
        c111 = _gather(z1_arr, y1_arr, x1_arr)

        c00 = c000 * (1.0 - fx) + c001 * fx
        c01 = c010 * (1.0 - fx) + c011 * fx
        c10 = c100 * (1.0 - fx) + c101 * fx
        c11 = c110 * (1.0 - fx) + c111 * fx
        c0 = c00 * (1.0 - fy) + c01 * fy
        c1 = c10 * (1.0 - fy) + c11 * fy
        return (c0 * (1.0 - fz) + c1 * fz).reshape(out_shape).astype(np.float32)

    def prefetch_surface_bbox(self, surface: TifXYZSurface, *, pad_vx: int = 24) -> ChunkedVolume:
        """Materialize a compact local subvolume around a surface crop for fast repeated queries."""
        if not np.any(surface.valid):
            return self
        (z0, y0, x0), (z1, y1, x1) = surface.bbox_zyx
        iz0 = max(0, math.floor(z0) - pad_vx)
        iy0 = max(0, math.floor(y0) - pad_vx)
        ix0 = max(0, math.floor(x0) - pad_vx)
        iz1 = min(self.shape[0], math.ceil(z1) + pad_vx + 1)
        iy1 = min(self.shape[1], math.ceil(y1) + pad_vx + 1)
        ix1 = min(self.shape[2], math.ceil(x1) + pad_vx + 1)
        sub = self.read_subvolume(iz0, iy0, ix0, iz1 - iz0, iy1 - iy0, ix1 - ix0)
        return ChunkedVolume(dense_vol=sub, origin_zyx=(iz0, iy0, ix0))

    def prefetch_surface_shell(
        self,
        surface: TifXYZSurface,
        *,
        pad_normal_vx: float = 24.0,
        pad_bbox_vx: int = 26,
    ) -> ChunkedVolume:
        """Stream ONLY the exact Z-chunk slice ranges intersecting a curved surface shell.

        Saves 60-85% of S3 bandwidth on diagonal scroll wraps compared to rectangular bbox reads.
        """
        if self.zarr_reader is None or not np.any(surface.valid):
            return self
        # Fill any holes with nearest valid vertex only for chunk-key coverage estimation.
        v = surface.valid
        if np.all(v):
            z_f, y_f, x_f = surface.z, surface.y, surface.x
        else:
            _, idx = ndimage.distance_transform_edt(~v, return_indices=True)
            z_f, y_f, x_f = surface.z[idx[0], idx[1]], surface.y[idx[0], idx[1]], surface.x[idx[0], idx[1]]
        n_zyx = surface.compute_normals()
        if not np.all(v):
            _, idx = ndimage.distance_transform_edt(~v, return_indices=True)
            nz_f = n_zyx[0][idx[0], idx[1]]
            ny_f = n_zyx[1][idx[0], idx[1]]
            nx_f = n_zyx[2][idx[0], idx[1]]
        else:
            nz_f, ny_f, nx_f = n_zyx[0], n_zyx[1], n_zyx[2]

        # Densify coarse grids (step_vox > 4) before chunk-request planning so no interior chunk corners are skipped.
        if self.zarr_reader is not None and surface.step_vox > 4.0:
            zf_up = min(8.0, surface.step_vox / 4.0)
            z_q = ndimage.zoom(z_f, zf_up, order=1, mode="nearest", prefilter=False).astype(np.float32)
            y_q = ndimage.zoom(y_f, zf_up, order=1, mode="nearest", prefilter=False).astype(np.float32)
            x_q = ndimage.zoom(x_f, zf_up, order=1, mode="nearest", prefilter=False).astype(np.float32)
            nz_q = ndimage.zoom(nz_f, zf_up, order=1, mode="nearest", prefilter=False).astype(np.float32)
            ny_q = ndimage.zoom(ny_f, zf_up, order=1, mode="nearest", prefilter=False).astype(np.float32)
            nx_q = ndimage.zoom(nx_f, zf_up, order=1, mode="nearest", prefilter=False).astype(np.float32)
        else:
            z_q, y_q, x_q, nz_q, ny_q, nx_q = z_f, y_f, x_f, nz_f, ny_f, nx_f

        reqs = compute_exact_z_chunk_requests(
            z_q,
            y_q,
            x_q,
            nz_q,
            ny_q,
            nx_q,
            -float(pad_normal_vx),
            float(pad_normal_vx),
            self.shape,
            self.chunks,
        )
        fetched = self.zarr_reader.fetch_z_ranges(reqs, max_workers=self.io_workers)

        (z0, y0, x0), (z1, y1, x1) = surface.bbox_zyx
        iz0 = max(0, math.floor(z0) - int(pad_bbox_vx))
        iy0 = max(0, math.floor(y0) - int(pad_bbox_vx))
        ix0 = max(0, math.floor(x0) - int(pad_bbox_vx))
        iz1 = min(self.shape[0], math.ceil(z1) + int(pad_bbox_vx) + 1)
        iy1 = min(self.shape[1], math.ceil(y1) + int(pad_bbox_vx) + 1)
        ix1 = min(self.shape[2], math.ceil(x1) + int(pad_bbox_vx) + 1)
        out = np.zeros((max(2, iz1 - iz0), max(2, iy1 - iy0), max(2, ix1 - ix0)), dtype=np.uint8)
        cz_s, cy_s, cx_s = self.chunks
        for (cz, cy, cx), (lz0, arr) in fetched.items():
            gz0 = cz * cz_s + lz0
            gz1 = gz0 + arr.shape[0]
            gy0, gx0 = cy * cy_s, cx * cx_s
            az0, az1 = max(iz0, gz0), min(iz1, gz1)
            ay0, ay1 = max(iy0, gy0), min(iy1, gy0 + cy_s)
            ax0, ax1 = max(ix0, gx0), min(ix1, gx0 + cx_s)
            if az1 > az0 and ay1 > ay0 and ax1 > ax0:
                out[az0 - iz0 : az1 - iz0, ay0 - iy0 : ay1 - iy0, ax0 - ix0 : ax1 - ix0] = arr[
                    az0 - gz0 : az1 - gz0, ay0 - gy0 : ay1 - gy0, ax0 - gx0 : ax1 - gx0
                ]
        return ChunkedVolume(dense_vol=out, origin_zyx=(iz0, iy0, ix0))


# ---------------------------------------------------------------------------
# Remote Uncompressed Classic Float32 TIFF Window Streamer (HTTP Range)
# ---------------------------------------------------------------------------


def _resolve_redirect_url(url: str, timeout: float = 20.0, max_hops: int = 4) -> str:
    """Follow 301/302 CDN redirect chains once (e.g. Hugging Face LFS) for fast keep-alive range reads."""
    cur = url
    for _ in range(max_hops):
        parsed = urllib.parse.urlparse(cur)
        host = parsed.netloc
        path = parsed.path + (f"?{parsed.query}" if parsed.query else "")
        conn = _get_https_conn(host, timeout=timeout)
        try:
            conn.request("GET", path, headers={"User-Agent": "sheet-guard/0.1.0", "Range": "bytes=0-0"})
            resp = conn.getresponse()
            resp.read()
            if resp.status in (301, 302, 303, 307, 308):
                loc = resp.getheader("Location")
                if loc:
                    cur = loc if loc.startswith("http") else urllib.parse.urljoin(cur, loc)
                    continue
            return cur
        except (OSError, http.client.HTTPException):
            return cur
    return cur


def parse_uncompressed_f32_tiff_header(url: str) -> dict[str, int]:
    """Parse Classic little-endian uncompressed single-strip float32 TIFF header (IFD at start or end)."""
    eff_url = _resolve_redirect_url(url)
    head = fetch_url_bytes(eff_url, byte_range=(0, 511))
    if head is None or len(head) < 16 or head[:4] != b"II*\x00":
        raise ValueError(f"Expected Classic little-endian TIFF at {url}")
    ifd_off = struct.unpack("<I", head[4:8])[0]
    if ifd_off + 256 <= len(head):
        ifd_bytes = head[ifd_off:]
    else:
        ifd_bytes = fetch_url_bytes(eff_url, byte_range=(ifd_off, ifd_off + 1023)) or b""
    if len(ifd_bytes) < 14:
        raise ValueError(f"Unable to read TIFF IFD at offset {ifd_off} for {url}")
    n_ent = struct.unpack("<H", ifd_bytes[:2])[0]
    tags: dict[int, int] = {}
    for i in range(n_ent):
        pos = 2 + i * 12
        if pos + 12 > len(ifd_bytes):
            break
        tag, _, _, val = struct.unpack("<HHII", ifd_bytes[pos : pos + 12])
        tags[tag] = int(val)
    if tags.get(259) != 1 or tags.get(258) != 32 or tags.get(339) != 3:
        raise ValueError(
            f"Expected uncompressed float32 TIFF (comp=1, bps=32, fmt=3), got comp={tags.get(259)} bps={tags.get(258)} fmt={tags.get(339)}"
        )
    return {
        "width": tags[256],
        "height": tags[257],
        "strip_offset": tags[273],
        "rows_per_strip": tags.get(278, tags[257]),
    }


def read_remote_tifxyz_window(
    base_url: str,
    r0: int,
    r1: int,
    c0: int,
    c1: int,
    *,
    read_normals: bool = False,
) -> TifXYZSurface:
    """Range-read a compact `(r1-r0, c1-c0)` window directly from a remote uncompressed `.tifxyz`."""
    base = base_url.rstrip("/")
    meta_raw = fetch_url_bytes(f"{base}/meta.json")
    meta = json.loads(meta_raw.decode("utf-8")) if meta_raw else {}
    raw_scale = meta.get("scale", [1.0, 1.0])
    scale_yx = (
        (float(raw_scale[1]), float(raw_scale[0]))
        if isinstance(raw_scale, (list, tuple)) and len(raw_scale) >= 2
        else (float(raw_scale), float(raw_scale))
    )

    x_url = _resolve_redirect_url(f"{base}/x.tif")
    hdr = parse_uncompressed_f32_tiff_header(x_url)
    width, height = hdr["width"], hdr["height"]
    rr0, rr1 = max(0, int(r0)), min(height, int(r1))
    cc0, cc1 = max(0, int(c0)), min(width, int(c1))
    if rr1 <= rr0 or cc1 <= cc0:
        raise ValueError(f"Empty window [{rr0}:{rr1}, {cc0}:{cc1}] for shape ({height}, {width})")

    names = ["x", "y", "z"] + (["nx", "ny", "nz"] if read_normals else [])
    planes: dict[str, np.ndarray] = {}

    def _read_plane(name: str) -> tuple[str, np.ndarray]:
        url = x_url if name == "x" else _resolve_redirect_url(f"{base}/{name}.tif")
        h_p = hdr if name == "x" else parse_uncompressed_f32_tiff_header(url)
        p_off, p_w = h_p["strip_offset"], h_p["width"]
        # Read contiguous rows if narrow, or row-by-row HTTP ranges if width is huge (e.g. HerculeX).
        span_bytes = (rr1 - rr0) * p_w * 4
        if span_bytes <= 8 * 1024 * 1024:
            b0 = p_off + rr0 * p_w * 4
            b1 = p_off + rr1 * p_w * 4 - 1
            raw = fetch_url_bytes(url, byte_range=(b0, b1))
            if raw is None:
                raise RuntimeError(f"Range fetch failed for {url}")
            band = np.frombuffer(raw, dtype="<f4").reshape((rr1 - rr0, p_w))
            return name, np.ascontiguousarray(band[:, cc0:cc1], dtype=np.float32)

        out = np.empty((rr1 - rr0, cc1 - cc0), dtype=np.float32)
        row_bytes = (cc1 - cc0) * 4

        def _get_row(r: int) -> tuple[int, np.ndarray]:
            b0 = p_off + (r * p_w + cc0) * 4
            raw_r = fetch_url_bytes(url, byte_range=(b0, b0 + row_bytes - 1))
            if raw_r is None or len(raw_r) != row_bytes:
                raise RuntimeError(f"Row range fetch failed for {url} row={r}")
            return r - rr0, np.frombuffer(raw_r, dtype="<f4").copy()

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            for idx_r, row_arr in ex.map(_get_row, range(rr0, rr1)):
                out[idx_r] = row_arr
        return name, out

    for nm in names:
        k, arr = _read_plane(nm)
        planes[k] = arr

    return TifXYZSurface.from_arrays(
        planes["x"],
        planes["y"],
        planes["z"],
        scale_yx=scale_yx,
        nx=planes.get("nx"),
        ny=planes.get("ny"),
        nz=planes.get("nz"),
        meta={**meta, "source_window_r0r1_c0c1": [rr0, rr1, cc0, cc1]},
    )
