"""Pure-physics single-patch sheet-switch detection (zero ML weights, CPU-only).

Combines two complementary first-principles detectors that target BOTH abrupt and gradual
cross-layer sheet switches in `.tifxyz` surfaces:

1. Pure-Geometry Mode (`detect_sheet_switches_geometry`, offline, ~8 ms/patch):
   - Multi-scale Bipolar Curvature Inflection Dipole (`w = 1, 2, 3`): exact zero on circular
     cylinders and symmetric folds/creases, maximal at S-ramp wrap transitions, with
     self-estimated scroll ruling-axis weighting.
   - Minor Principal Curvature `|k_2|` (Gauss non-developability): exact zero on any
     developable surface (cylinder, cone, crease, hairpin fold); spikes on localized wrap tears.
   - Parallel-Flank Excess Midpoint Normal Tilt (`dot(n_L, n_R) > 0.90`).
   - Monotonic Parallel-Flank Ramp Integral (`L = 2, 3, 5`): detects gradual multi-step ramps
     along the scroll's ruling axis whose steps move coherently across the shared flank normal.
   - Local patch-roughness self-calibration so tightly crumpled inner turns do not flood false
     alarms while smooth outer turns keep full sensitivity.

2. Pure-CT Lamellar Sonogram Flow Mode (`detect_sheet_switches_ct`, zero ML / zero external preds):
   - Stage 1: Multi-scale per-axis self-calibrated geometry proposes high-recall candidate peaks.
   - Stage 2: Samples raw public OME-Zarr CT along curvilinear `(s, t)` cross-sections
     (center strip + 2 immediate parallel neighbors) via minimal Z-slice HTTP range requests
     (RAM-only, zero disk cache). Computes 3-parallel-strip coherent 2D lamellar optical flow
     `m(s) = -sum(I_s I_t) / sum(I_t^2)` integrated over 1-step (`20 vx`) and 2-step (`40 vx`)
     windows. On clean wraps (even curved, folded, or cracked), CT laminae run horizontally
     (`flow ~ 0`); across both abrupt and gradual switches, all neighboring laminae tilt
     diagonally across `t = 0` (`flow >= 4.5-6.4 vx`).
"""

from __future__ import annotations

import concurrent.futures
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy import ndimage

from sheet_guard.io_tifxyz import ChunkedVolume, TifXYZSurface, fetch_url_bytes

DEFAULT_PARIS4_L3_ZARR = (
    "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
    "PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr"
)


@dataclass(frozen=True)
class SwitchDetectConfig:
    """Frozen physics-calibrated configuration for `sheet-guard v0.2.0` switch detection.

    Thresholds were calibrated strictly on SwitchBench-natural v0 (75 patches) before any
    evaluation on the held-out v1-added subset (162 patches).
    """

    # Pure-geometry standalone operating point (0.279 FA/100mm on v0)
    geom_threshold: float = 1.03
    geom_nms_radius: int = 2
    bg_sigma: float = 8.0

    # Stage-1 high-recall proposal settings for CT Sonogram verification
    prop_threshold: float = 1.00
    prop_min_per_patch: int = 3
    prop_max_per_patch: int = 30
    prop_nms_radius: int = 3

    # Stage-2 3-strip CT Lamellar Sonogram Flow settings (in surface coordinate voxels)
    sonogram_span_steps: int = 2
    sonogram_ds_vx: float = 4.0
    sonogram_half_t_vx: float = 20.0
    min_lamellar_contrast: float = 12.0
    ct_st1_scale_vx: float = 4.2
    ct_st2_scale_vx: float = 6.0
    ct_geom_fallback_scale: float = 1.20
    ct_threshold: float = 1.07
    pure_ct_only: bool = False


@dataclass
class SwitchAlarm:
    """Single detected sheet-switch location with interpretable physical diagnostics."""

    row: int
    col: int
    xyz: tuple[float, float, float]
    score: float
    geom_score: float
    son3_st1_vx: float | None = None
    son3_st2_vx: float | None = None
    lamellar_contrast: float | None = None
    trigger: str = "geometry"


@dataclass
class SwitchDetectReport:
    """Per-patch sheet-switch detection output and telemetry."""

    mode: str
    alarms: list[SwitchAlarm] = field(default_factory=list)
    candidates_evaluated: int = 0
    bytes_streamed: int = 0
    elapsed_s: float = 0.0

    def to_xyz_list(self) -> list[list[float]]:
        return [[a.xyz[0], a.xyz[1], a.xyz[2]] for a in self.alarms]

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "num_alarms": len(self.alarms),
            "candidates_evaluated": self.candidates_evaluated,
            "bytes_streamed": self.bytes_streamed,
            "elapsed_s": round(self.elapsed_s, 4),
            "alarms": [
                {
                    "row": a.row,
                    "col": a.col,
                    "xyz": [round(v, 2) for v in a.xyz],
                    "score": round(a.score, 4),
                    "geom_score": round(a.geom_score, 4),
                    "son3_st1_vx": round(a.son3_st1_vx, 3) if a.son3_st1_vx is not None else None,
                    "son3_st2_vx": round(a.son3_st2_vx, 3) if a.son3_st2_vx is not None else None,
                    "lamellar_contrast": round(a.lamellar_contrast, 2)
                    if a.lamellar_contrast is not None
                    else None,
                    "trigger": a.trigger,
                }
                for a in self.alarms
            ],
        }


# ---------------------------------------------------------------------------
# Differential-Geometry Primitives (Pure NumPy + SciPy, Zero CT, Zero ML)
# ---------------------------------------------------------------------------


def _surface_to_nan_xyz(surface: TifXYZSurface) -> np.ndarray:
    """Convert `TifXYZSurface` to `(H, W, 3)` float64 `(x, y, z)` with `NaN` on invalid vertices."""
    pts = np.stack([surface.x, surface.y, surface.z], axis=-1).astype(np.float64, copy=True)
    pts[~surface.valid] = np.nan
    return pts


def _grid_unit_normals(pts: np.ndarray, stride: int = 1) -> np.ndarray:
    """Central-difference unit normals `(H, W, 3)` with one-sided fallback."""
    h, w, _ = pts.shape
    d = int(stride)
    du = np.full_like(pts, np.nan)
    dv = np.full_like(pts, np.nan)
    if w > 2 * d:
        du[:, d:-d] = pts[:, 2 * d :] - pts[:, : -2 * d]
    if w > d:
        fwd = pts[:, d:] - pts[:, :-d]
        du[:, :-d] = np.where(np.isnan(du[:, :-d]), fwd, du[:, :-d])
        du[:, d:] = np.where(np.isnan(du[:, d:]), fwd, du[:, d:])
    if h > 2 * d:
        dv[d:-d, :] = pts[2 * d :, :] - pts[: -2 * d, :]
    if h > d:
        fwd = pts[d:, :] - pts[:-d, :]
        dv[:-d, :] = np.where(np.isnan(dv[:-d, :]), fwd, dv[:-d, :])
        dv[d:, :] = np.where(np.isnan(dv[d:, :]), fwd, dv[d:, :])
    n = np.cross(du, dv)
    nm = np.linalg.norm(n, axis=-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        n = n / nm
    n[~np.isfinite(n).all(-1)] = np.nan
    return n


def _estimate_ruling_axis(normals: np.ndarray) -> np.ndarray | None:
    """Robustly estimate the patch's cylindrical ruling axis (min eigenvector of `E[n n^T]`)."""
    pts = normals[np.isfinite(normals).all(-1)]
    if len(pts) < 16:
        return None
    cov = (pts.T @ pts) / len(pts)
    _, evecs = np.linalg.eigh(cov)
    axis = evecs[:, 0]
    proj = np.abs(pts @ axis)
    keep = proj <= np.percentile(proj, 80.0)
    if int(keep.sum()) >= 12:
        p2 = pts[keep]
        evals2, evecs2 = np.linalg.eigh((p2.T @ p2) / len(p2))
        if float(evals2[0]) > 0.15:
            return None
        axis = evecs2[:, 0]
    return axis


def _minor_principal_curvature(pts: np.ndarray, stride: int = 2) -> np.ndarray:
    """Compute minor principal curvature `|k_2| * 100` (exact zero on developable cylinders/folds)."""
    h, w, _ = pts.shape
    d = int(stride)
    out = np.zeros((h, w), dtype=np.float64)
    if h <= 2 * d or w <= 2 * d:
        return out

    pu = (pts[d : h - d, 2 * d :] - pts[d : h - d, : -2 * d]) / (2.0 * d)
    pv = (pts[2 * d :, d : w - d] - pts[: -2 * d, d : w - d]) / (2.0 * d)
    puu = (pts[d : h - d, 2 * d :] - 2.0 * pts[d : h - d, d : w - d] + pts[d : h - d, : -2 * d]) / (d * d)
    pvv = (pts[2 * d :, d : w - d] - 2.0 * pts[d : h - d, d : w - d] + pts[: -2 * d, d : w - d]) / (d * d)
    puv = (
        pts[2 * d :, 2 * d :] - pts[2 * d :, : -2 * d] - pts[: -2 * d, 2 * d :] + pts[: -2 * d, : -2 * d]
    ) / (4.0 * d * d)

    n = np.cross(pu, pv)
    nm = np.linalg.norm(n, axis=-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        n_hat = n / nm

    e_f = np.sum(pu * pu, axis=-1)
    f_f = np.sum(pu * pv, axis=-1)
    g_f = np.sum(pv * pv, axis=-1)
    det_i = e_f * g_f - f_f * f_f

    l_f = np.sum(puu * n_hat, axis=-1)
    m_f = np.sum(puv * n_hat, axis=-1)
    n_f = np.sum(pvv * n_hat, axis=-1)
    det_ii = l_f * n_f - m_f * m_f

    ok = np.isfinite(det_i) & np.isfinite(det_ii) & (det_i > 1e-4)
    with np.errstate(invalid="ignore", divide="ignore"):
        k_gauss = np.where(ok, det_ii / det_i, 0.0)
        h_mean = np.where(ok, (e_f * n_f - 2.0 * f_f * m_f + g_f * l_f) / (2.0 * det_i), 0.0)
        sdisc = np.sqrt(np.maximum(h_mean * h_mean - k_gauss, 0.0))
        abs_k2 = np.minimum(np.abs(h_mean + sdisc), np.abs(h_mean - sdisc))
    out[d : h - d, d : w - d] = np.where(ok, abs_k2 * 100.0, 0.0)
    return out


def _local_self_norm(arr: np.ndarray, valid: np.ndarray, floor: float, bg_sigma: float = 8.0) -> np.ndarray:
    """Self-calibrate a cue map against each patch's local robust roughness baseline."""
    v = valid & np.isfinite(arr)
    if not np.any(v):
        return np.zeros_like(arr)
    vals = arr[v]
    p75 = float(np.percentile(vals, 75.0))
    p90 = float(np.percentile(vals, 90.0))
    p95 = float(np.percentile(vals, 95.0))
    clipped = np.where(v, np.minimum(arr, p95), 0.0)
    den = ndimage.gaussian_filter(v.astype(np.float64), sigma=bg_sigma, mode="nearest")
    num = ndimage.gaussian_filter(clipped, sigma=bg_sigma, mode="nearest")
    bg = np.where(den > 0.2, num / np.maximum(den, 1e-6), p75)
    scale = np.maximum(floor, np.maximum(0.5 * p90, 2.2 * bg))
    return np.where(v, arr / scale, 0.0)


def compute_geometry_switch_maps(
    surface: TifXYZSurface,
    *,
    config: SwitchDetectConfig | None = None,
) -> dict[str, np.ndarray]:
    """Compute self-calibrated pure-geometry switch score maps and proposal axis metadata."""
    cfg = config or SwitchDetectConfig()
    pts = _surface_to_nan_xyz(surface)
    valid = np.isfinite(pts).all(-1)
    h, w = valid.shape
    normals = _grid_unit_normals(pts, stride=1)
    axis_vec = _estimate_ruling_axis(normals)

    k2_sn = _local_self_norm(
        _minor_principal_curvature(pts, stride=2), valid, floor=0.20, bg_sigma=cfg.bg_sigma
    )

    dip_ax = {wd: [np.zeros((h, w)), np.zeros((h, w))] for wd in (1, 2, 3)}
    axdip_ax = {wd: [np.zeros((h, w)), np.zeros((h, w))] for wd in (1, 2, 3)}
    tiltex_ax = [np.zeros((h, w)), np.zeros((h, w))]
    mono_ax = {lg: [np.zeros((h, w)), np.zeros((h, w))] for lg in (2, 3, 5)}
    monoax_ax = {lg: [np.zeros((h, w)), np.zeros((h, w))] for lg in (2, 3, 5)}

    for ax in (0, 1):
        dim = h if ax == 0 else w
        seam_sz = (1, 3) if ax == 0 else (3, 1)

        # 1. Multi-scale Bipolar Curvature Inflection Dipole (w=1, 2, 3)
        if dim >= 5:
            if ax == 1:
                p2 = pts[:, 2:] - 2.0 * pts[:, 1:-1] + pts[:, :-2]
                dp2 = pts[:, 2:] - pts[:, :-2]
                kap = np.sum(p2 * normals[:, 1:-1], axis=-1)
                sl_k = (slice(None), slice(1, w - 1))
            else:
                p2 = pts[2:, :] - 2.0 * pts[1:-1, :] + pts[:-2, :]
                dp2 = pts[2:, :] - pts[:-2, :]
                kap = np.sum(p2 * normals[1:-1, :], axis=-1)
                sl_k = (slice(1, h - 1), slice(None))
            ok_k = np.isfinite(kap) & np.isfinite(dp2).all(-1)
            kap0 = np.where(ok_k, kap, 0.0)
            if axis_vec is not None:
                ac = np.abs(np.sum(dp2 * axis_vec[None, None, :], axis=-1)) / np.maximum(
                    np.linalg.norm(dp2, axis=-1), 1e-6
                )
                ax_w = 0.35 + 0.65 * np.nan_to_num(ac, nan=0.0)
            else:
                ax_w = np.ones_like(kap0)

            for wd in (1, 2, 3):
                if dim > 2 * wd + 3:
                    ker = np.zeros(2 * wd + 1)
                    ker[:wd] = -1.0
                    ker[wd + 1 :] = 1.0
                    k_left = ndimage.convolve1d(
                        kap0, (ker < 0).astype(float), axis=ax, mode="constant", cval=0.0
                    )
                    k_right = ndimage.convolve1d(
                        kap0, (ker > 0).astype(float), axis=ax, mode="constant", cval=0.0
                    )
                    bip = np.where(
                        (k_left * k_right) < 0.0,
                        np.minimum(np.abs(k_left), np.abs(k_right)) * np.sign(k_right - k_left),
                        0.0,
                    )
                    cnt = ndimage.convolve1d(
                        ok_k.astype(float), np.ones(2 * wd + 1), axis=ax, mode="constant", cval=0.0
                    )
                    bip = np.where(cnt >= 2 * wd + 0.5, bip, 0.0)
                    coh = np.abs(ndimage.uniform_filter(bip, size=seam_sz, mode="constant", cval=0.0))
                    dip_ax[wd][ax][sl_k] = coh
                    axdip_ax[wd][ax][sl_k] = coh * ax_w

        # 2. Parallel-Flank Excess Midpoint Normal Tilt (w=2, signed dot(nL, nR) > 0.90)
        off = 3
        if dim > 2 * off + 1:
            if ax == 1:
                n_l, n_r, n_m = normals[:, : -2 * off], normals[:, 2 * off :], normals[:, off : w - off]
                p_l, p_r = pts[:, : -2 * off], pts[:, 2 * off :]
                p_inl, p_inr = pts[:, off - 2 : w - off - 2], pts[:, off + 2 : w - off + 2]
                sl_t = (slice(None), slice(off, w - off))
            else:
                n_l, n_r, n_m = normals[: -2 * off, :], normals[2 * off :, :], normals[off : h - off, :]
                p_l, p_r = pts[: -2 * off, :], pts[2 * off :, :]
                p_inl, p_inr = pts[off - 2 : h - off - 2, :], pts[off + 2 : h - off + 2, :]
                sl_t = (slice(off, h - off), slice(None))
            ok_p = (
                np.isfinite(n_l).all(-1)
                & np.isfinite(n_r).all(-1)
                & np.isfinite(n_m).all(-1)
                & np.isfinite(p_l).all(-1)
                & np.isfinite(p_r).all(-1)
            )
            dot_lr = np.nan_to_num(np.sum(n_l * n_r, axis=-1), nan=-1.0)
            nbar = n_l + n_r
            nbar = nbar / np.maximum(np.linalg.norm(nbar, axis=-1, keepdims=True), 1e-8)
            h_fl = np.nan_to_num(np.sum((p_r - p_l) * nbar, axis=-1), nan=0.0)
            h_in = np.nan_to_num(np.sum((p_inr - p_inl) * nbar, axis=-1), nan=0.0)
            dot_m = np.nan_to_num(np.sum(n_m * nbar, axis=-1), nan=1.0)
            ang_fl = np.arccos(np.clip(dot_lr, -1.0, 1.0)) * 0.5
            ang_m = np.arccos(np.clip(dot_m, -1.0, 1.0))
            gate = ok_p & (dot_lr > 0.90) & ((h_fl * h_in) > 0.0) & (np.abs(h_in) > 0.45 * np.abs(h_fl))
            tiltex_ax[ax][sl_t] = np.where(gate, np.degrees(np.maximum(ang_m - ang_fl, 0.0)), 0.0)

        # 3. Monotonic Parallel-Flank Ramp Integral (L=2, 3, 5)
        for lg in (2, 3, 5):
            fl = 2
            if dim > lg + 2 * fl + 1:
                s0, s1 = fl, dim - lg - fl
                if ax == 1:
                    n_l = 0.5 * (normals[:, s0 - 2 : s1 - 2] + normals[:, s0 - 1 : s1 - 1])
                    n_r = 0.5 * (normals[:, s0 + lg : s1 + lg] + normals[:, s0 + lg + 1 : s1 + lg + 1])
                else:
                    n_l = 0.5 * (normals[s0 - 2 : s1 - 2, :] + normals[s0 - 1 : s1 - 1, :])
                    n_r = 0.5 * (normals[s0 + lg : s1 + lg, :] + normals[s0 + lg + 1 : s1 + lg + 1, :])
                n_l /= np.maximum(np.linalg.norm(n_l, axis=-1, keepdims=True), 1e-8)
                n_r /= np.maximum(np.linalg.norm(n_r, axis=-1, keepdims=True), 1e-8)
                dot_lr = np.sum(n_l * n_r, axis=-1)
                nbar = n_l + n_r
                nbar /= np.maximum(np.linalg.norm(nbar, axis=-1, keepdims=True), 1e-8)
                ok = np.isfinite(dot_lr) & (dot_lr > 0.91) & np.isfinite(nbar).all(-1)
                step_projs = []
                for k in range(lg):
                    dp = (
                        (pts[:, s0 + k + 1 : s1 + k + 1] - pts[:, s0 + k : s1 + k])
                        if ax == 1
                        else (pts[s0 + k + 1 : s1 + k + 1, :] - pts[s0 + k : s1 + k, :])
                    )
                    ok &= np.isfinite(dp).all(-1)
                    step_projs.append(np.sum(dp * nbar, axis=-1))
                sp = np.stack(step_projs, axis=0)
                net_h = np.sum(sp, axis=0)
                abs_sum = np.sum(np.abs(sp), axis=0)
                mono_rat = np.where(abs_sum > 1e-4, np.abs(net_h) / np.maximum(abs_sum, 1e-4), 0.0)
                mid_k = lg // 2
                h_l, h_r = np.sum(sp[:mid_k], axis=0), np.sum(sp[mid_k:], axis=0)
                both_same = (h_l * h_r > 0.0) & (np.minimum(np.abs(h_l), np.abs(h_r)) > 0.20 * np.abs(net_h))
                gate = ok & (mono_rat > 0.82) & both_same
                val_s = np.where(gate, net_h, 0.0)
                val_c = np.abs(ndimage.uniform_filter(val_s, size=seam_sz, mode="constant", cval=0.0))
                if axis_vec is not None:
                    span_v = (
                        (pts[:, s0 + lg : s1 + lg] - pts[:, s0:s1])
                        if ax == 1
                        else (pts[s0 + lg : s1 + lg, :] - pts[s0:s1, :])
                    )
                    ac = np.abs(np.sum(span_v * axis_vec[None, None, :], axis=-1)) / np.maximum(
                        np.linalg.norm(span_v, axis=-1), 1e-6
                    )
                    val_ax = val_c * np.nan_to_num(ac, nan=0.0)
                else:
                    val_ax = np.zeros_like(val_c)
                c_off = s0 + lg // 2
                sl_m = (
                    (slice(None), slice(c_off, c_off + (s1 - s0)))
                    if ax == 1
                    else (slice(c_off, c_off + (s1 - s0)), slice(None))
                )
                mono_ax[lg][ax][sl_m] = np.where(gate, np.abs(net_h), 0.0)
                monoax_ax[lg][ax][sl_m] = val_ax

    # Joint-axis self-normalized score for standalone pure-geometry mode (frozen on v0: vB_abr_plus_ad23_ma3)
    d1_j = _local_self_norm(np.maximum(dip_ax[1][0], dip_ax[1][1]), valid, floor=1.5, bg_sigma=cfg.bg_sigma)
    t2_j = _local_self_norm(np.maximum(tiltex_ax[0], tiltex_ax[1]), valid, floor=6.0, bg_sigma=cfg.bg_sigma)
    ad2_j = _local_self_norm(
        np.maximum(axdip_ax[2][0], axdip_ax[2][1]), valid, floor=1.8, bg_sigma=cfg.bg_sigma
    )
    ad3_j = _local_self_norm(
        np.maximum(axdip_ax[3][0], axdip_ax[3][1]), valid, floor=2.2, bg_sigma=cfg.bg_sigma
    )
    ma3_j = _local_self_norm(
        np.maximum(monoax_ax[3][0], monoax_ax[3][1]), valid, floor=1.5, bg_sigma=cfg.bg_sigma
    )

    s_abr_standalone = (0.50 * d1_j + 0.30 * k2_sn + 0.20 * t2_j) / 3.00
    s_grd_standalone = np.maximum.reduce([ad2_j / 4.2, ad3_j / 4.3, ma3_j / 4.5])
    pure_geom_standalone = np.maximum(s_abr_standalone, s_grd_standalone)

    # Slightly wider pure-geom fallback used inside CT mode (matches frozen M6_st1_st2_geom on v0)
    ma2_j = _local_self_norm(
        np.maximum(monoax_ax[2][0], monoax_ax[2][1]), valid, floor=1.8, bg_sigma=cfg.bg_sigma
    )
    ma3_j2 = _local_self_norm(
        np.maximum(monoax_ax[3][0], monoax_ax[3][1]), valid, floor=2.0, bg_sigma=cfg.bg_sigma
    )
    ma5_j = _local_self_norm(
        np.maximum(monoax_ax[5][0], monoax_ax[5][1]), valid, floor=2.4, bg_sigma=cfg.bg_sigma
    )
    pure_geom_ct_fallback = np.maximum(
        (0.50 * d1_j + 0.30 * k2_sn + 0.20 * t2_j) / 2.95,
        np.maximum.reduce([ad2_j / 4.2, ad3_j / 3.9, ma2_j / 4.3, ma3_j2 / 4.4, ma5_j / 4.3]),
    )

    # Per-axis self-normalized Stage-1 proposal score (maximizes gradual sensitivity!)
    dir_prop = [np.zeros((h, w)), np.zeros((h, w))]
    for ax in (0, 1):
        d1_a = _local_self_norm(dip_ax[1][ax], valid, floor=1.8, bg_sigma=cfg.bg_sigma)
        d2_a = _local_self_norm(dip_ax[2][ax], valid, floor=2.8, bg_sigma=cfg.bg_sigma)
        ad2_a = _local_self_norm(axdip_ax[2][ax], valid, floor=2.0, bg_sigma=cfg.bg_sigma)
        ad3_a = _local_self_norm(axdip_ax[3][ax], valid, floor=2.4, bg_sigma=cfg.bg_sigma)
        t2_a = _local_self_norm(tiltex_ax[ax], valid, floor=7.0, bg_sigma=cfg.bg_sigma)
        m2_a = _local_self_norm(mono_ax[2][ax], valid, floor=2.2, bg_sigma=cfg.bg_sigma)
        m3_a = _local_self_norm(mono_ax[3][ax], valid, floor=2.8, bg_sigma=cfg.bg_sigma)
        ma2_a = _local_self_norm(monoax_ax[2][ax], valid, floor=2.0, bg_sigma=cfg.bg_sigma)
        ma3_a = _local_self_norm(monoax_ax[3][ax], valid, floor=2.2, bg_sigma=cfg.bg_sigma)
        ma5_a = _local_self_norm(monoax_ax[5][ax], valid, floor=2.6, bg_sigma=cfg.bg_sigma)
        s_a = (0.50 * d1_a + 0.30 * k2_sn + 0.20 * t2_a) / 2.65
        s_g = np.maximum.reduce(
            [
                ad2_a / 3.6,
                ad3_a / 3.5,
                ma2_a / 3.7,
                ma3_a / 3.8,
                ma5_a / 3.8,
                m2_a / 3.6,
                m3_a / 4.0,
                d2_a / 3.5,
            ]
        )
        dir_prop[ax] = np.maximum(s_a, s_g)

    prop_score = np.maximum(dir_prop[0], dir_prop[1])
    pref_axis = (dir_prop[1] >= dir_prop[0]).astype(np.int8)
    ambig = np.minimum(dir_prop[0], dir_prop[1]) >= 0.80 * prop_score

    return {
        "pure_geom": pure_geom_standalone,
        "pure_geom_ct_fallback": pure_geom_ct_fallback,
        "prop_score": prop_score,
        "pref_axis": pref_axis,
        "ambig": ambig,
        "normals": normals,
    }


def detect_sheet_switches_geometry(
    surface: TifXYZSurface,
    *,
    config: SwitchDetectConfig | None = None,
) -> SwitchDetectReport:
    """Offline pure-geometry sheet-switch detector (zero CT, zero ML, ~8 ms/patch)."""
    t0 = time.perf_counter()
    cfg = config or SwitchDetectConfig()
    maps = compute_geometry_switch_maps(surface, config=cfg)
    score_map = maps["pure_geom"]
    mask = surface.valid & (score_map >= float(cfg.geom_threshold))
    if cfg.geom_nms_radius > 0 and np.any(mask):
        loc_max = ndimage.maximum_filter(score_map, size=2 * int(cfg.geom_nms_radius) + 1)
        mask &= score_map >= (loc_max - 1e-12)

    rr, cc = np.nonzero(mask)
    alarms: list[SwitchAlarm] = []
    if rr.size > 0:
        order = np.argsort(-score_map[rr, cc])
        for idx in order.tolist():
            r, c = int(rr[idx]), int(cc[idx])
            sc = float(score_map[r, c])
            alarms.append(
                SwitchAlarm(
                    row=r,
                    col=c,
                    xyz=(float(surface.x[r, c]), float(surface.y[r, c]), float(surface.z[r, c])),
                    score=sc,
                    geom_score=sc,
                    trigger="geometry",
                )
            )
    return SwitchDetectReport(
        mode="geometry",
        alarms=alarms,
        candidates_evaluated=int(surface.valid.sum()),
        bytes_streamed=0,
        elapsed_s=time.perf_counter() - t0,
    )


# ---------------------------------------------------------------------------
# Stage-2 Pure-CT 3-Parallel-Strip Lamellar Sonogram Flow (Zero ML)
# ---------------------------------------------------------------------------


class SparseZSlabVolume:
    """Minimal Z-slice HTTP range-read OME-Zarr sampler (RAM-only, zero disk cache).

    Supports both remote uncompressed OME-Zarr URLs (via exact `Range: bytes=...` reads of only
    touched Z-slices) and local `ChunkedVolume` instances (for offline tests and local volumes).
    """

    def __init__(
        self,
        *,
        zarr_url: str | None = None,
        level: int = 3,
        coord_scale: float = 0.5,
        dense_volume: ChunkedVolume | None = None,
    ) -> None:
        self.coord_scale = float(coord_scale)
        self.dense_volume = dense_volume
        self.zarr_base: str | None = None
        self.shape: tuple[int, int, int] = (0, 0, 0)
        self.chunks: tuple[int, int, int] = (128, 128, 128)
        self.sep = "/"
        self._slabs: dict[tuple[int, int, int], list[tuple[int, int, np.ndarray]]] = {}
        self.bytes_fetched = 0

        if dense_volume is not None:
            self.shape = dense_volume.shape
            return
        if not zarr_url:
            raise ValueError("Provide either zarr_url or dense_volume")

        self.zarr_base = f"{zarr_url.rstrip('/')}/{int(level)}"
        raw = fetch_url_bytes(f"{self.zarr_base}/.zarray", timeout=25.0)
        if raw is None:
            raise RuntimeError(f"Failed to fetch {self.zarr_base}/.zarray")
        import json

        meta = json.loads(raw.decode("utf-8"))
        if meta.get("compressor") is not None:
            raise ValueError("SparseZSlabVolume requires an uncompressed OME-Zarr level for Z-range reads")
        self.shape = tuple(int(v) for v in meta["shape"])
        self.chunks = tuple(int(v) for v in meta["chunks"])
        self.sep = str(meta.get("dimension_separator", "/"))

    def clear_cache(self) -> None:
        self._slabs.clear()

    def preload_points_vol_zyx(self, q_zyx_vol: np.ndarray, *, max_workers: int = 16) -> None:
        """Fetch minimal merged Z-slice byte ranges for all `(M, 3)` volume-space ZYX query points."""
        if self.dense_volume is not None or self.zarr_base is None:
            return
        sz, sy, sx = self.shape
        cz_s, cy_s, cx_s = self.chunks
        slice_bytes = cy_s * cx_s
        ok = (
            np.isfinite(q_zyx_vol).all(1)
            & (q_zyx_vol[:, 0] >= 0)
            & (q_zyx_vol[:, 0] < sz - 1)
            & (q_zyx_vol[:, 1] >= 0)
            & (q_zyx_vol[:, 1] < sy - 1)
            & (q_zyx_vol[:, 2] >= 0)
            & (q_zyx_vol[:, 2] < sx - 1)
        )
        if not np.any(ok):
            return

        f = np.floor(q_zyx_vol[ok]).astype(np.int64)
        chunk_zs: dict[tuple[int, int, int], set[int]] = {}
        for dz in (0, 1):
            zz = f[:, 0] + dz
            czs, lzs = zz // cz_s, zz % cz_s
            for dy in (0, 1):
                cys = (f[:, 1] + dy) // cy_s
                for dx in (0, 1):
                    cxs = (f[:, 2] + dx) // cx_s
                    packed = czs * 1_000_000_000 + cys * 1_000_000 + cxs * 1_000 + lzs
                    for u in np.unique(packed).tolist():
                        lz = u % 1_000
                        cx = (u // 1_000) % 1_000
                        cy = (u // 1_000_000) % 1_000
                        cz = u // 1_000_000_000
                        chunk_zs.setdefault((cz, cy, cx), set()).add(lz)

        tasks: list[tuple[int, int, int, int, int]] = []
        for (cz, cy, cx), zset in chunk_zs.items():
            zs = sorted(zset)
            r0 = r1 = zs[0]
            for z in zs[1:]:
                if z <= r1 + 2:
                    r1 = z
                else:
                    tasks.append((cz, cy, cx, r0, r1 + 1))
                    r0 = r1 = z
            tasks.append((cz, cy, cx, r0, r1 + 1))
        if not tasks:
            return

        base = self.zarr_base
        sep = self.sep

        def _get(
            t: tuple[int, int, int, int, int],
        ) -> tuple[tuple[int, int, int, int, int], np.ndarray | None, int]:
            cz, cy, cx, lz0, lz1 = t
            url = f"{base}/{cz}{sep}{cy}{sep}{cx}"
            b0 = lz0 * slice_bytes
            b1 = lz1 * slice_bytes - 1
            exp = (lz1 - lz0) * slice_bytes
            raw = fetch_url_bytes(url, byte_range=(b0, b1), timeout=20.0, retries=5)
            if raw is None:
                return t, np.zeros((lz1 - lz0, cy_s, cx_s), dtype=np.uint8), 0
            if len(raw) != exp:
                return t, None, 0
            return t, np.frombuffer(raw, dtype=np.uint8).reshape((lz1 - lz0, cy_s, cx_s)).copy(), len(raw)

        with concurrent.futures.ThreadPoolExecutor(max_workers=min(max_workers, len(tasks))) as ex:
            for (cz, cy, cx, lz0, lz1), arr, nb in ex.map(_get, tasks):
                self.bytes_fetched += nb
                if arr is not None:
                    self._slabs.setdefault((cz, cy, cx), []).append((lz0, lz1, arr))

    def sample_vol_zyx(self, q_zyx_vol: np.ndarray) -> np.ndarray:
        """Exact trilinear sample at `(M, 3)` volume-space ZYX coordinates."""
        if self.dense_volume is not None:
            return self.dense_volume.sample_points_trilinear(
                q_zyx_vol[:, 0], q_zyx_vol[:, 1], q_zyx_vol[:, 2]
            )
        sz, sy, sx = self.shape
        cz_s, cy_s, cx_s = self.chunks
        out = np.zeros(len(q_zyx_vol), dtype=np.float32)
        ok = (
            np.isfinite(q_zyx_vol).all(1)
            & (q_zyx_vol[:, 0] >= 0)
            & (q_zyx_vol[:, 0] < sz - 1)
            & (q_zyx_vol[:, 1] >= 0)
            & (q_zyx_vol[:, 1] < sy - 1)
            & (q_zyx_vol[:, 2] >= 0)
            & (q_zyx_vol[:, 2] < sx - 1)
        )
        if not np.any(ok):
            return out
        q = q_zyx_vol[ok]
        f = np.floor(q).astype(np.int64)
        w = q - f
        vals = np.zeros(len(q), dtype=np.float64)
        for dz in (0, 1):
            wz = w[:, 0] if dz else (1.0 - w[:, 0])
            zz = f[:, 0] + dz
            czs, lzs = zz // cz_s, zz % cz_s
            for dy in (0, 1):
                wy = w[:, 1] if dy else (1.0 - w[:, 1])
                yy = f[:, 1] + dy
                cys, lys = yy // cy_s, yy % cy_s
                for dx in (0, 1):
                    wx = w[:, 2] if dx else (1.0 - w[:, 2])
                    xx = f[:, 2] + dx
                    cxs, lxs = xx // cx_s, xx % cx_s
                    wt = wz * wy * wx
                    codes = czs * 1_000_000 + cys * 1_000 + cxs
                    v = np.zeros(len(q), dtype=np.float64)
                    uniq_c, inv = np.unique(codes, return_inverse=True)
                    for ui, code in enumerate(uniq_c.tolist()):
                        key = (code // 1_000_000, (code // 1_000) % 1_000, code % 1_000)
                        slist = self._slabs.get(key)
                        if not slist:
                            continue
                        idx = np.flatnonzero(inv == ui)
                        llz, lly, llx = lzs[idx], lys[idx], lxs[idx]
                        for lz0, lz1, arr in slist:
                            m = (llz >= lz0) & (llz < lz1)
                            if np.any(m):
                                v[idx[m]] = arr[llz[m] - lz0, lly[m], llx[m]]
                    vals += wt * v
        out[ok] = vals.astype(np.float32)
        return out


def _build_sonogram_coords(
    pts: np.ndarray,
    normals: np.ndarray,
    r: int,
    c: int,
    ax: int,
    *,
    span_steps: int,
    ds_vx: float,
    half_t_vx: float,
    coord_scale: float,
) -> tuple[np.ndarray | None, int, int]:
    """Build `(Ns, Nt, 3)` volume-space ZYX coordinates for a curvilinear `(s, t)` CT strip."""
    h, w, _ = pts.shape
    if ax == 1:
        lo, hi = max(0, c - span_steps), min(w - 1, c + span_steps)
        lp, ln = pts[r, lo : hi + 1], normals[r, lo : hi + 1]
    else:
        lo, hi = max(0, r - span_steps), min(h - 1, r + span_steps)
        lp, ln = pts[lo : hi + 1, c], normals[lo : hi + 1, c]
    ok = np.isfinite(lp).all(-1) & np.isfinite(ln).all(-1)
    lp, ln = lp[ok], ln[ok]
    if len(lp) < 3:
        return None, 0, 0

    n_ref = ln[len(ln) // 2]
    n_al = np.where(np.sum(ln * n_ref[None, :], axis=-1, keepdims=True) >= 0.0, ln, -ln)
    n_sm = ndimage.gaussian_filter1d(n_al, sigma=1.8, axis=0, mode="nearest")
    n_sm /= np.maximum(np.linalg.norm(n_sm, axis=-1, keepdims=True), 1e-8)

    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(lp, axis=0), axis=-1))])
    total_len = float(arc[-1])
    if total_len < 25.0:
        return None, 0, 0

    s_grid = np.arange(0.0, total_len + 1e-6, ds_vx)
    p_dense = np.stack([np.interp(s_grid, arc, lp[:, k]) for k in range(3)], axis=-1)
    n_dense = np.stack([np.interp(s_grid, arc, n_sm[:, k]) for k in range(3)], axis=-1)
    n_dense /= np.maximum(np.linalg.norm(n_dense, axis=-1, keepdims=True), 1e-8)

    t_grid = np.arange(-half_t_vx, half_t_vx + 1e-6, 1.0)
    q_xyz = p_dense[:, None, :] + t_grid[None, :, None] * n_dense[:, None, :]
    q_zyx_vol = q_xyz[..., ::-1] * float(coord_scale)
    return q_zyx_vol, len(s_grid), len(t_grid)


def compute_3strip_sonogram_flow(
    strips: list[np.ndarray],
    *,
    half_t_vx: float = 20.0,
) -> tuple[float, float, float]:
    """Compute 3-parallel-strip coherent 2D lamellar optical flow `(st1_vx, st2_vx, lamellar_contrast)`.

    Pools signed gradient structure tensors `(J_st, J_tt)` across the center strip (`weight=1.0`)
    and its two immediate parallel neighbor strips (`weight=0.6` each) so coherent sheet-switch
    seams reinforce constructively while isolated cracks and fiber defects cancel.
    """
    s0 = strips[0]
    ns, nt = s0.shape
    t_grid = np.arange(-half_t_vx, half_t_vx + 1e-6, 1.0)
    margin = min(6, nt // 4)
    t_sl = slice(margin, nt - margin)
    tw = np.exp(-0.5 * (t_grid[t_sl] / 9.0) ** 2)[None, :]

    def _strip_j(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        sm = ndimage.gaussian_filter(arr.astype(np.float64), sigma=(0.8, 0.8), mode="nearest")
        i_s = ndimage.gaussian_filter(sm, sigma=(0.9, 0.8), order=(1, 0), mode="nearest")
        i_t = ndimage.gaussian_filter(sm, sigma=(0.9, 0.8), order=(0, 1), mode="nearest")
        jst = np.sum(tw * i_s[:, t_sl] * i_t[:, t_sl], axis=1)
        jtt = np.sum(tw * i_t[:, t_sl] * i_t[:, t_sl], axis=1)
        return sm, jst, jtt

    s0_sm, jst_sum, jtt_sum = _strip_j(s0)
    for nbr in strips[1:]:
        if nbr.shape[0] < 5:
            continue
        _, jst_n, jtt_n = _strip_j(nbr)
        if len(jst_n) != ns:
            xs = np.linspace(0.0, 1.0, ns)
            xn = np.linspace(0.0, 1.0, len(jst_n))
            jst_n = np.interp(xs, xn, jst_n)
            jtt_n = np.interp(xs, xn, jtt_n)
        jst_sum += 0.6 * jst_n
        jtt_sum += 0.6 * jtt_n

    med_jtt = float(np.median(jtt_sum)) + 1e-6
    m_s = np.clip(-jst_sum / (jtt_sum + 0.12 * med_jtt), -3.0, 3.0)
    t_cum = np.concatenate([[0.0], np.cumsum(m_s)])
    st1 = float(np.abs(t_cum[5:] - t_cum[:-5]).max()) if len(t_cum) > 5 else 0.0
    st2 = (
        float(np.abs(t_cum[10:] - t_cum[:-10]).max())
        if len(t_cum) > 10
        else float(np.abs(t_cum[-1] - t_cum[0]))
    )

    lo = s0_sm[:, 4:-4].min(axis=1)
    hi = s0_sm[:, 4:-4].max(axis=1)
    lam_contrast = float(np.median(hi - lo))
    return st1, st2, lam_contrast


def detect_sheet_switches_ct(
    surface: TifXYZSurface,
    volume: SparseZSlabVolume | ChunkedVolume,
    *,
    config: SwitchDetectConfig | None = None,
    coord_scale: float = 0.5,
    max_workers: int = 16,
) -> SwitchDetectReport:
    """Two-stage pure-physics detector: Stage-1 geometry proposal + Stage-2 3-strip CT Sonogram Flow."""
    t0 = time.perf_counter()
    cfg = config or SwitchDetectConfig()
    pts = _surface_to_nan_xyz(surface)
    h, w, _ = pts.shape
    maps = compute_geometry_switch_maps(surface, config=cfg)
    prop = maps["prop_score"]
    normals = maps["normals"]

    loc_max = (
        surface.valid
        & (prop > 0.35)
        & (prop >= ndimage.maximum_filter(prop, size=2 * int(cfg.prop_nms_radius) + 1) - 1e-12)
    )
    rr, cc = np.nonzero(loc_max)
    if rr.size == 0:
        return SwitchDetectReport(mode="ct_sonogram", alarms=[], elapsed_s=time.perf_counter() - t0)

    sc = prop[rr, cc]
    order = np.argsort(-sc)
    n_above = int((sc >= float(cfg.prop_threshold)).sum())
    k_keep = min(int(cfg.prop_max_per_patch), max(int(cfg.prop_min_per_patch), n_above), len(order))
    sel = order[:k_keep]
    rr, cc = rr[sel], cc[sel]

    if isinstance(volume, ChunkedVolume):
        slab_vol = SparseZSlabVolume(dense_volume=volume, coord_scale=coord_scale)
    else:
        slab_vol = volume
        slab_vol.clear_cache()

    bytes_before = slab_vol.bytes_fetched
    eff_scale = slab_vol.coord_scale
    cand_plans: list[tuple[int, int, dict[int, list[tuple[np.ndarray, int, int]]]]] = []
    all_pts: list[np.ndarray] = []

    for r, c in zip(rr.tolist(), cc.tolist(), strict=True):
        ax = int(maps["pref_axis"][r, c])
        ambig = bool(maps["ambig"][r, c])
        axes_to_check = [ax]
        other = 1 - ax
        if ambig:
            axes_to_check.append(other)
        else:
            if other == 1:
                lo, hi = max(0, c - cfg.sonogram_span_steps), min(w - 1, c + cfg.sonogram_span_steps)
                zs = pts[r, lo : hi + 1, 2]
            else:
                lo, hi = max(0, r - cfg.sonogram_span_steps), min(h - 1, r + cfg.sonogram_span_steps)
                zs = pts[lo : hi + 1, c, 2]
            zs = zs[np.isfinite(zs)]
            if len(zs) >= 3 and float(zs.max() - zs.min()) <= 16.0:
                axes_to_check.append(other)

        ax_coords: dict[int, list[tuple[np.ndarray, int, int]]] = {}
        for a in axes_to_check:
            strips = []
            for d_orth in (0, -1, 1):
                rs = r + d_orth if a == 1 else r
                cs = c if a == 1 else c + d_orth
                if 0 <= rs < h and 0 <= cs < w:
                    q_zyx, ns, nt = _build_sonogram_coords(
                        pts,
                        normals,
                        rs,
                        cs,
                        a,
                        span_steps=cfg.sonogram_span_steps,
                        ds_vx=cfg.sonogram_ds_vx,
                        half_t_vx=cfg.sonogram_half_t_vx,
                        coord_scale=eff_scale,
                    )
                    if q_zyx is not None:
                        strips.append((q_zyx, ns, nt))
                        all_pts.append(q_zyx.reshape(-1, 3))
            if strips:
                ax_coords[a] = strips
        cand_plans.append((r, c, ax_coords))

    if all_pts:
        slab_vol.preload_points_vol_zyx(np.concatenate(all_pts, axis=0), max_workers=max_workers)

    alarms: list[SwitchAlarm] = []
    for r, c, ax_coords in cand_plans:
        best_st1 = best_st2 = best_lc = 0.0
        has_ct = False
        for strips in ax_coords.values():
            s_list = [slab_vol.sample_vol_zyx(q.reshape(-1, 3)).reshape(ns, nt) for q, ns, nt in strips]
            st1, st2, lc = compute_3strip_sonogram_flow(s_list, half_t_vx=cfg.sonogram_half_t_vx)
            if not has_ct or st2 > best_st2:
                best_st1, best_st2, best_lc = st1, st2, lc
                has_ct = True

        g_fb = float(maps["pure_geom_ct_fallback"][r, c])
        ct_sc1 = (
            (best_st1 / cfg.ct_st1_scale_vx) if (has_ct and best_lc >= cfg.min_lamellar_contrast) else 0.0
        )
        ct_sc2 = (
            (best_st2 / cfg.ct_st2_scale_vx) if (has_ct and best_lc >= cfg.min_lamellar_contrast) else 0.0
        )
        g_sc = 0.0 if cfg.pure_ct_only else (g_fb / cfg.ct_geom_fallback_scale)
        final_sc = max(ct_sc1, ct_sc2, g_sc)

        if final_sc >= float(cfg.ct_threshold):
            if ct_sc2 >= ct_sc1 and ct_sc2 >= g_sc:
                trig = "ct_sonogram_gradual"
            elif ct_sc1 >= g_sc:
                trig = "ct_sonogram_abrupt"
            else:
                trig = "geometry_fallback"
            alarms.append(
                SwitchAlarm(
                    row=r,
                    col=c,
                    xyz=(float(surface.x[r, c]), float(surface.y[r, c]), float(surface.z[r, c])),
                    score=final_sc,
                    geom_score=g_fb,
                    son3_st1_vx=best_st1 if has_ct else None,
                    son3_st2_vx=best_st2 if has_ct else None,
                    lamellar_contrast=best_lc if has_ct else None,
                    trigger=trig,
                )
            )

    alarms.sort(key=lambda a: -a.score)
    bytes_used = slab_vol.bytes_fetched - bytes_before
    slab_vol.clear_cache()
    return SwitchDetectReport(
        mode="ct_sonogram",
        alarms=alarms,
        candidates_evaluated=len(cand_plans),
        bytes_streamed=bytes_used,
        elapsed_s=time.perf_counter() - t0,
    )
