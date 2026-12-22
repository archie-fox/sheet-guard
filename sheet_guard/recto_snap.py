"""Sub-voxel Crest-to-Recto Open-Air Auto-Snapper for `.tifxyz` surfaces."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from sheet_guard.io_tifxyz import ChunkedVolume, TifXYZSurface


@dataclass
class SnapReport:
    """Before/after CT wall contrast and open-air metrics from crest-to-recto snapping."""

    flipped_normal: bool
    shift_vx: float
    wall_contrast_before_ct: float
    wall_contrast_after_ct: float
    wall_contrast_gain_ct: float
    open_air_before: float
    open_air_after: float
    wide_open_after: float
    air_mean_ct: float
    papyrus_mean_ct: float
    surface_ct_at_snap: float
    t_air_used: float
    t_pap_used: float
    snap_score: float


def _evaluate_profile_at_shift(
    slab: np.ndarray,
    prof: np.ndarray,
    valid: np.ndarray,
    idx: int,
    t_air: float,
    t_pap: float,
) -> tuple[float, float, float, float, float, float]:
    """Compute wall contrast, open-air fraction, wide-open fraction, and composite snap score."""
    air_min = slab[idx - 5 : idx].min(axis=0)
    oa = float(np.mean((air_min[valid] >= 15) & (air_min[valid] < t_air)))
    f_size = min(19, max(3, min(valid.shape) // 4 * 2 + 1))
    air_smooth = ndimage.uniform_filter(air_min.astype(np.float32), size=f_size)
    wo = float(np.mean((air_smooth[valid] >= 15) & (air_smooth[valid] < t_air)))
    air_m = float(prof[idx - 4 : idx].mean())
    pap_m = float(prof[idx + 1 : idx + 5].mean())
    contrast = pap_m - air_m
    g0 = float(prof[idx + 1] - prof[idx - 1])
    mid_pen = abs(float(prof[idx]) - 0.5 * (t_air + t_pap)) * 0.15
    score = contrast + 0.5 * g0 + 25.0 * oa + 20.0 * wo - mid_pen
    return score, contrast, oa, wo, air_m, pap_m


def snap_crest_to_recto(
    surface: TifXYZSurface,
    volume: ChunkedVolume,
    *,
    t_air: float | None = None,
    t_pap: float | None = None,
    max_snap_vx: int = 6,
    probe_stride: int = 1,
    subvoxel_refine: bool = True,
    umbilicus_xy: tuple[float, float] | None = None,
) -> tuple[TifXYZSurface, SnapReport]:
    """Snap a crest-riding `.tifxyz` mesh `<= max_snap_vx` onto the sharpest rising air->papyrus recto wall.

    Tests both `+n` and `-n` surface normal orientations and chooses the shift that maximizes
    air-to-papyrus wall contrast + open-air headroom. Returns the shifted `.tifxyz` surface
    (with normals oriented from open air into papyrus when present) and a `SnapReport`.
    """
    v = surface.valid
    if not np.any(v):
        return surface.copy(), SnapReport(
            flipped_normal=False,
            shift_vx=0.0,
            wall_contrast_before_ct=0.0,
            wall_contrast_after_ct=0.0,
            wall_contrast_gain_ct=0.0,
            open_air_before=0.0,
            open_air_after=0.0,
            wide_open_after=0.0,
            air_mean_ct=0.0,
            papyrus_mean_ct=0.0,
            surface_ct_at_snap=0.0,
            t_air_used=0.0,
            t_pap_used=0.0,
            snap_score=0.0,
        )

    n_zyx = surface.compute_normals(umbilicus_xy=umbilicus_xy, use_stored=True)
    st = max(1, int(probe_stride))
    zs = surface.z[::st, ::st]
    ys = surface.y[::st, ::st]
    xs = surface.x[::st, ::st]
    nzs = n_zyx[0, ::st, ::st]
    nys = n_zyx[1, ::st, ::st]
    nxs = n_zyx[2, ::st, ::st]
    vs = v[::st, ::st]
    if not np.any(vs):
        zs, ys, xs = surface.z, surface.y, surface.x
        nzs, nys, nxs = n_zyx[0], n_zyx[1], n_zyx[2]
        vs = v

    pad_d = int(max_snap_vx) + 8
    d_offs = np.arange(-pad_d, pad_d + 1, dtype=np.float32)
    c_idx = pad_d
    n_d = len(d_offs)
    ph, pw = zs.shape

    slab = np.empty((n_d, ph, pw), dtype=np.float32)
    for di, dv in enumerate(d_offs):
        slab[di] = volume.sample_points_trilinear(
            zs + float(dv) * nzs,
            ys + float(dv) * nys,
            xs + float(dv) * nxs,
        )

    # Auto-calibrate air and papyrus CT levels from valid non-zero voxels if unspecified.
    if t_air is None or t_pap is None:
        v_vals = slab[:, vs]
        nz = v_vals[v_vals >= 15.0]
        if nz.size > 0:
            p20 = float(np.percentile(nz, 20.0))
            p80 = float(np.percentile(nz, 80.0))
            eff_air = float(t_air) if t_air is not None else (p20 + 0.25 * max(p80 - p20, 8.0))
            eff_pap = float(t_pap) if t_pap is not None else (p20 + 0.70 * max(p80 - p20, 8.0))
        else:
            eff_air, eff_pap = 88.0, 100.0
    else:
        eff_air, eff_pap = float(t_air), float(t_pap)

    # Evaluate baseline at shift=0 under both orientations so before/after comparison uses the winning side.
    best_score = -1e12
    best_flipped = False
    best_sh = 0
    best_stats = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    base_by_flip: dict[bool, tuple[float, float]] = {}

    for flipped in (False, True):
        src = slab[::-1] if flipped else slab
        prof = np.array([float(src[i][vs].mean()) for i in range(n_d)], dtype=np.float32)
        _, con0, oa0, _, _, _ = _evaluate_profile_at_shift(src, prof, vs, c_idx, eff_air, eff_pap)
        base_by_flip[flipped] = (con0, oa0)
        for sh in range(-int(max_snap_vx), int(max_snap_vx) + 1):
            idx = c_idx + sh
            score, con, oa, wo, air_m, pap_m = _evaluate_profile_at_shift(
                src, prof, vs, idx, eff_air, eff_pap
            )
            if score > best_score:
                best_score = score
                best_flipped = flipped
                best_sh = sh
                best_stats = (con, oa, wo, air_m, pap_m, float(prof[idx]))

    # Sub-voxel refinement of the sharpest rising gradient within [-0.5, +0.5] vx around best_sh.
    sub_shift = 0.0
    if subvoxel_refine:
        src_best = slab[::-1] if best_flipped else slab
        prof_b = np.array([float(src_best[i][vs].mean()) for i in range(n_d)], dtype=np.float64)
        grad_b = np.gradient(prof_b)
        idx0 = c_idx + best_sh
        if 1 <= idx0 <= n_d - 2:
            denom = grad_b[idx0 - 1] - 2.0 * grad_b[idx0] + grad_b[idx0 + 1]
            if denom < -1e-5:
                sub_shift = float(np.clip(0.5 * (grad_b[idx0 - 1] - grad_b[idx0 + 1]) / denom, -0.5, 0.5))

    total_shift_signed = float(best_sh) + sub_shift
    # When flipped=True, we walked along -n_zyx, so displacement in world coords is (-n_zyx) * total_shift_signed.
    dir_sign = -1.0 if best_flipped else 1.0
    delta = np.float32(dir_sign * total_shift_signed)

    # Gently smooth normals across valid neighbors before offset so shifting along curved regions never creates folds.
    n_sm = n_zyx.copy()
    if min(surface.shape) >= 5 and np.any(v):
        vf = v.astype(np.float32)
        w_sm = ndimage.gaussian_filter(vf, sigma=0.9)
        for k in range(3):
            n_sm[k] = ndimage.gaussian_filter(n_zyx[k] * vf, sigma=0.9) / np.maximum(w_sm, 1e-5)
        n_mag = np.sqrt(n_sm[0] ** 2 + n_sm[1] ** 2 + n_sm[2] ** 2)
        n_sm = np.where((v & (n_mag > 1e-5))[None], n_sm / np.maximum(n_mag[None], 1e-5), n_zyx).astype(
            np.float32
        )

    out = surface.copy()
    out.z = np.where(v, out.z + delta * n_sm[0], np.float32(-1.0)).astype(np.float32)
    out.y = np.where(v, out.y + delta * n_sm[1], np.float32(-1.0)).astype(np.float32)
    out.x = np.where(v, out.x + delta * n_sm[2], np.float32(-1.0)).astype(np.float32)
    if out.has_normals or best_flipped:
        out.nz = np.where(v, np.float32(dir_sign) * n_sm[0], np.float32(0.0)).astype(np.float32)
        out.ny = np.where(v, np.float32(dir_sign) * n_sm[1], np.float32(0.0)).astype(np.float32)
        out.nx = np.where(v, np.float32(dir_sign) * n_sm[2], np.float32(0.0)).astype(np.float32)

    con0, oa0 = base_by_flip[best_flipped]
    con1, oa1, wo1, air_m, pap_m, surf_ct = best_stats
    report = SnapReport(
        flipped_normal=best_flipped,
        shift_vx=round(total_shift_signed, 3),
        wall_contrast_before_ct=round(con0, 2),
        wall_contrast_after_ct=round(con1, 2),
        wall_contrast_gain_ct=round(con1 - con0, 2),
        open_air_before=round(oa0, 4),
        open_air_after=round(oa1, 4),
        wide_open_after=round(wo1, 4),
        air_mean_ct=round(air_m, 2),
        papyrus_mean_ct=round(pap_m, 2),
        surface_ct_at_snap=round(surf_ct, 2),
        t_air_used=round(eff_air, 2),
        t_pap_used=round(eff_pap, 2),
        snap_score=round(best_score, 2),
    )
    return out, report
