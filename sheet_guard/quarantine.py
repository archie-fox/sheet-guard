"""Jump-triangle quarantine, fold-back pruning, CT void detection, and multi-mesh overlap auditing."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from sheet_guard.io_tifxyz import ChunkedVolume, TifXYZSurface, compute_quad_metrics


@dataclass
class JumpReport:
    """Scale-aware edge jump and collapse diagnostic for a `.tifxyz` grid."""

    valid: np.ndarray
    jump_mask: np.ndarray
    collapse_mask: np.ndarray
    bad_edge_mask: np.ndarray
    step_u: np.ndarray
    step_v: np.ndarray
    jump_thresh_vx: float
    min_step_vx: float
    raw_jump_frac: float
    collapse_frac: float
    median_edge_vx: float
    max_edge_vx: float


@dataclass
class VoidReport:
    """CT-guided off-sheet / air-void excursion report for a `.tifxyz` surface."""

    void_mask: np.ndarray
    on_sheet_mask: np.ndarray
    ct_at_surface: np.ndarray
    ridge_prominence: np.ndarray
    ridge_offset_vx: np.ndarray
    on_sheet_frac: float
    void_frac: float
    ct_void_thresh: float


@dataclass
class OverlapPairReport:
    """Geometric overlap / duplicate / sheet-switch classification between two meshes."""

    name_a: str
    name_b: str
    classification: str  # "duplicate", "sheet_switch", "adjacent_clean", "disjoint"
    coincident_frac_a: float
    coincident_frac_b: float
    coincident_cells_a: int
    coincident_cells_b: int
    median_abs_dperp_vx: float
    p90_abs_dperp_vx: float
    sign_flip_frac: float
    switch_mask_a: np.ndarray
    switch_mask_b: np.ndarray
    overlap_bbox_zyx: list[list[float]] | None


def detect_jump_and_collapse(
    surface: TifXYZSurface,
    *,
    jump_thresh_vx: float | None = None,
    min_step_vx: float | None = None,
) -> JumpReport:
    """Flag scale-aware jump edges (`> 2 * step_vox`) and collapsed edges (`< 0.25 * step_vox`)."""
    step = surface.step_vox
    eff_jump = float(jump_thresh_vx) if jump_thresh_vx is not None and jump_thresh_vx > 0.0 else (2.0 * step)
    eff_min = float(min_step_vx) if min_step_vx is not None and min_step_vx >= 0.0 else max(0.5, 0.25 * step)

    v = surface.valid
    du = np.sqrt(
        np.diff(surface.x, axis=1) ** 2 + np.diff(surface.y, axis=1) ** 2 + np.diff(surface.z, axis=1) ** 2
    ).astype(np.float32)
    dv = np.sqrt(
        np.diff(surface.x, axis=0) ** 2 + np.diff(surface.y, axis=0) ** 2 + np.diff(surface.z, axis=0) ** 2
    ).astype(np.float32)

    vu = v[:, :-1] & v[:, 1:]
    vv = v[:-1, :] & v[1:, :]
    jmp_u = vu & (du > eff_jump)
    jmp_v = vv & (dv > eff_jump)
    col_u = vu & (du < eff_min)
    col_v = vv & (dv < eff_min)

    jump_mask = np.zeros_like(v, dtype=bool)
    jump_mask[:, :-1] |= jmp_u
    jump_mask[:, 1:] |= jmp_u
    jump_mask[:-1, :] |= jmp_v
    jump_mask[1:, :] |= jmp_v

    collapse_mask = np.zeros_like(v, dtype=bool)
    collapse_mask[:, :-1] |= col_u
    collapse_mask[:, 1:] |= col_u
    collapse_mask[:-1, :] |= col_v
    collapse_mask[1:, :] |= col_v

    bad_edge_mask = jump_mask | collapse_mask
    edges_valid = (
        np.concatenate([du[vu], dv[vv]]) if (np.any(vu) or np.any(vv)) else np.array([0.0], dtype=np.float32)
    )
    n_v = int(v.sum())
    raw_jump_frac = float(jump_mask[v].mean()) if n_v > 0 else 0.0
    col_frac = float(collapse_mask[v].mean()) if n_v > 0 else 0.0

    return JumpReport(
        valid=v.copy(),
        jump_mask=jump_mask,
        collapse_mask=collapse_mask,
        bad_edge_mask=bad_edge_mask,
        step_u=du,
        step_v=dv,
        jump_thresh_vx=eff_jump,
        min_step_vx=eff_min,
        raw_jump_frac=round(raw_jump_frac, 6),
        collapse_frac=round(col_frac, 6),
        median_edge_vx=round(float(np.median(edges_valid)), 4),
        max_edge_vx=round(float(edges_valid.max()), 4),
    )


def extract_largest_jump_free_cc(
    surface: TifXYZSurface,
    *,
    jump_thresh_vx: float | None = None,
    min_step_vx: float | None = None,
) -> tuple[TifXYZSurface, np.ndarray, JumpReport]:
    """Keep only the largest 4-connected jump-free component so seam leaps never poison resampling."""
    rep = detect_jump_and_collapse(surface, jump_thresh_vx=jump_thresh_vx, min_step_vx=min_step_vx)
    clean_nodes = rep.valid & (~rep.bad_edge_mask)
    if not np.any(clean_nodes):
        out = surface.copy()
        out.valid[:] = False
        out.x[:] = -1.0
        out.y[:] = -1.0
        out.z[:] = -1.0
        return out, clean_nodes, rep

    lbl, ncc = ndimage.label(clean_nodes)
    if ncc <= 0:
        cc_mask = clean_nodes
    else:
        cnts = np.bincount(lbl.ravel())
        cnts[0] = 0
        cc_mask = lbl == int(np.argmax(cnts))

    out = surface.copy()
    out.valid = cc_mask.copy()
    out.x = np.where(cc_mask, out.x, np.float32(-1.0))
    out.y = np.where(cc_mask, out.y, np.float32(-1.0))
    out.z = np.where(cc_mask, out.z, np.float32(-1.0))
    return out, cc_mask, rep


def prune_folded_quads(
    surface: TifXYZSurface,
    *,
    max_edge_vx: float | None = None,
    max_iters: int = 8,
) -> tuple[TifXYZSurface, dict[str, int]]:
    """Iteratively prune stretched edges and inverted/folded adjacent quad pairs until 0 remain."""
    out = surface.copy()
    max_edge = float(max_edge_vx) if max_edge_vx is not None and max_edge_vx > 0.0 else (3.2 * out.step_vox)
    pruned_total = 0

    for _ in range(max_iters):
        v = out.valid
        pts = np.stack([out.x, out.y, out.z], axis=-1).astype(np.float64)
        eh_bad = v[:, :-1] & v[:, 1:] & (np.linalg.norm(pts[:, 1:] - pts[:, :-1], axis=-1) > max_edge)
        ev_bad = v[:-1, :] & v[1:, :] & (np.linalg.norm(pts[1:, :] - pts[:-1, :], axis=-1) > max_edge)
        bad_v = np.zeros_like(v, dtype=bool)
        bad_v[:, 1:] |= eh_bad
        bad_v[1:, :] |= ev_bad

        q_valid = v[:-1, :-1] & v[:-1, 1:] & v[1:, :-1] & v[1:, 1:]
        if np.any(q_valid):
            p00, p01, p10, p11 = pts[:-1, :-1], pts[:-1, 1:], pts[1:, :-1], pts[1:, 1:]
            qn = np.cross(p01 - p00, p11 - p00) + np.cross(p11 - p00, p10 - p00)
            qn_mag = np.linalg.norm(qn, axis=-1, keepdims=True)
            qn_unit = np.where(qn_mag > 1e-8, qn / np.maximum(qn_mag, 1e-8), 0.0)

            inv_q = np.zeros_like(q_valid, dtype=bool)
            q_med = np.median(qn_unit[q_valid], axis=0)
            q_med_n = np.linalg.norm(q_med)
            if q_med_n > 1e-6:
                q_med /= q_med_n
                cos_med = np.einsum("ijk,k->ij", qn_unit, q_med)
                if float(np.percentile(cos_med[q_valid], 25)) > 0.35:
                    inv_q |= q_valid & (cos_med < 0.05)

            adj_h = q_valid[:, :-1] & q_valid[:, 1:]
            flip_h = adj_h & (np.einsum("ijk,ijk->ij", qn_unit[:, :-1], qn_unit[:, 1:]) < 0.0)
            adj_v = q_valid[:-1, :] & q_valid[1:, :]
            flip_v = adj_v & (np.einsum("ijk,ijk->ij", qn_unit[:-1, :], qn_unit[1:, :]) < 0.0)
            inv_q[:, 1:] |= flip_h
            inv_q[1:, :] |= flip_v
            if np.any(inv_q):
                bad_v[1:, 1:] |= inv_q

        n_bad = int(bad_v.sum())
        if n_bad == 0:
            break
        pruned_total += n_bad
        out.valid[bad_v] = False
        out.x[bad_v] = -1.0
        out.y[bad_v] = -1.0
        out.z[bad_v] = -1.0

    qm = compute_quad_metrics(out)
    return out, {"pruned_vertices": pruned_total, "remaining_inverted_quads": int(qm["inverted_quad_pairs"])}


def prune_exterior_phantoms(
    surface: TifXYZSurface,
    volume: ChunkedVolume,
    *,
    ct_zero_thresh: float = 0.5,
) -> tuple[TifXYZSurface, dict[str, int]]:
    """Prune masked-out exterior phantom wings (`CT <= ct_zero_thresh`) touching the surface boundary.

    Preserves interior dark cracks and voids that are enclosed by real papyrus tissue (`CT > ct_zero_thresh`).
    """
    out = surface.copy()
    v = out.valid
    if not np.any(v):
        return out, {"pruned_exterior_vertices": 0, "remaining_valid_vertices": 0}

    rr, cc = np.nonzero(v)
    ct_vals = volume.sample_points_trilinear(out.z[rr, cc], out.y[rr, cc], out.x[rr, cc])
    zero_mask = np.zeros(out.shape, dtype=bool)
    zero_mask[rr, cc] = ct_vals <= float(ct_zero_thresh)

    if not np.any(zero_mask):
        return out, {"pruned_exterior_vertices": 0, "remaining_valid_vertices": int(v.sum())}

    # Boundary seeds: zero-CT vertices on the grid perimeter OR 4-adjacent to invalid (-1) cells.
    border_seed = np.zeros(out.shape, dtype=bool)
    border_seed[0, :] = True
    border_seed[-1, :] = True
    border_seed[:, 0] = True
    border_seed[:, -1] = True
    inv_dil = ndimage.binary_dilation(~v, structure=ndimage.generate_binary_structure(2, 1))
    seed = zero_mask & (border_seed | inv_dil)

    exterior_zero = np.zeros(out.shape, dtype=bool)
    if np.any(seed):
        lbl, ncc = ndimage.label(zero_mask)
        if ncc > 0:
            touch_labels = np.unique(lbl[seed])
            touch_labels = touch_labels[touch_labels > 0]
            if touch_labels.size > 0:
                exterior_zero = np.isin(lbl, touch_labels)

    n_pruned = int(exterior_zero.sum())
    if n_pruned > 0:
        out.valid[exterior_zero] = False
        out.x[exterior_zero] = -1.0
        out.y[exterior_zero] = -1.0
        out.z[exterior_zero] = -1.0
    return out, {
        "pruned_exterior_vertices": n_pruned,
        "remaining_valid_vertices": int(out.valid.sum()),
    }


def detect_off_sheet_voids(
    surface: TifXYZSurface,
    volume: ChunkedVolume,
    *,
    ct_void_thresh: float | None = None,
    min_prominence_ct: float = 6.0,
    max_ridge_offset_vx: float = 3.5,
    normal_search_half: int = 8,
    min_component_cells: int = 3,
) -> VoidReport:
    """Detect vertices that drifted off the papyrus CT ridge into dark air voids or between wraps."""
    gh, gw = surface.shape
    v = surface.valid
    ct_surf = np.zeros((gh, gw), dtype=np.float32)
    prom_arr = np.zeros((gh, gw), dtype=np.float32)
    off_arr = np.zeros((gh, gw), dtype=np.float32)

    if not np.any(v):
        return VoidReport(
            void_mask=np.zeros((gh, gw), dtype=bool),
            on_sheet_mask=np.zeros((gh, gw), dtype=bool),
            ct_at_surface=ct_surf,
            ridge_prominence=prom_arr,
            ridge_offset_vx=off_arr,
            on_sheet_frac=0.0,
            void_frac=0.0,
            ct_void_thresh=0.0,
        )

    n_zyx = surface.compute_normals()
    rr, cc = np.nonzero(v)
    d_offs = np.arange(-int(normal_search_half), int(normal_search_half) + 1, dtype=np.float32)
    center_i = int(normal_search_half)

    pz = surface.z[rr, cc][:, None] + d_offs[None, :] * n_zyx[0, rr, cc][:, None]
    py = surface.y[rr, cc][:, None] + d_offs[None, :] * n_zyx[1, rr, cc][:, None]
    px = surface.x[rr, cc][:, None] + d_offs[None, :] * n_zyx[2, rr, cc][:, None]
    prof = volume.sample_points_trilinear(pz, py, px)
    prof_sm = ndimage.gaussian_filter1d(prof.astype(np.float32), sigma=0.9, axis=1)

    c_vals = prof_sm[:, center_i]
    near_lo = max(0, center_i - 2)
    near_hi = min(len(d_offs), center_i + 3)
    near_max = prof_sm[:, near_lo:near_hi].max(axis=1)
    k_peak = np.argmax(prof_sm, axis=1)
    peak_vals = prof_sm[np.arange(len(rr)), k_peak]
    prom = peak_vals - prof_sm.min(axis=1)
    peak_off = d_offs[k_peak]

    ct_surf[rr, cc] = c_vals
    prom_arr[rr, cc] = prom
    off_arr[rr, cc] = peak_off

    if ct_void_thresh is None:
        # Calibrate air vs papyrus split from sampled normal profiles.
        nz_vals = prof_sm[prof_sm > 5.0]
        if nz_vals.size > 0:
            p20 = float(np.percentile(nz_vals, 20.0))
            p80 = float(np.percentile(nz_vals, 80.0))
            thresh = p20 + 0.35 * max(p80 - p20, 10.0)
        else:
            thresh = 60.0
    else:
        thresh = float(ct_void_thresh)

    # Off-sheet if sitting in dark air/void OR significantly displaced from the local papyrus crest.
    raw_void_pts = (near_max < thresh) | (
        (np.abs(peak_off) > float(max_ridge_offset_vx))
        & (prom >= float(min_prominence_ct))
        & ((peak_vals - c_vals) > 0.45 * prom)
    )
    void_mask = np.zeros((gh, gw), dtype=bool)
    void_mask[rr, cc] = raw_void_pts

    # Remove isolated 1-2 pixel speckles so genuine cracks/excursions stay clean.
    if min_component_cells > 1 and np.any(void_mask):
        lbl, ncc = ndimage.label(void_mask)
        if ncc > 0:
            cnts = np.bincount(lbl.ravel())
            keep = cnts >= int(min_component_cells)
            keep[0] = False
            void_mask = keep[lbl]

    on_sheet = v & (~void_mask)
    n_v = int(v.sum())
    return VoidReport(
        void_mask=void_mask,
        on_sheet_mask=on_sheet,
        ct_at_surface=ct_surf,
        ridge_prominence=prom_arr,
        ridge_offset_vx=off_arr,
        on_sheet_frac=round(float(on_sheet.sum() / max(n_v, 1)), 4),
        void_frac=round(float(void_mask.sum() / max(n_v, 1)), 4),
        ct_void_thresh=round(thresh, 2),
    )


def detect_multi_mesh_overlaps(
    surfaces: Sequence[TifXYZSurface],
    *,
    names: Sequence[str] | None = None,
    coincidence_vx: float = 5.0,
    switch_sep_vx: float = 12.0,
    min_normal_cos: float = 0.78,
    min_overlap_cells: int = 12,
    duplicate_frac_thresh: float = 0.55,
) -> list[OverlapPairReport]:
    """Detect coincident duplicate windings (#3060) and partial sheet-switch overlaps (#3076)."""
    n = len(surfaces)
    mesh_names = list(names) if names is not None else [f"mesh_{i:02d}" for i in range(n)]
    if len(mesh_names) != n:
        raise ValueError("names length must match surfaces length")

    # Precompute valid 3D points, unit normals, and KD-trees per surface.
    cache: list[dict[str, Any]] = []
    for surf in surfaces:
        rr, cc = np.nonzero(surf.valid)
        if rr.size == 0:
            cache.append({"empty": True})
            continue
        pts = np.stack([surf.z[rr, cc], surf.y[rr, cc], surf.x[rr, cc]], axis=1).astype(np.float64)
        n_zyx = surf.compute_normals()
        norms = np.stack([n_zyx[0, rr, cc], n_zyx[1, rr, cc], n_zyx[2, rr, cc]], axis=1).astype(np.float64)
        bmin = pts.min(axis=0)
        bmax = pts.max(axis=0)
        cache.append(
            {
                "empty": False,
                "rr": rr,
                "cc": cc,
                "pts": pts,
                "norms": norms,
                "tree": cKDTree(pts),
                "bmin": bmin,
                "bmax": bmax,
                "shape": surf.shape,
            }
        )

    reports: list[OverlapPairReport] = []
    max_query = max(float(switch_sep_vx) * 2.5, float(coincidence_vx) * 4.0)

    for i in range(n):
        for j in range(i + 1, n):
            ca, cb = cache[i], cache[j]
            mask_a = np.zeros(surfaces[i].shape, dtype=bool)
            mask_b = np.zeros(surfaces[j].shape, dtype=bool)
            if ca["empty"] or cb["empty"]:
                continue
            # Fast AABB overlap reject.
            if np.any(ca["bmax"] + max_query < cb["bmin"]) or np.any(cb["bmax"] + max_query < ca["bmin"]):
                continue

            # Bidirectional nearest-neighbor normal-projected distance.
            da, ia = cb["tree"].query(ca["pts"], k=1, distance_upper_bound=max_query)
            ok_a = np.isfinite(da) & (ia < cb["pts"].shape[0])
            db, ib = ca["tree"].query(cb["pts"], k=1, distance_upper_bound=max_query)
            ok_b = np.isfinite(db) & (ib < ca["pts"].shape[0])

            if int(ok_a.sum()) < min_overlap_cells or int(ok_b.sum()) < min_overlap_cells:
                continue

            idx_a = np.flatnonzero(ok_a)
            nbr_b = ia[idx_a]
            dot_a = np.einsum("ij,ij->i", ca["norms"][idx_a], cb["norms"][nbr_b])
            aligned_a = np.abs(dot_a) >= float(min_normal_cos)
            if int(aligned_a.sum()) < min_overlap_cells:
                continue

            idx_a = idx_a[aligned_a]
            nbr_b = nbr_b[aligned_a]
            dp_a = cb["pts"][nbr_b] - ca["pts"][idx_a]
            signed_perp_a = np.einsum("ij,ij->i", dp_a, ca["norms"][idx_a])
            abs_perp_a = np.abs(signed_perp_a)
            coinc_a = abs_perp_a <= float(coincidence_vx)

            idx_b = np.flatnonzero(ok_b)
            nbr_a = ib[idx_b]
            dot_b = np.einsum("ij,ij->i", cb["norms"][idx_b], ca["norms"][nbr_a])
            aligned_b = np.abs(dot_b) >= float(min_normal_cos)
            idx_b = idx_b[aligned_b]
            nbr_a = nbr_a[aligned_b]
            dp_b = ca["pts"][nbr_a] - cb["pts"][idx_b]
            abs_perp_b = np.abs(np.einsum("ij,ij->i", dp_b, cb["norms"][idx_b]))
            coinc_b = abs_perp_b <= float(coincidence_vx)

            n_coinc_a = int(coinc_a.sum())
            n_coinc_b = int(coinc_b.sum())
            frac_a = float(n_coinc_a / max(ca["pts"].shape[0], 1))
            frac_b = float(n_coinc_b / max(cb["pts"].shape[0], 1))

            # Signed normal-order flip across well-separated regions signals an actual wrap crossing!
            far_mask = abs_perp_a >= float(switch_sep_vx) * 0.6
            if np.any(far_mask):
                pos_f = float(np.mean(signed_perp_a[far_mask] > 0.0))
                sign_flip = min(pos_f, 1.0 - pos_f)
            else:
                sign_flip = 0.0

            med_dp = float(np.median(abs_perp_a))
            p90_dp = float(np.percentile(abs_perp_a, 90.0))
            max_frac = max(frac_a, frac_b)

            if max_frac >= float(duplicate_frac_thresh) and p90_dp <= float(switch_sep_vx):
                cls = "duplicate"
            elif (n_coinc_a >= min_overlap_cells and n_coinc_b >= min_overlap_cells) or sign_flip >= 0.08:
                cls = "sheet_switch"
            else:
                cls = "adjacent_clean"

            # Coincidence mask uses 3D proximity too so cliff-border vertices whose finite-difference
            # normals are skewed by the sheet-switch jump itself are never missed.
            coinc_3d_a = ok_a & (da <= float(coincidence_vx))
            coinc_3d_b = ok_b & (db <= float(coincidence_vx))

            if cls in ("duplicate", "sheet_switch"):
                mask_a[ca["rr"][idx_a[coinc_a]], ca["cc"][idx_a[coinc_a]]] = True
                mask_b[cb["rr"][idx_b[coinc_b]], cb["cc"][idx_b[coinc_b]]] = True
                mask_a[ca["rr"][coinc_3d_a], ca["cc"][coinc_3d_a]] = True
                mask_b[cb["rr"][coinc_3d_b], cb["cc"][coinc_3d_b]] = True
                if cls == "sheet_switch" and sign_flip >= 0.08 and np.any(far_mask):
                    # Also flag the minority-sign crossed branch for quarantine.
                    dom_sign = 1.0 if float(np.median(signed_perp_a[far_mask])) >= 0.0 else -1.0
                    crossed = far_mask & ((signed_perp_a * dom_sign) < 0.0)
                    if np.any(crossed):
                        mask_a[ca["rr"][idx_a[crossed]], ca["cc"][idx_a[crossed]]] = True

            ov_bbox: list[list[float]] | None = None
            if np.any(coinc_a):
                ov_pts = ca["pts"][idx_a[coinc_a]]
                ov_bbox = [
                    [round(float(v), 2) for v in ov_pts.min(axis=0)],
                    [round(float(v), 2) for v in ov_pts.max(axis=0)],
                ]

            reports.append(
                OverlapPairReport(
                    name_a=mesh_names[i],
                    name_b=mesh_names[j],
                    classification=cls,
                    coincident_frac_a=round(frac_a, 4),
                    coincident_frac_b=round(frac_b, 4),
                    coincident_cells_a=n_coinc_a,
                    coincident_cells_b=n_coinc_b,
                    median_abs_dperp_vx=round(med_dp, 3),
                    p90_abs_dperp_vx=round(p90_dp, 3),
                    sign_flip_frac=round(sign_flip, 4),
                    switch_mask_a=mask_a,
                    switch_mask_b=mask_b,
                    overlap_bbox_zyx=ov_bbox,
                )
            )
    return reports
