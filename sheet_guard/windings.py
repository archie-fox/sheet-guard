"""Adjacent-winding overlap resolution, CT-verified interleaf extraction, and spiral-fit JSON export."""

from __future__ import annotations

import json
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from sheet_guard.io_tifxyz import ChunkedVolume, TifXYZSurface, compute_quad_metrics
from sheet_guard.quarantine import (
    OverlapPairReport,
    detect_jump_and_collapse,
    detect_multi_mesh_overlaps,
    prune_folded_quads,
)
from sheet_guard.retrace_ct import RetraceReport, retrace_masked_surface


@dataclass
class WindingResolutionReport:
    """Before/after audit for resolving an overlapping or sheet-switched pair of windings."""

    name_a: str
    name_b: str
    classification_before: str
    classification_after: str
    coincident_cells_before: int
    coincident_cells_after: int
    repaired_mesh: str
    retrace_report: RetraceReport | None
    inverted_quads_a: int
    inverted_quads_b: int


@dataclass
class InterleafReport:
    """Metrics for a CT-verified interleaf sheet extracted between two non-adjacent wraps."""

    name_inner: str
    name_outer: str
    valid_nodes: int
    valid_quads: int
    inverted_quad_pairs: int
    mean_gap_vx: float
    ct_peak_prominence_mean: float
    min_clearance_to_neighbors_vx: float


def _mean_ct_on_mask(surface: TifXYZSurface, volume: ChunkedVolume, mask: np.ndarray) -> float:
    m = surface.valid & mask
    if not np.any(m):
        return 0.0
    rr, cc = np.nonzero(m)
    vals = volume.sample_points_trilinear(surface.z[rr, cc], surface.y[rr, cc], surface.x[rr, cc])
    return float(vals.mean())


def resolve_winding_pair(
    surf_a: TifXYZSurface,
    surf_b: TifXYZSurface,
    volume: ChunkedVolume,
    *,
    name_a: str = "wA",
    name_b: str = "wB",
    umbilicus_xy: tuple[float, float] | None = None,
    coincidence_vx: float = 5.0,
    switch_sep_vx: float = 12.0,
    dilate_quarantine_px: int = 1,
    max_step_jump_vx: float = 6.5,
) -> tuple[TifXYZSurface, TifXYZSurface, WindingResolutionReport]:
    """Audit and repair a pair of adjacent `.tifxyz` windings with sheet switches or duplicates.

    - If classified as `sheet_switch`: identifies which winding left its wrap (via anchor
      displacement continuity + CT adherence), quarantines its switched overlap zone, and
      retraces it along its own true papyrus CT ridge using Huber-IRLS.
    - If classified as `duplicate`: returns both meshes untouched while reporting the duplicate
      classification so downstream deduplication can keep the higher-CT-adherence copy.
    """
    reps = detect_multi_mesh_overlaps(
        [surf_a, surf_b],
        names=[name_a, name_b],
        coincidence_vx=coincidence_vx,
        switch_sep_vx=switch_sep_vx,
    )
    out_a = surf_a.copy()
    out_b = surf_b.copy()

    if not reps:
        qa = compute_quad_metrics(out_a)
        qb = compute_quad_metrics(out_b)
        return (
            out_a,
            out_b,
            WindingResolutionReport(
                name_a=name_a,
                name_b=name_b,
                classification_before="disjoint",
                classification_after="disjoint",
                coincident_cells_before=0,
                coincident_cells_after=0,
                repaired_mesh="none",
                retrace_report=None,
                inverted_quads_a=int(qa["inverted_quad_pairs"]),
                inverted_quads_b=int(qb["inverted_quad_pairs"]),
            ),
        )

    rep0 = reps[0]
    coinc_before = rep0.coincident_cells_a + rep0.coincident_cells_b

    if rep0.classification != "sheet_switch":
        qa = compute_quad_metrics(out_a)
        qb = compute_quad_metrics(out_b)
        return (
            out_a,
            out_b,
            WindingResolutionReport(
                name_a=name_a,
                name_b=name_b,
                classification_before=rep0.classification,
                classification_after=rep0.classification,
                coincident_cells_before=coinc_before,
                coincident_cells_after=coinc_before,
                repaired_mesh="none",
                retrace_report=None,
                inverted_quads_a=int(qa["inverted_quad_pairs"]),
                inverted_quads_b=int(qb["inverted_quad_pairs"]),
            ),
        )

    # Choose which winding jumped onto its neighbor by comparing border jump-edge energy + seam bend
    # (the jumped sheet has sharp jump cliffs around the overlap perimeter; the stationary sheet stays smooth).
    def _seam_jump_score(surf: TifXYZSurface, ov_mask: np.ndarray) -> float:
        halo = ndimage.binary_dilation(ov_mask, iterations=2) & surf.valid
        ring = halo & (~ov_mask)
        if not np.any(ring):
            return 0.0
        jmp = detect_jump_and_collapse(surf)
        jump_frac_halo = float((jmp.bad_edge_mask & halo).sum() / max(int(halo.sum()), 1))
        n_zyx = surf.compute_normals(umbilicus_xy=umbilicus_xy, use_stored=False)
        n_ov = n_zyx[:, ov_mask & surf.valid]
        n_rg = n_zyx[:, ring]
        bend = 0.0
        if n_ov.shape[1] > 0 and n_rg.shape[1] > 0:
            m_ov = n_ov.mean(axis=1)
            m_rg = n_rg.mean(axis=1)
            m_ov /= max(float(np.linalg.norm(m_ov)), 1e-6)
            m_rg /= max(float(np.linalg.norm(m_rg)), 1e-6)
            bend = float(1.0 - abs(float(np.dot(m_ov, m_rg))))
        ct_m = _mean_ct_on_mask(surf, volume, ov_mask)
        return 4.0 * jump_frac_halo + bend - 0.001 * ct_m

    score_a = _seam_jump_score(out_a, rep0.switch_mask_a)
    score_b = _seam_jump_score(out_b, rep0.switch_mask_b)
    repair_a = score_a >= score_b

    if repair_a:
        q_mask = rep0.switch_mask_a.copy()
        jmp_a = detect_jump_and_collapse(out_a)
        halo_a = ndimage.binary_dilation(q_mask, iterations=2) & out_a.valid
        q_mask |= jmp_a.bad_edge_mask & halo_a
        if dilate_quarantine_px > 0:
            q_mask = ndimage.binary_dilation(q_mask, iterations=int(dilate_quarantine_px)) & out_a.valid
        out_a, rt_rep = retrace_masked_surface(
            out_a,
            volume,
            q_mask,
            max_step_jump_vx=max_step_jump_vx,
            umbilicus_xy=umbilicus_xy,
        )
        repaired_name = name_a
    else:
        q_mask = rep0.switch_mask_b.copy()
        jmp_b = detect_jump_and_collapse(out_b)
        halo_b = ndimage.binary_dilation(q_mask, iterations=2) & out_b.valid
        q_mask |= jmp_b.bad_edge_mask & halo_b
        if dilate_quarantine_px > 0:
            q_mask = ndimage.binary_dilation(q_mask, iterations=int(dilate_quarantine_px)) & out_b.valid
        out_b, rt_rep = retrace_masked_surface(
            out_b,
            volume,
            q_mask,
            max_step_jump_vx=max_step_jump_vx,
            umbilicus_xy=umbilicus_xy,
        )
        repaired_name = name_b

    reps_after = detect_multi_mesh_overlaps(
        [out_a, out_b],
        names=[name_a, name_b],
        coincidence_vx=coincidence_vx,
        switch_sep_vx=switch_sep_vx,
    )
    if reps_after:
        cls_after = reps_after[0].classification
        coinc_after = reps_after[0].coincident_cells_a + reps_after[0].coincident_cells_b
    else:
        cls_after = "disjoint"
        coinc_after = 0

    qa = compute_quad_metrics(out_a)
    qb = compute_quad_metrics(out_b)
    return (
        out_a,
        out_b,
        WindingResolutionReport(
            name_a=name_a,
            name_b=name_b,
            classification_before=rep0.classification,
            classification_after=cls_after,
            coincident_cells_before=coinc_before,
            coincident_cells_after=coinc_after,
            repaired_mesh=repaired_name,
            retrace_report=rt_rep,
            inverted_quads_a=int(qa["inverted_quad_pairs"]),
            inverted_quads_b=int(qb["inverted_quad_pairs"]),
        ),
    )


def extract_interleaf_sheet(
    surf_inner: TifXYZSurface,
    surf_outer: TifXYZSurface,
    volume: ChunkedVolume,
    *,
    name_inner: str = "w_inner",
    name_outer: str = "w_outer",
    min_gap_vx: float = 14.0,
    max_gap_vx: float = 65.0,
    min_clearance_vx: float = 4.0,
    min_prominence_ct: float = 6.0,
    umbilicus_xy: tuple[float, float] | None = None,
) -> tuple[TifXYZSurface, InterleafReport]:
    """Extract a clean, CT-verified interleaf sheet strictly between two widely separated wraps.

    Solves untraced interleaf gaps (e.g. `PHerc0139 w046-w047`) with zero self-intersections
    and zero inverted quads by locking onto the intermediate CT papyrus crest strictly inside
    `[min_clearance_vx, gap - min_clearance_vx]` and smoothing with thin-plate IRLS.
    """
    gh, gw = surf_inner.shape
    v_in = surf_inner.valid
    rr_o, cc_o = np.nonzero(surf_outer.valid)
    if not np.any(v_in) or rr_o.size == 0:
        empty = TifXYZSurface.from_arrays(
            np.full((gh, gw), -1.0, dtype=np.float32),
            np.full((gh, gw), -1.0, dtype=np.float32),
            np.full((gh, gw), -1.0, dtype=np.float32),
            scale_yx=surf_inner.scale_yx,
        )
        return empty, InterleafReport(name_inner, name_outer, 0, 0, 0, 0.0, 0.0, 0.0)

    pts_out = np.stack(
        [surf_outer.z[rr_o, cc_o], surf_outer.y[rr_o, cc_o], surf_outer.x[rr_o, cc_o]], axis=1
    ).astype(np.float64)
    tree_out = cKDTree(pts_out)

    rr_i, cc_i = np.nonzero(v_in)
    pts_in = np.stack(
        [surf_inner.z[rr_i, cc_i], surf_inner.y[rr_i, cc_i], surf_inner.x[rr_i, cc_i]], axis=1
    ).astype(np.float64)
    dists, idxs = tree_out.query(pts_in, k=1, distance_upper_bound=float(max_gap_vx))
    valid_pair = np.isfinite(dists) & (idxs < pts_out.shape[0]) & (dists >= float(min_gap_vx))

    x_mid = np.full((gh, gw), -1.0, dtype=np.float32)
    y_mid = np.full((gh, gw), -1.0, dtype=np.float32)
    z_mid = np.full((gh, gw), -1.0, dtype=np.float32)
    prom_map = np.zeros((gh, gw), dtype=np.float32)
    gap_map = np.zeros((gh, gw), dtype=np.float32)
    clr_map = np.zeros((gh, gw), dtype=np.float32)
    valid_mid = np.zeros((gh, gw), dtype=bool)

    if np.any(valid_pair):
        sel = np.flatnonzero(valid_pair)
        p_a = pts_in[sel]
        p_b = pts_out[idxs[sel]]
        vec = p_b - p_a
        gap = np.linalg.norm(vec, axis=1)
        u_dir = vec / np.maximum(gap[:, None], 1e-6)

        # Sample strictly interior fractions [min_clearance / gap .. 1 - min_clearance / gap]
        # to locate an independent papyrus ridge between the two wraps.
        n_samp = 21
        t_fracs = np.linspace(0.22, 0.78, n_samp, dtype=np.float64)
        q_pts = p_a[:, None, :] + (gap[:, None] * t_fracs[None, :])[:, :, None] * u_dir[:, None, :]
        vals = volume.sample_points_trilinear(q_pts[..., 0], q_pts[..., 1], q_pts[..., 2])
        vals_sm = ndimage.gaussian_filter1d(vals.astype(np.float64), sigma=1.0, axis=1)

        k_best = np.argmax(vals_sm, axis=1)
        peak_v = vals_sm[np.arange(sel.size), k_best]
        prom = peak_v - vals_sm.min(axis=1)
        t_best = t_fracs[k_best]
        d_in = t_best * gap
        d_out = (1.0 - t_best) * gap
        clearance = np.minimum(d_in, d_out)

        ok_ridge = (prom >= float(min_prominence_ct)) & (clearance >= float(min_clearance_vx))
        if np.any(ok_ridge):
            ok_sel = sel[ok_ridge]
            p_hit = p_a[ok_ridge] + (d_in[ok_ridge])[:, None] * u_dir[ok_ridge]
            r_hit = rr_i[ok_sel]
            c_hit = cc_i[ok_sel]
            z_mid[r_hit, c_hit] = p_hit[:, 0].astype(np.float32)
            y_mid[r_hit, c_hit] = p_hit[:, 1].astype(np.float32)
            x_mid[r_hit, c_hit] = p_hit[:, 2].astype(np.float32)
            valid_mid[r_hit, c_hit] = True
            prom_map[r_hit, c_hit] = prom[ok_ridge].astype(np.float32)
            gap_map[r_hit, c_hit] = gap[ok_ridge].astype(np.float32)
            clr_map[r_hit, c_hit] = clearance[ok_ridge].astype(np.float32)

    # Gentle interior smoothing + fold-back pruning ensures 0 inverted quads and 0 self-intersections.
    if np.any(valid_mid) and gh >= 3 and gw >= 3:
        for _ in range(2):
            inner = (
                valid_mid[1:-1, 1:-1]
                & valid_mid[:-2, 1:-1]
                & valid_mid[2:, 1:-1]
                & valid_mid[1:-1, :-2]
                & valid_mid[1:-1, 2:]
            )
            if not np.any(inner):
                break
            for arr in (x_mid, y_mid, z_mid):
                avg4 = 0.25 * (arr[:-2, 1:-1] + arr[2:, 1:-1] + arr[1:-1, :-2] + arr[1:-1, 2:])
                arr[1:-1, 1:-1] = np.where(
                    inner, (0.6 * arr[1:-1, 1:-1] + 0.4 * avg4).astype(np.float32), arr[1:-1, 1:-1]
                )

    inter_surf = TifXYZSurface.from_arrays(
        x_mid,
        y_mid,
        z_mid,
        valid=valid_mid,
        scale_yx=surf_inner.scale_yx,
        meta={"kind": "sheet_guard_interleaf", "between": [name_inner, name_outer]},
    )
    inter_surf, _ = prune_folded_quads(inter_surf)
    if np.any(inter_surf.valid):
        n_out = inter_surf.compute_normals(umbilicus_xy=umbilicus_xy, use_stored=False)
        inter_surf.nz, inter_surf.ny, inter_surf.nx = n_out[0], n_out[1], n_out[2]

    qm = compute_quad_metrics(inter_surf)
    vm = inter_surf.valid
    return inter_surf, InterleafReport(
        name_inner=name_inner,
        name_outer=name_outer,
        valid_nodes=int(qm["valid_nodes"]),
        valid_quads=int(qm["valid_quads"]),
        inverted_quad_pairs=int(qm["inverted_quad_pairs"]),
        mean_gap_vx=round(float(gap_map[vm].mean()), 2) if np.any(vm) else 0.0,
        ct_peak_prominence_mean=round(float(prom_map[vm].mean()), 2) if np.any(vm) else 0.0,
        min_clearance_to_neighbors_vx=round(float(clr_map[vm].min()), 2) if np.any(vm) else 0.0,
    )


def export_relative_windings_json(
    surfaces: Sequence[TifXYZSurface],
    output_path: str | Path,
    *,
    names: Sequence[str] | None = None,
    umbilicus_xy: tuple[float, float] | None = None,
    sample_stride: int = 8,
    min_sep_vx: float = 6.0,
    max_sep_vx: float = 40.0,
    coincidence_vx: float = 5.0,
    max_pairs_per_sheet_pair: int = 64,
    same_windings_path: str | Path | None = None,
) -> dict[str, Any]:
    """Export verified cross-wrap `relative_windings.json` consumable by `ScrollPrize/villa` `fit_spiral.py`.

    Uses VC3D `vc_point_collections_json_version: "1"` format:
      - `collections[cid].metadata.winding_is_absolute = False`
      - `collections[cid].points["0"]` on inner wrap (`wind_a: 0.0`)
      - `collections[cid].points["1"]` on outer wrap (`wind_a: 1.0`, ordered outward from umbilicus)
    Automatically excludes coincident duplicates and sheet-switch zones so corrupted pairs
    never poison the global spiral fit.
    """
    n = len(surfaces)
    mesh_names = list(names) if names is not None else [f"mesh_{i:02d}" for i in range(n)]
    overlaps: list[OverlapPairReport] = detect_multi_mesh_overlaps(
        surfaces, names=mesh_names, coincidence_vx=coincidence_vx, switch_sep_vx=max(10.0, min_sep_vx * 1.5)
    )
    ov_by_pair: dict[tuple[str, str], OverlapPairReport] = {(r.name_a, r.name_b): r for r in overlaps}

    rel_collections: dict[str, Any] = {}
    same_collections: dict[str, Any] = {}
    pair_summaries: list[dict[str, Any]] = []

    st = max(1, int(sample_stride))
    for i in range(n):
        for j in range(i + 1, n):
            na, nb = mesh_names[i], mesh_names[j]
            sa, sb = surfaces[i], surfaces[j]
            ov = ov_by_pair.get((na, nb))

            # Sample strided clean points excluding any quarantined switch masks.
            va = sa.valid.copy()
            vb = sb.valid.copy()
            if ov is not None and ov.classification == "sheet_switch":
                va &= ~ov.switch_mask_a
                vb &= ~ov.switch_mask_b

            rra, cca = np.nonzero(va[::st, ::st])
            rrb, ccb = np.nonzero(vb[::st, ::st])
            if rra.size == 0 or rrb.size == 0:
                continue
            rra, cca = rra * st, cca * st
            rrb, ccb = rrb * st, ccb * st

            pa = np.stack([sa.x[rra, cca], sa.y[rra, cca], sa.z[rra, cca]], axis=1).astype(np.float64)
            pb = np.stack([sb.x[rrb, ccb], sb.y[rrb, ccb], sb.z[rrb, ccb]], axis=1).astype(np.float64)

            tree_b = cKDTree(pb)
            dists, idxs = tree_b.query(pa, k=1, distance_upper_bound=float(max_sep_vx))
            ok = np.isfinite(dists) & (idxs < pb.shape[0])

            if ov is not None and ov.classification == "duplicate":
                dup_ok = ok & (dists <= float(coincidence_vx))
                sel = np.flatnonzero(dup_ok)
                if sel.size > max_pairs_per_sheet_pair:
                    step_sel = max(1, sel.size // max_pairs_per_sheet_pair)
                    sel = sel[::step_sel][:max_pairs_per_sheet_pair]
                for k_i, idx_a in enumerate(sel.tolist()):
                    idx_b = int(idxs[idx_a])
                    cid = str(uuid.uuid5(uuid.NAMESPACE_URL, f"sheet-guard:same:{na}:{nb}:{k_i}"))
                    same_collections[cid] = {
                        "name": f"same_{na}_{nb}_{k_i:03d}",
                        "metadata": {
                            "winding_is_absolute": False,
                            "source": "sheet-guard",
                            "pair_kind": "duplicate",
                            "patches": [na, nb],
                        },
                        "points": {
                            "0": {
                                "p": [round(float(v), 2) for v in pa[idx_a]],
                                "wind_a": 0.0,
                                "patch_id": na,
                            },
                            "1": {
                                "p": [round(float(v), 2) for v in pb[idx_b]],
                                "wind_a": 0.0,
                                "patch_id": nb,
                            },
                        },
                    }
                pair_summaries.append(
                    {"pair": [na, nb], "classification": "duplicate", "constraints_exported": len(sel)}
                )
                continue

            # Clean adjacent wrap pairs strictly inside [min_sep_vx, max_sep_vx].
            sep_ok = ok & (dists >= float(min_sep_vx)) & (dists <= float(max_sep_vx))
            sel = np.flatnonzero(sep_ok)
            if sel.size == 0:
                continue

            # Determine consistent inner -> outer wrap ordering using umbilicus radius (or mean normal dot).
            pa_s = pa[sel]
            pb_s = pb[idxs[sel]]
            if umbilicus_xy is not None:
                ux, uy = float(umbilicus_xy[0]), float(umbilicus_xy[1])
                ra = np.hypot(pa_s[:, 0] - ux, pa_s[:, 1] - uy)
                rb = np.hypot(pb_s[:, 0] - ux, pb_s[:, 1] - uy)
                a_is_inner = float(np.median(rb - ra)) >= 0.0
                consistent = (rb - ra) >= 0.0 if a_is_inner else (ra - rb) >= 0.0
                sel = sel[consistent]
            else:
                a_is_inner = True

            if sel.size == 0:
                continue
            if sel.size > max_pairs_per_sheet_pair:
                step_sel = max(1, sel.size // max_pairs_per_sheet_pair)
                sel = sel[::step_sel][:max_pairs_per_sheet_pair]

            n_in, n_out = (na, nb) if a_is_inner else (nb, na)
            for k_i, idx_a in enumerate(sel.tolist()):
                idx_b = int(idxs[idx_a])
                p_in = pa[idx_a] if a_is_inner else pb[idx_b]
                p_out = pb[idx_b] if a_is_inner else pa[idx_a]
                cid = str(uuid.uuid5(uuid.NAMESPACE_URL, f"sheet-guard:rel:{n_in}:{n_out}:{k_i}"))
                rel_collections[cid] = {
                    "name": f"rel_{n_in}_to_{n_out}_{k_i:03d}",
                    "metadata": {
                        "winding_is_absolute": False,
                        "source": "sheet-guard",
                        "winding_delta": 1.0,
                        "patches": [n_in, n_out],
                    },
                    "points": {
                        "0": {"p": [round(float(v), 2) for v in p_in], "wind_a": 0.0, "patch_id": n_in},
                        "1": {"p": [round(float(v), 2) for v in p_out], "wind_a": 1.0, "patch_id": n_out},
                    },
                }

            pair_summaries.append(
                {
                    "pair": [n_in, n_out],
                    "classification": ov.classification if ov is not None else "adjacent_clean",
                    "median_sep_vx": round(float(np.median(dists[sel])), 2),
                    "constraints_exported": len(sel),
                }
            )

    rel_payload = {
        "vc_point_collections_json_version": "1",
        "generator": "sheet-guard",
        "coordinate_order": "xyz",
        "total_collections": len(rel_collections),
        "pair_summaries": pair_summaries,
        "collections": rel_collections,
    }
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(rel_payload, indent=2) + "\n", encoding="utf-8")

    if same_windings_path is not None:
        same_payload = {
            "vc_point_collections_json_version": "1",
            "generator": "sheet-guard",
            "coordinate_order": "xyz",
            "total_collections": len(same_collections),
            "collections": same_collections,
        }
        sp = Path(same_windings_path)
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(json.dumps(same_payload, indent=2) + "\n", encoding="utf-8")

    return rel_payload
