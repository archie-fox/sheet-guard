"""CT-guided expanding-ring Huber-IRLS curved-sheet retracing and zero-CT biharmonic baseline."""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import interpolate, ndimage, sparse
from scipy.sparse.linalg import spsolve

from sheet_guard.io_tifxyz import ChunkedVolume, TifXYZSurface, compute_quad_metrics
from sheet_guard.quarantine import prune_folded_quads


@dataclass
class RetraceReport:
    """Summary metrics from CT-guided Huber-IRLS surface retracing."""

    cells_retraced: int
    anchor_cells: int
    ct_locked_cells: int
    void_bridged_cells: int
    ct_locked_frac: float
    mean_shift_vx: float
    max_shift_vx: float
    p95_shift_vx: float
    inverted_quads_after: int
    elapsed_s: float


def _huber_penalty(d: np.ndarray, delta: float = 2.5) -> np.ndarray:
    ad = np.abs(d)
    return np.where(ad <= delta, 0.5 * ad * ad, delta * (ad - 0.5 * delta))


def _predict_from_solved_neighbors(
    h_grid: np.ndarray,
    conf_grid: np.ndarray,
    solved: np.ndarray,
    i: int,
    j: int,
    radius: int = 2,
) -> tuple[float, float, float]:
    """Fit confidence-weighted local tangent plane `h(di, dj) = a + b*di + c*dj` over solved neighbors."""
    gh, gw = h_grid.shape
    pts_di: list[float] = []
    pts_dj: list[float] = []
    pts_h: list[float] = []
    pts_w: list[float] = []
    for ni in range(max(0, i - radius), min(gh, i + radius + 1)):
        for nj in range(max(0, j - radius), min(gw, j + radius + 1)):
            if not solved[ni, nj]:
                continue
            di = float(ni - i)
            dj = float(nj - j)
            d2 = di * di + dj * dj
            w = float(max(conf_grid[ni, nj], 0.05)) * math.exp(-d2 / 3.0)
            pts_di.append(di)
            pts_dj.append(dj)
            pts_h.append(float(h_grid[ni, nj]))
            pts_w.append(w)

    if not pts_h:
        return 0.0, 0.0, 0.0
    w_arr = np.asarray(pts_w, dtype=np.float64)
    h_arr = np.asarray(pts_h, dtype=np.float64)
    if len(pts_h) < 3:
        return float((w_arr * h_arr).sum() / max(float(w_arr.sum()), 1e-8)), 0.0, 0.0

    # Ridge on slope terms prevents ill-conditioning on collinear boundary rings.
    x_mat = np.stack([np.ones(len(pts_h), dtype=np.float64), np.asarray(pts_di), np.asarray(pts_dj)], axis=1)
    xw = x_mat * w_arr[:, None]
    ata = x_mat.T @ xw + np.diag([1e-8, 0.02, 0.02])
    atb = x_mat.T @ (w_arr * h_arr)
    try:
        coeff = np.linalg.solve(ata, atb)
        return float(coeff[0]), float(np.clip(coeff[1], -14.0, 14.0)), float(np.clip(coeff[2], -14.0, 14.0))
    except np.linalg.LinAlgError:
        return float((w_arr * h_arr).sum() / max(float(w_arr.sum()), 1e-8)), 0.0, 0.0


def _smooth_thin_plate_irls(
    h_raw: np.ndarray,
    conf: np.ndarray,
    *,
    pin_mask: np.ndarray | None = None,
    active_mask: np.ndarray | None = None,
    n_iters: int = 3,
    lam_curv: float = 0.22,
    huber_delta: float = 2.0,
) -> np.ndarray:
    """Confidence-weighted thin-plate (second-difference) IRLS smoothing preserving dome curvature."""
    h = h_raw.astype(np.float64, copy=True)
    gh, gw = h.shape
    if gh < 5 or gw < 5:
        return h

    w_data = np.clip(conf.astype(np.float64), 0.04, 1.0)
    if pin_mask is not None:
        w_data = np.where(pin_mask, 8.0, w_data)
    else:
        w_data[gh // 2, gw // 2] = 4.0

    for _ in range(n_iters):
        target_u = h.copy()
        target_v = h.copy()
        target_u[1:-1, :] = 0.5 * (h[:-2, :] + h[2:, :])
        target_v[:, 1:-1] = 0.5 * (h[:, :-2] + h[:, 2:])
        target_u[0, :] = 2.0 * h[1, :] - h[2, :]
        target_u[-1, :] = 2.0 * h[-2, :] - h[-3, :]
        target_v[:, 0] = 2.0 * h[:, 1] - h[:, 2]
        target_v[:, -1] = 2.0 * h[:, -2] - h[:, -3]
        h_smooth = 0.5 * (target_u + target_v)

        resid = np.abs(h - h_smooth)
        irls_w = (
            lam_curv
            * (1.0 + 2.5 * (1.0 - np.minimum(w_data, 1.0)))
            * np.minimum(1.0, huber_delta / np.maximum(resid, 1e-4))
        )
        h_next = (w_data * h_raw + irls_w * h_smooth) / np.maximum(w_data + irls_w, 1e-6)
        h = np.where(active_mask, h_next, h) if active_mask is not None else h_next
        if pin_mask is not None:
            h = np.where(pin_mask, h_raw, h)
    return h


def track_curved_sheet_patch(
    vol: ChunkedVolume,
    p0: np.ndarray,
    n0: np.ndarray,
    u_hat: np.ndarray,
    v_hat: np.ndarray,
    *,
    field_vx: int = 256,
    coarse_step: int = 16,
    search_half: int = 16,
    huber_delta: float = 2.5,
    huber_lam: float = 0.10,
    min_prominence_ct: float = 6.0,
) -> dict[str, Any]:
    """Track a curved 3D papyrus sheet `h(u, v)` outward in Chebyshev rings without jumping wraps."""
    t0 = time.perf_counter()
    p0_f = np.asarray(p0, dtype=np.float64)
    n0_f = np.asarray(n0, dtype=np.float64)
    u_f = np.asarray(u_hat, dtype=np.float64)
    v_f = np.asarray(v_hat, dtype=np.float64)

    n_half = max(2, round(field_vx / (2.0 * coarse_step)))
    g_sz = 2 * n_half + 1
    actual_field_vx = 2 * n_half * coarse_step
    u_coarse = (np.arange(g_sz, dtype=np.float64) - n_half) * float(coarse_step)
    v_coarse = (np.arange(g_sz, dtype=np.float64) - n_half) * float(coarse_step)

    h_coarse = np.zeros((g_sz, g_sz), dtype=np.float64)
    conf_coarse = np.zeros((g_sz, g_sz), dtype=np.float64)
    solved = np.zeros((g_sz, g_sz), dtype=bool)
    ic = jc = n_half
    conf_coarse[ic, jc] = 1.0
    solved[ic, jc] = True

    d_offs = np.arange(-search_half, search_half + 1, dtype=np.float64)
    n_d = len(d_offs)
    mini_offs = np.array([-3.0, 0.0, 3.0], dtype=np.float64)
    mu, mv = np.meshgrid(mini_offs, mini_offs, indexing="ij")
    mu_flat, mv_flat = mu.ravel(), mv.ravel()
    n_mini = len(mu_flat)

    for r in range(1, n_half + 1):
        ring_nodes = [
            (i, j)
            for i in range(ic - r, ic + r + 1)
            for j in range(jc - r, jc + r + 1)
            if max(abs(i - ic), abs(j - jc)) == r
        ]
        ring_nodes.sort(key=lambda ij: (ij[0] - ic) ** 2 + (ij[1] - jc) ** 2)

        preds = [
            _predict_from_solved_neighbors(h_coarse, conf_coarse, solved, i, j, radius=2)
            for i, j in ring_nodes
        ]
        n_ring = len(ring_nodes)
        u_nodes = np.array([u_coarse[i] for i, _ in ring_nodes], dtype=np.float64)
        v_nodes = np.array([v_coarse[j] for _, j in ring_nodes], dtype=np.float64)
        h_preds = np.array([pr[0] for pr in preds], dtype=np.float64)
        su_arr = np.array([pr[1] / float(coarse_step) for pr in preds], dtype=np.float64)
        sv_arr = np.array([pr[2] / float(coarse_step) for pr in preds], dtype=np.float64)

        u_q = u_nodes[:, None, None] + mu_flat[None, None, :]
        v_q = v_nodes[:, None, None] + mv_flat[None, None, :]
        h_q = (
            h_preds[:, None, None]
            + d_offs[None, :, None]
            + su_arr[:, None, None] * mu_flat[None, None, :]
            + sv_arr[:, None, None] * mv_flat[None, None, :]
        )
        pz = p0_f[0] + u_q * u_f[0] + v_q * v_f[0] + h_q * n0_f[0]
        py = p0_f[1] + u_q * u_f[1] + v_q * v_f[1] + h_q * n0_f[1]
        px = p0_f[2] + u_q * u_f[2] + v_q * v_f[2] + h_q * n0_f[2]

        vals = vol.sample_points_trilinear(pz, py, px).reshape(n_ring, n_d, n_mini).mean(axis=2)

        max_jump = 9.0 if r == 1 else 6.5
        trust_mask = np.abs(d_offs) <= max_jump
        pen = huber_lam * _huber_penalty(d_offs, delta=huber_delta)

        for idx, (i, j) in enumerate(ring_nodes):
            prof = ndimage.gaussian_filter1d(vals[idx].astype(np.float64), sigma=1.1)
            prom = float(prof[trust_mask].max() - prof[trust_mask].min())
            if prom < float(min_prominence_ct):
                h_coarse[i, j] = float(h_preds[idx])
                conf_coarse[i, j] = 0.08
                solved[i, j] = True
                continue

            is_loc_max = np.zeros(n_d, dtype=np.float64)
            is_loc_max[1:-1] = ((prof[1:-1] >= prof[:-2]) & (prof[1:-1] >= prof[2:])).astype(np.float64)
            score = (prof - float(prof[trust_mask].min())) / 15.0 + 0.12 * is_loc_max - pen
            score = np.where(trust_mask, score, -1e9)
            k_best = int(np.argmax(score))

            if 1 <= k_best <= n_d - 2 and trust_mask[k_best - 1] and trust_mask[k_best + 1]:
                denom = prof[k_best - 1] - 2.0 * prof[k_best] + prof[k_best + 1]
                sub = 0.5 * (prof[k_best - 1] - prof[k_best + 1]) / denom if denom < -1e-5 else 0.0
                sub = float(np.clip(sub, -0.5, 0.5))
            else:
                sub = 0.0

            h_coarse[i, j] = float(h_preds[idx] + d_offs[k_best] + sub)
            conf_coarse[i, j] = float(np.clip(prom / 22.0, 0.25, 1.0))
            solved[i, j] = True

    h_reg = _smooth_thin_plate_irls(h_coarse, conf_coarse, n_iters=3, lam_curv=0.22, huber_delta=2.0)

    spline = interpolate.RectBivariateSpline(u_coarse, v_coarse, h_reg, kx=3, ky=3)
    hw = actual_field_vx
    u_full = np.linspace(u_coarse[0], u_coarse[-1], hw, dtype=np.float64)
    v_full = np.linspace(v_coarse[0], v_coarse[-1], hw, dtype=np.float64)
    h_full = spline(u_full, v_full).astype(np.float32)
    dh_du = spline(u_full, v_full, dx=1, dy=0).astype(np.float32)
    dh_dv = spline(u_full, v_full, dx=0, dy=1).astype(np.float32)

    n_loc = (
        n0_f.astype(np.float32)[None, None, :]
        - dh_du[:, :, None] * u_f.astype(np.float32)[None, None, :]
        - dh_dv[:, :, None] * v_f.astype(np.float32)[None, None, :]
    )
    n_loc /= np.maximum(np.linalg.norm(n_loc, axis=-1, keepdims=True), 1e-6)
    uu_f, vv_f = np.meshgrid(u_full.astype(np.float32), v_full.astype(np.float32), indexing="ij")
    grid_zyx = (
        p0_f.astype(np.float32)[None, None, :]
        + uu_f[:, :, None] * u_f.astype(np.float32)[None, None, :]
        + vv_f[:, :, None] * v_f.astype(np.float32)[None, None, :]
        + h_full[:, :, None] * n0_f.astype(np.float32)[None, None, :]
    ).astype(np.float32)

    grad_mag = np.sqrt(dh_du * dh_du + dh_dv * dh_dv)
    return {
        "u_full": u_full.astype(np.float32),
        "v_full": v_full.astype(np.float32),
        "u_coarse": u_coarse.astype(np.float32),
        "v_coarse": v_coarse.astype(np.float32),
        "h_coarse": h_reg.astype(np.float32),
        "conf_coarse": conf_coarse.astype(np.float32),
        "h_full": h_full,
        "grid_zyx": grid_zyx,
        "n_local": n_loc.astype(np.float32),
        "stats": {
            "field_vx": int(hw),
            "coarse_grid": int(g_sz),
            "coarse_step_vx": int(coarse_step),
            "h_span_vx": round(float(h_full.max() - h_full.min()), 2),
            "p95_grad": round(float(np.percentile(grad_mag, 95.0)), 4),
            "mean_conf": round(float(conf_coarse.mean()), 4),
            "track_elapsed_s": round(time.perf_counter() - t0, 3),
        },
    }


def _solve_thin_plate_grid_fill(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    anchor_mask: np.ndarray,
    fill_mask: np.ndarray,
    *,
    biharmonic_weight: float = 0.85,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact sparse thin-plate (biharmonic + membrane) coordinate continuation over `fill_mask`."""
    gh, gw = x.shape
    target = fill_mask & (~anchor_mask)
    if not np.any(target) or not np.any(anchor_mask):
        return x.copy(), y.copy(), z.copy()

    # Include a 2-pixel anchor collar around target so the sparse solve stays tiny even on huge meshes.
    active = ndimage.binary_dilation(target, iterations=2) & (target | anchor_mask)
    unk_mask = target
    unk_idx = np.full((gh, gw), -1, dtype=np.int32)
    ur, uc = np.nonzero(unk_mask)
    n_unk = int(ur.size)
    unk_idx[ur, uc] = np.arange(n_unk, dtype=np.int32)

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    rhs_x = np.zeros(n_unk, dtype=np.float64)
    rhs_y = np.zeros(n_unk, dtype=np.float64)
    rhs_z = np.zeros(n_unk, dtype=np.float64)

    # Second-difference stencils (curvature-preserving!) + small first-difference membrane stabilizer.
    w_bih = float(biharmonic_weight)
    w_mem = max(0.05, 1.0 - w_bih)

    def _add_stencil(row_eq: int, terms: list[tuple[int, int, float]], weight: float) -> None:
        # Normal equation contribution: weight * (sum_k c_k u_k)^2 -> derivative w.r.t u_row_eq.
        c_self = 0.0
        for rr_t, cc_t, coef in terms:
            if unk_idx[rr_t, cc_t] == row_eq:
                c_self += coef
        if abs(c_self) < 1e-12:
            return
        scale = weight * c_self
        for rr_t, cc_t, coef in terms:
            idx_t = int(unk_idx[rr_t, cc_t])
            if idx_t >= 0:
                rows.append(row_eq)
                cols.append(idx_t)
                vals.append(scale * coef)
            else:
                rhs_x[row_eq] -= scale * coef * float(x[rr_t, cc_t])
                rhs_y[row_eq] -= scale * coef * float(y[rr_t, cc_t])
                rhs_z[row_eq] -= scale * coef * float(z[rr_t, cc_t])

    # Build sparse normal equations for every 2nd-diff and 1st-diff stencil touching active cells.
    for k in range(n_unk):
        r, c = int(ur[k]), int(uc[k])
        # Vertical 2nd differences involving (r, c)
        for center_r in (r - 1, r, r + 1):
            if (
                1 <= center_r <= gh - 2
                and active[center_r - 1, c]
                and active[center_r, c]
                and active[center_r + 1, c]
            ):
                _add_stencil(k, [(center_r - 1, c, 1.0), (center_r, c, -2.0), (center_r + 1, c, 1.0)], w_bih)
        # Horizontal 2nd differences involving (r, c)
        for center_c in (c - 1, c, c + 1):
            if (
                1 <= center_c <= gw - 2
                and active[r, center_c - 1]
                and active[r, center_c]
                and active[r, center_c + 1]
            ):
                _add_stencil(k, [(r, center_c - 1, 1.0), (r, center_c, -2.0), (r, center_c + 1, 1.0)], w_bih)
        # Mixed twist (d^2 / du dv) stencils for smooth corners
        for r0 in (r - 1, r):
            for c0 in (c - 1, c):
                if (
                    0 <= r0 <= gh - 2
                    and 0 <= c0 <= gw - 2
                    and active[r0, c0]
                    and active[r0, c0 + 1]
                    and active[r0 + 1, c0]
                    and active[r0 + 1, c0 + 1]
                ):
                    _add_stencil(
                        k,
                        [(r0, c0, 1.0), (r0, c0 + 1, -1.0), (r0 + 1, c0, -1.0), (r0 + 1, c0 + 1, 1.0)],
                        0.5 * w_bih,
                    )
        # 1st-difference membrane terms ensure SPD matrix even on thin 1-px borders.
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < gh and 0 <= nc < gw and active[nr, nc]:
                _add_stencil(k, [(r, c, 1.0), (nr, nc, -1.0)], w_mem)

    # Tiny diagonal stabilizer for disconnected islands.
    for k in range(n_unk):
        rows.append(k)
        cols.append(k)
        vals.append(1e-7)
        if np.isfinite(x[ur[k], uc[k]]) and x[ur[k], uc[k]] >= 0.0:
            rhs_x[k] += 1e-7 * float(x[ur[k], uc[k]])
            rhs_y[k] += 1e-7 * float(y[ur[k], uc[k]])
            rhs_z[k] += 1e-7 * float(z[ur[k], uc[k]])

    mat = sparse.coo_matrix((vals, (rows, cols)), shape=(n_unk, n_unk)).tocsc()
    sol_x = spsolve(mat, rhs_x)
    sol_y = spsolve(mat, rhs_y)
    sol_z = spsolve(mat, rhs_z)

    xo, yo, zo = x.copy(), y.copy(), z.copy()
    xo[ur, uc] = sol_x.astype(np.float32)
    yo[ur, uc] = sol_y.astype(np.float32)
    zo[ur, uc] = sol_z.astype(np.float32)
    return xo, yo, zo


def inpaint_zero_ct_biharmonic(
    surface: TifXYZSurface,
    hole_mask: np.ndarray,
    *,
    biharmonic_weight: float = 0.88,
) -> TifXYZSurface:
    """Zero-CT thin-plate/biharmonic hole continuation baseline (no CT guidance)."""
    hole = np.asarray(hole_mask, dtype=bool)
    anchors = surface.valid & (~hole)
    xo, yo, zo = _solve_thin_plate_grid_fill(
        surface.x,
        surface.y,
        surface.z,
        anchors,
        hole,
        biharmonic_weight=biharmonic_weight,
    )
    out = surface.copy()
    out.x, out.y, out.z = xo, yo, zo
    out.valid = anchors | hole
    return out


def _bfs_rings_from_anchors(anchor_mask: np.ndarray, target_mask: np.ndarray) -> list[list[tuple[int, int]]]:
    """Partition `target_mask` into geodesic 8-connected expanding rings marching away from `anchor_mask`."""
    gh, gw = anchor_mask.shape
    dist = np.full((gh, gw), -1, dtype=np.int32)
    q: deque[tuple[int, int]] = deque()
    ar, ac = np.nonzero(anchor_mask)
    for r, c in zip(ar.tolist(), ac.tolist(), strict=True):
        dist[r, c] = 0
        # Seed only anchor pixels bordering target_mask.
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < gh and 0 <= nc < gw and target_mask[nr, nc]:
                q.append((r, c))
                break

    max_ring = 0
    while q:
        r, c = q.popleft()
        d_next = dist[r, c] + 1
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < gh and 0 <= nc < gw and target_mask[nr, nc] and dist[nr, nc] < 0:
                dist[nr, nc] = d_next
                max_ring = max(max_ring, d_next)
                q.append((nr, nc))

    rings: list[list[tuple[int, int]]] = [[] for _ in range(max_ring)]
    tr, tc = np.nonzero(target_mask & (dist > 0))
    for r, c in zip(tr.tolist(), tc.tolist(), strict=True):
        rings[dist[r, c] - 1].append((r, c))
    return [rg for rg in rings if rg]


def retrace_masked_surface(
    surface: TifXYZSurface,
    volume: ChunkedVolume,
    quarantine_mask: np.ndarray,
    *,
    search_half_vx: int = 16,
    max_step_jump_vx: float = 6.5,
    huber_delta: float = 2.5,
    huber_lam: float = 0.10,
    min_prominence_ct: float = 6.0,
    thin_plate_iters: int = 4,
    lam_curv: float = 0.25,
    prune_folds: bool = True,
    umbilicus_xy: tuple[float, float] | None = None,
) -> tuple[TifXYZSurface, RetraceReport]:
    """Bridge holes, 8-col stripes, void drifts, or quarantined sheet switches via CT-guided Huber-IRLS.

    Starts from verified anchor cells `surface.valid & ~quarantine_mask`, builds a smooth
    thin-plate baseline surface + unit normals across `quarantine_mask`, then marches ring-by-ring
    inward locking onto the local papyrus CT ridge within a Huber trust region (`<= 6.5 vx` per ring)
    so it never jumps onto adjacent wraps while bridging dark cracks smoothly without dipping into air.
    """
    t0 = time.perf_counter()
    target = np.asarray(quarantine_mask, dtype=bool)
    anchors = surface.valid & (~target)
    n_target = int(target.sum())
    n_anchors = int(anchors.sum())
    if n_target == 0 or n_anchors < 4:
        qm = compute_quad_metrics(surface)
        return surface.copy(), RetraceReport(
            cells_retraced=0,
            anchor_cells=n_anchors,
            ct_locked_cells=0,
            void_bridged_cells=0,
            ct_locked_frac=0.0,
            mean_shift_vx=0.0,
            max_shift_vx=0.0,
            p95_shift_vx=0.0,
            inverted_quads_after=int(qm["inverted_quad_pairs"]),
            elapsed_s=round(time.perf_counter() - t0, 4),
        )

    # 1. Smooth thin-plate baseline continuation across quarantined zone (curved-wrap frame).
    x_base, y_base, z_base = _solve_thin_plate_grid_fill(
        surface.x, surface.y, surface.z, anchors, target, biharmonic_weight=0.85
    )
    base_surf = TifXYZSurface(
        x=x_base,
        y=y_base,
        z=z_base,
        valid=(anchors | target),
        scale_yx=surface.scale_yx,
    )
    n_zyx = base_surf.compute_normals(umbilicus_xy=umbilicus_xy, use_stored=False)
    # Build tangent vectors along grid axes for 3x3 mini-patch noise suppression.
    step_u_vec = np.zeros((*surface.shape, 3), dtype=np.float32)
    step_v_vec = np.zeros((*surface.shape, 3), dtype=np.float32)
    pts_base = np.stack([z_base, y_base, x_base], axis=-1).astype(np.float32)
    if surface.shape[1] >= 2:
        du_v = np.diff(pts_base, axis=1)
        du_n = np.maximum(np.linalg.norm(du_v, axis=-1, keepdims=True), 1e-6)
        step_u_vec[:, :-1] = du_v / du_n
        step_u_vec[:, -1] = step_u_vec[:, -2]
    if surface.shape[0] >= 2:
        dv_v = np.diff(pts_base, axis=0)
        dv_n = np.maximum(np.linalg.norm(dv_v, axis=-1, keepdims=True), 1e-6)
        step_v_vec[:-1, :] = dv_v / dv_n
        step_v_vec[-1, :] = step_v_vec[-2, :]

    # 2. March ring-by-ring inward from anchor boundary with Huber trust region.
    gh, gw = surface.shape
    h_grid = np.zeros((gh, gw), dtype=np.float64)
    conf_grid = np.zeros((gh, gw), dtype=np.float64)
    solved = anchors.copy()
    conf_grid[anchors] = 1.0

    rings = _bfs_rings_from_anchors(anchors, target)
    d_offs = np.arange(-int(search_half_vx), int(search_half_vx) + 1, dtype=np.float64)
    n_d = len(d_offs)
    mini_offs = np.array([-2.0, 0.0, 2.0], dtype=np.float64)
    mu, mv = np.meshgrid(mini_offs, mini_offs, indexing="ij")
    mu_f, mv_f = mu.ravel(), mv.ravel()
    n_mini = len(mu_f)
    pen = float(huber_lam) * _huber_penalty(d_offs, delta=float(huber_delta))
    trust_mask = np.abs(d_offs) <= float(max_step_jump_vx)

    ct_locked = 0
    void_bridged = 0

    for ring in rings:
        n_ring = len(ring)
        preds = [_predict_from_solved_neighbors(h_grid, conf_grid, solved, r, c, radius=2) for r, c in ring]
        rr_a = np.array([r for r, _ in ring], dtype=np.int32)
        cc_a = np.array([c for _, c in ring], dtype=np.int32)
        h_preds = np.array([pr[0] for pr in preds], dtype=np.float64)

        p_rc = pts_base[rr_a, cc_a].astype(np.float64)  # (n_ring, 3) ZYX
        n_rc = np.stack([n_zyx[0, rr_a, cc_a], n_zyx[1, rr_a, cc_a], n_zyx[2, rr_a, cc_a]], axis=1).astype(
            np.float64
        )
        u_rc = step_u_vec[rr_a, cc_a].astype(np.float64)
        v_rc = step_v_vec[rr_a, cc_a].astype(np.float64)

        h_q = h_preds[:, None, None] + d_offs[None, :, None]
        q_zyx = (
            p_rc[:, None, None, :]
            + h_q[:, :, :, None] * n_rc[:, None, None, :]
            + mu_f[None, None, :, None] * u_rc[:, None, None, :]
            + mv_f[None, None, :, None] * v_rc[:, None, None, :]
        )
        vals = volume.sample_points_trilinear(q_zyx[..., 0], q_zyx[..., 1], q_zyx[..., 2])
        vals_1d = vals.reshape(n_ring, n_d, n_mini).mean(axis=2)

        for idx, (r, c) in enumerate(ring):
            prof = ndimage.gaussian_filter1d(vals_1d[idx].astype(np.float64), sigma=1.1)
            prom = float(prof[trust_mask].max() - prof[trust_mask].min())
            if prom < float(min_prominence_ct):
                h_grid[r, c] = float(h_preds[idx])
                conf_grid[r, c] = 0.08
                solved[r, c] = True
                void_bridged += 1
                continue

            is_loc_max = np.zeros(n_d, dtype=np.float64)
            is_loc_max[1:-1] = ((prof[1:-1] >= prof[:-2]) & (prof[1:-1] >= prof[2:])).astype(np.float64)
            score = (prof - float(prof[trust_mask].min())) / 15.0 + 0.12 * is_loc_max - pen
            score = np.where(trust_mask, score, -1e9)
            k_best = int(np.argmax(score))

            if 1 <= k_best <= n_d - 2 and trust_mask[k_best - 1] and trust_mask[k_best + 1]:
                denom = prof[k_best - 1] - 2.0 * prof[k_best] + prof[k_best + 1]
                sub = 0.5 * (prof[k_best - 1] - prof[k_best + 1]) / denom if denom < -1e-5 else 0.0
                sub = float(np.clip(sub, -0.5, 0.5))
            else:
                sub = 0.0

            h_grid[r, c] = float(h_preds[idx] + d_offs[k_best] + sub)
            conf_grid[r, c] = float(np.clip(prom / 22.0, 0.25, 1.0))
            solved[r, c] = True
            ct_locked += 1

    # 3. Confidence-weighted thin-plate IRLS holding anchors pinned -> seamless C1 transition.
    h_smooth = _smooth_thin_plate_irls(
        h_grid,
        conf_grid,
        pin_mask=anchors,
        active_mask=target,
        n_iters=int(thin_plate_iters),
        lam_curv=float(lam_curv),
        huber_delta=2.0,
    )

    out = surface.copy()
    valid_after = anchors | (target & solved)
    z_new = np.where(target & solved, z_base + h_smooth.astype(np.float32) * n_zyx[0], surface.z)
    y_new = np.where(target & solved, y_base + h_smooth.astype(np.float32) * n_zyx[1], surface.y)
    x_new = np.where(target & solved, x_base + h_smooth.astype(np.float32) * n_zyx[2], surface.x)

    out.x = np.where(valid_after, x_new, np.float32(-1.0)).astype(np.float32)
    out.y = np.where(valid_after, y_new, np.float32(-1.0)).astype(np.float32)
    out.z = np.where(valid_after, z_new, np.float32(-1.0)).astype(np.float32)
    out.valid = valid_after

    if prune_folds:
        out, _ = prune_folded_quads(out)

    # Recompute normals if source carried them.
    if surface.has_normals:
        n_out = out.compute_normals(umbilicus_xy=umbilicus_xy, use_stored=False)
        out.nz, out.ny, out.nx = n_out[0], n_out[1], n_out[2]

    # Measure displacement magnitude on previously valid quarantined cells (or relative to baseline).
    retraced_m = target & out.valid
    if np.any(retraced_m):
        orig_v = retraced_m & surface.valid
        if np.any(orig_v):
            shifts = np.sqrt(
                (out.x[orig_v] - surface.x[orig_v]) ** 2
                + (out.y[orig_v] - surface.y[orig_v]) ** 2
                + (out.z[orig_v] - surface.z[orig_v]) ** 2
            )
        else:
            shifts = np.abs(h_smooth[retraced_m])
        mean_sh = float(shifts.mean())
        max_sh = float(shifts.max())
        p95_sh = float(np.percentile(shifts, 95.0))
    else:
        mean_sh = max_sh = p95_sh = 0.0

    qm = compute_quad_metrics(out)
    n_done = ct_locked + void_bridged
    return out, RetraceReport(
        cells_retraced=n_done,
        anchor_cells=n_anchors,
        ct_locked_cells=ct_locked,
        void_bridged_cells=void_bridged,
        ct_locked_frac=round(float(ct_locked / max(n_done, 1)), 4),
        mean_shift_vx=round(mean_sh, 3),
        max_shift_vx=round(max_sh, 3),
        p95_shift_vx=round(p95_sh, 3),
        inverted_quads_after=int(qm["inverted_quad_pairs"]),
        elapsed_s=round(time.perf_counter() - t0, 3),
    )
