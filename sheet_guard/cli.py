"""Command-line interface for sheet-guard (pure CPU, zero GPU)."""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from sheet_guard import __version__
from sheet_guard.io_tifxyz import (
    ChunkedVolume,
    TifXYZSurface,
    check_gp2027_z_limit,
    compute_quad_metrics,
    verify_vc3d_tifxyz,
)
from sheet_guard.quarantine import (
    detect_jump_and_collapse,
    detect_multi_mesh_overlaps,
    detect_off_sheet_voids,
    extract_largest_jump_free_cc,
    prune_exterior_phantoms,
)
from sheet_guard.recto_snap import snap_crest_to_recto
from sheet_guard.render_qc import (
    compose_before_after_plate,
    render_flattened_ct,
    render_xy_cross_section,
)
from sheet_guard.retrace_ct import retrace_masked_surface
from sheet_guard.switch_detect import (
    SparseZSlabVolume,
    SwitchDetectConfig,
    detect_sheet_switches_ct,
    detect_sheet_switches_geometry,
)
from sheet_guard.windings import export_relative_windings_json, resolve_winding_pair


def _open_volume(zarr_spec: str, *, level: int = 0, max_cache_mb: float = 512.0) -> ChunkedVolume:
    if zarr_spec.startswith(("http://", "https://")):
        return ChunkedVolume.from_zarr_url(zarr_spec, level=level, max_cache_mb=max_cache_mb)
    p = Path(zarr_spec)
    if p.suffix.lower() == ".npy":
        return ChunkedVolume(dense_vol=np.load(p))
    raise ValueError(
        f"Unsupported --zarr path '{zarr_spec}': pass an HTTPS OME-Zarr URL or local .npy volume."
    )


def _parse_umbilicus(val: str | None) -> tuple[float, float] | None:
    if not val:
        return None
    parts = [float(x.strip()) for x in val.split(",")]
    if len(parts) != 2:
        raise ValueError(f"Expected --umbilicus-xy 'x,y', got {val!r}")
    return (parts[0], parts[1])


def _cmd_repair(args: argparse.Namespace) -> dict[str, Any]:
    surf = TifXYZSurface.from_dir(args.mesh)
    if args.scroll_id and np.any(surf.valid):
        check_gp2027_z_limit(args.scroll_id, surf.bbox_zyx[1][0], strict=True)

    vol = _open_volume(args.zarr, level=args.level, max_cache_mb=args.max_cache_mb)
    umb = _parse_umbilicus(args.umbilicus_xy)
    before_metrics = compute_quad_metrics(surf, voxel_size_um=args.voxel_um)

    exterior_prune_rep = None
    if getattr(args, "prune_exterior_phantoms", False):
        surf, exterior_prune_rep = prune_exterior_phantoms(surf, vol)

    # 1. Detect jump seams + optional CT void excursions + existing invalid holes.
    jmp_rep = detect_jump_and_collapse(surf, jump_thresh_vx=args.jump_thresh_vx)
    quarantine = jmp_rep.bad_edge_mask.copy()
    if args.fill_holes:
        quarantine |= ~surf.valid
    void_rep = None
    if args.quarantine_voids:
        void_rep = detect_off_sheet_voids(surf, vol, ct_void_thresh=args.ct_void_thresh)
        quarantine |= void_rep.void_mask

    if args.largest_cc_only:
        repaired, _, _ = extract_largest_jump_free_cc(surf, jump_thresh_vx=args.jump_thresh_vx)
        rt_rep = None
    else:
        repaired, rt_rep = retrace_masked_surface(
            surf,
            vol,
            quarantine,
            search_half_vx=args.search_half_vx,
            max_step_jump_vx=args.max_step_jump_vx,
            min_prominence_ct=args.min_prominence_ct,
            umbilicus_xy=umb,
        )

    snap_rep = None
    if args.snap_recto:
        repaired, snap_rep = snap_crest_to_recto(
            repaired,
            vol,
            max_snap_vx=args.max_snap_vx,
            umbilicus_xy=umb,
        )

    out_dir = Path(args.out)
    repaired.to_dir(out_dir, voxel_size_um=args.voxel_um)
    verify = verify_vc3d_tifxyz(out_dir, voxel_size_um=args.voxel_um, scroll_id=args.scroll_id)

    qc_path: str | None = None
    if args.render_qc:
        qc_path = str(
            _render_pair_qc(
                surf,
                repaired,
                vol,
                Path(args.render_qc),
                title=f"sheet-guard repair: {Path(args.mesh).name}",
                voxel_um=args.voxel_um,
                z_slice=args.z_slice,
            )
        )

    receipt: dict[str, Any] = {
        "command": "repair",
        "version": __version__,
        "input_mesh": str(args.mesh),
        "output_mesh": str(out_dir),
        "before_metrics": before_metrics,
        "after_metrics": verify,
        "jump_report": {
            "raw_jump_frac": jmp_rep.raw_jump_frac,
            "collapse_frac": jmp_rep.collapse_frac,
            "jump_thresh_vx": jmp_rep.jump_thresh_vx,
            "max_edge_vx": jmp_rep.max_edge_vx,
        },
        "void_report": (
            {
                "on_sheet_frac_before": void_rep.on_sheet_frac,
                "void_frac_before": void_rep.void_frac,
                "ct_void_thresh": void_rep.ct_void_thresh,
            }
            if void_rep is not None
            else None
        ),
        "exterior_phantom_report": exterior_prune_rep,
        "retrace_report": asdict(rt_rep) if rt_rep is not None else None,
        "snap_report": asdict(snap_rep) if snap_rep is not None else None,
        "qc_plate": qc_path,
    }
    if args.receipt_json:
        Path(args.receipt_json).write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def _cmd_snap(args: argparse.Namespace) -> dict[str, Any]:
    surf = TifXYZSurface.from_dir(args.mesh)
    vol = _open_volume(args.zarr, level=args.level, max_cache_mb=args.max_cache_mb)
    umb = _parse_umbilicus(args.umbilicus_xy)
    snapped, snap_rep = snap_crest_to_recto(
        surf,
        vol,
        t_air=args.t_air,
        t_pap=args.t_pap,
        max_snap_vx=args.max_snap_vx,
        umbilicus_xy=umb,
    )
    out_dir = Path(args.out)
    snapped.to_dir(out_dir, voxel_size_um=args.voxel_um)
    verify = verify_vc3d_tifxyz(out_dir, voxel_size_um=args.voxel_um, scroll_id=args.scroll_id)
    receipt = {
        "command": "snap",
        "version": __version__,
        "input_mesh": str(args.mesh),
        "output_mesh": str(out_dir),
        "snap_report": asdict(snap_rep),
        "after_metrics": verify,
    }
    if args.receipt_json:
        Path(args.receipt_json).write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def _cmd_audit_windings(args: argparse.Namespace) -> dict[str, Any]:
    paths = [Path(p) for p in args.meshes]
    names = [p.name.removesuffix(".tifxyz") for p in paths]
    surfaces = [TifXYZSurface.from_dir(p) for p in paths]
    umb = _parse_umbilicus(args.umbilicus_xy)
    vol = _open_volume(args.zarr, level=args.level, max_cache_mb=args.max_cache_mb) if args.zarr else None

    overlaps = detect_multi_mesh_overlaps(
        surfaces,
        names=names,
        coincidence_vx=args.coincidence_vx,
        switch_sep_vx=args.switch_sep_vx,
    )
    resolutions: list[dict[str, Any]] = []
    if args.repair_dir and vol is not None:
        rep_root = Path(args.repair_dir)
        rep_root.mkdir(parents=True, exist_ok=True)
        for ov in overlaps:
            if ov.classification != "sheet_switch":
                continue
            ia = names.index(ov.name_a)
            ib = names.index(ov.name_b)
            sa_new, sb_new, res = resolve_winding_pair(
                surfaces[ia],
                surfaces[ib],
                vol,
                name_a=ov.name_a,
                name_b=ov.name_b,
                umbilicus_xy=umb,
                coincidence_vx=args.coincidence_vx,
                switch_sep_vx=args.switch_sep_vx,
            )
            surfaces[ia], surfaces[ib] = sa_new, sb_new
            sa_new.to_dir(rep_root / f"{ov.name_a}_repaired.tifxyz", voxel_size_um=args.voxel_um)
            sb_new.to_dir(rep_root / f"{ov.name_b}_repaired.tifxyz", voxel_size_um=args.voxel_um)
            resolutions.append(
                {
                    "pair": [ov.name_a, ov.name_b],
                    "before": res.classification_before,
                    "after": res.classification_after,
                    "coincident_before": res.coincident_cells_before,
                    "coincident_after": res.coincident_cells_after,
                    "repaired_mesh": res.repaired_mesh,
                }
            )

    rel_payload = None
    if args.out_json:
        rel_payload = export_relative_windings_json(
            surfaces,
            args.out_json,
            names=names,
            umbilicus_xy=umb,
            coincidence_vx=args.coincidence_vx,
            same_windings_path=args.same_windings_json,
        )

    receipt = {
        "command": "audit-windings",
        "version": __version__,
        "meshes": names,
        "overlaps": [
            {
                "pair": [r.name_a, r.name_b],
                "classification": r.classification,
                "coincident_frac_a": r.coincident_frac_a,
                "coincident_frac_b": r.coincident_frac_b,
                "coincident_cells_a": r.coincident_cells_a,
                "coincident_cells_b": r.coincident_cells_b,
                "median_abs_dperp_vx": r.median_abs_dperp_vx,
                "sign_flip_frac": r.sign_flip_frac,
            }
            for r in overlaps
        ],
        "resolutions": resolutions,
        "relative_windings_exported": rel_payload["total_collections"] if rel_payload else 0,
    }
    if args.receipt_json:
        Path(args.receipt_json).write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def _render_pair_qc(
    before: TifXYZSurface,
    after: TifXYZSurface,
    vol: ChunkedVolume,
    out_path: Path,
    *,
    title: str,
    voxel_um: float,
    z_slice: float | None = None,
) -> Path:
    (z0, y0, x0), (z1, y1, x1) = after.bbox_zyx
    zc = float(z_slice) if z_slice is not None else 0.5 * (z0 + z1)
    pad = 40
    yr = (max(0, math.floor(y0) - pad), min(vol.shape[1], math.ceil(y1) + pad))
    xr = (max(0, math.floor(x0) - pad), min(vol.shape[2], math.ceil(x1) + pad))
    flat_b, _ = render_flattened_ct(before, vol)
    flat_a, _ = render_flattened_ct(after, vol)
    xy_b = render_xy_cross_section(
        vol, zc, yr, xr, [(before, (255, 77, 77), "Raw BEFORE")], voxel_size_um=voxel_um
    )
    xy_a = render_xy_cross_section(
        vol,
        zc,
        yr,
        xr,
        [(before, (165, 75, 75), "Raw BEFORE"), (after, (0, 232, 168), "sheet-guard AFTER")],
        voxel_size_um=voxel_um,
    )
    return compose_before_after_plate(
        title=title,
        subtitle=f"z = {zc:.0f} | voxel = {voxel_um:.3f} um",
        flat_before=flat_b,
        flat_after=flat_a,
        xy_before=xy_b,
        xy_after=xy_a,
        output_path=out_path,
    )


def _cmd_render_qc(args: argparse.Namespace) -> dict[str, Any]:
    before = TifXYZSurface.from_dir(args.before)
    after = TifXYZSurface.from_dir(args.after)
    vol = _open_volume(args.zarr, level=args.level, max_cache_mb=args.max_cache_mb)
    out = _render_pair_qc(
        before,
        after,
        vol,
        Path(args.out),
        title=args.title or f"sheet-guard QC: {Path(args.after).name}",
        voxel_um=args.voxel_um,
        z_slice=args.z_slice,
    )
    return {"command": "render-qc", "output_png": str(out)}


def _cmd_detect_switches(args: argparse.Namespace) -> dict[str, Any]:
    surf = TifXYZSurface.from_dir(args.mesh)
    cfg = SwitchDetectConfig(
        geom_threshold=float(args.geom_threshold),
        ct_threshold=float(args.ct_threshold),
        pure_ct_only=bool(args.pure_ct_only),
    )
    if args.zarr:
        if args.zarr.startswith(("http://", "https://")):
            vol: SparseZSlabVolume | ChunkedVolume = SparseZSlabVolume(
                zarr_url=args.zarr, level=args.level, coord_scale=args.coord_scale
            )
        else:
            vol = _open_volume(args.zarr, level=args.level, max_cache_mb=args.max_cache_mb)
        rep = detect_sheet_switches_ct(surf, vol, config=cfg, coord_scale=args.coord_scale)
    else:
        rep = detect_sheet_switches_geometry(surf, config=cfg)

    receipt: dict[str, Any] = {
        "command": "detect-switches",
        "version": __version__,
        "input_mesh": str(args.mesh),
        **rep.to_dict(),
    }
    if args.receipt_json:
        Path(args.receipt_json).write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def _cmd_demo(args: argparse.Namespace) -> dict[str, Any]:
    """Run an offline pure-CPU demo: curved papyrus + crack + 18-vx decoy wrap + recto snap."""
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    # Synthesize a curved cylindrical papyrus sheet (thickness ~4 vx) + decoy wrap 18 vx away + crack.
    sz, sy, sx = 96, 160, 160
    zz, yy, xx = np.meshgrid(
        np.arange(sz, dtype=np.float32),
        np.arange(sy, dtype=np.float32),
        np.arange(sx, dtype=np.float32),
        indexing="ij",
    )
    cx, cy = 80.0, 220.0
    r_true = 148.0
    r_decoy = r_true - 18.0
    rr = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    fiber_mod = 8.0 * np.sin(0.55 * zz) + 6.0 * np.cos(0.45 * (xx - cx))
    pap_main = 78.0 + (72.0 + fiber_mod) * np.exp(-0.5 * ((rr - r_true) / 2.2) ** 2)
    pap_decoy = 70.0 * np.exp(-0.5 * ((rr - r_decoy) / 2.2) ** 2)
    vol_f = np.maximum(pap_main, 78.0 + pap_decoy)
    # Inject a 12-vx vertical crack around x in [74, 86].
    crack = (xx >= 74.0) & (xx <= 86.0)
    vol_f = np.where(crack, 74.0, vol_f)
    vol_u8 = np.clip(np.rint(vol_f), 20, 245).astype(np.uint8)
    vol = ChunkedVolume(dense_vol=vol_u8)

    # Build a corrupted coarse `.tifxyz` grid (step=4 vx) that jumps onto the decoy wrap across the center!
    gh, gw = 20, 32
    u_x = np.linspace(22.0, 138.0, gw, dtype=np.float32)
    v_z = np.linspace(12.0, 84.0, gh, dtype=np.float32)
    vv, uu = np.meshgrid(v_z, u_x, indexing="ij")
    y_true = cy - np.sqrt(np.maximum(r_true**2 - (uu - cx) ** 2, 1.0))

    y_bad = y_true.copy()
    corrupt_mask = np.zeros((gh, gw), dtype=bool)
    corrupt_mask[4:16, 10:22] = True
    # Corrupt center onto the 18-vx decoy wrap (simulating a sheet switch!).
    y_bad[corrupt_mask] = (cy - np.sqrt(np.maximum(r_decoy**2 - (uu - cx) ** 2, 1.0)))[corrupt_mask]

    surf_raw = TifXYZSurface.from_arrays(uu, y_bad, vv, scale_yx=(0.25, 0.25), meta={"name": "demo_raw"})
    surf_raw.to_dir(out_root / "raw.tifxyz", voxel_size_um=8.64)

    jmp = detect_jump_and_collapse(surf_raw, jump_thresh_vx=9.0)
    q_mask = jmp.bad_edge_mask | corrupt_mask
    surf_rep, rt_rep = retrace_masked_surface(surf_raw, vol, q_mask, max_step_jump_vx=6.5)
    surf_snap, snap_rep = snap_crest_to_recto(surf_rep, vol, max_snap_vx=6, umbilicus_xy=(cx, cy))

    surf_rep.to_dir(out_root / "repaired_crest.tifxyz", voxel_size_um=8.64)
    surf_snap.to_dir(out_root / "repaired_recto.tifxyz", voxel_size_um=8.64)

    rmse_before = float(np.sqrt(np.mean((surf_raw.y[corrupt_mask] - y_true[corrupt_mask]) ** 2)))
    rmse_after = float(np.sqrt(np.mean((surf_rep.y[corrupt_mask] - y_true[corrupt_mask]) ** 2)))

    qc_png = _render_pair_qc(
        surf_raw,
        surf_rep,
        vol,
        out_root / "demo_before_after.png",
        title="sheet-guard Offline Demo (Curved Sheet + Crack + 18-vx Decoy Wrap)",
        voxel_um=8.64,
        z_slice=48.0,
    )
    receipt = {
        "command": "demo",
        "version": __version__,
        "rmse_before_vx": round(rmse_before, 4),
        "rmse_after_vx": round(rmse_after, 4),
        "retrace_report": asdict(rt_rep),
        "snap_report": asdict(snap_rep),
        "repaired_mesh": str(out_root / "repaired_crest.tifxyz"),
        "qc_plate": str(qc_png),
    }
    (out_root / "demo_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="sheet-guard",
        description="Pure-CPU CT-guided .tifxyz quarantine, Huber-IRLS retracing, recto snapping, and winding audit.",
    )
    p.add_argument("--version", action="version", version=f"sheet-guard {__version__}")
    sub = p.add_subparsers(dest="subcommand", required=True)

    # repair
    pr = sub.add_parser("repair", help="Quarantine jumps/voids and retrace a .tifxyz mesh along CT.")
    pr.add_argument("--mesh", required=True, help="Input .tifxyz directory")
    pr.add_argument("--zarr", required=True, help="Public HTTPS OME-Zarr URL or local .npy volume")
    pr.add_argument("--out", required=True, help="Output repaired .tifxyz directory")
    pr.add_argument("--level", type=int, default=0)
    pr.add_argument("--max-cache-mb", type=float, default=512.0)
    pr.add_argument("--voxel-um", type=float, default=8.64)
    pr.add_argument("--scroll-id", default=None, help="Optional scroll ID for GP2027 safe lower-2/3 guard")
    pr.add_argument("--umbilicus-xy", default=None, help="Optional 'x,y' scroll axis coordinates")
    pr.add_argument("--jump-thresh-vx", type=float, default=None)
    pr.add_argument("--fill-holes", action="store_true", help="Also bridge invalid (-1) holes/stripes")
    pr.add_argument("--quarantine-voids", action="store_true", help="Detect and retrace off-sheet CT voids")
    pr.add_argument(
        "--prune-exterior-phantoms",
        action="store_true",
        help="Prune masked-out CT==0 phantom wings touching the surface boundary before repair",
    )
    pr.add_argument("--ct-void-thresh", type=float, default=None)
    pr.add_argument("--largest-cc-only", action="store_true", help="Only extract largest jump-free CC")
    pr.add_argument("--search-half-vx", type=int, default=16)
    pr.add_argument("--max-step-jump-vx", type=float, default=6.5)
    pr.add_argument("--min-prominence-ct", type=float, default=6.0)
    pr.add_argument("--snap-recto", action="store_true", help="Also run crest-to-recto snapping")
    pr.add_argument("--max-snap-vx", type=int, default=6)
    pr.add_argument("--render-qc", default=None, help="Optional output PNG path for Before/After QC plate")
    pr.add_argument("--z-slice", type=float, default=None)
    pr.add_argument("--receipt-json", default=None, help="Optional JSON receipt output path")

    # snap
    ps = sub.add_parser(
        "snap", help="Snap a crest-riding .tifxyz mesh onto the rising air->papyrus recto wall."
    )
    ps.add_argument("--mesh", required=True)
    ps.add_argument("--zarr", required=True)
    ps.add_argument("--out", required=True)
    ps.add_argument("--level", type=int, default=0)
    ps.add_argument("--max-cache-mb", type=float, default=512.0)
    ps.add_argument("--voxel-um", type=float, default=8.64)
    ps.add_argument("--scroll-id", default=None)
    ps.add_argument("--umbilicus-xy", default=None)
    ps.add_argument("--t-air", type=float, default=None)
    ps.add_argument("--t-pap", type=float, default=None)
    ps.add_argument("--max-snap-vx", type=int, default=6)
    ps.add_argument("--receipt-json", default=None)

    # audit-windings
    pa = sub.add_parser(
        "audit-windings", help="Detect duplicates/sheet switches and export relative_windings.json."
    )
    pa.add_argument("--meshes", nargs="+", required=True, help="Two or more .tifxyz directories")
    pa.add_argument("--zarr", default=None, help="Optional OME-Zarr URL/path (required for --repair-dir)")
    pa.add_argument("--level", type=int, default=0)
    pa.add_argument("--max-cache-mb", type=float, default=512.0)
    pa.add_argument("--voxel-um", type=float, default=9.362)
    pa.add_argument("--umbilicus-xy", default=None)
    pa.add_argument("--coincidence-vx", type=float, default=5.0)
    pa.add_argument("--switch-sep-vx", type=float, default=12.0)
    pa.add_argument("--repair-dir", default=None, help="Optional dir to write repaired sheet-switch meshes")
    pa.add_argument("--out-json", default=None, help="Output relative_windings.json path for fit_spiral.py")
    pa.add_argument("--same-windings-json", default=None, help="Optional same_windings.json for duplicates")
    pa.add_argument("--receipt-json", default=None)

    # render-qc
    pq = sub.add_parser("render-qc", help="Render a Before/After flattened CT + XY cross-section QC plate.")
    pq.add_argument("--before", required=True)
    pq.add_argument("--after", required=True)
    pq.add_argument("--zarr", required=True)
    pq.add_argument("--out", required=True)
    pq.add_argument("--level", type=int, default=0)
    pq.add_argument("--max-cache-mb", type=float, default=512.0)
    pq.add_argument("--voxel-um", type=float, default=8.64)
    pq.add_argument("--z-slice", type=float, default=None)
    pq.add_argument("--title", default=None)

    # detect-switches
    pds = sub.add_parser(
        "detect-switches",
        help="Detect abrupt and gradual sheet switches via pure geometry or CT Lamellar Sonogram Flow.",
    )
    pds.add_argument("--mesh", required=True, help="Input .tifxyz directory")
    pds.add_argument("--zarr", default=None, help="Optional HTTPS OME-Zarr URL or local .npy volume")
    pds.add_argument(
        "--level", type=int, default=3, help="OME-Zarr pyramid level (default 3 = 19.2um on Paris4)"
    )
    pds.add_argument(
        "--coord-scale", type=float, default=0.5, help="Surface-to-volume coordinate scale factor"
    )
    pds.add_argument("--max-cache-mb", type=float, default=256.0)
    pds.add_argument("--geom-threshold", type=float, default=SwitchDetectConfig.geom_threshold)
    pds.add_argument("--ct-threshold", type=float, default=SwitchDetectConfig.ct_threshold)
    pds.add_argument(
        "--pure-ct-only",
        action="store_true",
        help="Disable geometry fallback in CT mode (ultra-low FA <= 0.30/100mm)",
    )
    pds.add_argument(
        "--receipt-json",
        "--out-json",
        dest="receipt_json",
        default=None,
        help="Optional JSON alarm receipt output path",
    )

    # demo
    pd = sub.add_parser("demo", help="Run a fast offline CPU demo (curved sheet + crack + 18-vx decoy wrap).")
    pd.add_argument(
        "--out", required=True, help="Output directory for demo meshes, QC plate, and receipt JSON"
    )

    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    dispatch = {
        "repair": _cmd_repair,
        "snap": _cmd_snap,
        "audit-windings": _cmd_audit_windings,
        "render-qc": _cmd_render_qc,
        "detect-switches": _cmd_detect_switches,
        "demo": _cmd_demo,
    }
    receipt = dispatch[args.subcommand](args)
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
