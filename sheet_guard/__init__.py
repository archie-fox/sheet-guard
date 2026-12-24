"""sheet-guard: Pure-CPU CT-guided .tifxyz repair, retracing, and recto snapping."""

from __future__ import annotations

__version__ = "0.2.1"

from sheet_guard.io_tifxyz import (
    GP2027_SAFE_LOWER_Z_LIMITS,
    ChunkedVolume,
    SparseZarrReader,
    TifXYZSurface,
    check_gp2027_z_limit,
    compute_exact_z_chunk_requests,
    compute_quad_metrics,
    read_remote_tifxyz_window,
    verify_vc3d_tifxyz,
)
from sheet_guard.quarantine import (
    JumpReport,
    OverlapPairReport,
    VoidReport,
    detect_jump_and_collapse,
    detect_multi_mesh_overlaps,
    detect_off_sheet_voids,
    extract_largest_jump_free_cc,
    prune_exterior_phantoms,
    prune_folded_quads,
)
from sheet_guard.recto_snap import SnapReport, snap_crest_to_recto
from sheet_guard.render_qc import (
    compose_before_after_plate,
    compose_hero_multiscroll_plate,
    render_flattened_ct,
    render_xy_cross_section,
)
from sheet_guard.retrace_ct import (
    RetraceReport,
    inpaint_zero_ct_biharmonic,
    retrace_masked_surface,
    track_curved_sheet_patch,
)
from sheet_guard.switch_detect import (
    SparseZSlabVolume,
    SwitchAlarm,
    SwitchDetectConfig,
    SwitchDetectReport,
    compute_3strip_sonogram_flow,
    compute_geometry_switch_maps,
    detect_sheet_switches_ct,
    detect_sheet_switches_geometry,
)
from sheet_guard.windings import (
    InterleafReport,
    WindingResolutionReport,
    export_relative_windings_json,
    extract_interleaf_sheet,
    resolve_winding_pair,
)

__all__ = [
    "__version__",
    "GP2027_SAFE_LOWER_Z_LIMITS",
    "ChunkedVolume",
    "SparseZarrReader",
    "TifXYZSurface",
    "check_gp2027_z_limit",
    "compute_exact_z_chunk_requests",
    "compute_quad_metrics",
    "read_remote_tifxyz_window",
    "verify_vc3d_tifxyz",
    "JumpReport",
    "OverlapPairReport",
    "VoidReport",
    "detect_jump_and_collapse",
    "detect_multi_mesh_overlaps",
    "detect_off_sheet_voids",
    "extract_largest_jump_free_cc",
    "prune_exterior_phantoms",
    "prune_folded_quads",
    "RetraceReport",
    "inpaint_zero_ct_biharmonic",
    "retrace_masked_surface",
    "track_curved_sheet_patch",
    "SparseZSlabVolume",
    "SwitchAlarm",
    "SwitchDetectConfig",
    "SwitchDetectReport",
    "compute_3strip_sonogram_flow",
    "compute_geometry_switch_maps",
    "detect_sheet_switches_ct",
    "detect_sheet_switches_geometry",
    "SnapReport",
    "snap_crest_to_recto",
    "InterleafReport",
    "WindingResolutionReport",
    "export_relative_windings_json",
    "extract_interleaf_sheet",
    "resolve_winding_pair",
    "compose_before_after_plate",
    "compose_hero_multiscroll_plate",
    "render_flattened_ct",
    "render_xy_cross_section",
]
