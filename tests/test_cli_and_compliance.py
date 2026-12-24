"""CLI E2E tests and strict zero-torch / zero-cloud / cleanroom compliance self-audit."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np

from sheet_guard.cli import main as cli_main
from sheet_guard.io_tifxyz import TifXYZSurface


def test_cli_demo_e2e(tmp_path: Path) -> None:
    out_dir = tmp_path / "demo_run"
    rc = cli_main(["demo", "--out", str(out_dir)])
    assert rc == 0
    receipt = json.loads((out_dir / "demo_receipt.json").read_text(encoding="utf-8"))
    assert receipt["rmse_before_vx"] > 10.0
    assert receipt["rmse_after_vx"] < 0.75
    assert receipt["retrace_report"]["inverted_quads_after"] == 0
    assert (out_dir / "demo_before_after.png").is_file()
    assert (out_dir / "repaired_crest.tifxyz" / "meta.json").is_file()


def test_cli_repair_snap_audit_and_render_qc_e2e(tmp_path: Path) -> None:
    # Build tiny synthetic .npy volume + two .tifxyz meshes for full CLI E2E coverage.
    sz, sy, sx = 64, 96, 96
    _, yy, _ = np.meshgrid(
        np.arange(sz, dtype=np.float32),
        np.arange(sy, dtype=np.float32),
        np.arange(sx, dtype=np.float32),
        indexing="ij",
    )
    ct = 72.0 + 82.0 * np.exp(-0.5 * ((yy - 40.0) / 2.0) ** 2)
    ct = np.maximum(ct, 72.0 + 82.0 * np.exp(-0.5 * ((yy - 60.0) / 2.0) ** 2))
    vol_path = tmp_path / "vol.npy"
    np.save(vol_path, np.clip(np.rint(ct), 15, 240).astype(np.uint8))

    vv, uu = np.meshgrid(
        np.linspace(10.0, 54.0, 12, dtype=np.float32),
        np.linspace(10.0, 86.0, 16, dtype=np.float32),
        indexing="ij",
    )
    s1 = TifXYZSurface.from_arrays(uu, np.full_like(uu, 40.0), vv, scale_yx=(0.25, 0.25))
    s2 = TifXYZSurface.from_arrays(uu, np.full_like(uu, 60.0), vv, scale_yx=(0.25, 0.25))
    s1_hole = s1.copy()
    s1_hole.valid[4:8, 6:10] = False
    s1_hole.x[4:8, 6:10] = -1.0
    s1_hole.y[4:8, 6:10] = -1.0
    s1_hole.z[4:8, 6:10] = -1.0

    m1 = tmp_path / "w01.tifxyz"
    m2 = tmp_path / "w02.tifxyz"
    s1_hole.to_dir(m1)
    s2.to_dir(m2)

    m1_rep = tmp_path / "w01_rep.tifxyz"
    rec_rep = tmp_path / "repair_receipt.json"
    assert (
        cli_main(
            [
                "repair",
                "--mesh",
                str(m1),
                "--zarr",
                str(vol_path),
                "--out",
                str(m1_rep),
                "--fill-holes",
                "--prune-exterior-phantoms",
                "--receipt-json",
                str(rec_rep),
            ]
        )
        == 0
    )
    rep_data = json.loads(rec_rep.read_text(encoding="utf-8"))
    assert rep_data["after_metrics"]["vc3d_valid"] is True
    assert rep_data["exterior_phantom_report"] is not None

    sw_json = tmp_path / "switches.json"
    assert (
        cli_main(
            [
                "detect-switches",
                "--mesh",
                str(m1_rep),
                "--out-json",
                str(sw_json),
            ]
        )
        == 0
    )
    assert "num_alarms" in json.loads(sw_json.read_text(encoding="utf-8"))

    m1_snap = tmp_path / "w01_snap.tifxyz"
    assert cli_main(["snap", "--mesh", str(m1_rep), "--zarr", str(vol_path), "--out", str(m1_snap)]) == 0
    assert (m1_snap / "meta.json").is_file()

    rel_json = tmp_path / "relative_windings.json"
    assert (
        cli_main(
            [
                "audit-windings",
                "--meshes",
                str(m1_rep),
                str(m2),
                "--umbilicus-xy",
                "48,0",
                "--out-json",
                str(rel_json),
            ]
        )
        == 0
    )
    assert json.loads(rel_json.read_text(encoding="utf-8"))["total_collections"] > 0

    qc_png = tmp_path / "qc.png"
    assert (
        cli_main(
            [
                "render-qc",
                "--before",
                str(m1),
                "--after",
                str(m1_rep),
                "--zarr",
                str(vol_path),
                "--out",
                str(qc_png),
            ]
        )
        == 0
    )
    assert qc_png.is_file()


def test_cleanroom_zero_torch_zero_cloud_and_zero_embargo_audit() -> None:
    """AST + token audit verifying pure-CPU MIT cleanroom compliance across the entire repository."""
    repo_root = Path(__file__).resolve().parents[1]
    pkg_root = repo_root / "sheet_guard"
    py_files = sorted(pkg_root.rglob("*.py"))
    assert len(py_files) >= 7

    # Construct blocked tokens dynamically so the test file itself stays cleanroom.
    blocked_imports = (
        "tor" + "ch",
        "vesuvius" + "_win",
        "g" + "csfs",
        "google." + "cloud",
        "cu" + "py",
    )
    blocked_tokens = (
        "g" + "s://",
        "g" + "cloud",
        "ir-" + "poisson",
        "gpu_" + "foliation",
        "pure_" + "st35",
        "dino" + "vol",
        "pherc" + "0257",
        "sg-" + "vmc",
        "umb" + "frame",
        "cal" + "logit",
        "atlas" + "toponet",
        "cc-by-" + "nc",
        "co-authored-" + "by:",
        "<" + "org>",
        "/" + "Users/",
        "/" + "home/",
    )

    for p in py_files:
        src = p.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(p))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not any(b in alias.name.lower() for b in blocked_imports), (
                        f"Blocked import {alias.name} in {p}"
                    )
            elif isinstance(node, ast.ImportFrom):
                mod = (node.module or "").lower()
                assert not any(b in mod for b in blocked_imports), f"Blocked import {mod} in {p}"
        low = src.lower()
        for tok in blocked_tokens:
            assert tok not in low, f"Blocked token {tok!r} found in {p.name}"

    doc_files = [
        repo_root / "README.md",
        repo_root / "CHANGELOG.md",
        repo_root / "pyproject.toml",
        *sorted((repo_root / "notebooks").glob("*.ipynb")),
    ]
    for p in doc_files:
        assert p.is_file(), f"Expected release file missing: {p}"
        low = p.read_text(encoding="utf-8").lower()
        for tok in blocked_tokens:
            assert tok not in low, f"Blocked token {tok!r} found in {p.name}"
