# `sheet-guard`

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![CI](https://github.com/archie-fox/sheet-guard/actions/workflows/ci.yml/badge.svg)](https://github.com/archie-fox/sheet-guard/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/archie-fox/sheet-guard/blob/main/notebooks/sheet_guard_quickstart.ipynb)
[![SwitchBench Leaderboard](https://img.shields.io/badge/SwitchBench-Leaderboard-blue.svg)](https://colinrobinson-labs.github.io/scroll-audits/leaderboard/)

**Pure-CPU, MIT-licensed CT-guided `.tifxyz` surface repair, sheet-switch detection & quarantine, Huber-IRLS crack/void retracing, exterior phantom pruning, crest-to-recto snapping, and spiral-fit winding constraint export for Herculaneum scrolls.**

- Zero PyTorch, zero GPU, zero ML weights, zero AWS credentials - runs on NumPy + SciPy + tifffile + numcodecs + Pillow (`< 300 MB` peak RSS).
- Outputs VC3D-compatible repaired `.tifxyz` surfaces (`0` inverted quad pairs) and `fit_spiral.py`-compatible `relative_windings.json`.
- Directly addresses live `ScrollPrize/villa` unwrapping pain points: `#3076` (`PHerc0139` / `PHerc1447 w058` sheet switches, void drifts, and `w046-w047` interleaf), `#3060` (coincident duplicate windings), `#2923` (`PHercParis4` 8-column invalid stripes), and zero-CT non-developable hole failures (`#3090`).

![sheet-guard Hero 4-Scroll Before/After Plate](assets/hero_multiscroll_before_after.png)

---

## SwitchBench-natural v1 Results (237 Real PHercParis4 Patches, 213 Switches, Zero ML)

Evaluated with `switchbench_kit 1.0.0` ([live SwitchBench leaderboard](https://colinrobinson-labs.github.io/scroll-audits/leaderboard/), 89 abrupt + 122 gradual real switches, 16,414 mm of clean runs). Parameters were frozen on the `v0` subset (`75` patches) before evaluating blind on all `162` held-out `new` patches (`237` patches / `213` counted events total; `156` counted events and `93` gradual events in `new`). On the live `leaderboard.json` (`2026-12-22`), `sheet-guard@9990d5c` (`v0.2.0`; `v0.2.1` left `switch_detect.py` unchanged) is tagged `mode: "tuned"` (author-declared freeze on `v0` within the scored corpus):

| Detector | ML Required? | Protocol | Recall (213) | Abrupt (89) | Gradual (122) | FA / 100 mm | Blind `new` (156 events) | `new` Gradual (93) | `new` FA / 100 mm |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`sheet-guard` (CT Sonogram + Geom)** | **No (raw L3 CT)** | **Frozen on `v0` (`tuned`†)** | **30.5% (65/213)** | **48.3% (43)** | **18.0% (22)** | 0.384 | **26.9% (42)** | **16.1% (15)** | 0.517 |
| **`sheet-guard` (Pure-CT Sonogram)** | **No (raw L3 CT)** | **Frozen on `v0` (`tuned`†)** | 27.7% (59/213) | 44.9% (40) | 15.6% (19) | **0.299** | 24.4% (38) | 12.9% (12) | **0.352** |
| **`sheet-guard` (Pure-Geometry, zero CT)** | **No (geom only)** | **Frozen on `v0` (`tuned`†)** | 22.1% (47/213) | 40.4% (36) | 9.0% (11) | 0.487 | 19.2% (30) | 9.7% (9) | 0.646 |
| `tifxyz-doctor` (any cue) | No (geom only) | Default | 11.7% (25/213) | 25.8% (23) | 1.6% (2) | 0.433 | 12.8% (20) | ~2% | 0.493 |
| `OneSheet v0.11.0` | Yes (Lasagna) | Tuned (not blind) | 35.7% (76/213) | 66.3% (59) | 13.9% (17) | 0.353 | 32.1% (50) | 11.8% (11) | 0.376 |
| `sheetfit` (v0.1-frozen, external comparator*) | Yes (`m7` pred) | Frozen on `v0` | 25.4% (54/213) | 34.8% (31) | 18.0% (22) | 0.420 | 21.2% (33) | 15.1% (14) | 0.493 |

- **Leaderboard FA & alarm-efficiency notes:** On `SwitchBench-natural v1`, `OneSheet` beats `sheet-guard` CT+Geom on both overall hits (`76` vs `65/213`) and false-alarm rate (`0.353` vs `0.384 FA/100 mm`). `sheet-guard` Pure-CT records the lowest FA/100 mm among detectors with `> 1` hit (`0.299` vs `0.353`, i.e. `49` vs `58` false alarms — overlapping intervals; `windcheck`/`seamcheck`/`windaudit` score `0-1/213`). In deduplicated raw alarms across all `237` patches, `sheet-guard` emits `273` (CT+Geom: `5.9x` fewer than `OneSheet`'s `1,615` and `12.5x` fewer than `sheetfit`'s `3,414`) and `219` (Pure-CT: `7.4x` fewer than `OneSheet` and `15.6x` fewer than `sheetfit`).
- *†Leaderboard protocol & split note:* `leaderboard.json` publishes the full `237`-patch / `213`-event scores with `mode: "tuned"` (`"thresholds set on v0 patches"`). Blind `new`-subset breakdowns (`156` events / `93` gradual) and deduplicated alarm counts (`219` / `273`) are reported from this repo and the `v0.2.0` GitHub Release assets, not broken out separately in `leaderboard.json`.
- *External comparator note:* `sheetfit (v0.1-frozen)` (`mstege/sheetfit@v0.1-frozen`) was evaluated locally under the identical `switchbench_kit 1.0.0` harness and is not listed in the live `leaderboard.json`.

---

## Real Multi-Scroll Results (Public S3 & Hugging Face, Pure CPU)

All four real-scroll verifications stream directly from public S3 OME-Zarr volumes with zero AWS credentials and strict GP2027 lower-2/3 compliance (`PHerc1447 z_max = 13,710.3 < 15,942`; all other scrolls are non-GP2027).

| Scroll & Target Issue | Resolution | Problem Before (`Raw Public .tifxyz`) | Repaired After (`sheet-guard`) | Inverted Quads |
|---|---|---|---|---|
| **PHerc1447 `w058`** (`#3076`, safe lower-2/3 `z=13,626`) | `8.640 um` | `42.1%` on-sheet, `57.9%` dark void drift (`76.7 CT` mean) | **`66.8%` on-sheet**, **`99.8 CT` (+23.1 CT)** locked onto true wrap (`17 ms` retrace) | **`0`** |
| **PHerc0139 `w032/w033` + `w045-w047`** (`#3076` / `#3060`, `z=3,104`) | `9.362 um` | `107` colliding cells in switch window (`17,865` full-mesh); `w045/w046` `86.1%` duplicate (`0.08 vx`) | **`107 -> 36` (-66.4%)** switch overlap healed into crisp fibers; `w046-47` interleaf (`55` quads, `73.6 CT` prom., `>=7.5 vx` clearance); `75` `relative_windings.json` constraints | **`0`** |
| **PHerc0175A `HerculeX hxm7`** (jump seams + crest bias, `z=9,002`) | `8.640 um` | `5.65%` jump seams (`42.8 vx` max edge), `-3.4 CT` wall contrast, `47.3%` open air | **`0.00%` jump seams** (`15.4 vx` max edge), **`+11.2 CT` (+14.6 CT gain)**, **`64.9%` open air (`98.3%` wide-open)** | **`0`** |
| **PHercParis4 `w038-045`** (`#2923`, 43 eight-col stripes, `z=51,504`) | `2.400 um` | `64` missing stripe cells; Zero-CT biharmonic drifts into air (`91.1 CT`) | **`100%` bridged (`64/64`)**, **`137.8 CT` (+46.7 CT over Zero-CT)**, `5.33 vx` median CT shift (`14.04 vx` max) | **`0`** |

<details>
<summary>Inspect individual full-resolution Before/After + XY Cross-Section plates</summary>

### 1. PHerc1447 `w058` (`8.640 um`, Safe Lower-2/3 `z = 13,626 < 15,942`, `#3076`)
![PHerc1447 w058 Void Drift Repair](assets/pherc1447_w058_void_repair.png)

### 2. PHerc0139 (`9.362 um`, `#3076` / `#3060` Sheet-Switch Quarantine & Winding Resolution)
![PHerc0139 Sheet-Switch Repair](assets/pherc0139_sheet_switch_repair.png)

### 3. PHerc0175A `HerculeX hxm7` (`8.640 um`, Jump Quarantine + Crest-to-Recto Snap)
![PHerc0175A HerculeX Quarantine and Recto Snap](assets/pherc0175a_hxm7_quarantine_snap.png)

### 4. PHercParis4 (`2.400 um`, `#2923` 8-Column Invalid Stripe CT Bridging)
![PHercParis4 2.4um Stripe Bridge](assets/phercparis4_stripe_bridge.png)

</details>

---

## Synthetic Benchmark: CT-Guided Huber-IRLS vs Zero-CT Hole Filling (`#3090` Mode)

Zero-CT geometric continuation (biharmonic / Koiter developable inpainting) cannot see local 3D buckles, blisters, or non-developable flakes hidden inside a missing region. `sheet-guard` pairs thin-plate continuation with expanding-ring CT ridge locking inside a Huber trust region (`<= 6.5 vx` per ring), following true curved papyrus while rejecting adjacent decoy wraps `18 vx` away (`sigma = 5.5` CT noise injected in all tests):

| Scenario (18-vx Decoy Wrap Present) | Zero-CT RMSE | Zero-CT `>4 vx` Outliers | `sheet-guard` RMSE | `sheet-guard` `>4 vx` Outliers | CPU Time |
|---|---|---|---|---|---|
| Curved Wrap (`8.6-vx` sag) + Crack + 18-vx Decoy | `3.433 vx` (`max 8.29`) | `2,572 / 9,216` | **`0.158 vx`** (`max 0.55`) | **`0 / 9,216`** (`0` decoy jumps) | `6 ms` |
| Non-Developable Flake Hole (`11-vx` Dome + Decoy) | `3.276 vx` (`max 7.51`) | `32 / 144` | **`0.105 vx`** (`max 0.26`) | **`0 / 144`** (`0` inverted quads) | `12 ms` |
| Wide `64-vx` Curved Gap + Buckle + Crack + Decoy | `3.767 vx` (`max 6.03`) | `96 / 256` | **`0.194 vx`** (`max 0.56`) | **`0 / 256`** (`0` inverted quads) | `20 ms` |
| Periodic 8-Column Missing Stripes (`#2923` Mode) | `0.486 vx` (`max 0.83`) | `0 / 256` | **`0.116 vx`** (`max 0.23`) | **`0 / 256`** (`0` inverted quads) | `20 ms` |

![Synthetic Benchmark: CT Huber-IRLS vs Zero-CT](assets/synthetic_vs_zero_ct_benchmark.png)

---

## Architecture

- `sheet_guard/io_tifxyz.py` - VC3D `.tifxyz` reader/writer/verifier (`x/y/z.tif`, optional `nx/ny/nz.tif`, `mask.tif`, `meta.json`), keep-alive public S3 OME-Zarr v2 sparse streamer (`<= 512 MB` LRU cache, exact Z-slice HTTP range reads, `0` missed chunk corners), remote uncompressed `.tifxyz` window range reader, and GP2027 lower-2/3 Z firewall.
- `sheet_guard/quarantine.py` - Scale-aware `2 * step_vox` jump and `0.25 * step_vox` edge-collapse detector, largest jump-free connected-component isolator, iterative fold-back/inverted-quad pruner, exterior `CT == 0` phantom-wing pruner (`prune_exterior_phantoms`), CT off-sheet air-void detector, and multi-mesh duplicate (`#3060`) / sheet-switch (`#3076`) classifier.
- `sheet_guard/retrace_ct.py` - CT-guided expanding-ring Huber-IRLS curved-sheet retracer (`track_curved_sheet_patch` and in-place `.tifxyz` `retrace_masked_surface`) + exact sparse thin-plate/biharmonic zero-CT baseline (`inpaint_zero_ct_biharmonic`).
- `sheet_guard/recto_snap.py` - Sub-voxel crest-to-recto open-air auto-snapper testing both `+n` and `-n` normal orientations (`<= 6 vx` shift onto the sharpest rising air-to-papyrus wall) with normal smoothing to prevent mesh folds.
- `sheet_guard/windings.py` - Adjacent-winding sheet-switch resolver (`resolve_winding_pair`), CT-verified interleaf sheet extractor (`extract_interleaf_sheet`), and VC3D/`fit_spiral.py` `relative_windings.json` + `same_windings.json` exporter.
- `sheet_guard/render_qc.py` - Publication-grade Before/After flattened fiber-visible CT + exact XY cross-section plate renderer.
- `sheet_guard/switch_detect.py` - Zero-ML gradual & abrupt sheet-switch detector combining 3-parallel-strip CT lamellar sonogram flow (raw Level-3 CT) with multi-scale bipolar curvature dipoles, minor principal curvature (`|k_2|`), and ruling-axis ramp tracking.
- `sheet_guard/cli.py` - `sheet-guard` CLI (`repair`, `snap`, `audit-windings`, `detect-switches`, `render-qc`, `demo`) emitting JSON receipts.

---

## Quickstart

### Install (Pure CPU, `uv` or `pip`)

```bash
uv pip install "git+https://github.com/archie-fox/sheet-guard.git@v0.2.1"
```

### 1-Second Offline Demo

```bash
sheet-guard demo --out ./demo_out
```

Generates a curved sheet with a dark crack and an 18-vx decoy wrap, repairs an 18-vx sheet-switch corruption down to `< 0.5 vx` RMSE (`0` inverted quads), snaps onto the recto wall, and renders `demo_out/demo_before_after.png`.

### CLI Examples

```bash
# Quarantine jump seams + exterior CT==0 phantoms + dark air voids, retrace along CT, snap to recto, and render QC plate
sheet-guard repair \
  --mesh ./w058.tifxyz \
  --zarr https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr/ \
  --out ./w058_repaired.tifxyz \
  --scroll-id PHerc1447 \
  --prune-exterior-phantoms --quarantine-voids --fill-holes --snap-recto \
  --render-qc ./w058_qc.png

# Snap a crest-riding mesh (e.g. HerculeX hxm7) onto the rising air->papyrus recto wall
sheet-guard snap \
  --mesh ./patch.tifxyz \
  --zarr https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0175A/volumes/20250521115057-8.640um-1.2m-116keV-masked.zarr/ \
  --out ./patch_recto.tifxyz

# Audit windings for duplicates (#3060) & sheet switches (#3076) and export relative_windings.json
sheet-guard audit-windings \
  --meshes ./w032.tifxyz ./w033.tifxyz ./w045.tifxyz ./w046.tifxyz ./w047.tifxyz \
  --umbilicus-xy 3310,3310 \
  --out-json ./relative_windings.json \
  --same-windings-json ./same_windings.json

# Detect gradual & abrupt sheet switches on a .tifxyz patch (pure geometry or CT-backed at Level-3 = 19.2 um)
sheet-guard detect-switches \
  --mesh ./patch.tifxyz \
  --zarr https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr/ \
  --level 3 \
  --receipt-json ./alarms.json
```

### Reproduce Benchmarks & Tests

```bash
# Unit & E2E tests (pure CPU, ~1s)
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 pytest

# Synthetic benchmark vs zero-CT hole filling (~0.5s)
OMP_NUM_THREADS=2 python benchmarks/run_synthetic_benchmark.py

# Real 4-scroll public S3/HF verification suite
OMP_NUM_THREADS=2 python benchmarks/run_real_scroll_proofs.py
```

See [notebooks/sheet_guard_quickstart.ipynb](notebooks/sheet_guard_quickstart.ipynb) for a 1-click free-CPU Colab walkthrough and [CHANGELOG.md](CHANGELOG.md) for release notes.

## License

MIT - see [LICENSE](LICENSE). `sheet-guard` is pure-MIT code with zero ML models, zero bundled weights, and zero training data. External SwitchBench comparators remain under their respective upstream licenses.
