# Changelog

## v0.2.1

- Add `prune_exterior_phantoms()` and `sheet-guard repair --prune-exterior-phantoms` to strip masked-out `CT == 0` phantom wings touching the surface boundary while preserving enclosed interior cracks.
- Accept both `--receipt-json` and `--out-json` on `sheet-guard detect-switches`, and fix the SwitchBench Paris4 Level-3 example URL in `README.md`.
- Fix Colab quickstart notebook install command (removed placeholder URL) and add the optional live public S3 `PHerc1447 w058` lower-2/3 cell.
- Hoist SwitchBench-natural v1 results in `README.md` with live leaderboard link, exact deduplicated alarm counts, and clear external-comparator labeling.
- Expand cleanroom compliance tests across docs, notebook, and packaging metadata.

## v0.2.0

- Add zero-ML `sheet-guard detect-switches` combining 3-parallel-strip CT lamellar sonogram flow with bipolar curvature geometry cues (frozen SwitchBench-natural v1 evaluation).

## v0.1.0

- Initial pure-CPU release: `.tifxyz` jump/void quarantine, Huber-IRLS curved-sheet CT retracing, crest-to-recto snapping, and `relative_windings.json` auditing.
