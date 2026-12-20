# Bundled Resource Data Sources

This directory contains resource files shipped with the scTidy wheel.

## GO Annotation Snapshot

- **Files**: `go_3.24.sqlite`, `go_3.24_keys.sqlite`
- **Source**: OrgDb 3.24.6 / GO.db 3.24.0 (Bioconductor 3.24)
- **Built**: 2026-11-27 (see `annotations/current-release.json` in the source repository)
- **Purpose**: Offline GO over-representation analysis
- **Build script**: `scripts/build_go_annotation_db.py` (not distributed)
- **Reference export**: `benchmarks/ora/export_reference_data.R` (not distributed)
- **SHA256**:
  - `go_3.24.sqlite`: f2ac5e61cc263f53e784f29ef5ac7db85a926822138a6e2f4a4a3646cf7d696f
  - `go_3.24_keys.sqlite`: f67e971a7eba4f8daf8c1262665ab05a0950bca41bd2e51a4f89048a32c8ea47

These snapshots match the versions recorded in `manifest.json`.
