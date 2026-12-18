# Scoped spatial platform IO (first batch)

## Unified input entry

`from sctidy.io.object_io import read_sc_object` provides one entry returning one
`sctidy_object` for single-cell, spatial and bulk inputs. Its default is
`platform='auto'`, which recognizes the spatial platforms below by directory signature
or extension and reads everything else as `'10x_chromium'`. It delegates to the
existing readers; no counting or spatial algorithm is duplicated.

- `obj = read_sc_object(visium_outs, sample_id='sample1')` detects Visium
  from the coordinate-table directory signature.
- `obj = read_sc_object(hd_outs, sample_id='sample1', bin_size=8)` detects
  HD from `binned_outputs`. A selected `square_008um` directory already declares
  its resolution. CSV position fallback still requires `positions_file`.
- `obj = read_sc_object('sample.gem.gz', sample_id='sample1',
  bin_size=20)` (or a SAW `.gef`)
  dispatches to Stereo-seq; bin size is lattice steps, not micrometers.
- `obj = read_sc_object(matrix_dir)` reads an isolated 10x H5/MTX matrix as
  `'10x_chromium'`. Spatial 10x output is recognized by its directory (coordinate
  tables, `binned_outputs`); pass that directory, not the matrix inside it, to keep
  the spatial metadata.
- `obj = read_sc_object('saved.h5ad')` restores the existing object with all
  spatial metadata intact, without inventing a platform classification.

`platform` also accepts `visium`, `visium_hd`, and `stereoseq` (and `10x_chromium`)
as explicit overrides. Multiple conflicting platform signatures require an override.
Reader options pass through unchanged; unsupported options raise rather than
being ignored. Counts, expression source, bin resolution and physical pitch are
never inferred from expression values. This entry reads processed results, not
raw FASTQ, images alone, arbitrary in-memory matrices, or cell-bin GEF.

## FASTQ orchestration (new batch)

### Unified upstream dispatcher

`from fastq_workflow import run_omics_workflow` is one user-facing entry for
single-cell, Visium, Visium HD and Stereo-seq. Assign its single dict result to
one variable; fields are `platform`, `status`, `workflow`, `outputs`, `logs`,
`validation`, `reader_options`, and optional `result`.

FASTQ does **not** determine assay or chemistry reliably. `platform` must be
explicitly one of `10x_chromium`, `visium`, `visium_hd`, or `stereoseq` (the
former name `single_cell` raises with a hint); unknown
or `auto` is rejected before tools run. The dispatcher calls the existing
platform planners/runners; platform-specific arguments are unchanged and passed
through, and invalid or irrelevant arguments fail rather than being ignored.
Default `run=False` returns a dry-run plan without creating outputs. Set
`run=True` only to execute a vendor workflow. `return_result=True` opts into one
in-memory sctidy_object at `result`; no H5AD is automatically saved. Successful
count outputs are parsed/validated before status is `validated`; failures raise
and preserve vendor logs/native outputs. Cell Ranger dispatch here is count-only
(it does not implicitly run velocyto). Stereo-seq runs SAW 8.3 `saw count` and
always validates the selected GEF before reporting `validated`.

`run_omics_workflow_batch(samples, platform=..., output_dir=..., **shared)`
plans every sample first, then runs them sequentially; `samples` may be the
`{sample_id: fastq_dir}` dict from `find_fastq_paths(fastq_dir, platform=...)`
(Visium/HD; Stereo-seq takes per-sample `fastq_r1`/`fastq_r2`). It returns one
dict with `platform`, `status`, `samples` (per-sample results above), `failed`
(`on_error='continue'` records failures instead of raising) and `sample_paths`
(`{sample_id: outs or GEF}` for `load_samples(..., platform=...)`).

Examples (platform-specific required arguments omitted here for brevity):
`result = run_omics_workflow(platform='10x_chromium', sample_id=..., output_dir=..., fastq_dir=..., transcriptome=...)`;
`result = run_omics_workflow(platform='visium', sample_id=..., output_dir=..., fastq_dir=..., transcriptome=..., slide=..., area=..., image=...)`;
HD also requires probe set, CytAssist image and explicit bin size; Stereo-seq
requires the `saw` executable, chip SN/mask, explicit paired lane files, kit
version, sequencing type, reference and an explicit `memory_gb >= 70`. For Visium/HD,
`reader_options={'matrix_file': ..., 'positions_file': ..., 'load_images': True}`
controls post-run object import only.

`fastq/spatial_fastq.py` is an independent adapter layer; it does not alter
`fastq/omics_workflow.py` or `fastq/starsolo_workflow.py`, and it never writes during planning.

- `plan_visium_workflow` / `run_visium_workflow` support only explicitly declared
  Visium fresh-frozen polyA input. Slide, area, transcriptome, microscope image,
  sample, paired FASTQ lanes, and output root are required. FFPE/probe assays are
  refused rather than represented by a generic chemistry flag.
- `plan_visium_hd_workflow` / `run_visium_hd_workflow` require a probe-set CSV,
  CytAssist image, slide and area, with explicit `bin_size=2|8|16`. The reader
  must be told which H5 or MTX result to use when both exist. Output is validated
  by `read_visium_hd`, including positions and nonempty count axes; an exit code
  alone is not success. No H5AD is saved automatically.
- `import_visium_result` and `import_visium_hd_result` are explicit AnnData
  imports after raw execution. Execution itself returns validated output metadata,
  not an automatically saved object. Use `matrix_file` explicitly if H5 and MTX
  coexist. HD bin size selects a reader output, not an invented count CLI flag.
- `slidefile` is an optional explicit local GPR/VLF path. Omitting it allows the
  vendor's documented slide-design retrieval; no local fallback is synthesized.
  Offline runs must supply it. Input microscope images are TIFF/JPEG, not PNG;
  reader validation covers the actual output registered PNG/scalefactor pair.
- Resources: `n_jobs=None, memory_gb=None, total_memory_gb=None` resolve through
  `resolve_fastq_resources` exactly as for Cell Ranger (memory tiers, default
  `n_jobs` capped at the available CPUs, explicit values used as given). The plan
  carries the `resources` dict and the argv passes `--localcores <n_jobs>
  --localmem <memory_gb>`, both documented 10x Space Ranger count options. See
  [FASTQ_RESOURCES.md](FASTQ_RESOURCES.md).
- Every command is an argv list and runs with `shell=False`. Execution rebuilds
  the canonical plan, checks the executable's reported Space Ranger 3.1.x–3.x or
  4.1.x–4.x boundary and `count --help`, retains an exclusive log on failure, and
  refuses an existing output root. Real execution (2026-11-28): Space Ranger 4.1.0
  through `run_visium_workflow(run=True)` on the tiny inputs bundled with Space
  Ranger (slide V19L29-035, area A1) produced 3,354 spots x 48 genes; the scTidy
  AnnData equals an independent `scanpy.read_10x_h5` of the same outs. Against the
  vendor `spaceranger testrun` matrix the barcodes are identical and counts differ
  by at most 2, because `testrun` disables polyA/TSO trimming while `count`
  trims by default. This is a vendor smoke test, not a public-dataset or research
  acceptance; Space Ranger 3.x and 4.0 were not run. Synthetic subprocess fixtures
  cover command/failure contracts only, never biological results.
- Space Ranger runs with the same minimal allowlisted environment as SAW plus
  Martian `MRO_*` settings; thread variables are passed through, not pinned.
  Martian writes part of the environment as `[environ] NAME=value` lines into
  the pipestance `_log` and its copy inside `<sample_id>.mri.tgz`; after the run
  (success or failure) both are redacted as for SAW (only the `_log` members of
  the archive are rewritten), and the validated plan records them under
  `log_redaction` (paths and counts only). See
  [FASTQ_WORKFLOW.md](FASTQ_WORKFLOW.md) for the shared allowlist.

### Stereo-seq boundary (SAW 8.3 `saw count`)

Supported backend: **SAW 8.3** (`saw count`, transcriptomics, square bins);
8.3.0 is the validated release. The SAW 7.1 shell-script/SIF backend was
removed. `plan_stereoseq_workflow(sample_id, output_dir, *, saw, chip_sn,
chip_mask, fastq_r1, fastq_r2, kit_version, sequencing_type, organism, tissue,
reference, n_jobs=None, memory_gb=None, total_memory_gb=None,
rrna_remove=False, uniquely_mapped_only=False, no_bam=False, image=None,
skip_cellbin=True, create_gem=False, read_matrix='tissue', bin_size=1)` writes
nothing and returns one argv step:

`saw count --id=<sample_id> --sn=<chip_sn> --omics=transcriptomics
--kit-version=... --sequencing-type=... --chip-mask=... --organism=...
--tissue=... --reference=... --fastqs=<output_dir>/fastqs --output=<output_dir>
--threads-num=<threads> --memory=<memory_gb> [--rRNA-remove]
[--uniquely-mapped-only] [--no-bam] [--create-gem] [--skip-cellbin]
[--image=...]`

- Inputs are explicit. `kit_version` (e.g. `'Stereo-seq T FF V1.2'`) and
  `sequencing_type` (e.g. `'PE100_50+100'`) are required, as in the SAW CLI.
  `chip_sn` must equal the chip-mask filename stem
  (`<chip_sn>.barcodeToPos.h5`). `reference` is a SAW `makeRef` folder with
  `STAR/Genome`. `organism`/`tissue` are single tokens (letters, digits, `_.-`).
- FASTQ discovery: SAW 8.3 accepts only FASTQ *folders* (`--fastqs`, help text
  "Path(s) to folder(s), containing all needed FASTQs") and scans them inside
  its compiled binary. scTidy therefore never passes a user folder: `fastq_r1`
  and `fastq_r2` are explicit equal-length lists, and execution stages
  symlinks with exactly those basenames into `output_dir/fastqs`, the only
  folder passed. Names must be `<stem>_1.fq.gz`/`<stem>_2.fq.gz` or
  `<stem>_R1.fq.gz`/`<stem>_R2.fq.gz` with a stem of letters, digits, `_` and
  `-`: SAW 8.3 `config/count.smk` derives the lane sample as
  `basename.split('.')[0]`, and `config/base.smk` rule `map` selects R1 files
  whose path contains that sample and the R2 file ending in
  `<stem>_2.fq.gz`/`<stem>_R2.fq.gz`. The planner replays this selection on
  the staged paths and refuses lists in which any lane would not select exactly
  its own pair. After the run, the `fq1`/`fq2` lists SAW records in
  `<output_dir>/<sample_id>/pipeline-logs/config.yaml` must equal the staged
  files. Single-read (Q4) layouts are not supported.
- Resources: `n_jobs` resolves like `n_jobs` in `resolve_fastq_resources` and
  becomes `--threads-num` (Snakemake cores; rules claiming more threads are
  scaled down). SAW 8.3 passes `--memory` to Snakemake as the global
  `--resources mem_gb=<memory>` pool: it is a scheduling budget, not an RSS
  limit, and any job declaring more `mem_gb` than the pool aborts the run. In
  SAW 8.3.0 `config/resources.yaml` the largest fixed transcriptomics
  declaration is `annotation: mem_gb: 70`; alignment declares a data-dependent
  value from the CIDCount file (62 for the validated chip). `memory_gb` must
  therefore be at least 70, so the automatic tiers (at most 56 GB) are refused
  and an explicit `memory_gb` is required; larger chips may need more.
- `no_bam=False` (default) keeps SAW's annotated BAM under
  `outs/bam/annotated_bam`, consistent with the project BAM-retention policy;
  `no_bam=True` is an explicit storage opt-out recorded as
  `resources['create_bam'] = False`. `create_gem=False` by default because GEF
  is SAW's native matrix and GEM duplicates it as text; with `create_gem=True`
  SAW writes `<chip_sn>.<matrix>.gem.gz` and execution requires it to give the
  identical AnnData as the GEF. Without `image`, cell segmentation cannot run,
  so `skip_cellbin` must stay True; cell-bin outputs are never read.
- Paths are restricted to ASCII letters, digits, `_`, `.`, `/` and `-`, because
  SAW 8.3 builds internal shell command strings from them.

`execute_stereoseq_workflow(plan, *, run=False, return_result=False)` returns
the plan unchanged when `run=False`. With `run=True` it rebuilds the canonical
plan, resolves `saw`, requires `saw --version` to report 8.3.x and
`saw count -h` to list every planned flag, refuses an existing `output_dir`,
stages the FASTQ symlinks, and runs SAW with `shell=False`, cwd `output_dir`
and log `output_dir/logs/<sample_id>_saw_count.log`. SAW (like Space Ranger,
Cell Ranger and STARsolo) runs with a minimal allowlisted environment instead
of the full parent environment: `PATH`, `HOME`, `USER`, `LOGNAME`, `SHELL`,
`LANG`, `LANGUAGE`, `LC_*`, `TZ`, `TMPDIR`/`TMP`/`TEMP`, `LD_LIBRARY_PATH` and
the thread variables already present (`OMP_NUM_THREADS`, `MKL_NUM_THREADS`,
`OPENBLAS_NUM_THREADS`, `NUMEXPR_NUM_THREADS`, `VECLIB_MAXIMUM_THREADS`,
`BLIS_NUM_THREADS`; SAW's own thread settings are unchanged); an allowed name
that still matches the credential pattern (KEY, TOKEN, SECRET, PASSW,
CREDENTIAL, COOKIE, AUTH, SESSION, PRIVATE) is dropped, and values are passed
unchanged. The `--version` / `count -h` probes use the same environment. SAW 8.3
writes its whole environment into `pipeline-logs/stereo_log` as
`<timestamp> [environ] NAME=value` lines, so after SAW exits (success or
failure, before output validation can raise) every such line keeps timestamp,
tag and NAME while the value becomes `<redacted by scTidy>`; any other line
containing the full value (length >= 8) of a credential-pattern variable of the
parent environment has that value replaced as well. The rewrite is atomic
(temporary file + replace), keeps the file mode and never drops lines. The run
record gains `log_redaction`, a list with one entry for `stereo_log` holding
`path`, `exists`, `environ_lines`, `secret_value_lines` and `redacted_lines`
(counts only, never values); a failed run reports the redacted line count in its
error. Validation
then checks the recorded SAW version and FASTQ lists, reads
`outs/feature_expression/<chip_sn>.<read_matrix>.gef` (`'tissue'` default or
`'raw'`) with `read_stereoseq` at the planned `bin_size`, compares the GEM when
created, and requires a BAM unless `no_bam`. The returned dict adds `log`,
`saw_version`, `verified_output` (`n_obs`, `n_vars`, `total_counts`) and
`status='validated'`; `return_result=True` adds the AnnData as `result`. No
H5AD is written; outputs and logs survive errors.
`run_stereoseq_workflow(*args, run=False, return_result=False, **kwargs)`
combines both steps, and `import_stereoseq_result(path, sample_id=...,
bin_size=...)` reads an explicitly named GEF or GEM.

Evidence boundary. Synthetic tests use a labelled stand-in `saw` executable
that writes SAW 8.3-shaped folders, GEF and GEM files; they cover the command,
staging, validation and failure contracts, not alignment. Separately, one real
SAW 8.3.0 run (2026-11-28; chip SS200000135TL_D1, mouse brain, kit
`Stereo-seq T FF V1.2`, `PE100_50+100`, one lane `*_read_1/2.fq.gz`,
`--skip-cellbin --no-bam`, GRCm39 reference) was produced outside scTidy with
the same `saw count` flags. Its `tissue.gef` (66,021,093 bin1 rows,
27,626 genes, 38,289,917 spots) and the `geftools view -b 1` GEM export read
to identical AnnData at `bin_size=1` and `50`. `--create-gem`, BAM output,
images/cell bins, multi-lane and `_R1/_R2` naming were not exercised by a real
run.

Official contract evidence (retrieved 2026-11-14): Space Ranger GitHub pinned
commit `974e49c1b641fa9c1d48d24989a7d5aa72e0b4ca` (`main.rs`, SHA256
`e377a15fb6d02aa59c413df486e14642677df8b0fd0abd78f0b629ec37fc9492`). This is
contract evidence, not copied vendor code. Licensing remains subject to the
respective upstream distributions.

## Entry points and contracts

`spatial_io.read_visium`, `read_visium_hd`, and `read_stereoseq` return an
in-memory `sctidy_object` (the object shared by single cell and spatial) around a
native AnnData, not vendor-specific objects. AnnData attributes are forwarded;
use `obj.adata` where a native AnnData is required (slicing, Scanpy). They do
not write files, modify input files, run alignment, or concatenate samples. One call = one sample,
one library and one resolution; use distinct `sample_id` values across samples.
`sample_id` and `library_id` are required/nonempty identifiers without colons
(`library_id` defaults to `sample_id`). Global uniqueness depends on the caller
not reusing sample IDs for distinct libraries.

```python
from sctidy.io.spatial_io import read_visium, read_visium_hd, read_stereoseq
v = read_visium('/path/to/outs', sample_id='sample_a', tissue_only=False)
h = read_visium_hd('/path/to/outs', sample_id='sample_b', bin_size=8)
s = read_stereoseq('/path/to/CHIP.tissue.gef', sample_id='sample_c', bin_size=100)
```

### Visium

- Space Ranger outs: `filtered_feature_bc_matrix.h5` OR
  `filtered_feature_bc_matrix/` MTX; if both exist select `matrix_file` explicitly.
  Existing `object_io.read_sc_object(format='10x')` validates matrix axes and
  counts. No deprecated `scanpy.read_visium` is used. The existing H5 path uses
  `scanpy.read_10x_h5(gex_only=False)`; feature IDs, not symbols, remain the axis.
- `spatial/tissue_positions.csv` (header) or
  `spatial/tissue_positions_list.csv` (legacy headerless six-column file).
  Ambiguity requires explicit `positions_file`. Relative overrides resolve
  against the supplied outs directory.
- Join by barcode ID, never row position. Missing matrix coordinates, duplicate
  position IDs and nonfinite coordinates error. Extra position barcodes are
  legitimate for filtered matrices, are counted in import metadata, and are
  not added as artificial zero-expression observations.
- `obsm['spatial']` = full-resolution pixel **x=pxl_col, y=pxl_row**.
  `in_tissue`, `array_row`, `array_col` and pixel columns remain in obs.
- `tissue_only=False` retains every barcode in the supplied matrix, including
  off-tissue barcodes. `True` explicitly filters and records the excluded count.
  The supplied *filtered* matrix itself is already a vendor-selected subset;
  the reader cannot recover barcodes absent from it.

### Visium HD

Supply exactly one `.../binned_outputs/square_002um`, `square_008um` or
`square_016um` directory, or an outs/binned_outputs directory with explicit
`bin_size=2|8|16` (micrometers). Conflicting directory/size selections error.
No default resolution is chosen. Each object has observation unit `square_bin`,
**not cell**. Named bin side length is known in micrometers; full-resolution
pixel-to-physical calibration is still `unknown` without an explicit calibration.

Default positions are `spatial/tissue_positions.parquet`. The reader checks
for `pyarrow` before reading and never installs it. CSV fallback must be explicit:
`positions_file='spatial/tissue_positions.csv'`. The CSV and parquet paths
require the same six coordinate columns. Cell-segmented HD outputs are not
supported.

### Stereo-seq square-bin GEF and molecule GEM

`read_stereoseq(path, *, sample_id, bin_size, ...)` dispatches on the suffix:
`.gef` (SAW 8 square-bin GEF, HDF5) or `.gem`/`.gem.gz`; other suffixes raise
NotImplementedError. Both paths are vectorised (no per-row Python loop) and
give identical AnnData for the same data.

GEF: `geneExp/bin1` is read with h5py in blocks: the `gene` table (`geneID`,
`geneName`, `offset`, `count`; GEF version 4) and the `expression` table (`x`,
`y`, `count`). Gene offset/count ranges must partition the expression rows
exactly. GEF files without `geneID` (pre-version-4 gene tables), `cellBin`
groups or a non-`Bin` `bin_type` raise NotImplementedError. Only genes with
expression rows enter `var`. The stored `x`/`y` are relative to the
`expression` attributes `minX`/`minY`; scTidy adds them to obtain absolute
lattice coordinates. This follows from SAW 8.3.0 `saw convert gem2gef` on a
GEM declaring `#OffsetX=1000`/`#OffsetY=2000`: the GEF keeps `x`/`y`
unchanged and records `minX=1000`/`minY=2000`, and `gef2gem` writes the same
offsets back.

GEM and gzip GEM use tab-delimited headers, optional leading `#key=value`
comments, `geneID`, integer `x`, integer `y`, and exactly one of `MIDCount`,
`MIDCounts`, `UMICount` (variants verified in upstream Stereopy). `#OffsetX`
and `#OffsetY` are added to `x`/`y` (default 0). `#BinType` other than `Bin`,
`#BinSize` other than 1, and cell-labelled columns raise NotImplementedError.
Optional `geneName` is retained as `var['gene_name']`; symbols never replace
IDs, shared names across IDs are allowed, and conflicting nonempty names for
one ID error (GEF and GEM alike). Literal `NA` is an ID/name, not missing;
empty gene names remain missing. GEM v0.1 `geneID` can itself be a symbol; the
adapter preserves it without claiming it is a stable accession. Repeated
molecule rows are summed, not deduplicated.

Explicit positive integer `bin_size` is in lattice steps of the absolute
coordinates: `bin_x=floor((x+offset_x)/bin_size)`,
`bin_y=floor((y+offset_y)/bin_size)`. Negative integer coordinates are
supported, with mathematical floor rather than truncation. Sparse int64
aggregation preserves zeros and totals. Coordinates are lower bin edges, not
centroids and not shifted by the minimum coordinate. The offsets are recorded
in `uns['spatial'][library_id]['metadata']` (`offset_x`, `offset_y`,
`coordinate_frame`). Values outside the exact-integer +/- (2**53-1) range and
totals beyond int64 are rejected rather than risking numeric corruption. The
whole bin1 table is held in memory as compact arrays; out-of-core aggregation
is not implemented. Measured on the real SAW 8.3.0 tissue matrix above
(66,021,093 rows): GEF bin 1 took 72.8 s / 11.6 GiB peak RSS and bin 50 took
10.3 s / 5.2 GiB; the 2.7 GB GEM took 96.7 s / 12.1 GiB and 28.5 s / 7.2 GiB.

`lattice_pitch` and `lattice_pitch_unit` must be declared together if known;
otherwise physical units are `unknown`. Declared pitch records physical bin
size without rescaling `obsm['spatial']`. `origin` and `y_direction` default to
`unknown` and can be explicitly declared; do not assume y orientation. GEF
declares `resolution` (500 in SAW 8.3 output) without a unit, so it is recorded
as provenance and not converted into `lattice_pitch`. **Cell-bin GEF/GEM, SAW
cell segmentation outputs and other SAW formats are not implemented.**

## Shared native object contract

- `X`: raw counts; `layers['counts']`: independent raw counts copy.
- `obs_names`: `sample_id:original_barcode`; obs also includes `original_barcode`,
  `sample_id`, `library_id`, `platform`, `observation_unit`.
- `obsm['spatial']`: finite x,y, in the input coordinate frame described above.
- `uns['sctidy']`: existing sources/defaults/schema contract; default expression
  source is `layer:counts`; import records source paths, selection and filtering.
- `uns['spatial'][library_id]`: detached `metadata`, `images`, `scalefactors`.
  Metadata declares coordinate unit, origin, y direction, bin size and its unit,
  physical unit, and coordinate key. Unknown values are explicit strings.
- Counts, axis IDs and metadata construction reuse `object_io` validation.
  Negative/nonfinite/fractional counts, ambiguous IDs and missing positions fail.
  No automatic feature renaming or count normalization occurs in a reader.
- Native `a.write_h5ad(...)` and `anndata.read_h5ad(...)` work; writing is always
  an explicit caller action, never a reader side effect.

## Optional images: real registration, not invented bounds

`load_images=False` by default. Opt in with `load_images=True` and
`image_resolution='hires'|'lowres'`. This requires the actual
`tissue_<resolution>_image.png` and `scalefactors_json.json`, with positive finite
`tissue_<resolution>_scalef`. Missing files/scales error. Images must be RGB/RGBA.
Coordinates stay in full-resolution pixels. The actual vendor transform is
`image_xy = fullres_xy * scale`; pixel centers use origin upper left.
For width W and height H, recorded full-resolution pixel-edge extent is
`[-0.5/scale, (W-0.5)/scale, -0.5/scale, (H-0.5)/scale]`.
No physical calibration or spot diameter is invented.

```python
from sctidy.spatial.spatial_plots import prepare_spatial, plot_spatial
v = read_visium('/path/to/outs', sample_id='a', load_images=True)
entry = v.uns['spatial']['a']
prepared = prepare_spatial(v, coordinate_key='spatial',
                                  features=['actual_feature_id'], source='layer:counts')
plot = plot_spatial(prepared, y_direction='down',
                           image=entry['images']['hires'],
                           image_extent=entry['metadata']['image_extent_fullres'])
```

Existing plotting takes explicit coordinates, image and extent; it does not
interpret vendor metadata or calibrate images itself. Use `y_direction='down'`
with the full-resolution Visium image extent. Stereo-seq image loading is not
implemented because no registration contract is established.

## Downstream module map and scientific limits

| Existing module | What can be reused | Not provided |
| --- | --- | --- |
| `sc_tidy_object`, `sc_qc`, `sc_features` | Explicit-source QC, log normalization, HVGs, scaling | Spatial tissue QC, platform-aware QC thresholds |
| `gene_annotation_db`, feature annotation interface | Explicit species/ID annotation and feature QC flags | Inferred biological flags from unknown GEM IDs |
| `sc_clustering`, expression/marker modules | Expression-based PCA/neighbors/clusters, markers subject to their design contracts | Spatial neighbors or spatially constrained clustering |
| `sc_spatial_plotting` | Coordinate/feature preparation, point plotting, optional registered image | Histology registration, segmentation |
| Existing sample-level differential/composition modules | Replicate-aware analysis when their inputs/design are supplied | Treating spots/bins as independent biological replicates |

The third scoped batch adds library-local spatial neighbors, global Moran I,
and descriptive neighborhood counts (see below). Later modules add RCTD
deconvolution ([SPATIAL_RCTD.md](SPATIAL_RCTD.md)), neighbourhood enrichment
([SPATIAL_NEIGHBORHOOD_STATISTICS.md](SPATIAL_NEIGHBORHOOD_STATISTICS.md)) and
BANKSY matrices ([BANKSY.md](BANKSY.md)). Segmentation, registration and
histology analysis are not implemented. Ordinary
expression neighbors are not spatial neighbors. QC must first receive `qc_mt`, `qc_ribo`, `qc_hb`
annotations (possibly explicitly unknown); readers intentionally do not infer
species or fabricate these flags. Bins/spots are not single cells, so ordinary
single-cell thresholds and cell-calling assumptions need scientific review. On a Spatial object
`run_qc_report`, `filter_qc_mad` and `preview_qc_mad` default to MAD bounds on `nFeature_Spatial`
and `nCount_Spatial` only: spots are not removed on `pct_mt` unless it is selected, and the report
shows its distribution without a cutoff ([FILTER_QC.md](FILTER_QC.md)). The doublet and
ambient-RNA calls (`run_scrublet`, `run_scdblfinder`, `remove_doublets_scdblfinder`,
`remove_ambient_rna`) raise on spots and bins. [ROUTES.md](ROUTES.md) maps the spatial layer onto
the Seurat and scanpy routes.
Descriptive niches from neighbourhood label composition (Seurat 6.0.1
`BuildNicheAssay` port, `spatial_niche.build_niche_assay`) are documented in
[SPATIAL_NICHE.md](SPATIAL_NICHE.md); they are k-means clusters, not tested
domains.

## Executable synthetic example and tests

`examples/spatial_platforms.py` is a linear, temporary-directory example creating
all three fixture types and running readers -> existing QC -> normalization ->
spatial draw/save. It declares toy feature flags unknown, uses explicit plotting
y orientation, reports totals, and cleans up all fixtures/plots. It is not a
central configuration framework and does not use external study data.

Run with the approved interpreter:

```sh
python -B -m pytest -q tests/io/test_spatial_io.py
python -B examples/spatial_platforms.py
```

## Spatial-native downstream (third batch)

`spatial/analysis.py` accepts native AnnData and `sctidy_object` through the same
implementation. Graph construction returns the same container type and copies
by default; `inplace=True` returns the input. Table functions are read-only.
No additional wrapper pipeline is created. As elsewhere in scTidy, `source=None` takes the
registered source of the kind the function needs (log1p values for Moran I, mark variogram,
BANKSY and spatial feature plots; raw counts for RCTD and the spatial SCT kernels), and
`coordinate_key` defaults to `'spatial'`, where the spatial readers store coordinates.
`library_column=None` takes the library column recorded on the object
(`uns['sctidy']['spatial']['library_column']`: the readers record `'library_id'`;
subsetting, saving and `run_samples_integration` keep it, `split_by_sample`/
`split_by_ident` drop it when the column is not kept) and raises when none is
recorded, e.g. on single-cell objects. `annotation_column=None` of
`summarize_spatial_neighborhoods` and `spatial_neighborhood_enrichment` takes the
active identity. The SCT kernels, `build_niche_assay` and `prepare_spatial` keep
`library_column=None` with its own meaning (one pooled library, pooled neighbours,
no image registration).

```python
from sctidy.spatial.analysis import (
    build_spatial_neighbors, spatial_autocorrelation,
    summarize_spatial_neighborhoods,
)

# Choose units from the reader's coordinate metadata, not the platform name.
# This example is specifically full-resolution Visium pixel coordinates.
# library_column=None reads the column the reader recorded ('library_id').
v = build_spatial_neighbors(
    v, coordinate_key='spatial',
    key_added='spatial_local', units='full-resolution pixel', k=6,
)
# Alternatively explicitly choose radius=<positive distance> without k.
moran = spatial_autocorrelation(
    v, source='layer:lognorm', graph_key='spatial_local_connectivities',
    features=['exact_feature_id_1', 'exact_feature_id_2'],
    n_permutations=999, random_seed=7,
)
summary = summarize_spatial_neighborhoods(
    v, graph_key='spatial_local_connectivities',
    annotation_column='caller_label',   # None: the active identity (set_idents)
)
# summary['neighborhoods']: long obs_id × observed nonmissing neighbor_group
# summary['obs']: complete detached original obs, without renaming or collisions
```

Replace illustrative feature IDs with exact IDs in the selected expression
source. There is no symbol guessing. `key_added` is explicit; existing graph
keys require `overwrite=True`. Destinations are `obsp[key+'_connectivities']`,
`obsp[key+'_distances']`, and `uns[key]`. Metadata records coordinate key,
library column, supplied units, method/parameter, tie policy and no conversion.
Use the reader's declared coordinate frame/units; no pixel-to-µm conversion is
inferred. Each library is processed independently, even with overlapping slide
coordinates. Connectivity is binary, symmetric union, off-diagonal CSR. Distances
are Euclidean in all supplied coordinate dimensions, on the same support;
coincident observations have explicitly stored zero distances. Use connectivity,
not nonzero distances, to identify those edges. k is capped at library size minus
one; singletons have no edges. Radius includes its boundary. kNN uses cKDTree
selection on lexicographically sorted observation IDs: tied candidates are chosen
deterministically for the same runtime, not expanded to all tied observations;
this is not a cross-SciPy-version tie-order promise. No dense n×n distance matrix
or quadratic fallback is used. Radius output itself can be quadratic if the
caller explicitly chooses a radius connecting all observations.

Both summary functions require a symmetric sparse binary connectivity graph
and reject any cross-library edge. Self loops are excluded. Moran I uses
`n / S0 * z.T @ W @ z / (z.T @ z)` on nonisolated observations within each
library; returned `n` is the actual support size. Fewer than three supported
observations, zero edges and constants give genuine NaN, whereas valid zero I
is retained. Requested nonfinite expression values (including isolates) raise
an error; one feature column is densified at a time, never the full expression
matrix. `n_permutations=0` gives NaN p-values. Otherwise each feature replays
the same seeded sequence of within-library permutations, so changing feature
order preserves its p-value. The test reports the positive-autocorrelation
right-tail empirical `(1 + count(perm_I >= I)) / (B + 1)`. BH is within library
using the **full requested feature-family size**, including undefined tests;
undefined tests retain NaN. Request order is retained. No Squidpy equivalence
or patient-level inference is claimed.

Neighborhood counts are descriptive, not an enrichment test. The denominator
is valid labeled neighbors, not all neighbors. Isolates and missing-only
neighborhoods have NaN proportions, not zero. Numeric label 0 remains a valid
category; missing values never become a category. Group rows use observed
nonmissing annotation values across the object, including zero-count groups.
If the whole annotation is missing, the long table is empty and the full obs
table is still returned.

### Reuse mature expression/reference functionality, respect boundaries

`examples/spatial_mainline_workflow.ipynb` is a linear executable mainline with
kernel metadata `sctidy`: synthetic GEM input → nullable feature flags → existing
QC/explicit flagging → normalize → HVG → PCA → existing neighbors/Leiden/UMAP →
caller-supplied toy labels → spatial graph/Moran/neighborhoods → existing spatial
plot. `examples/spatial_analysis.py` provides the same small runnable workflow
and a reusable fixture helper. Counts and default raw-count X are preserved;
no outputs are saved. These are software demonstrations, not real findings.

Expression clusters may describe expression structure but neither expression
clustering nor spatial graph partitioning is a validated biological spatial
domain algorithm. No substitute is exported under a mature method name.
Deconvolution is provided by `run_rctd` ([SPATIAL_RCTD.md](SPATIAL_RCTD.md)), not by
these descriptive functions; segmentation requires image/object evidence and
registration needs explicit image alignment, and neither is implemented.

For existing reference label mapping, supply an independently annotated
reference (`obs['cell_type']` complete, at least two labels), shared **exact gene
IDs**, and genuinely matching expression scales on reference and query:

```python
from sctidy.annotation.label_prediction import fit_reference_mapping, map_query_labels
model = fit_reference_mapping(
    reference, label_column='cell_type', source='layer:lognorm', genes=shared_gene_ids,
    n_components=10, random_seed=7,
)
predictions = map_query_labels(
    query, reference_model=model, source='layer:lognorm',
    k=15, min_support=0.7,
)
```

The strings do not establish scientific comparability: both matrices must have
actually been normalized on a defensible comparable scale. Choose components
within retained reference rank and k within reference size. This recipe requires
real caller inputs and is not a fake trained model. On spots/bins, transferred
labels describe a dominant reference signature, **not composition or
spatial deconvolution**. Observation units (spot/bin/segmented cell) must be kept
separate from biological replicate/patient units; within-slide spot-level tests
do not establish between-patient effects.

## Fetched upstream contracts and version boundaries

Inspected on 2026-11-14; moving branch URLs are evidence snapshots, not a promise
of compatibility with all historical/future releases. Implementations are
independently written adapters; vendor implementation source was not copied.

- HTTP 200: https://raw.githubusercontent.com/10XGenomics/spaceranger/master/README.md
  identifies Space Ranger v3.1 HD support and the informational-only source boundary.
- HTTP 200: https://raw.githubusercontent.com/10XGenomics/spaceranger/master/lib/python/cellranger/spatial/data_utils.py
  supplies the six tissue-position names/types and full-resolution row/column contract.
- HTTP 200: https://raw.githubusercontent.com/10XGenomics/spaceranger/master/lib/python/cellranger/spatial/hd_feature_slice.py
  verifies `square_{bin_size_um:03d}um` bin naming and micrometer size interpretation.
- HTTP 200: https://raw.githubusercontent.com/10XGenomics/spaceranger/master/lib/python/cellranger/spatial/slide.py
  inspected as an official alternate source, not used as a GEM or position specification.
- HTTP 200: https://raw.githubusercontent.com/STOmics/Stereopy/main/stereo/io/reader.py
  `read_gem`: GEM v0.1/v0.2 geneID/geneName boundary, MIDCounts/MIDCount/UMICount
  variants and cell-labelled input distinctions. Upstream dropping NA rows and
  symbol-axis behavior are deliberately **not** adopted.
- HTTP 200: https://raw.githubusercontent.com/scverse/scanpy/main/src/scanpy/readwrite.py
  fetched for IO context, not relied upon as an official 10x format specification.
- Official support page https://www.10xgenomics.com/support/software/space-ranger/latest/analysis/outputs/spatial-outputs
  returned HTTP 429; its contents were not treated as fetched evidence. Alternate
  official GitHub sources above were fetched successfully. Some guessed source
  paths returned 404 and were not used as evidence. HD parquet compatibility is
  tested synthetically against the six-column contract, not an external dataset.
- https://raw.githubusercontent.com/STOmics/SAW/main/README.md was fetched
  (HTTP 200). That README alone is not a GEM specification, hence the additional
  Stereopy reader inspection. It is not evidence for complete SAW format support.
- SAW 8.3.0 local installation (inspected 2026-11-29): `saw --version`,
  `saw count -h`, `saw convert gef2gem/gem2gef -h`, and the Snakemake files
  `config/count.smk`, `config/base.smk` (rule `map` FASTQ pairing, BAM move,
  `--create-gem` conversion) and `config/resources.yaml` (per-rule `mem_gb`).
  GEF layout was read from SAW-produced files; no SAW code is copied.
