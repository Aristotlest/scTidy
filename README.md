<p align="center"><img src="docs/images/logo/sctidy_hex.png" width="160" alt="scTidy logo"></p>

# scTidy

[![PyPI](https://img.shields.io/pypi/v/sctidy)](https://pypi.org/project/sctidy/)
[![Python](https://img.shields.io/pypi/pyversions/sctidy)](https://pypi.org/project/sctidy/)
[![License: GPL-3.0-or-later](https://img.shields.io/badge/license-GPL--3.0--or--later-blue)](LICENSE)

scTidy is a Python toolkit for single-cell and spatial transcriptomics.
It works directly on [AnnData](https://anndata.readthedocs.io) objects and
provides Python versions of widely used R methods (Seurat, SoupX, scDblFinder,
Monocle, CellChat, limma, ...), tested against the original R or Python
implementations ([docs/VALIDATION.md](docs/VALIDATION.md) lists each comparison
and its tolerance). You do not need R to use it. Beyond the ports, one call
handles all samples of a study, plots come with their data, and every step is
recorded for the Methods section: see
[What scTidy adds for everyday analysis](docs/EASE_OF_USE.md).

> Status: v0.11.0 (current release, [PyPI](https://pypi.org/project/sctidy/)). Linux, Python 3.12. The validation
> numbers and figures below refer to release 0.6.1, the release the benchmark archive in
> [docs/benchmark_results/v0.6.1](docs/benchmark_results/v0.6.1) is tied to.

**Contents:** [Validation at a glance](#validation-at-a-glance) · [Install](#install) ·
[Architecture and workflows](#architecture-and-workflows) · [Quick start](#quick-start) ·
[What it can do](#what-it-can-do) · [Documentation](#documentation) · [Citing](#citing) ·
[For developers](#for-developers) · [License](#license)

## Validation at a glance

Every port is tested against one pinned reference release (R 4.6.2, Bioconductor 3.24, Seurat 6.0.1). At
release 0.6.1:

| Routine operation | Reference comparison | Result |
| --- | --- | --- |
| Normalisation, variable features, scaling, SCTransform | PBMC3k, ifnb, Visium mouse brain | deterministic stages bitwise identical or within 6e-13 |
| PCA, SNN graph, Louvain clustering | three datasets, nine resolutions | median ARI 0.962, 0.960 and 0.998 at resolution 0.5; within the R seed-to-seed range |
| Markers (FindAllMarkers) | three datasets, free runs | top-50 marker Jaccard 0.923 (same as R–R); log2 FC within 5.8e-13 on R labels |
| Single functions | 71 reference comparisons | 40 exact or within 1e-10; every tolerance comparison below its limit |
| Speed and memory | 10,000–200,000 cells | 1.4–1.7 times as fast as R; 29.5 against 41.1 GiB at 200,000 cells |

Doublet detection, pseudobulk DE and spatial comparisons, the figures, the acceptance rules and the test data:
**[docs/BENCHMARKS.md](docs/BENCHMARKS.md)**. The full list of compared functions is in
[docs/VALIDATION.md](docs/VALIDATION.md); operations not listed there have not been compared against R.

![Clustering agreement with R across resolutions on PBMC3k, ifnb and Visium mouse brain (A-C), free-run agreement on doublet calls, PCA and markers (D), doublet detection scores (E) and spatial deconvolution weights (F)](docs/images/validation_e2e.png)

*Clustering agreement with R across resolutions (A–C), free-run agreement (D), doublet detection (E) and
spatial deconvolution (F) at release 0.6.1.* More figures: [single-function deviation from the R reference](docs/images/validation_reference.png),
[speed and memory](docs/images/validation_scaling.png).

## Install

```bash
conda create -n sctidy python=3.12
conda activate sctidy
```

From PyPI (release versions):

```bash
pip install "sctidy[all]"
```

From GitHub (latest code on `main`):

```bash
pip install "sctidy[all] @ git+https://github.com/Aristotlest/scTidy.git"
```

One command installs every feature; there are no per-module installs to
remember. The PyPI wheel is prebuilt for Linux x86_64 with glibc 2.34 or newer
(Ubuntu 22.04, RHEL 9 and later). On other systems, and when installing from
GitHub, pip builds a small bundled C++ extension, so a C++ compiler is needed.

## Architecture and workflows

![scTidy architecture: inputs (10x matrices, h5ad, Seurat .rds, Visium, Visium HD, Stereo-seq) feed the tidy core (sctidy_object, sctidy_dict) on AnnData/Scanpy; the spatial, single-cell and analysis/plotting layers sit above it; outputs are h5ad files with history, tables, figures and the Methods text](docs/images/architecture.png)

![scTidy routes: the FASTQ module makes count matrices; the 13 steps run on a Seurat route and a scanpy route; the workflow profiles and the 7 integrated calls follow set_workflow; the spatial layer skips cell-only steps and adds spatial calls](docs/images/workflow_routes.png)

![Single-cell workflow as one method chain, with step numbers, the Seurat and scanpy routes, the optional SoupX line, and the downstream analyses](docs/images/workflow_chain.png)

Seurat and Scanpy run as two parallel routes. Choose one per analysis with
`set_workflow` ([Choose the route](#choose-the-route-set_workflow));
[ROUTES](docs/ROUTES.md) lists both routes per step, the integrated calls and
the spatial layer. What the workflow adds over calling the methods one by one
is summarised in [EASE_OF_USE.md](docs/EASE_OF_USE.md); the design and data
contracts are in [DESIGN.md](docs/DESIGN.md).

## Quick start

Import the package once. The main workflow functions are available from the
package root:

```python
import sctidy as st
```

The single-cell workflow is a chain of steps (load → doublets → QC → normalise
→ integrate → cluster → markers). Every call takes one object or a dict
`{sample_id: object}`, so **one sample and many samples run through the same
calls**. Successful outermost calls contribute to a session history from which scTidy can draft Methods text.

### Choose the route: `set_workflow`

Choose the workflow once, right after loading. Every step that Seurat and Scanpy
implement differently (steps 4–7, 9, 10 and 12 of [ROUTES.md](docs/ROUTES.md), and the integrated calls that
run them) takes `route=` with `'seurat'` or `'scanpy'`; a route you leave out follows
the workflow, and a route you pass always wins.

```python
samples = samples.set_workflow("sctidy")   # or "seurat_default", "scanpy_default"
samples.get_workflow()                     # 'sctidy'
```

An object read with `read_sc_object` gets the workflow that matches its earlier processing (Seurat results: `seurat_default`; Scanpy results: `scanpy_default`; scTidy: `sctidy`), with a warning; pass `workflow=` to choose another.

| Workflow | Set with | Preprocessing and markers | Clustering |
| --- | --- | --- | --- |
| `sctidy` (default) | nothing, or `set_workflow("sctidy")` | Seurat route | Leiden on the weighted SNN graph (`cluster_method="leiden"`, `leiden_method="igraph"`) |
| `seurat_default` | `set_workflow("seurat_default")` | Seurat route | Seurat's `FindClusters` default: Louvain (algorithm 1) |
| `scanpy_default` | `set_workflow("scanpy_default")` | Scanpy route | Scanpy Leiden |

The preprocessing column covers `run_samples_integration` too: the Seurat route runs Seurat 6.0.1 LogNormalize, vst variable genes and ScaleData with `pct_mt` regression; the Scanpy route runs Scanpy `normalize_total` + `log1p`, dispersion-based variable genes and `scale` without regression. PCA follows the route too; Harmony is shared. `sctidy` clusters with Leiden because Leiden guarantees connected clusters, which Louvain does not ([Traag et al. 2019](https://doi.org/10.1038/s41598-019-41695-z)). Every Seurat clustering algorithm reproduces Seurat's labels for the same graph and seed; the `cluster_method` values are listed in [SAMPLE_INTEGRATION_WORKFLOW.md](docs/SAMPLE_INTEGRATION_WORKFLOW.md).

Three **optional** steps fit into the 13-step order:

| After step | Optional step | Function | Input | Output |
| --- | --- | --- | --- | --- |
| 3 (QC) | Ambient RNA correction (SoupX; `method="decontx"` for DecontX) | `remove_ambient_rna` | QC-filtered cells with raw counts; the unfiltered droplets of the same run (`raw_feature_bc_matrix`, read with `load_samples(..., matrix="raw")`; optional for DecontX) | corrected integer counts in `layers["counts"]`; the contamination fraction per sample in `uns["sctidy"]["ambient_rna"]` (table: `tidy_records("ambient_rna")`); DecontX also gives it per cell in `obs["ambient_contamination"]` |
| 5 (variable genes) | Sex-gene exclusion, for samples of both sexes | `run_samples_integration(exclude_sex_genes=True)`; `"mouse"` for mouse | gene symbols or Ensembl IDs; the list is `st.sex_genes(species=...)`: all chrY genes plus `XIST`/`TSIX` (10x GRCh38-2024-A; GRCm39-2024-A for mouse), or the same rule applied to your GTF with `gtf=` | these genes removed from `var["highly_variable"]`, so they stay out of scaling and PCA; their number in the integration record (`n_sex_genes_excluded`) |
| 5 (variable genes) | Cell-cycle correction | `score_cell_cycle`, then `scale_data(vars_to_regress=["S_Score", "G2M_Score"])` (both in `run_samples_integration(run_cell_cycle=True)`) | log-normalised counts; human gene symbols (for mouse, pass `s_genes` and `g2m_genes`) | `obs["S_Score"]`, `obs["G2M_Score"]`, `obs["Phase"]`; the two scores are regressed out of `layers["scaled"]` |

### Run it

Put one folder per sample under `data/`, each with the Cell Ranger output
(`data/donorA/outs/filtered_feature_bc_matrix/` or
`data/donorA/filtered_feature_bc_matrix/`; plus `raw_feature_bc_matrix/` for the
optional SoupX step). The folders can come from a facility, a public data set or
the [FASTQ module](#fastq-processing-separate-module):

```python
import sctidy as st

# 1 - Load: one {sample_id: sctidy_object} dict, one entry per folder under data/
paths = st.find_sample_paths("data", platform="10x_chromium")
# paths = paths.pick_sub_dict(["donorA"])     # one sample: the same calls below

# OPTIONAL - all droplets of each run (raw_feature_bc_matrix/) for SoupX
raw = (
    st.find_sample_paths("data", platform="10x_chromium", matrix="raw")
    .load_samples(platform="10x_chromium", matrix="raw")
)

filtered = (
    paths.load_samples(platform="10x_chromium", species="human")
    .set_workflow("sctidy")                    # route: "sctidy" (default), "seurat_default", "scanpy_default"
    .remove_doublets_scdblfinder(library_column="sample_id")  # 2 - scDblFinder on each sample
    .run_qc_report()["obj_filtered"]           # 3 - per-sample MAD thresholds
    .remove_ambient_rna(raw)                   # OPTIONAL - SoupX per sample; delete to skip
)

clustered = (
    filtered
    # 4-8 - merge (as Seurat merge), normalisation, variable genes, scaling, PCA, Harmony
    .run_samples_integration(run_cell_cycle=True,     # OPTIONAL cell-cycle regression (Seurat route)
                             exclude_sex_genes=True)  # OPTIONAL chrY genes and XIST/TSIX out of the variable genes
    # 9-11 - neighbour graph, clusters at resolutions 0.1-0.9, UMAP
    .run_samples_clustering(reduction="pca_harmony", dims=30, default_resolution=0.5)
)

# OPTIONAL - spliced/unspliced counts for RNA velocity from velocyto looms
# (data/<sample_id>/velocyto/<sample_id>.loom); skip when the counts came from
# STARsolo in the FASTQ module, which already adds these layers
clustered = clustered.add_velocity_layers_from_loom(st.find_loom_paths("data"))

# 12 - marker genes per cluster (Seurat FindAllMarkers; Scanpy rank_genes_groups under scanpy_default)
# (groupby=None: the active identity, which run_samples_clustering set to the resolution-0.5 column)
markers = clustered.find_all_markers()

# 13 - Methods paragraph of every call above, with versions and references
print(st.methods_text(session=True))
```

Every method is also a function of the same name: `clustered.find_all_markers(...)` is
`st.find_all_markers(clustered, ...)`, and `run_qc_report` returns a dict of results whose
`"obj_filtered"` entry is the filtered samples. To keep the QC report, assign it first
(`qc = samples.remove_doublets_scdblfinder(library_column="sample_id").run_qc_report()`, with `samples` the
`load_samples` result) and continue from `qc["obj_filtered"]`.

**What each step did, per sample.** Every step writes a record into each
sample (`uns["sctidy"][<step>]`); `tidy_records` reads one record from all
samples into one table with a `sample_id` column, anywhere in the chain and
also on the merged object after integration:

```python
filtered.tidy_records("ambient_rna", keys=["rho", "rho_low", "rho_high", "low_support"])
clustered.tidy_records("qc_filter.thresholds")   # per-sample QC cut-offs, after merging
clustered.tidy_records()                         # list the available records
```

**One sample or many.** The calls are the same. With several samples, cell
names become `<sample>_<barcode>`, the genes are the union over samples (zero
where a sample lacks a gene, as Seurat `merge` does) and Harmony integrates
the samples. With one sample, cell names stay the barcodes and Harmony is
skipped with a warning (`X_pca_harmony` is then a copy of `X_pca`, so the next
call is unchanged). Each sample must contain the requested expression layer;
integration omits other layers missing from any sample with a warning. Shared
gene names must have consistent nonblank `gene_ids`. Seurat variable feature
selection requires at least one gene with positive variance in each batch.

**Large datasets.** ScaleData writes a dense cells x 2,000 matrix, as in
Seurat (about 1.5 GB for 37,000 cells). `run_samples_integration` stops with an
error when this needs more than `max_dense_bytes` (20 GB by default, enough for
about 500,000 cells); raise it for larger data, or lower it on a small machine.

**Saving.** `write_h5ad` on a sample dict writes one `.h5ad` file per sample
into one directory, plus `sctidy_dict.json`; `st.read_h5ad_dict` reads the
directory back as the dict:

```python
filtered.write_h5ad("out/filtered")            # out/filtered/donorA.h5ad, ..., sctidy_dict.json
filtered = st.read_h5ad_dict("out/filtered")   # {sample_id: sctidy_object}
```

A single `sctidy_object` is saved the same way with `obj.write_h5ad(path)` and read
back with `st.read_sc_object(path)`. Results of any number of completed steps stay in
the same object (`layers`, `obsm`, `uns['sctidy']` registry), so they are saved and
restored with it:

```python
velocity = clustered.run_velocity()                  # results stay in the same object
velocity.write_h5ad("out/velocity.h5ad")
velocity = st.read_sc_object("out/velocity.h5ad")    # registry and results restored
```

Plain string columns are preserved by default (pass `convert_strings_to_categoricals=True`
for AnnData's automatic conversion); the original metadata stays unchanged, and saving
stops if conversion would merge distinct index labels or lose integer precision. With
`overwrite=True`, replacement files get new names and the manifest switches only after the
complete batch is written. For a temporary checkpoint of anything (dicts, tables, plots),
use `st.save_session(obj, "checkpoint.session.gz")` and `obj = st.load_session("checkpoint.session.gz")`;
session files are for the same environment and your own files only, h5ad is for data that
must last.

Each call composes the steps of [ROUTES.md](docs/ROUTES.md) with fixed arguments; run the
steps one by one to change one of them, e.g. `st.run_seurat_integration(...)` for Seurat
CCA/RPCA instead of Harmony. scTidy prints warnings when it has to assume something about
your data, such as whether a layer really contains raw counts. Read them.

Notebooks:
[examples/scTidy_example.ipynb](examples/scTidy_example.ipynb) runs these calls
with explanations of every step;
[examples/basic_mainline_workflow.ipynb](examples/basic_mainline_workflow.ipynb)
runs the 13 steps one by one on synthetic data
([step-by-step notes](docs/BASIC_MAINLINE.md)). More notebooks and scripts are in
[examples/](examples/).

> **Optional: the `>>>` pipe.** The method chain above is plain Python. As an alternative,
> `a >>> f(x=1)` means `f(a, x=1)`. It is not plain Python syntax:
> `python -m sctidy.core.pipeline <file>.pyp` handles it for scripts; in Jupyter/IPython, run
> `from sctidy.core.pipeline_interactive import enable_pipeline; enable_pipeline()` once first
> (otherwise you get `SyntaxError: invalid syntax`). In plain Python, write the calls
> nested or one per line instead.

### Expression sources: `source=None`

A `source` names the matrix a function reads: `"X"`, `"layer:<name>"` or
`"raw"`. Loaders, `normalize_log1p` and the Seurat reader record the kind of
each matrix in `uns["sctidy"]["sources"]`: raw `counts` or
`log1p_normalized` (natural log1p). `read_sc_object` on an `.h5ad` file
registers an unregistered integer `layers["counts"]` as `"layer:counts"`, so a
saved object needs no manual registration. A function that needs one of these
kinds takes `source=None` by default and looks it up there, so the quick start
passes no `source`:

| Needs | `source=None` resolves to | Functions |
| --- | --- | --- |
| raw counts | `"layer:counts"`, else `"X"`, else the only counts source | QC metrics, doublet detection, `normalize_log1p`, `run_sctransform`, `split_by_ident`, `run_samples_integration`, `get_expression`, `feature_cv`, `summarize_expression`, `summarize_state_expression`, `summarize_celltype_state_expression`, `fit_monocle3_models` (count families), `prepare_velocity_input` (`spliced_source` and `unspliced_source` stay explicit) |
| natural log1p | the only log1p layer (`"layer:lognorm"` after `normalize_log1p`, `"layer:data"` from a Seurat RDS whose `data` is LogNormalize), else the only log1p source | marker tests (`find_all_markers`, ...), `scale_data`, `run_pca`, module and cell-cycle scores, `run_seurat_integration`, `run_singler`, `predict_cell_labels`, `run_scanpy_label_transfer`, `find_transfer_anchors` and `run_seurat_label_transfer` (`query_source`; counts with SCT normalisation), `trajectory_sample_statistics`, CellChat, CellPhoneDB, NicheNet, dot plots, violin plots, `plot_feature`, gene features in `plot_umap` |
| scaled values | `"layer:scaled"` (written by `scale_data`); raises when it is absent | `plot_annotated_heatmap`, `run_diffusion_map`, `run_pls` |

`select_highly_variable` takes counts on the Seurat route and the log1p source
on the Scanpy route. `run_pca` with `source=None` reads the log1p source; pass
`source="layer:scaled"` for PCA on scaled values. When several matrices
qualify, the object default (`obj.set_default_source(...)`) chooses among them;
if it is not one of them, or nothing qualifies, the call stops and says what to
pass. An explicit `source` is used as given, so existing scripts give the same
results; the marker functions also reject an explicit source of the wrong kind.

`estimate_ambient_contamination`, `prepare_trajectory_input`,
`aggregate_pseudobulk`, `run_rctd` and `find_spatially_variable_features` also
look up registered sources.

Sample and group columns resolve the same way. `sample_column=None` takes the
default recorded with `set_default_sample`, else the only `obs` column named
`sample_id`, `sample`, `orig.ident` or `orig_ident`, and stops when there are
several or none; `read_sc_object` records that column when it is unique, and
`load_samples` writes `sample_id`. `groupby=None` and `cell_type_column=None`
take the active identity, set by `set_idents`, `find_clusters` and
`run_samples_clustering`; the pseudobulk DE functions fall back to the `group`
column of `aggregate_pseudobulk`. `plot_umap` still needs `cell_type_column` or
`features`.

```python
obj = st.read_sc_object("cells.h5ad")       # integer layers["counts"] -> "layer:counts"
obj = obj.set_default_sample("donor")       # only if obs has no single recognised sample column
obj = obj.set_idents("cell_type")
obj.summarize_composition()                 # sample_column and groupby resolved
```

Experimental design and measurement units still need to describe your experiment.

### FASTQ processing (separate module)

FASTQ processing is a module of its own: it turns `fq.gz` files into the vendor
output folders that [Run it](#run-it) starts from (for 10x,
`outs/filtered_feature_bc_matrix/` and `outs/raw_feature_bc_matrix/`). If you
already have these folders, skip this module; the optional SoupX step needs
`raw_feature_bc_matrix/`, not the FASTQ files. The platform is always stated
explicitly; scTidy does not guess it from file names.

```python
import sctidy as st

# 1 - Find: {sample_id: fastq_dir}; the sample is the FASTQ prefix
#     (donorA_S1_L001_R1_001.fastq.gz -> "donorA"), in fastq/ or its subfolders
fastqs = st.find_fastq_paths("fastq", platform="10x_chromium")

# 2 - Compute: Cell Ranger count per sample; all samples are checked first,
#     then run one after another into runs/<sample_id>
runs = st.run_omics_workflow_batch(
    fastqs,
    platform="10x_chromium",
    output_dir="runs/",
    transcriptome="refdata-gex-GRCh38-2024-A",
    run=True,
)

# runs/<sample_id>/outs/ has the layout of data/<sample_id>/outs/: continue with
# "Run it" above, reading st.find_sample_paths("runs", platform="10x_chromium")
```

Per-sample settings go in the dict, for example
`fastqs = {"donorA": {"fastq_dir": "fastq/A", "chemistry": "SC3Pv3"}, ...}`;
`fastqs.pick_sub_dict(["donorA"])` runs one sample. For a single sample,
`st.run_omics_workflow(platform="10x_chromium", sample_id="donorA", ...)` takes
the same parameters.

| `platform` | Tool run by scTidy | Result in AnnData |
| --- | --- | --- |
| `"10x_chromium"` | Cell Ranger (or STARsolo via `fastq_to_object`) | counts; STARsolo adds spliced/unspliced layers |
| `"visium"`, `"visium_hd"` | Space Ranger | counts, spot/bin coordinates, images |
| `"stereoseq"` | SAW | counts per bin, coordinates |

With `run=False` (the default) you get the plan only, without running anything.
The vendor tools are installed separately; STAR-based runs need at least 32 GB
of memory. Details: [FASTQ_WORKFLOW](docs/FASTQ_WORKFLOW.md).

### Coming from R / Seurat?

`sctidy_object` gives you dplyr-style verbs on cell metadata:

```python
import sctidy as st

obj = st.sctidy_object(result)
obj.filter("nCount_RNA > 1000").count("sample_id", "seurat_leiden_igraph_res_0_5", prop=True)
```

See the [R → scTidy cheat sheet](docs/TIDY_VERBS.md).

## What it can do

Each row links to the scTidy guide and to the paper describing the original method.

| Task | scTidy guide | Original method |
| --- | --- | --- |
| QC metrics and filtering | [CALCULATE_QC](docs/CALCULATE_QC.md), [FILTER_QC](docs/FILTER_QC.md) | Seurat ([Hao et al. 2024](https://doi.org/10.1038/s41587-023-01767-y)) |
| Empty-droplet calling | [DROPLET_CELL_CALLING](docs/DROPLET_CELL_CALLING.md) | EmptyDrops ([Lun et al. 2019](https://doi.org/10.1186/s13059-019-1662-y)) |
| Ambient RNA removal | [AMBIENT_RNA](docs/AMBIENT_RNA.md) | SoupX ([Young & Behjati 2020](https://doi.org/10.1093/gigascience/giaa151)); DecontX ([Yang et al. 2020](https://doi.org/10.1186/s13059-020-1950-6); vendored decontX-python) |
| Doublet detection | [SCRUBLET](docs/SCRUBLET.md), [SCDBLFINDER](docs/SCDBLFINDER.md) | Scrublet ([Wolock et al. 2019](https://doi.org/10.1016/j.cels.2018.11.005)); scDblFinder ([Germain et al. 2022](https://doi.org/10.12688/f1000research.73600.2)) |
| Normalisation (SCTransform) | [SPATIAL_SCT](docs/SPATIAL_SCT.md) | sctransform ([Hafemeister & Satija 2019](https://doi.org/10.1186/s13059-019-1874-1); [Choudhary & Satija 2022](https://doi.org/10.1186/s13059-021-02584-9)) |
| Batch integration | [HARMONY_INTEGRATION](docs/HARMONY_INTEGRATION.md), [SEURAT_INTEGRATION](docs/SEURAT_INTEGRATION.md), [FASTMNN](docs/FASTMNN.md) | Harmony ([Korsunsky et al. 2019](https://doi.org/10.1038/s41592-019-0619-0)); Seurat CCA ([Stuart et al. 2019](https://doi.org/10.1016/j.cell.2019.05.031)); MNN ([Haghverdi et al. 2018](https://doi.org/10.1038/nbt.4091)) |
| Clustering and UMAP | [CLUSTERING_WORKFLOW](docs/CLUSTERING_WORKFLOW.md) | Leiden ([Traag et al. 2019](https://doi.org/10.1038/s41598-019-41695-z)); UMAP ([McInnes et al. 2018](https://arxiv.org/abs/1802.03426)) |
| Marker genes | [MARKERS](docs/MARKERS.md) | Seurat `FindAllMarkers`; Scanpy ([Wolf et al. 2018](https://doi.org/10.1186/s13059-017-1382-0)) |
| Cell-type annotation | [SINGLER](docs/SINGLER.md), [REFERENCE_MAPPING](docs/REFERENCE_MAPPING.md) | SingleR ([Aran et al. 2019](https://doi.org/10.1038/s41590-018-0276-y)) |
| Trajectories | [MONOCLE2_PYTHON_CORE](docs/MONOCLE2_PYTHON_CORE.md), [MONOCLE3_STATISTICS](docs/MONOCLE3_STATISTICS.md) | Monocle 2 ([Qiu et al. 2017](https://doi.org/10.1038/nmeth.4402)); Monocle 3 ([Cao et al. 2019](https://doi.org/10.1038/s41586-019-0969-x)) |
| Gene regulatory networks | [REGULON_ANALYSIS](docs/REGULON_ANALYSIS.md) | SCENIC ([Aibar et al. 2017](https://doi.org/10.1038/nmeth.4463); [Van de Sande et al. 2020](https://doi.org/10.1038/s41596-020-0336-2)) |
| Cell–cell communication | [CELLCHAT](docs/CELLCHAT.md), [CELLPHONEDB](docs/CELLPHONEDB.md), [NICHENET](docs/NICHENET.md) | CellChat ([Jin et al. 2021](https://doi.org/10.1038/s41467-021-21246-9)); CellPhoneDB ([Efremova et al. 2020](https://doi.org/10.1038/s41596-020-0292-x)); NicheNet ([Browaeys et al. 2020](https://doi.org/10.1038/s41592-019-0667-5)) |
| Differential abundance | [MILO](docs/MILO.md) | Milo ([Dann et al. 2022](https://doi.org/10.1038/s41587-021-01033-z)) |
| Pseudobulk differential expression | [PSEUDOBULK_DESIGN](docs/PSEUDOBULK_DESIGN.md), [BULK_LIMMA](docs/BULK_LIMMA.md), [EDGER_QL](docs/EDGER_QL.md) | limma ([Ritchie et al. 2015](https://doi.org/10.1093/nar/gkv007)); edgeR ([Chen et al. 2025](https://doi.org/10.1093/nar/gkaf018)); DESeq2 ([Love et al. 2014](https://doi.org/10.1186/s13059-014-0550-8)) |
| Gene-set scoring and enrichment | [GSVA](docs/GSVA.md), [PRERANKED_GSEA](docs/PRERANKED_GSEA.md) | GSVA ([Hänzelmann et al. 2013](https://doi.org/10.1186/1471-2105-14-7)); fgsea ([Korotkevich et al. 2016](https://doi.org/10.1101/060012)) |
| Spatial deconvolution | [SPATIAL_RCTD](docs/SPATIAL_RCTD.md), [SPATIAL_WORKFLOW](docs/SPATIAL_WORKFLOW.md) | RCTD ([Cable et al. 2022](https://doi.org/10.1038/s41587-021-00830-w)) |
| FASTQ processing plans | [FASTQ_WORKFLOW](docs/FASTQ_WORKFLOW.md) | Cell Ranger / Space Ranger and other vendor tools (run externally) |
| Resource management | [RESOURCES](docs/RESOURCES.md) | Unified cache, bundled files and license-gated resource handling |

External files (gene aliases, the GO annotation snapshot, the NicheNet prior, CellChatDB,
CellPhoneDB, cisTarget rankings and CellTypist models) are managed by `sctidy.resources` and a
declarative manifest: `list_resources`, `resource_status`, `verify_resource`,
`resolve_resource`, `fetch_resource` and `prune_cache`, also available as
`python -m sctidy.resources list|status|verify|fetch|prune`. The cache root is
`$SCTIDY_CACHE_DIR` (default `~/.cache/sctidy`), never the working directory;
`SCTIDY_OFFLINE=1` forbids network access. The bundled GO 3.24 snapshot is verified offline and
used automatically by GO enrichment. Details: [docs/RESOURCES.md](docs/RESOURCES.md).

### Plotting

Plots are plotnine (`ggplot`) objects that follow the layout of the R plotting
code they port. Each plotting function returns its plotnine object and shows it
once by default at the end of a notebook cell, after any `+ theme(...)` you
append; `show=False` returns the plot without showing it, `save=` writes a file
(images, `dpi=300` by default) before display, and the returned object also has
`.save(path, width=..., height=..., dpi=...)`. A function that returns several
panels (`plot_cellrank_result`, `plot_velocity_result`, a multi-colour
`plot_rna_velocity`) returns a dict of plots and displays it once as one
combined figure; ending a cell with one entry shows only that entry. Because
the return value is a plotnine object, it can be extended before display, e.g.
`plot_umap(...) + theme(figure_size=(8, 8))` (use `& theme(...)` for every panel
of a composition).
Most plots come in two steps: `prepare_*` builds the plotting table from the
data, `plot_*` draws it, so the table can be checked or exported on its own.
On a `sctidy_object` both steps are also one method that returns the figure
(`clustered.plot_umap(...)`, `plot_dotplot`, `plot_sc_violin`, `plot_spatial`,
`plot_cell_type_percentage`). Plotting functions live in `sctidy.plotting`,
`sctidy.qc.plotting`, `sctidy.spatial.spatial_plots`, `sctidy.annotation.annotated_heatmap`
and the module of the analysis they draw; [docs/FUNCTIONS.md](docs/FUNCTIONS.md) lists every
plotting function with its arguments.

Matplotlib is kept only where plotnine cannot express the request:
`plot_embedding`, `plot_feature` and `plot_cellphonedb_interactions` accept
`ax=` and then draw the same content on that Matplotlib `Axes` and return it
instead of a ggplot. Shapes without a plotnine geom (curved arrows, T-bars,
rounded boxes in `plot_topic_regulatory_map` and
`plot_reference_workflow_flowchart`) are drawn by private Matplotlib layers
inside the ggplot, and the velocity plots let scVelo draw off-screen and redraw
the result as plotnine layers; in both cases the result is still a ggplot, as
the docstrings state.

Plots chain like the workflow. A `prepare_*` function returns the plot data, which carries its
plot functions as methods: `clustered.prepare_umap(...).plot_umap()` is
`plot_umap(prepare_umap(clustered, ...))`. Analysis results that a plot function draws
directly work the same way (`run_mfuzz(...).plot_mfuzz_clusters()`,
`clustered.summarize_composition(...).plot_composition()`, `run_nichenet`,
`infer_cellchat_communication`, ...), and plots drawn straight from the object are object
methods (`clustered.plot_embedding(...)`, `plot_feature`, `plot_qc_overview`,
`plot_expression_violin`, `plot_annotated_heatmap`, and the one-step `plot_umap`,
`plot_dotplot`, `plot_sc_violin`, `plot_spatial`, `plot_cell_type_percentage`). Figures are
drawn by name; on a table result `.plot` stays the pandas plot accessor. Dict results come back as `sctidy_plot_dict`, tables as
`sctidy_plot_table` (a `pandas.DataFrame`), so the data can be inspected before drawing; a plot
method that does not fit the data raises an error naming the one that does
([`sctidy.core.plot_data`](docs/FUNCTIONS.md#sctidycoreplot_data)). For example, after the quick start:

```python
from plotnine import theme

filtered["donorA"].plot_qc_overview(show=False).save("qc_donorA.png", dpi=150)
umap = clustered.plot_umap(
    reduction="umap",
    cell_type_column="seurat_leiden_igraph_res_0_5",
) + theme(figure_size=(8, 8))              # shown once at the end of the cell
umap.save("umap.png", width=6, height=6, dpi=150)
table = clustered.prepare_dotplot(  # plot data, drawn with .plot_dotplot()
    features=["CD3E", "MS4A1", "LYZ", "NKG7", "PPBP"],
)
dots = table.plot_dotplot(show=False)
dots.save("dotplot.png", width=6, height=4, dpi=150)
share = clustered.summarize_composition().plot_composition(show=False)
```

## Documentation

Every public function, its parameters and its return value:
[docs/FUNCTIONS.md](docs/FUNCTIONS.md). In a session, `.params()` on any function or method
lists its parameters, defaults, the values each workflow fills in, the descriptions and a
usage example:
`st.find_clusters.params()`, `obj.run_pca.params("route")`. `import sctidy as st` exposes the
mainline functions; `functions = st.load_all_functions(globals())` makes every public function
and class callable by its bare name (`rerun_subclustering`, `case_when`, ...). All documentation
pages by topic: [docs/README.md](docs/README.md).

| Guide | Contents |
| --- | --- |
| [EASE_OF_USE.md](docs/EASE_OF_USE.md) | what scTidy adds over calling each method separately |
| [ROUTES.md](docs/ROUTES.md) | the Seurat and Scanpy route per step, the integrated calls and the spatial layer |
| [DESIGN.md](docs/DESIGN.md) | design principles and data contracts |
| [VALIDATION.md](docs/VALIDATION.md) | how each port was checked against the original, with versions and tolerances |
| [BENCHMARKS.md](docs/BENCHMARKS.md) | validation figures, acceptance rules and test data |
| [FUNCTIONS.md](docs/FUNCTIONS.md) | every public function, its parameters and its return value |
| [RESOURCES.md](docs/RESOURCES.md) | external files, the resource manifest and the cache |
| [FASTQ_WORKFLOW.md](docs/FASTQ_WORKFLOW.md) | FASTQ processing plans and vendor tools |
| [TIDY_VERBS.md](docs/TIDY_VERBS.md) | dplyr-style verbs for coming from R / Seurat |
| [DEPENDENCIES.md](docs/DEPENDENCIES.md) | packages used by each feature and the tested environment |

scTidy builds on [Scanpy](https://doi.org/10.1186/s13059-017-1382-0) and
[anndata](https://doi.org/10.21105/joss.04371) from the
[scverse](https://doi.org/10.1038/s41587-023-01733-8) ecosystem.

## Citing

A paper describing scTidy is in preparation. Until then, please cite this
repository with the version you used (GitHub's "Cite this repository" button
reads [CITATION.cff](CITATION.cff)) **and** the original papers of the methods
you ran, listed in the table above.

## For developers

```bash
git clone https://github.com/Aristotlest/scTidy.git && cd scTidy
pip install ".[all]"
python setup.py build_ext --inplace
python -B -m pytest -q tests/
```

R is only used by the tests that compare scTidy with R; they are skipped when
`Rscript` is not available. Details: [docs/DEPENDENCIES.md](docs/DEPENDENCIES.md).

## License

GPL-3.0-or-later. Some bundled components carry their own licenses; see
[NOTICE.md](NOTICE.md), [licenses/](licenses/) and `sctidy/_vendor/` before
redistributing.
