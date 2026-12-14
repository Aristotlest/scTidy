# End-to-end benchmarks (scTidy vs the R workflow)

These scripts produced the end-to-end comparisons of scTidy with the R reference workflow (Seurat /
scDblFinder / harmony / spacexr / DESeq2) on public data. They are kept for reproducibility. They are not part
of the package (not in the wheel or sdist) and are not CI tests. Input files are not included; see
[DATASETS.md](DATASETS.md) for their sources, sha256 values and sizes.

Every analysis step, parameter, seed and output format is the same as in the runs that the evaluation results
come from. The only changes made when the scripts were copied here are:

- machine paths were replaced by command-line arguments;
- `sctidy` is imported from this checkout, found from the script location;
- every entry point has a usage guard (`--help`, wrong argument count) that runs before any analysis;
- a licence header was added.

## Layout

| Directory | Study | Scripts |
| --- | --- | --- |
| `d1_pbmc3k/` | D1: 10x PBMC3k, single sample, no integration | `d1_full_r.R`, `d1_full_py.py`, `d1_stageA.py`, `d1_evaluate.py`, `run_d1.sh` |
| `d2_ifnb/` | D2: Kang 2018 ifnb (ctrl + stim), harmony integration | `d2_full_r.R`, `d2_full_py.py` (v1), `d2_full_py_v2.py`, `d2_stageA.py` (v1), `d2_stageA_v2.py`, `d2_evaluate.py`, `run_d2_v2.sh`, diagnostics `d2_diag_hvg_ties.R`, `d2_diag_ties.R` |
| `d3_visium/` | D3: Visium mouse brain anterior, SCTransform + RCTD | `d3_build_reference.py`, `d3_full_r.R`, `d3_full_py.py`, `d3_stageA.py`, `d3_evaluate.py`, `run_d3.sh`, `run_d3_py_post20.sh` |
| `doublet_truth/` | scDblFinder vs demuxlet ground truth (Kang batch 2) | `dbl_truth_r.R`, `dbl_truth_py.py`, `dbl_truth_eval.py` |
| `kang2018_deseq2/` | Kang 2018 pseudobulk DE: scTidy vs R DESeq2 / edgeR and the published table | `01_build_pseudobulk.py` ... `07_results_json.py` |
| `scaling/` | 10k-200k cells from the 10x 1.3M mouse brain matrix | `build_subsets.py`, `run_one.py`, `scaling_r.R`, `scaling_py.py`, `evaluate.py`, `seed_baseline_n200000.py`, `run_sizes.sh`, `run_post21.sh`, `post_v050.py` (0.5.0 rerun post-processing, incl. the `sctidy`-workflow Leiden timing) |
| `invariance/` | Bitwise reproducibility of the D1 scTidy route under seven run conditions | `run_route.py`, `run_all.sh` |

## What each study checks

### D1 PBMC3k and D2 ifnb (free runs, 5 R seeds and 5 scTidy seeds)

The R side runs the user's R workflow scripts without changes (`run_seurat_integration()`:
scDblFinder, LogNormalize, vst, ScaleData, RunPCA, plus HarmonyIntegration for D2; `run_seurat_clustering()`:
FindNeighbors with Annoy, Louvain at resolutions 0.1-0.9). It then runs FindAllMarkers at resolution 0.5. The
scTidy side runs the same steps with scTidy, one seed per call, under `set_workflow('seurat_default')` (Annoy
neighbours and Louvain, as the R default); since 0.5.0 it also clusters an exact-kNN graph
(`build_neighbors(nn_method='rann')`, columns `rann_res_*` in `cells.csv`) for comparison with `R_rann`.

- **R reference set** (15 labelings): the user workflow `R_main` (irlba PCA, Annoy kNN), the exact-kNN variant
  `R_rann` (`nn.method = 'rann'`) and the exact-PCA variant `R_exactpca` (`RunPCA(approx = FALSE)`), each with
  seeds 1-5. Cell sets differ after each run's own scDblFinder, so every pairwise comparison uses the
  intersection of the two runs' cells.
- **Criterion A** (deterministic stages, `*_stageA.py` on each R run's own cells): input sets are exact;
  LogNormalize is bitwise; vst within rtol 1e-9 with the same HVG set; ScaleData within atol 1e-10. In D1,
  `pct_mt` is reported only.
- **Criterion B** (primary resolution 0.5): the median ARI(Py_i, R_main_j) over the 25 pairs must be at least the
  minimum pairwise ARI within the R reference set (105 pairs). If that minimum is >= 0.99, the floor is 0.90
  instead. All resolutions are reported.
- **Criterion C**: the FindAllMarkers port on R's resolution-0.5 labels gives identical marker rows, with a maximum
  relative difference of `p_val` and `avg_log2FC` <= 1e-12 (per R seed; computed in `*_stageA.py`).
- Report only: NMI, Py vs all 15 R labelings, doublet-call agreement, PCA subspace, kNN overlap, free-run marker
  overlap and resources. D2 also reports ARI against the published Kang cell types.
- D2 has two scTidy versions. v1 (`d2_full_py.py`, `d2_stageA.py`) is the first run, which did not meet
  criterion B. v2 (`d2_full_py_v2.py`, `d2_stageA_v2.py`) uses the Seurat LogNormalize port and the Seurat
  per-sample feature consensus (`select_highly_variable(batch_combine='seurat')`), which were introduced after the
  v1 Stage A diagnosis; since 0.5.0 both follow `set_workflow('seurat_default')` (Seurat route) and Harmony runs
  with `backend='harmony_r'`. Both R sides use the same v1 R runs. `d2_diag_hvg_ties.R` and
  `d2_diag_ties.R` are the tie diagnostics behind that diagnosis.

### D3 Visium (SCTransform, clustering, RCTD)

- **Criterion A**: each `stageA_s*/stageA.json` has `criterion_A_passed` (input sets and the SCT row of
  `docs/VALIDATION.md`).
- **Criterion B**: as for D1/D2, on spots. All spots are kept by both routes, so every pair uses the same
  spot set.
- **Criterion D** (RCTD, `mode = 'doublet'`, the `run_rctd.R` default): the compared weights are the doublet-mode
  weights mapped onto all cell-type columns. For a pair of runs, the statistic is the median over common fitted
  spots of the per-spot Pearson correlation across cell types. The R reference is the 5 R seeds. The criterion
  passes if the median over the 25 (Py_i, R_j) pairs is at least the minimum over the 10 R pairs. If all R runs
  give identical doublet weights, the port tolerance is used instead: max abs weight difference <= 8e-4 over
  all pairs.
- The RCTD reference is built once by `d3_build_reference.py` from GSE115746, and both routes read it.
  `run_d3_py_post20.sh` re-runs the scTidy side after the RCTD fix of batch 20, and the evaluation uses
  those runs.

### Doublet ground truth

The input is Kang batch 2 with demuxlet doublets and ambiguous droplets kept as input cells. Truth is demuxlet
`doublet` = 1 and `singlet` = 0, with `ambs` excluded from the accuracy metrics. Each library is run with
seeds 1-5. The pre-specified criterion, per library: the median AUROC and the median AUPRC of the scTidy port
lie within 0.01 of R scDblFinder's medians. Demuxlet sees only inter-donor doublets, so recall is bounded for
both tools.

### Kang 2018 pseudobulk DE

The steps are:

1. `01`: one pseudobulk table (published cell type x donor x stim). The primary input is `singlet`; `all`
   (every labelled droplet) is a secondary, forensic input.
2. `02`: reads the published Supplementary Table 1 with `readxl`.
3. `03`: runs R DESeq2 and edgeR configurations, including like-for-like settings.
4. `04`: runs scTidy `run_pseudobulk_de` with `method='pydeseq2'` (since batch 19 a deprecated alias of the
   native DESeq2 1.54.0 port) and `method='edger_qlf'`, with the `~stim` and `~ind + stim` designs.
5. `05`: computes the metrics.
6. `06`/`07`: assemble `results.json`.

Two criteria were pre-registered:

- **C1**: like-for-like DE-set Jaccard >= 0.95 in every cell type, and log2FC Pearson >= 0.999.
- **C2**: the union recall of the 3,055 published genes is within 2 percentage points of the R-route recall.

The native DESeq2 port numbers (batch 19, route `S_stim` against R DESeq2 1.54.0 like-for-like `L_stim`)
come from two further scripts:

- `kang_sctidy.py <data_dir> <out_dir>`: the `04` call for route `S_stim` (`design_mode='independent'`,
  `method='pydeseq2'`, `min_count=1`, `min_samples=1`, `alpha=0.1`) with a spy on the DESeq2 Wald core that
  records per cell type dispersion trend and prior, L-BFGS-B rows, Cook refits, size factors and the HBA1/HBA2
  rows. Writes `<out_dir>/sctidy/S_stim.tsv.gz` (the directory must exist), `py_disp_stim.tsv.gz`,
  `hba_rows.tsv` and `py_info_stim.json`.
- `metrics_lfl.R <S_stim.tsv.gz> <R_L_stim.tsv.gz> <out.tsv>`: like-for-like metrics per cell type and overall
  (DE-set Jaccard with the `05` selection rule, log2FC Pearson, max/median |delta log2FC| and |delta log10 p|,
  baseMean relative difference).

### Scaling

The 0.6.1 results (per size and route, per stage, seed baselines and Leiden timing) are in
[docs/benchmark_results/v0.6.1/scaling](../../docs/benchmark_results/v0.6.1/scaling) and shown in
[docs/BENCHMARKS.md](../../docs/BENCHMARKS.md#speed-and-memory).
`build_subsets.py` builds nested random subsets (10k, 25k, 50k, 100k, 200k cells; `default_rng(20261129)`)
as 10x MTX directories. `run_one.py` runs one route and records external wall time and maximum RSS. Each route
(`scaling_r.R`, `scaling_py.py`) runs the D1 workflow. `evaluate.py` reports:

- resources and log-log slopes;
- input and doublet-removal agreement, HVG overlap, ARI per resolution and marker overlap;
- seed baselines (R1 vs R2, Py1 vs Py2) at 10k, plus 100k/200k from `run_post21.sh` and
  `seed_baseline_n200000.py`.

There are no pass/fail thresholds. `run_post21.sh` is the rerun after the scDblFinder fixes of batch 21.

### Invariance

`run_route.py` runs the D1 scTidy route plus UMAP under one condition and writes the sha256 of every output.
`run_all.sh` runs 9 runs under 7 conditions:

- 3 in-process repeats;
- 1, 8 and 24 threads;
- `PYTHONHASHSEED` 0 vs 12345;
- cold vs warm numba cache;
- fastmath `np.sum` and the CellRank velocity kernel compiled first.

The outputs must be sha256-identical across all runs.

## How to run

All paths are absolute and passed as arguments. Every entry point prints its usage with `--help`. Without the
right number of arguments it exits with status 2 before doing anything else.

- Python: the scTidy environment, run as `python -I -B <script> ...`. `-I` drops `PYTHONPATH`, so `sctidy` is
  imported from the checkout that contains this directory. `invariance/run_all.sh` uses `-B` only, as in the
  original runs.
- R: `Rscript --vanilla <script> ...` from the reference environment below.
- `R_SCRIPTS_DIR`: the directory with the user's R workflow scripts that the R sides source unchanged
  (`run_seurat_integration.R`, `run_seurat_clustering.R`, `run_rctd.R`; the same directory as
  `SCTIDY_R_SCRIPTS_DIR` in `docs/VALIDATION.md`). These scripts are not distributed with scTidy.
- Threads: the original runs used `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1` (plus
  `RCPP_PARALLEL_NUM_THREADS=1` for R and `MPLBACKEND=Agg`). The `run_*.sh` drivers set these themselves.
  The per-seed D1/D2/D3/scaling scripts refuse to write into an existing output directory.

Examples:

```
# D1, one seed of each side (the R seed-1 run is the input check for the Python side)
Rscript --vanilla d1_pbmc3k/d1_full_r.R DATA_DIR WORK/d1_full/r_s1 1 R_SCRIPTS_DIR
python -I -B d1_pbmc3k/d1_full_py.py DATA_DIR WORK/d1_full/py_s1 1 WORK/d1_full/r_s1
# then the remaining seeds, Stage A and evaluation
d1_pbmc3k/run_d1.sh PYTHON RSCRIPT R_SCRIPTS_DIR DATA_DIR WORK

# D2: R seeds 1-5 with d2_full_r.R, scTidy v1 with d2_full_py.py / d2_stageA.py, then v2:
d2_ifnb/run_d2_v2.sh PYTHON DATA_DIR WORK

# D3
python -I -B d3_visium/d3_build_reference.py WORK/d3_full/reference ALLEN_DIR VIS_DIR
d3_visium/run_d3.sh PYTHON RSCRIPT R_SCRIPTS_DIR VIS_DIR WORK "1 2 3 4 5"
python -I -B d3_visium/d3_stageA.py WORK/d3_full/r_s1 WORK/d3_full/py_s1 WORK/d3_full/stageA_s1   # per seed
d3_visium/run_d3_py_post20.sh PYTHON VIS_DIR WORK

# Doublet ground truth (per library ctrl / stim)
Rscript --vanilla doublet_truth/dbl_truth_r.R IFNB_DIR TRUTH_DIR ctrl
python -I -B doublet_truth/dbl_truth_py.py IFNB_DIR TRUTH_DIR ctrl
python -I -B doublet_truth/dbl_truth_eval.py TRUTH_DIR

# Kang 2018 (REPRO = working directory with data/, out/r, out/sctidy)
python -I -B kang2018_deseq2/01_build_pseudobulk.py IFNB_DIR REPRO/data singlet
Rscript --vanilla kang2018_deseq2/02_read_published.R SUPP_XLSX REPRO/data/published/published_DE_long.tsv
Rscript --vanilla kang2018_deseq2/03_r_deseq2.R REPRO/data REPRO/out/r
python -I -B kang2018_deseq2/04_sctidy.py REPRO/data REPRO/out/sctidy
Rscript --vanilla kang2018_deseq2/05_metrics.R REPRO BEST_R_CONFIG
python -I -B kang2018_deseq2/06_assemble.py REPRO
python -I -B kang2018_deseq2/07_results_json.py REPRO SUPP_XLSX IFNB_DIR

# Scaling
python -I -B scaling/build_subsets.py NEURONS_H5 SCALING_DIR/subsets
scaling/run_sizes.sh PYTHON RSCRIPT R_SCRIPTS_DIR SCALING_DIR 10000 25000 50000 100000 200000
python -I -B scaling/evaluate.py SCALING_DIR

# Invariance
invariance/run_all.sh PYTHON PBMC3K_DATA_DIR WORK
```

`05_metrics.R` reads `REPRO/data/published/published_DE_long.tsv`. `BEST_R_CONFIG` is the forensic R
configuration closest to the published table; it was `F_stim_bpT` in the recorded run. For the all-droplet input,
use `01 ... all`, a separate `REPRO`-style data directory, and the optional `out_subdir` argument of `05`.

## Expected runtime and memory (order of magnitude, single-threaded, from the recorded runs)

D1, D2 and Scaling: scTidy 0.6.1 against the November 2026 R runs, package imports excluded (medians of five seeds for D1 and D2).

| Study | Per run | Peak RSS |
| --- | --- | --- |
| D1 PBMC3k | Py ~18 s, R ~50 s | Py ~0.8 GiB, R ~1.8 GiB |
| D2 ifnb | Py ~4 min, R ~6 min | Py ~2.0 GiB, R ~5.1 GiB |
| D3 Visium | ~65 min per route, dominated by RCTD (Py `--full-diag` adds ~40 min) | Py ~9 GiB, R ~22 GB |
| Doublet truth | ~1.5-2 min per library and seed (both routes) | not recorded |
| Kang 2018 | pseudobulk 8 s; R 8 configurations ~8 min; scTidy 4 routes ~3-10 min | ~0.5-1.3 GB |
| Scaling | 200k cells: Py ~42 min, R ~72 min | Py ~29 GiB, R ~41 GiB at 200k |
| Invariance | ~D1 Py per run (9 runs, two phases in parallel) | ~D1 Py |

## Reference environments

R reference environment: R 4.6.2 (2026-10-29), Bioconductor 3.24 (BiocVersion 3.24.0). Package versions, as
reported by `packageVersion()` in that environment:

| Package | Version | Package | Version | Package | Version |
| --- | --- | --- | --- | --- | --- |
| Seurat | 6.0.1 | SeuratObject | 5.4.0 | Matrix | 1.7.6 |
| scDblFinder | 1.28.0 | scater | 1.42.0 | scuttle | 1.24.0 |
| SingleCellExperiment | 1.36.0 | BiocSingular | 1.30.0 | BiocNeighbors | 2.8.0 |
| BiocParallel | 1.48.0 | harmony | 2.1.0 | presto | 1.1.0 |
| RcppAnnoy | 0.0.23 | RANN | 2.6.3 | irlba | 2.4.1 |
| uwot | 0.2.5 | igraph | 2.3.4 | xgboost | 3.4.2.1 |
| sctransform | 0.4.3 | glmGamPoi | 1.26.0 | spacexr | 2.2.1 |
| quadprog | 1.5.8 | rhdf5 | 2.58.0 | future | 1.82.0 |
| future.apply | 1.21.0 | RhpcBLASctl | 0.23.42 | DESeq2 | 1.54.0 |
| edgeR | 5.0.0 | limma | 4.0.0 | qvalue | 2.46.0 |
| readxl | 1.6.0 | jsonlite | 2.0.0 | data.table | 1.18.6.1 |

The scripts and the sourced workflow scripts load Seurat, Matrix, scDblFinder, scater, SingleCellExperiment,
BiocSingular, rhdf5, spacexr, future/future.apply, RhpcBLASctl, DESeq2, edgeR, qvalue, readxl, jsonlite and
data.table. The others are used through them, for example harmony by `HarmonyIntegration`, glmGamPoi by
`SCTransform` and presto by `FindAllMarkers`. Each R run writes its own `sessionInfo()` (`r_session.txt` or
equivalent).

Python (scTidy environment of the recorded runs): Python 3.12.16, scanpy 1.11.3, anndata 0.12.0, numpy 2.2.6,
scipy 1.15.2, scikit-learn 1.7.1, pandas 2.3.1. Each scTidy run records its package versions and the sha256 of
the `sctidy` modules it uses in `py_session.json`. Results depend on the scTidy version: outputs of a later
checkout can differ where a module has changed since the recorded run.
