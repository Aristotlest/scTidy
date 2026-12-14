# Validation against reference implementations

[Measured agreement with the original implementations](REFERENCE_RESULTS.md)
includes eight reproducible fixture checks and a separate release 0.5.0
summary with links to each comparison and its thresholds.

scTidy is pure Python at run time. R packages and the original Python tools
are used only as test references ("oracles"). This page lists, per module, the
reference implementation and version, the test file that performs the
comparison, and the tolerance. Module-specific pages give the details and the
known differences.

Tolerances are those used by the tests. "exact" means identical values or
labels (bitwise or integer equality, as stated in the test). Versions are the
ones recorded in the tests, fixtures or module documentation; a test run with
other versions may differ.

Version baseline: every live R oracle runs on one reference environment, the
Rscript configured as `SCTIDY_RSCRIPT` (R 4.6.2, Seurat 6.0.1, Bioconductor
3.24; versions locked in the environment's lock record). Each R package is
matched by the one version installed there; there is no fallback to another
R installation, so R oracles skip when `SCTIDY_RSCRIPT` is unset or missing.
Where a row below names a package version of the former R 4.4.3 / Seurat 5.4.0
/ Bioconductor 3.20 environment, that is the version the port or frozen
reference was first validated against; a live run uses the version installed
in the reference environment.

## Running the reference comparisons

Most reference comparisons need software that is not a scTidy dependency (R,
Bioconductor packages, or pinned fixtures). They are skipped when the resource
is missing. The resources are located through environment variables, then
`tests/local_paths.toml` (machine-local, not distributed); see
`tests/_paths.py`.

| Variable | Purpose |
| --- | --- |
| `SCTIDY_RSCRIPT` | Rscript of the R reference environment (R 4.6.2, Seurat 6.0.1, Bioconductor 3.24), the single baseline for every R oracle; each R package is matched by the one version installed there. No fallback: when unset or missing, R oracles skip |
| `SCTIDY_R_LIBS` | R library of the reference Rscript, passed as `R_LIBS_USER` (also the source of `org.*.eg.db`); defaults to `<prefix>/lib/R/library` of that Rscript |
| `SCTIDY_R_SCRIPTS_DIR` | Original R scripts that oracles source unchanged |
| `SCTIDY_VALIDATION_DIR` | Pinned validation artefacts (synthetic inputs only) |
| `SCTIDY_LIMMA_REFERENCE_ROOT` | pylimma 0.3.0 source tree for the vendored-limma identity checks |
| `SCTIDY_NICHENET_SOURCE_DIR` | NicheNet v2 `.rds` files (Zenodo record 7074291) |
| `HARMONY_EVIDENCE_DIR` | Pinned harmonypy 0.0.10 source archive; without it the Harmony oracle falls back to an installed harmonypy 0.0.10 whose `harmony.py` matches the pinned wheel RECORD hash |
| `SCTIDY_RUN_R_ORACLES=1` | Run all opt-in oracles whose resources are present |
| `SCTIDY_SKIP_R_ORACLES=1` | Skip every R oracle (takes precedence; used in CI) |
| `SCTIDY_RUN_NETWORK_TESTS=1` | Run tests marked `network` (live KEGG REST; the KEGG R oracle also lets clusterProfiler download its category table from the YuLab server). No KEGG data are committed |
| `SCTIDY_ORACLE_REPORT=<file>` | Append one JSON line per `_oracle.compare` call (observed maximum absolute and relative deviation, tolerance, R package versions); summarise with `python scripts/oracle_report.py <file> [--format md]` |
| `SCTIDY_ORACLE_CACHE=<dir>` | Reuse `_oracle.run_r` results across runs (off by default; CI and acceptance runs always call R) |

"Opt-in" below means the test runs only when the corresponding variable is
set. "Frozen" means the test compares against a stored reference output
rather than calling R.

End-to-end comparisons of whole workflows with the R workflow on public data (PBMC3k, ifnb, Visium, doublet ground truth, Kang 2018 pseudobulk DE, scaling, invariance) are scripts in `benchmarks/e2e/` (not tests; see its `README.md` and `DATASETS.md`).

## Writing a reference comparison

New R oracles use the shared harness `tests/_oracle.py` (test-only):

```python
from tests import _oracle

res = _oracle.run_r('''
y <- DGEList(sctidy_in("counts")); y <- normLibSizes(y)
sctidy_out("nf", y$samples$norm.factors)''',
    inputs={'counts': counts}, packages={'edgeR': '5.0.0'}, workdir=tmp_path)
_oracle.compare('norm_factors', got, res.outputs['nf'], rtol=1e-12)
```

- `run_r` runs the code (or a sourced `.R` file) with `SCTIDY_RSCRIPT --vanilla`
  in `workdir`, with `R_LIBS_USER` from `SCTIDY_R_LIBS`, `R_LIBS` unset,
  `LC_ALL=C` and one BLAS/OpenMP thread; a non-zero exit fails the test with the
  end of stderr. `packages` fails the test (it does not skip) when an installed
  version differs; `res.versions` (R, requested and attached packages) and
  `res.session_info` are always returned.
- Transport is exact: inputs (data frames, series, arrays, sparse matrices,
  scalars and dicts) reach R as `%.17g` TSV, MatrixMarket or typed JSON and are
  read with `sctidy_in(name)`; `sctidy_out(name, obj)` returns vectors,
  matrices, data frames and lists with doubles as hex floats, so Python
  receives R's doubles bitwise (`NA` -> `nan`; integer, logical, character and
  factor types are kept). `_oracle.unbox` gives the plain Python values that
  `jsonlite::toJSON(auto_unbox = TRUE)` produced in older oracles.
- `compare(label, actual, expected, rtol=, atol=, exact=)` asserts like
  `np.testing.assert_allclose` (NaN positions must match). With
  `SCTIDY_ORACLE_REPORT` set it records the observed deviation, so reports
  state observed as well as tolerated differences.
- Modules that import `_oracle`, reference `RSCRIPT`/`Rscript` or call
  `_paths.r_script(...)` receive the `r_oracle` marker automatically.

## Reference table

### Bulk and enrichment

| Module | Reference (version) | Test | Tolerance |
| --- | --- | --- | --- |
| `bulk_limma` | limma 4.0.0, edgeR 5.0.0 via `run_bulk_limma.R` (R 4.6.2) | `tests/stats/test_bulk_limma_r_oracle.py` | rtol 1e-10 (statistics); contrast matrix rtol 1e-7 |
| Expression filter (`filterByExpr`) | edgeR 5.0.0 (R 4.6.2; same live R run as `bulk_limma`) | `tests/stats/test_bulk_limma_r_oracle.py` | exact |
| Vendored limma | pylimma 0.3.0 | `tests/stats/test_vendor_limma.py` | exact (opt-in, `SCTIDY_LIMMA_REFERENCE_ROOT`) |
| TMM / TMMwsp | edgeR 5.0.0 `calcNormFactors(method = "TMM" / "TMMwsp")` (R 4.6.2): automatic and explicit `refColumn`, paired singletons, zero upper quartiles (square-root reference rule), non-default trimming, `doWeighting = FALSE`, `Acutoff` | `tests/stats/test_tmm_r_oracle.py` (structural checks without R: `tests/_r/test_gam_tmm_extensions.py`) | rtol 1e-10, atol 1e-12 (observed max relative 2.2e-16); automatic reference choice exact |
| Pseudobulk DE (`run_pseudobulk_de`, `run_pseudobulk_design_de`, `method='deseq2'`, native port `sctidy._vendor.deseq2`): poscounts size factors | DESeq2 1.54.0 `estimateSizeFactors(type = "poscounts")` (R 4.6.2) | `tests/stats/test_deseq2_poscounts_size_factors.py` | rtol 1e-14 (size factors) |
| Pseudobulk DE (`method='deseq2'`): dispersion trend and prior | DESeq2 1.54.0 `estimateDispersionsFit(fitType = "parametric")`, `dispersionFunction<-` and `estimateDispersionsPriorVar` (R 4.6.2), including the KL-simulation prior for residual df <= 3 (R RNG bitwise); on a parametric failure DESeq2's automatic `fitType = "local"` substitution (`localDispersionFit`: locfit 1.5-9.12 `locfit(logDisps ~ logMeans, weights = means)` with all defaults and `predict()`, ported in `_vendor/deseq2/_locfit.py`), also through a Cook refit | `tests/stats/test_deseq2_dispersion_trend.py`, `tests/stats/test_deseq2_locfit.py` | rtol 1e-10 on DESeq2's own gene-wise estimates (observed bitwise or <= 2e-16 relative; the last bits are CPU-dependent); local trend: dispFit, dispMAP, dispersions and Wald statistics rtol 1e-10. locfit itself (16 synthetic cases: sorted/unsorted, ties, n = 1-7, wide/narrow range, clustered, 3,000-gene DESeq2-like; R's `newsplit: out of vertex space` error cases reproduced): tree vertices, vertex values/derivatives, bandwidths, cell structure, parametric component and predictions inside and 30% outside the data range bitwise (`exact`, no tolerance); Python and numba kernels identical. Not ported: locfit `comp_vari`/`ressumm` (no effect on the fit) |
| Pseudobulk DE (`method='deseq2'`): full Wald route, native DESeq2 1.54.0 port (no PyDESeq2) | DESeq2 1.54.0 `DESeq(test = "Wald", fitType = "parametric", sfType = "poscounts", betaPrior = FALSE, minReplicatesForReplace = 7, useT = FALSE, minmu = 0.5)` + `results(contrast = <numeric>, alpha, independentFiltering = TRUE)` (R 4.6.2): ten synthetic scenarios (two groups m = 4/6/14, cell means, paired, additive, design formula with the two-group Cook heuristic; L-BFGS-B rows, Cook replacement and refit, MAP outliers, zero contrast group), `fitDisp`/`fitDispGrid`/`fitBeta`, `parametricDispersionFit` (40-4,000 genes); route tests for independent, paired, covariate and `run_pseudobulk_design_de` designs | `tests/stats/test_deseq2_native.py`, `tests/stats/test_differential_expression.py`, `tests/stats/test_paired_differential_expression.py`, `tests/stats/test_pseudobulk_design.py` | rtol 1e-10 on every per-gene quantity, Cook's distances, filter threshold and results column, identical padj < alpha genes (observed bitwise on the oracle machine; the parametric-trend failure case of `test_pseudobulk_design.py` is compared with R's automatic `fitType = "local"`). Kang 2018 pseudobulk (8 cell types, singlet and all-droplet): Jaccard 1, LFC Pearson 1, max abs dLFC <= 6.3e-15 vs R (validation run, not a test) |
| GSVA | GSVA 3.0.0, limma 4.0.0 (incl. constant-row filtering) | `tests/stats/test_gsva_r_oracle.py`, `tests/stats/test_gsva_groups_r_oracle.py` | atol 1e-12 / rtol 1e-10 |
| Pseudobulk DE (`method='edger_qlf'`) and the Milo `solver='edger'` internals | edgeR 5.0.0, limma 4.0.0 (R 4.6.2): `filterByExpr` -> `normLibSizes` (TMM) -> `glmQLFit(legacy = FALSE)` -> `glmQLFTest` (incl. TREAT); `estimateDisp` -> `glmQLFit(legacy = TRUE)` -> `glmQLFTest` and its helpers | `tests/stats/test_edger_ql_port.py`, `tests/stats/test_edger_estimate_disp.py` | filter mask exact; every pipeline quantity within 1e-6 x abs(R) + 1e-7 absolute (P-values and FDR relative only); helpers rtol 1e-6 or abs 1e-12 |
| Milo DA (`run_milo_da(..., solver='edger')`) | miloR 2.10.0 `testNhoods` defaults, edgeR 5.0.0 (R 4.6.2) | `tests/stats/test_milo_edger_oracle.py` | logFC, logCPM, F, PValue, FDR, SpatialFDR rtol 1e-6 (relative only) |
| Preranked GSEA | fgsea 1.40.0 (R 4.6.2) | `tests/stats/test_fgsea_gsea_oracle.py` | rtol 1e-10 (frozen) |
| clusterProfiler `GSEA` | clusterProfiler 4.22.0 / enrichit 0.2.7 / qvalue 2.46.0 (R 4.6.2) | `tests/stats/test_cp_gsea_r_oracle.py` | rtol 1e-10; strings and warnings exact |
| qvalue, smooth.spline | qvalue 2.46.0 (R 4.6.2) | `tests/_r/test_qvalue_r_oracle.py` | rtol 1e-10 (frozen) |
| Over-representation | clusterProfiler 4.22.0 (enrichit 0.2.7), GOSemSim 2.40.0, OrgDb 3.24.6, GO.db 3.24.0 | `tests/stats/test_overrepresentation_oracle.py` (GO, frozen); KEGG: `tests/stats/test_kegg_online_oracle.py` (opt-in, live R and live KEGG) | rtol 1e-10 (strings, order and Wang similarities exact) |
| Regulon GO/KEGG annotation | clusterProfiler 4.22.0 (enrichit 0.2.7), OrgDb 3.24.6, GO.db 3.24.0 | `tests/regulon/test_regulon_clusterprofiler_oracle.py` (GO, frozen); KEGG: `tests/stats/test_kegg_online_oracle.py` (opt-in, live) | rtol 1e-10, atol 0; strings, warnings and full tables exact |

### Single-cell preprocessing, clustering and markers

| Module | Reference (version) | Test | Tolerance |
| --- | --- | --- | --- |
| `FindAllMarkers` port | Seurat 6.0.1, presto 1.1.0 (R 4.6.2) | `tests/annotation/test_sc_find_all_markers_oracle.py`, `tests/pp/test_seurat_lognorm_hvg_consensus.py` (p-values below 1e-308) | rtol 1e-12 |
| `FindAllMarkers(test.use = "t" / "LR")` and `FindConservedMarkers` (`meta.method = metap::minimump`) | Seurat 6.0.1, lmtest 0.9.40, metap 1.14 (R 4.6.2) | `tests/annotation/test_seurat_marker_tests_r_oracle.py` | genes, cluster labels, row order and rounded detection rates exact; p values, adjusted p values, minimump and fold changes rtol 1e-10 |
| `scoreMarkers` port | scran 1.42.0, scuttle 1.24.0 (R 4.6.2; fixture regenerated 2026-11-30, values identical to the scran 1.34.0 fixture) | `tests/annotation/test_score_markers_oracle.py` | rtol 1e-12 |
| HVG (`vst`) | Seurat 6.0.1 | `tests/pp/test_seurat_vst_oracle.py` | rtol 1e-9 |
| `LogNormalize` (`normalize_log1p(route='seurat')`) | Seurat 6.0.1 | `tests/pp/test_seurat_lognorm_hvg_consensus.py` | bitwise |
| HVG split-layer consensus (`select_highly_variable(batch_combine='seurat')`) | Seurat 6.0.1, SeuratObject 5.4.0 | `tests/pp/test_seurat_lognorm_hvg_consensus.py` | consensus set exact; order: at least 180 of the 200 positions as in Seurat (features with exactly tied variance are ordered by last-bit rounding) |
| `ScaleData` | Seurat 6.0.1 | `tests/pp/test_scale_data_seurat.py` | atol 1e-10 |
| Cell-cycle scoring | Seurat 6.0.1 | `tests/pp/test_sc_cell_cycle_oracle.py` | atol 1e-12 |
| SNN graph and clustering | Seurat 6.0.1, RANN 2.6.3 (R 4.6.2; fixture regenerated 2026-11-30, values identical to the Seurat 5.4.0 fixture) | `tests/clustering/test_sc_snn_clustering_oracle.py` | exact |
| Anchor label transfer (`FindTransferAnchors`/`TransferData`; pcaproject, rpca, cca) | Seurat 6.0.1, RANN 2.6.3, RcppAnnoy 0.0.23 (R 4.6.2; ported from 5.4.0, re-validated) | `tests/annotation/test_sc_anchor_transfer.py`, `tests/annotation/test_sc_anchor_transfer_filter.py`, `tests/annotation/test_sc_anchor_transfer_rpca_cca.py` | atol 2e-10 (embeddings, PCA loadings, weights, prediction scores), 1e-9 (CCA loadings), 1e-12 (anchor scores); anchors and labels exact; against R with default Annoy neighbours: weights within 1e-6, label agreement >= 0.95 |
| Scanpy ingest label transfer (`run_scanpy_label_transfer`) | scanpy 1.11.3 `tl.ingest` unpatched on pynndescent 0.5.13 (fixture `tests/fixtures/scanpy_ingest/make_fixture.py`) | `tests/annotation/test_sc_ingest_transfer.py` | projected PCA bitwise; pynndescent 0.7 returns the 0.5.13 neighbours for at least 95% of query cells, and these cells get bitwise-equal labels and UMAP positions; bitwise equal to a direct `sc.tl.ingest` call in the same environment |
| SingleR (`run_singler`, `de.method = "classic"`) | SingleR 2.16.0 (R 4.6.2) | `tests/annotation/test_singler_r_oracle.py` | markers per label pair (set and order), labels, pruned labels and cluster names exact; dense scores and `delta.next` bitwise; sparse input atol 1e-13 |
| UMAP | Seurat 6.0.1 (R 4.6.2) | `tests/pp/test_seurat_umap.py` | structural metrics only |
| QC report | `run_qc_report.R` (R 4.6.2; Seurat 6.0.1, ggplot2 4.0.4, scuttle 1.24.0) | `tests/qc/test_seurat_qc_report_r_oracle.py` | rtol 1e-10 |
| `split_by_ident` | original R script (R 4.6.2; Seurat 6.0.1, SeuratObject 5.4.0) | `tests/qc/test_split_by_ident_r_oracle.py` | rtol 1e-14 |
| `hclust` port | R 4.6.2 `stats::hclust` | `tests/_r/test_r_hclust_oracle.py` | 1e-14 |
| Plots (UMAP, dot plot, violin, spatial, composition, ...) | ggplot2 4.0.4 `ggplot_build()` of the original R scripts (R 4.6.2; Seurat 6.0.1 where loaded) | `tests/stats/test_cell_type_percentage_r_oracle.py`, `tests/clustering/test_clustree_overlay_r_oracle.py`, `tests/plotting/test_expression_violin_r_oracle.py`, `tests/test_gsea_gene_trends_r_oracle.py`, `tests/trajectory/test_pseudotime_composition_r_oracle.py`, `tests/regulon/test_pyscenic_plots_r_oracle.py`, `tests/spatial/test_seurat_spatial_r_oracle.py`, `tests/plotting/test_seurat_umap_dotplot_r_oracle.py` | rtol 1e-10; GAM trend curves and y ranges within 1e-5 of the R curve range |
| Script helpers (cluster annotation, gene-ID conversion, marker post-filter, trajectory input sampling) | original R scripts (R 4.6.2; Seurat 6.0.1, OrgDb 3.24.6) | `tests/annotation/test_annotation_r_oracle.py`, `tests/core/test_gene_id_r_oracle.py`, `tests/annotation/test_marker_post_filter_r_oracle.py`, `tests/trajectory/test_trajectory_input_r_oracle.py` | labels, IDs, tables and cell/gene selections exact; marker post-filter scores rtol 1e-13 |
| Seurat 6 sample-level functions | Seurat 6.0.1, destiny 3.28.0, glmGamPoi 1.26.0, ComplexHeatmap 2.30.0 | `tests/test_seurat6_batch1_r_oracle.py`, `tests/test_seurat6_batch2_r_oracle.py` | rtol 1e-12 / 1e-10; trajectory p-values rtol 1e-4 (glmGamPoi `nlminb` stopping tolerance); leverage scores rtol 1e-5 |
| NicheNet prior `.rds` reader (data only; S4 objects such as Seurat are rejected) | R 4.6.2 `readRDS` | `tests/io/test_nichenet_prior_rds_oracle.py` | exact |

### Scoring, ambient RNA, doublets and integration

| Module | Reference (version) | Test | Tolerance |
| --- | --- | --- | --- |
| UCell | UCell 2.18.0 | `tests/pp/test_ucell_r_oracle.py` | 1e-12 (correlation tables 1e-9) |
| Vendored pyUCell | pyUCell 0.8.0 | `tests/pp/test_ucell_vendored.py` | rtol 1e-6, atol 1e-7 against pyUCell 0.8.0 (float32 upstream); rtol 1e-14 against a dense mirror of the UCell 2.15 rank rules |
| Raw-droplet calling (`call_droplet_cells`, multinomial emptyDrops subset) | DropletUtils 1.34.0 (`alpha=Inf`), edgeR 5.0.0 (R 4.6.2; ported from 1.26.0 / 4.4.2 sources) | `tests/qc/test_sc_cell_calling_r_oracle.py` | Good-Turing, ambient profile, LogProb, BH/retain rtol 1e-12; Monte Carlo p-values within 5 SE of the difference + 2/(niters+1); calls at FDR 0.001 identical on strong/null groups |
| Ambient RNA (clean-room SoupX) | SoupX 1.6.2 (R library configured as `SCTIDY_SOUPX_RLIB`) | `tests/qc/test_ambient_rna_soupx_r_oracle.py` | profile 1e-12, rho 1e-6, subtraction 1e-3, automatic rho within 0.02 (opt-in) |
| Ambient RNA (vendored DecontX, `method='decontx'`) | decontX-python 0.3.0 golden simulation result (upstream `tests/golden/`); R decontX 1.10.0 comparison on hgmm 10k reported by upstream, not repeated | `tests/qc/test_decontx_vendor.py` | per-cell contamination max 2e-3, mean 2e-4 (upstream tolerance; observed 4e-16); simulated truth: r > 0.95, mean within 0.03 (cluster-derived and raw-droplet background); overestimates when clusters differ little (docs/AMBIENT_RNA.md) |
| scDblFinder stages | scDblFinder 1.28.0 | `tests/qc/test_scdblfinder_stage_oracle.py` | 1e-9 (CXDS), 1e-12 (threshold cost) |
| scDblFinder pipeline stages (R intermediates injected) | scDblFinder 1.28.0 | `tests/qc/test_scdblfinder_pipeline_oracle.py` | identical features and exclusion sets; 1e-12 (logNormCounts), 1e-10 (kNN features), PCA corr >= .999 |
| scDblFinder cluster sampling + createDoublets | scDblFinder 1.28.0 | `tests/qc/test_scdblfinder_cluster_oracle.py` | 1e-12 (createDoublets means and counts) |
| scDblFinder `.optimThreshold` cost at the returned threshold | scDblFinder 1.28.0 cost formula with its defaults (`dbr.sd = 0.5*dbr + 0.025`, importance .25, stringency .7), hand-computed in the test; no R run (R's `optimize()` threshold is checked by `tests/qc/test_scdblfinder_donorm.py`) | `tests/qc/test_scdblfinder_stable_oracle.py` | cost abs 1e-14 at dbr 0, .05, .3; `sd_rate_fraction` exact |
| scDblFinder full pipeline (synthetic, 5+5 seeds) | scDblFinder 1.28.0 | `benchmarks/scdblfinder/r128-comparison/` | Py-R Spearman/kappa within R-R spread; AUROC within 0.02 |
| scDblFinder full pipeline (16 Xi & Li 2021 datasets with annotated doublets, 5+5 seeds) | scDblFinder 1.28.0 | `benchmarks/scdblfinder/r128-real/` | same A1-A4 criteria; 16/16 datasets pass |
| Scrublet | scrublet 0.2.3 | `tests/qc/test_scrublet_embedded.py` | exact (upstream run on the same bundled Annoy build; see [SCRUBLET.md](SCRUBLET.md)) |
| Harmony | harmonypy 0.0.10 (pinned archive via `HARMONY_EVIDENCE_DIR`, else hash-checked installed package) | `tests/integration/test_internal_harmony.py` | exact |
| Harmony R port (`backend='harmony_r'`) | R harmony 2.1.0, R 4.6.2, RcppArmadillo 15.8.0.1 (`benchmarks/harmony_r/exporter.R`, committed fixture) | `tests/integration/test_harmony_r_port.py` | k-means centres bitwise; embeddings rel. err. <1e-4 (observed ≤1.1e-5); Kang ifnb 20-NN Jaccard vs R 0.9998-1.0 |
| Fuzzy c-means | scikit-fuzzy 0.5.0 | `tests/stats/test_vendor_fcm.py` | exact |
| fastMNN / reducedMNN (`run_fastmnn`) and the KMKNN neighbour search | batchelor 1.30.0 (`BSPARAM = ExactParam()`, asserted with `trace()`), BiocNeighbors 2.8.0 `KmknnParam()` / `ExhaustiveParam()` (R 4.6.2) | `tests/integration/test_fastmnn_r_oracle.py`, `tests/_r/test_knncolle_kmknn.py` | merge order, MNN pairs (incl. order, also on tie fixtures) and skipped merges exact; corrected values, sign-aligned rotation, lost variance and batch sizes atol 1e-10; variance explained rtol 1e-12; KMKNN index (centres, sizes, offsets, order, distances) and `queryKNN`/`findKNN` indices and distances bitwise; R default `IrlbaParam` run reported, not asserted |
| Seurat CCA / RPCA integration (`run_seurat_integration`) | Seurat 6.0.1 `IntegrateLayers(CCAIntegration / RPCAIntegration)`, SeuratObject 5.4.0 (R 4.6.2; exact mode: base `svd`, `nn.method = "rann"`, asserted with `trace()`) | `tests/integration/test_seurat_integration_r_oracle.py` | anchors (cells, datasets) exact, anchor scores atol 1e-12, sample tree exact, integrated embedding atol 1e-10; feature and zero-variance screens and Seurat errors exact; R default mode (irlba/Annoy) reported, not asserted |

### Regulons, communication and spatial

| Module | Reference (version) | Test | Tolerance |
| --- | --- | --- | --- |
| GRN / cisTarget / AUCell ports | arboreto 0.1.6, pySCENIC 0.12.1, ctxcore 0.2.0 | `tests/regulon/test_regulon_native_oracle.py` | exact; AUC and NES within 1e-12 |
| Regulon analysis scripts | original R scripts (R 4.6.2; dplyr 1.2.1, jsonlite 2.0.0) | `tests/regulon/test_regulon_*_r_oracle.py` | rtol 1e-10; pseudotime p-values rtol 1e-8; paired consistency rtol 1e-7 |
| AUCell thresholds | AUCell 1.36.0, mixtools 2.0.0.1 (R 4.6.2; fixture regenerated 2026-11-30, values identical to the AUCell 1.28.0 fixture) | `tests/annotation/test_sc_aucell_thresholds_oracle.py` | rtol 1e-10 |
| Elastic net (`glmnet` backend) | glmnet 5.2 (R 4.6.2; frozen fixtures regenerated 2026-11-30 by `benchmarks/glmnet_binomial/exporter.R` and `benchmarks/regulon_elastic_net/exporter.R`, values byte-identical to the glmnet 4.1.10 / R 4.4.3 fixtures) | `tests/_r/test_glmnet_binomial_oracle.py`, `tests/regulon/test_regulon_elastic_net_glmnet_oracle.py` | lambda path rtol 1e-10; coefficients within 5e-3 of the largest coefficient per lambda, deviance ratio 1e-4, intercept 2e-2, cross-validated deviance mean 0.05 and SD 0.02 (bounded by glmnet's convergence threshold 1e-7) |
| Clean-room `glmnet` IRLS | glmnet 5.2 (R 4.6.2) | `tests/_r/test_glmnet_irls_r_oracle.py` | KKT residual ≤ 1e-7, relative ≤ 1e-5 |
| Clean-room kernel PLS | pls 2.9.0 | `tests/_r/test_kernel_pls_r_oracle.py` | relative to the largest R value: ≤ 1e-10 (fitted values, coefficients and invariants), per component ≤ 1e-8 (up to 10 components) and ≤ 1e-6 |
| CellPhoneDB | CellPhoneDB 5.0.1 | `tests/communication/test_cellphonedb_native_oracle.py` | exact |
| CellChat communication core (`infer_cellchat_communication`) | CellChat 2.2.0.9001 (commit 75253cd; port adapted from 2.2.0 / 623f48f) | `tests/communication/test_sc_cellchat_r_oracle.py` | triMean/mean group averages, prob, pathway sums, network weights rtol 1e-12, counts exact; p-values identical with R's permutations injected; NumPy-RNG p-values within 5 SE of the difference + 2/nboot, calls outside that band of 0.05 identical |
| CellChat DB import/selection (`select_cellchat_resource`, `infer_cellchat_native`) | CellChat 2.2.0.9001 (commit 75253cd; selection code identical to 623f48f) | `tests/communication/test_sc_cellchat_db_selection.py` | rtol 1e-10, atol 1e-12 (frozen R exports; external artefacts located by `SCTIDY_CELLCHAT_DB_ARTIFACTS`) |
| Niche assay (`build_niche_assay`) and R `kmeans` | Seurat 6.0.1 `BuildNicheAssay`, R 4.6.2 `stats::kmeans` (Hartigan-Wong) | `tests/spatial/test_spatial_niche_r_oracle.py` | k-means clusters, sizes, iterations, `ifault`, niche neighbour counts, scaled values and niche labels exact (with an exact RANN search and with Seurat's default Annoy search); k-means centres and sums of squares rtol 1e-10, atol 1e-10 |
| NicheNet | nichenetr 2.2.1.1, Seurat 6.0.1 (`FindMarkers` Wilcoxon via presto 1.1.0), R 4.6.2; frozen tables regenerated 2026-11-30 by `benchmarks/nichenet_frozen/exporter.R` (`versions.json`; ligand activities byte-identical to the Seurat 6.0.0 tables, prioritization within 1.5e-14) | `tests/communication/test_sc_nichenet_r_oracle.py` (live), `tests/communication/test_sc_nichenet.py` (frozen) | atol 1e-10 (live), 1e-12 (frozen; prioritization also rtol 1e-13) |
| SCTransform | sctransform 0.4.3, glmGamPoi 1.26.0 (ported from 0.4.2 / 1.18.0 sources; see `docs/SPATIAL_SCT.md`) | `tests/spatial/test_spatial_sct*.py` | stage-specific, e.g. rtol 0.03 (opt-in) |
| glmGamPoi `overdispersion_mle` / `glm_gp(~1, offset)` and R `nlminb` (exact ports) | glmGamPoi 1.26.0, matrixStats 1.5.0, R 4.6.2 `stats::nlminb` (PORT) | `tests/_kernels/test_glmgampoi_overdisp_exact.py`; fixed-Mu and offset/v2 cases of `tests/spatial/test_spatial_sct_fixed_controls.py` | bitwise: 27 `nlminb` cases (par, objective, iterations, evaluations, message), 240 synthetic genes, a two-bin 600-gene `glm_gp` fit; Visium 2,000 step-1 genes (opt-in capture); fixed_controls fit/raw rtol 1e-10, residuals atol 1e-10, corrected counts exact |
| Seurat SCTransform facade (`run_sctransform`, `sctidy_object.run_sctransform`) | Seurat 6.0.1 `SCTransform(vst.flavor = "v2")`, sctransform 0.4.3, glmGamPoi 1.26.0 (live R 4.6.2 oracle) | `tests/pp/test_sc_sctransform_r_oracle.py`, `tests/pp/test_sc_sctransform_contract.py` | sampled step-1 cells/genes, row statistics, VariableFeatures set and order exact; with R's fitted parameters residual mean/variance, scale.data and corrected counts bitwise; end to end in all 7 configurations rtol 0.03 (theta, intercept, residual mean/variance, scale.data; observed max relative difference 1.2e-14), corrected counts atol 1 (observed 0); dispersion by the exact glmGamPoi 1.26.0 / R 4.6.2 `nlminb` port, see `docs/SPATIAL_SCT.md` (opt-in) |
| RCTD | spacexr 2.2.1 | `tests/spatial/test_spatial_rctd_*.py` (exact QP + L1 stopping and R RNG replay: `tests/spatial/test_spatial_rctd_exact_r_oracle.py`, `tests/spatial/test_spatial_rctd_qp.py`; `Reference(min_UMI = 100)` population: `tests/spatial/test_spatial_rctd_reference_umi_r_oracle.py`) | fixed sigma: full/doublet weights atol 1e-9, identical doublet classes/pairs, bulk weights rtol 1e-9; end to end with the same `set.seed`: identical sigma-fit spots, entry subsets (sha256), sigma history and final sigma, profiles rtol 1e-9, weights atol 1e-9 (opt-in); reference population: same cell counts, raw profiles rtol 1e-12, same error conditions; frozen/live R fixtures atol 1e-10 (15-digit R values) or 1e-9 (9-digit or CSV-rounded R values); singlet scores to 6 decimal places (R output has 7 significant digits) |

### Trajectories and GAM

| Module | Reference (version) | Test | Tolerance |
| --- | --- | --- | --- |
| Monocle 2 ports | monocle 2.42.0, VGAM 1.1.14, mgcv 1.9-5, DDRTree 0.1.6 (R 4.6.2) | `tests/trajectory/test_monocle2_*_r_oracle.py`, `tests/trajectory/test_monocle_trajectory_r_oracle.py` | rtol 1e-12; p/q values rtol 1e-7, atol 2e-7 |
| Monocle 3 ports | monocle3 1.4.27 (R 4.6.2) | `tests/trajectory/test_monocle3_r_oracle.py` | rtol 1e-7, atol 1e-8 |
| DDRTree | DDRTree 0.1.5 sources (R and C++ identical to 0.1.6) | `tests/trajectory/test_ddrtree.py`, `tests/trajectory/test_ddrtree_reference.py` | analytic and structural checks only |
| GAM (`cs` smooth, REML) | mgcv 1.9-5, R 4.6.2 (all frozen full-fit references, regenerated 2026-11-30) | `tests/_r/test_gam_*.py` | fit ≤ 1e-5 × sd(y), EDF 1e-4, lambda relative 1e-3 on the reproduced cases; public fits with k 31–99: fit ≤ 2e-3 × sd(y), EDF 5e-2; lambda above 1e12 not reproduced |

Version notes as recorded in the sources:

- mgcv: every frozen GAM full-fit reference under `tests/` is an R 4.6.2 /
  mgcv 1.9-5 fit (`Rscript --vanilla`, OpenBLAS 0.3.34) on the original inputs
  and settings, regenerated 2026-11-30, and the tests pass at unchanged
  tolerances. Drivers: `tests/fixtures/gam/exporters/export_gam_references.py`
  with `gam_cs_refit.R` (`gam_cs_r_reference.json`,
  `gam_cs_k25_r_reference.json`, `gam_cs_k20_fixed_penalty_r_reference.json`,
  `gam_contract_matrix.json`, `gam_high_k_r_reference.json`; inputs passed to R
  as raw float64 and echo-checked, R-reported versions written into each file),
  `regen_k_range_reference.py` (k-range
  `tests/fixtures/gam/run-20261112-k-range/oracle/reference.csv`), the archived
  `reproduce_native_reml.py` (`tests/data/gam_cs_native_r_reference.json`; its
  own Python comparison passed 54/54) and the archived weighted `reference.R`
  (`tests/fixtures/gam/run-20261112-weighted-isolation/reference.csv`); see
  `tests/fixtures/gam/exporters/README.md`. Largest absolute change from the
  previous R 4.4.3 / mgcv 1.9-4 references: fitted values 8.0e-13
  (`gam_cs_r_reference.json`), 5.2e-9 (k25 and native), 4.4e-15 (k20 fixed
  penalty; raw penalty 4.4e-11), 5.0e-8 (contract matrix), 1.0e-8 (weighted);
  EDF ≤ 1.3e-6 and lambda relative ≤ 1.3e-6 in these sets; `mp` and
  convergence unchanged. The k = 31..99 k-range and high-k references (outside
  the public k ≤ 30 contract) moved more: fitted values up to 7.2e-4 × sd(y)
  (case `42_99_regular_1000`; ≤ 3.2e-5 × sd(y) otherwise), EDF up to 0.033,
  lambda relative up to 9.2e-3. History: U2/U3 (2026-11-26) had refit all of
  them with R 4.4.3 / mgcv 1.9-4 (OpenBLAS 0.3.30); before U3,
  `gam_cs_r_reference.json` was an R 4.5.3 / mgcv 1.9-5 fit (research library
  of the original `expanded.R` run) and the other four were R 4.5.3 / mgcv 1.9-4.
- OpenBLAS captures: `tests/data/gam_long_ddot_r_reference.npz`,
  `gam_blocked_reduction_r_reference.npz`, `gam_dsyevr_reduction_r_reference.npz`
  and `tests/fixtures/gam/run-20261111-contract/*-dsymv-step*.npz` pin the
  OpenBLAS 0.3.33 reduction order for the bitwise arithmetic-closure tests
  (`tests/_r/test_gam_arithmetic_closure.py`, `tests/_r/test_gam_contract.py`). They
  are compared only with the Python kernels, not with any mgcv fit, so they are
  independent of the R/mgcv reference version and were not recaptured.
- glmGamPoi: two code paths ship, both validated against 1.26.0 (see
  `NOTICE.md`): the SCTransform solver modules `sctidy/_sct_glmgampoi_*.py`
  (written from the 1.18.0 source; `glm_gp` with size factors and the SCT
  Cox-Reid grid) and `sctidy/_kernels/glmgampoi_122.py` (written from the 1.22.0
  source; `glm_gp(size_factors = FALSE)` + `test_de` as called by Seurat 6
  `TrajDETest`). Since batch 10c the SCTransform `glmGamPoi_offset` paths run an
  exact glmGamPoi 1.26.0 port of `glm_gp(~1, offset)` with `overdispersion_mle` and
  R 4.6.2 `nlminb` (`sctidy/_kernels/glmgampoi_overdisp.py`, `sctidy/_r/nlminb.py`);
  `_glmgampoi_122.overdispersion_mle` delegates one-column designs to it, while
  multi-column designs (TrajDE) keep the score root. The numeric-design fitter
  remains in `_sct_glmgampoi_*.py`.

## GAM scope

scTidy implements a bounded native subset of mgcv-style GAMs, not a full mgcv
replacement:

- Gaussian identity link with one one-dimensional `cs` smooth, REML,
  optional non-negative precision weights.

The validated basis dimension range is k = 3..30; the pseudotime trend plot
(`plot_monocle2_gene_trends(..., gam_k=...)`) rejects k > 30 and uses the
Gaussian model. Fitting does not call R and does not read R results. Details:
[ALGORITHMIC_REPLACEMENT_GAM.md](ALGORITHMIC_REPLACEMENT_GAM.md).

Known limits:

- Cross-platform bitwise identity is not claimed. The `cs` penalty treats two
  near-null directions unequally, and last-bit differences can rotate them.
- An earlier diagnostic grid with repeated, uneven or clustered x found
  k-specific mismatches (for example k = 6, 20, 25). The repeated-x cases are
  traced to the choice of eigendirections in the near-null penalty space; the
  k = 25 uneven case is not explained.

## General limits

- Reference comparisons use synthetic data unless a module page states
  otherwise. They establish numerical agreement with the reference on the
  tested inputs, not biological validity.
- UMAP is compared through structural metrics because the layout depends on
  the random number generator and the optimiser.
- DDRTree and some trajectory topologies are checked analytically and
  structurally; identical topology for every random seed is not claimed.
- Where a module documents a deliberate difference from the reference (for
  example the exhaustive threshold search in scDblFinder), the test checks the
  documented behaviour instead of equality.
- numba 0.61.2 shares the compiled `np.sum` of a signature across callers, so
  an earlier `fastmath=True` caller (for example CellRank) could change later
  results with session order; the vendored Milo mixed model (`_vendor/milo/_milo_glmm.py`)
  and the cisTarget AUC (`_ctxcore_native.weighted_auc1d`) therefore sum with
  `sctidy._utils.numba_sum.sequential_sum`, bitwise equal to a clean `np.sum`
  (`tests/test_numba_sum_isolation.py`).
