# Agreement with reference implementations

The checks below compare scTidy outputs with outputs from the original software on the same inputs. They test numerical agreement and ordering. They do not measure biological accuracy on a new dataset.

## Eight functions checked against stored R outputs

All eight functions met the stated criteria on [scTidy release 0.6.1](https://github.com/Aristotlest/scTidy/tree/v0.6.1), using Python 3.12 on Linux with single-threaded BLAS. The [synthetic fixtures](../tests/fixtures) contain stored outputs from R 4.6.2. This rerun used those files without launching R.

| scTidy function and test | Reference | Observed agreement | Required by the test |
| --- | --- | --- | --- |
| [`normalize_log1p`](../tests/pp/test_seurat_lognorm_hvg_consensus.py) | Seurat 6.0.1 | All 194,812 stored values matched bit for bit. Sparse indices and offsets also matched. | Exact |
| [`select_highly_variable`](../tests/pp/test_seurat_lognorm_hvg_consensus.py) | Seurat 6.0.1, split layers | Same 200 genes. 183 of 200 positions matched. | Same set and at least 180 positions |
| [`scale_data`](../tests/pp/test_scale_data_seurat.py) | Seurat 6.0.1 | Maximum absolute error 1.84e-13 across five settings | At most 1e-10 |
| [`score_cell_cycle`](../tests/pp/test_sc_cell_cycle_oracle.py) | Seurat 6.0.1 | All 480 phase calls matched across joined and split layers. Maximum absolute score error 1.44e-14. | Identical phases, score error at most 1e-12 |
| [`add_module_score`](../tests/pp/test_sc_cell_cycle_oracle.py) | Seurat 6.0.1 | Maximum absolute error 1.22e-14 across 960 scores | At most 1e-12 |
| [`find_all_markers`](../tests/annotation/test_sc_find_all_markers_oracle.py) | Seurat 6.0.1 with presto 1.1.0 | All 1,126 gene and cluster rows matched in order across four configurations. Maximum relative error 7.99e-13. | Exact row identities and order, relative error at most 1e-12 |
| [`score_markers`](../tests/annotation/test_score_markers_oracle.py) | scran 1.42.0 | All 1,800 nonmissing ranks matched across two fixtures | Exact ranks and missingness, other finite columns within rtol 1e-12 and atol 1e-300 |
| [`run_harmony`](../tests/integration/test_harmony_r_port.py) | harmony 2.1.0 | Scaled embedding error 3.36e-6 with `backend='harmony_r'` | Below 1e-4 |

The marker error covers log fold changes, raw and adjusted p-values and the two detection fractions. Where the reference is zero, the output must also be zero. Harmony divides the largest absolute coordinate error by the largest absolute reference coordinate. Tied variances can change the order of selected genes. Counts across settings include repeated observations.

### Reproduce the eight checks

From a checkout containing this page, install the test dependencies and run the [measurement script](../scripts/reference_metrics.py). It reads the test fixtures, prints the measured values and exits with an error if a check fails. Floating-point results can vary with the platform.

```bash
python -m pip install -e ".[test,scanpy,plotting]"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 python -B -m scripts.reference_metrics
```

## Release 0.6.1 comparison results

The [release test catalogue](https://github.com/Aristotlest/scTidy/blob/2cbf2e953d0d0fdb0e715a90374f21e3f32946b3/docs/VALIDATION.md#reference-table) lists **71 comparisons**. One comparison can cover several functions or a single stage of a method. The results below were recorded with the full test suite of [release 0.6.1](https://github.com/Aristotlest/scTidy/tree/v0.6.1). Every maximum fraction and outcome is unchanged from release 0.5.0 ([archived table](reference_results_v0.5.0.tsv)).

| Recorded result | Comparisons |
| --- | ---: |
| Nonzero differences within the stated tolerances | 43 |
| All recorded numerical differences zero | 13 |
| Direct equality check on a set, order or value | 3 |
| No comparable numerical summary | 10 |
| Separate statistical benchmarks of the scDblFinder pipeline | 2 |

The largest recorded fraction of a tolerance was **0.7994** for the Seurat marker comparison. The limit is **1**. For each numerical assertion, the fraction is the maximum of `abs(observed - reference) / (atol + rtol * abs(reference))` over elements with a positive error allowance. The table reports the maximum across the recorded assertions for each comparison. The error allowance varies by quantity. A value of 0.8 means the error reached 80% of the allowed tolerance.

Each comparison links to its versioned reference, tests and tolerances. **Partial** marks 11 comparisons for which some assertions did not produce numerical records. **No summary** means that a numerical maximum was unavailable or unsuitable, for example for a structural check. It is excluded from the 59 reported outcomes. The two scDblFinder benchmarks compare stochastic variation across seeds. Blank fields in the download indicate that the corresponding statistic is unavailable. A zero in the exact-check count is distinct from a zero observed deviation.

[Download the comparison data](reference_results_v0.6.1.tsv) · [Current tests and tolerances](VALIDATION.md#reference-table)

### Bulk and enrichment

| Comparison and evidence | scTidy entry points | Reference | Maximum fraction or outcome |
| --- | --- | --- | ---: |
| [bulk_limma](https://github.com/Aristotlest/scTidy/blob/2cbf2e953d0d0fdb0e715a90374f21e3f32946b3/docs/VALIDATION.md#L97) | `run_bulk_limma`, `run_bulk_limma_expression` | limma 4.0.0, edgeR 5.0.0 | 0.6348 |
| [Expression filter](https://github.com/Aristotlest/scTidy/blob/2cbf2e953d0d0fdb0e715a90374f21e3f32946b3/docs/VALIDATION.md#L98) | `run_bulk_limma` | edgeR 5.0.0 | Equality check |
| [Vendored limma](https://github.com/Aristotlest/scTidy/blob/2cbf2e953d0d0fdb0e715a90374f21e3f32946b3/docs/VALIDATION.md#L99) | `run_bulk_limma` | pylimma 0.3.0 | Zero difference |
| [TMM / TMMwsp](https://github.com/Aristotlest/scTidy/blob/2cbf2e953d0d0fdb0e715a90374f21e3f32946b3/docs/VALIDATION.md#L100) | `run_bulk_limma` | edgeR 5.0.0 | 0.000002189 |
| [DESeq2 size factors](https://github.com/Aristotlest/scTidy/blob/2cbf2e953d0d0fdb0e715a90374f21e3f32946b3/docs/VALIDATION.md#L101) | `run_pseudobulk_de`, `run_pseudobulk_design_de` | DESeq2 1.54.0 | Zero difference |
| [DESeq2 dispersion trend and prior](https://github.com/Aristotlest/scTidy/blob/2cbf2e953d0d0fdb0e715a90374f21e3f32946b3/docs/VALIDATION.md#L102) | `run_pseudobulk_de`, `run_pseudobulk_design_de` | DESeq2 1.54.0, locfit 1.5-9.12 | 0.03167 |
| [DESeq2 Wald tests](https://github.com/Aristotlest/scTidy/blob/2cbf2e953d0d0fdb0e715a90374f21e3f32946b3/docs/VALIDATION.md#L103) | `run_pseudobulk_de`, `run_pseudobulk_design_de` | DESeq2 1.54.0 | Zero difference |
| [GSVA](https://github.com/Aristotlest/scTidy/blob/2cbf2e953d0d0fdb0e715a90374f21e3f32946b3/docs/VALIDATION.md#L104) | `run_gsva`, `compare_gsva_groups` | GSVA 3.0.0, limma 4.0.0 | 0.3473 |
| [edgeR quasi-likelihood](https://github.com/Aristotlest/scTidy/blob/2cbf2e953d0d0fdb0e715a90374f21e3f32946b3/docs/VALIDATION.md#L105) | `run_pseudobulk_de`, `run_pseudobulk_design_de` | edgeR 5.0.0, limma 4.0.0 | 0.2808 (partial) |
| [Milo DA](https://github.com/Aristotlest/scTidy/blob/2cbf2e953d0d0fdb0e715a90374f21e3f32946b3/docs/VALIDATION.md#L106) | `build_milo_nhoods`, `run_milo_da` | miloR 2.10.0, edgeR 5.0.0 | 0.00002962 |
| [Preranked GSEA](https://github.com/Aristotlest/scTidy/blob/2cbf2e953d0d0fdb0e715a90374f21e3f32946b3/docs/VALIDATION.md#L107) | `run_fgsea_gsea` | fgsea 1.40.0 | 0.0002881 |
| [clusterProfiler GSEA](https://github.com/Aristotlest/scTidy/blob/2cbf2e953d0d0fdb0e715a90374f21e3f32946b3/docs/VALIDATION.md#L108) | `run_fgsea_gsea` | clusterProfiler 4.22.0, enrichit 0.2.7, qvalue 2.46.0 | 0.0004046 |
| [qvalue, smooth.spline](https://github.com/Aristotlest/scTidy/blob/2cbf2e953d0d0fdb0e715a90374f21e3f32946b3/docs/VALIDATION.md#L109) | `run_fgsea_gsea` | qvalue 2.46.0 | Zero difference |
| [Over-representation](https://github.com/Aristotlest/scTidy/blob/2cbf2e953d0d0fdb0e715a90374f21e3f32946b3/docs/VALIDATION.md#L110) | `run_overrepresentation_analysis` | clusterProfiler 4.22.0, enrichit 0.2.7, GOSemSim 2.40.0, OrgDb 3.24.6, GO.db 3.24.0 | 0.0002971 |
| [Regulon GO/KEGG annotation](https://github.com/Aristotlest/scTidy/blob/2cbf2e953d0d0fdb0e715a90374f21e3f32946b3/docs/VALIDATION.md#L111) | `annotate_pyscenic_regulons_go_kegg` | clusterProfiler 4.22.0, enrichit 0.2.7, OrgDb 3.24.6, GO.db 3.24.0 | 0.001223 |

### Single-cell preprocessing, clustering and markers

| Comparison and evidence | scTidy entry points | Reference | Maximum fraction or outcome |
| --- | --- | --- | ---: |
| [FindAllMarkers port](https://github.com/Aristotlest/scTidy/blob/2cbf2e953d0d0fdb0e715a90374f21e3f32946b3/docs/VALIDATION.md#L117) | `find_all_markers` | Seurat 6.0.1, presto 1.1.0 | 0.7994 |
| [Seurat marker tests and conserved markers](https://github.com/Aristotlest/scTidy/blob/2cbf2e953d0d0fdb0e715a90374f21e3f32946b3/docs/VALIDATION.md#L118) | `find_all_markers`, `find_conserved_markers` | Seurat 6.0.1, lmtest 0.9.40, metap 1.14 | 0.02558 |
| [scoreMarkers port](https://github.com/Aristotlest/scTidy/blob/2cbf2e953d0d0fdb0e715a90374f21e3f32946b3/docs/VALIDATION.md#L119) | `score_markers` | scran 1.42.0, scuttle 1.24.0 | 0.07140 |
| [HVG](https://github.com/Aristotlest/scTidy/blob/2cbf2e953d0d0fdb0e715a90374f21e3f32946b3/docs/VALIDATION.md#L120) | `select_highly_variable` | Seurat 6.0.1 | 0.00003204 |
| [LogNormalize](https://github.com/Aristotlest/scTidy/blob/2cbf2e953d0d0fdb0e715a90374f21e3f32946b3/docs/VALIDATION.md#L121) | `normalize_log1p` | Seurat 6.0.1 | Zero difference |
| [HVG split-layer consensus](https://github.com/Aristotlest/scTidy/blob/2cbf2e953d0d0fdb0e715a90374f21e3f32946b3/docs/VALIDATION.md#L122) | `select_highly_variable` | Seurat 6.0.1, SeuratObject 5.4.0 | Equality check |
| [ScaleData](https://github.com/Aristotlest/scTidy/blob/2cbf2e953d0d0fdb0e715a90374f21e3f32946b3/docs/VALIDATION.md#L123) | `scale_data` | Seurat 6.0.1 | 0.001835 |
| [Cell-cycle scoring](https://github.com/Aristotlest/scTidy/blob/2cbf2e953d0d0fdb0e715a90374f21e3f32946b3/docs/VALIDATION.md#L124) | `score_cell_cycle`, `add_module_score` | Seurat 6.0.1 | 0.01443 |
| [SNN graph and clustering](https://github.com/Aristotlest/scTidy/blob/2cbf2e953d0d0fdb0e715a90374f21e3f32946b3/docs/VALIDATION.md#L125) | `build_neighbors`, `find_clusters` | Seurat 6.0.1, RANN 2.6.3 | Zero difference |
| [Seurat anchor label transfer](https://github.com/Aristotlest/scTidy/blob/2cbf2e953d0d0fdb0e715a90374f21e3f32946b3/docs/VALIDATION.md#L126) | `find_transfer_anchors`, `transfer_anchor_labels`, `run_seurat_label_transfer` | Seurat 6.0.1, RANN 2.6.3, RcppAnnoy 0.0.23 | 0.002119 (partial) |
| [Scanpy ingest label transfer](https://github.com/Aristotlest/scTidy/blob/2cbf2e953d0d0fdb0e715a90374f21e3f32946b3/docs/VALIDATION.md#L127) | `run_scanpy_label_transfer` | scanpy 1.11.3, pynndescent 0.5.13 | Zero difference (partial) |
| [SingleR](https://github.com/Aristotlest/scTidy/blob/2cbf2e953d0d0fdb0e715a90374f21e3f32946b3/docs/VALIDATION.md#L128) | `run_singler` | SingleR 2.16.0 | No summary |
| [UMAP](https://github.com/Aristotlest/scTidy/blob/2cbf2e953d0d0fdb0e715a90374f21e3f32946b3/docs/VALIDATION.md#L129) | `run_seurat_umap` | Seurat 6.0.1 | No summary |
| [QC report](https://github.com/Aristotlest/scTidy/blob/2cbf2e953d0d0fdb0e715a90374f21e3f32946b3/docs/VALIDATION.md#L130) | `preview_qc_mad`, `filter_qc_mad`, `run_qc_report`, `plot_qc_overview` | Seurat 6.0.1, ggplot2 4.0.4, scuttle 1.24.0 | 2.007e-7 |
| [split_by_ident](https://github.com/Aristotlest/scTidy/blob/2cbf2e953d0d0fdb0e715a90374f21e3f32946b3/docs/VALIDATION.md#L131) | `split_by_ident` | Seurat 6.0.1, SeuratObject 5.4.0 | 0.02132 |
| [hclust port](https://github.com/Aristotlest/scTidy/blob/2cbf2e953d0d0fdb0e715a90374f21e3f32946b3/docs/VALIDATION.md#L132) | `plot_annotated_heatmap`, `run_seurat_integration` | R 4.6.2 | 0.04441 |
| [Plot data](https://github.com/Aristotlest/scTidy/blob/2cbf2e953d0d0fdb0e715a90374f21e3f32946b3/docs/VALIDATION.md#L133) | `plot_umap`, `plot_dotplot`, `plot_expression_violin` and 9 more | ggplot2 4.0.4, Seurat 6.0.1 | 0.006705 (partial) |
| [R workflow helpers](https://github.com/Aristotlest/scTidy/blob/2cbf2e953d0d0fdb0e715a90374f21e3f32946b3/docs/VALIDATION.md#L134) | `annotate_clusters`, `transfer_cell_labels`, `convert_gene_ids` and 3 more | Seurat 6.0.1, OrgDb 3.24.6 | Zero difference |
| [Seurat sample analyses](https://github.com/Aristotlest/scTidy/blob/2cbf2e953d0d0fdb0e715a90374f21e3f32946b3/docs/VALIDATION.md#L135) | `run_diffusion_map`, `run_pls`, `prepare_sample_object` and 2 more | Seurat 6.0.1, destiny 3.28.0, glmGamPoi 1.26.0, ComplexHeatmap 2.30.0 | 0.3159 |
| [NicheNet RDS reader](https://github.com/Aristotlest/scTidy/blob/2cbf2e953d0d0fdb0e715a90374f21e3f32946b3/docs/VALIDATION.md#L136) | `load_nichenet_prior` | R 4.6.2 | Equality check |

### Scoring, ambient RNA, doublets and integration

| Comparison and evidence | scTidy entry points | Reference | Maximum fraction or outcome |
| --- | --- | --- | ---: |
| [UCell](https://github.com/Aristotlest/scTidy/blob/2cbf2e953d0d0fdb0e715a90374f21e3f32946b3/docs/VALIDATION.md#L142) | `add_ucell_score`, `calculate_gene_score_correlation` | UCell 2.18.0 | 0.000002403 |
| [Vendored pyUCell](https://github.com/Aristotlest/scTidy/blob/2cbf2e953d0d0fdb0e715a90374f21e3f32946b3/docs/VALIDATION.md#L143) | `add_ucell_score` | pyUCell 0.8.0 | 0.03974 |
| [Raw-droplet calling](https://github.com/Aristotlest/scTidy/blob/2cbf2e953d0d0fdb0e715a90374f21e3f32946b3/docs/VALIDATION.md#L144) | `call_droplet_cells`, `select_droplet_cells` | DropletUtils 1.34.0, edgeR 5.0.0 | 0.002398 (partial) |
| [Ambient RNA (clean-room SoupX)](https://github.com/Aristotlest/scTidy/blob/2cbf2e953d0d0fdb0e715a90374f21e3f32946b3/docs/VALIDATION.md#L145) | `estimate_ambient_profile`, `auto_estimate_ambient_contamination`, `correct_ambient_counts` | SoupX 1.6.2 | No summary |
| [Ambient RNA (decontX)](https://github.com/Aristotlest/scTidy/blob/2cbf2e953d0d0fdb0e715a90374f21e3f32946b3/docs/VALIDATION.md#L146) | `remove_ambient_rna` | decontX-python 0.3.0 (vendored) | No summary |
| [scDblFinder stages](https://github.com/Aristotlest/scTidy/blob/2cbf2e953d0d0fdb0e715a90374f21e3f32946b3/docs/VALIDATION.md#L147) | `run_scdblfinder` | scDblFinder 1.28.0 | 4.864e-7 |
| [scDblFinder pipeline stages (R intermediates injected)](https://github.com/Aristotlest/scTidy/blob/2cbf2e953d0d0fdb0e715a90374f21e3f32946b3/docs/VALIDATION.md#L148) | `run_scdblfinder` | scDblFinder 1.28.0 | 0.0001549 |
| [scDblFinder cluster sampling + createDoublets](https://github.com/Aristotlest/scTidy/blob/2cbf2e953d0d0fdb0e715a90374f21e3f32946b3/docs/VALIDATION.md#L149) | `run_scdblfinder` | scDblFinder 1.28.0 | 0.0003961 |
| [scDblFinder threshold cost](https://github.com/Aristotlest/scTidy/blob/2cbf2e953d0d0fdb0e715a90374f21e3f32946b3/docs/VALIDATION.md#L150) | `run_scdblfinder` | scDblFinder 1.28.0 | No summary |
| [scDblFinder pipeline, synthetic](https://github.com/Aristotlest/scTidy/blob/2cbf2e953d0d0fdb0e715a90374f21e3f32946b3/docs/VALIDATION.md#L151) | `run_scdblfinder` | scDblFinder 1.28.0 | Seed benchmark |
| [scDblFinder pipeline, 16 datasets](https://github.com/Aristotlest/scTidy/blob/2cbf2e953d0d0fdb0e715a90374f21e3f32946b3/docs/VALIDATION.md#L152) | `run_scdblfinder` | scDblFinder 1.28.0 | Seed benchmark |
| [Scrublet](https://github.com/Aristotlest/scTidy/blob/2cbf2e953d0d0fdb0e715a90374f21e3f32946b3/docs/VALIDATION.md#L153) | `run_scrublet` | scrublet 0.2.3 | Zero difference |
| [Harmony (Python)](https://github.com/Aristotlest/scTidy/blob/2cbf2e953d0d0fdb0e715a90374f21e3f32946b3/docs/VALIDATION.md#L154) | `run_harmony` | harmonypy 0.0.10 | Zero difference |
| [Harmony (R)](https://github.com/Aristotlest/scTidy/blob/2cbf2e953d0d0fdb0e715a90374f21e3f32946b3/docs/VALIDATION.md#L155) | `run_harmony` | harmony 2.1.0, RcppArmadillo 15.8.0.1 | 0.08924 (partial) |
| [Fuzzy c-means](https://github.com/Aristotlest/scTidy/blob/2cbf2e953d0d0fdb0e715a90374f21e3f32946b3/docs/VALIDATION.md#L156) | `run_mfuzz` | scikit-fuzzy 0.5.0 | Zero difference |
| [fastMNN / reducedMNN](https://github.com/Aristotlest/scTidy/blob/2cbf2e953d0d0fdb0e715a90374f21e3f32946b3/docs/VALIDATION.md#L157) | `run_fastmnn` | batchelor 1.30.0, BiocNeighbors 2.8.0 | 0.005070 (partial) |
| [Seurat CCA / RPCA integration](https://github.com/Aristotlest/scTidy/blob/2cbf2e953d0d0fdb0e715a90374f21e3f32946b3/docs/VALIDATION.md#L158) | `run_seurat_integration` | Seurat 6.0.1, SeuratObject 5.4.0 | 0.0006661 |

### Regulons, communication and spatial

| Comparison and evidence | scTidy entry points | Reference | Maximum fraction or outcome |
| --- | --- | --- | ---: |
| [GRN / cisTarget / AUCell ports](https://github.com/Aristotlest/scTidy/blob/2cbf2e953d0d0fdb0e715a90374f21e3f32946b3/docs/VALIDATION.md#L164) | `run_pyscenic_grn`, `run_pyscenic_cistarget`, `run_pyscenic_aucell` | arboreto 0.1.6, pySCENIC 0.12.1, ctxcore 0.2.0 | No summary |
| [Regulon analysis scripts](https://github.com/Aristotlest/scTidy/blob/2cbf2e953d0d0fdb0e715a90374f21e3f32946b3/docs/VALIDATION.md#L165) | `analyze_pyscenic_modules`, `select_pyscenic_candidates`, `analyze_pyscenic_conditions` and 2 more | dplyr 1.2.1, jsonlite 2.0.0 | 0.006939 |
| [AUCell thresholds](https://github.com/Aristotlest/scTidy/blob/2cbf2e953d0d0fdb0e715a90374f21e3f32946b3/docs/VALIDATION.md#L166) | `explore_aucell_thresholds` | AUCell 1.36.0, mixtools 2.0.0.1 | 0.0001939 |
| [Elastic net](https://github.com/Aristotlest/scTidy/blob/2cbf2e953d0d0fdb0e715a90374f21e3f32946b3/docs/VALIDATION.md#L167) | `select_pyscenic_elastic_net` | glmnet 5.2 | 0.05737 (partial) |
| [Clean-room glmnet IRLS](https://github.com/Aristotlest/scTidy/blob/2cbf2e953d0d0fdb0e715a90374f21e3f32946b3/docs/VALIDATION.md#L168) | `select_pyscenic_elastic_net` | glmnet 5.2 | No summary |
| [Clean-room kernel PLS](https://github.com/Aristotlest/scTidy/blob/2cbf2e953d0d0fdb0e715a90374f21e3f32946b3/docs/VALIDATION.md#L169) | `run_pls` | pls 2.9.0 | No summary |
| [CellPhoneDB](https://github.com/Aristotlest/scTidy/blob/2cbf2e953d0d0fdb0e715a90374f21e3f32946b3/docs/VALIDATION.md#L170) | `run_cellphonedb_statistical` | CellPhoneDB 5.0.1 | Zero difference |
| [CellChat communication core](https://github.com/Aristotlest/scTidy/blob/2cbf2e953d0d0fdb0e715a90374f21e3f32946b3/docs/VALIDATION.md#L171) | `infer_cellchat_communication` | CellChat 2.2.0.9001 | 0.0009894 (partial) |
| [CellChat database selection](https://github.com/Aristotlest/scTidy/blob/2cbf2e953d0d0fdb0e715a90374f21e3f32946b3/docs/VALIDATION.md#L172) | `infer_cellchat_native` | CellChat 2.2.0.9001 | 0.00002228 |
| [Niche assay](https://github.com/Aristotlest/scTidy/blob/2cbf2e953d0d0fdb0e715a90374f21e3f32946b3/docs/VALIDATION.md#L173) | `build_niche_assay` | Seurat 6.0.1 | Zero difference |
| [NicheNet](https://github.com/Aristotlest/scTidy/blob/2cbf2e953d0d0fdb0e715a90374f21e3f32946b3/docs/VALIDATION.md#L174) | `run_nichenet` | nichenetr 2.2.1.1, Seurat 6.0.1, presto 1.1.0 | 0.004530 (partial) |
| [SCTransform](https://github.com/Aristotlest/scTidy/blob/2cbf2e953d0d0fdb0e715a90374f21e3f32946b3/docs/VALIDATION.md#L175) | `sctransform_v2`, `sctransform_glmgampoi`, `sctransform_nb` | sctransform 0.4.3, glmGamPoi 1.26.0 | 0.4214 |
| [glmGamPoi dispersion and optimization](https://github.com/Aristotlest/scTidy/blob/2cbf2e953d0d0fdb0e715a90374f21e3f32946b3/docs/VALIDATION.md#L176) | `sctransform_glmgampoi`, `sctransform_glmgampoi_offset` | glmGamPoi 1.26.0, matrixStats 1.5.0 | 0.3375 |
| [Seurat SCTransform facade](https://github.com/Aristotlest/scTidy/blob/2cbf2e953d0d0fdb0e715a90374f21e3f32946b3/docs/VALIDATION.md#L177) | `run_sctransform` | Seurat 6.0.1, sctransform 0.4.3, glmGamPoi 1.26.0 | 0.0007715 |
| [RCTD](https://github.com/Aristotlest/scTidy/blob/2cbf2e953d0d0fdb0e715a90374f21e3f32946b3/docs/VALIDATION.md#L178) | `run_rctd` | spacexr 2.2.1 | 0.4827 (partial) |

### Trajectories and GAM

| Comparison and evidence | scTidy entry points | Reference | Maximum fraction or outcome |
| --- | --- | --- | ---: |
| [Monocle 2 ports](https://github.com/Aristotlest/scTidy/blob/2cbf2e953d0d0fdb0e715a90374f21e3f32946b3/docs/VALIDATION.md#L184) | `fit_monocle2_trajectory`, `order_monocle2_cells`, `run_monocle2_differential_gene_test`, `run_monocle2_branch_test` | monocle 2.42.0, VGAM 1.1.14, mgcv 1.9-5, DDRTree 0.1.6 | 0.08273 |
| [Monocle 3 ports](https://github.com/Aristotlest/scTidy/blob/2cbf2e953d0d0fdb0e715a90374f21e3f32946b3/docs/VALIDATION.md#L185) | `learn_monocle3_graph`, `order_monocle3_cells`, `fit_monocle3_models`, `run_monocle3_graph_test` | monocle3 1.4.27 | 0.001300 |
| [DDRTree](https://github.com/Aristotlest/scTidy/blob/2cbf2e953d0d0fdb0e715a90374f21e3f32946b3/docs/VALIDATION.md#L186) | `ddrtree` | DDRTree 0.1.6 (ported from the identical 0.1.5 sources) | No summary |
| [GAM](https://github.com/Aristotlest/scTidy/blob/2cbf2e953d0d0fdb0e715a90374f21e3f32946b3/docs/VALIDATION.md#L187) | `plot_monocle2_gene_trends` | mgcv 1.9-5 | No summary |
