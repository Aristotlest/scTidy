# scTidy licence and third-party notices

scTidy is distributed under the **GNU General Public License, version 3 or (at your
option) any later version** (SPDX: `GPL-3.0-or-later`). The full licence text is in
[`LICENSE`](LICENSE). Copyright (C) 2026 scTidy contributors.

Several modules are derived from, or vendor, third-party software. Their upstream
licences and provenance notices are retained in [`licenses/`](licenses) and in the
vendored package directories under `sctidy/_vendor/`; they are not replaced by the
project licence. Some derived modules are offered under narrower GPL terms
(GPL-3.0-only) than the project default; the combined distribution is then
governed by GPL version 3. This file is a provenance summary, not a legal opinion.

## Derived (ported) components — `licenses/<dir>/`

| Directory | Upstream (version) | Upstream licence | scTidy modules |
| --- | --- | --- | --- |
| `cellchat` | CellChat 2.2.0 (commit 623f48f; validated against 75253cd) | GPL-3 | `communication/cellchat.py`, `communication/_cellchat_native.py` |
| `dropletutils` | DropletUtils 1.26.0, edgeR 4.4.2 (port sources; validated against DropletUtils 1.34.0, edgeR 5.0.0) | GPL-3; edgeR GPL (>= 2) | `qc/cell_calling.py` |
| `gam` | mgcv 1.9-4 | GPL (>= 2); adapter declared GPL-3.0-only | `_r/gam_cs.py` |
| `markvariogram` | spatstat.explore 3.6-0, R 4.4.3 stats | GPL-2.0-or-later | `spatial/variable_features.py` |
| `monocle3` | Monocle3-python (commit 11897db), monocle3 R (commit 4f4239a), batchelor/BiocNeighbors | Artistic-2.0; R monocle3 MIT; see notice | `trajectory/_monocle3_core.py`, `monocle3_*.py`, `trajectory/_monocle3_mnn.py` |
| `rctd` | spacexr / RCTD 2.2.1 | GPL-3 | `spatial/deconvolution.py`, `_vendor/rctd/` |
| `scdblfinder` | scDblFinderPy, py-scDblFinder, scDblFinder | GPL-3 | `qc/doublets.py`, `_scdblfinder*.py` |
| `sctransform` | sctransform 0.4.2 source, validated against 0.4.3 (plus MASS 7.3-65 and R stats references; see notice) | GPL-3 (others per notice) | `spatial/sct.py`, `_kernels/sct_kernels.py` |
| `seurat` | Seurat 5.4.0 (SNN/ModularityOptimizer port validated against 6.0.1) | MIT | `annotation/anchor_transfer.py`, `_kernels/seurat_louvain.py`, `pp/snn_graph.py` |
| `glmgampoi` | glmGamPoi 1.18.0 source, validated against 1.26.0 | GPL-3 (treated as GPL-3.0-only) | `_sct_glmgampoi_*.py` |
| `destiny` | destiny 3.24.0 source, validated against 3.28.0 | GPL-3 | `pp/_destiny_diffmap.py` |
| `glmgampoi/glmgampoi-1.22` | glmGamPoi 1.22.0 source, validated against 1.26.0 | GPL-3 (1.22.0) | `_kernels/glmgampoi_122.py` |
| `glmgampoi` (1.26.0 section) | glmGamPoi 1.26.0 source (exact port of `overdispersion_mle`, `glm_gp(~1, offset)` stages; likelihood functions from DESeq2.cpp) | MIT; DESeq2-derived functions LGPL (>= 3) | `_kernels/glmgampoi_overdisp.py` |
| `r-stats-port` | R 4.6.2 `stats::nlminb` (`nlminb.R`, `port.c`, PORT `portsrc.f` by D. M. Gay) and R nmath special functions; R base/stats RNG and `sample`, `hclust`, `kmeans` (AS 136), `p.adjust`/`quantile`/long-double sums, `smooth.spline` | GPL (>= 2) | `_r/nlminb.py`, `_kernels/glmgampoi_overdisp.py`, `_r/random.py`, `_r/hclust.py`, `_r/kmeans.py`, `_r/stats.py`, `_r/smooth_spline.py` |
| `locfit` | locfit 1.5-9.12 (CRAN; the `locfit()`/`predict()` path of DESeq2 1.54.0 `localDispersionFit`) | GPL (>= 2) | `_vendor/deseq2/_locfit.py` |
| `seurat6` | Seurat 6.0.0 source, validated against 6.0.1 | MIT | `stats/sample_density.py`, `stats/_scslide_core.py`, `trajectory/differential_expression.py`, `annotation/annotated_heatmap.py`, `dimensionality.run_diffusion_map`, `annotation/markers.py` (`DiffTTest`, `LRDETest`, `FindConservedMarkers`; validated against 6.0.1), `spatial/niche.py` (`BuildNicheAssay`, `FastSparseRowScale`; validated against 6.0.1), `integration/seurat_integration.py` (`IntegrateLayers` CCA/RPCA; ported from and validated against 6.0.1) |
| `complexheatmap` | ComplexHeatmap 2.26.1 source (validated against 2.30.0), circlize 0.4.18, colorspace 2.1.3 constants (validated against 2.1.4) | MIT; colorspace BSD-3-Clause | `annotation/annotated_heatmap.py` |
| `arboreto` (new) | arboreto 0.1.6 | BSD-3-Clause | `regulon/_grn_native.py` (via `regulon/inference.py`) |
| `harmony-r` | harmony 2.1.0 (validated against 2.1.0, RcppArmadillo 15.8.0.1) | GPL-3 | `integration/_harmony_r.py` (via `sc_integration.run_harmony(backend='harmony_r')`) |
| `pyscenic` (new) | pySCENIC 0.12.1 | GPL-3.0-or-later | `regulon/_pyscenic_native.py` (via `regulon/inference.py`, `regulon/cistarget.py`) |
| `ctxcore` (new) | ctxcore 0.2.0 | GPL-3 (treated as GPL-3.0-only) | `regulon/_ctxcore_native.py` |
| `cellphonedb` (new) | CellPhoneDB 5.0.1 | MIT | `communication/_cellphonedb_native.py` (via `communication/cellphonedb.py`) |
| `nichenetr` (new) | nichenetr 2.2.1.1 (commit 66f90d5); ROCR 1.0-12 / caTools 1.18.4 behaviour | GPL-3 (treated as GPL-3.0-only); ROCR GPL (>= 2) | `communication/nichenet.py` (prior: `communication/nichenet_prior.py`, `io/_rds_reader.py`, newly written) |
| `singler` (new) | SingleR 2.16.0 (R), scrapper 1.8.0 `scoreMarkers` call; assorthead 1.8.0 headers singlepp 3.2.0, singler_classic_markers 0.2.0, scran_markers 0.4.0, scran_blocks 0.1.4, topicks 0.2.2, quickstats 0.2.1, tatami_stats 3.1.0, scran_aggregate 0.4.1 | GPL-3 (SingleR); MIT (headers) | `annotation/singler.py`, `annotation/_singler_core.py` |
| `batchelor` (new) | batchelor 1.30.0 (R); BiocNeighbors 2.8.0 `findMutualNN`, `KmknnParam()` / `ExhaustiveParam()`; BiocSingular 1.30.0 `ExactParam`; assorthead 1.8.0 headers knncolle 3.1.2, knncolle_kmknn 0.2.1, kmeans 4.0.7, aarand 1.1.0 | GPL-3 (batchelor, BiocNeighbors, BiocSingular); MIT (knncolle, knncolle_kmknn, kmeans, aarand) | `integration/fastmnn.py`, `integration/_fastmnn_core.py`, `_r/knncolle_kmknn.py`, `_r/mt19937_64.py` |
| `scran` (new) | scran 1.34.0 `scoreMarkers`, validated against 1.42.0 | GPL-3 (treated as GPL-3.0-only) | `annotation/_scran_markers.py`, `sc_markers.score_markers` |
| `fgsea` (new) | fgsea 1.40.0 C++ kernels and `fgseaMultilevel` | MIT | `stats/_fgsea_core.py`, `fgsea_gsea.fgsea_multilevel` |
| `clusterprofiler` (new) | clusterProfiler 4.22.0, enrichit 0.2.7, GOSemSim 2.40.0, enrichplot 2.0.0, qvalue 2.46.0 | Artistic-2.0; qvalue LGPL | `stats/_ora_stats.py`, `stats/_ora_go.py`, `stats/_ora_data.py`, `_r/qvalue.py`, `stats/overrepresentation.py`, `regulon/annotation.py`, `fgsea_gsea.run_fgsea_gsea`, `stats/gsea_plotting.py` |
| `monocle2-ddrtree` (new) | monocle 2.34.0 and DDRTree 0.1.5 (independent reimplementations; validated against monocle 2.42.0, DDRTree 0.1.6); VGAM 1.1-14 `sm.ns` | Artistic-2.0; VGAM GPL-3 | `monocle2_*.py`, `trajectory/ddrtree.py` |
| `r-plot-scales` (new) | scales 1.4.0, farver 2.1.2, viridisLite 0.4.2 tables, RColorBrewer 1.1-3 palettes, R grDevices palettes and colour names | MIT; RColorBrewer Apache-2.0; grDevices GPL (>= 2) | `plotting/_rplot_scales.py` |
| `icu-stringi` (new) | ICU 78.3 root collation order of CJK ideographs, generated via stringr 1.6.0 / stringi 1.8.9 (data only) | Unicode License V3 (ICU data, in stringi's `LICENSE`) | `_utils/icu_han_order.py` |

All module paths are relative to the `sctidy/` package. Each directory's `NOTICE.md`
records the exact sources, hashes, adapted functions and deviations.

## Vendored components — `sctidy/_vendor/`

| Path | Upstream | Licence |
| --- | --- | --- |
| `_vendor/harmony/` | harmonypy 0.0.10 | GPL-3.0-or-later |
| `_vendor/limma/` | pylimma 0.3.0, ported from R limma 3.66.0; scTidy validates against limma 4.0.0 (earlier checks: 3.62.2). Also used by `stats/gsva_analysis.py` in place of inmoose | GPL-3 (see `LICENSE`, `NOTICE`) |
| `_vendor/edger/` | port of edgeR 5.0.0 (Bioconductor; tarball md5 68c8bd0c9b7e7ae9a7b4b4aa2377c1c3) glmQLFit (legacy=FALSE and legacy=TRUE), glmQLFTest, glmLRT and estimateDisp (design path) from the R/C/Fortran sources; QL weight tables copied literally; InMoose not used as a code source | GPL (>=2) (see `LICENSE`, `NOTICE`, `SOURCE_MANIFEST.json`) |
| `_vendor/deseq2/` | port of DESeq2 1.54.0 (Bioconductor 3.24; tarball md5 6fdc158a4673b54ea1abed7df0d77344) Wald pipeline (`DESeq` with poscounts size factors, parametric trend with the automatic local substitution, MAP dispersions, Cook replacement/refit; `results` with Cook and independent filtering) for the pseudobulk DESeq2 route (`method='deseq2'`); also R 4.6.2 parts (L-BFGS-B `optim`, nmath, LINPACK `dqrdc2`/`dqrsl`, `glm.fit`/`Cdqrls`) and the locfit 1.5-9.12 fit/predict path (`_locfit.py`, see `licenses/locfit/`); PyDESeq2 not used as a code source | LGPL (>= 3) for the DESeq2 parts; R and locfit parts GPL (>= 2) (see `LICENSE`, `NOTICE`, `SOURCE_MANIFEST.json`) |
| `_vendor/pyucell/` | pyUCell 0.8.0 | MIT |
| `_vendor/decontx/` | decontX-python 0.3.0 (commit 867e59d; DecontX model and numba kernels; adapter `workflows/ambient_workflow.py`, `remove_ambient_rna(method='decontx')`), a Python port of the R DecontX (celda / decontX) | MIT (Copyright (c) 2025 Nicolas Ruffini; Copyright (c) 2018 Joshua D. Campbell; see `LICENSE`, `NOTICE`, `SOURCE_MANIFEST.json`) |
| `_vendor/infercnvpy/` | infercnvpy 0.6.1 (CNV inference and scores; adapter `annotation/cnv.py`) | BSD-3-Clause (see `LICENSE`, `NOTICE`) |
| `_vendor/banksy/` | pybanksy 1.3.5 (BANKSY feature construction; adapter `spatial/banksy.py`) | GPL-3.0 (see `LICENSE`, `NOTICE`) |
| `_vendor/milo/` | pertpy 1.4.0 (Milo neighbourhood differential abundance; adapter `stats/milo.py`; the edgeR solver branch runs on `_vendor/edger` instead of R/rpy2) | MIT (see `LICENSE`, `NOTICE`) |
| `_vendor/slingshot/` | pyslingshot 0.2.0 (Slingshot lineages and pseudotime; adapter `trajectory/slingshot.py`) | MIT as declared in the distribution metadata; upstream ships no licence text, `LICENSE` is the standard MIT text (see `NOTICE`) |
| `_vendor/pcurvepy2/` | pcurvepy2 0.2.1 (principal curves used by `_vendor/slingshot`) | GPL-3.0 per the shipped licence file (distribution metadata declares MIT; see `LICENSE`, `NOTICE`) |
| `_vendor/celltypist/` | CellTypist 1.7.1 (Teichmann Lab; `train`, `annotate`, `Classifier`, `Model`; import-time logging, warning filters and folder creation removed; plotting, CLI and sample data not vendored; adapter `annotation/celltypist.py`) | MIT (Copyright (c) 2020 Teichmann Lab; see `LICENSE`, `NOTICE`, `SOURCE_MANIFEST.json`) |
| `_vendor/pymn/` | pyMN (pyMetaNeighbor 1.0.0, gillislab commit 6a2ef10; `MetaNeighborUS`, `topHits`, `variableGenes`; the four `bottleneck` functions run on NumPy/SciPy in `_bottleneck.py`; adapter `annotation/metaneighbor.py`) | MIT (Copyright (c) 2020 gillislab; see `LICENSE`, `NOTICE`, `SOURCE_MANIFEST.json`) |
| `_vendor/scrublet/` | Scrublet 0.2.3 | MIT |
| `_vendor/scrublet/_threshold.py` | scikit-image 0.26.0 `threshold_minimum` | BSD-3-Clause (`_vendor/scrublet/skimage.LICENSE.txt`) |
| `_vendor/scrublet/_annoy/` | Annoy 1.17.3 (compiled extension) | Apache-2.0 (`mman.h`: MIT, not compiled on Linux) |
| `_vendor/fcm/` | scikit-fuzzy 0.5.0 | BSD-3-Clause |
| `_vendor/rctd/` | spacexr / RCTD resources | GPL-3 |
| `_vendor/tmm.py` | newly authored (TMM method) | MIT |
| `_vendor/expression_filter.py` | behaviour of edgeR 4.4.2 `filterByExpr`; the `design=` rule (1/max(hat(design))) follows edgeR 5.0.0 | GPL-3.0-only |

## Clean-room reimplementations (GPL-2-only upstreams)

The following modules replace earlier ports of GPL-2-only R code. Each was written
from the published method papers and the public help-page prose only, by an
implementer who did not read the upstream R/Fortran/C++ source or the earlier scTidy
port; the upstream R packages were used only as black-box oracles (exported
functions called on synthetic inputs, outputs compared). The old ports were removed
by function boundaries. Specifications, decisions and provenance records are in
[`docs/cleanroom/`](docs/cleanroom). These modules are original scTidy code under
GPL-3.0-or-later and contain no upstream code; no upstream licence file is required.

| scTidy module | Method sources | Black-box oracle (not distributed) | Record |
| --- | --- | --- | --- |
| `qc/ambient_rna.py` (ambient RNA estimation and correction) | Young & Behjati 2020, GigaScience 9:giaa151; SoupX help pages | SoupX 1.6.2 (CRAN) | `docs/cleanroom/soupx/` |
| `_r/glmnet_irls.py` (binomial IRLS + coordinate descent) and `_r/glmnet_binomial.py` (lambda path, standardisation, early stopping, cross-validation) | Friedman, Hastie & Tibshirani 2010, J. Stat. Softw. 33(1); glmnet help pages and vignettes | glmnet 4.1.10 (solver) and 5.2 (path driver) (CRAN) | `docs/cleanroom/glmnet/` |
| `_r/kernel_pls.py` (kernel PLS used by `run_pls`) | Dayal & MacGregor 1997, J. Chemometrics 11:73-85 (algorithm 1); `pls::kernelpls.fit` help page | pls 2.9.0 (CRAN) | `docs/cleanroom/kernelpls/` |

The solver was re-implemented on 2026-11-23. The lambda-path driver, standardisation and
cross-validation in `_r/glmnet_binomial.py` were re-implemented in a second clean room on
2026-12-05 (`docs/cleanroom/glmnet/DRIVER_*.md`), so no code of the earlier port remains. The previous SoupX licence directory
is no longer shipped. This summary is not a legal opinion.

## Annotation databases

The OrgDb/GO/MGI SQLite annotation databases are **not** part of the package
distribution. Their sources are documented in `annotations/current-release.json`,
`annotations/mgi_homology.sources.json` and `docs/GENE_ANNOTATION_DB.md`.

The GO oracle fixtures under `tests/fixtures/` (test data, not part of the package)
contain Gene Ontology term identifiers and names exported from GO.db 3.24.0 and
org.Hs.eg.db / org.Mm.eg.db 3.24.6. The Gene Ontology is © Gene Ontology Consortium,
released under CC BY 4.0 (https://geneontology.org/docs/go-citation-policy/). KEGG
data are not redistributed; KEGG tests download them at run time.

## External prior models

The NicheNet v2 prior models (Zenodo, doi:10.5281/zenodo.7074291, CC-BY 4.0;
Browaeys et al. 2020, Nat Methods 17:159-162) are **not** distributed with scTidy.
`sctidy.nichenet_prior.download_nichenet_prior` downloads them on request, verifies the
published MD5 sums and converts them to a local cache; see `docs/NICHENET.md`.
