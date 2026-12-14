# Benchmarks: agreement with R, speed and memory

scTidy ports Seurat, Bioconductor and related R methods to Python. This page shows how closely release 0.6.1
reproduces them, at two levels: complete workflows on public data, and single functions on fixed inputs. It
also shows the time and memory of a complete workflow on up to 200,000 cells. Every port is compared with one
pinned reference release: R 4.6.2, Bioconductor 3.24 and Seurat 6.0.1.

- [Complete workflows on public data](#complete-workflows-on-public-data)
- [Single functions on fixed inputs](#single-functions-on-fixed-inputs)
- [Speed and memory](#speed-and-memory)
- [Full test suite](#full-test-suite)
- [Data and figure scripts](#data-and-figure-scripts)

The figures are drawn from the data in [docs/benchmark_results/v0.6.1](benchmark_results/v0.6.1) by the
scripts in [benchmarks/figures](../benchmarks/figures). The same scripts draw Figures 2–4 of the paper
describing scTidy, which is in preparation.

## Complete workflows on public data

The authors' R workflows (Seurat 6.0.1) and the matching scTidy calls were each run with five random seeds on
three public datasets. Several R stages are stochastic (scDblFinder, irlba PCA, Annoy neighbour search), so
agreement is judged against the spread of R itself: 15 R runs that differ in seed (five), neighbour search
(Annoy or exact) or PCA solver (irlba or exact). The four acceptance rules and the primary clustering
resolution, 0.5, were fixed in the benchmark protocol before the runs:

| Rule | Requirement |
| --- | --- |
| A | Deterministic stages (normalisation, variable features, scaling, SCTransform) within the test tolerances |
| B | Median scTidy–R adjusted Rand index (ARI) at resolution 0.5 no lower than the lowest ARI among the 105 pairs of the 15 R runs |
| C | Markers computed on R's cluster labels within a relative tolerance of 1e-12 |
| D | RCTD cell-type weights within 8e-4 of R in every seed |

All four rules held. Rule B also held at every one of the nine resolutions (0.1–0.9) in all three datasets.

![Six panels. A to C: adjusted Rand index between scTidy and R cluster labels at nine resolutions for PBMC3k, ifnb and Visium mouse brain; the scTidy–R medians lie inside or above the grey band of R seed-to-seed agreement and above the rule B threshold at resolution 0.5. D: agreement of doublet calls, PCA, top-50 markers and marker log fold changes between free runs, scTidy–R against R–R. E: AUROC and AUPRC of doublet scores against demuxlet labels, five seeds per side. F: largest difference in RCTD weights, 5.4e-13 in doublet mode and 9.6e-11 in full mode, against the rule D tolerance of 8e-4](images/validation_e2e.png)

**(A–C)** ARI between scTidy and R cluster labels (blue: median and range over 5 × 5 seed pairs) and between R
seeds (grey line and band: median and range over 10 pairs). Both sides use Annoy neighbours, as in R's
default workflow. The black bar at 0.5 is the rule B threshold. Cell numbers are those retained by scTidy at
seed 1. **(D)** Free runs, in which each side calls its own doublets: scTidy–R agreement (25 pairs) against R–R
agreement (10 pairs). **(E)** scDblFinder scores against demuxlet doublet labels in the two ifnb libraries.
**(F)** Largest absolute difference between scTidy and R RCTD weights over all spots and five seeds.

| Dataset | Median scTidy–R ARI at 0.5 | Rule B threshold | Deterministic stages |
| --- | ---: | ---: | --- |
| PBMC3k (2,700 cells; 2,609 after doublet removal at seed 1) | 0.962 | 0.931 | LogNormalize bitwise identical; same variable genes; scaled data within 3.7e-13; markers on R's labels within 5.8e-13 |
| ifnb (two conditions, Harmony; 23,312 cells at seed 1) | 0.960 | 0.938 | LogNormalize bitwise identical; same variable genes; markers on R's labels within 4e-13 |
| Visium mouse brain (2,695 spots; SCTransform, RCTD) | 0.998 | 0.980 | SCTransform: same 3,000 features in the same order, scaled data within 3.5e-13; RCTD weights within 9.6e-11 |

Run on R's PCA or Harmony embedding, scTidy's SNN graph and Louvain clustering reproduced R's labels exactly at
every resolution, so the remaining differences in A–C come from the stochastic stages upstream. In free runs,
scTidy and R agreed on markers as closely as two R seeds (PBMC3k: median top-50 marker Jaccard 0.923 for
both scTidy–R and R–R). RCTD selected the same noise level as R in every seed (σ = 0.30), and the spot class and the first
and second cell type were identical for every spot. Against demuxlet doublet labels, the median AUROC and AUPRC
of scTidy stayed within 0.01 of R in three of the four comparisons; in the fourth, the control-library AUPRC,
scTidy scored 0.703 against R's 0.690.

**Pseudobulk differential expression.** On the interferon-β study of Kang et al. (2018), the native DESeq2
port called the same differentially expressed genes as R DESeq2 1.54.0 in every cell type (5,328 of 5,328 on
the singlet pseudobulks), with log2 fold changes within 6.2e-15
([steps](../benchmarks/e2e/README.md#kang-2018-pseudobulk-de)).

## Single functions on fixed inputs

The test suite contains 71 reference comparisons. Each compares one port, or one stage of a port, with its R or
Python reference on fixed inputs. In 40 of the 71, every deterministic quantity must match exactly or within
1e-10.

![For 59 of the 71 reference comparisons, grouped into five areas, the largest and median observed difference as a fraction of the test tolerance on a log scale from 1e-14 to 1. Thirteen comparisons show no difference at all and three are exact set or order checks; the largest fraction is 0.80, for the FindAllMarkers port](images/validation_reference.png)

For each tolerance-based assertion, the fraction of tolerance is the largest elementwise
|scTidy − reference| / (atol + rtol × |reference|); the dashed line at 1 is the tolerance the test asserts.
Filled circles: the largest fraction over a module's assertions; open circles: the median; triangles: a median
of zero. Squares: no difference (filled) or an exact set, order or bitwise check (open). § marks the 11 modules where part of the
comparison is a plain assertion that the harvest does not record.

Of the 59 comparisons drawn, 13 show no difference at all, 3 are exact equality checks and 43 are tolerance
checks, all below their limit (largest fraction 0.80). Not drawn are 2 statistical seed benchmarks of
scDblFinder and 10 comparisons whose principal checks are plain assertions with no numerical record.

[Eight checks you can rerun](REFERENCE_RESULTS.md#reproduce-the-eight-checks) ·
[All 71 comparisons with tolerances and tests](REFERENCE_RESULTS.md#release-061-comparison-results) ·
[Per-module table](benchmark_results/v0.6.1/reference_deviation.tsv)

## Speed and memory

Nested random subsets of 10,000 to 200,000 cells from the 10x Genomics 1.3-million-cell mouse brain dataset
were run through the same workflow in R and in scTidy: scDblFinder, LogNormalize, variable features, scaling
with mitochondrial regression, PCA, SNN clustering at nine resolutions, UMAP and FindAllMarkers.

![Compute time and peak memory of the same workflow in R 4.6.2 with Seurat 6.0.1 and in scTidy 0.6.1 on 10,000 to 200,000 cells. At 200,000 cells R took 72 min and 41.1 GiB, scTidy 42 min and 29.5 GiB; scTidy was 1.4 to 1.7 times as fast at each size](images/scaling.png)

scTidy ran the workflow 1.4–1.7 times as fast as R at every size and used less peak memory (29.5 against
41.1 GiB at 200,000 cells). Time grew linearly with the number of cells in both (log–log slopes 0.99 for
scTidy, 1.05 for R).

![Five panels. A: whole-workflow speed-up over R, 1.4 to 1.7 fold. B: peak memory. C: ARI over nine resolutions, scTidy–R against R–R, at 10k, 100k and 200k cells. D: speed-up of each stage at 200,000 cells, from 32-fold for ScaleData to 1.2-fold slower for Louvain, with Leiden 4.9 times as fast as Louvain. E: Jaccard index of the cells kept after doublet removal](images/validation_scaling.png)

**(A)** R time divided by scTidy time at each size. **(B)** Peak resident memory. **(C)** ARI over the nine
resolutions: R seed 1 against R seed 2, and scTidy against R with the same seed. **(D)** Speed-up of each stage
at 200,000 cells; the last row is the Leiden clustering of scTidy's default workflow on the same graph,
relative to scTidy's Louvain. **(E)** Jaccard index of the cells retained after doublet removal.

The largest stage gains at 200,000 cells were in ScaleData (32×), PCA (4.9×), FindAllMarkers (3.7×) and reading
(3.0×). Clustering agreement with R stayed at the level of agreement between R seeds (median ARI over nine
resolutions 0.80 against 0.80 at 200,000 cells, 0.82 against 0.82 at 100,000 cells), and the cells kept after
doublet removal overlapped with R's as closely as two R seeds overlap.

**Conditions.** Both sides ran single-threaded on the same host (BLAS and OpenMP limited to one thread), with
scTidy under `set_workflow('seurat_default')`, which clusters with Louvain as Seurat does; package import and
output writing are excluded. One seed per size, plus a second seed of each side at 10,000, 100,000 and 200,000
cells. The R runs date from November 2026 and the scTidy runs from release 0.6.1. scTidy's default workflow
`'sctidy'` clusters with Leiden instead, which gives different partitions from Louvain, so the comparison with R
uses `'seurat_default'`. Per-stage times and run instructions:
[benchmarks/e2e](../benchmarks/e2e/README.md#scaling).

## Full test suite

At release 0.6.1, with the R reference environment installed, 9,656 of 9,664 tests passed and none failed; the
other 8 were skipped because they do not apply to their test data. The tests that compare with a reference
are listed in [VALIDATION.md](VALIDATION.md#reference-table).

## Data and figure scripts

| Figure | Script | Data in [docs/benchmark_results/v0.6.1](benchmark_results/v0.6.1) |
| --- | --- | --- |
| Complete workflows | [`fig3_e2e.py`](../benchmarks/figures/fig3_e2e.py) | `e2e/*/evaluation.json`, `e2e/pair_ari.tsv` |
| Reference comparisons | [`fig2_deviation.py`](../benchmarks/figures/fig2_deviation.py) | `reference_deviation.tsv` |
| Time and memory | [`time_memory.py`](../benchmarks/figures/time_memory.py) | `scaling/scaling_table.csv` |
| Speed-up and agreement at scale | [`fig4_scaling.py`](../benchmarks/figures/fig4_scaling.py) | `scaling/*.csv` |

Redraw the figures on this page from the repository root:

```bash
D=docs/benchmark_results/v0.6.1
python -I -B benchmarks/figures/fig3_e2e.py $D/e2e $D/e2e/pair_ari.tsv docs/images/validation_e2e --dpi 200 --formats png
python -I -B benchmarks/figures/fig2_deviation.py $D/reference_deviation.tsv docs/images/validation_reference --dpi 200 --formats png
python -I -B benchmarks/figures/time_memory.py $D/scaling/scaling_table.csv docs/images/scaling.png
python -I -B benchmarks/figures/fig4_scaling.py $D/scaling docs/images/validation_scaling 0.6.1 --dpi 200 --formats png
```

Without `--dpi` and `--formats`, the scripts write the 600 dpi PNG and vector PDF used in the paper.
`evaluation.json` is written by the `*_evaluate.py` script of each study in
[benchmarks/e2e](../benchmarks/e2e/README.md#how-to-run), and
[`fig3_pairs.py`](../benchmarks/figures/fig3_pairs.py) computes `pair_ari.tsv` from the cluster labels of the
same runs. `reference_deviation.tsv` is harvested from the full test suite run with the R oracles enabled.
