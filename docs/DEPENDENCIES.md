# Dependencies and tested environment

scTidy is a Python package. R is only used by tests that compare scTidy with the
original R methods; you do not need R to run an analysis.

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

`[all]` installs every feature in one step. The PyPI wheel is prebuilt for
Linux x86_64 with glibc 2.34 or newer (Ubuntu 22.04, RHEL 9 and later). On
other systems, and when installing from GitHub, pip compiles a small bundled
C++ extension, so a C++ compiler must be available.

Core packages (installed automatically): NumPy 2.2.6, pandas 2.3.1, SciPy
1.15.2, AnnData 0.12.0, numba 0.61.2, scikit-learn 1.7.1, statsmodels 0.15.0,
patsy 1.0.3, igraph 0.11.9, threadpoolctl 3.7.0, joblib 1.6.0.

Every version is pinned exactly to the tested environment
([requirements/tested-primary.txt](../requirements/tested-primary.txt)), so a
new pandas or AnnData release is not pulled in by accident. To share an
environment with a project that needs other versions, relax the pins with
`pip install --no-deps` or a constraints file.

## What each feature adds

| Feature | Extra | Packages |
| --- | --- | --- |
| Normalisation, variable genes, PCA, UMAP via Scanpy; Leiden/Louvain flavors | `scanpy` | scanpy 1.11.3, scikit-misc 0.5.2, umap-learn 0.5.9.post2, leidenalg 0.10.2, louvain 0.8.2 |
| Plots | `plotting` | matplotlib 3.10.3, plotnine 0.15.1, mizani 0.14.6, adjustText 1.4.0 |
| scDblFinder-style doublet model | `doublets` | xgboost 3.4.1, networkx 3.7 |
| PyDESeq2 solver for Milo | `de` | pydeseq2 0.5.4 |
| Gene-set enrichment (GSEA, ORA) | `gsea`, `ora` | gseapy 1.3.2 |
| RNA velocity | `velocity` | scvelo 0.3.4 |
| CellRank | `cellrank` | cellrank 2.3.3 |
| cisTarget databases | `regulon` | pyarrow 26.0.1 |
| `>>>` pipeline in Jupyter | `interactive` | ipython 9.1.0 |
| Tests | `test` | pytest 9.2.0, nbformat 5.11.1, nbclient 0.11.0, ipykernel 6.29.5, jupyter-client 8.6.3 |

leidenalg runs Seurat `FindClusters` Leiden (`find_clusters(route='seurat', cluster_method='leiden')`,
`run_samples_clustering(cluster_method='leiden')`) and scanpy's default Leiden
flavor (`cluster_method='leiden_leidenalg'`); louvain runs scanpy's default
vtraag Louvain flavor (`cluster_method='louvain_vtraag'`). louvain 0.8.2 is
published as source only, so pip compiles it (needs CMake and a C/C++
compiler); it imports `pkg_resources`, which setuptools 84 no longer ships, so
scTidy supplies a minimal stand-in while importing it. The igraph Leiden and
Louvain defaults need neither package.

Core packages are enough for QC, filtering, clustering, markers, pseudobulk
differential expression and spatial deconvolution. Scanpy-backed steps load
Scanpy only when the function is called.

## Native ports (no R at run time)

These methods were moved into scTidy's own source. The upstream package is not
installed; it was used once to check the Python output. Licence texts and
upstream sources: [NOTICE.md](../NOTICE.md), [licenses/](../licenses/) and
`sctidy/_vendor/`.

| Capability | Compared against | Test |
| --- | --- | --- |
| pySCENIC GRN, AUCell, cisTarget | pyscenic / arboreto / ctxcore | `tests/regulon/test_regulon_native_oracle.py` |
| CellPhoneDB statistics | cellphonedb 5.0.1 | `tests/communication/test_cellphonedb_native_oracle.py` |
| GSVA | limma 4.0.0 | `tests/stats/test_gsva_score_comparison.py` |
| Scrublet threshold | scikit-image | `tests/qc/test_vendor_threshold_minimum.py` |
| inferCNV scores | infercnvpy 0.6.1 | `tests/annotation/test_infercnv_vendor.py` |
| BANKSY spatial features | pybanksy 1.3.5 | `tests/spatial/test_banksy_vendor.py` |
| Milo neighbourhoods and DA | pertpy 1.4.0; miloR 2.10.0 | `tests/stats/test_milo_vendor.py` |
| edgeR quasi-likelihood pseudobulk DE | edgeR 5.0.0, limma 4.0.0 | `tests/stats/test_edger_ql_port.py` |
| Seurat CCA/RPCA integration | Seurat 6.0.1 | `tests/integration/test_seurat_integration_r_oracle.py` |
| SCTransform v2 | Seurat 6.0.1, sctransform 0.4.3, glmGamPoi 1.26.0 | `tests/pp/test_sc_sctransform_r_oracle.py` |
| SingleR annotation | SingleR 2.16.0, assorthead 1.8.0 | `tests/annotation/test_singler_r_oracle.py` |
| fastMNN integration | batchelor 1.30.0, BiocNeighbors 2.8.0 | `tests/integration/test_fastmnn_r_oracle.py` |
| Slingshot trajectories | pyslingshot 0.2.0, pcurvepy2 0.2.1 | `tests/trajectory/test_slingshot_vendor.py` |
| MetaNeighbor label replicability | pyMN (pyMetaNeighbor 1.0.0, commit 6a2ef10) | `tests/annotation/test_metaneighbor_vendor.py` |
| CellTypist training and annotation | CellTypist 1.7.1 (PyPI wheel) | `tests/annotation/test_celltypist_vendor.py` |
| Seurat FindConservedMarkers min-p | R metap 1.14 | `tests/annotation/test_seurat_marker_tests_r_oracle.py` |
| KEGG download for ORA | requests (standard-library `urllib` now) | `tests/stats/test_overrepresentation_clusterprofiler.py` |

## R for comparison tests only

The comparison tests run when a reference R installation is present
(R 4.6.2 with Seurat 6.0.1 and the packages listed above) and are skipped
otherwise. No analysis function calls R.

| Variable | Effect |
| --- | --- |
| `SCTIDY_RUN_R_ORACLES=1` | Run all opt-in comparison tests |
| `SCTIDY_SKIP_R_ORACLES=1` | Skip every R comparison test (used by CI) |
| `SCTIDY_RUN_NETWORK_TESTS=1` | Run tests that download live KEGG data |
| `SCTIDY_RSCRIPT` | Path to the reference `Rscript` |

Older `SCT_*` variable names are still accepted but deprecated. Some tests read
a fixed reference directory from the development machine; without it they are
skipped. [tests/r_oracle_switch.py](../tests/r_oracle_switch.py) lists every
variable.

## Tested environment

Linux, CPython 3.12.16: NumPy 2.2.6, pandas 2.3.1, SciPy 1.15.2,
AnnData 0.12.0, Scanpy 1.11.3, scikit-misc 0.5.2, umap-learn 0.5.9.post2,
igraph 0.11.9, leidenalg 0.10.2, louvain 0.8.2, Matplotlib 3.10.3, IPython 9.1.0, scvelo 0.3.4,
CellRank 2.3.3, pygpcca 1.0.4, Jinja2 3.0.3.

`pip check` passes in this environment (verified 2026-11-09). The full version
list is [requirements/tested-primary.txt](../requirements/tested-primary.txt);
CI uses [requirements/ci-constraints.txt](../requirements/ci-constraints.txt)
for the same versions.

To record the environment used for an analysis:

```sh
python scripts/validate.py environment --output-dir /path/outside/repo/environment
```

The command reports the interpreter, project packages and `pip check`; it does
not read secrets or the full environment.

## External tools

| Tool | Requirement |
| --- | --- |
| STARsolo | STAR 2.7.11b, a STAR index and an uncompressed whitelist; gzip FASTQ needs `zcat`. A Cell Ranger 2.7.2a STAR is not STARsolo. |
| scDblFinder-style doublets | scikit-learn >= 1.4, xgboost >= 2 (CPU), threadpoolctl; no R or GPU. Verified with scikit-learn 1.7.1 and xgboost 3.4.1. |
| Harmony | Native port; no R. |
| Cell Ranger, Space Ranger, SAW | Run by the user. scTidy only writes plans and imports results. |

A dry run of the FASTQ planners needs no external binary, and the result
readers use only scipy/numpy/pandas/anndata/threadpoolctl.

### RNA velocity and CellRank

The combinations above were verified on small synthetic data (scVelo
stochastic velocity, CellRank deterministic transition, explicit terminal
states). That run does not establish behaviour on real data, other versions,
GPU/PETSc/SLEPc or large-scale performance.

```sh
python -B -m pytest -p no:cacheprovider -q tests/trajectory/test_velocity_analysis.py tests/trajectory/test_cellrank_analysis.py -rs
```
