# Local GSVA

`gsva_analysis.run_gsva` is a thin adapter over GSEApy 1.3.2's native `gseapy.gsva.GSVA` implementation. It runs GSVA, not ssGSEA, and does not call R. R parity against `r_scripts/run_gsva.R` (GSVA 3.0.0) is a tested property of specific configurations; see the R oracle section below.

## Contract

- Input is a genes-by-samples `pandas.DataFrame` with at least two genes and two samples. Both axes must contain nonblank strings, and sample IDs must be unique. Duplicate gene IDs raise an error by default. With `duplicate_genes='first'`, the first row per ID is kept with a warning, as in R `run_gsva.R`. Gene IDs are matched exactly and case-sensitively; uppercase heuristics are disabled. Numeric object values are copied to float64.
- Values must be finite real non-booleans. `kcdf='Gaussian'` is for continuous/log-expression and accepts negative values, as R GSVA does; `kcdf='Poisson'` requires nonnegative integer counts. Negative values are rejected for Poisson before GSEApy, whose Poisson implementation otherwise silently clips them to zero.
- Gene sets are local mappings or GMT paths handled by the shared `_gene_sets` parser. Size bounds apply after exact intersection with the expression gene axis. GSEApy excludes a term containing the entire expression background, so such terms are excluded locally too; if no terms remain, `ValueError` is raised.
- Size bounds default to GSEApy's 15/1000; R `run_gsva.R` (and GSVA `gsvaParam`) default to 1/`Inf`, which `min_gene_set_size=1, max_gene_set_size=math.inf` reproduces. Bounds may be numpy integers.
- `weight`, `mx_diff`, `abs_rnk`, size bounds, `random_seed` (unsigned 64-bit), and `n_jobs` are passed to the native backend; only `n_jobs=1` is supported in this release. Before construction, `weight` is bounded from the actual Rust rank range (`n_genes // 2`) and the largest eligible term: `weight * log(max_rank) + log(max_term_size)` must stay within `log(float64max)`. This prevents the native rank-power term sum from overflowing and silently altering ES. The backend receives `outdir=None`; there is no download, save, AnnData mutation, or fabricated inplace behavior.
- Gaussian mode preflights GSEApy 1.3.2's row standard deviation (`sqrt(sum((mean-x)^2)/(n-1))`) and bandwidth (`sd/4`). Rows whose intermediate squares, variance, or bandwidth underflow/overflow float64 are rejected rather than rescaled.
- Rows with constant values (min equals max, including all-zero rows) are discarded with a warning before scoring, as R GSVA's `.filterGenes` does for dense input (GSVA 2.0.7 and 3.0.0). Gene-set size bounds and the full-background exclusion are applied to the remaining genes. Fewer than two remaining rows raise `ValueError`. Before this rule, constant rows were passed to GSEApy and changed the ES of every gene set (by up to 0.02 in the synthetic oracle), not only of the sets containing them.
- Rows are passed to GSEApy in **reverse** order. GSEApy's Rust ranker gives tied values in earlier rows the lower rank, so reversing the rows reproduces R `colRanks(Z, ties.method="last")`. With few samples, the Gaussian kernel CDF saturates and produces exact ties. Without the reversal these ties changed ES by up to 0.045.
- Returns a copy of GSEApy's native long `res2d` table (`Name`, `Term`, `ES`).

Tests compare Gaussian and Poisson results to direct calls of the installed backend and cover input validation, exact IDs, object conversion, mutation isolation, empty eligibility, and pipeline composition.

## Continuous score comparison

The optional `leave_one_out=True` in `compare_score_conditions` adds a
[`leave_one_out` table](SAMPLE_INFERENCE.md#leave-one-unit-out) to the result.
It recomputes the contrast minus reference mean on the supplied scores
after removing each unit. Paired comparisons retain both measurements
or neither for each pathway. The table records remaining counts in both
arms. Each arm requires two units for inference or one in descriptive
mode. Unsupported comparisons are marked `insufficient_units`. Only the
full analysis fits limma and estimates its shared prior. The working
memory estimate includes the optional pathway-by-unit output.

```python
from sctidy.stats.gsva_analysis import compare_score_conditions
comparison = compare_score_conditions(
    scores, sample_metadata=metadata, condition='condition',
    biological_unit='subject', reference='control', contrast='treated',
    design='paired',
)
statistics = comparison['statistics']
```

Here `scores` is explicitly a sample-level, signed, continuous GSVA score of **pathways × samples**,
not gene expression or cell-level replicates. If it comes from `run_gsva`, you must explicitly use
`long_scores.pivot(index='Term', columns='Name', values='ES')`; the axes are not guessed.
metadata is indexed by sample ID and must have exactly the same set as the score columns (it may be reordered); the condition and biological-unit columns are given explicitly.
IDs are not converted. Literal `'NA'` or `'001'` are not treated as missing or as numbers, and 0 and negative values are valid.
If you read the metadata from a file, set `dtype` and `keep_default_na=False` explicitly yourself so labels are not lost on reading.
There is no automatic log/normalize, the input is not modified, and no files or result databases are written.

- `design='independent'` requires each sample to correspond to a different biological unit, and inference needs at least 2 units per condition; technical replicates are rejected as biological replicates.
- `design='paired'` requires exactly 1 sample per condition for each subject. It uses the fixed-subject design `1 + C(subject) + effect` and needs at least 2 complete subjects. When values are missing within a pathway, only that pathway's complete pairs are kept. Globally missing pairs are not patched silently.
- `reference`/`contrast` are exact condition values. The effect is always **contrast − reference**, the difference of raw score means; it is not a log fold change.
- `descriptive=True` explicitly turns off all inference and allows single-sample conditions; computable means/differences are kept, and t/p/B/BH/df are NA. The default inference mode rejects single-sample conditions globally; pathways with insufficient local support still keep descriptive statistics with NA inference.
- Uses the in-project vendored limma port `sctidy._vendor.limma` (pylimma, GPL-3, see `NOTICE.md`): `lm_fit → contrasts_fit → e_bayes(trend=False, robust=False)`. It no longer depends on inmoose and has no R bridge.
- Pathways are grouped by identical valid-sample masks, and each complete subset gets its own `lm_fit`/`contrasts_fit`. The coefficients, unscaled SE, sigma and residual df of all eligible pathways are then combined and **eBayes runs only once**, sharing the variance prior.
- When local NA makes the residual df differ between pathways, the prior (`df_prior`/`s2_prior`) of the old inmoose 0.8.1 backend does not agree with R limma. The vendored backend agrees with R limma 3.62.2 `eBayes` on the same combined fit (synthetic independent-design NA case: `df_prior=3.73486`, `s2_prior=0.284103`, and the first three moderated t agree to printed precision). So results with local NA change compared with older versions; for the synthetic basic/paired/single cases without NA, the difference between the old and new backends is ≤ 9e-16. This R comparison was a one-off check, not an automatic oracle test.
- Constant/all-zero pathways are not filtered and not forced to NA; the backend's zero-variance offset warning and the real statistics are kept, and the p value may be finite. Pathways that are fully missing or have insufficient support are kept in the results.
- BH uses `statsmodels.stats.multitest.multipletests(method='fdr_bh')` and corrects the family of all **finite raw p** values within a single contrast; NA values are not part of the correction.

A single named dict returns `statistics` (effect, the means of both conditions, residual df, moderated t, p_value, fdr, B),
`support` (number of valid samples, number of valid pairs for paired, eligibility), `design` (the full input design matrix) and
`parameters` (contrast definition, the actual prior, finite BH family size and so on). With local NA the design is rebuilt from the valid mask.
`eligible` means the number of replicates is sufficient; it does not mean significance or that inference was performed. Descriptive mode does not fit.
`max_memory_bytes=512 * 1024 ** 2` (bytes) checks the estimated working memory before dense conversion and the backend; it is not a hard operating-system RSS limit.
Validation notebook: `notebooks/gsva_score_comparison_validation.ipynb`. It uses only clearly labelled synthetic data and does not represent research results.

## R oracle (run_gsva.R, GSVA 3.0.0, limma 4.0.0)

All oracle data are synthetic. R runs in the `SCTIDY_RSCRIPT` environment (R 4.6.2, Bioconductor 3.24).

- `run_gsva` matches R ES within an absolute tolerance of 1e-12 in these cases:
  - Gaussian kernel, with `log_transform` TRUE and FALSE;
  - Poisson kernel, without ties;
  - Gaussian kernel with exact ties (5–6 samples with outliers);
  - Gaussian and Poisson kernels with a constant and an all-zero row (discarded on both sides);
  - `duplicate_genes='first'` (`tests/stats/test_gsva_r_oracle.py`, `tests/stats/test_gsva_groups_r_oracle.py`).
- GSVA 3.0.0 rewrote the R and C layers. On these dense inputs its scores equal GSVA 2.0.7 within the same 1e-12 tolerance; `rowNorm='auto'` selects ECDF for dense input, the previous behaviour. Sparse input, missing values, PLAGE and CLR row normalization changed in 3.0.0 but are outside this adapter.
- Boundary: under the Poisson kernel, *near* ties (gaps below 1e-12, caused by summation-order and `ppois` last-digit differences) can rank differently. In the diagnostic cases ES then differed by 0.006–0.015. This cannot be removed from the adapter.
- GSEApy excludes a term that covers the entire background, and so does this adapter. R behaviour for such terms was not compared.

### Multi-group comparison (`compare_gsva_groups`)

```python
compare_gsva_groups(gsva_scores, sample_metadata, comparisons, *, adjusted_p_value_cutoff=0.05,
                    sample_column='sample_id', groupby='groups_', pathway_column=0)
```

This is a port of R `compare_gsva_scores` (run_gsva.R). Input is in R shape: one pathway column (given by name or 0-based position) followed by sample columns. Extra metadata rows are ignored. Every score sample must appear in the metadata.

**Model:**
- Design is `~0 + group`, with levels in sorted order, and `comparisons` uses the bounded linear contrast grammar from `bulk_limma`.
- The fit is `lmFit → contrasts.fit → eBayes(trend=False, robust=False)`. Variance is pooled across all groups, so a single-sample group is allowed if the residual df is positive.

**Returns:** a dict with `df`, `fit`, `design`, `contrasts` and `sample_metadata`. `df` holds one table per comparison, with the following columns:
- `log_fc`, `ave_expr`, `t`, `p_value`, `fdr` (BH within each contrast; limma `P.Value`/`adj.P.Val`) and `log_odds` (limma `logFC`/`AveExpr`/`B`);
- `term_id` (R `Pathway`) and `regulation` (`up`/`down` when `fdr` is below the cutoff, by the sign of `log_fc`; otherwise `not_significant`), as in `bulk_limma`.

Each table is sorted by B descending with stable ties, matching `topTable(sort.by="B")`.

**Rejected inputs:** NA scores, duplicate pathway IDs, non-identifier group names and rank-deficient designs.

**R comparison:** with three groups (one of size 1) and the contrasts `B-A`, `(B+C)/2-A` and `C-B`, the statistics agree with R within rtol 1e-10. Row order (including tied B), Direction and Significant are identical.

The separate `compare_score_conditions` (two-condition independent/paired design) is unchanged.
