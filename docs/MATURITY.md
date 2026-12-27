# Maturity index and developmental age

`estimate_maturity` places query samples (for example organoids) on a developmental axis, either
from stage gene signatures, from a reference whose donors have known ages (for example fetal
tissue), or from both. `plot_maturity` draws its results and `plot_maturity_heatmap` draws the
estimated ages as a sample x cell type heatmap. `build_maturity_reference` turns a
multi-dataset single-cell reference with donor ages into the pseudobulk reference that
`estimate_maturity` consumes directly.

```python
estimate_maturity(data, *, signatures=None, reference=None, source=None, sample_column=None,
                  cell_type_column=None, reference_source=None, reference_age_column=None,
                  reference_donor_column=None, reference_batch_column=None,
                  reference_cell_type_column=None, cell_type_map=None, celltypes=None,
                  level='cell_type', condition=None, age_unit='days', exclude_genes='default',
                  min_cells=20, min_reference_cells=None, min_coverage=0.5,
                  n_bootstrap=200, random_seed=0, key_added='maturity', overwrite=False,
                  markers=None, mapping_reason=None, similarity=None, support=None, lodo=None,
                  sensitivity_exclude=None)
plot_maturity(result, *, kind='calibration', n_top_genes=20)   # 'calibration', 'estimates', 'samples', 'genes'
sample_clock_sensitivity(data, *, reference, cell_type_map, exclude=(), condition=None,
                        sample_column=None, cell_type_column=None, source=None,
                        reference_source=None, reference_age_column=None,
                        reference_donor_column=None, reference_batch_column=None,
                        reference_cell_type_column=None, age_unit='days', min_cells=20,
                        min_reference_cells=None, min_coverage=0.5, n_bootstrap=200,
                        random_seed=0, key_added='maturity_sensitivity', baseline=None)
plot_maturity_heatmap(result, *, cell_type_order=None, sample_order=None, annotate=True,
                      show_calibration=True, title=None, axis_labels=True, figsize=None,
                      show=True, save=None, dpi=300)   # sample x cell type age heatmap
build_maturity_reference(reference, *, donor_column, age_column=None, donor_ages=None,
                         cell_type_column=None, dataset_column=None, cell_type_map=None,
                         min_cells=20, min_donors=3, species=None, level='cell_type',
                         age_unit='days', source=None)
```

Also available as `sctidy_object.estimate_maturity(...)`,
`sctidy_object.sample_clock_sensitivity(...)`,
`sctidy_object.build_maturity_reference(...)` and from the top-level `sctidy` namespace.

## Usage

```python
import sctidy as st

res = st.estimate_maturity(
    organoids, reference=fetal,
    sample_column='sample', cell_type_column='cell_type',
    reference_age_column='pf_day', reference_donor_column='donor',
    reference_batch_column='dataset', reference_cell_type_column='cell_type',
    cell_type_map={'nephron_progenitor': 'NPC'})
res['estimates']        # one row per query sample x cell type: index, age, interval
res['calibration']      # per cell type: held-out MAE vs baseline, interval width
st.plot_maturity(res)   # held-out reference age vs estimate, per cell type

# Signatures only (no reference): a ranking index without age units.
st.estimate_maturity(organoids, signatures={'early': early_genes, 'late': late_genes},
                     sample_column='sample')

# Reuse the derived clock genes as a signature on another query.
st.estimate_maturity(other, signatures=res['signatures'], sample_column='sample',
                     cell_type_column='cell_type')

# Whole-sample maturity (all cell types summed) beside the cell-type ages.
both = st.estimate_maturity(
    organoids, reference=fetal_ref,
    sample_column='sample', cell_type_column='cell_type',
    reference_age_column='age', reference_donor_column='donor',
    reference_batch_column='dataset', reference_cell_type_column='cell_type',
    level='both')
both['sample_level']['estimates']   # one row per sample: the whole-sample clock
st.plot_maturity(both, kind='samples')   # cell-type ages and whole-sample age per sample
st.plot_maturity_heatmap(both, show=False, save='maturity_heatmap.png')
```

`plot_maturity_heatmap` draws one tile per sample x cell type with its estimated age,
calibrated 90% interval and cell count, plus the whole-sample row and the right-hand
reference-clock note column when the result has them. A `level='both'` result shows the
whole-sample row and the note column; a `level='sample'` result shows only the whole-sample
row; a `level='cell_type'` result shows only the cell-type rows. It needs a result from a run
with a reference (estimated ages) and is display only.

`condition` attaches sample-level experimental labels (`None` uses the sample ids, a mapping or `pandas.Series` maps samples to labels, or an obs column name unique within each sample) as a trailing `condition` column of `estimates` and, for `level='both'`, `sample_level['estimates']`; it does not change the clocks. The returned dict also contains `summary`: `by_cell_type`, `overall`, `by_condition` and `by_condition_overall` tables (all `None` without a reference; the two overall tables are `None` at `level='cell_type'`).

Optional `markers` (marker gene sets per query cell type), `mapping_reason` (mapping notes), `similarity`, `support` and `lodo` (the `estimate_reference_similarity` result and tables) append `mapping` (one row per query cell type with the reference mapping, top-1/top-2 match, mapped rank and score, dataset support and LODO metrics) and `markers` (query and reference marker expression per gene) after `summary`. `sensitivity_exclude` runs `sample_clock_sensitivity` on the same inputs with the current result as `baseline` and appends its dict as `sensitivity`. Each extra key is `None` without the needed inputs.

`sample_clock_sensitivity` repeats the whole-sample clock (`level='sample'`) after
restricting the query to the cell types of `cell_type_map` minus `exclude`, to check how
much a cell type drives the all-cell clock. It returns the `estimate_maturity` result of
that subset plus `warnings`, and with `baseline` (an earlier `level='sample'` or
`level='both'` result) a `comparison` table with the baseline and sensitivity ages per
sample, `delta_age` and descending age ranks.

Both inputs need raw counts. Ensembl version suffixes are stripped before genes are matched.
Ages may be numbers in `age_unit` or week+day strings such as `'12+3'`; each donor must have one
age.

## Building the pseudobulk reference

`build_maturity_reference` sums a single-cell reference (one `AnnData` with a dataset `obs`
column, or a mapping `{dataset_name: AnnData}`) into one pseudobulk count row per
(dataset, donor, cell type) with `level='cell_type'`, or per donor with `level='sample'`
(`cell_type` is then `'all'`). Each unit records `donor, cell_type, dataset, age, n_cells,
total_counts`; `min_cells` drops units with fewer cells, and every retained cell type needs at
least `min_donors` donors (distinct dataset x donor) and 3 distinct ages. Ages come from an
`obs` column or from `donor_ages` (a DataFrame with `donor` and `age`, optional `dataset`, or a
mapping `{donor: age}`); `cell_type_map` merges raw labels (for example stage-merged level 2:
`PT_precursor`/`PT_mature` to `proximal`) and sums their counts and cells. Genes are harmonised
with `update_gene_symbols` when `species` is given, Ensembl versions are removed, and the
result keeps the genes shared by all datasets. The result is accepted directly by
`estimate_maturity(reference=...)` with `reference_source=None`: its `obs['n_cells']` gives the
cell count per unit for the reference threshold (`min_reference_cells`, or `min_cells` when it
is `None`).

```python
fetal_ref = st.build_maturity_reference(
    fetal_cells, donor_column='donor', age_column='pf_day',
    cell_type_column='level2_label', dataset_column='dataset',
    cell_type_map={'PT_precursor': 'proximal', 'PT_mature': 'proximal',
                   'podocyte_precursor': 'podocyte', 'podocyte_mature': 'podocyte'})
```

## Method

1. **Units.** Counts are summed per query sample x cell type and per reference donor x cell type;
   query units with fewer than `min_cells` cells and reference units with fewer than
   `min_reference_cells` cells (`min_cells` when `None`) are dropped. `celltypes` keeps only the
   query cells whose `cell_type_column` label is in the given sequence (both levels). Values are
   log1p(CPM) on the genes shared by query and reference. Units are not downsampled to a common depth; in the fetal-kidney
   validation, thinning to the smallest library made every estimator worse. `level` selects the
   units: `'cell_type'` (the default above), `'sample'` (one unit per query sample and per
   reference donor with all cell types summed, `cell_type` is `'all'`) or `'both'` (the
   cell-type result in the usual keys plus `sample_level`, the whole-sample result). At
   `level='both'` the whole-sample clock and the `sensitivity` refit use the cells retained at
   the cell-type level (cells of units dropped by `min_cells` are excluded). The
   whole-sample age reflects cell composition as well as the maturity of each cell type, so it
   must be read beside the cell-type ages; `sample_level` is a fitted clock, not an average of
   cell-type ages.
2. **Index (every mode).** Each stage's gene set is scored with UCell on the unit's gene ranks and
   expressed as a z-score against `n_bootstrap` random gene sets matched in expression (24 bins).
   Two stages give z(late) - z(early); three or more give the mean stage value weighted by positive
   z. The index ranks units and has no unit of age.
3. **Age clock (with a reference).** For each cell type an elastic net (`l1_ratio` 0.5) regresses
   donor age on the reference units' log1p(CPM), each gene standardised by its reference mean and
   SD. The penalty is chosen by grouped cross-validation over reference datasets
   (`reference_batch_column`; over donors when there are fewer than 3 datasets), which favours
   genes whose age trend holds across studies. Features are the given signature genes, or all
   genes with mean CPM >= 10 minus `exclude_genes` (sex-chromosome, mitochondrial, ribosomal,
   cell-cycle and stress genes by default). Genes with non-zero weight form the derived signature
   (`late` positive, `early` negative weight); they also define the index stages. Predicted ages
   are clipped to the cell type's reference age range and flagged `extrapolated`.
4. **Validation and interval.** The whole fit (candidate genes, penalty, weights) is repeated
   with each reference dataset left out (each donor when there are fewer than 3 datasets), and the
   held-out units are aged. The interval is age +/- the 90% split-conformal quantile of the
   absolute held-out errors, per cell type when it has at least 9 errors, otherwise pooled over
   cell types. `baseline_mae` is the error of always predicting the training mean age.
5. **Warnings.** A cell type whose clock keeps no gene gets the reference mean age and a warning;
   a cell type whose held-out MAE is not at least 10% below `baseline_mae` gets a warning that its
   ages carry little information.

The elastic net was checked against R `glmnet` (same objective with `standardize=FALSE`; ages
scaled to population SD 1 because glmnet rescales the gaussian response internally); coefficients
agree within the solver tolerance (`tests/stats/test_maturity_r_oracle.py`).

## Outputs

| key | content |
| --- | --- |
| `estimates` | per query unit: `unit`, `sample`, `cell_type`, `reference_cell_type`, `n_cells`, `total_counts`, `coverage`, `score_<stage>`, `index`, `dominant_stage`; with a reference also `age`, `age_low`, `age_high`, `extrapolated`, `note` |
| `signatures` | `cell_type`, `stage`, `stage_value`, `sign`, `gene`, `present`, clock `weight` (per reference SD), `reference_rho` (Fisher-combined Spearman with age over datasets with >= 4 donors and >= 3 ages, weighted by n − 3 only where the gene has finite rho; NaN if none qualify); accepted back as `signatures=` |
| `calibration` | per cell type: reference units, datasets, age range, candidate and clock genes, penalty `alpha`, validation basis, `mae`, `baseline_mae`, `median_error`, Spearman overall and within held-out datasets, `interval_half_width`, `interval_scope` |
| `validation` | held-out reference units: `held_out`, `dataset`, `donor`, `age`, `age_estimate`, `error`, `baseline_error`, `extrapolated` |
| `consistency` | `{'pairs', 'samples'}`: age differences between cell types of one sample and whether their absolute values exceed the sum of the two half-widths (`beyond_intervals`); inverse-width weighted sample age; `None` at `level='sample'` |
| `sample_level` | only at `level='both'`: dict with the whole-sample `estimates`, `signatures`, `calibration` and `validation` (a fitted clock, not an average of the cell-type ages); the `query` object also gets `<key>_sample_*` obs columns |
| `query` | new object with obs `<key>_index` and, with a reference, `<key>_age`, `<key>_age_low`, `<key>_age_high`; matrices shared read-only |

`age_low` and `age_high` use the 90% split-conformal quantile of absolute held-out errors.
These bounds are neither standard errors nor independent confidence intervals. The
`beyond_intervals` flags and `1 / (age_high - age_low)` weights for sample summaries
are descriptive diagnostics only; they do not establish statistical significance.

- If either cell type has a nonfinite interval width, `beyond_intervals` is `None`
  and the pair does not contribute to `n_pairs_beyond_intervals`.
- Among cell types with an age estimate, only those with finite, positive widths
  contribute to the weighted mean and SD. If no width qualifies, sample `age` is
  the unweighted mean of all available ages. With fewer than two qualifying widths,
  `age_weighted_sd` is NaN.

Parts that do not apply are `None`. Run parameters are recorded in `query.uns['sctidy']['maturity'][key_added]`.

## Fetal-kidney validation

Reference: 11 public human fetal-kidney datasets harmonised to 8 shared cell types (417 donor x
cell type units, 12,697 genes, ages 38.5-164.5 post-fertilisation days). The function was run with
the reference as both query and reference; the numbers below are the leave-one-dataset-out
`validation` table (351 held-out units, scTidy 0.6.2, 371 s on one thread).

| cell type | units | clock genes | MAE (d) | baseline MAE (d) | Spearman, all | Spearman, within dataset | 90% half-width (d) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| NPC | 49 | 294 | 12.1 | 24.5 | 0.79 | 0.62 | 23.4 |
| endothelium | 45 | 297 | 11.2 | 21.0 | 0.82 | 0.60 | 21.6 |
| immune | 39 | 254 | 21.1 | 21.5 | 0.26 | 0.39 | 43.7 |
| podocyte | 48 | 292 | 13.4 | 21.1 | 0.76 | 0.72 | 25.4 |
| proximal tubule | 46 | 297 | 10.8 | 20.1 | 0.73 | 0.58 | 25.9 |
| stroma | 61 | 363 | 12.5 | 25.8 | 0.83 | 0.62 | 26.5 |
| ureteric epithelium | 44 | 252 | 9.2 | 22.7 | 0.85 | 0.69 | 19.8 |
| urothelium | 19 | 0 | 33.3 | 32.4 | -0.72 | 0.63 | 50.6 |

Over all held-out units: MAE 13.8 d against a baseline of 23.1 d, median absolute error 10.3 d,
90th percentile 32.1 d, Spearman 0.69, 4.3% of units clipped. Mean errors per held-out dataset
ranged from -14.8 d (Hochane 2019) to +18.2 d (Pan 2026): most of the remaining error is an offset
shared by all units of a study. Immune cells and urothelium carry no transferable age signal
(urothelium keeps no clock gene; immune MAE is within 2% of the baseline), and both trigger
warnings.

Method selection on the same leave-one-dataset-out split (development scripts, not shipped):

- matching each unit to age-binned reference profiles by Spearman similarity (the first design)
  gave MAE 27-30 d with no rank agreement, worse than the baseline;
- single signed scores (late minus early genes, 25-400 genes per side) gave MAE 19-21 d;
- ridge regression gave 16.0 d, an elastic net on a 200-gene univariate prescreen 16.1 d;
- the elastic net on all expressed genes gave 13.8 d; varying `l1_ratio` (0.1-0.9), the expression
  cutoff (CPM 1-50) or clipping changed it only within 13.3-14.6 d, so these are fixed rather than
  exposed as parameters.

## Interpretation and limits

- Ages describe resemblance to the reference transcriptome, not elapsed time. They are only as
  good as the reference ages, the cell-type matching (`cell_type_map`) and the closeness of the
  query to the reference studies; organoids lie outside every reference study, so their absolute
  ages carry at least the study-offset error above.
- Differences between samples processed together (one study, one protocol) are more reliable than
  absolute ages; compare `index` or `age` within a study.
- Read `calibration` before using a cell type's ages: when `mae` is close to `baseline_mae`, or the
  interval is wider than the age range of interest, that cell type should not be aged.
- With 8 cell types and 11 datasets the run took about 6 minutes on one thread; time grows with
  the number of reference datasets (one refit per held-out dataset) and cell types.
