# From annotation to sample-level inference

After QC, doublet handling and cell annotation, keep the non-negative integer counts for all genes (not normalized, log, scaled or integrated expression, and not HVG only). Samples/independent subjects are the unit of inference; cells are not biological replicates.

1. Call `summarize_composition` with the existing cell object, the annotations and a sample table that covers all cells. First look at the celltype support, `n_cells`, denominator and proportion of each sample. The composition summary is a descriptive result and gives no differential-abundance significance. Selecting some groups does not redefine the denominator: `all` includes unlabelled cells, and `labeled` includes only labelled cells; `missing='drop'` only excludes the category counts of NA labels. A measured sample in which a type is not seen gives zero, and an empty sample gives an NA proportion; do not confuse the two.
2. Call `aggregate_pseudobulk` on the same counts object with an explicit `source='layer:counts'` (or an X/raw confirmed to be counts), summing by sample×celltype. Check the real support and `included` in `pb.uns['sctidy']['pseudobulk']['support']`. Combinations that are unobserved or below `min_cells` do not produce fake zero pseudobulk rows. Insufficient real celltype support cannot be used to conclude that the cell type is biologically absent.
3. Extract the sample table from the target group that is actually included, and use `check_sample_design` to check replicate units, conditions, covariates and pairing. The full original sample table cannot replace the actual support of the target group. Full rank and the interface's hard minimum do not mean the design is scientifically valid.
4. Choose a DE backend that matches the study design, and give group, counts source, reference and contrast explicitly. `min_samples` is the number of samples needed by each gene's count filter; it is not the number of replicates per condition and does not guarantee scientific power.

## Two separate entry points

- [Independent-sample DE](../examples/pseudobulk_de_workflow.ipynb): 4 independent donors per condition, 8 in total, with balanced batch included explicitly; `run_pseudobulk_de` does not add donor as a fixed effect automatically.
- [Fully paired DE](../examples/paired_pseudobulk_de_workflow.ipynb): 6 patients, each with a control and a treated sample; `run_pseudobulk_de(..., design_mode='subject_fixed_effect')` uses subject fixed effects + condition, and does not automatically drop missing pairs, merge technical replicates or fill gaps.
- [Original sample-level example](../examples/sample_level_workflow.ipynb): keeps cases with NA labels, unobserved combinations, planned/empty samples and a real zero library. The descriptive support table does not mean all these inputs can go into DE; do not send this branch directly to DE.

Both DE examples reuse the original synthetic data, sample table and existing backends; T/B are demonstration groups, not a validation on real cell types. The order is counts → composition → pseudobulk → target-group design → independent or paired DE. Nothing is saved automatically, and there is no overall workflow wrapper. The original seed and artificial effects are not used to chase significance, and they do not guarantee every random behaviour of the backends.

## How to read the results

Results keep the full source feature axis in its original order. For `passed_filter=False`, the six statistic columns are real NaN. NA from Cook's/independent filtering or from tests that cannot be estimated is kept as is: it is not filled with zero, and rows are not dropped by significance. `log2_fold_change` is contrast/reference, that is treated/control in the examples; a positive value means higher in treated. The BH/FDR scope is only the set that the current group and contrast backend can test and that passes independent filtering; there is no unified correction across groups. `attrs` is convenience metadata, not a permanent audit; for real use, record the source, design and versions separately.

## Leave one unit out

Set `leave_one_out=True` to check whether the direction or size of an
effect depends on one unit. The option defaults to false. The two model
functions return a dict containing the original DataFrame under `result`
and a second table under `leave_one_out`. Marker consistency keeps its
`detail` and `summary` tables and adds `leave_one_out`. Score and spatial
comparisons likewise add this key to their existing dicts. The transition
summary places the original `ClusterTransitions` under `result`.

| Function | Unit omitted | Effect compared |
| --- | --- | --- |
| `summarize_marker_consistency` | Each observed `sample_column` value. Supply donor IDs for donor-level summaries. | Equal-weight mean of eligible within-unit target minus background detection fractions per fixed cluster and gene. No marker discovery is repeated. |
| `run_sample_differential_abundance` | Each `biological_unit` after empty-denominator exclusions | Condition coefficient on the arcsine square-root scale, with the original sample proportions and a rebuilt model. |
| `run_pseudobulk_de` | Each `biological_unit` in the selected group | Log2 fold change after repeating the design, filtering, normalization and selected native DESeq2 or edgeR QL fit. |
| [`summarize_cluster_transitions`](CLUSTREE_OVERLAY.md) | Each observed `sample_column` value | Outgoing and incoming proportions of the same intersection. The `measure` column identifies the denominator. These unsigned proportions have no reversal flag. |
| [`compare_score_conditions`](GSVA.md) | Each `biological_unit` | Contrast minus reference difference on fixed scores, using complete pairs within a pathway when paired. |
| [`compare_spatial_neighborhoods`](SPATIAL_NEIGHBORHOOD_STATISTICS.md) | All libraries for one `patient_column` value | Refit the patient coefficient on fixed library residual fractions. |

Both models remove paired observations together. The cost can reach one
additional fit per unit. The table has one row per omitted unit and marker
pair, declared group or source feature. `run_pseudobulk_design_de` with a
user-supplied contrast has no automatic deletion mode.

`omitted_unit` identifies the deletion. `n_units_remaining` counts retained
units, including ineligible ones for markers. Use `n_eligible_remaining`
for the marker denominator. `effect_change` equals `effect_without_unit`
minus `full_effect`. `direction_reversed` is true for opposite signs when
both magnitudes exceed 100 times float64 machine epsilon. It is missing
when either effect is unavailable. This tolerance covers roundoff only.
Inspect the effect sizes even when the sign changes.

Check `full_status` and `status` before interpreting a comparison.

| Status | Interpretation |
| --- | --- |
| `ok` | A finite effect is available. The p-value or adjusted p-value can still be missing. |
| `no_eligible_units` | No unit meets the marker target and background cell thresholds. |
| `empty_source`, `empty_target` | The cluster defining this proportion disappeared after deletion. |
| `undefined_patient_effect` | A required patient-level spatial residual is missing. |
| `insufficient_units`, `rank_deficient`, `no_residual_df` | Too few independent units or complete pairs, confounded columns or a saturated design. |
| `unit_leverage` | A sample has leverage one and HC3 uncertainty is undefined. |
| `constant_proportion`, `zero_residual_variance`, `unestimable_uncertainty` | The abundance model cannot evaluate this group. |
| `min_samples_exceeded`, `all_filtered`, `empty_filtered_library` | The remaining samples cannot meet the DESeq2 count threshold, no genes pass, or filtering leaves an empty library. |
| `filtered`, `nonfinite_effect` | The feature failed the count filter or has no finite fitted effect. |

Invalid full designs and unexpected backend failures still raise errors.
These overlapping subsets give a sensitivity diagnostic. They provide no
extra independent replicates, pooled p-values or automatic rule for dropping
donors. See the [synthetic reversal](CAPABILITY_EVIDENCE.md#donor-sensitivity).

### Export a diagnostic record

All six functions attach a JSON-compatible record to the comparison
table. Inspect the original result before subsetting or joining it.

```python
import json
from pathlib import Path
from sctidy.clustering.cluster_plots import summarize_cluster_transitions

out = summarize_cluster_transitions(adata, sample_column="donor", leave_one_out=True)
changes = out["leave_one_out"]
record = changes.attrs["audit"]
print(record["support"], record["deletion_status"])
Path("donor-audit.json").write_text(
    json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
)
```

The record contains the schema and package versions, function, input
source or role, unit column, parameters, support, exclusions, status
counts and interpretation limits. Status counts refer to comparison rows.
For signed effects, compare `n_reversals` with `n_comparable`. Upstream
spatial settings are included only when present on the input table.
The record describes the original call. It cannot identify the input
file or reconstruct missing preprocessing history. Exclusion lists may
contain sample IDs. Check them before sharing. CSV drops table attributes.
Export the JSON separately when durable provenance is needed.

## Compare deletions across analyses

Use `summarize_unit_sensitivity` when several analyses share donor IDs.
Each input is the full result of one of the six calls above with
`leave_one_out=True`, or its complete `leave_one_out` DataFrame.
Keep the audit metadata intact. Align IDs before running the analyses.
Matching labels alone cannot establish that two cohorts share donors.

```python
from sctidy.stats.sample_analysis import summarize_unit_sensitivity

runs = {"markers": marker_result, "scores": score_result, "spatial": spatial_result}
report = summarize_unit_sensitivity(
    runs, unit_columns={"markers": "donor", "scores": "donor", "spatial": "patient"}
)
shared = report["summary"].query("n_flagged_methods >= 2")
for hit in report["events"].itertuples():
    original = runs[hit.analysis]["leave_one_out"].iloc[hit.row_position]
    print(hit.analysis, hit.omitted_unit, hit.event, original.to_dict())
```

The default requires identical unit column names. The explicit mapping
above confirms the original column names for one shared ID system. It
does not translate identifiers. Text and numeric IDs cannot be mixed.
Keep the original row order when looking up events.

- `summary` covers the union of units, in first-seen order. A method is
  a distinct scTidy source function. Two runs of one function, even with
  different backends, count as two analyses and one method. A missing
  `multiple_methods` flag means fewer than two methods had comparable effects.
- `detail` has one row per unit and analysis. `absent` means that the unit
  was outside that analysis. `unavailable` means that no target had two
  finite estimates. Otherwise check `n_comparable`, `n_unavailable` and
  `n_flagged` together. A finite effect can lack a valid standard error.
- `events` records signed reversals and losses of a positive cluster
  proportion to exactly zero. Each edge direction has its own denominator.
  Losing both proportions may produce two rows. A vanished denominator
  gives an unavailable comparison.

Set `min_abs_change={"scores": 0.2}` to require an absolute change of at
least 0.2 score units for a score reversal. This example leaves the other
analyses at zero. Choose thresholds in each analysis's own units. Large
changes without a reversal or loss appear in `max_abs_change` only.
The summary audit records all thresholds and source records. No new
p-value is computed. More targets give more chances to observe a reversal,
and analyses may share preprocessing, measurements and biological samples.
Inspect the events before drawing conclusions about any donor.

In a [matched synthetic stress test](CAPABILITY_EVIDENCE.md#donor-stress-tests),
the default rule flagged at least one donor in 3 of 200 unmodified
draws with one target per method and 199 of 200 with 16 targets per
method. Check the number of targets, choose meaningful effect thresholds
before reviewing donor identities and report sensitivity to those choices.
Inspect the two original targets and the available donor counts. A
`multiple_methods` flag alone does not justify excluding a donor.

## Compare against control panels

Use this option when you can generate independent, unperturbed panels
that reproduce your study design. Each panel is one complete run of all
the analyses on the same set of donors within that run. Preserve the
dependence between methods and targets. Fix the targets, scales and review
threshold before looking at donor identities. Keep the observed data out
of the controls. Repeating one control gives no additional information.

```python
from sctidy.stats.sample_analysis import calibrate_unit_sensitivity, summarize_unit_sensitivity

# control_runs yields a fresh {"markers": ..., "scores": ...} for every control.
ref = calibrate_unit_sensitivity(control_runs, scales={"markers": 0.05, "scores": 0.25})
report = summarize_unit_sensitivity({"markers": marker_result, "scores": score_result},
                                    reference=ref)
review = report["summary"].query("reference_tail <= 0.05")
```

The scales in this example describe a five percentage point change in
marker detection difference and a 0.25 unit change in score contrast.
They are divisors. No raw events are removed. Supply either `reference`
or `min_abs_change` for a given call. The original `multiple_methods`
flag and the source positions in `events` remain available for review.

1. For each donor, divide each absolute reversal or lost proportion by
   its analysis scale. For each distinct method retain its largest value,
   including all runs of that method. A comparable method with no event
   contributes zero.
2. `joint_change` is the second largest of these method values. At least
   two methods must reach that magnitude. With fewer than two comparable
   methods the joint change and tail are missing.
3. Each control contributes the maximum joint change across its donors.
   With `B` controls and `k` maxima at least as large as the observed
   donor's joint change, `reference_tail = (1 + k) / (1 + B)`. Ties count.
   At least 19 controls are needed to reach 0.05. With 199 controls the
   smallest possible tail is 0.005.

The function accepts a generator and retains one maximum per control.
Keep the reference DataFrame and its audit attributes together. The
checks cover analysis names, source functions, effects, recorded settings,
target identities, target-specific availability and recorded counts after
deletion. Score comparisons, pseudobulk, abundance and spatial contrasts
also check a digest of the condition and covariate rows grouped by unit.
Donor names and input order can differ. Changing arm sizes or pair structure
can change the reference distribution. Regenerate older deletion tables
and references before using this check. Matching metadata cannot verify
independence, how the subjects were sampled or whether the noise levels agree.

The rank interpretation requires the observed panel under the control
scenario and the control panels to be exchangeable. It compares a donor
with a whole-panel maximum. It provides no donor-specific probability
of a data error or false discovery guarantee under mixed perturbations.
Review the [held-out comparison](CAPABILITY_EVIDENCE.md#held-out-control-panels)
for the sensitivity and the cost of each choice.

Several influential donors can mask one another in single deletions.
In a [two-donor simulation](CAPABILITY_EVIDENCE.md#sensitivity-to-the-control-distribution),
only four of 200 perturbed donor appearances were flagged. A negative
screen does not establish robustness to joint deletion. A positive
screen calls for inspecting the underlying comparisons.

## Next steps (not implemented here)

The next direction for the identified gaps is ORA / preranked GSEA → signature scoring candidates. Trajectories, SCENIC and cell communication each need their own suitable backend, inputs and validation boundaries. This module does not specify or implement those algorithms and does not imply that a general interface exists.
