# Native CellChat communication core

`sc_cellchat` is a bounded native Python core, not full CellChat. Equations are
adapted from [CellChat modeling.R](https://github.com/jinworks/CellChat/blob/623f48f7bb0ddf3b317055d1581150fcc5fad4e3/R/modeling.R)
at commit `623f48f7bb0ddf3b317055d1581150fcc5fad4e3` (GPL-3), i.e. CellChat 2.2.0.
It is validated against CellChat 2.2.0.9001 at commit
`75253cd0c9e68410e6e721a6d3a0419a1d7e358f`, the single CellChat installed in the
R 4.6.2 / Bioconductor 3.24 reference environment (installed from that commit's
tarball, so DESCRIPTION has no RemoteSha; the commit is recorded in the
environment lock). Of the ported functions only `triMean` differs between the two
commits (`collapse::fquantile` at 75253cd, `stats::quantile` type 7 at 623f48f,
which is what the port computes; both are type 7 and agree to rounding, inside the
oracle's rtol 1e-12) besides the `computeCommunProb` permutation loop
(`my.sapply` → `sapply`, execution only); the selection functions in
`utilities.R`/`database.R` are byte-identical, and the exported CellChatDB
human/mouse tables are byte-identical between the two installs.
The exact upstream source, full upstream license, attribution and SHA-256 manifest
are bundled in `licenses/cellchat/` and wheel data under
`share/sctidy/licenses/cellchat/`. No CellChat database is bundled or downloaded.

## API and inputs

```python
from sctidy.communication.cellchat import infer_cellchat_communication
result = infer_cellchat_communication(
    data, source="X", groupby="cell_type", species="human", resource=resource,
    n_boot=100, random_seed=1, aggregator="triMean", kh=0.5, hill_n=1,
    threshold=0.05, max_memory_bytes=512 * 1024 ** 2,
)
```

`data` is an in-memory AnnData or an object whose
`.adata` is one. Backed objects are rejected. `source` is `X`, `raw`, or
`layer:<key>`; it must already be registered with
`data.uns['sctidy']['sources'][source]['kind']` equal to `normalized` or
`log1p_normalized`. Registration is a caller declaration, not a normalization
operation. Values must be finite, nonnegative real expression; cells and selected
source genes need unique nonblank string IDs. Labels in `obs[groupby]` must be
nonmissing nonblank strings, with at least two observed groups.

`species` must explicitly be `human` or `mouse`. This is a declaration only:
it does not validate gene nomenclature, resource provenance or species compatibility.
The caller must curate a scientifically appropriate resource subset and align IDs.

### Flattened resource schema

Supply a pandas DataFrame with unique columns and these nonblank string fields:

| Field | Meaning |
| --- | --- |
| `interaction_id` | Unique interaction identifier |
| `ligand`, `receptor` | Gene ID, or display ID when subunits override it |
| `pathway_name` | Caller-assigned pathway label |
| `ligand_subunits`, `receptor_subunits` | Optional actual gene IDs; nonempty lists override the respective ligand/receptor field |
| `agonist`, `antagonist` | Optional actual modifier gene IDs |
| `co_A_receptor`, `co_I_receptor` | Optional actual activating/inhibitory co-receptor gene IDs |

Optional fields accept pipe-delimited strings or one-dimensional lists/tuples/arrays;
empty/missing entries mean no components. **Cofactor fields contain actual genes,
not native CellChat DB cofactor IDs.** This is a custom flattened schema, not a
native CellChat DB import format. Unknown columns, duplicate/invalid components,
missing required identifiers and absent expression genes are errors, not silently
filtered. `validate_resource(resource)` returns a normalized copy.
`flatten_cellchat_db(database, pathways=..., genes=...)` builds this table from an
imported native database: complexes become their subunits, cofactor IDs their member
genes, and interactions with an unmeasured ligand or receptor gene are dropped.

## Computation and statistical boundaries

All expression is scaled by the global maximum of **all genes in the selected
source**, even genes outside the resource. R reference comparisons must align this
source with the R caller's `data.signaling`; a different gene universe can change
scores. Needed genes alone are then densified for computation. Aggregation uses
`triMean` (quartiles weighted 1:2:1) or explicitly `mean`. Complexes use geometric
means; Hill mass action uses positive `kh` and `hill_n`, with co-receptor and
agonist/antagonist modifiers. Population weighting is on by default, as in the
reference script `run_cellchat.R` (CellChat's own `computeCommunProb` default is
`population.size = FALSE`); `population_size=False` leaves scores unweighted.

The null permutes cell labels while preserving group sizes. Raw `p_value` is the
fraction of permutation scores **strictly greater than** the observed score,
without a plus-one correction or FDR adjustment. Observed zero scores get p=1;
nonzero observed scores can have p=0. Resolution is `1/nboot`; zero means no
exceedances among the sampled permutations, not a true null probability of zero.
With default n_boot=100 the resolution is 0.01; Monte Carlo uncertainty remains.
NumPy RNG differs from R, so matching an R seed does **not** reproduce R's
permutations. The live R oracle (`tests/communication/test_sc_cellchat_r_oracle.py`, CellChat
2.2.0) checks probabilities, averages, pathway sums and network summaries at rtol
1e-12; with R's permutation matrix injected in place of NumPy's generator the
p-values are identical, and with NumPy's own stream they agree within a predeclared
Monte Carlo bound.

Interaction `significant` and network summaries use `p_value < threshold`, whereas
pathway sums use `p_value <= threshold`; both summaries require positive scores.
The implementation returns complete source–target–interaction/pathway grids,
including zeros, rather than R's possible omission of zero pathways/isolate rows.
Groups retain first-observed order. These are cell-label, **not patient-level or
biological-replicate**, inferences; cell counts do not replace independent samples.

## Outputs, cost and non-goals

The function returns one dictionary, assigned to the single variable `result`:
`interactions` (IDs, source, target, pathway, prob, p_value, significant), `pathways`
(source, target, pathway_name, summed prob), `network` (source, target, count,
weight), `group_sizes` (group, n_cells), and `provenance` (source, declared species,
parameters, pinned upstream commit and inference unit).
`summarize_cellchat_pathways(result)` and `summarize_cellchat_network(result)`
return copies of their tables. Input expression, metadata and resource are preserved;
nothing is automatically saved to files or written into AnnData.

`plot_cellchat_communication_dotplot(result)` accepts this dictionary directly. It
plots the `interactions` rows with `significant` true (prob > 0 and p below the
inference `threshold`, the rows `CellChat::subsetCommunication()` returns by default),
with `interaction_id` as the interaction label and `p_value` as the p-value. The column
arguments must then keep their defaults; to choose columns or rows, pass a table instead.

Runtime grows with nboot, interactions, cells and group pairs. A full cells × nboot
integer permutation plan is allocated, with temporary plan copies; result grids
also grow quadratically in groups. `max_memory_bytes` (bytes) checks a conservative planned
incremental allocation before densification, not a hard process RSS limit; existing
inputs and runtime overhead still need headroom. Increasing nboot improves Monte
Carlo resolution but increases time and permutation memory.

No spatial modeling, PPI projection, plotting, centrality, NMF or pattern analysis
is provided. Existing `population_size` and `min_cells_per_group` options are
preserved; the native import/selection branch below is deliberately bounded. This does
not reproduce the entire CellChat preprocessing/selection pipeline or justify
causal communication claims. No real-data validation is claimed here.

## Runnable synthetic example

From the source checkout: `python examples/cellchat_core.py` (use your configured
scTidy environment). For an installed/extracted module, import
`examples/cellchat_core.py` with that module already on the Python import path.
The fixture includes flattened receptor subunits and a cofactor gene; it is not
curated biology. The example asserts input preservation and assigns the function's
single dictionary return to `result`.

## Official native database import and useful selection

```python
from sctidy.communication.cellchat import import_cellchat_db, select_cellchat_resource, infer_cellchat_native
metadata = dict(species='human', package_version='2.2.0',
    source_commit='623f48f7bb0ddf3b317055d1581150fcc5fad4e3',
    schema='CellChatDB-2.2.0-native', database_version='CellChatDB v1+v2',
    provenance='Describe your exact official export and file origin here')
database = import_cellchat_db(species='human', metadata=metadata,
    tables={'interaction': interaction, 'complex': complex_table,
            'cofactor': cofactor, 'geneInfo': gene_info})
selection = select_cellchat_resource(data, database=database, source='X',
    groupby='cell_type', species='human', min_pct=0, log_fc_cutoff=0,
    p_value_cutoff=0.05, only_pos=True, variable_both=True,
    do_fast=False, design='one-versus-rest', max_memory_bytes=512 * 1024 ** 2)
result = infer_cellchat_native(data, selection=selection, source='X',
    groupby='cell_type', species='human', n_boot=100)
```

Alternatively use `directory='/explicit/export'` **instead of** `tables`: exactly
`interaction.tsv`, `complex.tsv`, `cofactor.tsv`, `geneInfo.tsv`, tab-separated,
quoted strings, first column native row IDs (R `write.table(..., sep='\\t',
col.names=NA)` format). Empty component slots are empty strings, not NA. All native
columns, indices, annotation/evidence/pathways, and caller provenance are retained
in independent unfiltered tables. File inputs additionally return SHA-256 values.
No download/save/normalization, R analysis backend, symbol guessing or ID mapping
occurs. R export is explicit test/source preparation only; no RDS reader dependency
was added. Full official resources are **not redistributed**: package GPL-3 was
inspected but separate DB/third-party curation permissions remain unresolved.

Only the inspected 2.2.0 schema, source commit above and declared mixed
`CellChatDB v1+v2` release are supported (individual rows may be v1 or v2).
Unknown schema/version and species mismatch reject. All native table IDs must be
unique nonblank strings; `interaction_name` must equal its row ID; geneInfo Symbol
is unique. Missing genes in complexes/cofactors or dangling interaction references
reject, including unused rows. Repeated subunit values in official human complexes
are preserved on import (RA-ALDH1A1 and Ach-CHAT_SLC10A4), but their computation is
explicitly unsupported rather than deduplicated or silently reweighted. Numerical
annotations are not used to infer symbols. This is not a generic future-version
parser; pinned metadata is a caller declaration, not authentication of data origin.

Selection follows **installed** `subsetData`, `extractGene`,
`identifyOverExpressedGenes(do.DE=TRUE, do.fast=FALSE, group.dataset=NULL)` and
`identifyOverExpressedInteractions`. Selection and the communication core are
both adapted from 623f48f (CellChat 2.2.0; downloaded source parsed, not executed,
against the then-installed function bodies) and are validated against the
installed 75253cd (2.2.0.9001) of the R 4.6.2 reference environment: the selection
functions are identical at both commits, and in the compute core only triMean's
quantile call (collapse::fquantile versus stats::quantile type 7) and the
bootstrap sapply wrapper differ. The metadata declaration below stays
`package_version='2.2.0'` / `source_commit=623f48f` (the adapted source); the DB
tables exported by either commit are identical.

Only declared **natural log1p normalized** expression is supported for selection.
The signaling universe is every available gene referenced by the full DB's LR
complexes or cofactor groups, not just selected LR genes. At least three available
signaling genes and two nonempty observed string-labelled groups are required.
For each group versus every remaining cell: detection is expression >0, proportions
rounded to 3 decimals; max detection must be strictly > min_pct. Fold change is
`log(mean(expm1(x_in))+1) - log(mean(expm1(x_out))+1)` (natural log, stable
log-mean-exp implementation). Positive FC (or absolute FC with only_pos=False)
must be strictly > log_fc_cutoff (a natural-log threshold, not log2; CellChat `thresh.fc`). Only passing genes receive a two-sided Wilcoxon
rank-sum test, matching R defaults: exact if both sample counts <50 with no pooled
ties; otherwise tie-adjusted normal approximation with continuity correction.
Constant pooled values yield NA, not artificial p=1. Bonferroni uses the entire
available signaling-gene count; **raw** p < p_value_cutoff selects, not adjusted p.
Fast/presto, dataset contrasts, paired/batch/covariate designs and alternative test
backends are unsupported and rejected, not parsed without implementation.
Cell labels are not independent patient replication or evidence of causation.

A complex is eligible only if **all** subunits exist on the signaling axis; at least
one subunit selected makes the complex variable. variable_both=True requires both
LR sides variable; False requires both available and either variable. Cofactors
do not themselves gate LR selection in pinned source. They remain native group
references in `selected_interactions`; computation intersects each group's members
with signaling genes, as pinned source does (missing modifier members are omitted,
empty group is neutral). This differs from missing LR complex members, which reject
eligibility. The score path uses geometric means for LR complexes and products of
per-gene cofactor factors **after** cell-group aggregation, not a Hill function of
a multi-gene average. Actual official TGFB complex plus multi-gene cofactor scores
were checked against installed R computeCommunProb and independent arithmetic.

The selection dictionary contains unfiltered `database`, `selected_interactions`,
`selected_genes`, `signaling_genes`, all-group `gene_evidence` (raw/adjusted p, FC,
detection, selected flag/reason), selected `markers`, `interaction_audit`, counts
and provenance; no expression copy. Evidence includes untested NA rows and reasons.
Per-gene processing avoids full expression densification; budget checks include
work/results, not a hard RSS ceiling. Native inference scales by **all available
DB signaling genes**, preserving the flattened API's historical all-source scaling
unchanged. Native inference checks source/groupby, cells/labels and signaling axes;
if expression changes under identical axes the caller must rerun selection.
The bridge budgets its signaling slice; base inference separately budgets tensors.
It returns the existing one-result dict with native DB/selection provenance.

Runnable synthetic example (requires explicit user-supplied export; not bundled):
`python -B /path/to/scTidy/examples/cellchat_db_selection.py --source-checkout --db-dir /explicit/export`.
`--source-checkout` explicitly bootstraps the source module. Without that flag,
imports must resolve from an installed package/import path; the example does not
install the project to conceal this boundary. No full CellChat, full-repository,
research-data, PPI/network-analysis or spatial compatibility is claimed.
