# Marker-table KEGG/GO ORA and local gene sets

## Marker-table analysis

```python
from sctidy.stats.overrepresentation import run_overrepresentation_analysis

kegg = run_overrepresentation_analysis(markers, pathway_database="kegg", species="human")
go = run_overrepresentation_analysis(markers, pathway_database="go", species="human",
                                   ontology="BP", simplify_go=True)
```

The marker entry accepts `marker_table, *, pathway_database='kegg', species=None,
log2_fc_cutoff=log2(1.5), adjusted_p_value_cutoff=0.05, top_n=None,
ontology='BP', simplify_go=True, simplify_cutoff=0.7, cluster_column='cluster',
gene_column='gene_id', adjusted_p_value_column='adjusted_p_value', log2_fc_column='avg_log2_fc',
p_value_cutoff=0.05, q_value_cutoff=0.05, min_gene_set_size=10,
max_gene_set_size=500, universe_genes=None`.
`species=None` reads `marker_table.attrs['species']`, which marker and DE tables computed
from an object with a recorded species (`set_species`) carry; it raises when the table has
none, and an explicit species that contradicts it raises. The result records the species
in `attrs['species']`, so `add_enrichment_gene_symbols(species=None)` reads it as well.

Each cluster is processed in first-occurrence order; missing cluster labels are dropped.
Select rows with adjusted p-value strictly below the marker cutoff and absolute
log2FC at least the fold-change cutoff, then take the first `top_n` rows
in their existing order **before** ID mapping, exactly as the R wrapper does.
There is no automatic ranking. SYMBOL-to-ENTREZID mapping reuses the shipped
`gene_annotation_db` snapshot and `convert_gene_ids` validation, inverting its
ENTREZID-to-SYMBOL relation; all distinct mappings are retained and unmapped
symbols dropped. `universe_genes` also contains SYMBOLs, must be nonempty and
nonblank, and fails if wholly unmapped. Results are one new DataFrame with a
`cluster` column; empty results have the same column schema. Inputs are untouched.

KEGG always uses live HTTPS `rest.kegg.jp/link/<org>/pathway`,
`list/pathway/<org>` and `conv/ncbi-geneid/<org>`, following clusterProfiler's
`download_KEGG` path and its ncbi-geneid conversion. Failed/empty/malformed
downloads raise explicit errors; there is no offline fallback. Only in-process
memory caching is used, per organism; a fresh Python process fetches again.
Nothing is written to disk by analysis calls. The display-only `category` and
`subcategory` labels are the A and B levels of the live KEGG BRITE hierarchy
`rest.kegg.jp/get/br:br08901`, fetched once per process when a KEGG result is
nonempty, with the same failure policy. clusterProfiler 4.22 `append_kegg_category`
downloads a table derived from the same hierarchy (`kegg_category.rda` on the YuLab
server) at call time; that file currently misparses 19 prokaryote-only map numbers
(R labels them NA). scTidy ships no KEGG data.
Pathway membership and descriptions always come from the live endpoints.

GO uses `annotations/go_3.24.sqlite`: independent OrgDb 3.24.6 and GO.db 3.24.0
snapshots, with GOALL's ancestor-propagated annotations. All evidence codes are
included; duplicate term/gene pairs across evidence codes collapse, as in
`get_GO_data`. Terms absent from GO.db GOTERM are excluded. Compressed per-term
memberships keep both organisms and all three ontologies in 24,113,152 bytes.
No R or network is needed for GO at runtime. Snapshot provenance includes source
hashes and versions. The snapshot is built by the developer script
`scripts/build_go_annotation_db.py` (source repository only, not in the wheel) from
OrgDb/GO.db SQLite files and the reference export of `benchmarks/ora/export_reference_data.R`.

The statistics follow `enrichit::ora_gson` 0.2.7, the engine behind
clusterProfiler 4.22 `enrichKEGG`/`enrichGO`. The background `N` is all genes
annotated in the selected database/ontology, or their intersection with an
explicit universe; in that case the gene sets are intersected with it too.
`DESize` (`K`) counts the distinct query genes inside the background, so query
genes outside a supplied universe no longer enter the GeneRatio denominator.
Gene sets are size-filtered on their in-background size (inclusive bounds) and
tested with the upper-tail hypergeometric `phyper(Count-1, M, N-M, K)`. Sets with
no query gene are dropped before multiple testing, so BH covers the sets with
`Count >= 1`. The database entry and `enrich_gene_sets` intentionally have
different family definitions.

Output is `term_id, term_description, gene_ratio, bg_ratio, rich_factor, fold_enrichment,
odds_ratio, z_score, p_value, adjusted_p_value, q_value, genes, gene_symbols, overlap, gene_set_size,
query_size, background_size, cluster`. The port computes clusterProfiler's table and renames it once
at the public boundary (`sctidy.stats._ora_stats.PUBLIC_COLUMNS`): `ID`→`term_id`,
`Description`→`term_description`, `GeneRatio`→`gene_ratio`, `BgRatio`→`bg_ratio`,
`geneID`→`genes`, `Count`→`overlap`, `SetSize`→`gene_set_size`, `DESize`→`query_size`,
`UniverseSize`→`background_size`, `ONTOLOGY`→`ontology`; `pvalue`, `p.adjust`, `qvalue`
are `p_value`, `adjusted_p_value`, `q_value`; effect columns `RichFactor`, `FoldEnrichment`,
`oddsRatio`, `zScore` are `rich_factor`, `fold_enrichment`, `odds_ratio`, `z_score`. The R oracle
maps scTidy names back before comparing. `odds_ratio` is Fisher's `k(N-M-K+k)/((K-k)(M-k))` (0 or
Inf for a zero cell, as in R); `gene_set_size`, `query_size` and `background_size` are the
denominators of rich_factor, gene_ratio and bg_ratio. KEGG prepends `category,
subcategory`; GO `ontology='ALL'` prepends `ontology` and uses separate BP/CC/MF
test families and simplify passes. `genes` contains slash-separated ENTREZIDs in
query order. `gene_symbols` is a scTidy column, not part of the clusterProfiler table: the same
IDs labelled by `add_enrichment_gene_symbols` (offline ENTREZID-to-SYMBOL; several symbols for one
ID joined with `;`; an unmapped ID stays verbatim with one `UserWarning`). The R oracle drops it
before comparing. Results sort by raw p (stable) within each cluster/ontology.
Q-values are enrichit's `calculate_qvalue` (qvalue 2.46 smoother, then bootstrap
fallbacks; NA with a warning if every attempt fails), ported in `sctidy._r.qvalue`.
The cutoffs are `as.data.frame` / `get_enriched`: raw p and adjusted p must both be
`<= p_value_cutoff`; the q-value cutoff is applied row by row, and rows whose
q-value is NA bypass it, with R's warning. If no q-value could be estimated the
q-value cutoff is not applied, again with R's warning.

GO simplify uses the GOSemSim 2.40 Wang reference graph (`gotbl`) and its original
edge order, first-path `getSV` propagation, and 3-decimal similarities. As in
`getSV`, relation labels `isa`/`is a`/`is_a` weigh 0.8, `part of`/`part_of` 0.6 and
all others (`regulates`, ...) 0.7. Similarity must be strictly greater than the
cutoff. Selection uses minimum adjusted p, then the largest GO.db ancestor count,
then lexical term order. Removal is simultaneous across neighborhoods, including
terms already nominated for removal; it is not greedy clustering.
`simplify_go=False` skips this step.

Symbol mapping uses the shipped OrgDb 3.24.6 snapshots, the same release as the R
oracle. KEGG changes over time. Python uses SciPy's hypergeometric tail rather than
R's `phyper`. Row indices are pandas indices rather than R term row names. Python
validates arguments more strictly. R sessions with nondefault global options such
as `enrichment_force_universe=TRUE` are outside this API.

R oracle (`benchmarks/ora/run_oracle.R`; R 4.6.2, clusterProfiler 4.22.0, enrichit
0.2.7, GOSemSim 2.40.0, qvalue 2.46.0, OrgDb 3.24.6, GO.db 3.24.0; synthetic markers).
The committed GO tables (human BP all/significant/simplified, explicit universe, MF;
no network) match in row order, IDs, descriptions, ratios, counts, denominators and
ordered `geneID`; p, adjusted p, q, z-score and odds ratio agree to a maximum relative
error of 3e-14 (the fixture's 15 significant digits). The Wang similarity matrix of
40 terms is identical. KEGG is checked only by the opt-in online test
`tests/stats/test_kegg_online_oracle.py` (`SCTIDY_RUN_NETWORK_TESTS=1`): R and Python
each download live KEGG in the same session (human/mouse all and significant, human
explicit universe) and are compared with the same rules; categories are compared
where R's YuLab table has the map number. A KEGG release between the two downloads
can make it fail.
Synthetic fixtures are not evidence of performance on real research data.

## Offline enrichment symbol postprocessing

```python
from sctidy.stats.overrepresentation import add_enrichment_gene_symbols

# run_overrepresentation_analysis already returns gene_symbols. For another table whose
# column is known to hold ENTREZIDs, e.g. an R enrichment table, select it explicitly:
annotated_r = add_enrichment_gene_symbols(
    r_table, species="mouse", gene_id_column="geneID", gene_symbol_column="SYMBOL"
)
```

`add_enrichment_gene_symbols(enrichment_table, *, species=None, gene_id_column="genes", gene_symbol_column="gene_symbols")` returns one DataFrame copy, without changing the input, original columns/dtypes, statistics, row order, index (including duplicates), or attrs. It is a separate display annotation step, not part of ORA/GSEA inference. Use it only when the selected column is explicitly known to contain ENTREZIDs; it never guesses the namespace. Only `'human'` and `'mouse'` are accepted (KEGG codes such as `'hsa'` raise with a suggestion). Mapping uses the shipped offline database through `convert_gene_ids(..., species=organism, from_type="ENTREZID")`; no network, R invocation, download, or save occurs. Missing/unusable databases propagate an error rather than triggering a fallback.

A selected column must contain either tuple/list collections (native ORA output) or slash-separated strings, not both; scalar NA is permitted in either format. Tuple/list output retains the per-row container, ID positions, repeated IDs, and NA elements. Multiple candidate symbols for one ID are joined with `;` in database order. String output joins ID positions with `/`; surrounding whitespace is trimmed as in the R helper, whitespace-only strings become empty strings, and empty slash positions stay empty. Collection IDs are matched exactly, without trimming or numeric coercion; numeric `0` is invalid, while the string `"0"` is queried normally. Original scalar NA remains NA, empty collections remain empty, and empty strings remain empty.

Unmapped nonblank IDs remain verbatim, with one `UserWarning` per call reporting the number of distinct unmapped IDs. Blank collection elements remain unchanged and are not queried. Empty/all-missing/all-empty inputs skip database access. An empty table without the source column receives an empty target column; a nonempty table without it raises `ValueError`. Existing target columns, duplicate columns, hierarchical columns, mixed formats and invalid argument/cell types are rejected before querying. Standard pandas copying does not recursively isolate arbitrary mutable objects inside existing object-dtype cells; this function does not mutate those objects.

## ORA inference

`enrich_gene_sets` performs one one-sided hypergeometric over-representation test over caller-supplied local gene sets. It requires an explicit tested-gene background and exact, case-sensitive IDs; it does not map symbols/Entrez IDs, download KEGG/GO, choose marker genes, simplify GO terms, filter by significance, or save results. Those choices remain explicit upstream/downstream.

```python
from sctidy.stats.overrepresentation import enrich_gene_sets

ora = enrich_gene_sets(
    marker_ids,
    gene_sets=pathways,
    background=tested_gene_ids,
    min_gene_set_size=10,
    max_gene_set_size=500,
)
```

`gene_sets` accepts a mapping of term names to gene ID collections, or a local GMT filepath. Gene-set size is computed after deduplicating IDs and intersecting with the explicit background; `min_gene_set_size` and `max_gene_set_size` are inclusive. Output columns are `term_id, overlap, query_size, gene_set_size, background_size, p_value, fdr, genes`; `genes` is a tuple of matched IDs in query order.

The backend is GSEApy 1.3.2's local hypergeometric kernel. scTidy validates that every query ID is in the explicit background, intersects gene sets with that background, and reports all size-eligible terms. BH correction covers the complete eligible local term family, including zero-overlap terms (p=1), rather than only terms returned by GSEApy's sparse helper. This explicit family definition can differ from R enrichment workflows whose annotated-term universe is supplied by the database. `genes` preserves query order. No significance threshold is applied.

Optional runtime dependencies are declared in `requirements/ora.txt`; analysis never installs them. This local kernel retains its previous behavior under the new name `enrich_gene_sets`; the old local signature is not accepted by `run_overrepresentation_analysis`. Synthetic-only validation does not establish biological validity or database coverage.
