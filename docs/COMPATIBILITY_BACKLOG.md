# Compatibility backlog from real public data

Problems met when the default workflow of the README ("Run it", workflow `sctidy`) was applied to
processed public data sets, with the workaround used and the proposed change. The common design:
detect what the input already states, record and print each decision, raise with the candidates
when the input is ambiguous, and never guess what the data cannot tell (such as the chemistry).
Each item states whether it is implemented.

Source of the items: fetal-kidney public data (GEO h5ad/matrix exports of 10x, Singleron, Drop-seq,
snRNA 10x and sci-RNA-seq3 data; scTidy 177a0b9, 2026-12-15).

## 1. No load_samples equivalent for data already in memory

**Seen.** Public data usually arrive as one processed AnnData with a sample column, not as one
Cell Ranger folder per sample. `load_samples` only reads folders. Building the same
`{sample_id: sctidy_object}` by hand needed four steps that `load_samples` does internally, and
each missing one failed later in the chain:

- `remove_doublets_scdblfinder` raised `KeyError: "<sample>: obs column 'sample_id' not found"`
  (the default `library_column='sample_id'` is written by `load_samples`, and the keys of the
  `sctidy_dict` are not used as a fallback);
- `run_qc_report` raised `The following columns are missing from obs: nFeature_RNA, nCount_RNA,
  pct_mt` (written by the 10x reader and `add_qc_metrics`);
- the `min_features=200`, `min_cells=3` defaults of `load_samples` had to be repeated;
- gene names had to be rebuilt as the 10x reader makes them (symbol, `NA` -> ID, R
  `make.unique`, `_` -> `-`, Gene Expression features only), which needs the private
  `sctidy.io.object_io._r_make_unique`.

**Workaround.** An external script repeats these steps around `create_sc_object`.

**Implemented.** `load_samples` also takes one AnnData, `sctidy_object` or `.h5ad` path. It
finds the integer counts (registered source, `layers['counts']`, count/UMI layers, `raw`, `X`),
the sample column (`split_by`, or the finest sample-like obs column nested in all the others),
the gene symbols (`gene_symbol_column`, or a symbol column when `var_names` are Ensembl IDs) and,
with `platform='auto'`, the CELLxGENE `obs['assay']`; it prints the decisions and stores them in
`uns['sctidy']['import']`. A test checks that 10x folders and the same data as one AnnData give
identical objects; on the fetal-kidney data it reproduces the hand-built objects (Huang
GSE276813 identical; Menon and Lindstrom differ only in 7 names with `_`, which the automatic
route turns into `-` as the 10x reader does).

## 2. Symbol conversion ignores the symbols the data already carry

**Seen.** `convert_gene_ids_to_symbol(species='human')` on a GRCh38 Cell Ranger feature set
(38,806 IDs) left 13,233 IDs unmapped and 212 ambiguous. All mitochondrial genes (`MT-ND6`,
`MT-CO2`, ...) and many lncRNA/clone names (`AC008894.3`, `CHMP1B-AS1`) stayed as Ensembl IDs,
although the data's own `gene_symbol` column had them. Consequences: `add_qc_metrics` warned
`no feature ID matches '^MT-'` and fell back to `var['gene_symbol']` (pct_mt was still correct),
but later name-based rules do not see these genes (for example the `MT-` part of
`qc_gene_pattern` in `find_all_cluster_markers`), and `MT-TV` was selected as a variable gene
under its Ensembl ID.

**Workaround.** Use the data's own symbol column with the 10x naming rule (item 1).

**Proposed.** Let `convert_gene_ids_to_symbol` take the symbols from a `var` column when given
(`symbol_column=`, falling back to the offline database only for missing values), and check
whether the offline snapshot lacks the mitochondrial genome and GENCODE-only genes; report the
unmapped count by biotype in `uns['gene_id_renaming']`.

## 3. QC metrics are not computed when absent

**Seen.** `run_qc_report` requires `nCount_RNA`, `nFeature_RNA` and `pct_mt`; the error names the
columns but not how to make them. `run_samples_integration` already computes `pct_mt` when it
is missing.

**Proposed.** Either compute the three columns from the registered counts when absent (recorded
in the report) or extend the error with the call that creates them
(`add_qc_metrics(source='layer:counts')` plus the count columns).

## 4. Doublet rate for non-10x chemistries

**Seen.** `remove_doublets_scdblfinder` uses the 10x heuristic
(`0.008 * n_cells / 1000`) for every library and warns `other chemistry requires explicit
expected_doublet_rate`. Singleron, Drop-seq, Microwell-seq, snRNA 10x and combinatorial
indexing (sci-RNA-seq3) have different doublet rates, and a processed data set often keeps only
part of the loaded cells, so `n_cells` no longer reflects the loading.

**Proposed.** A `platform=` argument (or a per-platform table) that sets the documented default
rate, recorded in the scoring audit; keep the explicit `expected_doublet_rate` as the override.

## 5. Gene-name harmonisation across studies

**Seen.** Joining studies annotated with different references (hg19 RefSeq symbols, GRCh38
Ensembl with symbols, CELLxGENE `feature_name`) on symbols kept 14,929 shared genes of
22,794-45,633 per study; part of the loss is renamed symbols (HGNC previous/alias symbols), not
absent genes.

**Proposed.** An offline helper that maps previous and alias symbols to current HGNC symbols
before a cross-study join, reporting each change, usable by `run_metaneighbor` input preparation
and by sample integration.

## 6. Repeated and unconditional doublet warnings

**Seen.** On a `sctidy_dict`, `remove_doublets_scdblfinder` emits two warnings for every
library: the 10x-rate warning of item 4 and `remove_doublets inherits induced graphs and
representations; reassess old analysis results`. The second one is issued unconditionally,
also for freshly loaded objects that have no graph, embedding or clustering yet (the normal
position of the step in the default workflow). With 10 libraries this gives 20 warnings that
carry two messages.

**Proposed.** Warn about inherited results only when `obsp`, `obsm` or clustering columns are
present, and emit each message once per call with the affected sample names.
