# Tidy verbs on sctidy_object

`sctidy_object` provides dplyr/Seurat-style verbs on cell metadata
(`adata.obs`, the equivalent of Seurat `obj@meta.data`). They are thin wrappers
over pandas (`DataFrame.eval`, column selection) and the existing
`single_cell.subset_by_ids`; no new storage format. Conditions are query strings or
deferred column expressions built from `col` ([below](#column-expressions-col)). The same verbs
chain as methods (`obj.filter(...).mutate(...).count(...)`); they also exist as
functions in `sctidy.core.verbs` for the optional `>>>` pipeline
([core/pipeline.py](../sctidy/core/pipeline.py)).

```python
from sctidy.core.tidy_object import sctidy_object
from sctidy.core.verbs import col_contains, col_starts_with

obj = sctidy_object(adata)
t_cells = obj.filter("celltype == 'T'", "nCount_RNA > 500")
composition = obj.count("sample", "celltype", prop=True)
qc = obj.select("sample", col_starts_with("nCount"), col_contains("percent"))
expr = obj.fetch(["CD3E", "umap_1", "umap_2", "celltype"], layer="lognorm")
```

## R → scTidy cheat sheet

Arguments follow R one to one. Where R takes several values as one argument
with `c(...)`, scTidy takes one Python list `[...]`
(`FetchData(obj, c("CD3E", "MS4A1"))` → `obj.fetch(["CD3E", "MS4A1"])`); where R
takes them as separate arguments (`count(sample, celltype)`), so does scTidy
(`obj.count("sample", "celltype")`).

| R (dplyr / Seurat) | scTidy method | `>>>` pipeline form (optional) |
| --- | --- | --- |
| `obj@meta.data` | `obj.metadata` (alias of `obj.meta`) | – |
| `obj$celltype` | `obj["celltype"]` | – |
| `obj@meta.data %>% filter(celltype == "T", nCount_RNA > 500)` | `obj.filter("celltype == 'T'", "nCount_RNA > 500")` | `obj >>> filter("celltype == 'T'", "nCount_RNA > 500")` |
| `filter(sample %in% keep)` | `obj.filter("sample in @keep")` | `obj >>> filter("sample in @keep")` |
| `filter(!(sample %in% keep))` | `obj.filter("sample not in @keep")` | `obj >>> filter("sample not in @keep")` |
| `arrange(sample, desc(nCount_RNA))` | `obj.arrange("sample", desc("nCount_RNA"))` | `obj >>> arrange("sample", desc("nCount_RNA"))` |
| `subset(obj, subset = nFeature_RNA > 200)` | `obj.subset(cells="nFeature_RNA > 200")` | `obj >>> subset("nFeature_RNA > 200")` |
| `subset(obj, cells = ids, features = genes)` | `obj.subset(cells=ids, features=genes)` | `obj >>> subset(ids, genes)` |
| `select(sample, starts_with("nCount"))` | `obj.select("sample", col_starts_with("nCount"))` | `obj >>> select("sample", col_starts_with("nCount"))` |
| `select(sample, starts_with(c("nCount", "nFeature")))` | `obj.select("sample", col_starts_with(["nCount", "nFeature"]))` | `obj >>> select("sample", col_starts_with(["nCount", "nFeature"]))` |
| `select(-orig.ident, -contains("RNA_snn"))` | `obj.select(drop=["orig_ident", col_contains("RNA_snn")])` | `obj >>> select(drop=["orig_ident", col_contains("RNA_snn")])` |
| `select(celltype, everything())` | `obj.select("celltype", everything())` | `obj >>> select("celltype", everything())` |
| `obj[["RNA"]][[]] %>% select(...)` (feature metadata) | `obj.select_features("gene_symbol", "highly_variable")` | `obj >>> select_features(...)` |
| `mutate(log_umi = log10(nCount_RNA), big = log_umi > 3)` | `obj.mutate(log_umi="log10(nCount_RNA)", big="log_umi > 3")` | `obj >>> mutate(log_umi="log10(nCount_RNA)", big="log_umi > 3")` |
| `mutate(batch = "A")` | `obj.mutate(batch="'A'")` or `obj.mutate(batch=tv.lit("A"))` or `obj.mutate(batch=lambda m: "A")` | same |
| `FetchData(obj, c("CD3E", "umap_1", "celltype"), layer = "data")` | `obj.fetch(["CD3E", "umap_1", "celltype"], layer="data")` | `obj >>> fetch(["CD3E", "umap_1", "celltype"], layer="data")` |
| `count(sample, celltype)` | `obj.count("sample", "celltype")` | `obj >>> count("sample", "celltype")` |
| `count(sample, celltype) %>% group_by(sample) %>% mutate(prop = n / sum(n))` | `obj.count("sample", "celltype", prop=True)` | `obj >>> count("sample", "celltype", prop=True)` |
| `group_by(sample) %>% summarise(mean_umi = mean(nCount_RNA), n = n())` | `obj.group_by("sample").summarise(mean_umi=("nCount_RNA", "mean"), n=("nCount_RNA", "size"))` | `obj >>> group_by("sample") >>> summarise(mean_umi=("nCount_RNA", "mean"))` |
| `group_by(celltype, .drop = FALSE)` | `obj.group_by("celltype", drop_unused=False)` | `obj >>> group_by("celltype", drop_unused=False)` |
| `summarise(total = sum(nCount_RNA))` | `obj.summarise(total=("nCount_RNA", "sum"))` | `obj >>> summarise(total=("nCount_RNA", "sum"))` |
| `summarise(n = n(), .by = sample)` | `obj.summarise(n=tv.n(), by="sample")` | `obj >>> summarise(n=tv.n(), by="sample")` |
| `mutate(n_cells = n(), .by = sample)` | `obj.mutate(n_cells=tv.n(), by="sample")` | `obj >>> mutate(n_cells=tv.n(), by="sample")` |
| `mutate(grade = case_when(score > 4 ~ "high", score > 2 ~ "mid", .default = "low"))` | `obj.mutate(grade=tv.case_when(("score > 4", "high"), ("score > 2", "mid"), default="low"))` | same |
| `mutate(ct = replace_values(ct, "Tc" ~ "T"))` | `obj.mutate(ct=tv.recode(tv.col.ct, {"Tc": "T"}))` | same |
| `mutate(lab = coalesce(lab, "unknown"))` | `obj.mutate(lab=tv.coalesce(tv.col.lab, "unknown"))` | same |
| `mutate(key = str_c(sample, "_", celltype))` | `obj.mutate(key=tv.str_c(tv.col.sample, "_", tv.col.celltype))` | same |
| `slice_max(score, n = 3, with_ties = FALSE, by = cluster)` | `obj.slice_head(3, order_by=desc("score"), by="cluster")` | `obj >>> slice_head(3, order_by=desc("score"), by="cluster")` |
| `slice_sample(n = 100, by = sample)` | `obj.slice_sample(100, by="sample", random_seed=0)` | `obj >>> slice_sample(100, by="sample")` |
| `distinct(sample, .keep_all = TRUE)` | `obj.distinct("sample")` | `obj >>> distinct("sample")` |
| `rename(cell_type = celltype)` | `obj.rename({"celltype": "cell_type"})` | `obj >>> rename({"celltype": "cell_type"})` |
| `left_join(meta, annot, by = "sample")` | `obj.join(annot, by="sample")` | `obj >>> join(annot, by="sample")` |
| `separate_wider_delim(id, "_", names = c("sample", "cond"))` | `obj.separate("id", ["sample", "cond"])` | `obj >>> separate("id", ["sample", "cond"])` |
| `unite(group, sample, cond)` | `obj.unite("group", "sample", "cond")` | `obj >>> unite("group", "sample", "cond")` |
| `bind_rows(list(a = t1, b = t2), .id = "part")` | `tv.bind_rows({"a": t1, "b": t2}, id_column="part")` (DataFrames) | – |
| `pivot_longer(df, c(CD3E, MS4A1), names_to = "gene")` | `tv.pivot_longer(df, ["CD3E", "MS4A1"], names_to="gene")` (DataFrames) | `df >>> pivot_longer(["CD3E", "MS4A1"], names_to="gene")` |
| `pivot_wider(cnt, names_from = celltype, values_from = n, values_fill = 0)` | `tv.pivot_wider(cnt, "celltype", "n", values_fill=0)` (DataFrames) | `cnt >>> pivot_wider("celltype", "n", values_fill=0)` |

`@keep` in the filter rows is a Python variable in the caller's scope (the
`%in% keep` vector), for example `keep = ["s1", "s2"]`; see
[Expressions and `@` variables](#expressions-and--variables).


### Seurat workflow → scTidy

The workflow functions are at the package root (`import sctidy as st`). Each
takes one `sctidy_object`/AnnData or, where marked, the sample dict
`{sample_id: object}` (`sctidy_dict`), and returns a new object; nothing is
changed in place or saved unless asked for. Arguments that name data are
explicit: `source="layer:counts"` (raw counts) or `"layer:lognorm"`
(LogNormalize output) where Seurat uses `layer = "counts"` / `"data"`.

| R (Seurat and friends) | scTidy | Note |
| --- | --- | --- |
| `Read10X()` + `CreateSeuratObject(min.cells = 3, min.features = 200)`, per sample | `st.find_sample_paths("data", platform="10x_chromium").load_samples(platform="10x_chromium")` | sample dict; same feature names, filters and QC columns |
| `readRDS("obj.rds")` | `st.read_sc_object("obj.rds")` | also h5ad and 10x matrices |
| `obj.list[c("A", "B")]` | `samples.pick_sub_dict(["A", "B"])` | still a sample dict |
| `scDblFinder(sce, samples = "sample")` + `subset(singlets)` | `samples.remove_doublets_scdblfinder(library_column='sample_id')` | per sample; or `run_scdblfinder` + `remove_doublets` |
| `PercentageFeatureSet` + MAD thresholds + `subset` | `samples.run_qc_report()["obj_filtered"]` | thresholds per sample, with tables and plots |
| SoupX `load10X` + `autoEstCont` + `adjustCounts` | `filtered.remove_ambient_rna(raw)` | `raw = st.find_sample_paths("data", platform="10x_chromium", matrix="raw").load_samples(platform="10x_chromium", matrix="raw")` |
| `merge(x, y = list(...), add.cell.ids = names)` + `JoinLayers` | inside `st.run_samples_integration(samples, ...)` | union of genes; cells `<sample>_<barcode>` |
| `NormalizeData()` | `st.normalize_log1p(obj, source="layer:counts", route="seurat")` | `layers["lognorm"]` |
| `FindVariableFeatures(nfeatures = 2000)` | `st.select_highly_variable(obj, source="layer:counts", route="seurat", n_top_genes=2000)` | `var["highly_variable"]` |
| `CellCycleScoring()` | `obj.score_cell_cycle(source="layer:lognorm")` | `S_Score`, `G2M_Score`, `Phase` |
| `ScaleData(vars.to.regress = "percent.mt")` | `st.scale_data(obj, source="layer:lognorm", route="seurat", mask_var="highly_variable", vars_to_regress=["pct_mt"])` | `layers["scaled"]` |
| `SCTransform()` | `st.run_sctransform(obj, source="layer:counts")` | |
| `RunPCA()` | `st.run_pca(obj, source="layer:scaled", mask_var="highly_variable")` | `obsm["X_pca"]` |
| `IntegrateLayers(method = HarmonyIntegration)` | `st.run_harmony(obj, batch_column="sample_id", backend="harmony_r")` | `obsm["X_pca_harmony"]` |
| `IntegrateLayers(method = CCAIntegration / RPCAIntegration)` | `st.run_seurat_integration(obj, source=..., batch_column="sample_id", method="cca")` | |
| merge → `NormalizeData` → … → Harmony (`run_seurat_integration.R`) | `samples.run_samples_integration(source="layer:counts")` | one call; `run_cell_cycle=True` adds the cell-cycle step |
| `FindNeighbors()` | `st.build_neighbors(obj, route="seurat", reduction="pca_harmony", dims=30)` | `obsp["snn"]` |
| `FindClusters(resolution = 0.5)` | `st.find_clusters(obj, route="seurat", cluster_method="louvain", resolutions=0.5)` | column `seurat_louvain_res_0_5` (Seurat's default Louvain; the `'sctidy'` workflow default is Leiden, `seurat_leiden_igraph_res_0_5`) |
| `RunUMAP(dims = 1:30)` | `st.run_seurat_umap(obj, reduction="pca_harmony", dims=30)` | `obsm["X_umap"]` |
| `FindNeighbors` + `FindClusters(resolution = seq(0.1, 0.9, 0.1))` + `RunUMAP` (`run_seurat_clustering.R`) | `obj.run_samples_clustering(reduction="pca_harmony", dims=30)` | one call |
| `Idents(obj) <- "seurat_clusters"` | `obj.set_idents("seurat_louvain_res_0_5")` | |
| `FindAllMarkers()` | `st.find_all_markers(obj, source="layer:lognorm", groupby="seurat_louvain_res_0_5")` | DataFrame |
| `SplitObject(obj, split.by = "sample")` | `obj.split_by_sample(sample_column="sample_id")` | list of objects, one per sample |
| `DimPlot()` / `FeaturePlot()` | `prepare_umap(obj, cell_type_column=...).plot_umap()` | `sctidy.plotting.embedding_plotting`; or `obj.prepare_umap(...).plot_umap()` |
| `DotPlot()` | `prepare_dotplot(obj, source="layer:lognorm", cell_type_column=..., features=...).plot_dotplot()` | `sctidy.plotting.dotplot` |
| `saveRDS(obj, "obj.rds")` / `readRDS` | `obj.write_h5ad("obj.h5ad")` / `st.read_sc_object("obj.h5ad")` | the history travels in the file |
| `saveRDS(obj.list, ...)` for a list of samples | `samples.write_h5ad("dir")` / `st.read_h5ad_dict("dir")` | one `.h5ad` per sample in `dir`, plus `sctidy_dict.json` |
| `save(a, b, file = "x.RData")` / `load("x.RData")` | `st.save_session({"a": a, "b": b}, "x.session.gz")` / `s = st.load_session("x.session.gz")` | returns the object: assign it; same environment and own files only |
| `sapply(objs, function(o) o@misc$soupx_rho)` (per-sample values by hand) | `filtered.tidy_records("ambient_rna", keys=["rho"])` | one step record of every sample, `sample_id` column |
| `sessionInfo()` + Methods by hand | `st.methods_text(session=True)` | every recorded call, with versions and references |

The modules behind these names sit in subpackages ordered by import direction (see
[MODULE_LAYERS.md](MODULE_LAYERS.md)): **core** (objects, verbs, history, records) →
**pp**, **plotting**, **integration** → **qc**, **stats**, **clustering**, **annotation**,
**trajectory**, **spatial** → **io**, **regulon** → **fastq**, **communication**,
**workflows**. A module only imports from its own or a lower level.

## Common semantics

- **Non-mutating by default.** Verbs returning objects give a new
  `sctidy_object` whose AnnData has its own obs/var/uns and shares the matrices
  (X, layers, obsm, obsp, raw.X ...) read-only with the input (slot-level sharing:
  writing into a shared matrix raises; replacing a slot is free); the input
  AnnData is not changed. `fetch`, `count`, `summarise`, `obj["col"]` return detached pandas
  objects. `group_by` returns a detached read-only `GroupedFrame`.
- **`inplace=True`** (filter, arrange, select, select_features, mutate, subset,
  slice_head, slice_sample, distinct, rename, join, separate, unite) returns the same wrapper. `select`/`select_features`/`mutate` replace `obs`/`var` of
  the wrapped AnnData. `filter`/`subset`/`arrange` *rebind* the wrapper to the new
  AnnData (same as `filter_qc` on a wrapper); the AnnData object you passed to
  `sctidy_object(...)` is not sliced and stays unchanged.
- **Unknown names** raise `KeyError` with a `did you mean ...?` suggestion
  (case-insensitive match first, then `difflib`). This includes unknown columns
  inside expressions.
- **Function forms** in `sctidy.core.verbs` take the data as first positional
  argument: a `sctidy_object`, or an `AnnData` (wrapped without copying; the
  result is a `sctidy_object`; `inplace=True` is rejected — wrap explicitly).
  `filter`, `arrange`, `select`, `mutate`, `count`, `group_by`, `summarise`,
  `slice_head`, `slice_sample`, `distinct`, `rename`, `join`, `separate` and `unite` also accept
  a plain pandas `DataFrame` and return a `DataFrame` (no `inplace`); this is
  the DataFrame toolkit of scTidy (the former `tidy_table.rename_columns`,
  `mutate_columns`, `arrange_rows` and `distinct_rows` were removed in favour
  of `rename`, `mutate`, `arrange` and `distinct`). `bind_rows`,
  `pivot_longer` and `pivot_wider` take DataFrames only; for an object use
  `obj.meta` or `fetch(...)` first.
  `summarise`/`count`/`slice_head`/`slice_sample` accept a `GroupedFrame`, so
  `obj >>> group_by("sample") >>> summarise(...)` works.
- Names and imports: see [below](#names-and-imports).

## Names and imports

Verb names follow dplyr (`filter`, `select`, `mutate`, …). They cannot clash
with other packages as long as they are called as methods or through the
module:

```python
obj.filter("celltype == 'T'")              # method: always safe

from sctidy.core import verbs as tv             # module prefix, like dplyr::filter
obj >>> tv.filter("celltype == 'T'") >>> tv.count("sample")
```

Importing a verb by its bare name puts it in your namespace:
`from sctidy.core.verbs import filter` (or `import *`) replaces Python's builtin
`filter`, as `library(dplyr)` masks `stats::filter` in R, and a bare `select`
replaces `from numpy import select`. Rename on import if you want short names
(`from sctidy.core.verbs import filter as filter_cells`). `sctidy.core.verbs.__all__`
restricts `import *` to the verbs, the column reference `col`, `desc`, the
value functions (`case_when`, `recode`, `coalesce`, `str_c`, `lit`, `n`), selectors
(`col_contains`, `col_starts_with`, `col_ends_with`, `col_matches`, `everything`), row matchers
(`row_contains`, `row_starts_with`, `row_ends_with`, `row_matches`) and
`Selector`/`GroupedFrame`; it does
not re-export `np`, `pd` or other helpers. The selectors do not clash with
builtins, NumPy or pandas. The verbs are not top-level `sctidy` names.

On a pandas DataFrame the table verbs are also methods (attached once sctidy
and pandas are loaded). The four whose names pandas already uses get an `f_`
prefix, so pandas' own `filter`, `count`, `rename` and `join` are untouched:
`df.f_filter`, `df.f_count`, `df.f_rename`, `df.f_join`. All others keep their
names. Each returns a new DataFrame, so calls chain:

```python
cut = 0.1
markers.f_filter("pct_1 > @cut").arrange(tv.desc("avg_log2FC")).slice_head(10)
markers.group_by("cluster").summarise(n_genes=("gene", "size"))
go.f_filter(tv.row_contains(tv.col.term_description, "kidney"))
```

For a pandas DataFrame, `go.filter(...)` selects labels. Passing a row
expression there can raise a truth-value error involving `.ndim`. Use
`go.f_filter(condition)` or `tv.filter(go, condition)` to evaluate it on rows.

`df.<method>(...)` is exactly `tv.<verb>(df, ...)`, including `@name` lookup
in the caller's scope. `group_by` returns a `GroupedFrame`, which continues
with its own `summarise`, `count` or `ungroup`. Available: `f_filter`,
`f_count`, `f_rename`, `f_join`, `arrange`, `select`, `mutate`, `group_by`,
`summarise`, `distinct`, `slice_head`, `slice_sample`, `separate`, `unite`,
`bind_rows`, `pivot_longer`, `pivot_wider`, `set_group_order`. An existing
pandas attribute of the same name is never replaced (a `UserWarning` names
it); the one exception is `Series.unique`, wrapped as described below. `df.peek(n)` prints the first `n` rows and returns `df` itself, so it can
sit inside a chain (`df.peek().mutate(...).peek(5)`). In Jupyter a cell ending in
`df.peek()` shows only the printed table, not the returned frame a second time.

`df.colnames` and `df.rownames` are read-only properties (no parentheses)
returning the column and row names as lists, like R `colnames`/`rownames`;
the function forms are `tv.colnames(df)` and `tv.rownames(df)`:

```python
obj.metadata.colnames          # ['sample_id', 'nCount_RNA', ...]
samples.get("S1").metadata.rownames[:3]   # first cell IDs
```

Names as lists. Every scTidy shortcut that gives a list is a read-only property
(no parentheses); the one exception is `keys().list()`, kept next to `dict.keys()`:

| R | scTidy | gives |
| --- | --- | --- |
| `colnames(obj)` | `obj.colnames` | cell IDs |
| `rownames(obj)` | `obj.rownames` | feature (gene) IDs |
| `colnames(obj@meta.data)` | `obj.metadata.colnames` | metadata column names |
| `rownames(obj@meta.data)` | `obj.metadata.rownames` | cell IDs (metadata order) |
| `unique(obj$celltype)` | `obj.metadata.celltype.unique.list` or `list(obj.metadata.celltype.unique)` | unique values, order of appearance, NA kept |
| `levels(obj$celltype)` | `obj.metadata.celltype.levels` | categories in their order (unused kept); a non-categorical column gives its sorted unique non-missing values |
| `names(obj.list)` | `samples.names` or `samples.keys().list()` | sample names |

`s.unique()` with parentheses is pandas' own call, unchanged; without parentheses it
behaves as a read-only list (`len`, indexing, `==`, `in`).

Parameters that take several names (features, genes, groups, QC columns, ...) accept
any ordered list-like: a list, tuple, 1-d array, pandas Index, Series (its values,
e.g. `markers["gene"][:10]`) or Categorical, `samples.keys()` and `s.unique`. A bare
string, a set or a dict is rejected (no defined order), as before.

`.type` names the object (read only, no parentheses) on DataFrames,
`sctidy_object` and `sctidy_dict`; `.shape` gives the dimensions as a tuple on
DataFrames (pandas' own `(rows, columns)`) and `sctidy_object`
(`(cells, features)`). Because `df.type` is now a property, read a column
named `type` with `df["type"]`:

```python
obj.type, obj.shape                      # ('sctidy_object', (5000, 33538))
samples.type                             # 'sctidy_dict'
obj.metadata.type, obj.metadata.shape    # ('DataFrame', (5000, 12))
```

## Expressions and `@` variables

Condition and expression strings are evaluated with
`DataFrame.eval(..., engine="python")` on the relevant table (obs for cell
verbs, var for `subset(features=...)`, each group for `summarise`):

- Python syntax: `==`, `!=`, `&`/`and`, `|`/`or`, `~`/`not`, `in`, `not in`
  (instead of `%in%`), math functions such as `log`, `log10`, `sqrt`, and
  Series methods such as `nCount_RNA.mean()`.
- Column names that are not identifiers need backticks: `` "`my.score` < 10" `` (imported Seurat columns already use `_`, for example `pct_mt`).
- `@name` refers to a Python variable in the **caller's scope** (locals, then
  globals of the function that called the verb). Inside a `>>>` pipeline the
  generated stage lambdas are transparent, so `@name` sees the variables of the
  function that wrote the pipeline. An undefined `@name` raises `NameError`.
- Bare strings are always expressions; quote string literals:
  `mutate(batch="'A'")`. In deferred (`col`) expressions use `lit` instead:
  `mutate(batch=tv.lit("A"))` (a bare string there would be read as a column).

## Column expressions (`col`)

`col` builds a deferred expression on columns, as an alternative to query
strings (similar to siuba's `_`, polars' `pl.col`). It is evaluated later on
the table the verb passes in, so Python variables are used directly (no `@`):

```python
import numpy as np
from sctidy.core import verbs as tv

min_umi = 500
obj.filter(tv.col.celltype == 'T', tv.col.nCount_RNA > min_umi)
obj.filter(tv.col('percent.mt') < 10)            # or tv.col['percent.mt']
obj.filter(tv.col.celltype.isin(['T', 'NK']) | tv.col.sample.str.startswith('s1'))
obj.mutate(log_umi=np.log10(tv.col.nCount_RNA))
obj.group_by('sample').summarise(mean_umi=tv.col.nCount_RNA.mean(),
                                 n_t=(tv.col.celltype == 'T').sum())
obj.subset(cells=tv.col.sample == 's1', features=tv.col.highly_variable)
```

- Accepted by `filter`, `subset(cells=..., features=...)`, `mutate` and
  `summarise` (functions, `sctidy_object` methods and `>>>` pipelines).
  `col.name` for identifier names, `col("name")`/`col["name"]` otherwise.
- Supports comparisons, arithmetic, `&`, `|`, `^`, `~`, `abs`, indexing,
  attribute access and Series methods (`.isin`, `.isna`, `.between`,
  `.str.*`, `.mean()`, ...), and NumPy ufuncs (`np.log(col.x)`). Use `&`/`|`/`~`
  with parenthesised comparisons; `and`/`or`/`not`, `in` and iteration raise
  `TypeError`.
- **NA in `filter`/`subset`** follows the query-string rules: the expression
  runs on the nullable view, a comparison with a missing value is NA (also for
  ordered categoricals and datetimes), `isin` is NA for a missing value, and
  NA drops the cell. `col.x.isna()` selects the missing cells for every dtype
  (a query string that mentions an ordered categorical or datetime column
  drops its missing cells even inside `isna()`).
- In `mutate`/`summarise` expressions run on the table itself, like query
  strings there: values are what pandas computes (for example `col.x > 2` is
  `False` where `x` is NaN).
- Prefer the module-qualified `tv.col`: a loop variable such as
  `for col in df.columns:` replaces a bare `from sctidy.core.verbs import col` in
  the same scope, and polars/PySpark also export a `col`.
- **String literals need `lit` inside a computed value.** In
  `mutate(batch="A")` the string is a column expression, so it reads column
  `A`; `tv.lit("A")` marks it as the value instead, as in tidyr
  `mutate(batch = "A")` (query strings quote it: `"batch = 'A'"`). Non-string
  scalars are already literal and pass through `lit` unchanged; a list or
  tuple gives a literal sequence, e.g. `tv.col.sample.isin(tv.lit(keep))`.
  Column expressions and selectors inside `lit` raise `TypeError`.
- Unknown columns raise `KeyError` naming the expression; callables
  (`lambda meta: ...`) keep their existing behaviour.

## Verbs

### `filter(*conditions, drop_levels=False, inplace=False)`

Keep cells for which all conditions are true (conditions are ANDed). A
condition is a query string, a boolean Series indexed by cell (aligned by
index, any order; it must cover exactly the cells), a boolean array with one
value per cell, a [`col` expression](#column-expressions-col), or a callable
`f(meta) -> boolean Series/array` (it receives a detached copy). Results must
be boolean (`bool`, nullable `boolean`, or object booleans).

**NA in a condition drops the cell**, as in dplyr. Query strings are evaluated
on a nullable view of the metadata (float, object and unordered categorical
columns become nullable dtypes), so a comparison with a missing value is NA,
not `False`, and NA propagates through `~`, `&` and `|` as in R:
`"~(nCount_RNA > 450)"`, `"celltype != 'T'"` and `"n != 100"` all drop cells
where the column is missing, exactly like `!(x > 450)` / `x != "T"` in R.
Ordered categoricals and datetime columns keep their dtype (level order and
time comparisons); cells where such a referenced column is missing are
dropped. One deliberate difference from R: `x not in [...]` (and `x in
[...]`) is NA, hence dropped, for missing `x`, whereas R's
`!(x %in% ...)` keeps it; write `"x not in [...] | x.isna()"` to keep missing
values. Nullable-boolean `<NA>` returned by a callable or Series also drops
the cell. Implemented via
`single_cell.subset_by_ids`, so categorical levels (including unused levels) and
ordered flags are preserved, obsm/layers/obsp are sliced, and the
`subset inherits representations ... require reassessment` warning is emitted.
Selecting zero cells raises `ValueError`.

`drop_levels=True` removes the categorical levels no kept cell uses (obs and
var columns; DataFrame input: its categorical columns) and trims the matching
`uns["<column>_colors"]` to the kept levels, so plots and `count` show only
the remaining groups. Kept levels keep their order and the ordered flag. The
default keeps all levels, as R factors do after `filter`.

### `arrange(*keys, na_position="last", inplace=False)`

Reorder cells by keys, like dplyr `arrange`. A key is a column name, a
[`col` expression](#column-expressions-col) (for example `tv.col.label.str.len()`
or `-tv.col.score`) or `desc(key)`; earlier keys take precedence and no keys
keeps the order. Rules follow dplyr 1.1+ (checked against dplyr 1.2.1 in
`tests/core/test_verbs_semantics.py`):

- the sort is stable: ties keep their current order;
- missing values (NA, NaN, NaT; NaN and NA are not distinguished) go last,
  also under `desc`; `na_position="first"` puts them first instead (an
  extension: dplyr has no such option);
- categoricals, ordered or not, sort by level order (R factor levels);
- strings sort by Unicode code point, the same as dplyr's default C locale
  (`"A" < "B" < "_x" < "a" < "b" < "é"`), not by the system locale;
- a column mixing value types (for example numbers and strings) raises
  `TypeError`.

For a `sctidy_object` or AnnData, the cells of X, layers, obsm, obsp and raw are
reordered together, categorical levels (including unused ones) and
`<column>_colors` are kept, and no cells are dropped, so no subset warning is
emitted. `uns` is copied unchanged: results stored there by cell position (for
example Scanpy's `uns["iroot"]`) refer to the old order. DataFrame input
returns a reordered detached `DataFrame`.

### `subset(cells=None, features=None, *, drop_levels=False, invert=False, inplace=False)`

Seurat `subset()`. `cells`: a condition string/`col` expression/callable on obs (as in
`filter`; a single string is always a condition), a list of cell IDs, a selector
(resolved against `obs_names`), or a boolean mask (array or index-aligned Series).
`features`: a list of feature IDs, a selector (resolved against `var_names`),
a condition string/`col` expression/callable on `var` (for example
`"highly_variable"`), or a boolean mask. Original axis order is
kept. Unknown IDs raise `KeyError` with suggestions. `drop_levels` is as in `filter`.

By default (`invert=False`), a selection with no matches raises `ValueError`.
With `invert=True`, each specified axis keeps its complement. For example,
`obj.subset(cells="sample == 's1'", invert=True)` excludes sample `s1` and keeps
all features. Supplying `features` as well excludes the matching features
independently. Repeated IDs count once. No matches keep the whole axis;
matching the whole axis or omitting both selections raises `ValueError`.

### `select(*columns, drop=None, inplace=False)` / `select_features(...)`

Keep only the chosen obs (respectively var) **metadata columns**; cells,
features, X, layers, obsm, obsp and uns are untouched. Arguments are names,
lists of names, or selectors; the result follows the requested order,
de-duplicated. **Exclusion uses `drop=`** (a name, a selector, or a list of
them): `select(drop=...)` starts from all columns, `select(cols..., drop=...)`
removes `drop` from the selection. Python has no unary minus on strings, so
there is no `-col` form. `select()` with neither columns nor `drop` raises.
If the active identities column is removed, `obj.idents` will raise until
`set_idents` is called again.

### Selectors

`col_contains(patterns)`, `col_starts_with(prefixes)`, `col_ends_with(suffixes)` (literal
text), `col_matches(patterns)` (`re.search`) and `everything()`. All take
`ignore_case=True` by default, like tidyselect. Several patterns are one list,
as R `c(...)`: `starts_with(c("nCount", "nFeature"))` is
`col_starts_with(["nCount", "nFeature"])`. Several patterns give the
union; order is by pattern, then table order, de-duplicated. Import them from
`sctidy.core.verbs`.

### `mutate(*, by=None, inplace=False, **columns)`

Add or replace obs columns, evaluated left to right so later columns can use
earlier ones (as in dplyr). Each value is an expression string, a `col`
expression, a callable `f(meta)`, a scalar (broadcast), or an array/Series with one value per cell.
Series are aligned by cell index; a Series whose index is not the same set of
cells raises `ValueError`; arrays of another length raise. Categorical values
keep their levels. Arrays and Series are copied (object cells deep-copied), so
later changes to the input do not reach the result.

`by` (a column name or list, dplyr `.by`) evaluates every value within each
group of these columns: `mutate(n_cells=tv.n(), mean_umi=tv.col.nCount_RNA.mean(),
by="sample")` gives each cell its sample's size and mean. Row order is kept;
a grouping column cannot be overwritten; an expression must give one value
per group or one per row of the group. `by` and `inplace` cannot be used as
new column names.

### `fetch(variables, *, source=None, layer=None, max_values=1000000)`

Seurat `FetchData`: one DataFrame indexed by cell, columns named exactly as
requested and in request order. `variables` is one name or a list of names, as
R `vars = c(...)`: `obj.fetch(["CD3E", "umap_1"])`. Each variable is resolved as:

- an **obs column**;
- a **feature** of the expression source (`var_names`, or `raw.var_names` for
  `source="raw"`), read through `get_expression` and densified (guarded by
  `max_values = n_cells * n_features`). `source` is `"X"`, `"layer:<key>"` or
  `"raw"`; `layer="counts"` is shorthand for `source="layer:counts"`. Without
  either, the registered default source (`set_default_source`) is used; requesting
  features with no source raises;
- an **embedding component** `<reduction>_<k>` (k is 1-based) with the
  lowercase reduction name used everywhere in scTidy (`reduction='umap'`):
  obsm keys without the `X_` prefix, lowercased, plus names registered in
  `uns['sctidy']['reductions']` (which take precedence). So `umap_1` →
  `obsm['X_umap'][:, 0]` and `pca_3` → `obsm['X_pca'][:, 2]`. Seurat-style
  `UMAP_1` and storage-style `X_umap_1` raise `ValueError` naming the column
  to use (`umap_1`); there is no `PC_k` shortcut (use `pca_k`). An
  out-of-range component, or a name matching several obsm keys (for example
  both `X_umap` and `X_UMAP`, neither registered), raises `ValueError`.

A name matching more than one kind (for example an obs column that is also a
gene, or an obs column `umap_1` next to `obsm['X_umap']`) raises `ValueError`
asking to disambiguate with a prefix: `"obs:NAME"`, `"feature:NAME"` or
`"embedding:NAME"`. The output column drops the prefix; two variables with the
same output name raise. Selectors are resolved against obs columns and feature
names (obs first); overlapping matches are de-duplicated. Unknown names raise
`KeyError` with suggestions.

### `count(*columns, prop=False, sort=False, name="n", drop_unused=True)`

Cells per combination of obs columns, as dplyr `count()`: a DataFrame with the
grouping columns and `n`, one row per combination, ordered by group (category
order for categorical columns, sorted values otherwise; NA last). NA values
form their own group. `sort=True` orders by `n` descending (stable). Grouping
columns keep their categorical dtype.

`prop=True` adds `prop = n / sum(n)` **within groups given by all but the last
column**, so `count("sample", "celltype", prop=True)` gives the cell-type
composition of each sample (proportions sum to 1 per sample). With one column
it is the overall proportion. `drop_unused=True` (default) keeps only observed
combinations; `drop_unused=False` adds every combination of categorical levels
with `n = 0` (non-categorical columns only have observed values; NA
combinations only where observed). A parent group with zero cells has
`prop = NaN`.

### `group_by(*columns, drop_unused=True)` and `summarise(*, by=None, **aggregations)`

`group_by` returns a `GroupedFrame` (detached copy of the metadata) with
`.summarise(**aggs)`, `.count(prop=False, sort=False, name="n")`, `.ungroup()`,
`.groups` and `.data`. Groups follow the same rules as `count`
(`drop_unused=False` keeps empty level combinations). Each aggregation is:

- a tuple `("column", func)` where `func` is a pandas Series aggregation name
  (`"mean"`, `"median"`, `"sum"`, `"size"`, `"nunique"`, ...) or a callable on
  the column;
- a callable `f(group_df) -> scalar`;
- an expression string evaluated on the group, for example
  `"nCount_RNA.sum() * @scale"`;
- a `col` expression evaluated on the group, for example `col.nCount_RNA.sum()`.

Each aggregation must give one value per group. `obj.summarise(...)` (or
`summarise(df, ...)`) summarises all cells into one row;
`summarise(..., by="sample")` is the same as
`group_by("sample").summarise(...)` (observed groups only). Passing `by` with a
`GroupedFrame` raises. Results are plain
pandas DataFrames with grouping columns followed by the aggregations. Empty
groups get the aggregation of an empty table (for example `size` 0, `mean`
NaN).

## Value functions

Used inside `mutate`, `summarise` and `filter` (they return deferred
expressions evaluated on the table, or on each group with `by`).

### `case_when(*cases, default=None)`

Each case is `(condition, value)`; the first true condition gives the value,
rows where no case applies get `default` (NA unless given; pass
`default=tv.col.x` to keep the existing `x`). Conditions follow the `filter`
rules (query string with `@name` from the caller, `col` expression, boolean
vector or callable); a comparison with a missing value is not true, so the
row moves on to the next case, as in dplyr. Values are scalars, `col`
expressions or vectors. String results are categorical with levels in case
order, then `default`, so `count` and plots keep that order; if every value
is the same categorical column type, that type is kept. Mixing value types
(strings with numbers, numbers with booleans, ...) raises `TypeError`.

### `recode(x, mapping, *, unmatched="keep", check_keys=True)`

Replace the values of column expression `x` with `{old: new}`; `None` as the
new value sets NA. `unmatched` decides values without a mapping: `"keep"`
(dplyr `replace_values`), `"na"` (dplyr `recode_values` without `default`) or
`"error"`. Missing values stay missing (use `coalesce` to fill them); a NA key
raises. A key that occurs nowhere in the column (for categoricals: is not a
level) raises `KeyError` with a suggestion, which catches typos such as
`"Tcell"` for `"T cell"`; `check_keys=False` allows such keys. Categorical
columns stay categorical: levels are renamed in place, several old levels
mapped to one new value merge into the position of the first, and the
ordered flag is kept.

### `coalesce(*values)`

The first non-missing value per row across `col` expressions, scalars or
vectors (dplyr `coalesce`). The result is categorical only when an input is
categorical (levels: the union, in input order); plain strings stay strings.
Mixing value types raises `TypeError`.

### `str_c(*values, sep="")`

Join values row-wise into strings (stringr `str_c`): a missing part gives NA;
other values are converted with `str()`. Use `coalesce` first to treat NA as
text.

### `row_contains(x, *patterns)`, `row_starts_with`, `row_ends_with`, `row_matches`

Per-row text tests with the selector rules applied to values instead of column
names (stringr `str_detect`/`str_starts`/`str_ends`): literal text, regex for
`row_matches`, several patterns give OR, `ignore_case=True` by default. Values
are compared as `str(value)`; a missing value gives NA, which `filter` drops
(also under `~`). Example: `obj.filter(tv.row_starts_with(tv.col.gene, "MT-"))`.

### `n()`

The number of rows: per group with `by` or `group_by`, otherwise of the table.

## Row and table verbs

### `slice_head(n=None, *, prop=None, by=None, order_by=None, inplace=False)`

The first `n` rows (default 1) or the first `floor(prop * size)` rows per
group of `by` (or of a `GroupedFrame`), after ordering by `order_by` (the keys
of `arrange`: a name, `col` expression, `desc(...)` or a list). One function
covers dplyr `slice_head`, `slice_max` and `slice_min`:
`slice_head(3, order_by=desc("score"), by="cluster")` is
`slice_max(score, n = 3, with_ties = FALSE, by = cluster)`. Ties never add
rows; missing `order_by` values go last. A group with fewer rows gives all of
them. DataFrame results come group by group (groups in order of first
appearance, as dplyr `.by`); objects keep their cell order. Selecting no
cells from an object raises.

### `slice_sample(n=None, *, prop=None, by=None, replace=False, random_seed=0, inplace=False)`

Random `n` (default 1) or `prop` rows per group, drawn with
`numpy.random.default_rng(random_seed)`, so a seed gives the same rows on
every run. Without `replace` a group gives at most all of its rows (`prop`
must be at most 1); with `replace=True` (DataFrames only) rows can repeat and
`prop` may exceed 1. Objects keep their cell order and refuse `replace=True`
because a cell cannot occur twice.

### `distinct(*columns, keep="first", inplace=False)`

Rows whose `columns` (default: all) are not repeated; all columns are kept
(dplyr `distinct(..., .keep_all = TRUE)`). `keep="last"` keeps the last
occurrence, `keep=False` drops every repeated row (rows that occur once).
Missing values compare equal.

### `rename(mapping, *, inplace=False)`

Rename columns with `{"old": "new"}`. Unknown old names raise `KeyError` with
a suggestion; a result with duplicate names raises. On objects the registered
idents column (`uns["sctidy"]["defaults"]["idents"]`) and
`uns["<old>_colors"]` follow the rename.

### `join(y, by, *, how="left", relationship="many-to-one", suffix=None, inplace=False)`

Join table `y` (a DataFrame) by key columns: `by` is a name, a list of names,
or `{"x_column": "y_column"}`. `how` is `"left"`, `"inner"`, `"full"`,
`"semi"` (rows of `data` with a match, no new columns) or `"anti"` (rows
without a match). Rules chosen to avoid silent errors:

- missing keys never match (dplyr `na_matches = "never"`);
- key types must agree (strings with categoricals are fine; strings against
  numbers raise `TypeError`);
- `relationship` is checked: the default `"many-to-one"` raises when a key
  occurs twice in `y` (which would duplicate rows of `data`); `"one-to-one"`,
  `"one-to-many"` and `"many-to-many"` are also available;
- non-key columns present in both tables raise unless `suffix=("_x", "_y")`;
- left, inner, semi and anti keep the row index of `data` (inner and
  many-to-many results can repeat it); `full` returns a new `RangeIndex`, with
  unmatched `y` rows last. Key columns keep the dtype of `data` (a categorical
  key gains the `y`-only values as new levels).

Objects take `how="left"` with `"many-to-one"` or `"one-to-one"` only: the
cells and their order never change; cells without a match get NA in the new
columns. Use `semi`/`anti` on `obj.meta` and then `subset` to filter cells.

### `separate(column, into, *, sep="_", too_few="error", too_many="error", remove=True, inplace=False)`

Split the text column `column` at `sep` into the columns named in `into`
(tidyr `separate_wider_delim`). `sep` is matched literally, so `sep="."`
splits `ENSG1.5` (tidyr's older `separate` treats it as a regular expression).
`None` in `into` skips a piece: `separate("barcode", ["barcode", None], sep="-")`.
A value that splits into fewer pieces than `into` raises unless
`too_few="align_start"` (missing pieces become NA); more pieces raise unless
`too_many="drop"` (extra pieces are dropped) or `"merge"` (the rest stays in
the last column). Missing values give NA in every new column. A categorical
column gives categorical columns whose levels follow the original level order
(only levels in use are split); other columns give strings. The new columns
take the place of `column`; `remove=False` keeps `column` and puts them after
it (tidyr puts the kept column last). New names may not repeat existing
columns, except `column` itself when it is removed. Non-text columns raise
`TypeError`.

### `unite(column, *columns, sep="_", remove=True, skip_na=False, inplace=False)`

Join `columns` (names or selectors) into the text column `column`, converting
values to text (`1.0` gives `"1.0"`). A missing value gives NA (tidyr writes
the string `"NA"`); `skip_na=True` joins the values present (tidyr
`na.rm = TRUE`) and gives NA when all are missing (tidyr: `""`). The new
column takes the place of the leftmost joined column; `remove=False` keeps the
joined columns. `column` may reuse a joined column's name when that column is
removed; any other existing name raises. On objects, removing the registered
idents column raises (change idents first, or pass `remove=False`).

## Reshaping (DataFrames only)

These three functions build new tables, so they take pandas DataFrames only;
an object raises `TypeError` that points to `obj.meta` or `fetch(...)`.

### `bind_rows(*tables, id_column=None, ignore_index=False)`

Stack tables (DataFrames, or one list or dict of them). Columns are the union
in order of first appearance; a column missing from a table is NA there
(integer and boolean columns become nullable `Int64`/`boolean` when that
happens). Value kinds must agree per column: numbers with strings raise
`TypeError` instead of turning into `object`. Categorical levels are united in
order of appearance (strings join a categorical as new levels); ordered
categoricals with different levels raise. `id_column` adds a categorical first
column naming the source table (dict keys, otherwise `"1"`, `"2"`, …). Row
labels are kept and must be unique (cell barcodes from two samples often
collide); duplicates raise with a hint to pass `ignore_index=True`, which
gives a new `RangeIndex`.

### `pivot_longer(data, /, columns, *, names_to="name", values_to="value", index_to=None, drop_na=False)`

Turn `columns` (names or selectors such as `col_matches(...)`) into rows: one row
per original row and column, in row-major order as tidyr. `columns` is one
name or selector, or one list of them, as R `cols = c(...)`
(`pivot_longer(df, ["CD3E", "MS4A1"])`). The other columns
are repeated; `names_to` is a categorical with the pivoted columns as levels
in their order. The result has a `RangeIndex`; `index_to="cell"` keeps the
original row labels as a column. Pivoted columns must share a value kind.
`drop_na=True` drops rows whose value is missing (tidyr `values_drop_na`).

### `pivot_wider(data, /, names_from, values_from, *, id_columns=None, values_fill=None, names_sep="_")`

The reverse: one row per combination of `id_columns` (default: all columns
not in `names_from`/`values_from`), in order of first appearance, and one new
column per value of `names_from`. Column order: a categorical `names_from`
follows its level order (observed levels only), like tidyr
`names_sort = TRUE`; other columns follow first appearance (tidyr default).
With several `names_from` columns the names are joined with `names_sep` and
ordered by the first column, then the next. Several `values_from` give
`<value>_<name>` columns. A combination occurring twice raises (summarise
first) and missing values in `names_from` raise. `values_fill` (a scalar or
`{value_column: fill}`) fills absent combinations; its type must match the
column, and integer columns stay `int64` when no NA remains.

## Pipeline example

```python
from sctidy.core.pipeline import exec_pipeline

exec_pipeline('''
from sctidy.core import verbs as tv
min_umi = 500
composition = obj >>> tv.filter("nCount_RNA > @min_umi") >>> tv.count("sample", "celltype", prop=True)
depth = (obj >>> tv.mutate(log_umi="log10(nCount_RNA)")
             >>> tv.group_by("sample") >>> tv.summarise(mean_log_umi=("log_umi", "mean")))
''', {'obj': obj})
```

Tests: [tests/core/test_tidy_verbs.py](../tests/core/test_tidy_verbs.py) (synthetic data only).
