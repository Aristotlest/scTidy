"""Marker-table KEGG/GO ORA and explicit local gene-set enrichment."""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path
import warnings

import pandas as pd

from sctidy.core._species import kegg_code, require_species, table_species
from sctidy._utils.paths import SKIP_PACKAGE_FRAMES
from sctidy.core._threads import single_threaded
from sctidy.core._api_utils import check_retired_stat_columns

_RESULT_COLUMNS = [
    "term_id",
    "overlap",
    "query_size",
    "gene_set_size",
    "background_size",
    "p_value",
    "fdr",
    "genes",
]


@single_threaded
def add_enrichment_gene_symbols(
    enrichment_table,
    *,
    species=None,
    gene_id_column="genes",
    gene_symbol_column="gene_symbols",
) -> pd.DataFrame:
    """Return a copy annotated with offline ENTREZID-to-SYMBOL mappings.

    A column must contain tuple/list ID collections or slash-separated strings,
    never both. Collection outputs retain each row's tuple/list container and
    every ID position (including repeats and missing values). String outputs
    use slash separators and trim whitespace as in the R helper. Candidates for
    one ID are joined with semicolons in database order. Unmapped IDs remain
    verbatim with one UserWarning per call. Empty inputs do not query the DB.
    Statistics, row order, index, original columns and attrs are preserved.
    ``species`` is 'human' or 'mouse'; ``None`` reads the table's
    ``attrs['species']`` (set by ``run_overrepresentation_analysis``). IDs are
    ENTREZIDs, so no feature-name species check applies.

    Parameters
    ----------
    enrichment_table : required
        DataFrame with unique flat columns.
    species : default None
        ``'human'`` or ``'mouse'``. ``None`` reads ``enrichment_table.attrs['species']`` (set by
        ``run_overrepresentation_analysis``) and raises when it is absent; an explicit value that
        contradicts it raises.
    gene_id_column : default 'genes'
        Column of ENTREZID collections (tuple/list) or slash-separated strings, not mixed; NA
        allowed.
    gene_symbol_column : default 'gene_symbols'
        Name of the new symbol column; must not already exist.

    Returns
    -------
    DataFrame copy with the added ``gene_symbol_column``.

    Examples
    --------
    >>> from sctidy.stats.overrepresentation import add_enrichment_gene_symbols
    >>> ora_with_symbols = add_enrichment_gene_symbols(ora_table, species='human', gene_id_column='genes')
    """
    if not isinstance(enrichment_table, pd.DataFrame):
        raise TypeError("enrichment_table must be a pandas DataFrame.")
    species = table_species(species, enrichment_table, caller='add_enrichment_gene_symbols',
                            required=True)
    for name, value in (("gene_id_column", gene_id_column), ("gene_symbol_column", gene_symbol_column)):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a nonblank column name.")
    if not enrichment_table.columns.is_unique:
        raise ValueError("enrichment_table must not contain duplicate columns.")
    if isinstance(enrichment_table.columns, pd.MultiIndex):
        raise ValueError("enrichment_table must have flat columns.")
    if gene_symbol_column in enrichment_table.columns:
        raise ValueError("gene_symbol_column already exists; choose a new column name.")
    if gene_id_column not in enrichment_table.columns and len(enrichment_table):
        raise ValueError(f"Missing gene ID column: {gene_id_column!r}.")

    def is_missing(value):
        return pd.api.types.is_scalar(value) and bool(pd.isna(value))

    values = enrichment_table[gene_id_column].tolist() if gene_id_column in enrichment_table else []
    parts = []
    mode = None
    ids = {}
    for value in values:
        if is_missing(value):
            parts.append(None)
            continue
        if isinstance(value, str):
            kind = "string"
            row = [item.strip() for item in value.split("/")] if value.strip() else []
        elif isinstance(value, (tuple, list)):
            kind = "collection"
            row = list(value)
        else:
            raise TypeError("gene_id_column must contain tuple/list collections or strings, with optional NA.")
        if mode is not None and kind != mode:
            raise ValueError("gene_id_column must not mix collection and string formats.")
        mode = kind
        for identifier in row:
            if is_missing(identifier):
                continue
            if not isinstance(identifier, str):
                raise TypeError("Gene IDs must be strings or NA; numeric IDs are not coerced.")
            if identifier.strip():
                ids.setdefault(identifier, None)
        parts.append(row)

    symbols = {}
    if ids:
        from sctidy.core.gene_annotation_db import convert_gene_ids

        mapped = convert_gene_ids(list(ids), species=species, from_type="ENTREZID")
        for identifier, symbol in mapped["gene_symbol"].items():
            if not is_missing(symbol) and symbol.strip():
                candidates = symbols.setdefault(identifier, [])
                if symbol not in candidates:
                    candidates.append(symbol)
        missing_count = len(ids.keys() - symbols.keys())
        if missing_count:
            warnings.warn(
                f"{missing_count} ENTREZID(s) unmapped; retained verbatim in {gene_symbol_column}.",
                UserWarning,
                skip_file_prefixes=SKIP_PACKAGE_FRAMES,
            )

    annotated = []
    for value, row in zip(values, parts):
        if row is None:
            annotated.append(value)
            continue
        labels = [";".join(symbols[identifier]) if isinstance(identifier, str) and identifier in symbols
                  else identifier for identifier in row]
        if isinstance(value, str):
            annotated.append("/".join(labels))
        else:
            annotated.append(tuple(labels) if isinstance(value, tuple) else labels)
    result = enrichment_table.copy(deep=True)
    # Assign positionally: duplicate row labels must not trigger index alignment.
    result[gene_symbol_column] = pd.array(annotated, dtype=object)
    return result


def _id_list(values, name: str, *, allow_empty: bool = False) -> list[str]:
    if isinstance(values, (str, bytes, Mapping, pd.DataFrame)) or not isinstance(values, Iterable):
        raise TypeError(f"{name} must be an iterable of gene ID strings.")
    result = list(values)
    if not allow_empty and not result:
        raise ValueError(f"{name} must not be empty.")
    if any(not isinstance(value, str) for value in result):
        raise TypeError(f"{name} entries must be strings.")
    if any(not value.strip() for value in result):
        raise ValueError(f"{name} entries must not be blank.")
    return list(dict.fromkeys(result))


def _size_bounds(minimum, maximum) -> tuple[int, int | float]:
    """Validated (min, max) gene-set size bounds; integers (numpy too), ``max`` may be ``inf``."""
    import math
    import numbers
    import numpy as np

    if isinstance(minimum, (bool, np.bool_)) or not isinstance(minimum, numbers.Integral) or minimum < 1:
        raise ValueError("min_gene_set_size must be a positive integer.")
    infinite = isinstance(maximum, numbers.Real) and not isinstance(maximum, (bool, np.bool_)) and maximum == math.inf
    if not infinite and (isinstance(maximum, (bool, np.bool_)) or not isinstance(maximum, numbers.Integral)
                         or maximum < minimum):
        raise ValueError("max_gene_set_size must be an integer >= min_gene_set_size, or math.inf.")
    return int(minimum), (math.inf if infinite else int(maximum))


def _gene_sets(value) -> dict[str, list[str]]:
    if isinstance(value, Mapping):
        entries = value.items()
    elif isinstance(value, (str, Path)):
        path = Path(value)
        parsed = {}
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue                            # blank line
                # Empty fields (trailing or doubled tabs) are not gene IDs.
                fields = line.rstrip("\r\n").split("\t")
                fields = fields[:2] + [gene for gene in fields[2:] if gene.strip()]
                if len(fields) < 2:                    # a term without genes is kept empty, as read.gmt
                    raise ValueError(f"GMT line {line_number} must contain term and description fields.")
                term = fields[0]
                if term in parsed:
                    raise ValueError(f"Duplicate gene-set term in GMT: {term!r}.")
                parsed[term] = fields[2:]
        entries = parsed.items()
    else:
        raise TypeError("gene_sets must be a mapping or a local GMT path.")

    result = {}
    for term, genes in entries:
        if not isinstance(term, str) or not term.strip():
            raise ValueError("Gene-set terms must be nonblank strings.")
        if term in result:
            raise ValueError(f"Duplicate gene-set term: {term!r}.")
        result[term] = _id_list(genes, f"gene_sets[{term!r}]", allow_empty=True)
    if not result:
        raise ValueError("gene_sets must contain at least one term.")
    return result


@single_threaded
def enrich_gene_sets(
    gene_list,
    *,
    gene_sets,
    background,
    min_gene_set_size: int = 10,
    max_gene_set_size: int = 500,
) -> pd.DataFrame:
    """Run one-sided hypergeometric ORA on explicit local IDs and universe.

    Gene IDs are matched exactly. All size-eligible terms are returned and
    included in Benjamini-Hochberg correction, including zero-overlap terms.

    Parameters
    ----------
    gene_list : required
        Nonempty iterable of query gene ID strings; all must lie in ``background`` (duplicates
        collapsed).
    gene_sets : required
        Mapping ``{term: genes}`` or a local GMT file path.
    background : required
        Nonempty iterable of universe gene ID strings; gene sets are intersected with it.
    min_gene_set_size : default 10
        Positive integer minimum in-background gene-set size (inclusive).
    max_gene_set_size : default 500
        Integer >= ``min_gene_set_size`` or ``math.inf``, maximum in-background gene-set size
        (inclusive).

    Returns
    -------
    DataFrame with ``term_id``, ``overlap``, ``query_size``, ``gene_set_size``,
    ``background_size``, ``p_value``, ``fdr``, ``genes`` (tuple of matched query genes).

    Examples
    --------
    >>> from sctidy.stats.overrepresentation import enrich_gene_sets
    >>> ora_res = enrich_gene_sets(['IFIT1', 'ISG15', 'MX1', 'OAS1'], gene_sets=gene_sets, background=adata.var_names, min_gene_set_size=5)
    """
    query = _id_list(gene_list, "gene_list")
    universe = _id_list(background, "background")
    query_set, universe_set = set(query), set(universe)
    outside = [gene for gene in query if gene not in universe_set]
    if outside:
        raise ValueError(f"gene_list contains IDs outside background: {outside[:5]!r}.")
    min_gene_set_size, max_gene_set_size = _size_bounds(min_gene_set_size, max_gene_set_size)

    sets = _gene_sets(gene_sets)
    eligible = {}
    for term, genes in sets.items():
        genes_in_background = list(dict.fromkeys(gene for gene in genes if gene in universe_set))
        if min_gene_set_size <= len(genes_in_background) <= max_gene_set_size:
            eligible[term] = genes_in_background
    if not eligible:
        return pd.DataFrame({
            "term_id": pd.Series(dtype="object"),
            "overlap": pd.Series(dtype="int64"),
            "query_size": pd.Series(dtype="int64"),
            "gene_set_size": pd.Series(dtype="int64"),
            "background_size": pd.Series(dtype="int64"),
            "p_value": pd.Series(dtype="float64"),
            "fdr": pd.Series(dtype="float64"),
            "genes": pd.Series(dtype="object"),
        })[_RESULT_COLUMNS]

    from gseapy.stats import calc_pvalues, fdrcorrection

    hit_results = list(calc_pvalues(query=query_set, gene_sets=eligible, background=universe_set))
    hit_rows = {}
    if hit_results:
        terms, pvalues, _odds_ratio, overlaps, set_sizes, _hits = hit_results
        for term, pvalue, overlap, set_size in zip(terms, pvalues, overlaps, set_sizes):
            hit_rows[term] = (int(overlap), int(set_size), float(pvalue))

    ordered_rows = []
    for term, genes in eligible.items():
        overlap, set_size, pvalue = hit_rows.get(term, (0, len(genes), 1.0))
        gene_set = set(genes)
        matched_genes = tuple(gene for gene in query if gene in gene_set)
        if overlap != len(matched_genes):
            raise RuntimeError("GSEApy overlap result disagrees with the eligible gene set.")
        ordered_rows.append((term, overlap, len(query), set_size, len(universe), pvalue, matched_genes))

    _reject, adjusted = fdrcorrection([row[5] for row in ordered_rows], alpha=1.0)
    rows = [row[:6] + (float(padj), row[6]) for row, padj in zip(ordered_rows, adjusted)]
    return pd.DataFrame(rows, columns=_RESULT_COLUMNS)


@single_threaded
def run_overrepresentation_analysis(
    marker_table, *, pathway_database='kegg', species=None,
    log2_fc_cutoff=0.5849625007211562, adjusted_p_value_cutoff=0.05,
    top_n=None, ontology='BP', simplify_go=True, simplify_cutoff=0.7,
    cluster_column='cluster', gene_column='gene_id', adjusted_p_value_column='adjusted_p_value',
    log2_fc_column='avg_log2_fc', p_value_cutoff=0.05, q_value_cutoff=0.05,
    min_gene_set_size=10, max_gene_set_size=500, universe_genes=None,
) -> pd.DataFrame:
    """Marker-table ORA matching clusterProfiler 4.22 (enrichit 0.2.7); one result DataFrame.

    Filter each cluster in input order, take top_n rows before offline SYMBOL
    mapping, and test live KEGG or the OrgDb/GO.db 3.24 GOALL snapshot. No
    mutation or automatic saving.
    ``species`` ('human' or 'mouse') defaults to the table's
    ``attrs['species']``, which marker and DE tables computed from an object
    with a recorded species carry; the result records it the same way.
    The ``gene_symbols`` column (after ``genes``) holds the offline
    ENTREZID-to-SYMBOL labels of ``add_enrichment_gene_symbols``; it is a
    scTidy addition, not part of the clusterProfiler result.
    See docs/OVERREPRESENTATION.md for universe, qvalue and simplify semantics.

    Parameters
    ----------
    marker_table : required
        DataFrame of markers with unique flat columns.
    pathway_database : default 'kegg'
        ``'kegg'`` or ``'go'``.
    species : default None
        ``'human'`` or ``'mouse'``; Ensembl IDs of the other species in ``gene_column`` raise.
        ``None`` reads ``marker_table.attrs['species']``, which marker and DE tables computed from
        an object with a recorded species carry, and raises when it is absent; an explicit value
        that contradicts it raises.
    log2_fc_cutoff : default 0.5849625007211562
        Nonnegative minimum absolute log2 fold change (log2(1.5)) for marker selection.
    adjusted_p_value_cutoff : default 0.05
        Value in [0, 1]; markers need adjusted p strictly below it.
    top_n : default None
        Optional positive integer; first rows per cluster kept after filtering (no re-ranking).
    ontology : default 'BP'
        GO ontology: ``'BP'``, ``'MF'``, ``'CC'`` or ``'ALL'`` (separate families per ontology).
        Ignored for KEGG.
    simplify_go : default True
        Bool; remove redundant GO terms by semantic similarity.
    simplify_cutoff : default 0.7
        Similarity in [0, 1]; terms with similarity strictly greater are considered redundant.
    cluster_column : default 'cluster'
        Marker table column of clusters; rows with missing cluster are dropped.
    gene_column : default 'gene_id'
        Marker table column of gene symbols.
    adjusted_p_value_column : default 'adjusted_p_value'
        Numeric marker table column of adjusted p-values.
    log2_fc_column : default 'avg_log2_fc'
        Numeric marker table column of log2 fold changes.
    p_value_cutoff : default 0.05
        Value in [0, 1]; result rows need raw and adjusted p <= this.
    q_value_cutoff : default 0.05
        Value in [0, 1]; result rows need q-value <= this (rows with NA q-value bypass it).
    min_gene_set_size : default 10
        Positive integer minimum in-background gene-set size.
    max_gene_set_size : default 500
        Positive integer maximum in-background gene-set size (>= minimum).
    universe_genes : default None
        Optional iterable of background gene symbols; gene sets and query are intersected with it.
        ``None`` uses all annotated genes.

    Returns
    -------
    DataFrame with ``term_id``, ``term_description``, ``gene_ratio``, ``bg_ratio``,
    ``rich_factor``, ``fold_enrichment``, ``odds_ratio``, ``z_score``, ``p_value``,
    ``adjusted_p_value``, ``q_value``, ``genes``, ``gene_symbols``, ``overlap``, ``gene_set_size``,
    ``query_size``, ``background_size``, ``cluster`` (clusterProfiler ``ID``, ``Description``,
    ``GeneRatio``, ``BgRatio``, ``geneID``, ``Count``, ``SetSize``, ``DESize``, ``UniverseSize``,
    renamed at the public boundary; ``gene_symbols`` is a scTidy addition holding the
    ``add_enrichment_gene_symbols`` labels of ``genes``); KEGG prepends ``category``,
    ``subcategory`` (live KEGG BRITE br08901 labels), GO with ``ontology='ALL'`` prepends
    ``ontology``. Empty results keep the same columns. The species used is recorded in
    ``attrs['species']``, which ``add_enrichment_gene_symbols`` reads.

    Examples
    --------
    >>> from sctidy.stats.overrepresentation import run_overrepresentation_analysis
    >>> kegg_res = run_overrepresentation_analysis(marker_table, pathway_database='kegg', species='human', top_n=200)
    """
    from numbers import Integral, Real
    import numpy as np
    from sctidy.stats._ora_data import _map_symbols, _kegg_data, _kegg_categories, _go_data
    from sctidy.stats._ora_stats import _enrich, _COLUMNS, PUBLIC_COLUMNS
    from sctidy.stats._ora_go import _simplify

    if not isinstance(marker_table, pd.DataFrame):
        raise TypeError('marker_table must be a pandas DataFrame')
    if not marker_table.columns.is_unique or isinstance(marker_table.columns, pd.MultiIndex):
        raise ValueError('marker_table must have unique flat columns')
    if pathway_database not in ('kegg','go'):
        raise ValueError('pathway_database must be kegg or go')
    species = table_species(species, marker_table, caller='run_overrepresentation_analysis',
                            required=True)
    species = require_species(
        species, marker_table[gene_column].dropna().astype(str) if gene_column in marker_table else None,
        caller='run_overrepresentation_analysis')
    code = kegg_code(species)          # internal KEGG / annotation key
    if not isinstance(ontology,str) or ontology.upper() not in ('BP','MF','CC','ALL'):
        raise ValueError('ontology must be BP, MF, CC or ALL')
    ontology = ontology.upper()
    if not isinstance(simplify_go,bool):
        raise TypeError('simplify_go must be bool')
    for name,value in [('log2_fc_cutoff',log2_fc_cutoff),
                       ('adjusted_p_value_cutoff',adjusted_p_value_cutoff),
                       ('p_value_cutoff',p_value_cutoff),('q_value_cutoff',q_value_cutoff),
                       ('simplify_cutoff',simplify_cutoff)]:
        if isinstance(value,bool) or not isinstance(value,Real) or not np.isfinite(value) or value < 0:
            raise ValueError(f'{name} must be a nonnegative finite number')
        if name != 'log2_fc_cutoff' and value > 1:
            raise ValueError(f'{name} must lie in [0,1]')
    for name,value in [('top_n',top_n),('min_gene_set_size',min_gene_set_size),
                       ('max_gene_set_size',max_gene_set_size)]:
        if name == 'top_n' and value is None:
            continue
        if isinstance(value,bool) or not isinstance(value,Integral) or value < 1:
            raise ValueError(f'{name} must be a positive integer')
    if max_gene_set_size < min_gene_set_size:
        raise ValueError('max_gene_set_size must be >= min_gene_set_size')
    required = [cluster_column,gene_column,adjusted_p_value_column,log2_fc_column]
    if any(not isinstance(c,str) or not c.strip() for c in required):
        raise ValueError('column arguments must be nonblank strings')
    if not all(c in marker_table for c in required):
        if adjusted_p_value_column == 'adjusted_p_value':
            check_retired_stat_columns(marker_table, 'marker_table')
        raise ValueError(f'marker_table is missing required columns: {set(required)-set(marker_table)}')
    for column in (adjusted_p_value_column,log2_fc_column):
        if (not pd.api.types.is_numeric_dtype(marker_table[column]) or
                pd.api.types.is_bool_dtype(marker_table[column]) or
                pd.api.types.is_complex_dtype(marker_table[column])):
            raise TypeError('Adjusted p-values and log2 fold changes must be numeric')
    universe = None
    if universe_genes is not None:
        universe_symbols = _id_list(universe_genes,'universe_genes')
        universe = _map_symbols(universe_symbols,code)
        if not universe:
            raise ValueError(f'No universe_genes could be mapped to ENTREZID for {species}')
    frame = marker_table.loc[marker_table[cluster_column].notna()]
    prefix = ['category','subcategory'] if pathway_database == 'kegg' else ['ONTOLOGY'] if ontology == 'ALL' else []
    columns = prefix + _COLUMNS + ['cluster']
    results = []
    for cluster in pd.unique(frame[cluster_column]):
        selected = frame.loc[(frame[cluster_column] == cluster) &
                    (frame[adjusted_p_value_column] < adjusted_p_value_cutoff) &
                    (frame[log2_fc_column].abs() >= log2_fc_cutoff)]
        if top_n is not None:
            selected = selected.head(top_n)
        query = _map_symbols(selected.loc[selected[gene_column].notna(),gene_column],code)
        if not query:
            continue
        ontologies = ['BP','CC','MF'] if ontology == 'ALL' else [ontology]
        if pathway_database == 'kegg':
            ontologies = ['KEGG']
        for ont in ontologies:
            if ont == 'KEGG':
                sets,names = _kegg_data(code)
            else:
                sets,names,graph,ancestors = _go_data(code,ont)
            result = _enrich(query,sets,names,universe,min_gene_set_size,max_gene_set_size,
                             p_value_cutoff,q_value_cutoff)
            if result.empty:
                continue
            if ont == 'KEGG':
                categories = _kegg_categories()
                result.insert(0,'subcategory',[categories.get(t[3:],(None,None))[1] for t in result.ID])
                result.insert(0,'category',[categories.get(t[3:],(None,None))[0] for t in result.ID])
            else:
                if simplify_go:
                    result = _simplify(result,graph,simplify_cutoff,ancestors)
                if ontology == 'ALL':
                    result.insert(0,'ONTOLOGY',ont)
            result['cluster'] = cluster
            results.append(result)
    out = pd.concat(results,ignore_index=True)[columns] if results else pd.DataFrame(columns=columns)
    out = out.rename(columns=PUBLIC_COLUMNS)
    # Default scTidy column (not in clusterProfiler): ENTREZID -> SYMBOL labels right after genes.
    out = add_enrichment_gene_symbols(out, species=species)
    order = list(out.columns[:-1])
    order.insert(order.index('genes') + 1, 'gene_symbols')
    out = out[order]
    out.attrs['species'] = species
    return out
