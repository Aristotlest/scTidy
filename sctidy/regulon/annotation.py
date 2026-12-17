"""Bounded local pySCENIC edge parsing and independent exact-ID ORA tables."""
from __future__ import annotations

import ast
import csv
import io
import math
import os
from pathlib import Path
import tokenize
from collections.abc import Mapping

import pandas as pd

from sctidy.core._species import check_species, kegg_code, resolve_species

from sctidy.stats.overrepresentation import _id_list, enrich_gene_sets
from sctidy._utils.paths import SKIP_PACKAGE_FRAMES
from sctidy.core._threads import single_threaded
from sctidy.core._boundary import sctidy_io

_EDGE_DTYPES = dict(regulon="object", tf="object", target="object", weight="float64",
                    context="object", motif_id="object", source_row="int64", target_position="int64")
_ANNOTATION_DTYPES = dict(regulon="object", n_target_edges="Int64", n_targets="Int64",
    n_terms_tested="Int64", eligibility_reason="object", term_id="object", overlap="Int64",
    query_size="Int64", gene_set_size="Int64", background_size="Int64",
    p_value="float64", fdr="float64", genes="object")


def _positive(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer.")


def _string(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonblank string.")
    return value


def _frame(rows, dtypes):
    return pd.DataFrame({key: pd.Series([row[key] for row in rows], dtype=dtype)
                         for key, dtype in dtypes.items()})


def _literal(text, where, nodes, depth):
    try:
        nesting = 0
        for token in tokenize.generate_tokens(io.StringIO(text).readline):
            if token.type == tokenize.OP:
                if token.string in ("(", "[", "{"):
                    nesting += 1
                    if nesting > depth:
                        raise ValueError(f"{where}: bracket depth budget exceeded.")
                elif token.string in (")", "]", "}"):
                    nesting -= 1
        tree = ast.parse(text, mode="eval")
        stack, count = [(tree, 1)], 0
        while stack:
            node, level = stack.pop()
            count += 1
            if count > nodes or level > depth:
                raise ValueError(f"{where}: AST node/depth budget exceeded.")
            stack.extend((child, level + 1) for child in ast.iter_child_nodes(node))
        return tree.body
    except (SyntaxError, RecursionError, MemoryError, tokenize.TokenError, IndentationError):
        raise ValueError(f"{where}: invalid or over-complex literal.") from None


def _number(node, where):
    if (isinstance(node, ast.Call) and not node.keywords and len(node.args) == 1
            and isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "np" and node.func.attr in ("float32", "float64")):
        node = node.args[0]
    sign = 1
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        sign = -1 if isinstance(node.op, ast.USub) else 1
        node = node.operand
    if not isinstance(node, ast.Constant) or type(node.value) not in (int, float):
        raise ValueError(f"{where}: weight must be a finite numeric literal.")
    try:
        value = sign * float(node.value)
    except (OverflowError, ValueError):
        raise ValueError(f"{where}: weight is not finite.") from None
    if not math.isfinite(value):
        raise ValueError(f"{where}: weight is not finite.")
    return value


def _context(node, where):
    if isinstance(node, ast.Set):
        items = node.elts
    elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
          and node.func.id in ("set", "frozenset") and not node.keywords):
        if not node.args:
            items = []
        elif len(node.args) == 1 and isinstance(node.args[0], (ast.List, ast.Tuple, ast.Set)):
            items = node.args[0].elts
        else:
            raise ValueError(f"{where}: unsupported Context argument.")
    else:
        raise ValueError(f"{where}: unsupported Context literal.")
    values = []
    for item in items:
        if not isinstance(item, ast.Constant) or not isinstance(item.value, str):
            raise ValueError(f"{where}: Context entries must be string literals.")
        values.append(_string(item.value, where))
    return tuple(sorted(set(values)))


def _lines(handle, budget):
    total = 0
    while True:
        # Bound each physical-line allocation as well as cumulative bytes.
        raw = handle.readline(budget - total + 1)
        if not raw:
            return
        total += len(raw)
        if total > budget:
            raise ValueError("CSV file byte budget exceeded.")
        try:
            yield raw.decode("utf-8-sig" if total == len(raw) else "utf-8")
        except UnicodeError:
            raise ValueError("CSV must use valid UTF-8 encoding.") from None


def _records(handle, file_budget, field_budget):
    reader = csv.reader(_lines(handle, file_budget), strict=True)
    while True:
        try:
            row = next(reader)
        except StopIteration:
            return
        except csv.Error:
            raise ValueError("Invalid CSV or field exceeds current stdlib csv.field_size_limit "
                             "(a character limit, unchanged by this reader); configured byte "
                             "budgets do not increase that global limit.") from None
        if any(len(cell.encode("utf-8")) > field_budget for cell in row):
            raise ValueError("CSV UTF-8 field byte budget exceeded.")
        yield row


def _header(records, format):
    first = next(records, None)
    if first is None:
        raise ValueError("CSV header is required.")
    if format == "ctx":
        second, third = next(records, None), next(records, None)
        if (len(first) < 4 or second is None or third is None
                or len(second) != len(first) or len(third) != len(first)
                or first[:2] != ["", ""] or second[:2] != ["", ""]
                or third[:2] != ["TF", "MotifID"] or any(third[2:])
                or any(level != "Enrichment" for level in first[2:])
                or any(not field.strip() for field in second[2:])
                or len(set(zip(first[2:], second[2:]))) != len(first) - 2
                or second.count("Context") != 1 or second.count("TargetGenes") != 1):
            raise ValueError("ctx requires strict two-level Enrichment headers and TF/MotifID index names.")
        return ["TF", "MotifID"] + second[2:]
    required = {"TF", "target"} if format == "flat" else {"TF", "Context", "TargetGenes"}
    if (len(first) != len(set(first)) or any(not field.strip() for field in first)
            or not required.issubset(first)):
        raise ValueError(f"{format} requires unique explicit column headers.")
    return first


@single_threaded
def read_pyscenic_regulons(path, *, format='ctx', max_file_bytes=67108864,
        max_field_bytes=4194304, max_ast_nodes=200000, max_ast_depth=16, max_edges=1000000):
    """Read explicit local UTF-8-sig CSV into occurrence-preserving edges.

    Formats are ctx (three header records), ctx_flat, or flat; never guessed.
    Missing MotifID yields None; a provided empty/whitespace MotifID is invalid.
    Finite weights, signs from Context, and exact IDs are retained. Literal
    budgets reduce resource exposure but are not a complete isolation sandbox.
    The process-wide CSV character limit is never modified.

    Parameters
    ----------
    path : required
        Path (str or path-like) to an existing local regular file; URLs, bytes and file objects are
        rejected.
    format : default 'ctx'
        Explicit format, never guessed: ``'ctx'`` (two-level ``Enrichment`` header plus
        ``TF,MotifID`` index record), ``'ctx_flat'`` (single header with ``TF``, ``Context``,
        ``TargetGenes``; ``MotifID`` optional) or ``'flat'`` (single header with ``TF``,
        ``target``; ``importance`` and ``MotifID`` optional; TF is used as the full regulon key).
    max_file_bytes : default 67108864
        Positive integer maximum file size in bytes.
    max_field_bytes : default 4194304
        Positive integer maximum UTF-8 bytes per CSV field.
    max_ast_nodes : default 200000
        Positive integer maximum number of AST nodes per parsed literal.
    max_ast_depth : default 16
        Positive integer maximum nesting depth per parsed literal.
    max_edges : default 1000000
        Positive integer maximum number of expanded edge rows.

    Returns
    -------
    ``pandas.DataFrame`` with columns ``regulon``, ``tf``, ``target``, ``weight`` (float64; NaN
    when a flat file has no importance column), ``context`` (sorted tuple of strings), ``motif_id``
    (str or ``None``), ``source_row`` and ``target_position`` (1-based int64). Header-only files
    give a typed empty table.

    Examples
    --------
    >>> from sctidy.regulon.annotation import read_pyscenic_regulons
    >>> regulon_edges = read_pyscenic_regulons('regulons.csv', format='ctx')
    """
    for name, value in (("max_file_bytes", max_file_bytes), ("max_field_bytes", max_field_bytes),
            ("max_ast_nodes", max_ast_nodes), ("max_ast_depth", max_ast_depth), ("max_edges", max_edges)):
        _positive(value, name)
    if not isinstance(format, str) or format not in ("ctx", "ctx_flat", "flat"):
        raise ValueError("format must be ctx, ctx_flat, or flat.")
    if not isinstance(path, (str, os.PathLike)) or isinstance(path, bytes):
        raise TypeError("path must be an explicit local text path.")
    raw_path = os.fspath(path)
    if not isinstance(raw_path, str) or not raw_path.strip() or "://" in raw_path:
        raise ValueError("path must be an explicit local text path, not a URL.")
    local = Path(raw_path)
    if not local.is_file():
        raise ValueError("path must identify an existing local regular file.")
    if local.stat().st_size > max_file_bytes:
        raise ValueError("CSV file byte budget exceeded.")
    rows = []
    with local.open("rb") as handle:
        records = _records(handle, max_file_bytes, max_field_bytes)
        header = _header(records, format)
        for record_number, record in enumerate(records, 1):
            where = f"logical record {record_number}"
            if len(record) != len(header):
                raise ValueError(f"{where}: CSV record width disagrees with header.")
            fields = dict(zip(header, record))
            tf = _string(fields["TF"], f"{where} TF")
            motif = _string(fields["MotifID"], f"{where} MotifID") if "MotifID" in fields else None
            if format == "flat":
                context, regulon = (), tf
                gene = _string(fields["target"], f"{where} target")
                weight = (_number(_literal(fields["importance"], f"{where} importance",
                          max_ast_nodes, max_ast_depth), f"{where} importance")
                          if "importance" in fields else float("nan"))
                pairs = [(gene, weight)]
            else:
                if tf.endswith(("(+)", "(-)")):
                    raise ValueError(f"{where} TF: ctx TF must be an unsigned basename.")
                context = _context(_literal(fields["Context"], f"{where} Context",
                                   max_ast_nodes, max_ast_depth), f"{where} Context")
                regulon = tf + ("(-)" if "repressing" in context else "(+)")
                node = _literal(fields["TargetGenes"], f"{where} TargetGenes", max_ast_nodes, max_ast_depth)
                if not isinstance(node, (ast.List, ast.Tuple)) or not node.elts:
                    raise ValueError(f"{where} TargetGenes: nonempty list/tuple required.")
                if len(rows) + len(node.elts) > max_edges:
                    raise ValueError(f"{where} TargetGenes: expanded edge budget exceeded.")
                pairs = []
                for pair in node.elts:
                    if not isinstance(pair, (ast.List, ast.Tuple)) or len(pair.elts) != 2:
                        raise ValueError(f"{where} TargetGenes: two-element pairs required.")
                    gene, weight = pair.elts
                    if not isinstance(gene, ast.Constant) or not isinstance(gene.value, str):
                        raise ValueError(f"{where} TargetGenes: gene must be a string literal.")
                    pairs.append((_string(gene.value, f"{where} TargetGenes"),
                                  _number(weight, f"{where} TargetGenes")))
            if len(rows) + len(pairs) > max_edges:
                raise ValueError(f"{where}: expanded edge budget exceeded.")
            for position, (gene, weight) in enumerate(pairs, 1):
                rows.append(dict(regulon=regulon, tf=tf, target=gene, weight=weight,
                    context=context, motif_id=motif, source_row=record_number, target_position=position))
    return _frame(rows, _EDGE_DTYPES)


@single_threaded
def annotate_pyscenic_regulons(targets, *, gene_sets, background, regulon_names=None,
        min_target_genes=5, min_gene_set_size=10, max_gene_set_size=500):
    """Return independent per-regulon ORA, reusing the existing local backend.

    All edges must belong to the explicit background, even if not selected.
    Exact ID namespace consistency and the tested universe are caller choices.
    Every size-eligible term (including zero overlap) enters each regulon's BH
    family. Untested placeholders have missing statistics, never fabricated p=1.
    Weights are unused; this table does not rewrite candidates or evidence tiers.

    Parameters
    ----------
    targets : required
        ``pandas.DataFrame`` with unique columns including ``regulon`` and ``target`` (nonblank
        strings), e.g. from ``read_pyscenic_regulons``; other columns are ignored. All targets must
        be in ``background``.
    gene_sets : required
        Nonempty mapping of term name -> iterable of gene IDs (empty member lists allowed).
    background : required
        Nonempty iterable of exact gene IDs forming the tested universe.
    regulon_names : default None
        Iterable of exact regulon keys to annotate, in request order; ``None`` uses all regulons in
        first-seen order. Unknown names raise.
    min_target_genes : default 5
        Positive integer minimum number of unique targets for a regulon to be tested.
    min_gene_set_size : default 10
        Positive integer minimum term size (members within the background).
    max_gene_set_size : default 500
        Positive integer maximum term size; must be >= ``min_gene_set_size``.

    Returns
    -------
    ``pandas.DataFrame`` with columns ``regulon``, ``n_target_edges``, ``n_targets``,
    ``n_terms_tested``, ``eligibility_reason`` (``'below_min_target_genes'``,
    ``'no_size_eligible_terms'`` or missing), ``term_id``, ``overlap``, ``query_size``,
    ``gene_set_size``, ``background_size``, ``p_value``, ``fdr``, ``genes``.

    Examples
    --------
    >>> from sctidy.regulon.annotation import annotate_pyscenic_regulons
    >>> regulon_ora = annotate_pyscenic_regulons(regulon_edges, gene_sets=gene_sets, background=adata.var_names, min_target_genes=5)
    """
    for name, value in (("min_target_genes", min_target_genes), ("min_gene_set_size", min_gene_set_size), ("max_gene_set_size", max_gene_set_size)):
        _positive(value, name)
    if max_gene_set_size < min_gene_set_size:
        raise ValueError("max_gene_set_size must be >= min_gene_set_size.")
    universe = _id_list(background, "background")
    if not isinstance(gene_sets, Mapping):
        raise TypeError("gene_sets must be an explicit nonempty Mapping.")
    sets = {}
    for term, members in gene_sets.items():
        _string(term, "gene-set term")
        sets[term] = _id_list(members, "gene-set members", allow_empty=True)
    if not sets:
        raise ValueError("gene_sets must contain at least one term.")
    if not isinstance(targets, pd.DataFrame):
        raise TypeError("targets must be a DataFrame.")
    if not targets.columns.is_unique or not {"regulon", "target"}.issubset(targets.columns):
        raise ValueError("targets requires unique columns including regulon and target.")
    # Build from selected scalar lists, avoiding pandas attrs deepcopy and extras.
    plain = pd.DataFrame(targets, copy=False)
    regulons = list(plain["regulon"])
    genes = list(plain["target"])
    universe_set = set(universe)
    membership, counts = {}, {}
    for regulon, gene in zip(regulons, genes):
        _string(regulon, "regulon")
        _string(gene, "target")
        if gene not in universe_set:
            raise ValueError("targets contains IDs outside background.")
        membership.setdefault(regulon, {})[gene] = None
        counts[regulon] = counts.get(regulon, 0) + 1
    names = list(membership) if regulon_names is None else _id_list(regulon_names, "regulon_names", allow_empty=True)
    if any(name not in membership for name in names):
        raise ValueError("regulon_names contains unknown exact regulon keys.")
    rows = []
    for name in names:
        query = list(membership[name])
        base = dict(regulon=name, n_target_edges=counts[name], n_targets=len(query))
        if len(query) < min_target_genes:
            reason, result = "below_min_target_genes", None
        else:
            result = enrich_gene_sets(query, gene_sets=sets, background=universe,
                                                     min_gene_set_size=min_gene_set_size, max_gene_set_size=max_gene_set_size)
            reason = "no_size_eligible_terms" if result.empty else None
        if reason is not None:
            rows.append(dict(base, n_terms_tested=0, eligibility_reason=reason, term_id=None,
                overlap=pd.NA, query_size=pd.NA, gene_set_size=pd.NA, background_size=pd.NA,
                p_value=float("nan"), fdr=float("nan"), genes=None))
        else:
            for record in result.to_dict("records"):
                rows.append(dict(base, n_terms_tested=len(result), eligibility_reason=None, **record))
    return _frame(rows, _ANNOTATION_DTYPES)


_CP_ANNOTATION_COLUMNS = ["regulon", "enrichment_type", "term_id", "term_description",
                          "gene_ratio", "bg_ratio", "p_value", "adjusted_p_value", "genes"]
_CP_TYPES = ("GO_BP", "GO_MF", "GO_CC", "KEGG")


_CP_CACHE = {}


def _cp_key_maps(code, key_type):
    """OrgDb 3.24.6 ``select`` maps key -> ENTREZ list and ENTREZ -> key list (OrgDb row order).

    The row order equals ``map_keytype_to_entrez(keys(OrgDb, key_type), ...)`` in R
    (checked for hsa/mmu SYMBOL and ENSEMBL); every such key has an Entrez ID.
    """
    cache_key = ("keys", code, key_type)
    if cache_key not in _CP_CACHE:
        from sctidy.stats._ora_data import _go_keys
        to_entrez, from_entrez = {}, {}
        for entrez, key in _go_keys(code, key_type):
            to_entrez.setdefault(key, []).append(entrez)
            from_entrez.setdefault(entrez, []).append(key)
        _CP_CACHE[cache_key] = (to_entrez, from_entrez)
    return _CP_CACHE[cache_key]


def _cp_entrez_symbol(code):
    """enrichit ``EXTID2NAME(OrgDb, ids, "ENTREZID", "SYMBOL")``: first symbol per Entrez ID."""
    cache_key = ("symbol", code)
    if cache_key not in _CP_CACHE:
        from sctidy.stats._ora_data import _go_keys
        symbol = {}
        for entrez, key in _go_keys(code, "SYMBOL"):
            symbol.setdefault(entrez, key)
        _CP_CACHE[cache_key] = symbol
    return _CP_CACHE[cache_key]


def _cp_enrich_go(code, ontology, key_type, query, p_cut, q_cut):
    """clusterProfiler 4.22 ``enrichGO(gene, keyType, ont, readable = TRUE)``, default universe.

    ENTREZID queries run on the Entrez GOALL sets directly. Other key types are mapped
    to Entrez IDs (``map_keytype_to_entrez``, OrgDb order). When every key maps, enrichGO
    recurses on those Entrez IDs and ``setReadable`` labels each hit with its symbol.
    Otherwise the hybrid Entrez/native key space is used; its native part is empty
    (no OrgDb 3.24.6 SYMBOL/ENSEMBL key lacks an Entrez ID), so the statistics are the
    Entrez ones and ``restore_hybrid_result`` labels each hit through the first OrgDb
    key of its Entrez ID (``EXTID2NAME`` of that key to SYMBOL), de-duplicated per term.
    """
    from sctidy.stats._ora_data import _go_data
    from sctidy.stats._ora_stats import _enrich
    sets, names = _go_data(code, ontology)[:2]
    hybrid = False
    if key_type != "ENTREZID":
        to_entrez = _cp_key_maps(code, key_type)[0]
        hybrid = any(g not in to_entrez for g in query)
        query = list(dict.fromkeys(e for g in query for e in to_entrez.get(g, ())))
    result = _enrich(query, sets, names, None, 10, 500, p_cut, q_cut)
    if not len(result):
        return result
    symbol = _cp_entrez_symbol(code)
    if not hybrid:
        label = lambda e: symbol.get(e, e)
    else:
        to_entrez, from_entrez = _cp_key_maps(code, key_type)

        def label(e):
            source = from_entrez[e][0]
            if key_type == "SYMBOL":                 # EXTID2NAME(SYMBOL -> SYMBOL) keeps the key
                return source
            return symbol.get(to_entrez[source][0], source)
    result["geneID"] = ["/".join(dict.fromkeys(label(e) for e in value.split("/"))) if hybrid
                        else "/".join(label(e) for e in value.split("/")) for value in result["geneID"]]
    return result


def _cp_enrich_kegg(code, key_type, query, p_cut, q_cut):
    """``bitr(fromType = key_type, toType = "ENTREZID")`` then clusterProfiler 4.22 ``enrichKEGG``.

    The result carries ``append_kegg_category``'s leading category/subcategory columns
    (live KEGG BRITE br08901 categories).
    """
    import re
    import warnings
    from sctidy.stats._ora_data import _kegg_categories, _kegg_data
    from sctidy.stats._ora_stats import _enrich
    if key_type != "ENTREZID":
        to_entrez = _cp_key_maps(code, key_type)[0]
        failed = sum(g not in to_entrez for g in query)
        if failed == len(query):                     # select() errors -> tryCatch -> NULL
            query = []
        else:
            if failed:
                warnings.warn(f"{round(failed / len(query) * 100, 2):.15g}% of input gene IDs are "
                              "fail to map...", UserWarning, skip_file_prefixes=SKIP_PACKAGE_FRAMES)
            query = [e for g in query for e in to_entrez.get(g, ())]
    sets, names = _kegg_data(code, "kegg")      # enrichKEGG default keyType = "kegg"
    result = _enrich(query, sets, names, None, 10, 500, p_cut, q_cut)
    if len(result):
        categories = _kegg_categories()
        category = [categories.get(re.sub(r"^\D+", "", t), (None, None)) for t in result["ID"]]
        result.insert(0, "subcategory", [c[1] for c in category])
        result.insert(0, "category", [c[0] for c in category])
    return result


def _cp_regulons(regulons):
    if isinstance(regulons, pd.DataFrame):
        if not regulons.columns.is_unique or not {"regulon", "target"}.issubset(regulons.columns):
            raise ValueError("regulons DataFrame requires unique columns including regulon and target.")
        out = {}
        for regulon, gene in zip(regulons["regulon"], regulons["target"]):
            out.setdefault(_string(regulon, "regulon"), {})[_string(gene, "target")] = None
        flat = "tf" in regulons.columns and all(r == t for r, t in zip(regulons["regulon"], regulons["tf"]))
        return {k: list(v) for k, v in out.items()}, flat
    if not isinstance(regulons, Mapping):
        raise TypeError("regulons must be a Mapping of regulon -> targets or a read_pyscenic_regulons DataFrame.")
    out = {}
    for name, targets in regulons.items():
        _string(name, "regulon name")
        if isinstance(targets, str) or not hasattr(targets, "__iter__"):
            raise TypeError("each regulon must map to an iterable of target IDs.")
        out[name] = [_string(gene, "target") for gene in targets]
    return out, False


def _cp_select(regulons, regulon_names, flat):
    available = set(regulons)
    requested = list(dict.fromkeys(regulon_names))
    matched, unmatched = [], []
    for name in requested:
        if name in available:
            matched.append(name)
            continue
        alias = None
        if flat and name.endswith("(+)") and len(name) > 3:
            base = name[:-3]
            if (base + "(-)" not in requested and base in available
                    and base + "(+)" not in available and base + "(-)" not in available):
                alias = base
        (unmatched if alias is None else matched).append(alias or name)
    matched = list(dict.fromkeys(matched))
    if not matched:
        raise ValueError("None of the specified regulon_names are in the regulon data: "
                         + ", ".join(unmatched))
    if unmatched:
        import warnings
        warnings.warn("Ignoring regulon_names not found in the regulon data: " + ", ".join(unmatched),
                      UserWarning, skip_file_prefixes=SKIP_PACKAGE_FRAMES)
    return {name: regulons[name] for name in matched}


def _cp_empty(regulons=None):
    summary = pd.DataFrame({"regulon": pd.Series(list(regulons or ()), dtype="object"),
                            "n_targets": pd.Series([len(v) for v in (regulons or {}).values()],
                                                   dtype="int64")})
    annotation = pd.DataFrame({c: pd.Series(dtype="float64" if c in ("p_value", "adjusted_p_value") else "object")
                               for c in _CP_ANNOTATION_COLUMNS})
    return annotation, summary


@sctidy_io
@single_threaded
def annotate_pyscenic_regulons_go_kegg(regulons, *, regulon_names=None, species,
        enrichment_type=("GO_BP", "KEGG"), p_value_cutoff=0.05, q_value_cutoff=0.2, top_n_terms=3,
        min_target_genes=5, gene_id_type="SYMBOL", apply_cutoffs=True):
    """Python port of R ``annotate_pyscenic_regulons()`` (clusterProfiler enrichGO/enrichKEGG).

    ``regulons`` is a Mapping ``regulon -> target IDs`` (R ``regulon_list``) or the
    edge table of :func:`read_pyscenic_regulons` (targets unioned per regulon in
    occurrence order; flat tables allow the R ``TF(+)`` -> bare-TF alias).
    Semantics are clusterProfiler 4.22.0 / enrichit 0.2.7 with the shipped OrgDb 3.24.6 /
    GO.db 3.24.0 snapshot. GO (``enrichGO(keyType, readable = TRUE)``, default
    universe, size bounds 10..500) maps SYMBOL/ENSEMBL targets to Entrez IDs: when all
    map, enrichGO runs on the Entrez IDs and hits are labelled by symbol; when some do
    not, clusterProfiler's hybrid key space gives the same statistics and labels hits
    through the first OrgDb key of each Entrez ID (de-duplicated per term). KEGG maps
    targets with ``bitr`` and runs ``enrichKEGG`` on live KEGG REST data (the table gains
    ``append_kegg_category``'s category/subcategory columns from the live KEGG BRITE
    br08901 hierarchy); download failures raise instead of being silently treated as
    "no enrichment" as the R ``tryCatch`` does.

    R parity note: the current R script takes ``top_n_terms`` from
    ``as.data.frame(enrich)``, so ``p_value_cutoff``/``q_value_cutoff`` filter the terms first;
    ``apply_cutoffs=True`` (default) reproduces that and applies enrichit's ``as.data.frame``
    filter (``get_enriched``: p and BH <= ``p_value_cutoff``, then q <= ``q_value_cutoff``
    row-wise, rows whose q-value is NA bypassing it with R's warning). ``apply_cutoffs=False``
    reproduces the previous R behaviour, whose unfiltered ``@result`` slot kept the
    ``top_n_terms`` smallest-p terms regardless of the cutoffs.

    ``species`` ('human' or 'mouse') is required; the R helper defaults to mouse.

    Returns ``{'regulon_annotation', 'regulon_summary', 'full_results'}``;
    ``full_results[type][regulon]`` holds the full clusterProfiler-style table, with
    clusterProfiler columns renamed (``ID``/``Description``/``GeneRatio``/``BgRatio``/``geneID``/
    ``Count``/``SetSize``/``DESize``/``UniverseSize``/``RichFactor``/``FoldEnrichment``/``oddsRatio``/
    ``zScore`` -> ``term_id``/``term_description``/``gene_ratio``/``bg_ratio``/``genes``/``overlap``/
    ``gene_set_size``/``query_size``/``background_size``/``rich_factor``/``fold_enrichment``/
    ``odds_ratio``/``z_score``).

    Parameters
    ----------
    regulons : required
        Mapping of regulon name -> iterable of target IDs, or a ``read_pyscenic_regulons`` edge
        table (targets unioned per regulon in occurrence order; flat tables allow the R ``TF(+)``
        -> bare-TF alias).
    regulon_names : default None
        Optional iterable of regulon names to annotate; names not found warn and are ignored
        (raises if none match). An empty list returns empty results.
    species : required
        ``'human'`` or ``'mouse'``; Ensembl target IDs of the other species raise.
    enrichment_type : default ('GO_BP', 'KEGG')
        One string or sequence of ``'GO_BP'``, ``'GO_MF'``, ``'GO_CC'``, ``'KEGG'``.
    p_value_cutoff : default 0.05
        Finite number; applied when ``apply_cutoffs=True`` (default; p-value and BH-adjusted
        p-value cutoff).
    q_value_cutoff : default 0.2
        Finite number; applied when ``apply_cutoffs=True`` (default; q-value cutoff).
    top_n_terms : default 3
        Positive integer number of top terms kept per regulon and enrichment type in the annotation
        table.
    min_target_genes : default 5
        Positive integer; regulons with fewer targets are skipped (a warning is emitted if none
        remain).
    gene_id_type : default 'SYMBOL'
        Target ID type: ``'SYMBOL'``, ``'ENSEMBL'`` or ``'ENTREZID'`` (case-insensitive);
        non-Entrez IDs are mapped to Entrez IDs.
    apply_cutoffs : default True
        Strict bool. ``True`` (the current R default) filters terms by the p/q cutoffs before
        ``top_n_terms``; ``False`` reproduces the previous R behaviour, which kept top terms
        regardless of the cutoffs.

    Returns
    -------
    ``dict`` with keys ``regulon_annotation`` (``pandas.DataFrame`` with ``regulon``,
    ``enrichment_type``, ``term_id``, ``term_description``, ``gene_ratio``, ``bg_ratio``,
    ``p_value``, ``adjusted_p_value``, ``genes``), ``regulon_summary`` (``pandas.DataFrame`` with
    ``regulon``, ``n_targets`` and one ``top_<type>`` column per enrichment type) and
    ``full_results`` (dict ``type -> regulon -> full clusterProfiler-style table`` with the
    ``run_overrepresentation_analysis`` public column names).

    Examples
    --------
    >>> from sctidy.regulon.annotation import annotate_pyscenic_regulons_go_kegg
    >>> annotation = annotate_pyscenic_regulons_go_kegg(regulon_edges, species='human', enrichment_type=('GO_BP', 'KEGG'), top_n_terms=3)
    """
    import warnings
    species = check_species(species)
    code = kegg_code(species)
    types = [enrichment_type] if isinstance(enrichment_type, str) else list(enrichment_type)
    if not types or any(t not in _CP_TYPES for t in types):
        raise ValueError(f"enrichment_type must be one or more of {_CP_TYPES}.")
    types = list(dict.fromkeys(types))
    for name, value in (("p_value_cutoff", p_value_cutoff), ("q_value_cutoff", q_value_cutoff)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{name} must be a single finite number.")
    _positive(top_n_terms, "top_n_terms")
    _positive(min_target_genes, "min_target_genes")
    if not isinstance(gene_id_type, str) or gene_id_type.upper() not in ("SYMBOL", "ENSEMBL", "ENTREZID"):
        raise ValueError("gene_id_type must be SYMBOL, ENSEMBL or ENTREZID.")
    key_type = gene_id_type.upper()
    if not isinstance(apply_cutoffs, bool):
        raise TypeError("apply_cutoffs must be bool.")
    if regulon_names is not None:
        regulon_names = _id_list(regulon_names, "regulon_names", allow_empty=True)
    regulon_list, flat = _cp_regulons(regulons)
    if regulon_names is not None and not regulon_names:
        annotation, summary = _cp_empty()
        return dict(regulon_annotation=annotation, regulon_summary=summary, full_results={})
    if regulon_names is not None:
        regulon_list = _cp_select(regulon_list, regulon_names, flat)
    resolve_species(species, [g for v in regulon_list.values() for g in v],
                    caller="annotate_pyscenic_regulons_go_kegg")
    regulon_list = {k: v for k, v in regulon_list.items() if len(v) >= min_target_genes}
    if not regulon_list:
        warnings.warn("No regulons meet min_target_genes threshold. Returning empty results.",
                      UserWarning, skip_file_prefixes=SKIP_PACKAGE_FRAMES)
        annotation, summary = _cp_empty()
        return dict(regulon_annotation=annotation, regulon_summary=summary, full_results={})
    p_cut, q_cut = (p_value_cutoff, q_value_cutoff) if apply_cutoffs else (None, None)
    from sctidy.stats._ora_stats import PUBLIC_COLUMNS
    pieces, full_results = [], {}
    for etype in types:
        found = {}
        for name, targets in regulon_list.items():
            query = list(dict.fromkeys(targets))
            if etype == "KEGG":
                result = _cp_enrich_kegg(code, key_type, query, p_cut, q_cut)
            else:
                result = _cp_enrich_go(code, etype[3:], key_type, query, p_cut, q_cut)
            if len(result):
                found[name] = result
        # Public boundary: clusterProfiler column names -> scTidy names (port keeps R names).
        full_results[etype] = {name: result.rename(columns=PUBLIC_COLUMNS) for name, result in found.items()}
        for name, result in found.items():
            top = result.head(top_n_terms)
            pieces.append(pd.DataFrame({
                "regulon": name, "enrichment_type": etype, "term_id": top["ID"].to_numpy(dtype=object),
                "term_description": top["Description"].to_numpy(dtype=object),
                "gene_ratio": top["GeneRatio"].to_numpy(dtype=object),
                "bg_ratio": top["BgRatio"].to_numpy(dtype=object),
                "p_value": top["p_value"].to_numpy(dtype=float),
                "adjusted_p_value": top["adjusted_p_value"].to_numpy(dtype=float),
                "genes": top["geneID"].to_numpy(dtype=object)}))
    if not pieces:
        warnings.warn("No significant enrichment found for any regulon.", UserWarning, skip_file_prefixes=SKIP_PACKAGE_FRAMES)
        annotation, summary = _cp_empty(regulon_list)
    else:
        annotation = pd.concat(pieces, ignore_index=True)[_CP_ANNOTATION_COLUMNS]
        # dplyr group_by (C-locale sort) + summarise + pivot_wider(names_prefix = "top_")
        grouped = {}
        for regulon, etype, term in zip(annotation["regulon"], annotation["enrichment_type"],
                                        annotation["term_description"]):
            grouped.setdefault((regulon, etype), []).append(term)
        keys = sorted(grouped, key=lambda k: (k[0].encode("utf-8"), k[1].encode("utf-8")))
        rows, columns = {}, []
        for regulon, etype in keys:
            column = "top_" + etype
            if column not in columns:
                columns.append(column)
            rows.setdefault(regulon, {})[column] = "; ".join(grouped[(regulon, etype)])
        summary = pd.DataFrame({
            "regulon": pd.Series(list(rows), dtype="object"),
            "n_targets": pd.Series([len(regulon_list[r]) for r in rows], dtype="int64"),
            **{c: pd.Series([rows[r].get(c) for r in rows], dtype="object") for c in columns}})
    annotation.attrs["sctidy"] = dict(
        method="annotate_pyscenic_regulons", species=species, gene_id_type=key_type,
        enrichment_type=types, apply_cutoffs=apply_cutoffs, p_value_cutoff=p_value_cutoff,
        q_value_cutoff=q_value_cutoff, top_n_terms=top_n_terms, min_target_genes=min_target_genes,
        go_snapshot="OrgDb 3.24.6 / GO.db 3.24.0", kegg="live KEGG REST" if "KEGG" in types else None)
    return dict(regulon_annotation=annotation, regulon_summary=summary, full_results=full_results)
