"""Native pySCENIC AUCell, module creation, cisTarget pruning and regulon union.

Ported from pySCENIC 0.12.1 (Copyright Bram Van de Sande and contributors;
GPL-3.0-or-later; see licenses/pyscenic/). Ported: aucell.py
(create_rankings, aucell4r single-worker path), utils.py
(load_motif_annotations, add_correlation, _create_idx_pairs, modules4thr,
modules4top_targets, modules4top_factors, modules_from_adjacencies), math.py
(masked_rho, masked_rho4pairs), transform.py (module2features_auc1st_impl,
module2df, df2regulons/_regulon4group membership union) and prune.py
(prune2df aggregation order). Modifications: the Dask/multiprocessing
schedulers are replaced by an ordered loop over (database, module) that
concatenates non-empty partial tables exactly as Dask's concat did; the
groupby(target).apply(nlargest) in modules4top_factors is written as an
explicit per-group concat (same rows and order, no pandas deprecation);
regulon score/annotation slots and progress prints that scTidy never exposes
are not ported; masked_rho4pairs runs serially (each pair is independent).
"""
import logging
import traceback
from functools import reduce
from itertools import chain, repeat

import numpy as np
import pandas as pd
from numba import float64, int64, njit

from sctidy.regulon._ctxcore_native import (
    Regulon,
    aucs as calc_aucs,
    derive_rank_cutoff,
    leading_edge,
    recovery,
)

LOGGER = logging.getLogger(__name__)

ACTIVATING_MODULE = "activating"
REPRESSING_MODULE = "repressing"
FIELDS = ('AUC', 'NES', 'MotifSimilarityQvalue', 'OrthologousIdentity',
          'Annotation', 'Context', 'TargetGenes', 'RankAtMax')
_FIELD_DTYPES = {'AUC': np.float64, 'NES': np.float64, 'MotifSimilarityQvalue': np.float64,
                 'OrthologousIdentity': np.float64, 'Annotation': object, 'Context': object,
                 'TargetGenes': object, 'RankAtMax': np.int64}


def empty_enrichment():
    """pyscenic.transform.DF_META_DATA equivalent (empty, typed)."""
    frame = pd.DataFrame({('Enrichment', f): pd.Series(dtype=_FIELD_DTYPES[f]) for f in FIELDS})
    frame.columns = pd.MultiIndex.from_tuples([('Enrichment', f) for f in FIELDS])
    frame.index = pd.MultiIndex.from_arrays([[], []], names=('TF', 'MotifID'))
    return frame


# --- AUCell -----------------------------------------------------------------

def create_rankings(ex_mtx, seed=None):
    return (ex_mtx.sample(frac=1.0, replace=False, axis=1, random_state=seed)
            .rank(axis=1, ascending=False, method="first", na_option="bottom")
            .astype("uint32") - 1)


def aucell(exp_mtx, signatures, auc_threshold=0.05, noweights=False, normalize=False, seed=None):
    """Cells x regulons AUC matrix (pyscenic.aucell.aucell with num_workers=1)."""
    df_rnk = create_rankings(exp_mtx, seed)
    total_genes = len(df_rnk.columns)
    rank_cutoff = derive_rank_cutoff(auc_threshold, total_genes)
    values = df_rnk.values
    columns = []
    for module in signatures:
        module = module.noweights() if noweights else module
        mask = df_rnk.columns.isin(module.genes)
        if not mask.any() or float(mask.sum()) / float(len(module)) < 0.80:
            LOGGER.warning(f"Less than 80% of the genes in {module.name} are present in the expression matrix.")
            columns.append(np.zeros(shape=(df_rnk.shape[0]), dtype=np.float64))
            continue
        weights = np.asarray([module[gene] if gene in module else 1.0 for gene in df_rnk.columns.values[mask]])
        maxauc = float((rank_cutoff + 1) * weights.sum())
        assert maxauc > 0
        sub = values[:, mask]
        from sctidy.regulon._ctxcore_native import auc2d
        columns.append(auc2d(sub, weights, rank_cutoff, maxauc))
    result = pd.DataFrame(np.column_stack(columns) if columns else np.empty((len(df_rnk), 0)),
                          index=df_rnk.index, columns=[m.name for m in signatures])
    return result / result.max(axis=0) if normalize else result


# --- modules from adjacencies -------------------------------------------------

def load_motif_annotations(fname, motif_similarity_fdr=0.001, orthologous_identity_threshold=0.0):
    column_names = ("#motif_id", "gene_name", "motif_similarity_qvalue", "orthologous_identity", "description")
    df = pd.read_csv(fname, sep="\t", index_col=[1, 0], usecols=column_names)
    df.index.names = ["TF", "MotifID"]
    df.rename(columns={"motif_similarity_qvalue": "MotifSimilarityQvalue",
                       "orthologous_identity": "OrthologousIdentity",
                       "description": "Annotation"}, inplace=True)
    return df[(df["MotifSimilarityQvalue"] <= motif_similarity_fdr)
              & (df["OrthologousIdentity"] >= orthologous_identity_threshold)]


@njit(float64(float64[:], float64[:], float64))
def masked_rho(x, y, mask=0.0):
    idx = (x != mask) & (y != mask)
    x_masked = x[idx]
    y_masked = y[idx]
    if (len(x_masked) == 0) or (len(y_masked) == 0):
        return np.nan
    x_demeaned = x_masked - x_masked.mean()
    y_demeaned = y_masked - y_masked.mean()
    cov_xy = np.dot(x_demeaned, y_demeaned)
    std_x = np.sqrt(np.dot(x_demeaned, x_demeaned))
    std_y = np.sqrt(np.dot(y_demeaned, y_demeaned))
    if (std_x * std_y) == 0:
        return np.nan
    return cov_xy / (std_x * std_y)


@njit(float64[:](float64[:, :], int64[:, :], float64))
def masked_rho4pairs(mtx, col_idx_pairs, mask=0.0):
    n = col_idx_pairs.shape[0]
    rhos = np.empty(shape=n, dtype=np.float64)
    for n_idx in range(n):
        x = mtx[:, col_idx_pairs[n_idx, 0]]
        y = mtx[:, col_idx_pairs[n_idx, 1]]
        rhos[n_idx] = masked_rho(x, y, mask)
    return rhos


def _create_idx_pairs(adjacencies, exp_mtx):
    genes = set(adjacencies.TF).union(set(adjacencies.target))
    sorted_genes = sorted(genes)
    assert len(set(exp_mtx.columns).intersection(genes)) == len(genes)
    symbol2idx = dict(zip(sorted_genes, np.nonzero(exp_mtx.columns.isin(sorted_genes))[0]))
    return np.array([[symbol2idx[s1], symbol2idx[s2]] for s1, s2 in zip(adjacencies.TF, adjacencies.target)],
                    dtype=np.int64).reshape(-1, 2)


def add_correlation(adjacencies, ex_mtx, rho_threshold=0.03, mask_dropouts=False):
    assert rho_threshold > 0, "rho_threshold should be greater than 0."
    if mask_dropouts:
        ex_mtx = ex_mtx.sort_index(axis=1)
        rhos = masked_rho4pairs(ex_mtx.values, _create_idx_pairs(adjacencies, ex_mtx), 0.0)
    else:
        # Center once per participating gene and compute only requested edges.
        genes = pd.Index(pd.unique(np.concatenate([adjacencies.TF, adjacencies.target])))
        matrix = ex_mtx.loc[:, genes].to_numpy(dtype=float, copy=True)
        matrix -= matrix.mean(axis=0)
        norm = np.sqrt(np.einsum('ij,ij->j', matrix, matrix))
        with np.errstate(invalid='ignore', divide='ignore'):
            matrix /= norm
        left = genes.get_indexer(adjacencies.TF)
        right = genes.get_indexer(adjacencies.target)
        rhos = np.fromiter((matrix[:, i] @ matrix[:, j] for i, j in zip(left, right)),
                           dtype=float, count=len(left))
        np.clip(rhos, -1., 1., out=rhos)
    regulations = (rhos > rho_threshold).astype(int) - (rhos < -rho_threshold).astype(int)
    return pd.DataFrame(data={"TF": adjacencies["TF"].values, "target": adjacencies["target"].values,
                              "importance": adjacencies["importance"].values,
                              "regulation": regulations, "rho": rhos})


def _regulon(name, tf_name, context, frame):
    return Regulon(name=name, context=context, transcription_factor=tf_name,
                   gene2weight=list(zip(frame["target"].values, frame["importance"].values)))


def modules4thr(adjacencies, threshold, context=frozenset(), pattern="weight>{:.3f}"):
    for tf_name, df_grp in adjacencies[adjacencies["importance"] > threshold].groupby(by="TF"):
        if len(df_grp) > 0:
            yield _regulon(f"Regulon for {tf_name}", tf_name,
                           frozenset([pattern.format(threshold)]).union(context), df_grp)


def modules4top_targets(adjacencies, n, context=frozenset()):
    for tf_name, df_grp in adjacencies.groupby(by="TF"):
        module = df_grp.nlargest(n, "importance")
        if len(module) > 0:
            yield _regulon(f"Regulon for {tf_name}", tf_name, frozenset([f"top{n}"]).union(context), module)


def modules4top_factors(adjacencies, n, context=frozenset()):
    # == adjacencies.groupby('target').apply(lambda g: g.nlargest(n, 'importance'))
    parts = [grp.nlargest(n, "importance") for _, grp in adjacencies.groupby(by="target")]
    if not parts:
        return
    df = pd.concat(parts)
    for tf_name, df_grp in df.groupby(by="TF"):
        if len(df_grp) > 0:
            yield _regulon(tf_name, tf_name, frozenset([f"top{n}perTarget"]).union(context), df_grp)


def modules_from_adjacencies(adjacencies, ex_mtx, thresholds=(0.75, 0.90), top_n_targets=(50,),
                             top_n_regulators=(5, 10, 50), min_genes=20, keep_only_activating=True,
                             rho_threshold=0.03, rho_mask_dropouts=False):
    """pyscenic.utils.modules_from_adjacencies with absolute_thresholds=False, rho_dichotomize=True."""
    ex_mtx = ex_mtx.T[~ex_mtx.columns.duplicated(keep="first")].T.astype(float)
    quantiles = list(adjacencies["importance"].quantile(thresholds))

    def iter_modules(adjc, context):
        yield from chain(
            chain.from_iterable(modules4thr(adjc, thr, context, pattern="weight>{}%".format(frac * 100))
                                for thr, frac in zip(quantiles, thresholds)),
            chain.from_iterable(modules4top_targets(adjc, n, context) for n in top_n_targets),
            chain.from_iterable(modules4top_factors(adjc, n, context) for n in top_n_regulators))

    missing = set(adjacencies["TF"]).union(set(adjacencies["target"])) - set(ex_mtx.columns)
    assert len(missing) == 0, f"Found {len(missing)} genes present in the network (adjacencies) output, but missing from the expression matrix."
    adjacencies = add_correlation(adjacencies, ex_mtx, rho_threshold=rho_threshold, mask_dropouts=rho_mask_dropouts)
    activating = adjacencies[adjacencies["regulation"] > 0.0]
    if keep_only_activating:
        modules_iter = iter_modules(activating, frozenset([ACTIVATING_MODULE]))
    else:
        repressing = adjacencies[adjacencies["regulation"] < 0.0]
        modules_iter = chain(iter_modules(activating, frozenset([ACTIVATING_MODULE])),
                             iter_modules(repressing, frozenset([REPRESSING_MODULE])))
    modules = (m.add(m.transcription_factor) for m in modules_iter)
    return [m for m in modules if len(m) >= min_genes]


# --- cisTarget pruning ----------------------------------------------------------

def _module2features(db, module, motif_annotations, rank_threshold, auc_threshold, nes_threshold,
                     weighted_recovery=False, filter_for_annotation=True):
    """pyscenic.transform.module2features_auc1st_impl."""
    df = db.load(module)
    features, genes, rankings = df.index.values, df.columns.values, df.values
    weights = np.asarray([module[gene] for gene in genes]) if weighted_recovery else np.ones(len(genes))
    if df.empty:
        LOGGER.warning(f"No genes in module {module.name} could be mapped to {db.name}. Skipping this module.")
        return pd.DataFrame(), None, None, genes, None
    aucs = calc_aucs(df, db.total_genes, weights, auc_threshold)
    ness = (aucs - aucs.mean()) / aucs.std()
    enriched_idx = ness >= nes_threshold
    enriched = pd.DataFrame(
        index=pd.MultiIndex.from_tuples(list(zip(repeat(module.transcription_factor), features[enriched_idx])),
                                        names=["TF", "MotifID"]),
        data={"NES": ness[enriched_idx], "AUC": aucs[enriched_idx]})
    if len(enriched) == 0:
        return pd.DataFrame(), None, None, genes, None
    annotated = pd.merge(enriched, motif_annotations, how="left", left_index=True, right_index=True)
    annotated = annotated.sort_values(["MotifSimilarityQvalue", "OrthologousIdentity"], ascending=[False, True])
    annotated = annotated[~annotated.index.duplicated(keep="last")]
    annotated_idx = (pd.notnull(annotated["Annotation"]) if filter_for_annotation
                     else np.full((len(enriched),), True))
    if len(annotated[annotated_idx]) == 0:
        return pd.DataFrame(), None, None, genes, None
    rccs, _ = recovery(df, db.total_genes, weights, rank_threshold, auc_threshold, no_auc=True)
    avg2stdrcc = rccs.mean(axis=0) + 2.0 * rccs.std(axis=0)
    # Upstream indexes the enriched (unsorted) rows with the mask of the sorted,
    # deduplicated annotation table positionally; preserved for parity.
    mask = np.asarray(annotated_idx)
    rccs = rccs[enriched_idx, :][mask, :]
    rankings = rankings[enriched_idx, :][mask, :]
    annotated = annotated[annotated_idx].copy()
    context = frozenset(chain(module.context, [db.name]))
    annotated["Context"] = len(annotated) * [context]
    return annotated, rccs, rankings, genes, avg2stdrcc


def module2df(db, module, motif_annotations, *, rank_threshold, auc_threshold, nes_threshold,
              weighted_recovery=False, filter_for_annotation=True):
    """pyscenic.transform.module2df (return_recovery_curves=False)."""
    try:
        annotated, rccs, rankings, genes, avg2stdrcc = _module2features(
            db, module, motif_annotations, rank_threshold, auc_threshold, nes_threshold,
            weighted_recovery=weighted_recovery, filter_for_annotation=filter_for_annotation)
    except MemoryError:
        LOGGER.error(f'Unable to process "{module.name}" on database "{db.name}" because ran out of memory. '
                     f'Stacktrace:\n{traceback.format_exc()}')
        return empty_enrichment()
    frac_missing = float(len(module) - len(genes)) / len(module)
    if frac_missing >= 0.20:
        LOGGER.warning(f"Less than 80% of the genes in {module.name} could be mapped to {db.name}. "
                       "Skipping this module.")
        return empty_enrichment()
    if len(annotated) == 0:
        return empty_enrichment()
    weights = np.array([module[gene] for gene in genes])
    targets, rank_at_max = [], []
    for i in range(len(annotated)):
        # Upstream applies leading_edge4row to object-dtype rows; argsort on the
        # object ranking keeps identical tie handling.
        pairs, ram = leading_edge(rccs[i].astype(object), avg2stdrcc, rankings[i].astype(object), genes, weights)
        targets.append(pairs)
        rank_at_max.append(int(ram))
    out = pd.DataFrame({
        ('Enrichment', 'AUC'): annotated["AUC"].to_numpy(dtype=np.float64),
        ('Enrichment', 'NES'): annotated["NES"].to_numpy(dtype=np.float64),
        ('Enrichment', 'MotifSimilarityQvalue'): annotated["MotifSimilarityQvalue"].to_numpy(),
        ('Enrichment', 'OrthologousIdentity'): annotated["OrthologousIdentity"].to_numpy(),
        ('Enrichment', 'Annotation'): annotated["Annotation"].to_numpy(dtype=object),
        ('Enrichment', 'Context'): annotated["Context"].to_numpy(dtype=object),
        ('Enrichment', 'TargetGenes'): pd.Series(targets, dtype=object).to_numpy(),
        ('Enrichment', 'RankAtMax'): np.asarray(rank_at_max, dtype=np.int64),
    }, index=annotated.index)
    out.columns = pd.MultiIndex.from_tuples(list(out.columns))
    return out


def prune2df(dbs, modules, motif_annotations, *, rank_threshold, auc_threshold, nes_threshold,
             weighted_recovery=False, filter_for_annotation=True):
    """Concatenate module2df over databases (outer) and modules (inner)."""
    parts = [module2df(db, module, motif_annotations, rank_threshold=rank_threshold,
                       auc_threshold=auc_threshold, nes_threshold=nes_threshold,
                       weighted_recovery=weighted_recovery, filter_for_annotation=filter_for_annotation)
             for db in dbs for module in modules]
    parts = [p for p in parts if len(p)]
    return pd.concat(parts) if parts else empty_enrichment()


# --- regulons from enriched motifs ----------------------------------------------

def df2regulons(df):
    """Union of per-motif leading edges per (TF, Type): pyscenic.transform.df2regulons."""
    assert not df.empty, "Signatures dataframe is empty!"
    df = df.copy()
    if df.columns.nlevels == 2:
        df.columns = df.columns.droplevel(0)
    df["Type"] = [REPRESSING_MODULE if REPRESSING_MODULE in ctx else ACTIVATING_MODULE for ctx in df["Context"]]
    regulons = []
    for (tf_name, interaction_type), df_grp in df.groupby(by=["TF", "Type"]):
        context = frozenset([interaction_type])
        name = "{}{}".format(tf_name, "(-)" if REPRESSING_MODULE in context else "(+)")
        df_selected = df_grp.sort_values(by="NES", ascending=False)
        first = df_selected.head(1).reset_index()
        motif_logo = "{}.png".format(first["MotifID"].values[0]) if len(df_selected) > 0 else ""
        rows = (Regulon(name=name, context=context, transcription_factor=tf_name, gene2weight=row["TargetGenes"])
                for _, row in df_grp.iterrows())
        regulons.append(reduce(Regulon.union, rows).copy(context=frozenset(set(context).union({motif_logo}))))
    return regulons
