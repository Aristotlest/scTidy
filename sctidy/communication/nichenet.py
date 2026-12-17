"""NicheNet ligand activity, target and prioritization analysis (native port).

Port of nichenetr 2.2.1.1 (Browaeys et al. 2020, Nat Methods 17:159-162;
GPL-3; source commit 66f90d5) for AnnData/sctidy_object inputs:

* :func:`predict_ligand_activities` -- ``predict_ligand_activities`` (single
  ligand AUROC/AUPR/corrected AUPR/Pearson with ROCR curves and caTools trapz);
* :func:`get_weighted_ligand_target_links`,
  :func:`get_weighted_ligand_receptor_links` and
  :func:`prepare_ligand_target_visualization`;
* :func:`get_expressed_genes` -- fraction-of-cells rule on the log1p source;
* :func:`run_nichenet` -- ``nichenet_seuratobj_aggregate`` (receiver
  condition DE with the Seurat FindMarkers port of :mod:`sctidy.annotation.markers`);
* :func:`generate_info_tables` and :func:`generate_prioritization_tables` --
  the v2 prioritization;
* :func:`plot_nichenet_ligand_target_heatmap` -- plotnine heatmap of prepared
  output (never recomputes).

The prior model comes from :mod:`sctidy.communication.nichenet_prior` (never bundled).
Nothing is stored on the input or saved. See docs/NICHENET.md for every
deviation from nichenetr.
"""
from collections.abc import Mapping
import numbers

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from sctidy.core._api_utils import check_retired_stat_columns, require_single_cell
from sctidy.core._species import resolve_species
from sctidy._utils.paths import SKIP_PACKAGE_FRAMES
from sctidy.core._threads import single_threaded
from sctidy._r.stats import r_mean, r_quantile7
from sctidy.core._boundary import sctidy_io
from sctidy._utils.checks import _positive_integral as _positive_int
from sctidy.core.plot_data import _plot_data_decorator as plot_data
from sctidy.core._idents import resolve_groupby

NICHENETR_VERSION = '2.2.1.1'
NICHENETR_COMMIT = '66f90d5'
_PROVENANCE = {
    'method': 'NicheNet (Browaeys et al. 2020, Nat Methods 17:159-162)',
    'port_of': f'nichenetr {NICHENETR_VERSION} (commit {NICHENETR_COMMIT})',
    'license': 'GPL-3.0 (nichenetr); prior CC-BY-4.0 (Zenodo 10.5281/zenodo.7074291)',
}
WEIGHT_NAMES = ('de_ligand', 'de_receptor', 'activity_scaled', 'exprs_ligand', 'exprs_receptor',
                'ligand_condition_specificity', 'receptor_condition_specificity')


# --------------------------------------------------------------------------
# small R-semantics helpers
# --------------------------------------------------------------------------
def _strings(values, name, *, allow_empty=False):
    if isinstance(values, str):
        values = [values]
    if isinstance(values, (pd.Series, pd.Index, np.ndarray)):
        values = list(values)
    if not isinstance(values, (list, tuple)):
        raise TypeError(f'{name} must be a string or a list of strings')
    if any(not isinstance(x, str) or not x for x in values):
        raise ValueError(f'{name} must contain nonempty strings')
    if not values and not allow_empty:
        raise ValueError(f'{name} must not be empty')
    return list(values)


def _unique(values):
    """R ``unique``: first occurrences, original order."""
    return list(dict.fromkeys(values))


def _intersect(x, y):
    """R ``intersect(x, y)``: unique elements of ``x`` that occur in ``y``."""
    ys = set(y)
    return [v for v in _unique(x) if v in ys]


def _fraction(value, name):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real)
            or not np.isfinite(value) or not 0 <= value <= 1):
        raise ValueError(f'{name} must be a number in [0, 1]')
    return float(value)


def _real(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real) \
            or not np.isfinite(value):
        raise ValueError(f'{name} must be a finite number')
    return float(value)


def _rank_average(x, *, na_last):
    """R ``rank(x, ties.method = 'average', na.last = na_last)`` ('keep' keeps NA)."""
    x = np.asarray(x, dtype=np.float64)
    nas = np.isnan(x)
    from scipy.stats import rankdata
    out = np.full(x.size, np.nan)
    if (~nas).any():
        out[~nas] = rankdata(x[~nas], method='average')
    if na_last is False:
        out[~nas] += nas.sum()
        out[nas] = np.arange(1, nas.sum() + 1)
    elif na_last is True:
        out[nas] = (~nas).sum() + np.arange(1, nas.sum() + 1)
    return out


def _scaled_rank(x):
    rank = _rank_average(x, na_last=False)
    return rank / rank.max() if rank.size else rank


def _scale_quantile_adapted(x, outlier_cutoff=0.0):
    """nichenetr ``scale_quantile_adapted``: quantile-clipped [0, 1] scaling plus 0.001."""
    x = np.asarray(x, dtype=np.float64)
    finite = x[~np.isnan(x)]
    # R quantile() of an empty vector is NA
    low = r_quantile7(finite, np.array([outlier_cutoff]))[0] if finite.size else np.nan
    high = r_quantile7(finite, np.array([1 - outlier_cutoff]))[0] if finite.size else np.nan
    divisor = high - low
    if divisor == 0:
        divisor = 1.0
    y = (x + (-low)) * (1 / divisor)
    y = np.where(y > 1, 1.0, y)
    y = np.where(y < 0, 0.0, y)
    return y + 0.001


def _r_sd(x):
    x = np.asarray(x, dtype=np.float64)
    if x.size < 2:
        return np.nan
    m = r_mean(x)
    return np.sqrt(np.sum((x - m) ** 2) / (x.size - 1))


def _scaling_zscore(x):
    """nichenetr ``scaling_zscore`` (NA removed for mean/sd)."""
    x = np.asarray(x, dtype=np.float64)
    if x.size == 1:
        return np.zeros(1)
    finite = x[~np.isnan(x)]
    sd = _r_sd(finite)
    if np.isnan(sd):
        raise ValueError('scaling_zscore: fewer than two non-missing activities')
    mean = r_mean(finite)
    return (x - mean) / sd if sd > 0 else x - mean


def _r_cor(x, y):
    """Pearson correlation as R ``cor``: NA when either vector is constant."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    xm, ym = x - r_mean(x), y - r_mean(y)
    sxx, syy = np.sum(xm * xm), np.sum(ym * ym)
    if sxx == 0 or syy == 0:
        return np.nan
    value = np.sum(xm * ym) / np.sqrt(sxx) / np.sqrt(syy)
    return float(min(1.0, max(-1.0, value)))


def _trapz(x, y):
    """caTools ``trapz``."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    return float(np.dot(x[1:] - x[:-1], y[1:] + y[:-1]) / 2)


def _arrange_desc(frame, column):
    """dplyr ``arrange(-column)``: stable, missing values last."""
    values = frame[column].to_numpy(dtype=np.float64)
    order = np.argsort(-values, kind='stable')
    return frame.iloc[order].reset_index(drop=True)


def _join(left, right, on=None):
    """dplyr ``inner_join``: natural join by default; rows in x order, then y order."""
    if on is None:
        on = [c for c in left.columns if c in right.columns]
    if not on:
        raise ValueError('no common columns to join on')
    lpos, rpos = '__sctidy_lpos', '__sctidy_rpos'
    merged = pd.merge(left.reset_index(drop=True).assign(**{lpos: np.arange(len(left))}),
                      right.reset_index(drop=True).assign(**{rpos: np.arange(len(right))}),
                      on=list(on), how='inner', suffixes=('_x', '_y'))
    merged = merged.sort_values([lpos, rpos], kind='stable')
    return merged.drop(columns=[lpos, rpos]).reset_index(drop=True)


def _distinct(frame, columns=None):
    frame = frame if columns is None else frame[list(columns)]
    return frame.drop_duplicates(keep='first').reset_index(drop=True)


# --------------------------------------------------------------------------
# prior validation
# --------------------------------------------------------------------------
def _ligand_target_matrix(matrix):
    if not isinstance(matrix, pd.DataFrame):
        raise TypeError('ligand_target_matrix must be a DataFrame (genes x ligands)')
    if not matrix.index.is_unique or not matrix.columns.is_unique:
        raise ValueError('ligand_target_matrix gene and ligand names must be unique')
    if any(dtype.kind != 'f' for dtype in matrix.dtypes):
        raise ValueError('ligand_target_matrix must hold floating point values')
    return matrix


def _network(frame, name, columns=('from', 'to')):
    if not isinstance(frame, pd.DataFrame) or any(c not in frame.columns for c in columns):
        raise ValueError(f'{name} must be a DataFrame with columns {", ".join(columns)}')
    return frame


def _prior(prior, species, cache_dir):
    if prior is None:
        from sctidy.communication.nichenet_prior import load_nichenet_prior
        prior = load_nichenet_prior(species=species, cache_dir=cache_dir)
    if not isinstance(prior, Mapping) or any(
            k not in prior for k in ('ligand_target_matrix', 'lr_network', 'weighted_networks')):
        raise ValueError('prior must be the dict returned by load_nichenet_prior')
    manifest = prior.get('manifest')
    if isinstance(manifest, Mapping) and manifest.get('species') not in (None, species):
        raise ValueError(f"prior is for species={manifest.get('species')!r} but "
                         f"species={species!r} was requested")
    weighted = prior['weighted_networks']
    if not isinstance(weighted, Mapping) or 'lr_sig' not in weighted:
        raise ValueError("prior['weighted_networks'] must contain 'lr_sig'")
    return (_ligand_target_matrix(prior['ligand_target_matrix']),
            _network(prior['lr_network'], 'lr_network'),
            _network(weighted['lr_sig'], "weighted_networks['lr_sig']", ('from', 'to', 'weight')),
            manifest)


# --------------------------------------------------------------------------
# ligand activity prediction
# --------------------------------------------------------------------------
def _classification(prediction, response):
    """``classification_evaluation_continuous_pred`` reduced to the reported metrics."""
    if np.all(response == response[0]) and np.all(prediction == prediction[0]):
        return np.nan, np.nan, np.nan, np.nan
    n_pos = int(response.sum())
    n_neg = response.size - n_pos
    if n_pos == 0 or n_neg == 0:
        raise ValueError('ROCR: the response must contain both target and background genes '
                         'present in ligand_target_matrix')
    order = np.argsort(-prediction, kind='stable')
    ordered = prediction[order]
    labels = response[order]
    tp = np.cumsum(labels)
    fp = np.cumsum(~labels)
    last = np.ones(ordered.size, dtype=bool)
    last[:-1] = ordered[1:] != ordered[:-1]
    tp = np.concatenate([[0], tp[last]]).astype(np.float64)
    fp = np.concatenate([[0], fp[last]]).astype(np.float64)
    tpr = tp / n_pos
    with np.errstate(invalid='ignore', divide='ignore'):
        precision = tp / (fp + tp)
    precision[np.isnan(precision)] = 1.0
    aupr = _trapz(tpr, precision)
    spec = (n_neg - fp) / n_neg
    auroc = _trapz(1 - spec, tpr)
    pearson = _r_cor(prediction, response.astype(np.float64))
    return auroc, aupr, aupr - n_pos / response.size, pearson


@single_threaded
def predict_ligand_activities(gene_set, *, background_expressed_genes, ligand_target_matrix,
                              potential_ligands):
    """Rank ligands by how well their target potentials predict ``gene_set``.

    Port of nichenetr ``predict_ligand_activities(single = TRUE)``: the response
    is ``background_expressed_genes`` without the gene set (FALSE) followed by
    the gene set (TRUE), restricted to genes of ``ligand_target_matrix``. For
    each ligand the matrix column is the prediction; AUROC and AUPR follow
    ROCR (score-descending cutoffs, tied scores grouped) with caTools trapezoid
    integration, ``aupr_corrected = aupr - n_target / n_genes`` and
    ``pearson`` is the correlation with the 0/1 response (NaN when constant).

    Returns a DataFrame ``test_ligand, auroc, aupr, aupr_corrected, pearson``
    in ``potential_ligands`` order (not sorted, like nichenetr).

    Parameters
    ----------
    gene_set : required
        Gene or nonempty list of genes of interest (the positive response).
    background_expressed_genes : required
        List of background genes; must contain genes outside ``gene_set``.
    ligand_target_matrix : required
        Genes x ligands float ``pandas.DataFrame`` of regulatory potentials (unique names), e.g.
        from ``load_nichenet_prior``.
    potential_ligands : required
        Ligand or nonempty list of ligands to score; all must be matrix columns.

    Returns
    -------
    ``pandas.DataFrame`` with columns ``test_ligand``, ``auroc``, ``aupr``, ``aupr_corrected``
    (``aupr - n_target / n_genes``), ``pearson`` (NaN when constant), in ``potential_ligands``
    order (unsorted).

    Examples
    --------
    >>> from sctidy.communication.nichenet import predict_ligand_activities
    >>> ligand_activities = predict_ligand_activities(receiver_gene_set, background_expressed_genes=background_genes, ligand_target_matrix=prior['ligand_target_matrix'], potential_ligands=['IFNG', 'TNF', 'IL1B'])
    """
    gene_set = _strings(gene_set, 'gene_set')
    background = _strings(background_expressed_genes, 'background_expressed_genes',
                          allow_empty=True)
    ligands = _strings(potential_ligands, 'potential_ligands')
    matrix = _ligand_target_matrix(ligand_target_matrix)
    missing = [x for x in _unique(ligands) if x not in matrix.columns]
    if missing:
        raise ValueError(f'ligands not in ligand_target_matrix: {missing[:10]}')
    in_geneset = set(gene_set)
    background = [g for g in background if g not in in_geneset]
    genes = background + gene_set
    if len(background) == 0:
        raise ValueError('all genes have same response: background_expressed_genes has no '
                         'genes outside gene_set')
    response = np.concatenate([np.zeros(len(background), bool), np.ones(len(gene_set), bool)])
    rows = matrix.index.get_indexer(genes)
    keep = rows >= 0
    if not keep.any():
        raise ValueError("Gene names in response don't accord to gene names in "
                         'ligand-target matrix (did you consider differences human-mouse namings?)')
    rows, response = rows[keep], response[keep]
    cols = matrix.columns.get_indexer(ligands)
    values = matrix.to_numpy(dtype=np.float64, copy=False)
    out = []
    for ligand, col in zip(ligands, cols):
        prediction = np.asarray(values[rows, col], dtype=np.float64)
        if not np.isfinite(prediction).all():
            # nichenetr stops here too: sd(prediction) is NaN in evaluate_target_prediction
            raise ValueError(f'ligand_target_matrix has missing or infinite values for ligand '
                             f'{ligand!r}')
        out.append((ligand, *_classification(prediction, response)))
    return pd.DataFrame(out, columns=['test_ligand', 'auroc', 'aupr', 'aupr_corrected', 'pearson'])


@single_threaded
def get_weighted_ligand_target_links(ligand, *, gene_set, ligand_target_matrix, n=250):
    """Gene-set targets among the top-``n`` regulatory potentials of one ligand.

    nichenetr ``get_weighted_ligand_target_links``: the threshold is the
    ``n``-th largest score (ties at the threshold are all kept); targets are
    matrix genes at or above it that are in ``gene_set``, in matrix row order.
    With no target a single row ``(ligand, NaN, NaN)`` is returned, as in R.

    Parameters
    ----------
    ligand : required
        Ligand name (string); must be a matrix column.
    gene_set : required
        Gene or list of genes of interest.
    ligand_target_matrix : required
        Genes x ligands float ``pandas.DataFrame`` of regulatory potentials.
    n : default 250
        Positive integer number of top-scoring targets considered.

    Returns
    -------
    ``pandas.DataFrame`` with columns ``ligand``, ``target``, ``weight``.

    Examples
    --------
    >>> from sctidy.communication.nichenet import get_weighted_ligand_target_links
    >>> links = get_weighted_ligand_target_links('IFNG', gene_set=receiver_gene_set, ligand_target_matrix=prior['ligand_target_matrix'], n=250)
    """
    if not isinstance(ligand, str):
        raise TypeError('ligand must be a string')
    gene_set = _strings(gene_set, 'gene_set')
    n = _positive_int(n, 'n')
    matrix = _ligand_target_matrix(ligand_target_matrix)
    if ligand not in matrix.columns:
        raise ValueError(f'ligand {ligand!r} is not in ligand_target_matrix')
    column = matrix[ligand].to_numpy(dtype=np.float64)
    finite = column[~np.isnan(column)]
    threshold = np.sort(finite)[::-1][:n].min()
    selected = matrix.index[column >= threshold]
    targets = _intersect(list(selected), gene_set)
    if not targets:
        return pd.DataFrame({'ligand': [ligand], 'target': [np.nan], 'weight': [np.nan]})
    return pd.DataFrame({'ligand': ligand, 'target': targets,
                         'weight': matrix.loc[targets, ligand].to_numpy(dtype=np.float64)})


def _cor_columns(matrix):
    """R ``cor(matrix)`` reproduced bit for bit (stats/src/cov.c, complete data).

    R accumulates column means (with a second refinement pass) and
    cross-products sequentially in C ``long double`` and divides by the
    standard deviations in double. Rows with identical profiles have
    correlation 1 up to rounding noise, and ``hclust`` orders those near-ties
    by that noise, so the arithmetic is mirrored exactly (NumPy ``longdouble``
    is the same x87 extended type on x86-64 Linux). NaN where a column is
    constant, as R's NA.
    """
    x = np.asarray(matrix, dtype=np.float64)
    n, m = x.shape
    ld = np.longdouble
    xl = x.astype(ld)
    mean = np.add.accumulate(xl, axis=0)[-1] / ld(n)
    refine = np.add.accumulate(xl - mean, axis=0)[-1]
    mean = np.where(np.isfinite(mean.astype(np.float64)), mean + refine / ld(n), mean)
    centered = xl - mean.astype(np.float64).astype(ld)
    cov = np.empty((m, m))
    for i in range(m):
        cross = np.add.accumulate(centered[:, i:i + 1] * centered[:, :i + 1], axis=0)[-1]
        cov[i, :i + 1] = (cross / ld(n - 1)).astype(np.float64)
        cov[:i + 1, i] = cov[i, :i + 1]
    sd = np.sqrt(np.diag(cov).copy())
    out = np.eye(m)
    for i in range(m):
        for j in range(i):
            if sd[i] == 0 or sd[j] == 0:
                value = np.nan
            else:
                value = min(1.0, max(-1.0, cov[i, j] / (sd[i] * sd[j])))
            out[i, j] = out[j, i] = value
    return out


def _hclust_order(distance_input, labels, *, method):
    from sctidy._r.hclust import r_dist, r_hclust
    if not np.isfinite(distance_input).all():
        raise ValueError('hierarchical ordering failed: correlation is undefined for a constant '
                         'row/column (R hclust raises the same NA/NaN/Inf error)')
    distance = r_dist(distance_input, method)
    _, _, order = r_hclust(distance, 'ward.D2')
    return [labels[i] for i in order]


@single_threaded
def prepare_ligand_target_visualization(ligand_target_df, *, ligand_target_matrix, cutoff=0.25):
    """Ligand-target potential matrix for plotting (nichenetr port).

    Scores below the ``cutoff`` quantile (R type 7) of ``ligand_target_df``
    weights are zeroed; targets/ligands without any remaining link are
    dropped; rows and columns are ordered by ``hclust(dist(1 - cor), 'ward.D2')``
    with R's tie handling. Returns a DataFrame targets x ligands.

    Parameters
    ----------
    ligand_target_df : required
        ``pandas.DataFrame`` with columns ``ligand``, ``target``, ``weight`` and no missing links
        (e.g. concatenated ``get_weighted_ligand_target_links`` results with NA rows dropped).
    ligand_target_matrix : required
        Genes x ligands float ``pandas.DataFrame`` of regulatory potentials.
    cutoff : default 0.25
        Quantile in ``[0, 1]`` of the link weights below which scores are zeroed.

    Returns
    -------
    ``pandas.DataFrame`` (targets x ligands) of regulatory potentials in clustered order.

    Examples
    --------
    >>> from sctidy.communication.nichenet import prepare_ligand_target_visualization
    >>> target_matrix = prepare_ligand_target_visualization(ligand_target_df, ligand_target_matrix=prior['ligand_target_matrix'], cutoff=0.33)
    """
    if not isinstance(ligand_target_df, pd.DataFrame) or any(
            c not in ligand_target_df for c in ('ligand', 'target', 'weight')):
        raise ValueError('ligand_target_df must have columns ligand, target, weight')
    cutoff = _fraction(cutoff, 'cutoff')
    matrix = _ligand_target_matrix(ligand_target_matrix)
    weights = ligand_target_df['weight'].to_numpy(dtype=np.float64)
    if np.isnan(weights).any() or ligand_target_df['target'].isna().any():
        raise ValueError('ligand_target_df contains missing links; drop them first (R drop_na)')
    threshold = r_quantile7(weights, np.array([cutoff]))[0] if weights.size else np.nan
    targets = _unique(ligand_target_df['target'])
    ligands = _unique(ligand_target_df['ligand'])
    vis = matrix.loc[targets, ligands].to_numpy(dtype=np.float64, copy=True)
    vis[vis < threshold] = 0
    keep_t = vis.sum(axis=1) > 0
    keep_l = vis.sum(axis=0) > 0
    vis = vis[keep_t][:, keep_l]
    targets = [t for t, k in zip(targets, keep_t) if k]
    ligands = [x for x, k in zip(ligands, keep_l) if k]
    if vis.shape[0] > 1 and vis.shape[1] > 1:
        order_t = _hclust_order(1 - _cor_columns(vis.T), targets, method='euclidean')
        order_l = _hclust_order(1 - _cor_columns(vis), ligands, method='euclidean')
    else:
        order_t, order_l = targets, ligands
    frame = pd.DataFrame(vis, index=pd.Index(targets, dtype=object),
                         columns=pd.Index(ligands, dtype=object))
    return frame.loc[order_t, order_l]


@single_threaded
def get_weighted_ligand_receptor_links(best_upstream_ligands, *, expressed_receptors, lr_network,
                                       weighted_networks_lr_sig):
    """Weighted ligand-receptor links of the top ligands to expressed receptors.

    nichenetr ``get_weighted_ligand_receptor_links``: ``lr_sig`` rows (in their
    order) whose pair is in ``lr_network`` and whose ligand is a top ligand
    and receptor an expressed receptor of such a ligand. Columns from, to, weight.

    Parameters
    ----------
    best_upstream_ligands : required
        Ligand or nonempty list of top ligands.
    expressed_receptors : required
        List of receptors expressed in the receiver (may be empty).
    lr_network : required
        Ligand-receptor ``pandas.DataFrame`` with columns ``from``, ``to``.
    weighted_networks_lr_sig : required
        Weighted ligand-signalling ``pandas.DataFrame`` with columns ``from``, ``to``, ``weight``
        (prior ``weighted_networks['lr_sig']``).

    Returns
    -------
    ``pandas.DataFrame`` with columns ``from``, ``to``, ``weight``.

    Examples
    --------
    >>> from sctidy.communication.nichenet import get_weighted_ligand_receptor_links
    >>> lr_links = get_weighted_ligand_receptor_links(['IFNG', 'TNF'], expressed_receptors=expressed_receptors, lr_network=prior['lr_network'], weighted_networks_lr_sig=prior['weighted_networks']['lr_sig'])
    """
    ligands = set(_strings(best_upstream_ligands, 'best_upstream_ligands'))
    receptors = set(_strings(expressed_receptors, 'expressed_receptors', allow_empty=True))
    lr = _distinct(_network(lr_network, 'lr_network'), ['from', 'to'])
    lr_sig = _network(weighted_networks_lr_sig, 'weighted_networks_lr_sig', ('from', 'to', 'weight'))
    weighted = _join(lr_sig[['from', 'to', 'weight']], lr, on=['from', 'to'])
    top = lr[lr['from'].isin(ligands) & lr['to'].isin(receptors)]
    best_receptors = set(top['to'])
    mask = weighted['from'].isin(ligands) & weighted['to'].isin(best_receptors)
    return weighted[mask].reset_index(drop=True)


# --------------------------------------------------------------------------
# expression input
# --------------------------------------------------------------------------
def _adata(data, function):
    from sctidy.core.tidy_object import sctidy_object
    require_single_cell(data, function)
    a = data.adata if isinstance(data, sctidy_object) else data
    if not isinstance(a, ad.AnnData):
        raise TypeError('data must be AnnData or sctidy_object')
    if a.isbacked:
        raise ValueError('backed AnnData is unsupported; call .to_memory() explicitly')
    return a


def _log1p_source(a, source):
    """CSR log1p-normalized matrix and its gene names (no stored zeros)."""
    from sctidy.core.single_cell import _source
    from sctidy.core._adata_utils import _log_matrix
    if not isinstance(source, str):
        raise ValueError("source must be 'X', 'raw' or 'layer:<key>'")
    _, var = _source(a, source)
    root = a.uns.get('sctidy', {})
    sources = root.get('sources', {}) if isinstance(root, Mapping) else None
    entry = sources.get(source) if isinstance(sources, Mapping) else None
    if not isinstance(entry, Mapping) or entry.get('kind') != 'log1p_normalized':
        raise ValueError("source must be registered as kind='log1p_normalized' "
                         "(uns['sctidy']['sources']); NicheNet uses the natural-log1p "
                         "normalized expression (Seurat 'data' layer)")
    matrix = _log_matrix(a, source)
    matrix.eliminate_zeros()
    return matrix, pd.Index(var.index)


def _labels(a, column, name):
    if not isinstance(column, str) or column not in a.obs:
        raise ValueError(f'{name} must name an existing obs column')
    values = a.obs[column]
    if values.isna().any():
        raise ValueError(f'{name} column {column!r} contains missing labels')
    if isinstance(values.dtype, pd.CategoricalDtype):
        present = set(values.astype(object))
        levels = [c for c in values.cat.categories if c in present]
        return values.astype(object).to_numpy(), levels
    values = values.astype(str).to_numpy(dtype=object)
    return values, sorted(set(values))


def _expressed(matrix, genes, cells, pct):
    n = cells.size
    detected = np.diff(matrix[cells].tocsc().indptr)
    return [g for g, d in zip(genes, detected) if d / n >= pct]


@single_threaded
def get_expressed_genes(data, *, source=None, groupby=None, cell_type, pct=0.10):
    """Genes detected (value > 0) in at least ``pct`` of the cells of ``cell_type``.

    nichenetr ``get_expressed_genes`` on the log1p-normalized ``source``;
    ``cell_type`` may be one label or a list (cells of all of them are pooled).
    Returns gene names in source order.

    Parameters
    ----------
    data : required
        In-memory single-cell ``AnnData`` or ``sctidy_object``.
    source : default None
        Expression source (``'X'``, ``'raw'`` or ``'layer:<key>'``) registered as
        ``kind='log1p_normalized'`` in ``uns['sctidy']['sources']``. ``None`` picks the one source
        registered as natural-log1p normalized in ``uns['sctidy']['sources']`` (``'layer:lognorm'``
        after ``normalize_log1p``, ``'layer:data'`` for a Seurat object whose ``data`` layer
        reproduces LogNormalize); among several the object default (``set_default_source``)
        chooses, otherwise it raises, as it does when there is none.
    groupby : default None
        ``obs`` column with cell types (no missing labels). ``None`` uses the active identity
        (``uns['sctidy']['defaults']['idents']``, set by ``set_idents``, ``find_clusters`` or
        ``run_samples_clustering``) and raises when none is recorded.
    cell_type : required
        Cell type label or list of labels present in ``groupby``.
    pct : default 0.1
        Minimum detection fraction in ``[0, 1]``.

    Returns
    -------
    ``list`` of gene names in source order.

    Examples
    --------
    >>> from sctidy.communication.nichenet import get_expressed_genes
    >>> receiver_genes = get_expressed_genes(adata, source='layer:lognorm', groupby='celltype', cell_type='Monocyte', pct=0.1)
    """
    groupby = resolve_groupby(data, groupby, caller='get_expressed_genes')
    a = _adata(data, 'get_expressed_genes')
    pct = _fraction(pct, 'pct')
    from sctidy.core._sources import LOG1P, resolve_source
    matrix, genes = _log1p_source(a, resolve_source(a, source, LOG1P))
    labels, _ = _labels(a, groupby, 'groupby')
    wanted = _strings(cell_type, 'cell_type')
    present = set(labels)
    missing = [x for x in wanted if x not in present]
    if missing:
        raise ValueError(f'cell types not in {groupby!r}: {missing}')
    cells = np.flatnonzero(np.isin(labels, wanted))
    return _expressed(matrix, genes, cells, pct)


def _find_markers(csc, expm1, names, cells1, cells2, *, n_total, min_pct=0.01,
                  logfc_threshold=0.1, what='FindMarkers'):
    """Seurat ``FindMarkers`` (wilcox, presto) for two explicit cell sets."""
    from sctidy.annotation.markers import _seurat_prefilter, _seurat_wilcox_table
    for i, cells in enumerate((cells1, cells2), start=1):
        if cells.size < 3:
            raise ValueError(f'{what}: cell group {i} has fewer than 3 cells')
    tested, fc, pct1, pct2 = _seurat_prefilter(
        csc, expm1, cells1, cells2, min_pct=min_pct, min_diff_pct=-np.inf,
        logfc_threshold=logfc_threshold, only_pos=False, pseudocount=1.0, log=np.log2)
    columns = ['gene_id', 'p_value', 'avg_log2_fc', 'pct_1', 'pct_2', 'adjusted_p_value']
    if tested.size == 0:
        return pd.DataFrame({c: pd.Series(dtype=object if c == 'gene_id' else float)
                             for c in columns})
    table = _seurat_wilcox_table(csc, np.asarray(names, dtype=object), cells1, cells2, tested,
                                 fc, pct1, pct2, fc_name='avg_log2_fc', only_pos=False,
                                 n_total=n_total)
    return table[columns].reset_index(drop=True)


def _csc_pair(matrix, features=None):
    csc = matrix.tocsc()
    if features is not None:
        csc = csc[:, features]
    expm1 = csc.copy()
    expm1.data = np.expm1(expm1.data)
    return csc, expm1


def _cells(labels, values):
    return np.flatnonzero(np.isin(labels, values))


# --------------------------------------------------------------------------
# one-shot workflow
# --------------------------------------------------------------------------
@plot_data
@sctidy_io
@single_threaded
def run_nichenet(data, *, source=None, groupby=None, receiver, condition_column, condition_oi,
                 condition_reference, sender='all', species=None, prior=None,
                 cache_dir=None, expression_pct=0.10, log2_fc_cutoff=0.25, regulation='DE',
                 filter_top_ligands=True, top_n_ligands=30, top_n_targets=200,
                 cutoff_visualization=0.33):
    """NicheNet analysis of a receiver's condition response (``nichenet_seuratobj_aggregate``).

    ``groupby`` holds the cell types (Seurat identities); ``receiver`` and
    ``sender`` ('all', 'undefined' or labels) select cell types. Steps, with
    nichenetr defaults:

    1. expressed genes: detected in >= ``expression_pct`` of a cell type's cells;
    2. receiver DE: Seurat FindMarkers (wilcox, ``min.pct = expression_pct``,
       ``logfc.threshold = 0.1``, Bonferroni over all features) of
       ``condition_oi`` vs ``condition_reference`` within the receiver;
       ``regulation`` 'DE'/'up'/'down' keeps ``adjusted_p_value <= 0.05`` genes with
       ``|avg_log2_fc|``/``avg_log2_fc``/``-avg_log2_fc`` >= ``log2_fc_cutoff``;
    3. potential ligands: expressed ligands with an expressed receptor;
    4. :func:`predict_ligand_activities`, ranked by ``aupr_corrected``
       (``rank`` uses average ties); the top ``top_n_ligands`` (ties kept,
       dplyr ``top_n``) are followed up;
    5. ligand-target links (top ``top_n_targets`` targets in the gene set) and
       :func:`prepare_ligand_target_visualization` (``cutoff_visualization``);
    6. ligand-receptor weights and binary-distance ward.D2 ordering;
    7. sender DE log fold changes of the potential ligands per sender type
       (Seurat FindMarkers defaults), missing values set to 0.

    ``prior`` is the dict of :func:`sctidy.communication.nichenet_prior.load_nichenet_prior`
    (loaded from ``cache_dir`` when omitted). Plots are not produced here; see
    :func:`plot_nichenet_ligand_target_heatmap`. Returns one dict of tables and
    the inputs used; the input object is not modified.

    Parameters
    ----------
    data : required
        In-memory single-cell ``AnnData`` or ``sctidy_object``.
    source : default None
        Expression source registered as ``kind='log1p_normalized'``. ``None`` picks the one source
        registered as natural-log1p normalized in ``uns['sctidy']['sources']`` (``'layer:lognorm'``
        after ``normalize_log1p``, ``'layer:data'`` for a Seurat object whose ``data`` layer
        reproduces LogNormalize); among several the object default (``set_default_source``)
        chooses, otherwise it raises, as it does when there is none.
    groupby : default None
        ``obs`` column with cell types. ``None`` uses the active identity
        (``uns['sctidy']['defaults']['idents']``, set by ``set_idents``, ``find_clusters`` or
        ``run_samples_clustering``) and raises when none is recorded.
    receiver : required
        Receiver cell type label(s) present in ``groupby``.
    condition_column : required
        ``obs`` column with condition labels.
    condition_oi : required
        Condition label(s) of interest.
    condition_reference : required
        Reference condition label(s).
    sender : default 'all'
        ``'all'`` (every cell type), ``'undefined'`` (all genes and prior genes treated as
        sender-expressed; no sender DE) or sender cell type label(s).
    species : default None
        ``'human'`` or ``'mouse'``; selects the prior. ``None`` uses the species recorded on the
        object (or its Ensembl gene IDs) and raises when it is unknown.
    prior : default None
        Dict from ``load_nichenet_prior``; ``None`` loads it from ``cache_dir``. Its manifest
        species must match.
    cache_dir : default None
        Prior cache directory used when ``prior`` is ``None``.
    expression_pct : default 0.1
        Detection fraction in ``[0, 1]`` for expressed genes; also the receiver DE ``min.pct``.
    log2_fc_cutoff : default 0.25
        Finite log2 fold-change cutoff for the receiver gene set.
    regulation : default 'DE'
        Gene-set rule: ``'DE'`` (|avg_log2_fc| >= cutoff), ``'up'`` (avg_log2_fc >= cutoff) or
        ``'down'`` (avg_log2_fc <= -cutoff).
    filter_top_ligands : default True
        Strict bool; ``True`` follows up only the top ``top_n_ligands`` (ties kept), ``False`` all
        ligands.
    top_n_ligands : default 30
        Positive integer number of top ligands.
    top_n_targets : default 200
        Positive integer ``n`` passed to ``get_weighted_ligand_target_links``.
    cutoff_visualization : default 0.33
        Quantile in ``[0, 1]`` passed as ``cutoff`` to ``prepare_ligand_target_visualization``.

    Returns
    -------
    ``dict`` with keys ``ligand_activities``, ``top_ligands``, ``top_targets``, ``top_receptors``,
    ``ligand_target_matrix``, ``ligand_target_df``, ``ligand_activity_matrix``,
    ``ligand_receptor_matrix``, ``ligand_receptor_df``, ``ligand_lfc_matrix``, ``sender_de``,
    ``receiver_de``, ``geneset_oi``, ``background_expressed_genes``, ``expressed_ligands``,
    ``expressed_receptors``, ``potential_ligands``, ``parameters``, ``provenance``. For a user call
    it is a ``sctidy_plot_dict`` or ``sctidy_plot_table`` (see ``sctidy.core.plot_data``) drawn
    with ``.plot_nichenet_ligand_target_heatmap()``.

    Examples
    --------
    >>> from sctidy.communication.nichenet import run_nichenet
    >>> nichenet_res = run_nichenet(adata, source='layer:lognorm', groupby='celltype', receiver='Monocyte', condition_column='condition', condition_oi='treated', condition_reference='control', prior=prior)
    >>> top_ligands = nichenet_res['top_ligands']
    """
    groupby = resolve_groupby(data, groupby, caller='run_nichenet')
    a = _adata(data, 'run_nichenet')
    species = resolve_species(species, a, caller='run_nichenet')
    expression_pct = _fraction(expression_pct, 'expression_pct')
    log2_fc_cutoff = _real(log2_fc_cutoff, 'log2_fc_cutoff')
    cutoff_visualization = _fraction(cutoff_visualization, 'cutoff_visualization')
    top_n_ligands = _positive_int(top_n_ligands, 'top_n_ligands')
    top_n_targets = _positive_int(top_n_targets, 'top_n_targets')
    if type(filter_top_ligands) is not bool:
        raise TypeError('filter_top_ligands must be bool')
    if regulation not in ('DE', 'up', 'down'):
        raise ValueError("regulation should be 'DE', 'up' or 'down'")
    from sctidy.core._sources import LOG1P, resolve_source
    source = resolve_source(a, source, LOG1P)
    matrix, genes = _log1p_source(a, source)
    labels, levels = _labels(a, groupby, 'groupby')
    conditions, _ = _labels(a, condition_column, 'condition_column')
    condition_oi = _strings(condition_oi, 'condition_oi')
    condition_reference = _strings(condition_reference, 'condition_reference')
    present_conditions = set(conditions)
    if any(x not in present_conditions for x in condition_oi):
        raise ValueError('condition_oi should be in the condition-indicating column')
    if any(x not in present_conditions for x in condition_reference):
        raise ValueError('condition_reference should be in the condition-indicating column')
    receiver = _strings(receiver, 'receiver')
    if any(x not in levels for x in receiver):
        raise ValueError('The defined receiver cell type should be a label of groupby')
    sender_list = _strings(sender, 'sender')
    if len(sender_list) == 1 and sender_list[0] in ('all', 'undefined'):
        mode = sender_list[0]
    else:
        mode = 'defined'
        if any(x not in levels for x in sender_list):
            raise ValueError("The sender argument should be 'all' or 'undefined' or labels of groupby")
    ltm, lr_network, lr_sig, manifest = _prior(prior, species, cache_dir)

    lr_pairs = _distinct(lr_network, ['from', 'to'])
    weighted_lr = _join(lr_sig[['from', 'to', 'weight']], lr_pairs, on=['from', 'to'])
    ligands = _unique(lr_network['from'])
    receptors = _unique(lr_network['to'])

    # step 1: expressed genes
    expressed_receiver = _unique(g for r in _unique(receiver)
                                 for g in _expressed(matrix, genes, _cells(labels, [r]),
                                                     expression_pct))
    if mode == 'undefined':
        sender_types = None
        expressed_sender = _unique([*genes, *ltm.index, *ltm.columns])
    else:
        sender_types = levels if mode == 'all' else _unique(sender_list)
        expressed_sender = _unique(g for s in sender_types
                                   for g in _expressed(matrix, genes, _cells(labels, [s]),
                                                       expression_pct))

    # step 2: receiver DE and gene set
    receiver_cells = _cells(labels, receiver)
    csc, expm1 = _csc_pair(matrix)
    cells1 = receiver_cells[np.isin(conditions[receiver_cells], condition_oi)]
    cells2 = receiver_cells[np.isin(conditions[receiver_cells], condition_reference)]
    receiver_de = _find_markers(csc, expm1, genes, cells1, cells2, n_total=len(genes),
                                min_pct=expression_pct, what='receiver FindMarkers')
    significant = receiver_de['adjusted_p_value'] <= 0.05
    fc = receiver_de['avg_log2_fc']
    if regulation == 'DE':
        chosen = significant & (fc.abs() >= log2_fc_cutoff)
    elif regulation == 'up':
        chosen = significant & (fc >= log2_fc_cutoff)
    else:
        chosen = significant & (fc <= -log2_fc_cutoff)
    rows = set(ltm.index)
    geneset_oi = [g for g in receiver_de.loc[chosen, 'gene_id'] if g in rows]
    if not geneset_oi:
        raise ValueError('No genes were differentially expressed')
    background = [g for g in expressed_receiver if g in rows]

    # step 3: potential ligands
    expressed_ligands = _intersect(ligands, expressed_sender)
    expressed_receptors = _intersect(receptors, expressed_receiver)
    if not expressed_ligands:
        raise ValueError('No ligands expressed in sender cell')
    if not expressed_receptors:
        raise ValueError('No receptors expressed in receiver cell')
    mask = lr_network['from'].isin(expressed_ligands) & lr_network['to'].isin(expressed_receptors)
    potential_ligands = _unique(lr_network.loc[mask, 'from'])
    if not potential_ligands:
        raise ValueError('No potentially active ligands')

    # step 4: ligand activities
    activities = predict_ligand_activities(geneset_oi, background_expressed_genes=background,
                                           ligand_target_matrix=ltm,
                                           potential_ligands=potential_ligands)
    activities = _arrange_desc(activities, 'aupr_corrected')
    activities['rank'] = _rank_average(-activities['aupr_corrected'].to_numpy(), na_last=True)
    if filter_top_ligands:
        score = activities['aupr_corrected'].to_numpy()
        min_rank = _min_rank_desc(score)
        best = _unique(activities.loc[(min_rank <= top_n_ligands) & ~np.isnan(score),
                                      'test_ligand'])
    else:
        best = _unique(activities['test_ligand'])

    # step 5: ligand-target links
    links = pd.concat([get_weighted_ligand_target_links(x, gene_set=geneset_oi,
                                                        ligand_target_matrix=ltm, n=top_n_targets)
                       for x in best], ignore_index=True)
    links = links.dropna().reset_index(drop=True)
    if len(links):
        links['weight'] = links['weight'].astype(np.float64)
        vis = prepare_ligand_target_visualization(links, ligand_target_matrix=ltm,
                                                  cutoff=cutoff_visualization)
        order_ligands = _intersect(best, vis.columns)[::-1]
        order_targets = _intersect(_unique(links['target']), vis.index)
        ligand_target_matrix = vis.loc[order_targets, order_ligands].T
    else:
        order_ligands, ligand_target_matrix = [], None
    by_ligand = activities.drop_duplicates('test_ligand').set_index('test_ligand')
    ligand_activity_matrix = by_ligand.loc[order_ligands, ['aupr_corrected']]
    ligand_activity_matrix.index.name = None

    # step 6: ligand-receptor links
    top_pairs = _distinct(lr_network[lr_network['from'].isin(best)
                                     & lr_network['to'].isin(expressed_receptors)], ['from', 'to'])
    best_receptors = _unique(top_pairs['to'])
    lr_df = weighted_lr[weighted_lr['from'].isin(best)
                        & weighted_lr['to'].isin(best_receptors)].reset_index(drop=True)
    ligand_receptor_matrix = _ligand_receptor_matrix(lr_df)

    # step 7: sender DE of the potential ligands
    ligand_lfc_matrix = None
    sender_de = None
    if sender_types is not None:
        feature_pos = np.flatnonzero(genes.isin(potential_ligands))
        sub_genes = genes[feature_pos]
        csc_l, expm1_l = _csc_pair(matrix, feature_pos)
        tables = []
        senders = set(sender_types)
        for celltype in [x for x in levels if x in senders]:
            cells = _cells(labels, [celltype])
            c1 = cells[np.isin(conditions[cells], condition_oi)]
            c2 = cells[np.isin(conditions[cells], condition_reference)]
            de = _find_markers(csc_l, expm1_l, sub_genes, c1, c2, n_total=len(sub_genes),
                               what=f'sender FindMarkers ({celltype})')
            tables.append(de[['gene_id', 'avg_log2_fc']].rename(columns={'avg_log2_fc': celltype}))
        sender_de = tables[0]
        for table in tables[1:]:
            sender_de = sender_de.merge(table, on='gene_id', how='outer', sort=False)
        sender_de = sender_de.fillna(0.0)
        lfc = activities[['test_ligand']].rename(columns={'test_ligand': 'gene_id'}).merge(
            sender_de, on='gene_id', how='left', sort=False).fillna(0.0)
        lfc = lfc.drop_duplicates('gene_id').set_index('gene_id')
        lfc.index.name = None
        ligand_lfc_matrix = lfc.loc[[x for x in order_ligands if x in lfc.index]]

    parameters = {'source': source, 'groupby': groupby, 'receiver': receiver,
                  'sender': sender, 'condition_column': condition_column,
                  'condition_oi': condition_oi, 'condition_reference': condition_reference,
                  'species': species, 'expression_pct': expression_pct,
                  'log2_fc_cutoff': log2_fc_cutoff, 'regulation': regulation,
                  'filter_top_ligands': filter_top_ligands, 'top_n_ligands': top_n_ligands,
                  'top_n_targets': top_n_targets, 'cutoff_visualization': cutoff_visualization}
    provenance = dict(_PROVENANCE)
    if isinstance(manifest, Mapping):
        provenance['prior'] = {k: manifest.get(k) for k in
                               ('doi', 'species', 'converted_sha256', 'sctidy_version')}
    return {
        'ligand_activities': activities,
        'top_ligands': best,
        'top_targets': _unique(links['target']) if len(links) else [],
        'top_receptors': _unique(lr_df['to']),
        'ligand_target_matrix': ligand_target_matrix,
        'ligand_target_df': links,
        'ligand_activity_matrix': ligand_activity_matrix,
        'ligand_receptor_matrix': ligand_receptor_matrix,
        'ligand_receptor_df': lr_df.rename(columns={'from': 'ligand', 'to': 'receptor'}),
        'ligand_lfc_matrix': ligand_lfc_matrix,
        'sender_de': sender_de,
        'receiver_de': receiver_de,
        'geneset_oi': geneset_oi,
        'background_expressed_genes': background,
        'expressed_ligands': expressed_ligands,
        'expressed_receptors': expressed_receptors,
        'potential_ligands': potential_ligands,
        'parameters': parameters,
        'provenance': provenance,
    }


def _min_rank_desc(values):
    """dplyr ``min_rank(desc(x))`` (NaN stays NaN)."""
    from scipy.stats import rankdata
    values = np.asarray(values, dtype=np.float64)
    out = np.full(values.size, np.nan)
    ok = ~np.isnan(values)
    out[ok] = rankdata(-values[ok], method='min')
    return out


def _ligand_receptor_matrix(lr_df):
    """tidyr ``spread(from, weight, fill = 0)`` + binary-distance ward.D2 ordering."""
    if lr_df.empty:
        return pd.DataFrame()
    receptors = sorted(set(lr_df['to']))
    ligands = sorted(set(lr_df['from']))
    wide = pd.DataFrame(0.0, index=pd.Index(receptors, dtype=object),
                        columns=pd.Index(ligands, dtype=object))
    for row in lr_df.itertuples(index=False):
        wide.loc[row[1], row[0]] = row[2]
    values = wide.to_numpy()
    order_r = (_hclust_order(values, receptors, method='binary') if len(receptors) > 1
               else receptors)
    order_l = (_hclust_order(values.T, ligands, method='binary') if len(ligands) > 1
               else ligands)
    return wide.loc[order_r, order_l]


# --------------------------------------------------------------------------
# v2 prioritization
# --------------------------------------------------------------------------
# nichenetr names -> scTidy names, applied only where process_table_to_ic /
# generate_prioritization_tables return; the port computes under nichenetr names.
_PUBLIC_COLUMNS = {'p_val_ligand': 'ligand_p_value', 'p_adj_ligand': 'ligand_adjusted_p_value',
                   'p_val_receptor': 'receptor_p_value', 'p_adj_receptor': 'receptor_adjusted_p_value',
                   'ligand_receptor_lfc_avg': 'ligand_receptor_avg_log2_fc'}
_NICHENETR_COLUMNS = {new: old for old, new in _PUBLIC_COLUMNS.items()}


def _to_nichenetr(table, where):
    """scTidy-named DE table -> nichenetr names; nichenetr names on input are not aliases."""
    check_retired_stat_columns(table, where, _PUBLIC_COLUMNS)
    return table.rename(columns=_NICHENETR_COLUMNS)


def _lr_columns(lr_network_filtered):
    lr = lr_network_filtered
    if not isinstance(lr, pd.DataFrame):
        raise TypeError('lr_network_filtered must be a DataFrame')
    if {'from', 'to'} <= set(lr.columns) and not {'ligand', 'receptor'} <= set(lr.columns):
        lr = lr.rename(columns={'from': 'ligand', 'to': 'receptor'})
    if not {'ligand', 'receptor'} <= set(lr.columns):
        raise ValueError('lr_network_filtered needs columns from/to or ligand/receptor')
    return lr.reset_index(drop=True)


@single_threaded
def process_table_to_ic(table, *, table_type='expression', lr_network, senders_oi=None,
                        receivers_oi=None):
    """nichenetr ``process_table_to_ic``: link sender ligand and receiver receptor rows.

    ``table_type`` is 'expression' (columns gene_id, cluster_id, avg_expr),
    'celltype_DE' (FindAllMarkers table with cluster_id) or 'group_DE'
    (FindMarkers table with a gene_id column); DE tables use the scTidy marker
    columns ``p_value``, ``adjusted_p_value``, ``avg_log2_fc`` and ``pct_1``, while
    the output renames nichenetr ``p_val_ligand``/``p_adj_ligand``/``p_val_receptor``/
    ``p_adj_receptor``/``ligand_receptor_lfc_avg`` to ``ligand_p_value``/
    ``ligand_adjusted_p_value``/``receptor_p_value``/``receptor_adjusted_p_value``/
    ``ligand_receptor_avg_log2_fc`` (adjusted p is the marker table's Bonferroni value).
    Rows are joined through ``lr_network``, scored (product of averages or mean of log fold changes),
    sorted descending (stable) and deduplicated.

    Parameters
    ----------
    table : required
        ``pandas.DataFrame``: for ``'expression'`` columns ``gene_id``, ``cluster_id``,
        ``avg_expr``; for ``'celltype_DE'`` a FindAllMarkers table with ``gene_id``, one
        ``cluster*`` column, ``avg_log2_fc``, ``p_value``, ``adjusted_p_value``, ``pct_1``; for
        ``'group_DE'`` a FindMarkers table with ``gene_id``, ``avg_log2_fc``, ``p_value``,
        ``adjusted_p_value``. Output renames nichenetr
        ``p_val_ligand``/``p_adj_ligand``/``p_val_receptor``/``p_adj_receptor`` to
        ``ligand_p_value``/``ligand_adjusted_p_value``/``receptor_p_value``/``receptor_adjusted_p_value``;
        old input names ``p_val``/``p_val_adj`` raise a rename hint.
    table_type : default 'expression'
        ``'expression'``, ``'celltype_DE'`` or ``'group_DE'``.
    lr_network : required
        Ligand-receptor ``pandas.DataFrame`` with ``from``/``to`` or ``ligand``/``receptor``
        columns.
    senders_oi : default None
        Optional sender cell types; filters senders for ``'celltype_DE'``, warns for
        ``'expression'``, must be ``None`` for ``'group_DE'``.
    receivers_oi : default None
        Optional receiver cell types; same rules as ``senders_oi``.

    Returns
    -------
    ``pandas.DataFrame`` of ligand-receptor interactions (with ``sender``/``receiver`` for
    cell-type tables) and their expression or log-fold-change scores (``ligand_receptor_prod`` or
    ``ligand_receptor_avg_log2_fc``, nichenetr ``ligand_receptor_lfc_avg``).

    Examples
    --------
    >>> from sctidy.communication.nichenet import process_table_to_ic
    >>> lr_expression = process_table_to_ic(avg_expression_table, table_type='expression', lr_network=prior['lr_network'])
    """
    import warnings
    if table_type not in ('expression', 'celltype_DE', 'group_DE'):
        raise ValueError("table_type must be 'expression', 'celltype_DE' or 'group_DE'")
    lr = _lr_columns(lr_network)
    t = table.reset_index(drop=True)
    if table_type != 'expression':
        check_retired_stat_columns(t, 'process_table_to_ic')
    if table_type == 'expression':
        if senders_oi is not None or receivers_oi is not None:
            warnings.warn('senders_oi/receivers_oi given: expression is scaled with all '
                          'remaining cell types, so None is recommended', UserWarning, skip_file_prefixes=SKIP_PACKAGE_FRAMES)
        sender = t.rename(columns={'cluster_id': 'sender', 'gene_id': 'ligand', 'avg_expr': 'avg_ligand'})
        receiver = t.rename(columns={'cluster_id': 'receiver', 'gene_id': 'receptor',
                                     'avg_expr': 'avg_receptor'})
        columns = ['sender', 'receiver', 'ligand', 'receptor', 'avg_ligand', 'avg_receptor',
                   'ligand_receptor_prod']
    elif table_type == 'celltype_DE':
        cluster = [c for c in t.columns if c.startswith('cluster')]
        if len(cluster) != 1:
            raise ValueError('celltype_DE table needs exactly one cluster column')
        sender = t.rename(columns={cluster[0]: 'sender', 'gene_id': 'ligand', 'avg_log2_fc': 'avg_ligand',
                                   'p_value': 'p_val_ligand', 'adjusted_p_value': 'p_adj_ligand',
                                   'pct_1': 'pct_expressed_sender'})
        receiver = t.rename(columns={cluster[0]: 'receiver', 'gene_id': 'receptor',
                                     'avg_log2_fc': 'avg_receptor', 'p_value': 'p_val_receptor',
                                     'adjusted_p_value': 'p_adj_receptor',
                                     'pct_1': 'pct_expressed_receiver'})
        columns = ['sender', 'receiver', 'ligand', 'receptor', 'lfc_ligand', 'lfc_receptor',
                   'ligand_receptor_lfc_avg', 'p_val_ligand', 'p_adj_ligand', 'p_val_receptor',
                   'p_adj_receptor', 'pct_expressed_sender', 'pct_expressed_receiver']
    else:
        if senders_oi is not None or receivers_oi is not None:
            raise ValueError('senders_oi/receivers_oi must be None for group_DE tables')
        sender = t.rename(columns={'gene_id': 'ligand', 'avg_log2_fc': 'avg_ligand',
                                   'p_value': 'p_val_ligand', 'adjusted_p_value': 'p_adj_ligand'})
        receiver = t.rename(columns={'gene_id': 'receptor', 'avg_log2_fc': 'avg_receptor',
                                     'p_value': 'p_val_receptor', 'adjusted_p_value': 'p_adj_receptor'})
        columns = ['ligand', 'receptor', 'lfc_ligand', 'lfc_receptor', 'ligand_receptor_lfc_avg',
                   'p_val_ligand', 'p_adj_ligand', 'p_val_receptor', 'p_adj_receptor']
    if table_type == 'celltype_DE':
        if senders_oi is not None:
            sender = sender[sender['sender'].isin(_strings(senders_oi, 'senders_oi'))]
        if receivers_oi is not None:
            receiver = receiver[receiver['receiver'].isin(_strings(receivers_oi, 'receivers_oi'))]
    joined = _join(_join(sender, lr, on=['ligand']), receiver, on=['receptor'])
    if table_type == 'expression':
        joined['ligand_receptor_prod'] = joined['avg_ligand'] * joined['avg_receptor']
        joined = _arrange_desc(joined, 'ligand_receptor_prod')
    else:
        joined['ligand_receptor_lfc_avg'] = (joined['avg_ligand'] + joined['avg_receptor']) / 2
        joined = _arrange_desc(joined, 'ligand_receptor_lfc_avg')
        joined = joined.rename(columns={'avg_ligand': 'lfc_ligand', 'avg_receptor': 'lfc_receptor'})
    return _distinct(joined[columns]).rename(columns=_PUBLIC_COLUMNS)


def _average_expression(csc_expm1, labels, groups):
    """Seurat ``AverageExpression`` on the data layer: mean of expm1 values per group."""
    columns = []
    for group in groups:
        cells = np.flatnonzero(labels == group)
        weights = sparse.csc_matrix((np.full(cells.size, 1.0 / cells.size), (cells,
                                     np.zeros(cells.size, dtype=np.int64))),
                                    shape=(labels.size, 1))
        columns.append(np.asarray((csc_expm1.T @ weights).todense()).ravel())
    return np.column_stack(columns) if columns else np.zeros((csc_expm1.shape[1], 0))


@sctidy_io
@single_threaded
def generate_info_tables(data, *, source=None, groupby=None, senders_oi, receivers_oi, lr_network_filtered,
                         condition_column=None, condition_oi=None, condition_reference=None,
                         scenario='case_control'):
    """Expression, cell-type DE and condition DE tables for NicheNet v2 prioritization.

    nichenetr ``generate_info_tables`` with its defaults: Seurat FindAllMarkers
    (``min.pct = 0``, ``logfc.threshold = 0``, ``return.thresh = 1``) of each
    cell type vs the rest within ``condition_oi`` cells, AverageExpression
    (mean of ``expm1``) per cell type within ``condition_oi``, and in the
    'case_control' scenario FindMarkers of ``condition_oi`` vs
    ``condition_reference`` over all cells. Features are the unique ligands
    then receptors of ``lr_network_filtered``. Returns
    ``{'sender_receiver_de', 'sender_receiver_info', 'lr_condition_de'}``
    (``lr_condition_de`` is None for 'one_condition').

    Parameters
    ----------
    data : required
        In-memory single-cell ``AnnData`` or ``sctidy_object``.
    source : default None
        Expression source registered as ``kind='log1p_normalized'``. ``None`` picks the one source
        registered as natural-log1p normalized in ``uns['sctidy']['sources']`` (``'layer:lognorm'``
        after ``normalize_log1p``, ``'layer:data'`` for a Seurat object whose ``data`` layer
        reproduces LogNormalize); among several the object default (``set_default_source``)
        chooses, otherwise it raises, as it does when there is none.
    groupby : default None
        ``obs`` column with cell types. ``None`` uses the active identity
        (``uns['sctidy']['defaults']['idents']``, set by ``set_idents``, ``find_clusters`` or
        ``run_samples_clustering``) and raises when none is recorded.
    senders_oi : required
        Sender cell type label(s) present in ``groupby``.
    receivers_oi : required
        Receiver cell type label(s) present in ``groupby``.
    lr_network_filtered : required
        Ligand-receptor ``pandas.DataFrame`` (``from``/``to`` or ``ligand``/``receptor``); all its
        genes must exist in the source.
    condition_column : default None
        ``obs`` condition column; the three condition arguments must be all ``None`` or all given.
    condition_oi : default None
        Condition label(s) of interest.
    condition_reference : default None
        Reference condition label(s).
    scenario : default 'case_control'
        ``'case_control'`` (requires the condition arguments) or ``'one_condition'`` (no condition
        DE).

    Returns
    -------
    ``dict`` with keys ``sender_receiver_de``, ``sender_receiver_info`` and ``lr_condition_de``
    (``None`` for ``'one_condition'``), each a ``pandas.DataFrame`` from ``process_table_to_ic``.

    Examples
    --------
    >>> from sctidy.communication.nichenet import generate_info_tables
    >>> info = generate_info_tables(adata, source='layer:lognorm', groupby='celltype', senders_oi=['T cell', 'NK cell'], receivers_oi='Monocyte', lr_network_filtered=lr_network_filtered, condition_column='condition', condition_oi='treated', condition_reference='control')
    """
    groupby = resolve_groupby(data, groupby, caller='generate_info_tables')
    import warnings
    from sctidy.annotation.markers import find_all_markers
    a = _adata(data, 'generate_info_tables')
    if scenario not in ('case_control', 'one_condition'):
        raise ValueError("scenario must be either 'case_control' or 'one_condition'")
    given = [x is not None for x in (condition_column, condition_oi, condition_reference)]
    if any(given) and not all(given):
        raise ValueError('condition_* arguments must be either all None or all provided')
    if not any(given) and scenario == 'case_control':
        raise ValueError("condition_* arguments are not provided but the 'case_control' "
                         "scenario is selected; provide them or use scenario='one_condition'")
    if any(given) and scenario == 'one_condition':
        warnings.warn("condition_* given with scenario='one_condition': only condition_oi cells "
                      'are used and condition specificity is not computed', UserWarning,
                      skip_file_prefixes=SKIP_PACKAGE_FRAMES)
    from sctidy.core._sources import LOG1P, resolve_source
    matrix, genes = _log1p_source(a, resolve_source(a, source, LOG1P))
    labels, levels = _labels(a, groupby, 'groupby')
    senders_oi = _strings(senders_oi, 'senders_oi')
    receivers_oi = _strings(receivers_oi, 'receivers_oi')
    if any(x not in levels for x in senders_oi):
        raise ValueError('Not all senders_oi exist in groupby')
    if any(x not in levels for x in receivers_oi):
        raise ValueError('Not all receivers_oi exist in groupby')
    lr = _lr_columns(lr_network_filtered)
    features = _unique([*lr['ligand'], *lr['receptor']])
    missing = [x for x in features if x not in genes]
    if missing:
        raise ValueError(f'lr_network_filtered genes absent from the source: {missing[:10]} '
                         '(Seurat FindAllMarkers fails on unknown features)')
    cells = np.arange(a.n_obs)
    if any(given):
        conditions, _ = _labels(a, condition_column, 'condition_column')
        condition_oi = _strings(condition_oi, 'condition_oi')
        condition_reference = _strings(condition_reference, 'condition_reference')
        observed_conditions = set(conditions)
        for name, values in (('condition_oi', condition_oi),
                             ('condition_reference', condition_reference)):
            if any(x not in observed_conditions for x in values):
                raise ValueError(f'{name} should be in the condition-indicating column')
        cells = np.flatnonzero(np.isin(conditions, condition_oi))
    group_values = a.obs[groupby].iloc[cells]
    if not isinstance(group_values.dtype, pd.CategoricalDtype):
        group_values = group_values.astype(str)
    sub = ad.AnnData(X=matrix[cells], obs=pd.DataFrame({groupby: group_values.to_numpy()},
                                                       index=pd.Index(a.obs_names[cells])),
                     var=pd.DataFrame(index=genes.copy()))
    if isinstance(a.obs[groupby].dtype, pd.CategoricalDtype):
        sub.obs[groupby] = pd.Categorical(group_values.astype(object),
                                          categories=a.obs[groupby].cat.categories)
    de = find_all_markers(sub, source='X', groupby=groupby, route='seurat', features=features,
                          logfc_threshold=0, min_pct=0, return_thresh=1)
    de = de.rename(columns={'cluster': 'cluster_id'})
    de['cluster_id'] = de['cluster_id'].astype(object)

    feature_pos = genes.get_indexer(features)        # Seurat keeps the requested order
    sub_labels = labels[cells]
    present = set(sub_labels)
    groups = [x for x in levels if x in present]
    _, expm1 = _csc_pair(matrix[cells], feature_pos)
    averages = _average_expression(expm1, sub_labels, groups)
    expression = pd.DataFrame({
        'gene_id': np.repeat(genes[feature_pos].to_numpy(dtype=object), len(groups)),
        'cluster_id': np.tile(np.asarray(groups, dtype=object), feature_pos.size),
        'avg_expr': averages.reshape(-1)})

    condition_table = None
    if scenario == 'case_control':
        csc_all, expm1_all = _csc_pair(matrix, genes.get_indexer(features))
        c1 = np.flatnonzero(np.isin(conditions, condition_oi))
        c2 = np.flatnonzero(np.isin(conditions, condition_reference))
        markers = _find_markers(csc_all, expm1_all, features, c1, c2, n_total=len(genes),
                                min_pct=0, logfc_threshold=0, what='condition FindMarkers')
        condition_table = process_table_to_ic(markers, table_type='group_DE', lr_network=lr)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        de_table = process_table_to_ic(de, table_type='celltype_DE', lr_network=lr,
                                       senders_oi=senders_oi, receivers_oi=receivers_oi)
    expression_table = process_table_to_ic(expression, table_type='expression', lr_network=lr)
    return {'sender_receiver_de': de_table, 'sender_receiver_info': expression_table,
            'lr_condition_de': condition_table}


def _de_prioritization(table, key, side):
    lfc, pval = f'lfc_{side}', f'p_val_{side}'
    out = _distinct(table, [key, side, lfc, pval])
    p = out[pval].to_numpy(dtype=np.float64)
    f = out[lfc].to_numpy(dtype=np.float64)
    with np.errstate(divide='ignore', invalid='ignore'):
        out[f'lfc_pval_{side}'] = -np.log10(p) * f
        out[f'p_val_adapted_{side}'] = -np.log10(p) * np.sign(f)
    out[f'scaled_lfc_{side}'] = _scaled_rank(f)
    out[f'scaled_p_val_{side}'] = _scaled_rank(-p)
    out[f'scaled_lfc_pval_{side}'] = _scaled_rank(out[f'lfc_pval_{side}'].to_numpy())
    out[f'scaled_p_val_adapted_{side}'] = _scaled_rank(out[f'p_val_adapted_{side}'].to_numpy())
    return _arrange_desc(out, f'lfc_pval_{side}')


def _specificity(table, group, gene, value, scaled):
    out = _distinct(table, [group, gene, value])
    result = np.empty(len(out))
    for _, index in out.groupby(gene, sort=False).indices.items():
        result[index] = _scale_quantile_adapted(out[value].to_numpy(dtype=np.float64)[index])
    out[scaled] = result
    return _arrange_desc(out, scaled)


@single_threaded
def generate_prioritization_tables(sender_receiver_info, *, sender_receiver_de, ligand_activities,
                                   lr_condition_de=None, prioritizing_weights=None,
                                   scenario='case_control'):
    """NicheNet v2 prioritization of sender-ligand-receptor-receiver interactions.

    Port of nichenetr ``generate_prioritization_tables``. Each criterion is
    rank-scaled (``rank(ties = 'average', na.last = FALSE) / max``) or
    quantile-scaled (``scale_quantile_adapted``); the score is the weighted
    mean ``(0.5 de_ligand + 0.5 de_receptor + activity + 0.5 exprs_ligand +
    0.5 exprs_receptor + ligand_cond + receptor_cond) / sum(weights)`` and
    ``prioritization_rank`` its average-tie descending rank. Default weights
    are all 1 ('case_control') or 0 for the two condition criteria
    ('one_condition'); a custom ``prioritizing_weights`` mapping with all seven
    names overrides ``scenario``. Tables with zero weight are not joined, as in R.

    Parameters
    ----------
    sender_receiver_info : required
        ``sender_receiver_info`` table from ``generate_info_tables``.
    sender_receiver_de : required
        ``sender_receiver_de`` table from ``generate_info_tables``.
    ligand_activities : required
        Ligand activity ``pandas.DataFrame`` with ``test_ligand``, ``aupr_corrected`` (and
        optionally ``rank``, ``receiver``).
    lr_condition_de : default None
        ``lr_condition_de`` table; required for ``'case_control'`` default weights.
    prioritizing_weights : default None
        Optional mapping/Series with all seven weights ``de_ligand``, ``de_receptor``,
        ``activity_scaled``, ``exprs_ligand``, ``exprs_receptor``,
        ``ligand_condition_specificity``, ``receptor_condition_specificity``; overrides
        ``scenario``.
    scenario : default 'case_control'
        Default weights when ``prioritizing_weights`` is ``None``: ``'case_control'`` (all 1) or
        ``'one_condition'`` (condition weights 0).

    Returns
    -------
    ``pandas.DataFrame`` of sender-ligand-receptor-receiver rows with the joined criteria,
    ``prioritization_score`` and ``prioritization_rank``, sorted by descending score.

    Examples
    --------
    >>> from sctidy.communication.nichenet import generate_prioritization_tables
    >>> prioritized = generate_prioritization_tables(info['sender_receiver_info'], sender_receiver_de=info['sender_receiver_de'], ligand_activities=ligand_activities, lr_condition_de=info['lr_condition_de'])
    """
    import warnings
    if prioritizing_weights is None:
        if scenario not in ('case_control', 'one_condition'):
            raise ValueError("scenario must be either 'case_control' or 'one_condition'")
        if scenario == 'case_control':
            if lr_condition_de is None:
                raise ValueError("lr_condition_de is None; provide it or use "
                                 "scenario='one_condition'")
            weights = dict.fromkeys(WEIGHT_NAMES, 1.0)
        else:
            if lr_condition_de is not None:
                warnings.warn("lr_condition_de is provided but not used with "
                              "scenario='one_condition'", UserWarning, skip_file_prefixes=SKIP_PACKAGE_FRAMES)
            weights = dict.fromkeys(WEIGHT_NAMES, 1.0)
            weights['ligand_condition_specificity'] = 0.0
            weights['receptor_condition_specificity'] = 0.0
    else:
        if not isinstance(prioritizing_weights, (Mapping, pd.Series)):
            raise ValueError('prioritizing_weights must be a mapping of the seven weight names')
        missing = [x for x in WEIGHT_NAMES if x not in prioritizing_weights]
        if missing:
            raise ValueError(f'prioritizing_weights must have the names {list(WEIGHT_NAMES)}; '
                             f'missing {missing}')
        weights = {k: _real(prioritizing_weights[k], f'prioritizing_weights[{k!r}]')
                   for k in WEIGHT_NAMES}
    for name, frame in (('sender_receiver_info', sender_receiver_info),
                        ('sender_receiver_de', sender_receiver_de),
                        ('ligand_activities', ligand_activities)):
        if not isinstance(frame, pd.DataFrame):
            raise TypeError(f'{name} must be a DataFrame')
    activities = ligand_activities.reset_index(drop=True)
    if 'rank' not in activities:
        activities = activities.assign(
            rank=_rank_average(-activities['aupr_corrected'].to_numpy(dtype=np.float64),
                               na_last='keep'))
    de = _to_nichenetr(sender_receiver_de.reset_index(drop=True), 'sender_receiver_de')
    info = sender_receiver_info.reset_index(drop=True)

    ligand_de = _de_prioritization(de, 'sender', 'ligand')
    receptor_de = _de_prioritization(de, 'receiver', 'receptor')
    keep = ['test_ligand', 'aupr_corrected', 'rank'] + (['receiver'] if 'receiver' in activities else [])
    activity = activities[keep].rename(columns={'aupr_corrected': 'activity', 'test_ligand': 'ligand'})
    values = activity['activity'].to_numpy(dtype=np.float64)
    activity['activity_zscore'] = _scaling_zscore(values)
    activity['scaled_activity'] = _scale_quantile_adapted(values, 0.01)
    activity = _arrange_desc(activity, 'activity_zscore')
    ligand_spec = _specificity(info, 'sender', 'ligand', 'avg_ligand', 'scaled_avg_exprs_ligand')
    receptor_spec = _specificity(info, 'receiver', 'receptor', 'avg_receptor',
                                 'scaled_avg_exprs_receptor')
    if lr_condition_de is not None:
        cond = _to_nichenetr(lr_condition_de.reset_index(drop=True), 'lr_condition_de')
        ligand_cond = _de_prioritization(cond.assign(_k=0), '_k', 'ligand').drop(columns='_k')
        ligand_cond = ligand_cond.rename(columns={c: c + '_group' for c in ligand_cond
                                                  if c != 'ligand'})
        receptor_cond = _de_prioritization(cond.assign(_k=0), '_k', 'receptor').drop(columns='_k')
        receptor_cond = receptor_cond.rename(columns={c: c + '_group' for c in receptor_cond
                                                      if c != 'receptor'})
    elif weights['ligand_condition_specificity'] > 0 or weights['receptor_condition_specificity'] > 0:
        raise ValueError('No lr_condition_de table given, yet the condition specificity weights '
                         'are nonzero; set them to zero or provide lr_condition_de')

    table = _join(de, info)
    for weight, frame in (('de_ligand', ligand_de), ('activity_scaled', activity),
                          ('de_receptor', receptor_de), ('exprs_ligand', ligand_spec),
                          ('exprs_receptor', receptor_spec)):
        if weights[weight] > 0:
            table = _join(table, frame)
    if weights['ligand_condition_specificity'] > 0:
        table = _join(table, ligand_cond)
    if weights['receptor_condition_specificity'] > 0:
        table = _join(table, receptor_cond)

    w = weights
    total = (0.5 * w['de_ligand'] + 0.5 * w['de_receptor'] + w['activity_scaled']
             + 0.5 * w['exprs_ligand'] + 0.5 * w['exprs_receptor']
             + w['ligand_condition_specificity'] + w['receptor_condition_specificity'])

    def term(column):
        return (table[column].to_numpy(dtype=np.float64) if column in table
                else np.zeros(len(table)))
    score = ((0.5 * w['de_ligand']) * term('scaled_p_val_adapted_ligand')
             + (0.5 * w['de_receptor']) * term('scaled_p_val_adapted_receptor')
             + w['activity_scaled'] * term('scaled_activity')
             + (0.5 * w['exprs_ligand']) * term('scaled_avg_exprs_ligand')
             + (0.5 * w['exprs_receptor']) * term('scaled_avg_exprs_receptor')
             + w['ligand_condition_specificity'] * term('scaled_p_val_adapted_ligand_group')
             + w['receptor_condition_specificity'] * term('scaled_p_val_adapted_receptor_group')
             ) * (1 / total)
    table['prioritization_score'] = score
    table = _arrange_desc(table, 'prioritization_score')
    table['prioritization_rank'] = _rank_average(-table['prioritization_score'].to_numpy(),
                                                 na_last=True)
    return table.rename(columns=_PUBLIC_COLUMNS)


# --------------------------------------------------------------------------
# plot
# --------------------------------------------------------------------------
@single_threaded
def plot_nichenet_ligand_target_heatmap(result_or_tables, *, color='purple',
                                        legend_title='Regulatory potential',
                                        x_label='Predicted target genes',
                                        y_label='Prioritized ligands'):
    """plotnine heatmap of prepared ligand-target potentials (nichenetr ``make_heatmap_ggplot``).

    Accepts the :func:`run_nichenet` result (its ``ligand_target_matrix``) or
    a ligands x targets DataFrame; nothing is recomputed. Rows keep their
    order bottom-to-top and columns left-to-right, tiles have white borders
    and the fill runs from 'whitesmoke' to ``color``. Returns a ggplot object.

    Parameters
    ----------
    result_or_tables : required
        ``run_nichenet`` result dict (its ``ligand_target_matrix`` is used) or a nonempty ligands x
        targets ``pandas.DataFrame``.
    color : default 'purple'
        High end colour of the fill gradient.
    legend_title : default 'Regulatory potential'
        Fill legend title.
    x_label : default 'Predicted target genes'
        x-axis label.
    y_label : default 'Prioritized ligands'
        y-axis label.

    Returns
    -------
    ``plotnine.ggplot`` object.

    Examples
    --------
    >>> from sctidy.communication.nichenet import plot_nichenet_ligand_target_heatmap
    >>> fig = plot_nichenet_ligand_target_heatmap(nichenet_res, color='purple')
    """
    from plotnine import (aes, element_blank, element_text, geom_tile, ggplot, labs,
                          scale_fill_gradient, theme, theme_minimal)
    matrix = (result_or_tables.get('ligand_target_matrix')
              if isinstance(result_or_tables, Mapping) else result_or_tables)
    if not isinstance(matrix, pd.DataFrame) or matrix.empty:
        raise ValueError('no prepared ligand-target matrix to plot (run_nichenet found no '
                         'ligand-target links, or the input is not a non-empty DataFrame)')
    rows = [str(x) for x in matrix.index]
    cols = [str(x) for x in matrix.columns]
    long = pd.DataFrame({
        'y': pd.Categorical(np.repeat(rows, len(cols)), categories=rows, ordered=True),
        'x': pd.Categorical(np.tile(cols, len(rows)), categories=cols, ordered=True),
        'score': matrix.to_numpy(dtype=np.float64).reshape(-1)})
    return (ggplot(long, aes('x', 'y', fill='score'))
            + geom_tile(color='white', size=0.5)
            + scale_fill_gradient(low='whitesmoke', high=color)
            + theme_minimal()
            + labs(x=x_label, y=y_label, fill=legend_title)
            + theme(panel_grid_minor=element_blank(), panel_grid_major=element_blank(),
                    legend_position='top', axis_ticks=element_blank(),
                    axis_text_x=element_text(angle=90, ha='center', style='italic')))
