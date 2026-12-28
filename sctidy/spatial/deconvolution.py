"""Native CPU RCTD deconvolution; spacexr-derived, GPL-3.0.

No R bridge, downloads, autosave or input mutation. See docs/SPATIAL_RCTD.md.
"""
import hashlib
import warnings
from collections.abc import Mapping

import numpy as np
import pandas as pd
from scipy import sparse

from sctidy.core._adata_utils import _native_adata as _native
from sctidy.core.single_cell import get_expression, _ids
from sctidy.core._idents import resolve_groupby
from sctidy.core._sources import COUNTS, resolve_source
from sctidy.core._library import resolve_library_column
from sctidy._vendor.rctd import fit, likelihood, tables
from sctidy._r.random import _RUnif, _sample_int, _sample_int_fast
from sctidy.core._threads import single_threaded
from sctidy.core._boundary import sctidy_io

__all__ = ['run_rctd', 'run_rctd_list']

# spacexr 2.2.1 constants on the run.RCTD path (Reference / create.RCTD / chooseSigma).
_REFERENCE_MIN_UMI = 100
_REFERENCE_MAX_CELLS = 10000
_DOWNSAMPLE_KEEP = 5
_SIGMA_MAX_ENTRIES = 1000000


def _counts(a, source):
    e = get_expression(a, source=source, copy=False)
    x = e.matrix
    if not (sparse.issparse(x) or isinstance(x, np.ndarray)) or x.dtype.kind not in 'iuf':
        raise TypeError('counts must be in-memory real numeric ndarray or sparse matrix')
    values = x.data if sparse.issparse(x) else x
    if not np.isfinite(values).all() or (values < 0).any() or (values != np.floor(values)).any():
        raise ValueError('source must contain finite nonnegative integer raw counts')
    if sparse.issparse(x):
        x = x.astype(float).tocsr(copy=True)
        x.sum_duplicates()
    else:
        x = x.astype(float, copy=False)
    totals = np.asarray(x.sum(axis=1)).ravel()
    if not np.isfinite(totals).all():
        raise ValueError('count totals overflow')
    return x, e.feature_ids, totals


def _dense(x):
    return x.toarray() if sparse.issparse(x) else np.asarray(x)


@sctidy_io
@single_threaded
def run_rctd(reference, spatial, *, cell_type_column=None, reference_source=None,
             spatial_source=None, coordinate_key='spatial', library_column=None, library, units,
             mode='full', genes=None, gene_cutoff=.000125, fc_cutoff=.5,
             gene_cutoff_reg=.0002, fc_cutoff_reg=.75, random_seed=0,
             max_dense_bytes=800_000_000, max_multi_types=4,
             confidence_threshold=5., doublet_threshold=20., cell_type_classes=None,
             return_type='rctd', metadata_prefix='RCTD_', overwrite=True, inplace=False):
    """Return one result; default dict retains the existing scientific contract.

    return_type='spatial' returns annotated copy, 'both' returns a named dict
    with spatial/rctd. Metadata uses exact type IDs in weight suffixes, not R
    make.names repair. overwrite=False rejects collisions before fitting;
    inplace=True commits only obs. No saving and no inferred units.

    Full weights are unnormalized; doublet/multi restricted weights sum to one.
    Doublet retains both fitted candidates even for a singlet/reject class.
    cell_type_classes optionally maps every exact reference type to a nonempty
    string class in doublet mode only; None uses identity classes. Classes affect
    classification, never aggregate profiles or continuous type weights.
    Singlet is an official doublet classification, not a separate fitting mode.
    Select one explicit capture library; other libraries and UMI-filtered spots
    retain NA rows, never invented zero weights. Input counts and metadata stay
    untouched. As spacexr ``Reference(min_UMI = 100)``, only reference cells
    with UMI >= 100 (all-gene totals; zero-UMI cells included in the drop) are
    used: each type then needs >=25 such cells (``create.RCTD`` CELL_MIN), and
    profiles average these cells only (after the optional 10000-cell
    downsampling, whose ``droplevels`` drops types without any such cell, with
    a RuntimeWarning). fit records ``reference_cells`` (used),
    ``reference_cells_below_min_umi``, ``reference_cells_per_type`` and
    ``reference_dropped_types``.
    Sigma estimation uses at most 1000 spots, eight epochs, official 126 tables.
    random_seed (integer 0..2**31-1) means R ``set.seed(random_seed)`` called
    immediately before spacexr ``Reference()``/``create.RCTD()``/``run.RCTD()``:
    every random draw of that path is replayed on one R Mersenne-Twister stream
    (Inversion, Rejection sampling) in R's order: (i) ``Reference`` downsampling
    to 10000 cells per type when a type exceeds 10000 cells with UMI >= 100
    (the sampled cells then define the profiles, as in R); (ii) the discarded
    ``create_downsampled_data(reference, 5)`` of ``create.RCTD``; (iii) the
    ``choose_sigma_c`` sample of min(1000, n) spots with UMI > 300 (in spatial
    order); (iv) per ``chooseSigma`` call the ``sample(1:length(X),
    min(1e6, length(X)))`` subset of the gene-within-spot vectorised entries that
    are scored. Type order is the sorted type order (R factor levels under
    C collation). fit records ``sigma_spots`` and per-epoch
    ``sigma_entry_sha256`` (sha256 of the 0-based int64 entry indices).
    Count sums over all common genes stay sparse (exact integer sums); only
    selected spots x bulk-marker genes are densified. max_dense_bytes bounds
    the float64 bytes (8 per element) of each densified block (genes x cell types,
    types^2, spots x markers) and
    never changes numbers. As in spacexr 2.2.1 (K_val = 1000), regression counts
    above 1000 are truncated to 1000 inside every non-bulk likelihood/IRWLS fit
    (sigma estimation, per-spot and restricted fits, scores); bulk fit, platform
    normalisation, UMI totals and filters use untruncated counts. fit records
    count_cap and truncated_entries/truncated_spots/truncated_genes.

    Parameters
    ----------
    reference : required
        Single-cell reference AnnData or ``sctidy_object``.
    spatial : required
        Spatial AnnData or ``sctidy_object``.
    cell_type_column : default None
        Reference ``obs`` column of complete nonempty string labels; at least two types are
        required. ``None`` uses the active identity of the reference
        (``uns['sctidy']['defaults']['idents']``, set by ``set_idents``, ``find_clusters`` or
        ``run_samples_clustering``) and raises when none is recorded.
    reference_source : default None
        Reference count source: ``'X'``, ``'layer:<key>'`` or ``'raw'``; finite nonnegative integer
        counts. ``None`` picks the source registered as raw counts in ``uns['sctidy']['sources']``:
        ``'layer:counts'``, else ``X``, else the only counts source (the object default from
        ``set_default_source`` chooses among several); it raises when there is none.
    spatial_source : default None
        Spatial count source: ``'X'``, ``'layer:<key>'`` or ``'raw'``; finite nonnegative integer
        counts. ``None`` picks the source registered as raw counts in ``uns['sctidy']['sources']``:
        ``'layer:counts'``, else ``X``, else the only counts source (the object default from
        ``set_default_source`` chooses among several); it raises when there is none.
    coordinate_key : default 'spatial'
        Spatial ``obsm`` key of finite numeric n x 2 coordinates for the selected library. Default
        ``'spatial'``, where the scTidy spatial readers (and scanpy) store coordinates.
    library_column : default None
        Spatial ``obs`` column identifying libraries; must have no missing values. ``None`` takes
        the library column recorded on the object (``uns['sctidy']['spatial']['library_column']``:
        ``'library_id'``, written by ``read_visium``, ``read_visium_hd``, ``read_stereoseq`` and
        kept by subsetting, saving and ``run_samples_integration`` when every sample records it)
        and raises when none is recorded (single-cell objects record none).
    library : required
        Nonmissing scalar selecting one library; libraries are never pooled.
    units : required
        Nonblank string describing coordinate units; recorded in ``fit``, no conversion is done.
    mode : default 'full'
        ``'full'`` (unnormalized weights over all types), ``'doublet'`` (best pair with
        singlet/doublet classification) or ``'multi'`` (greedy multi-type selection);
        restricted-mode weights sum to one.
    genes : default None
        Optional exact gene IDs present in both sources; ``None`` uses all common genes in
        reference order.
    gene_cutoff : default 0.000125
        Nonnegative minimum profile expression for a gene to be a bulk marker of a type.
    fc_cutoff : default 0.5
        Nonnegative minimum log fold change versus the mean of other types for bulk markers.
    gene_cutoff_reg : default 0.0002
        Nonnegative minimum profile expression for regression markers.
    fc_cutoff_reg : default 0.75
        Nonnegative minimum log fold change for regression markers.
    random_seed : default 0
        Integer in 0..2**31-1 replaying R ``set.seed(random_seed)`` for reference downsampling and
        sigma-estimation sampling.
    max_dense_bytes : default 800_000_000
        Positive integer bound in bytes (8 per float64 element) on each densified block (genes x
        types, types^2, spots x markers); exceeding it raises. Does not change results.
    max_multi_types : default 4
        Positive integer maximum number of types selected per spot in ``'multi'`` mode.
    confidence_threshold : default 5.0
        Positive finite score margin used for confidence assessment in restricted modes.
    doublet_threshold : default 20.0
        Positive finite score penalty/improvement threshold for doublet classification and for
        adding types in ``'multi'`` mode.
    cell_type_classes : default None
        Doublet mode only: complete mapping of every reference type to a nonempty string class;
        affects classification only. ``None`` uses identity classes.
    return_type : default 'rctd'
        ``'rctd'`` returns the result dict; ``'spatial'`` returns an annotated copy of ``spatial``;
        ``'both'`` returns a dict with both.
    metadata_prefix : default 'RCTD_'
        Nonblank prefix for written ``obs`` columns (``<prefix>weight_<type>``,
        ``<prefix>cell_type``, ``<prefix>max_weight``).
    overwrite : default True
        Bool; ``False`` rejects existing output columns before fitting; ``True`` replaces them.
    inplace : default False
        Bool; ``True`` writes the ``obs`` columns into ``spatial`` (requires ``return_type``
        ``'spatial'`` or ``'both'``; views rejected).

    Returns
    -------
    with ``return_type='rctd'``, dict with ``weights`` (spots x types DataFrame), ``diagnostics``
    (per-spot ``status``, ``converged``, ``max_weight``, ``dominant_type``, plus mode-specific
    columns), ``profiles`` (platform-corrected marker profiles), ``platform`` (per-gene factor
    Series) and ``fit`` (sigma, convergence, sampling and parameter metadata). ``'spatial'``
    returns the annotated AnnData/``sctidy_object``; ``'both'`` returns dict ``{'rctd': ...,
    'spatial': ...}``.

    Examples
    --------
    >>> from sctidy.spatial.deconvolution import run_rctd
    >>> rctd_res = run_rctd(reference, spatial, cell_type_column='celltype', reference_source='layer:counts', spatial_source='layer:counts', coordinate_key='spatial', library='slice1', units='pixel', mode='full')
    >>> weights = rctd_res['weights']
    """
    if return_type not in ('rctd', 'spatial', 'both'):
        raise ValueError("return_type must be 'rctd', 'spatial', or 'both'")
    if not isinstance(metadata_prefix, str) or not metadata_prefix.strip():
        raise ValueError('metadata_prefix must be a nonblank string')
    if not isinstance(overwrite, bool) or not isinstance(inplace, bool):
        raise TypeError('overwrite and inplace must be bool')
    if inplace and return_type == 'rctd':
        raise ValueError("inplace requires return_type='spatial' or 'both'")
    if not isinstance(mode, str) or mode not in ('full', 'doublet', 'multi'):
        raise ValueError("mode must be full/doublet/multi; official spacexr has no singlet mode (use doublet classification)")
    if cell_type_classes is not None and mode != 'doublet':
        raise ValueError('cell_type_classes is supported only in doublet mode')
    if isinstance(max_multi_types, (bool, np.bool_)) or not isinstance(max_multi_types, (int, np.integer)) or max_multi_types < 1:
        raise ValueError('max_multi_types must be a positive integer')
    for name, value in [('confidence_threshold', confidence_threshold), ('doublet_threshold', doublet_threshold)]:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)) or not np.isfinite(value) or value <= 0:
            raise ValueError(f'{name} must be finite and positive')
    for name, v in [('gene_cutoff', gene_cutoff), ('fc_cutoff', fc_cutoff),
                    ('gene_cutoff_reg', gene_cutoff_reg), ('fc_cutoff_reg', fc_cutoff_reg)]:
        if isinstance(v, (bool, np.bool_)) or not np.isscalar(v) or not np.isfinite(v) or v < 0:
            raise ValueError(f'{name} must be finite and nonnegative')
    for name, v in [('random_seed', random_seed), ('max_dense_bytes', max_dense_bytes)]:
        if (isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer))
                or v < (0 if name == 'random_seed' else 1)
                or (name == 'random_seed' and v > 2147483647)):
            raise ValueError(f'{name} must be an integer in range')
    r, a = _native(reference), _native(spatial)
    reference_source = resolve_source(r, reference_source, COUNTS)
    spatial_source = resolve_source(a, spatial_source, COUNTS)
    _ids(r.obs_names, 'reference barcodes'); _ids(a.obs_names, 'spatial barcodes')
    if not isinstance(units, str) or not units.strip():
        raise ValueError('units must explicitly describe coordinate units')
    library_column = resolve_library_column(a, library_column, caller='run_rctd')
    if library_column not in a.obs or a.obs[library_column].isna().any():
        raise ValueError('library_column must be present and complete')
    if not pd.api.types.is_scalar(library) or pd.isna(library):
        raise ValueError('library must be an explicit nonmissing scalar')
    selected = np.flatnonzero(a.obs[library_column].eq(library).to_numpy())
    if not len(selected):
        raise ValueError('selected library has no observations')
    if coordinate_key not in a.obsm:
        raise ValueError('unknown coordinate_key')
    c = a.obsm[coordinate_key]
    if isinstance(c, pd.DataFrame) and not c.index.equals(a.obs_names):
        raise ValueError('coordinates must match spatial barcodes exactly')
    coords = np.asarray(c)[selected]
    if coords.shape != (len(selected), 2) or coords.dtype.kind not in 'iuf' or not np.isfinite(coords).all():
        raise ValueError('selected coordinates must be finite numeric n-by-2')
    cell_type_column = resolve_groupby(r, cell_type_column, name='cell_type_column', caller='run_rctd')
    if cell_type_column not in r.obs:
        raise ValueError('missing reference cell_type_column')
    labels = r.obs[cell_type_column]
    if labels.isna().any() or any(not isinstance(v, str) or not v.strip() for v in labels):
        raise ValueError('reference labels must be complete nonempty strings')
    types = sorted(labels.unique())
    if len(types) < 2:
        raise ValueError('reference requires >=2 cell types')
    if cell_type_classes is not None:
        if (not isinstance(cell_type_classes, Mapping)
                or any(not isinstance(k, str) or not k.strip() for k in cell_type_classes)
                or set(cell_type_classes) != set(types)
                or any(not isinstance(v, str) or not v.strip() for v in cell_type_classes.values())):
            raise ValueError('cell_type_classes must be a complete exact type-to-nonempty-string class mapping')
    xr, fr, nr = _counts(r, reference_source)
    # spacexr 2.2.1 Reference(min_UMI = 100): only cells with UMI >= 100 (all-gene
    # totals) enter the reference; they define the draws, the per-type cell counts
    # and the profiles. R set.seed(random_seed) replay: draws (i)-(ii) happen inside
    # Reference() and create.RCTD() and depend only on these per-type counts.
    in_reference = nr >= _REFERENCE_MIN_UMI
    if not in_reference.any():
        raise ValueError(f'no reference cell has UMI >= {_REFERENCE_MIN_UMI} '
                         '(spacexr Reference min_UMI); nothing to build profiles from')
    unif = _RUnif(random_seed)
    codes = pd.Categorical(labels, categories=types).codes
    type_cells = [np.flatnonzero(in_reference & (codes == k)) for k in range(len(types))]
    reference_downsampled = max(len(c) for c in type_cells) > _REFERENCE_MAX_CELLS
    dropped_types = []
    if reference_downsampled:
        # (i) Reference(n_max_cells = 10000) -> create_downsampled_data: per level,
        # sample(which(cell_types == level), min(10000, n)); the kept cells define
        # profiles. Its droplevels() removes types without any UMI >= 100 cell.
        type_cells = [c[_sample_int(unif, len(c), min(_REFERENCE_MAX_CELLS, len(c)))] for c in type_cells]
        dropped_types = [t for t, c in zip(types, type_cells) if not len(c)]
        if dropped_types:
            warnings.warn('reference cell types without cells with UMI >= 100 are dropped, as by '
                          'spacexr Reference downsampling (droplevels): ' + ', '.join(dropped_types),
                          RuntimeWarning)
            type_cells = [c for c in type_cells if len(c)]
            types = [t for t in types if t not in dropped_types]
            if len(types) < 2:
                raise ValueError('reference requires >=2 cell types with cells with UMI >= 100')
    # create.RCTD -> process_cell_type_info(CELL_MIN = 25) on the filtered reference;
    # types with no cell at UMI >= 100 count as 0 unless dropped above.
    below = [f'{t} ({len(c)})' for t, c in zip(types, type_cells) if len(c) < 25]
    if below:
        raise ValueError('reference requires >=25 cells with UMI >= 100 per cell type '
                         '(spacexr Reference min_UMI = 100, create.RCTD CELL_MIN = 25); '
                         'below: ' + ', '.join(below))
    class_mapping = dict(zip(types, types))
    if cell_type_classes is not None:
        class_mapping = {t: cell_type_classes[t] for t in types}
    output_names = ([metadata_prefix + 'weight_' + t for t in types] +
                    [metadata_prefix + 'cell_type', metadata_prefix + 'max_weight'])
    standard_suffixes = ('cell_type', 'max_weight', 'spot_class', 'first_type',
        'second_type', 'first_class', 'second_class', 'min_score', 'singlet_score',
        'conv_all', 'conv_doublet', 'first_weight', 'second_weight')
    owned_columns = [name for name in a.obs if name in
                     output_names + [metadata_prefix + s for s in standard_suffixes]]
    if return_type != 'rctd':
        if inplace and a.is_view:
            raise ValueError('inplace view writes are unsupported')
        if not overwrite and owned_columns:
            raise ValueError('output metadata already exists; use overwrite=True')
        from sctidy.core.tidy_object import _record, _mapping
        if any(name in ('obs_id', _mapping(_record(a), 'defaults').get('idents')) for name in set(output_names) | set(owned_columns)):
            raise ValueError('reserved metadata destination')
    xs, fs, ns = _counts(a, spatial_source)
    # (ii) create.RCTD(keep_reference = FALSE): create_downsampled_data(reference,
    # n_samples = 5), result discarded; only the stream advances.
    for c in type_cells:
        _sample_int(unif, len(c), min(_DOWNSAMPLE_KEEP, len(c)))
    common = fr[fr.isin(fs)] if genes is None else _ids(genes, 'genes')
    if not len(common) or not common.isin(fr).all() or not common.isin(fs).all():
        raise ValueError('genes must be nonempty exact IDs common to both sources')
    if 8 * max(len(common)*len(types), len(types)**2) > max_dense_bytes:
        raise ValueError('selected dense computation exceeds max_dense_bytes')
    xr = xr[:, fr.get_indexer(common)]
    # Sparse selected counts; all-common-gene sums are exact integer sums.
    ys = sparse.csr_matrix(xs[selected][:, fs.get_indexer(common)])
    # get_cell_type_info: per type, mean of counts/UMI over the Reference cells
    # (UMI >= 100, after optional downsampling); cells summed in input order.
    profiles = np.column_stack([np.asarray(xr[m].T @ (1/nr[m])).ravel()/m.sum()
                                for m in (np.isin(np.arange(len(codes)), c) for c in type_cells)])
    n = ns[selected]
    keep = (n >= 100) & (n <= 20000000) & (np.asarray(ys.sum(axis=1)).ravel() >= 10)
    if not keep.any():
        raise ValueError('no spots pass official UMI/count filters')
    bulk = np.asarray(ys[np.flatnonzero(keep)].sum(axis=0)).ravel()
    eligible = (bulk >= 3) & ~common.str.contains('mt-', regex=False)
    def markers(expr, fc):
        out = []
        for k in range(len(types)):
            other = (profiles.sum(axis=1)-profiles[:, k])/(len(types)-1)
            ix = np.flatnonzero(eligible & (profiles[:, k] > expr) & (np.log(profiles[:, k]+1e-9)-np.log(other+1e-9) > fc))
            out.extend(i for i in ix if i not in out)
        return np.asarray(out, dtype=int)
    reg, bg = markers(gene_cutoff_reg, fc_cutoff_reg), markers(gene_cutoff, fc_cutoff)
    if min(len(reg), len(bg)) < 10:
        raise ValueError('fewer than 10 regression or bulk marker genes')
    if not np.isin(reg, bg).all():
        raise ValueError('bounded implementation requires regression markers within bulk markers')
    if 8 * len(selected)*len(bg) > max_dense_bytes:
        raise ValueError('selected dense computation exceeds max_dense_bytes')
    # Densify only the bulk-marker columns used by the fits (reg is within bg);
    # column positions follow bg so y[:, reg] == yb[:, reg_in_bg].
    yb = _dense(ys[:, bg])
    reg_in_bg = pd.Index(bg).get_indexer(reg)
    keep &= yb.sum(axis=1) >= 10
    if not keep.any():
        raise ValueError('no spots pass bulk-marker count filter')
    yf, nf = yb[keep], n[keep]
    from sctidy._vendor.rctd.extension import MAX_COUNT
    # spacexr truncates counts > K_val (1000) inside its non-bulk kernels
    # (calc_Q_all, solveIRWLS.weights); the vendored likelihood/fit do the same,
    # so counts are passed raw here. Bulk/platform/nUMI/filters stay untruncated.
    yreg = yf[:, reg_in_bg]
    over = yreg > MAX_COUNT
    bulk = np.zeros(len(common))
    bulk[bg] = yf.sum(axis=0)
    bi = bg[bulk[bg] >= 10]
    bw, bc, _ = fit(profiles[bi]*nf.sum(), bulk[bi], nf.sum(), bulk=True, iterations=100, tolerance=.0001)
    if bw.sum() <= 0:
        raise RuntimeError('bulk fit has zero total weight')
    factors = (bulk[bg]/nf.sum())/(profiles[bg] @ (bw/bw.sum()))
    if not np.isfinite(factors).all() or (factors <= 0).any():
        raise RuntimeError('platform effect normalization is undefined')
    corrected = profiles[bg]*factors[:, None]
    s = corrected[pd.Index(bg).get_indexer(reg)]
    si = np.flatnonzero(nf > 300)
    if not len(si):
        raise ValueError('no spots with UMI >300 for sigma estimation')
    # (iii) choose_sigma_c: sample(names(puck@nUMI[puck@nUMI > 300]), N_fit), N_fit = min(1000, n).
    si = si[_sample_int(unif, len(si), min(1000, len(si)))]
    sigma = 100
    history = []
    entry_hashes = []
    all_converged = bc
    sigma_values = tables()[0]
    for _ in range(8):
        w = []
        for i in si:
            wi, ok, _ = fit(s*nf[i], yf[i, reg_in_bg], nf[i], sigma=sigma)
            w.append(wi); all_converged &= ok
        # as.vector(prediction): genes vary fastest within each sampled spot.
        prediction = np.maximum((np.asarray(w) @ s.T)*nf[si, None], 1e-4).ravel()
        observed = yf[si][:, reg_in_bg].ravel()
        # (iv) chooseSigma: use_ind = sample(1:length(X), min(1e6, length(X))).
        use = _sample_int_fast(unif, prediction.size, min(_SIGMA_MAX_ENTRIES, prediction.size))
        entry_hashes.append(hashlib.sha256(use.astype('<i8').tobytes()).hexdigest())
        prediction, observed = prediction[use], observed[use]
        pos = int(np.flatnonzero(sigma_values == sigma)[0])
        candidates = sigma_values[max(0,pos-8):pos+9]
        scores = [min(-likelihood(observed, prediction*m, v)[0].sum() for m in (.8,.9,1.,1.1,1.2)) for v in candidates]
        new = int(candidates[np.argmin(scores)])
        history.append(new)
        if new == sigma:
            break
        sigma = new
    weights = pd.DataFrame(np.nan, index=a.obs_names.copy(), columns=types)
    diagnostics = pd.DataFrame({'status': 'other_library'}, index=a.obs_names.copy())
    diagnostics.loc[a.obs_names[selected], 'status'] = 'filtered_counts'
    diagnostics['converged'] = pd.array([pd.NA]*a.n_obs, dtype='boolean')
    diagnostics['max_weight'] = pd.Series(np.nan, index=a.obs_names, dtype=float)
    diagnostics['dominant_type'] = pd.Series(pd.NA, index=a.obs_names, dtype=object)
    mode_details = {}
    for i, barcode in zip(np.flatnonzero(keep), a.obs_names[selected[keep]]):
        if mode == 'full':
            wi, ok, _ = fit(s*n[i], yb[i, reg_in_bg], n[i], sigma=sigma)
        else:
            from sctidy._vendor.rctd.modes import restricted
            wi, detail = restricted(s*n[i], yb[i, reg_in_bg], n[i], sigma, mode,
                                    max_types=max_multi_types, confidence=confidence_threshold,
                                    penalty=doublet_threshold,
                                    classes=tuple(class_mapping[t] for t in types))
            ok = detail['conv_all'] and detail['conv_sub'] and detail['score_converged']
            for key in ('first_index', 'second_index'):
                if key in detail:
                    detail[key.replace('_index', '_type')] = types[detail.pop(key)]
            for key in ('cell_type_indices', 'candidate_indices'):
                if key in detail:
                    detail[key.replace('_indices', 's')] = tuple(types[j] for j in detail.pop(key))
            if 'pair_scores' in detail:
                detail['pair_scores'] = tuple((types[t], types[u], v) for t, u, v in detail['pair_scores'])
                detail['singlet_scores'] = tuple((types[t], v) for t, v in detail['singlet_scores'])
            mode_details[barcode] = detail
        weights.loc[barcode] = wi
        diagnostics.loc[barcode, ['status','converged']] = ['fitted', ok]
        if np.isfinite(wi).all() and np.any(wi > 0):
            diagnostics.loc[barcode, ['max_weight', 'dominant_type']] = [float(np.max(wi)), types[int(np.argmax(wi))]]
        all_converged &= ok
    if not all_converged:
        warnings.warn('RCTD reached iteration limits in one or more fits; inspect convergence', RuntimeWarning)
    if mode_details:
        extra = pd.DataFrame.from_dict(mode_details, orient='index').reindex(a.obs_names)
        diagnostics = diagnostics.join(extra)
    result = {'weights': weights, 'diagnostics': diagnostics,
            'profiles': pd.DataFrame(corrected, index=common[bg], columns=types),
            'platform': pd.Series(factors, index=common[bg], name='platform_factor'),
            'fit': {'mode': mode, 'sigma': sigma/100, 'sigma_history': history,
                    'bulk_converged': bool(bc), 'all_converged': bool(all_converged),
                    'bulk_weights': dict(zip(types, bw)), 'regression_genes': common[reg].tolist(),
                    'library': library, 'units': units, 'seed': int(random_seed),
                    'rng': 'R set.seed(seed) replay: Mersenne-Twister/Inversion/Rejection',
                    'reference_downsampled': bool(reference_downsampled),
                    'reference_min_umi': _REFERENCE_MIN_UMI,
                    'reference_cells': int(sum(len(c) for c in type_cells)),
                    'reference_cells_below_min_umi': int(np.count_nonzero(~in_reference)),
                    'reference_cells_per_type': {t: int(len(c)) for t, c in zip(types, type_cells)},
                    'reference_dropped_types': list(dropped_types),
                    'sigma_spots': a.obs_names[selected[keep]][si].tolist(),
                    'sigma_entry_rule': 'chooseSigma sample(1:length(X), min(1e6, length(X)))',
                    'sigma_entry_sha256': entry_hashes,
                    'reference_source': reference_source, 'spatial_source': spatial_source,
                    'coordinate_key': coordinate_key, 'library_column': library_column,
                    'count_range': (0, MAX_COUNT), 'high_count_entries': int(np.count_nonzero(yreg > 100)),
                    'count_cap': MAX_COUNT, 'truncated_entries': int(np.count_nonzero(over)),
                    'truncated_spots': int(np.count_nonzero(over.any(axis=1))),
                    'truncated_genes': common[reg[over.any(axis=0)]].tolist(),
                    'likelihood_extension': 'spacexr_get_Q_gamma_0.004_NY_5000_natural_spline',
                    'source_revision': '9f5dc33c8060f946c6072a138b70e189636e1435'}}
    if mode != 'full':
        result['fit'].update(weights_semantics='normalized_restricted_fit',
                             class_mapping=('identity' if all(t == c for t, c in class_mapping.items())
                                            else dict(class_mapping)),
                             cell_type_classes=dict(class_mapping),
                             max_multi_types=int(max_multi_types),
                             confidence_threshold=float(confidence_threshold),
                             doublet_threshold=float(doublet_threshold))
    if return_type == 'rctd':
        return result
    from sctidy.core._adata_utils import _candidate
    from sctidy.core.tidy_object import sctidy_object
    target = _candidate(a)
    target.obs = target.obs.drop(columns=owned_columns)
    w = result['weights']
    labels_out = pd.Series(pd.NA, index=w.index, dtype=object)
    valid = w.notna().all(axis=1)
    labels_out.loc[valid] = w.loc[valid].idxmax(axis=1)
    columns = {metadata_prefix + 'cell_type': labels_out,
               metadata_prefix + 'max_weight': w.max(axis=1)}
    columns.update({metadata_prefix + 'weight_' + t: w[t] for t in types})
    for name, values in columns.items():
        if name in target.obs and not overwrite:
            raise ValueError(f'output column already exists: {name}')
        target.obs[name] = values.reindex(target.obs_names)
    if inplace:
        a.obs = target.obs
        spatial_result = spatial
    else:
        spatial_result = sctidy_object(target) if isinstance(spatial, sctidy_object) else target
    if return_type == 'spatial':
        return spatial_result
    return {'rctd': result, 'spatial': spatial_result}


@sctidy_io
@single_threaded
def run_rctd_list(reference, *, cell_type_column=None, reference_source=None, spatial_objects,
                  spatial_source=None, coordinate_key='spatial', library_column=None, units, libraries=None,
                  genes=None, random_seed=42, **kwargs):
    """Run RCTD on several spatial slices with one shared reference and gene set.

    Port of ``run_rctd_list.R``: validates every slice, intersects their feature names (and
    ``genes`` when given) into one shared gene set, and calls ``run_rctd`` once per slice with
    that gene set and the same seed. Each slice therefore matches a standalone ``run_rctd``
    call with those genes, regardless of its position in the list. Slices are fitted
    separately; counts are never pooled and nothing is saved.

    Parameters
    ----------
    reference : required
        Single-cell reference AnnData or ``sctidy_object``, shared by every slice.
    cell_type_column : default None
        Reference ``obs`` column of complete nonempty string labels; at least two types are
        required. ``None`` uses the active identity of the reference
        (``uns['sctidy']['defaults']['idents']``, set by ``set_idents``, ``find_clusters`` or
        ``run_samples_clustering``) and raises when none is recorded.
    reference_source : default None
        Reference count source: ``'X'``, ``'layer:<key>'`` or ``'raw'``. ``None`` picks the source
        registered as raw counts in ``uns['sctidy']['sources']``: ``'layer:counts'``, else ``X``,
        else the only counts source (the object default from ``set_default_source`` chooses among
        several); it raises when there is none.
    spatial_objects : required
        Mapping of slice name -> spatial AnnData/``sctidy_object``, or a sequence of them (named
        ``slice1`` ... ``sliceN``). Names must be nonblank strings and unique.
    spatial_source : default None
        Spatial count source: ``'X'``, ``'layer:<key>'`` or ``'raw'``. ``None`` picks the source
        registered as raw counts in ``uns['sctidy']['sources']``: ``'layer:counts'``, else ``X``,
        else the only counts source (the object default from ``set_default_source`` chooses among
        several); it raises when there is none. Resolved for each slice from its own registry.
    coordinate_key : default 'spatial'
        Spatial ``obsm`` key of finite numeric n x 2 coordinates in every slice. Default
        ``'spatial'``, where the scTidy spatial readers (and scanpy) store coordinates.
    library_column : default None
        Spatial ``obs`` column identifying libraries; must be complete in every slice. ``None``
        takes, for each slice, the library column recorded on it
        (``uns['sctidy']['spatial']['library_column']``, ``'library_id'`` from the spatial readers)
        and raises for a slice without a record.
    units : required
        Nonblank string describing coordinate units; recorded in every ``fit``.
    libraries : default None
        Mapping of slice name -> nonmissing scalar library, or ``None`` when each slice holds
        exactly one library value. Other libraries are never pooled.
    genes : default None
        Optional exact gene IDs intersected with the genes shared by all slices; the intersection
        follows ``genes`` order, as R ``intersect(genes, shared)``. The shared genes are then
        restricted to those in ``reference_source``, as R ``build_rctd_reference`` does.
    random_seed : default 42
        Integer seed passed to every slice, so each result equals a standalone call.
    **kwargs
        Further ``run_rctd`` arguments such as ``mode``, ``return_type``, thresholds or
        ``metadata_prefix``; ``library``, ``genes`` and ``random_seed`` are set by the wrapper.

    Returns
    -------
    dict mapping each slice name to that slice's ``run_rctd`` result (see ``run_rctd`` for
    ``return_type``).

    Examples
    --------
    >>> from sctidy.spatial.deconvolution import run_rctd_list
    >>> slices = run_rctd_list(reference, cell_type_column='celltype', reference_source='layer:counts', spatial_objects={'slice1': spatial1, 'slice2': spatial2}, spatial_source='layer:counts', coordinate_key='spatial', units='pixel', mode='full')
    """
    if isinstance(spatial_objects, Mapping):
        names = list(spatial_objects)
        for name in names:
            if not isinstance(name, str) or not name.strip():
                raise ValueError('spatial_objects names must be nonblank strings')
        slices = [spatial_objects[name] for name in names]
    elif isinstance(spatial_objects, (list, tuple)):
        slices = list(spatial_objects)
        names = [f'slice{i}' for i in range(1, len(slices) + 1)]
    else:
        raise TypeError('spatial_objects must be a mapping or sequence of spatial objects')
    if not slices:
        raise ValueError('spatial_objects must contain at least one slice')
    if len(set(names)) != len(names):
        raise ValueError('spatial_objects names must be unique')
    native = [_native(s) for s in slices]
    cell_type_column = resolve_groupby(_native(reference), cell_type_column, name='cell_type_column',
                                       caller='run_rctd_list')
    # source=None resolves per object: each slice and the reference use their own registry.
    spatial_sources = [resolve_source(a, spatial_source, COUNTS) for a in native]
    reference_source = resolve_source(_native(reference), reference_source, COUNTS)
    # Feature IDs of the count sources actually fitted (raw may differ from var_names).
    features = [list(get_expression(a, source=s, copy=False).feature_ids)
                for a, s in zip(native, spatial_sources)]
    shared = features[0]
    for other in features[1:]:
        present = set(other)
        shared = [gene for gene in shared if gene in present]
    if genes is not None:
        requested = list(_ids(genes, 'genes'))
        available = set(shared)
        shared = [gene for gene in requested if gene in available]
    if not shared:
        raise ValueError('No genes are shared by all spatial slices.')
    # R build_rctd_reference(genes = shared): intersect(shared, rownames(reference counts)).
    in_reference = set(get_expression(_native(reference), source=reference_source, copy=False).feature_ids)
    shared = [gene for gene in shared if gene in in_reference]
    if not shared:
        raise ValueError('None of the genes shared by all spatial slices are present in the reference.')
    if libraries is not None:
        if not isinstance(libraries, Mapping):
            raise TypeError('libraries must be a mapping of slice name to library value')
        missing = [name for name in names if name not in libraries]
        if missing:
            raise ValueError('libraries has no entry for slice(s): ' + ', '.join(missing))
        extra = [str(name) for name in libraries if name not in names]
        if extra:
            raise ValueError('libraries names not in spatial_objects: ' + ', '.join(extra))
    selected, columns = {}, {}
    for name, a in zip(names, native):
        # library_column=None resolves per slice: each slice uses its own record.
        column = columns[name] = resolve_library_column(a, library_column,
                                                        caller=f'run_rctd_list (slice {name!r})')
        if column not in a.obs or a.obs[column].isna().any():
            raise ValueError('library_column must be present and complete')
        if libraries is not None:
            selected[name] = libraries[name]
        else:
            unique = a.obs[column].drop_duplicates()
            if len(unique) != 1:
                raise ValueError(f'slice {name!r} contains {len(unique)} library values; '
                                 'pass libraries to select one per slice')
            selected[name] = unique.iloc[0]
    results = {}
    for name, spatial, source in zip(names, slices, spatial_sources):
        results[name] = run_rctd(reference, spatial, cell_type_column=cell_type_column,
                                 reference_source=reference_source,
                                 spatial_source=source,
                                 coordinate_key=coordinate_key,
                                 library_column=columns[name], library=selected[name],
                                 units=units, genes=shared, random_seed=random_seed,
                                 **kwargs)
    return results
