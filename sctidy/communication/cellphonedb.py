"""Explicit human CellPhoneDB statistical analysis; no normalization or result saving.

The permutation method runs in ``sctidy.communication._cellphonedb_native`` (a port of
CellPhoneDB 5.0.1 ``statistical_analysis``, MIT); the ``cellphonedb`` package is
not required at runtime.
"""
from collections.abc import Mapping
import hashlib
import io
import re
from numbers import Integral, Real
from pathlib import Path
import zipfile

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from sctidy.core._species import resolve_species
from sctidy.core._threads import require_single_thread, single_threaded
from sctidy.core._boundary import sctidy_io
from sctidy.core.plot_data import _plot_data_decorator as plot_data
from sctidy.core._idents import resolve_groupby
from sctidy.core import _registry


def _ids(values, name, unique=True):
    values = pd.Index(values)
    if not len(values) or any(not isinstance(x, str) or not x.strip() for x in values):
        raise ValueError(f'{name} must contain nonblank literal strings')
    if unique and values.has_duplicates:
        raise ValueError(f'{name} must be unique')
    return values


def _safe_metadata(values, name):
    # Reuse the reference script's TSV round-trip check, without untested remapping.
    if any(any(c in x for c in '|\t\r\n') or re.fullmatch(r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?', x) for x in values):
        raise ValueError(f'{name}: unsafe metadata IDs; reversible remapping is not supported')
    buf = io.StringIO()
    pd.DataFrame({'value': values}).to_csv(buf, sep='\t', index=False)
    buf.seek(0)
    restored = pd.read_csv(buf, sep='\t')['value'].tolist()
    if any(not isinstance(y, str) or x != y for x, y in zip(values, restored)):
        raise ValueError(f'{name}: pandas TSV inference is not lossless; remapping is not supported')


def _integer(value, name, minimum=1, maximum=None):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < minimum or (maximum is not None and value > maximum):
        raise ValueError(f'{name} must be an integer in [{minimum}, {maximum}]')


def _real(value, name, low, high, open_low=False):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not np.isfinite(value) or value > high or (value <= low if open_low else value < low):
        raise ValueError(f'{name} is outside its finite valid range')


@sctidy_io
@single_threaded
def run_cellphonedb_statistical(data, *, source=None, groupby=None, species=None, counts_data,
                               database_zip, n_permutations=1000, threshold=0.1,
                               p_value_cutoff=0.05, n_jobs=1, random_seed=42, max_memory_bytes=None):
    """Return all native tables plus support/provenance, without saving final files.

    Requires uns['sctidy']['sources'][source]['kind']=='log1p_normalized'.
    The memory guard uses MiB (2**20 bytes), estimating one dense matrix,
    not peak RSS. Native CPDB
    densifies. Cell permutations are not biological-replicate inference.
    Unsafe metadata tokens are explicitly rejected, never silently coerced.
    ``n_jobs``: only 1 is supported in this release.

    Parameters
    ----------
    data : required
        In-memory ``AnnData`` or ``sctidy_object``. Backed AnnData is rejected.
    source : default None
        Expression matrix: ``'X'``, ``'raw'`` or ``'layer:<key>'``. It must be registered in
        ``uns['sctidy']['sources']`` with kind ``log1p_normalized``. Values must be real, finite,
        nonnegative and not all zero. ``None`` picks the one source registered as natural-log1p
        normalized in ``uns['sctidy']['sources']`` (``'layer:lognorm'`` after ``normalize_log1p``,
        ``'layer:data'`` for a Seurat object whose ``data`` layer reproduces LogNormalize); among
        several the object default (``set_default_source``) chooses, otherwise it raises, as it
        does when there is none.
    groupby : default None
        ``obs`` column with the cell-group labels. Labels must be nonblank strings, and there must
        be at least 2 groups. ``None`` uses the active identity
        (``uns['sctidy']['defaults']['idents']``, set by ``set_idents``, ``find_clusters`` or
        ``run_samples_clustering``) and raises when none is recorded.
    species : default None
        Only ``'human'`` is supported; ``'mouse'`` raises. ``None`` uses the species recorded on
        the object (or its Ensembl gene IDs) and raises when it is unknown.
    counts_data : required
        Gene-ID type used for exact matching against the database ``gene_table``: ``'ensembl'``,
        ``'gene_name'`` or ``'hgnc_symbol'``. Zero matches raise.
    database_zip : required
        Path to an existing local CellPhoneDB database ZIP. It is read only and never downloaded.
    n_permutations : default 1000
        Positive integer number of label permutations. With ``n_jobs=1`` it must be at least 51, to
        keep the CellPhoneDB 5.0.1 contract.
    threshold : default 0.1
        Minimum fraction of cells in a group that must express each partner, in [0, 1].
    p_value_cutoff : default 0.05
        P-value cutoff in (0, 1] used to build ``significant_means``.
    n_jobs : default 1
        Only ``1`` is supported.
    random_seed : default 42
        Integer seed in [0, 2**32 - 1] used for the permutations. The global NumPy RNG state is
        restored afterwards.
    max_memory_bytes : default None
        Optional positive integer budget in bytes. It is compared against a lower bound of ``cells
        × genes × max(itemsize, 4)`` bytes for one dense matrix, and exceeding it raises
        ``MemoryError``. This is not a peak-RSS limit. ``None`` means no check.

    Returns
    -------
    ``dict`` with every native table returned by the backend, such as ``means``, ``pvalues``,
    ``significant_means``, ``deconvoluted``, ``deconvoluted_percents`` and the two ``CellSign_*``
    keys. It also contains four support tables: ``group_sizes``, ``id_mapping``, ``gene_coverage``
    and ``provenance``.

    Examples
    --------
    >>> from sctidy.communication.cellphonedb import run_cellphonedb_statistical
    >>> cpdb_res = run_cellphonedb_statistical(adata, source='layer:lognorm', groupby='celltype', counts_data='hgnc_symbol', database_zip='cellphonedb.zip', n_permutations=1000)
    """
    groupby = resolve_groupby(data, groupby, caller='run_cellphonedb_statistical')
    from sctidy.core.tidy_object import sctidy_object
    a = data.adata if isinstance(data, sctidy_object) else data
    if not isinstance(a, ad.AnnData):
        raise TypeError('data must be AnnData or sctidy_object')
    species = resolve_species(species, a, caller='run_cellphonedb_statistical')
    if species != 'human':
        raise ValueError("CellPhoneDB supports species='human' only; mouse/ortholog conversion is unsupported")
    if counts_data not in ('ensembl', 'gene_name', 'hgnc_symbol'):
        raise ValueError('counts_data must be ensembl, gene_name or hgnc_symbol')
    _integer(n_permutations, 'n_permutations')
    n_jobs = require_single_thread(n_jobs, 'n_jobs')
    if n_jobs == 1 and n_permutations < 51:
        # Kept from the CellPhoneDB 5.0.1 contract (its single-thread path failed below 51).
        raise ValueError('CellPhoneDB 5.0.1 single-thread requires n_permutations>=51 (native progress-step bug)')
    _integer(random_seed, 'random_seed', 0, 2**32 - 1)
    _real(threshold, 'threshold', 0, 1)
    _real(p_value_cutoff, 'p_value_cutoff', 0, 1, True)
    if max_memory_bytes is not None and (isinstance(max_memory_bytes, (bool, np.bool_))
                                         or not isinstance(max_memory_bytes, Integral)
                                         or max_memory_bytes < 1):
        raise ValueError('max_memory_bytes must be a positive integer (bytes)')
    if a.isbacked:
        raise ValueError('backed AnnData is unsupported')
    from sctidy.core._sources import LOG1P, resolve_source
    source = resolve_source(a, source, LOG1P)
    if not isinstance(source, str):
        raise ValueError('source must be X, raw or layer:<key>')
    if source == 'X':
        matrix, var = a.X, a.var
    elif source == 'raw' and a.raw is not None:
        matrix, var = a.raw.X, a.raw.var
    elif source.startswith('layer:') and source[6:] in a.layers:
        matrix, var = a.layers[source[6:]], a.var
    else:
        raise ValueError('selected source does not exist')
    sources = _registry.section(a, _registry.SOURCES)
    entry = sources.get(source) if isinstance(sources, Mapping) else None
    if not isinstance(entry, Mapping) or entry.get('kind') != 'log1p_normalized':
        raise ValueError('selected source must be explicitly registered as kind=log1p_normalized')
    cells, genes = _ids(a.obs_names, 'barcodes'), _ids(var.index, 'genes')
    if not isinstance(groupby, str) or groupby not in a.obs or not isinstance(a.obs[groupby], pd.Series):
        raise ValueError('groupby must identify a unique obs column')
    labels = _ids(a.obs[groupby].tolist(), 'group labels', unique=False)
    groups = labels.unique()
    if len(groups) < 2:
        raise ValueError('adapter requires at least two groups')
    _safe_metadata(cells, 'barcodes')
    _safe_metadata(labels, 'group labels')
    if not isinstance(matrix, np.ndarray) and not sparse.issparse(matrix):
        raise ValueError('only in-memory NumPy/SciPy matrices are supported')
    if matrix.shape != (len(cells), len(genes)):
        raise ValueError('selected matrix axes do not match')
    # Reject over-budget matrices before allocating expression-scan temporaries.
    estimated = len(cells) * len(genes) * max(matrix.dtype.itemsize, 4)
    if max_memory_bytes is not None and estimated > max_memory_bytes:
        raise MemoryError(f'dense matrix lower bound {estimated} bytes exceeds max_memory_bytes')
    values = matrix.data if sparse.issparse(matrix) else matrix
    if values.dtype.kind not in 'iuf' or not np.isfinite(values).all() or (values < 0).any() or not (values > 0).any():
        raise ValueError('expression must be real, non-bool, finite, nonnegative and not all zero')
    db = Path(database_zip).expanduser().resolve(strict=True)
    if not db.is_file():
        raise ValueError('database_zip must be an explicit local file')
    digest = hashlib.sha256()
    with db.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    with zipfile.ZipFile(db) as archive:
        dbgenes = pd.read_csv(archive.open('gene_table.csv'))
    matched = genes.isin(dbgenes[counts_data].dropna())
    if not matched.any():
        raise ValueError('zero exact gene-ID matches in the selected database')
    from sctidy.communication import _cellphonedb_native as backend_method
    # Isolate all backend input; the backend may modify matrices or annotations.
    backend = ad.AnnData(X=matrix.copy(), obs=pd.DataFrame(index=cells.copy()),
                         var=pd.DataFrame(index=genes.copy()))
    # Same cell -> cell_type table CellPhoneDB read back from its metadata TSV;
    # _safe_metadata above guarantees that round trip is lossless.
    meta = pd.DataFrame({'cell_type': list(labels)}, index=pd.Index(list(cells), name='cell'))
    rng = np.random.get_state()
    try:
        native = backend_method.call(
            cpdb_file_path=str(db), meta=meta, counts=backend, counts_data=counts_data,
            iterations=int(n_permutations), threshold=float(threshold), pvalue=float(p_value_cutoff),
            threads=int(n_jobs), debug_seed=int(random_seed), separator='|')
    finally:
        np.random.set_state(rng)
    support_keys = {'provenance', 'group_sizes', 'id_mapping', 'gene_coverage'}
    if not isinstance(native, dict) or support_keys.intersection(native):
        raise RuntimeError('native return is not a dict or collides with support keys')
    return {**native,
            'group_sizes': pd.DataFrame({'group': groups, 'n_cells': [int((labels == g).sum()) for g in groups]}),
            'id_mapping': pd.DataFrame({'cell_id': cells, 'backend_cell_id': cells, 'group': labels, 'backend_group': labels}),
            'gene_coverage': pd.DataFrame({'gene_id': genes, 'matched': matched}),
            'provenance': pd.DataFrame([{
                'cellphonedb_version': backend_method.CELLPHONEDB_VERSION,
                'backend': backend_method.BACKEND,
                'database_zip': str(db), 'database_sha256': digest.hexdigest(),
                'database_source_license': 'unverified', 'species': species,
                'source': source, 'expression_kind': entry['kind'], 'groupby': groupby,
                'counts_data': counts_data, 'n_permutations': int(n_permutations), 'threshold': threshold,
                'p_value_cutoff': p_value_cutoff, 'n_jobs': int(n_jobs), 'seed': int(random_seed),
                'estimated_dense_bytes': estimated,
                'max_memory_bytes': None if max_memory_bytes is None else int(max_memory_bytes),
                'matched_genes': int(matched.sum()), 'input_genes': len(genes),
                'memory_unit': 'bytes',
                'memory_note': 'one dense matrix lower bound; not peak RSS',
                'inference_unit': 'cell-label permutation; not biological replicates',
                'pvalue_note': 'native unadjusted permutation p-values; not FDR'}])}


@plot_data
@single_threaded
def tidy_cellphonedb_interactions(significant_means, *, separator='|'):
    """Melt native wide ``significant_means`` into a long table of significant pairs.

    Port of py_scripts ``tidy_significant_interactions``. Columns containing
    ``separator`` (``cell_a|cell_b``) become ``cell_pair``; their values become
    numeric ``means``. All other columns are kept, in order, before
    ``cell_pair`` and ``means``; if ``interacting_pair`` is only the index it is
    restored as a column. Non-numeric, NaN (non-significant) and zero means
    are dropped; rows stay in melt order (cell-pair major). Returns a new
    DataFrame with a fresh RangeIndex; the input is not modified.

    Parameters
    ----------
    significant_means : required
        ``pandas.DataFrame``, the native wide ``significant_means`` table. It must contain or index
        ``interacting_pair``, and it must not already have ``cell_pair`` or ``means`` columns.
    separator : default '|'
        Nonempty string that joins the two cell types in the pair column names.

    Returns
    -------
    new ``pandas.DataFrame`` that keeps the id columns and adds ``cell_pair`` and ``means``. Rows
    are in melt order, grouped by cell pair, with a fresh ``RangeIndex``. For a user call it is a
    ``sctidy_plot_dict`` or ``sctidy_plot_table`` (see ``sctidy.core.plot_data``) drawn with
    ``.plot_cellphonedb_interactions()``.

    Examples
    --------
    >>> from sctidy.communication.cellphonedb import tidy_cellphonedb_interactions
    >>> interactions = tidy_cellphonedb_interactions(cpdb_res['significant_means'])
    """
    if not isinstance(significant_means, pd.DataFrame):
        raise TypeError('significant_means must be a pandas DataFrame')
    if not isinstance(separator, str) or not separator:
        raise ValueError('separator must be a nonempty string')
    frame = significant_means.copy()
    if 'interacting_pair' not in frame.columns:
        frame = frame.reset_index()
        if 'interacting_pair' not in frame.columns and 'index' in frame.columns:
            frame = frame.rename(columns={'index': 'interacting_pair'})
    if 'interacting_pair' not in frame.columns:
        raise ValueError("significant_means must contain or index an 'interacting_pair' column")
    pair_columns = [c for c in frame.columns
                    if isinstance(c, str) and separator in c and c != 'interacting_pair']
    if not pair_columns:
        raise ValueError(f'no CellPhoneDB cell-type-pair columns containing {separator!r} were found')
    if {'cell_pair', 'means'}.intersection(frame.columns):
        raise ValueError("input already has 'cell_pair' or 'means' columns")
    id_columns = [c for c in frame.columns if c not in pair_columns]
    tidy = frame.melt(id_vars=id_columns, value_vars=pair_columns, var_name='cell_pair', value_name='means')
    tidy['means'] = pd.to_numeric(tidy['means'], errors='coerce')
    tidy = tidy.dropna(subset=['means'])
    tidy = tidy.loc[tidy['means'] != 0]
    return tidy.reset_index(drop=True)


@single_threaded
def plot_cellphonedb_interactions(interactions, *, top_n=20, ax=None,
                                  title=None, axis_labels=True, legend_position='right', figsize=None,
                                  show=True, save=None, dpi=300):
    """Horizontal bars of the top ``top_n`` interacting pairs by maximum mean.

    Port of py_scripts ``plot_cpdb_interactions`` for the long table from
    ``tidy_cellphonedb_interactions``. Each interacting pair is ranked by its
    maximum significant mean across cell-type pairs (pandas ``nlargest``);
    the largest is drawn on top. Displays by default. The bar length is a descriptive mean
    expression, not a test statistic.

    Parameters
    ----------
    interactions : required
        Long table from ``tidy_cellphonedb_interactions``, with ``interacting_pair``, ``cell_pair``
        and ``means`` columns. It must contain at least one numeric mean.
    top_n : default 20
        Positive integer number of interacting pairs to show.
    ax : default None
        Optional ``matplotlib.axes.Axes`` to draw on. A ggplot cannot draw into existing Axes, so
        the same bars are then drawn with Matplotlib and this ``Axes`` is returned.
    title : default None
        String heading. None preserves the default.
    axis_labels : default True
        Set False to hide axis labels, tick marks and tick text.
    legend_position : default 'right'
        One of right, left, top, bottom or none. This bar chart has no legend.
    figsize : default None
        Positive finite (width, height) tuple in inches. None uses 9 x max(3, 0.35 x number of
        pairs shown), or keeps the size of the supplied ``ax``.
    show : default True
        Display once after optional export.
    save : default None
        Matplotlib image path (PNG, PDF, SVG). None skips export.
    dpi : default 300
        Positive finite export resolution in dots per inch.

    Returns
    -------
    plotnine ``ggplot`` that accepts ``+ theme(...)``; the supplied ``Axes`` when ``ax`` is given.

    Examples
    --------
    >>> from sctidy.communication.cellphonedb import plot_cellphonedb_interactions
    >>> plot = plot_cellphonedb_interactions(interactions, top_n=20)
    >>> result = plot_cellphonedb_interactions(interactions, show=False, save='plot_cellphonedb_interactions.png')
    """
    if not isinstance(interactions, pd.DataFrame):
        raise TypeError('interactions must be a pandas DataFrame')
    if isinstance(top_n, (bool, np.bool_)) or not isinstance(top_n, Integral) or top_n < 1:
        raise ValueError('top_n must be a positive integer')
    required = {'interacting_pair', 'cell_pair', 'means'}
    if not required.issubset(interactions.columns):
        raise ValueError("interactions must be the long table with 'interacting_pair', "
                         "'cell_pair' and 'means' columns")
    if ax is not None:
        from matplotlib.axes import Axes
        if not isinstance(ax, Axes):
            raise TypeError('ax must be a matplotlib.axes.Axes')
    data = interactions.dropna(subset=['means']).copy()
    data['means'] = pd.to_numeric(data['means'], errors='coerce')
    data = data.dropna(subset=['means'])
    if data.empty:
        raise ValueError('no significant interactions are available to plot')
    grouped = data.groupby('interacting_pair', sort=False)['means'].max().nlargest(int(top_n))
    # Smallest first: both backends place the first category at the bottom.
    pairs, means = grouped.index.astype(str)[::-1], grouped.to_numpy()[::-1]
    value_name = 'Maximum significant mean across cell-type pairs'
    pair_name = 'Ligand-receptor pair'
    heading = 'Top significant CellPhoneDB interactions'
    options = (title, axis_labels, legend_position, figsize, show, save, dpi)
    from sctidy.plotting._plot_common import _plot_output
    # Entering _plot_output validates the options, so errors are the same with and without ax.
    with _plot_output(*options) as finish:
        if ax is not None:
            ax.barh(pairs, means)
            ax.set(xlabel=value_name, ylabel=pair_name, title=heading)
            ax.figure.tight_layout()
            return finish(ax)

    from plotnine import aes, geom_tile, ggplot, labs, theme
    from sctidy.plotting._plotnine_compat import _plot_output_options, theme_sctidy
    finish = _plot_output_options(*options, add_title=True, create_parents=True)
    frame = pd.DataFrame({'pair': pd.Categorical(pairs, categories=pairs.unique()), 'means': means})
    frame['middle'] = frame['means'] / 2
    # Tiles from 0 to the mean instead of coord_flip, which swaps the axis titles of the same
    # ggplot on every draw (plotnine 0.15.1).
    plot = (ggplot(frame, aes('middle', 'pair', width='means'))
            + geom_tile(height=0.8, fill='#1f77b4')
            + labs(x=value_name, y=pair_name, title=heading)
            + theme_sctidy()
            + theme(figure_size=(9, max(3, 0.35 * len(grouped)))))
    return finish(plot)
