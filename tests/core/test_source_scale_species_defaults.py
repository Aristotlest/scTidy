"""Remaining source defaults, expression_scale inference and table species (2026-12-17).

Synthetic data only. ``source=None`` resolves through the source registry for NicheNet,
reference mapping, sample density, trajectory input and ambient functions; reference mapping
reads ``expression_scale`` from the registered kind; anchor transfer derives it from
``normalization_method``; marker and DE tables carry the object's species in
``attrs['species']``, which ORA reads.
"""
import inspect
import warnings
from collections.abc import Mapping

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from sctidy.annotation.anchor_transfer import find_transfer_anchors, run_seurat_label_transfer
from sctidy.annotation.label_prediction import fit_reference_mapping, map_query_labels
from sctidy.annotation.markers import find_all_markers, score_markers
from sctidy.communication.nichenet import get_expressed_genes
from sctidy.core._species import table_species, tag_table_species
from sctidy.core.tidy_object import sctidy_object
from sctidy.stats.differential_expression import run_pseudobulk_de
from sctidy.stats.overrepresentation import run_overrepresentation_analysis
from sctidy.stats.sample_analysis import aggregate_pseudobulk
from sctidy.stats.sample_density import quick_cor_test
from sctidy.trajectory.inputs import build_trajectory_input

GENES = ['TP53', 'EGFR', 'A1BG', 'A2M', 'NAT1', 'NAT2', 'SERPINA3', 'AADAC']
REGISTRY = {'X': {'kind': 'counts'}, 'layer:counts': {'kind': 'counts'},
            'layer:lognorm': {'kind': 'log1p_normalized'}}


def _quiet(function, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return function(*args, **kwargs)


def _cells(n=60, seed=3, registry=True, species='human'):
    """Counts with two cell types (the first two genes up in 'A'), counts and log1p layers."""
    rng = np.random.default_rng(seed)
    cell_type = np.array(['A', 'B'] * (n // 2))
    lam = np.ones((n, len(GENES))) * 2.0
    lam[cell_type == 'A', :2] = 8.0
    sample = np.repeat(np.arange(6), n // 6)
    lam *= rng.gamma(4.0, 0.25, (6, len(GENES)))[sample]     # between-sample overdispersion for DESeq2
    counts = rng.poisson(lam).astype(float)
    obs = pd.DataFrame({'cell_type': pd.Categorical(cell_type),
                        'sample_id': np.array([f's{i}' for i in range(1, 7)])[sample],
                        'response': rng.normal(size=n)},
                       index=[f'c{i}' for i in range(n)])
    a = ad.AnnData(sparse.csr_matrix(counts), obs=obs, var=pd.DataFrame(index=GENES))
    a.layers['counts'] = a.X.copy()
    a.layers['lognorm'] = sparse.csr_matrix(np.log1p(counts / counts.sum(1, keepdims=True) * 1e4))
    root = {}
    if registry:
        root['sources'] = {k: dict(v) for k, v in REGISTRY.items()}
    if species is not None:
        root['species'] = species
    a.uns['sctidy'] = root
    return a


def _equal(x, y):
    """Recursive equality for dicts, tables and arrays returned by the functions under test."""
    if isinstance(x, Mapping):
        assert x.keys() == y.keys()
        for key in x:
            _equal(x[key], y[key])
    elif isinstance(x, pd.DataFrame):
        pd.testing.assert_frame_equal(x, y)
    elif isinstance(x, pd.Series):
        pd.testing.assert_series_equal(x, y)
    elif isinstance(x, pd.Index):
        pd.testing.assert_index_equal(x, y)
    elif sparse.issparse(x):
        np.testing.assert_array_equal(x.toarray(), y.toarray())
    elif isinstance(x, (np.ndarray, list, tuple)) and not (isinstance(x, (list, tuple))
                                                         and any(isinstance(v, (dict, pd.DataFrame)) for v in x)):
        np.testing.assert_array_equal(np.asarray(x, dtype=object), np.asarray(y, dtype=object))
    elif isinstance(x, (list, tuple)):
        assert len(x) == len(y)
        for u, v in zip(x, y):
            _equal(u, v)
    else:
        assert x == y


def _bare(a):
    """Same object without a source registry."""
    b = a.copy()
    b.uns['sctidy'] = {k: v for k, v in b.uns['sctidy'].items() if k != 'sources'}
    return b


# ---------------------------------------------------------------- source=None, log1p group

def test_log1p_group_default_equals_explicit():
    a = _cells()
    assert (get_expressed_genes(a, groupby='cell_type', cell_type='A')
            == get_expressed_genes(a, source='layer:lognorm', groupby='cell_type', cell_type='A'))
    got = _quiet(quick_cor_test, a, response='response', min_cells=10, top_prop=0.5)
    want = _quiet(quick_cor_test, a, source='layer:lognorm', response='response', min_cells=10,
                  top_prop=0.5)
    _equal(got, want)


def test_log1p_group_without_registered_source_raises():
    with pytest.raises(ValueError, match="kind='log1p_normalized'"):
        get_expressed_genes(_bare(_cells()), groupby='cell_type', cell_type='A')


def test_sctidy_object_method_resolves_the_same_source():
    obj = sctidy_object(_cells())
    assert (get_expressed_genes(obj, groupby='cell_type', cell_type='B')
            == get_expressed_genes(obj.adata, source='layer:lognorm', groupby='cell_type', cell_type='B'))


# ---------------------------------------------------------------- source=None, counts group

def test_counts_group_default_equals_explicit():
    a = _cells()
    got = build_trajectory_input(a, groupby='cell_type', min_cells_expressed=1, min_mean_counts=0)
    want = build_trajectory_input(a, source='layer:counts', groupby='cell_type', min_cells_expressed=1,
                                  min_mean_counts=0)
    got, want = getattr(got, 'adata', got), getattr(want, 'adata', want)
    assert got.var_names.tolist() == want.var_names.tolist()
    pd.testing.assert_frame_equal(got.obs, want.obs)
    np.testing.assert_array_equal(sparse.csr_matrix(got.X).toarray(), sparse.csr_matrix(want.X).toarray())


def test_counts_group_without_registered_source_raises():
    with pytest.raises(ValueError, match="kind='counts'"):
        build_trajectory_input(_bare(_cells()), groupby='cell_type')


# ---------------------------------------------------------------- expression_scale

def _fit(a, **kw):
    return fit_reference_mapping(a, label_column='cell_type', genes=GENES, n_components=2, **kw)


def test_mapping_scale_is_read_from_the_registry():
    a = _cells()
    default = _fit(a)
    explicit = _fit(a, source='layer:lognorm', expression_scale='log_normalized')
    _equal(default, explicit)
    got = map_query_labels(a, reference_model=default, k=3)
    want = map_query_labels(a, reference_model=explicit, source='layer:lognorm',
                            expression_scale='log_normalized', k=3)
    _equal(got, want)


def test_mapping_scale_errors():
    a = _cells()
    with pytest.raises(ValueError, match='registered as raw counts'):
        _fit(a, source='layer:counts')
    b = a.copy()
    b.layers['other'] = b.layers['lognorm'].copy()
    with pytest.raises(ValueError, match="'layer:other' is not registered; pass expression_scale='log_normalized'"):
        _fit(b, source='layer:other')
    # An explicit scale needs no registry entry and is checked as before.
    _fit(b, source='layer:other', expression_scale='log_normalized')
    with pytest.raises(ValueError, match='log_normalized'):
        _fit(a, expression_scale='counts')
    with pytest.raises(ValueError, match="kind='log1p_normalized'"):
        _fit(_bare(a))


def test_anchor_transfer_has_no_expression_scale():
    for function in (find_transfer_anchors, run_seurat_label_transfer, sctidy_object.find_transfer_anchors):
        assert 'expression_scale' not in inspect.signature(function).parameters
    a = _cells()
    with pytest.raises(TypeError, match='expression_scale'):
        find_transfer_anchors(a, a, query_source='layer:lognorm', reference_source='layer:lognorm',
                              expression_scale='LogNormalize')


# ---------------------------------------------------------------- species on tables

def _markers(a):
    return _quiet(find_all_markers, a, source='layer:lognorm', groupby='cell_type')


def test_marker_and_de_tables_record_the_species():
    a = _cells(species='mouse')
    assert _markers(a).attrs['species'] == 'mouse'
    scores = score_markers(a, source='layer:lognorm', groupby='cell_type')
    assert {t.attrs['species'] for t in scores.values()} == {'mouse'}
    pb = aggregate_pseudobulk(a, sample_column='sample_id', groupby='cell_type')
    assert pb.uns['sctidy']['species'] == 'mouse'
    pb.obs['condition'] = np.where(pb.obs['sample_id'].astype(str).str[1:].astype(int) >= 4,
                                   'treated', 'control')
    pb.obs['donor'] = pb.obs['sample_id'].astype(str)
    de = _quiet(run_pseudobulk_de, pb, group='A', condition='condition', biological_unit='donor',
                reference='control', contrast='treated')
    assert de.attrs['species'] == 'mouse'


def test_tables_without_recorded_species_have_no_tag():
    a = _cells(species=None)
    assert 'species' not in _markers(a).attrs
    pb = aggregate_pseudobulk(a, sample_column='sample_id', groupby='cell_type')
    assert 'species' not in pb.uns['sctidy']


def test_species_attrs_survive_table_operations():
    table = _markers(_cells())
    assert table.attrs['species'] == 'human'
    for derived in (table.copy(), table.copy(deep=True), table[['gene_id', 'cluster']],
                    table.iloc[:3], table[table['cluster'] == table['cluster'].iloc[0]],
                    table.sort_values('p_value'), table.reset_index(drop=True), table.head(2)):
        assert derived.attrs.get('species') == 'human'


def test_table_species_resolution():
    table = pd.DataFrame({'gene_id': ['TP53']})
    assert table_species(None, table, caller='f') is None
    with pytest.raises(ValueError, match='species is unknown'):
        table_species(None, table, caller='f', required=True)
    table.attrs['species'] = 'mouse'
    assert table_species(None, table, caller='f') == 'mouse'
    assert table_species('mouse', table, caller='f') == 'mouse'
    with pytest.raises(ValueError, match='mouse'):
        table_species('human', table, caller='f')
    untagged = tag_table_species(pd.DataFrame(), _cells(species=None))
    assert 'species' not in untagged.attrs


@pytest.fixture
def kegg(monkeypatch):
    """Offline KEGG responses (same shape as tests/stats/test_overrepresentation_clusterprofiler.py)."""
    links = [('hsa00001', ['7157', '1956']), ('hsa00002', ['7157', '1', '2']),
             ('hsa00003', ['3', '4', '5', '6', '7', '8'])]
    responses = {
        'link/hsa/pathway': ''.join(f'path:{term}\thsa:{g}\n' for term, genes in links for g in genes),
        'list/pathway/hsa': ''.join(f'{term}\t{term} - Homo sapiens (human)\n' for term, _ in links),
        'conv/ncbi-geneid/hsa': ''.join(f'hsa:{g}\tncbi-geneid:{g}\n'
                                        for g in ['7157', '1956', '1', '2', '3', '4', '5', '6', '7', '8']),
        'get/br:br08901': '+C\tMap number\n!\nASynthetic A\nB  Synthetic B\nC    00001  Term one\n!\n',
    }
    from sctidy.stats import _ora_data
    _ora_data._kegg_data.cache_clear()
    _ora_data._kegg_categories.cache_clear()
    monkeypatch.setattr(_ora_data, '_fetch', lambda url: responses[url.removeprefix('https://rest.kegg.jp/')])
    yield
    _ora_data._kegg_data.cache_clear()
    _ora_data._kegg_categories.cache_clear()


def _ora(table, **kw):
    return run_overrepresentation_analysis(table, min_gene_set_size=1, log2_fc_cutoff=0,
                                           adjusted_p_value_cutoff=1, p_value_cutoff=1,
                                           q_value_cutoff=1, **kw)


def test_ora_reads_species_from_marker_table(kegg):
    markers = _markers(_cells())
    # The usual filtering before ORA keeps the tag.
    subset = markers[markers['avg_log2_fc'] > -np.inf][['cluster', 'gene_id', 'adjusted_p_value',
                                                         'avg_log2_fc']].copy()
    assert subset.attrs['species'] == 'human'
    got = _ora(subset)
    want = _ora(subset, species='human')
    pd.testing.assert_frame_equal(got, want)
    assert got.attrs['species'] == 'human'
    with pytest.raises(ValueError, match='mouse'):
        _ora(subset, species='mouse')
    untagged = subset.copy()
    untagged.attrs = {}
    with pytest.raises(ValueError, match='species is unknown'):
        _ora(untagged)
