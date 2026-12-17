"""Synthetic contract tests for run_singler (no R)."""
import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from sctidy.annotation import singler as sc_singler
from sctidy.annotation.singler import run_singler
from sctidy.core.tidy_object import sctidy_object


def _pair(seed=5, n_genes=80, sizes=(12, 10, 9, 8, 6), n_query=30):
    rng = np.random.default_rng(seed)
    names = [f'type{i}' for i in range(len(sizes))]
    code = np.repeat(np.arange(len(sizes)), sizes)
    profile = rng.gamma(0.7, 1.0, (len(sizes), n_genes))
    genes = [f'g{i}' for i in range(n_genes)]
    rx = np.log1p(rng.poisson(profile[code] * 4)) + rng.normal(0, .03, (len(code), n_genes))
    qcode = rng.integers(0, len(sizes), n_query)
    qx = np.log1p(rng.poisson(profile[qcode] * 4)) + rng.normal(0, .03, (n_query, n_genes))
    ref = ad.AnnData(rx.copy(), obs=pd.DataFrame({'cell_type': np.array(names)[code]},
                                                 index=[f'r{i}' for i in range(len(code))]),
                     var=pd.DataFrame(index=genes))
    ref.layers['logcounts'] = rx
    query = ad.AnnData(qx.copy(), obs=pd.DataFrame({'cluster': [f'c{i % 4}' for i in range(n_query)]},
                                                   index=[f'q{i}' for i in range(n_query)]),
                       var=pd.DataFrame(index=genes))
    query.layers['logcounts'] = qx
    return query, ref, np.array(names)[qcode]


def _run(query, ref, **kw):
    return run_singler(query, ref, label_column='cell_type', source='layer:logcounts',
                       reference_source='layer:logcounts', **kw)


def test_copy_outputs_record_and_inputs_untouched():
    query, ref, truth = _pair()
    qb, rb = query.copy(), ref.copy()
    out = _run(query, ref)
    assert isinstance(out, sctidy_object) and out.adata is not query
    for c in ('singler_labels', 'singler_pruned_labels', 'singler_delta_next'):
        assert c in out.obs and c not in query.obs
    assert list(out.obs['singler_labels'].cat.categories) == sorted(set(ref.obs.cell_type))
    assert (out.obs['singler_labels'].astype(str).to_numpy() == truth).mean() > .9
    scores = out.obsm['singler_scores']
    assert isinstance(scores, pd.DataFrame) and list(scores.columns) == sorted(set(ref.obs.cell_type))
    assert scores.shape == (query.n_obs, 5) and np.all(np.abs(scores.to_numpy()) <= 1)
    rec = out.uns['sctidy']['annotation']['run_singler']['singler']
    assert rec['method'] == 'singler_2.16.0_classic_v1' and rec['singler_version'] == '2.16.0'
    assert rec['de_n'] == 'default' and rec['de_n_used'] == 195 and rec['markers_stored']
    assert rec['n_markers'].shape == (5, 5) and np.all(np.diag(rec['n_markers']) == 0)
    assert len(rec['markers']) == rec['n_markers'].sum()
    assert set(rec['marker_genes']) == set(rec['markers'].gene)
    for a, b in ((query, qb), (ref, rb)):
        np.testing.assert_array_equal(a.X, b.X)
        np.testing.assert_array_equal(a.layers['logcounts'], b.layers['logcounts'])
        pd.testing.assert_frame_equal(a.obs, b.obs)
        assert list(a.obsm) == list(b.obsm) and 'sctidy' not in a.uns


def test_return_types_and_predictions_table():
    query, ref, _ = _pair()
    table = _run(query, ref, return_type='predictions')
    assert isinstance(table, pd.DataFrame) and list(table.index) == list(query.obs_names)
    assert list(table.columns[:3]) == ['labels', 'pruned_labels', 'delta_next']
    assert [c for c in table if c.startswith('scores.')] == [f'scores.type{i}' for i in range(5)]
    assert 'singler_labels' not in query.obs
    both = _run(query, ref, return_type='both')
    assert set(both) == {'query', 'predictions'}
    pd.testing.assert_frame_equal(both['predictions'], table)
    np.testing.assert_array_equal(both['query'].obsm['singler_scores'].to_numpy(),
                                  table[[f'scores.type{i}' for i in range(5)]].to_numpy())


def test_inplace_overwrite_key_and_wrapper():
    query, ref, _ = _pair()
    assert _run(query, ref, inplace=True).adata is query and 'singler_labels' in query.obs
    with pytest.raises(ValueError, match='overwrite=True'):
        _run(query, ref, inplace=True)
    _run(query, ref, inplace=True, overwrite=True, prune=False)
    assert 'singler_pruned_labels' not in query.obs           # stale owned column removed
    other = _run(query, ref, key_added='second', de_n=5)
    records = other.uns['sctidy']['annotation']['run_singler']
    assert set(records) == {'singler', 'second'} and records['second']['de_n_used'] == 5
    with pytest.raises(ValueError, match='inplace requires'):
        _run(query, ref, inplace=True, return_type='predictions')
    obj = sctidy_object(_pair()[0])
    wrapped = _run(obj, ref)
    assert isinstance(wrapped, sctidy_object) and wrapped is not obj and 'singler_labels' not in obj.adata.obs
    same = _run(obj, ref, inplace=True)
    assert same is obj and 'singler_labels' in obj.adata.obs


def test_h5ad_round_trip(tmp_path):
    query, ref, _ = _pair()
    out = _run(query, ref, groupby='cluster', de_n=0)
    out2 = _run(out, ref, key_added='cells', overwrite=False)
    path = tmp_path / 'singler.h5ad'
    out2.write_h5ad(path)
    back = ad.read_h5ad(path)
    for key in ('singler', 'cells'):
        for c in (f'{key}_labels', f'{key}_pruned_labels'):
            assert back.obs[c].astype(object).equals(out2.obs[c].astype(object))
        np.testing.assert_array_equal(back.obs[f'{key}_delta_next'], out2.obs[f'{key}_delta_next'])
        pd.testing.assert_frame_equal(back.obsm[f'{key}_scores'], out2.obsm[f'{key}_scores'],
                                      check_index_type=False)
    rec = back.uns['sctidy']['annotation']['run_singler']
    assert list(rec['singler']['group_order']) == ['c0', 'c1', 'c2', 'c3'] and len(rec['singler']['markers']) == 0
    pd.testing.assert_frame_equal(rec['cells']['markers'].reset_index(drop=True),
                                  out2.uns['sctidy']['annotation']['run_singler']['cells']['markers'],
                                  check_dtype=False)


def test_cluster_mode_assigns_group_results():
    query, ref, _ = _pair()
    both = _run(query, ref, groupby='cluster', return_type='both')
    table, q = both['predictions'], both['query']
    assert list(table.index) == ['c0', 'c1', 'c2', 'c3']
    np.testing.assert_array_equal(q.obs['singler_labels'].astype(str),
                                  table.loc[query.obs.cluster, 'labels'].astype(str))
    np.testing.assert_array_equal(q.obsm['singler_scores'].to_numpy(),
                                  table.loc[query.obs.cluster, [f'scores.type{i}' for i in range(5)]].to_numpy())
    query.obs['cluster'] = pd.Categorical(query.obs.cluster, categories=['c3', 'zz', 'c1', 'c0', 'c2'])
    table = _run(query, ref, groupby='cluster', return_type='predictions')
    assert list(table.index) == ['c3', 'c1', 'c0', 'c2']         # factor order, unused level dropped


def test_sparse_input_integer_labels_missing_labels_and_determinism():
    query, ref, _ = _pair()
    dense = _run(query, ref, return_type='predictions')
    query.layers['logcounts'] = sparse.csr_matrix(query.layers['logcounts'])
    ref.layers['logcounts'] = sparse.csc_matrix(ref.layers['logcounts'])
    pd.testing.assert_frame_equal(_run(query, ref, return_type='predictions'), dense)
    ref.obs['cell_type'] = ref.obs.cell_type.str[4:].astype(int)
    ints = _run(query, ref, return_type='predictions')
    assert list(ints['labels'].cat.categories) == ['0', '1', '2', '3', '4']
    np.testing.assert_array_equal(ints.iloc[:, 3:].to_numpy(), dense.iloc[:, 3:].to_numpy())
    ref.obs['cell_type'] = ref.obs.cell_type.astype(object)
    ref.obs.iloc[[0, 1], 0] = None
    dropped = _run(query, ref)
    assert dropped.uns['sctidy']['annotation']['run_singler']['singler']['n_reference_cells_missing_label'] == 2


def test_fine_tune_prune_and_quantile_options_change_results_as_documented():
    query, ref, _ = _pair()
    base = _run(query, ref, return_type='predictions')
    plain = _run(query, ref, return_type='predictions', fine_tune=False)
    score_cols = [c for c in base if c.startswith('scores.')]
    # Stored scores are the initial (non-fine-tuned) scores.
    pd.testing.assert_frame_equal(base[score_cols], plain[score_cols])
    low = _run(query, ref, return_type='predictions', quantile=.5)
    assert not np.array_equal(low[score_cols].to_numpy(), base[score_cols].to_numpy())
    assert 'pruned_labels' not in _run(query, ref, return_type='predictions', prune=False)


def test_single_label_reference():
    query, ref, _ = _pair()
    ref.obs['cell_type'] = 'only'
    table = _run(query, ref, return_type='predictions')
    assert (table['labels'] == 'only').all() and (table['pruned_labels'] == 'only').all()
    assert table['delta_next'].isna().all() and (table['scores.only'] == 1).all()


def test_marker_table_cap(monkeypatch):
    query, ref, _ = _pair()
    monkeypatch.setattr(sc_singler, '_MAX_MARKER_ROWS', 10)
    rec = _run(query, ref).uns['sctidy']['annotation']['run_singler']['singler']
    assert rec['markers_stored'] is False and 'markers' not in rec and rec['n_markers'].sum() > 10


def test_wilcox_record_and_chunk_invariance():
    query, ref, _ = _pair()
    whole = _run(query, ref, de_method='wilcox', return_type='both')
    rec = whole['query'].uns['sctidy']['annotation']['run_singler']['singler']
    assert rec['de_method'] == 'wilcox' and rec['de_n'] == 'default' and rec['de_n_used'] == 10
    assert rec['method'].endswith('_wilcox_v1')
    assert 0 < rec['n_markers'].max() <= 10 and (np.diag(rec['n_markers']) == 0).all()
    # Marker genes are chosen gene chunk by gene chunk under a small byte budget.
    chunked = _run(query, ref, de_method='wilcox', return_type='both', max_dense_bytes=120000)
    rec2 = chunked['query'].uns['sctidy']['annotation']['run_singler']['singler']
    pd.testing.assert_frame_equal(rec['markers'], rec2['markers'])
    pd.testing.assert_frame_equal(whole['predictions'], chunked['predictions'])
    assert _run(query, ref, de_method='wilcox', de_n=0, return_type='predictions')['labels'].notna().all()


def test_active_identity_guard():
    query, ref, _ = _pair()
    query.uns['sctidy'] = {'defaults': {'idents': 'singler_labels'}}
    with pytest.raises(ValueError, match='active identities'):
        _run(query, ref)


@pytest.mark.parametrize('kwargs, error, match', [
    (dict(de_method='t'), NotImplementedError, 'scoreMarkers'),
    (dict(de_method='other'), ValueError, 'classic'),
    (dict(aggr_ref=True), NotImplementedError, 'aggr_ref'),
    (dict(features=['g1']), NotImplementedError, 'restrict'),
    (dict(quantile=1.5), ValueError, 'quantile'),
    (dict(quantile=True), ValueError, 'quantile'),
    (dict(tune_threshold=float('nan')), ValueError, 'tune_threshold'),
    (dict(de_n=-1), ValueError, 'de_n'),
    (dict(de_n=2.0), ValueError, 'de_n'),
    (dict(return_type='cells'), ValueError, 'return_type'),
    (dict(key_added='a b'), ValueError, 'key_added'),
    (dict(fine_tune=1), ValueError, 'fine_tune'),
    (dict(groupby='missing'), ValueError, 'groupby'),
    (dict(max_dense_bytes=100), ValueError, 'max_dense_bytes exceeded'),
])
def test_errors(kwargs, error, match):
    query, ref, _ = _pair()
    with pytest.raises(error, match=match):
        _run(query, ref, **kwargs)


def test_input_errors():
    query, ref, _ = _pair()
    with pytest.raises(ValueError, match='label_column'):
        run_singler(query, ref, label_column='nope', source='X', reference_source='X')
    with pytest.raises(ValueError, match='source'):
        run_singler(query, ref, label_column='cell_type', source='layer:none', reference_source='X')
    other = ref.copy()
    other.var_names = [f'x{i}' for i in range(ref.n_vars)]
    with pytest.raises(ValueError, match="no common genes between 'test' and 'ref'"):
        _run(query, other)
    bad = query.copy()
    bad.layers['logcounts'][0, :] = np.inf
    with pytest.raises(ValueError, match='nonfinite'):
        _run(bad, ref)
    query.obs['cluster'] = query.obs.cluster.astype(object)
    query.obs.iloc[0, 0] = None
    with pytest.raises(ValueError, match='missing'):
        _run(query, ref, groupby='cluster')
    ref.obs['cell_type'] = [True] * ref.n_obs
    with pytest.raises(ValueError, match='labels'):
        _run(_pair()[0], ref)
