"""Tests for cross-dataset author-label harmonization."""
import inspect

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import sctidy
from sctidy.annotation.label_harmonization import (
    _cluster_by_complete_linkage, harmonize_author_labels)
from sctidy.annotation.metaneighbor import run_metaneighbor
from sctidy.core.tidy_dict import sctidy_dict
from sctidy.core.tidy_object import sctidy_object

N_GENES = 200
STATES = {'S1': np.arange(0, 40), 'S2': np.arange(40, 80), 'S3': np.arange(80, 120)}


def _adata(rows, seed=0, parent=False):
    """rows: (dataset, label, state, n_cells[, parent])."""
    rng = np.random.default_rng(seed)
    obs, blocks = [], []
    for row in rows:
        dataset, label, state, n_cells = row[:4]
        par = row[4] if len(row) > 4 and parent else None
        for _ in range(n_cells):
            v = rng.poisson(0.1, N_GENES).astype(float)
            if state in STATES:
                v[STATES[state]] += rng.poisson(9, len(STATES[state]))
            obs.append({'dataset': dataset, 'author_label': label, 'parent': par})
            blocks.append(v)
    a = ad.AnnData(X=sparse.csr_matrix(np.vstack(blocks)),
                   obs=pd.DataFrame(obs),
                   var=pd.DataFrame(index=[f'g{i}' for i in range(N_GENES)]))
    a.layers['counts'] = a.X.copy()
    a.uns['sctidy'] = {'sources': {'layer:counts': {'kind': 'counts'}}}
    return a


def _two_states(n=30):
    return _adata([('D1', 'S1', 'S1', n), ('D1', 'S2', 'S2', n),
                   ('D2', 'S1', 'S1', n), ('D2', 'S2', 'S2', n)])


def test_signature_and_exports():
    sig = inspect.signature(harmonize_author_labels)
    assert [(p.name, p.default) for p in sig.parameters.values()] == [
        ('data', inspect.Parameter.empty), ('dataset_column', 'dataset'),
        ('label_column', 'author_label'), ('parent_column', None), ('source', None),
        ('min_cells', 20), ('max_cells_per_label', 500), ('random_seed', 0),
        ('features', None), ('min_auroc', 0.8), ('min_purity', 0.8),
        ('max_dense_bytes', 4294967296)]
    assert all(p.kind is p.KEYWORD_ONLY for p in list(sig.parameters.values())[1:])
    assert 'harmonize_author_labels' in sctidy.__all__
    assert sctidy.harmonize_author_labels is harmonize_author_labels
    assert callable(getattr(sctidy_object, 'harmonize_author_labels'))


def test_result_keys_order_and_types():
    a = _two_states()
    before = (a.X.copy(), a.layers['counts'].copy(), a.obs.copy())
    out = harmonize_author_labels(a, min_cells=5)
    assert list(out.keys()) == ['mapping', 'clusters', 'matches', 'auroc', 'state_map',
                                'parameters']
    for key in ('mapping', 'clusters', 'matches', 'auroc'):
        assert isinstance(out[key], pd.DataFrame)
    assert isinstance(out['state_map'], dict)
    assert isinstance(out['parameters'], dict)
    assert (a.X != before[0]).nnz == 0
    assert (a.layers['counts'] != before[1]).nnz == 0
    pd.testing.assert_frame_equal(a.obs, before[2])
    assert list(out['mapping'].columns) == [
        'dataset', 'author_label', 'n_cells', 'parent', 'parent_fraction', 'status',
        'unified_label']
    assert list(out['matches'].columns) == [
        'parent', 'dataset_a', 'label_a', 'dataset_b', 'label_b', 'auroc_a_to_b',
        'auroc_b_to_a', 'score', 'n_directions', 'same_cluster']
    assert list(out['clusters'].columns) == [
        'unified_label', 'n_datasets', 'n_labels', 'n_cells', 'datasets', 'labels']
    assert list(out['parameters']) == [
        'dataset_column', 'label_column', 'parent_column', 'source', 'min_cells',
        'max_cells_per_label', 'random_seed', 'features', 'min_auroc', 'min_purity',
        'max_dense_bytes', 'n_cells_total', 'n_cells_missing_label', 'n_cells_used',
        'n_labels', 'n_labels_compared', 'n_pairs', 'n_clusters', 'selected_features']
    assert out['mapping']['n_cells'].dtype == np.int64
    assert out['mapping']['parent_fraction'].dtype == np.float64
    assert out['matches']['auroc_a_to_b'].dtype == np.float64
    assert out['matches']['score'].dtype == np.float64
    assert out['matches']['n_directions'].dtype == np.int64
    assert out['matches']['same_cluster'].dtype == bool
    assert out['clusters']['n_cells'].dtype == np.int64
    assert out['auroc'].index.name == 'test_group'
    assert out['auroc'].columns.name == 'train_group'
    assert out['parameters']['n_cells_total'] == 120
    assert out['parameters']['n_labels'] == 4
    assert out['parameters']['n_labels_compared'] == 4
    assert out['parameters']['n_pairs'] == 4
    assert out['parameters']['n_clusters'] == 2
    assert set(out['parameters']['selected_features']) == {'all'}


def test_missing_labels_dropped():
    a = _adata([('D1', 'S1', 'S1', 25), ('D2', 'S1', 'S1', 25)])
    obs = pd.DataFrame({'dataset': ['D1'] * 5 + list(a.obs['dataset']),
                        'author_label': ['', 'nan', 'None', np.nan, None] +
                        list(a.obs['author_label'])})
    a = ad.AnnData(X=sparse.vstack([sparse.csr_matrix(np.zeros((5, N_GENES))), a.X]),
                   obs=obs, var=a.var)
    a.layers['counts'] = a.X.copy()
    a.uns['sctidy'] = {'sources': {'layer:counts': {'kind': 'counts'}}}
    out = harmonize_author_labels(a, min_cells=5)
    assert out['parameters']['n_cells_missing_label'] == 5
    assert 'nan' not in set(out['mapping']['author_label'])
    assert set(zip(out['mapping']['dataset'], out['mapping']['author_label'])) == {
        ('D1', 'S1'), ('D2', 'S1')}
    assert out['mapping']['n_cells'].tolist() == [25, 25]
    # literal 'nan' in a categorical column is missing as well
    base = _adata([('D1', 'S1', 'S1', 25), ('D2', 'S1', 'S1', 25), ('D2', 'S2', 'S2', 25)])
    obs = pd.DataFrame({'dataset': ['D1'] * 10 + list(base.obs['dataset']),
                        'author_label': ['nan'] * 10 + list(base.obs['author_label'])})
    c = ad.AnnData(X=sparse.vstack([sparse.csr_matrix(np.zeros((10, N_GENES))), base.X]),
                   obs=obs, var=base.var)
    c.obs['author_label'] = c.obs['author_label'].astype('category')
    c.layers['counts'] = c.X.copy()
    c.uns['sctidy'] = {'sources': {'layer:counts': {'kind': 'counts'}}}
    out_c = harmonize_author_labels(c, min_cells=5)
    assert out_c['parameters']['n_cells_missing_label'] == 10
    assert list(out_c['mapping']['author_label']) == ['S1', 'S1', 'S2']
    assert list(out_c['mapping']['dataset']) == ['D1', 'D2', 'D2']


def test_insufficient_cells():
    a = _adata([('D1', 'S1', 'S1', 25), ('D1', 'tiny', 'S2', 4),
                ('D2', 'S1', 'S1', 25)])
    out = harmonize_author_labels(a, min_cells=10)
    row = out['mapping'].set_index(['dataset', 'author_label']).loc[('D1', 'tiny')]
    assert row['status'] == 'insufficient_cells'
    assert row['n_cells'] == 4
    assert pd.isna(row['unified_label'])
    assert 'D1|tiny' not in out['auroc'].index
    assert 'D1|tiny' not in out['auroc'].columns
    matches = out['matches']
    assert not ((matches['label_a'] == 'tiny') | (matches['label_b'] == 'tiny')).any()


def test_matched_clusters_and_state_map():
    out = harmonize_author_labels(_two_states(), min_cells=5)
    mapping = out['mapping'].set_index(['dataset', 'author_label'])
    clusters = out['clusters']
    assert clusters['unified_label'].tolist() == ['state_1', 'state_2']
    by_label = {r['unified_label']: set(r['labels'].split(';'))
                for _, r in clusters.iterrows()}
    assert by_label['state_1'] == {'D1|S1', 'D2|S1'}
    assert by_label['state_2'] == {'D1|S2', 'D2|S2'}
    expected = {('D1', 'S1'): 'state_1', ('D2', 'S1'): 'state_1',
                ('D1', 'S2'): 'state_2', ('D2', 'S2'): 'state_2'}
    assert out['state_map'] == expected
    assert (mapping['status'] == 'matched').all()
    for key, state in expected.items():
        assert mapping.loc[key, 'unified_label'] == state
    matches = out['matches']
    assert len(matches) == 4
    for _, row in matches.iterrows():
        same = row['label_a'] == row['label_b']
        assert row['same_cluster'] == same
        values = [v for v in (row['auroc_a_to_b'], row['auroc_b_to_a']) if np.isfinite(v)]
        assert row['score'] == min(values)
    assert (matches.loc[matches['label_a'] == matches['label_b'], 'score'] > 0.9).all()


def _labels_obs(a):
    out = []
    for v in a.obs['author_label']:
        if pd.isna(v):
            out.append(None)
        else:
            t = str(v).strip()
            out.append(None if t in {'', 'nan', 'None'} else t)
    return out


def _direct_metaneighbor(a, labels, cap=500, seed=0, features=None):
    rng = np.random.default_rng(seed)
    labels_obs = _labels_obs(a)
    datasets = [str(v).strip() for v in a.obs['dataset']]
    chunks, studies, names_obs = [], [], []
    for dataset, label in sorted(labels):
        idx = np.flatnonzero(np.array([d == dataset and l == label
                                       for d, l in zip(datasets, labels_obs)]))
        if len(idx) > cap:
            idx = np.sort(rng.choice(idx, size=cap, replace=False))
        chunks.append(idx)
        studies.extend([dataset] * len(idx))
        names_obs.extend([label] * len(idx))
    sub = a[np.concatenate(chunks)].copy()
    sub.obs['_harmonize_study'] = np.asarray(studies, dtype=object)
    sub.obs['_harmonize_label'] = np.asarray(names_obs, dtype=object)
    return run_metaneighbor(sub, study_column='_harmonize_study',
                            label_column='_harmonize_label', source='layer:counts',
                            features=features, symmetric_output=False, one_vs_best=False)


def test_auroc_matches_direct_run_metaneighbor():
    a = _two_states(n=25)
    out = harmonize_author_labels(a, min_cells=5, features=None)
    direct = _direct_metaneighbor(
        a, [('D1', 'S1'), ('D1', 'S2'), ('D2', 'S1'), ('D2', 'S2')])
    names = ['D1|S1', 'D1|S2', 'D2|S1', 'D2|S2']
    expected = direct['auroc'].astype(float).reindex(index=names, columns=names)
    expected.index = pd.Index(names, name='test_group', dtype=object)
    expected.columns = pd.Index(names, name='train_group', dtype=object)
    pd.testing.assert_frame_equal(out['auroc'], expected)
    assert out['auroc'].index.name == 'test_group'
    assert out['auroc'].columns.name == 'train_group'
    assert out['auroc'].dtypes.eq(np.float64).all()
    for name in names:                      # rows test, columns train; diagonal 1.0
        assert out['auroc'].loc[name, name] == 1.0
        assert out['auroc'].loc['D1|S1', 'D1|S2'] == out['auroc'].loc['D2|S1', 'D2|S2']


def test_single_label_study_has_no_direction():
    a = _adata([('D1', 'S1', 'S1', 25), ('D1', 'S2', 'S2', 25), ('D2', 'S1', 'S1', 25)])
    out = harmonize_author_labels(a, min_cells=5)
    auroc = out['auroc']
    assert auroc.loc['D2|S1'].isna().all()
    assert auroc['D2|S1'].isna().all()
    row = out['matches'].set_index(['dataset_a', 'label_a', 'dataset_b', 'label_b'])
    pair = row.loc[('D1', 'S1', 'D2', 'S1')]
    assert pair['n_directions'] == 0
    assert pd.isna(pair['auroc_a_to_b']) and pd.isna(pair['auroc_b_to_a'])
    assert pd.isna(pair['score']) and not pair['same_cluster']
    mapping = out['mapping'].set_index(['dataset', 'author_label'])
    assert (mapping['status'] == 'single_dataset').all()
    assert mapping['unified_label'].isna().all()
    assert out['state_map'] == {}
    assert out['clusters'].empty
    assert list(out['clusters'].columns) == ['unified_label', 'n_datasets', 'n_labels',
                                             'n_cells', 'datasets', 'labels']
    # The raw train column of a single-label study is a constant 0.5 (chance): votes equal the
    # node degree, so it carries no similarity signal and is masked to NaN.
    direct = _direct_metaneighbor(a, [('D1', 'S1'), ('D1', 'S2'), ('D2', 'S1')])
    assert direct['auroc'].loc['D2|S1'].isna().all()
    assert direct['auroc'].loc[['D1|S1', 'D1|S2'], 'D2|S1'].eq(0.5).all()


def test_clustering_helper_complete_linkage():
    labels = [('A', '1'), ('B', '1'), ('C', '1')]
    scores = {(('A', '1'), ('B', '1')): 0.95, (('B', '1'), ('C', '1')): 0.90,
              (('A', '1'), ('C', '1')): 0.50}
    assert _cluster_by_complete_linkage(labels, scores, 0.8) == \
        [[('A', '1'), ('B', '1')], [('C', '1')]]
    # at most one label per dataset in a cluster; ties break by (-score, a, b)
    labels2 = [('D1', 'A1'), ('D1', 'A2'), ('D2', 'B1')]
    scores2 = {(('D1', 'A1'), ('D2', 'B1')): 0.9, (('D1', 'A2'), ('D2', 'B1')): 0.9}
    result2 = _cluster_by_complete_linkage(labels2, scores2, 0.8)
    assert result2 == [[('D1', 'A1'), ('D2', 'B1')], [('D1', 'A2')]]
    # below threshold or NaN never merges
    scores3 = {(('A', '1'), ('B', '1')): 0.5,
               (('B', '1'), ('C', '1')): np.nan, (('A', '1'), ('C', '1')): 0.79}
    assert _cluster_by_complete_linkage(labels, scores3, 0.8) == \
        [[('A', '1')], [('B', '1')], [('C', '1')]]
    # deterministic tie-break by (-score, a, b): first pair merges, blocks the other
    labels4 = [('D1', 'X'), ('D2', 'Y'), ('D2', 'Z')]
    scores4 = {(('D1', 'X'), ('D2', 'Y')): 0.9, (('D1', 'X'), ('D2', 'Z')): 0.9}
    assert _cluster_by_complete_linkage(labels4, scores4, 0.8) == \
        [[('D1', 'X'), ('D2', 'Y')], [('D2', 'Z')]]
    assert _cluster_by_complete_linkage(labels2, {}, 0.8) == \
        [[('D1', 'A1')], [('D1', 'A2')], [('D2', 'B1')]]
    # complete linkage blocks a merge when one cross-cluster pair is below threshold
    labels5 = [('D1', 'A'), ('D2', 'B'), ('D3', 'C')]
    scores5 = {(('D1', 'A'), ('D2', 'B')): 0.95, (('D1', 'A'), ('D3', 'C')): 0.90,
               (('D2', 'B'), ('D3', 'C')): 0.50}
    assert _cluster_by_complete_linkage(labels5, scores5, 0.8) == \
        [[('D1', 'A'), ('D2', 'B')], [('D3', 'C')]]
    # non-canonical keys and unknown labels are tolerated
    scores6 = {(('B', '1'), ('A', '1')): 0.95, (('A', '1'), ('Z', '9')): 0.99}
    assert _cluster_by_complete_linkage(labels[:2], scores6, 0.8) == \
        [[('A', '1'), ('B', '1')]]


def test_parent_column_purity_gate():
    rows = [
        ('D1', 'A1', 'S1', 25, 'P1'), ('D1', 'A2', 'S2', 25, 'P1'), ('D1', 'B1', 'S3', 25, 'P2'),
        ('D1', 'M1', 'S1', 15, 'P1'), ('D1', 'M1', 'S1', 10, 'P2'),
        ('D2', 'A1', 'S1', 25, 'P1'), ('D2', 'A2', 'S2', 25, 'P1'), ('D2', 'B1', 'S3', 25, 'P2'),
        ('D2', 'N1', 'S3', 25, None),
    ]
    a = _adata(rows, parent=True)
    out = harmonize_author_labels(a, min_cells=5, parent_column='parent')
    mapping = out['mapping'].set_index(['dataset', 'author_label'])
    assert mapping.loc[('D1', 'M1'), 'status'] == 'mixed_parent'
    assert mapping.loc[('D1', 'M1'), 'parent'] == 'P1'
    assert mapping.loc[('D1', 'M1'), 'parent_fraction'] == 0.6
    assert pd.isna(mapping.loc[('D1', 'M1'), 'unified_label'])
    assert mapping.loc[('D2', 'N1'), 'status'] == 'missing_parent'
    assert mapping.loc[('D2', 'N1'), 'parent'] is None
    assert np.isnan(mapping.loc[('D2', 'N1'), 'parent_fraction'])
    assert mapping.loc[('D1', 'A1'), 'parent'] == 'P1'
    assert mapping.loc[('D1', 'A1'), 'parent_fraction'] == 1.0
    assert mapping.loc[('D1', 'B1'), 'status'] == 'single_dataset'
    assert out['state_map'] == {('D1', 'A1'): 'state_1', ('D2', 'A1'): 'state_1',
                                ('D1', 'A2'): 'state_2', ('D2', 'A2'): 'state_2'}
    matches = out['matches']
    assert set(matches['parent']) == {'P1', 'P2'}
    assert not ((matches['label_a'] == 'A1') & (matches['label_b'] == 'B1')).any()
    auroc = out['auroc']
    assert list(auroc.index) == ['D1|A1', 'D1|A2', 'D2|A1', 'D2|A2', 'D1|B1', 'D2|B1']
    assert auroc.loc[['D1|A1', 'D1|A2'], ['D1|B1', 'D2|B1']].isna().all().all()
    assert auroc.loc[['D1|B1', 'D2|B1'], ['D1|A1', 'D2|A1']].isna().all().all()
    assert auroc.loc['D1|A1', 'D2|A1'] == 1.0
    assert set(out['parameters']['selected_features']) == {'P1', 'P2'}
    assert out['parameters']['n_labels_compared'] == 6
    assert out['parameters']['n_cells_used'] == 150
    # a fraction equal to min_purity passes the gate
    out2 = harmonize_author_labels(a, min_cells=5, parent_column='parent', min_purity=0.6)
    mapping2 = out2['mapping'].set_index(['dataset', 'author_label'])
    assert mapping2.loc[('D1', 'M1'), 'status'] != 'mixed_parent'
    assert mapping2.loc[('D1', 'M1'), 'parent'] == 'P1'


def test_max_cells_per_label_cap_and_seed():
    a = _two_states(n=30)
    out1 = harmonize_author_labels(a, min_cells=5, max_cells_per_label=12, random_seed=3)
    out2 = harmonize_author_labels(a, min_cells=5, max_cells_per_label=12, random_seed=3)
    assert out1['mapping']['n_cells'].tolist() == [30, 30, 30, 30]
    assert out1['parameters']['n_cells_used'] == 4 * 12
    pd.testing.assert_frame_equal(out1['auroc'], out2['auroc'])
    pd.testing.assert_frame_equal(out1['matches'], out2['matches'])
    labels = [('D1', 'S1'), ('D1', 'S2'), ('D2', 'S1'), ('D2', 'S2')]
    direct = _direct_metaneighbor(a, labels, cap=12, seed=3)
    names = [f'{d}|{l}' for d, l in labels]
    expected = direct['auroc'].astype(float).reindex(index=names, columns=names)
    np.testing.assert_array_equal(out1['auroc'].to_numpy(), expected.to_numpy())
    # without a cap every cell is used
    out3 = harmonize_author_labels(a, min_cells=5, max_cells_per_label=500)
    assert out3['parameters']['n_cells_used'] == 120


def test_features_passed_through():
    a = _two_states(n=25)
    feats = [f'g{i}' for i in range(80)]
    out = harmonize_author_labels(a, min_cells=5, features=feats)
    assert out['parameters']['features'] == feats
    assert list(out['parameters']['selected_features']['all']) == feats
    assert out['auroc'].loc['D1|S1', 'D2|S1'] > 0.9
    a.var['hvg'] = np.arange(a.n_vars) < 80
    out2 = harmonize_author_labels(a, min_cells=5, features='hvg')
    assert out2['parameters']['features'] == 'hvg'
    assert sorted(out2['parameters']['selected_features']['all']) == sorted(feats)


def test_source_resolution():
    a = _two_states(n=25)
    assert harmonize_author_labels(a, min_cells=5)['parameters']['source'] == 'layer:counts'
    assert harmonize_author_labels(a, min_cells=5, source='layer:counts')[
        'parameters']['source'] == 'layer:counts'
    assert harmonize_author_labels(a, min_cells=5, source='X')['parameters']['source'] == 'X'
    b = a.copy()
    b.uns = {}
    with pytest.raises(ValueError):
        harmonize_author_labels(b, min_cells=5)


def test_validation_errors(tmp_path):
    a = _two_states(n=10)
    with pytest.raises(TypeError, match='data must be AnnData or sctidy_object'):
        harmonize_author_labels(pd.DataFrame({'x': [1]}))
    for kwargs in ({'dataset_column': 'missing'}, {'label_column': 'missing'},
                   {'parent_column': 'missing'},
                   {'dataset_column': 'dataset', 'label_column': 'dataset'},
                   {'dataset_column': 'dataset', 'parent_column': 'dataset'}):
        with pytest.raises(ValueError):
            harmonize_author_labels(a, min_cells=5, **kwargs)
    bad = a.copy()
    bad.obs['dataset'] = bad.obs['dataset'].astype(object)
    bad.obs.iloc[0, bad.obs.columns.get_loc('dataset')] = None
    with pytest.raises(ValueError):
        harmonize_author_labels(bad, min_cells=5)
    pipe = a.copy()
    pipe.obs['dataset'] = pipe.obs['dataset'].astype(object)
    pipe.obs.iloc[0, pipe.obs.columns.get_loc('dataset')] = 'D1|X'
    with pytest.raises(ValueError):
        harmonize_author_labels(pipe, min_cells=5)
    dup = a.copy()
    dup.var_names = ['g0'] * dup.n_vars
    with pytest.raises(ValueError, match='data.var_names must be unique'):
        harmonize_author_labels(dup, min_cells=5)
    for kwargs in ({'min_cells': 0}, {'min_cells': -1}, {'min_cells': True}, {'min_cells': 1.5},
                   {'max_cells_per_label': 0}, {'max_cells_per_label': True},
                   {'random_seed': -1}, {'random_seed': 1.5},
                   {'min_auroc': 1.5}, {'min_auroc': -0.1}, {'min_auroc': float('nan')},
                   {'min_purity': 0}, {'min_purity': 1.5},
                   {'max_dense_bytes': 0}):
        with pytest.raises(ValueError):
            harmonize_author_labels(a, **kwargs)
    none = a.copy()
    none.obs['author_label'] = ['nan'] * none.n_obs
    with pytest.raises(ValueError, match='no cells with a non-missing label'):
        harmonize_author_labels(none, min_cells=5)
    with pytest.raises(ValueError, match='no eligible labels after filtering'):
        harmonize_author_labels(a, min_cells=1000)
    # backed input is rejected
    mem = _two_states(n=25)
    mem.obs = mem.obs[['dataset', 'author_label']].copy()
    path = tmp_path / 'backed.h5ad'
    mem.write_h5ad(path)
    backed = ad.read_h5ad(path, backed='r')
    try:
        with pytest.raises(ValueError, match='backed'):
            harmonize_author_labels(backed, min_cells=5)
    finally:
        backed.file.close()


def test_object_method_and_downstream_reference():
    from sctidy.annotation.state_reference import build_state_reference
    a = _two_states(n=25)
    obj = sctidy_object(a)
    out_obj = obj.harmonize_author_labels(min_cells=5)
    out_mod = harmonize_author_labels(a, min_cells=5)
    assert isinstance(out_obj, sctidy_dict)
    for key in ('mapping', 'clusters', 'matches', 'auroc'):
        pd.testing.assert_frame_equal(out_obj[key], out_mod[key])
    assert out_obj['state_map'] == out_mod['state_map']
    assert out_obj['parameters'] == out_mod['parameters']
    # the state_map feeds build_state_reference directly
    a.obs['donor'] = ['donor_' + str(d) for d in a.obs['dataset']]
    ref_out = build_state_reference(a, state_map=out_mod['state_map'], min_cells=5,
                                    validate=False, n_top_genes=60)
    assert list(ref_out['support'].index) == ['state_1', 'state_2']
    assert ref_out['reference'].n_obs == 4
