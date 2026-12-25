"""Tests for the level-3 state reference builder."""
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sparse
import anndata as ad

import sctidy
from sctidy.annotation.state_reference import build_state_reference
from sctidy.annotation.reference_similarity import (
    annotate_by_similarity, estimate_reference_similarity)
from sctidy.core.tidy_object import sctidy_object

N_GENES = 40
MARKERS = {'S1': np.arange(0, 10), 'S2': np.arange(10, 20), 'S3': np.arange(20, 30)}


def _cell(state):
    v = np.ones(N_GENES, dtype=np.int64)
    if state in MARKERS:
        v[MARKERS[state]] = 8
    return v


def _make(rows):
    """Build a cellxgene AnnData from (dataset, donor, label, state, n_cells, age) rows."""
    obs, blocks = [], []
    for ds, dn, lab, state, n_cells, age in rows:
        for _ in range(n_cells):
            obs.append({'dataset': ds, 'donor': dn, 'author_label': lab, 'age': age})
            blocks.append(_cell(state))
    adata = ad.AnnData(
        X=sparse.csr_matrix(np.vstack(blocks), dtype=np.int64),
        obs=pd.DataFrame(obs),
        var=pd.DataFrame(index=[f'g{i}' for i in range(N_GENES)]),
    )
    adata.uns['sctidy'] = {'sources': {'X': {'kind': 'counts'}}}
    return adata


def _base_rows():
    rows = []
    for ds in ('D1', 'D2', 'D3'):
        for dn in ('dA', 'dB'):
            for state in ('S1', 'S2'):
                rows.append((ds, dn, state, state, 3, 10.0))
    return rows


_BASE_MAP = {(ds, st): st for ds in ('D1', 'D2', 'D3') for st in ('S1', 'S2')}


def _adata(out):
    ref = out['reference']
    return getattr(ref, 'adata', ref)


def _out(adata, **kw):
    params = dict(state_map=_BASE_MAP, age_column='age', min_cells=2, n_top_genes=20,
                  validate=False)
    params.update(kw)
    return build_state_reference(adata, **params)


def test_return_contract_and_input_untouched():
    adata = _make(_base_rows())
    before_X = adata.X.copy()
    before_obs = adata.obs.copy()
    before_var = adata.var_names.tolist()
    out = _out(adata)
    assert isinstance(out, dict)
    assert list(out.keys()) == ['reference', 'support', 'lodo', 'excluded', 'parameters']
    assert isinstance(out['reference'], (sctidy_object, ad.AnnData))
    assert (adata.X != before_X).nnz == 0
    pd.testing.assert_frame_equal(adata.obs, before_obs)
    assert adata.var_names.tolist() == before_var
    assert out['parameters']['source'] == 'X'


def test_reference_structure_and_counts():
    adata = _make(_base_rows())
    out = _out(adata, validate=True)
    ref = _adata(out)
    assert list(ref.obs.columns) == ['cell_type', 'dataset', 'donor', 'n_cells',
                                     'total_counts', 'age', 'author_label']
    assert ref.obs_names.tolist() == [
        'D1|dA|S1', 'D1|dA|S2', 'D1|dB|S1', 'D1|dB|S2',
        'D2|dA|S1', 'D2|dA|S2', 'D2|dB|S1', 'D2|dB|S2',
        'D3|dA|S1', 'D3|dA|S2', 'D3|dB|S1', 'D3|dB|S2']
    assert sparse.isspmatrix_csr(ref.X) and ref.X.dtype == np.int64
    assert ref.shape == (12, N_GENES)
    assert ref.var_names.tolist() == adata.var_names.tolist()
    assert (ref.obs['n_cells'] == 3).all()
    assert (ref.obs['age'] == 10.0).all()
    assert ref.obs['author_label'].tolist() == [
        row.rsplit('|', 1)[1] for row in ref.obs_names]
    # row equals the sum of the matching cells in data
    mask = ((adata.obs['dataset'] == 'D2') & (adata.obs['donor'] == 'dB')
            & (adata.obs['author_label'] == 'S1')).to_numpy()
    expected = np.asarray(adata.X[mask].sum(axis=0)).ravel()
    got = ref.X[ref.obs_names.get_loc('D2|dB|S1')].toarray().ravel()
    assert np.array_equal(got, expected)
    assert out['parameters']['age_column'] == 'age'


def test_merge_labels_and_ignore_unmapped():
    rows = [
        ('D1', 'dA', 'lab1', 'S1', 3, 10),
        ('D1', 'dA', 'lab2', 'S1', 2, 10),
        ('D1', 'dA', 'lab3', 'S2', 3, 10),
        ('D1', 'dA', 'ignored', 'S2', 3, 10),
        ('D1', 'dA', np.nan, 'S1', 3, 10),
        ('D2', 'dA', 'lab1', 'S1', 3, 10),
        ('D2', 'dA', 'lab3', 'S2', 3, 10),
    ]
    adata = _make(rows)
    state_map = {('D1', 'lab1'): 'S1', ('D1', 'lab2'): 'S1', ('D1', 'lab3'): 'S2',
                 ('D1', 'ghost'): 'S2', ('D9', 'x'): 'S1'}
    out = build_state_reference(adata, state_map=state_map, age_column='age', min_cells=2,
                                n_top_genes=20, validate=False)
    ref = _adata(out)
    assert ref.obs_names.tolist() == ['D1|dA|S1', 'D1|dA|S2']
    assert ref.obs.loc['D1|dA|S1', 'n_cells'] == 5
    assert ref.obs.loc['D1|dA|S1', 'author_label'] == 'lab1;lab2'
    assert ref.obs.loc['D1|dA|S2', 'n_cells'] == 3
    assert ref.obs.loc['D1|dA|S2', 'author_label'] == 'lab3'
    assert ref.obs.loc['D1|dA|S1', 'total_counts'] == 5 * int(_cell('S1').sum())
    assert out['excluded'].empty
    assert list(out['excluded'].columns) == ['dataset', 'donor', 'state', 'author_label',
                                             'n_cells', 'reason']


def test_excluded_below_min_cells_and_missing_age():
    rows = [
        ('D1', 'dA', 'S1', 'S1', 1, 10),
        ('D1', 'dA', 'S2', 'S2', 3, 10),
        ('D1', 'dB', 'S1', 'S1', 3, np.nan),
        ('D1', 'dB', 'S2', 'S2', 3, np.nan),
        ('D2', 'dA', 'S1', 'S1', 3, 10),
        ('D2', 'dA', 'S2', 'S2', 3, 10),
    ]
    adata = _make(rows)
    out = _out(adata)
    ref = _adata(out)
    assert ref.obs_names.tolist() == ['D1|dA|S2', 'D2|dA|S1', 'D2|dA|S2']
    exc = out['excluded']
    assert exc['reason'].tolist() == ['below_min_cells', 'missing_age', 'missing_age']
    assert exc['dataset'].tolist() == ['D1', 'D1', 'D1']
    assert exc['donor'].tolist() == ['dA', 'dB', 'dB']
    assert exc['n_cells'].tolist() == [1, 3, 3]
    assert 'D1|dB|S1' not in ref.obs_names and 'D1|dA|S1' not in ref.obs_names


def test_support_table_and_tiers():
    adata = _make(_base_rows())
    out = _out(adata)
    sup = out['support']
    assert sup.index.name == 'reference_cell_type'
    assert list(sup.columns) == ['compartment', 'n_units', 'n_donors', 'n_datasets', 'n_cells',
                                 'age_min', 'age_max', 'datasets', 'lodo_confidence',
                                 'support_tier']
    assert sup.index.tolist() == ['S1', 'S2']
    assert sup.loc['S1', 'n_units'] == 6 and sup.loc['S1', 'n_datasets'] == 3
    assert sup.loc['S1', 'n_donors'] == 2
    assert sup.loc['S1', 'n_cells'] == 18
    assert sup.loc['S1', 'age_min'] == 10.0 and sup.loc['S1', 'age_max'] == 10.0
    assert sup.loc['S1', 'datasets'] == 'D1;D2;D3'
    assert sup.loc['S1', 'compartment'] is None
    assert (sup['support_tier'] == 'validated').all()

    sup2 = _out(adata, compartment='podocyte', min_datasets_validated=4)['support']
    assert (sup2['compartment'] == 'podocyte').all()
    assert (sup2['support_tier'] == 'exploratory').all()

    sup3 = _out(adata, min_datasets_validated=4, min_datasets_exploratory=4)['support']
    assert (sup3['support_tier'] == 'insufficient').all()


def test_lodo_predictions_and_summary():
    adata = _make(_base_rows())
    out = _out(adata, validate=True)
    lodo = out['lodo']
    assert list(lodo.keys()) == ['donor_predictions', 'dataset_predictions', 'summary', 'skipped']
    cols = ['scheme', 'unit_id', 'dataset', 'donor', 'state', 'n_cells', 'top1_type',
            'top1_score', 'top2_type', 'top2_score', 'margin_top1_top2', 'correct',
            'ref_top1_n_units', 'ref_top1_n_datasets', 'ref_n_units_total',
            'ref_n_datasets_total']
    expected = {'donor': (6, 3, 3, 3), 'dataset': (8, 2, 4, 2)}
    for scheme, (n_total, n_datasets, n_top, n_top_datasets) in expected.items():
        pred = lodo[f'{scheme}_predictions']
        assert list(pred.columns) == cols
        assert len(pred) == 12
        assert (pred['scheme'] == scheme).all()
        assert pred['correct'].all()
        assert (pred['top1_type'] == pred['state']).all()
        assert (pred['top2_type'] != pred['state']).all()
        assert np.allclose(pred['margin_top1_top2'],
                           (pred['top1_score'] - pred['top2_score']).round(3))
        assert pred['ref_n_units_total'].tolist() == [n_total] * 12
        assert pred['ref_n_datasets_total'].tolist() == [n_datasets] * 12
        assert pred['ref_top1_n_units'].tolist() == [n_top] * 12
        assert pred['ref_top1_n_datasets'].tolist() == [n_top_datasets] * 12
        held_out = 'donor' if scheme == 'donor' else 'dataset'
        assert pred[held_out].tolist() == sorted(pred[held_out].tolist())
        for _, fold in pred.groupby(held_out, sort=False):
            assert fold['unit_id'].is_monotonic_increasing
    summ = lodo['summary']
    assert list(summ.columns) == ['state', 'n_units', 'n_donors', 'n_datasets', 'n_cells',
                                  'donor_lodo_n', 'donor_lodo_correct', 'donor_lodo_frac',
                                  'dataset_lodo_n', 'dataset_lodo_correct', 'dataset_lodo_frac',
                                  'lodo_confidence']
    assert summ['state'].tolist() == ['S1', 'S2']
    assert (summ['donor_lodo_n'] == 6).all() and (summ['dataset_lodo_n'] == 6).all()
    assert (summ['donor_lodo_frac'] == 1.0).all() and (summ['dataset_lodo_frac'] == 1.0).all()
    assert (summ['lodo_confidence'] == 'high').all()
    assert (out['support']['lodo_confidence'] == 'high').all()
    assert lodo['skipped'].empty
    assert list(lodo['skipped'].columns) == ['scheme', 'held_out', 'reason']


def test_skipped_dataset_fold_and_low_confidence():
    rows = [('D1', 'dA', 'S1', 'S1', 3, 10.0), ('D1', 'dA', 'S2', 'S2', 3, 10.0),
            ('D1', 'dB', 'S1', 'S1', 3, 10.0), ('D1', 'dB', 'S2', 'S2', 3, 10.0),
            ('D2', 'dA', 'S1', 'S1', 3, 10.0)]
    adata = _make(rows)
    smap = {('D1', 'S1'): 'S1', ('D1', 'S2'): 'S2', ('D2', 'S1'): 'S1'}
    out = build_state_reference(adata, state_map=smap, age_column='age', min_cells=2,
                                n_top_genes=20)
    lodo = out['lodo']
    skipped = lodo['skipped']
    assert skipped['scheme'].tolist() == ['dataset']
    assert skipped['held_out'].tolist() == ['D1']
    assert skipped['reason'].tolist() == ['fewer_than_two_states']
    summ = lodo['summary'].set_index('state')
    assert summ.loc['S2', 'dataset_lodo_n'] == 0
    assert summ.loc['S2', 'lodo_confidence'] == 'low'
    assert summ.loc['S1', 'dataset_lodo_n'] == 1
    assert summ.loc['S1', 'donor_lodo_n'] == 3
    assert out['support'].loc['S2', 'lodo_confidence'] == 'low'


def test_medium_lodo_confidence_from_wrong_prediction():
    rows = []
    for ds in ('D1', 'D2', 'D3'):
        for dn in ('dA', 'dB'):
            for state in ('S1', 'S2'):
                marker = 'S2' if (ds, dn, state) == ('D1', 'dB', 'S1') else state
                rows.append((ds, dn, state, marker, 3, 10.0))
    adata = _make(rows)
    out = _out(adata, validate=True)
    summ = out['lodo']['summary'].set_index('state')
    assert summ.loc['S1', 'donor_lodo_frac'] == round(5 / 6, 3)
    assert summ.loc['S1', 'dataset_lodo_frac'] == round(5 / 6, 3)
    assert summ.loc['S1', 'lodo_confidence'] == 'medium'
    assert summ.loc['S2', 'lodo_confidence'] == 'high'
    out2 = _out(adata, validate=True, lodo_medium_donor=0.9)
    assert out2['lodo']['summary'].set_index('state').loc['S1', 'lodo_confidence'] == 'low'


def test_validate_false_and_uns_metadata():
    adata = _make(_base_rows())
    out = _out(adata, validate=False)
    assert out['lodo'] is None
    assert out['support']['lodo_confidence'].isna().all()
    ref = _adata(out)
    meta = ref.uns['sctidy']['state_reference']
    assert ref.uns['sctidy']['data_type'] == 'bulk'
    assert ref.uns['sctidy']['value_type'] == 'counts'
    assert ref.uns['sctidy']['sources'] == {'X': {'kind': 'counts'}}
    assert list(meta.keys()) == ['kind', 'parameters', 'n_units', 'n_genes', 'states',
                                 'datasets', 'summary', 'support', 'lodo_summary']
    assert meta['kind'] == 'sctidy_state_reference_v1'
    assert meta['n_units'] == 12 and meta['n_genes'] == N_GENES
    assert meta['states'] == ['S1', 'S2']
    assert list(meta['datasets'].columns) == ['dataset', 'units', 'donors', 'n_cells',
                                              'age_min', 'age_max']
    assert meta['datasets']['dataset'].tolist() == ['D1', 'D2', 'D3']
    assert meta['datasets']['units'].tolist() == [4, 4, 4]
    assert list(meta['summary'].columns) == ['cell_type', 'units', 'donors', 'datasets',
                                             'n_cells', 'age_min', 'age_max']
    assert meta['summary']['cell_type'].tolist() == ['S1', 'S2']
    assert meta['summary']['units'].tolist() == [6, 6]
    assert meta['summary']['age_min'].tolist() == [10.0, 10.0]
    pd.testing.assert_frame_equal(meta['support'], out['support'])
    assert meta['lodo_summary'] is None
    assert meta['parameters'] == out['parameters']
    assert meta['parameters']['source'] == 'X'


def test_downstream_similarity_and_annotation():
    adata = _make(_base_rows())
    out = _out(adata)
    query = _make([('Q', 'q1', 'S1', 'S1', 4, 10.0), ('Q', 'q2', 'S2', 'S2', 4, 10.0)])
    res = estimate_reference_similarity(query, out['reference'], sample_column='donor',
                                        cell_type_column='author_label', source='X',
                                        reference_source=None, min_reference_cells=2,
                                        min_query_cells=1, n_top_genes=20)
    ann = annotate_by_similarity(res, out['support'], min_datasets=2, min_agree=0.5)
    assert 'call_confidence' in ann.columns
    assert len(ann) > 0


def test_validation_errors():
    adata = _make(_base_rows())
    with pytest.raises(TypeError):
        build_state_reference(adata, state_map=[('D1', 'S1')])
    with pytest.raises(ValueError):
        build_state_reference(adata, state_map={})
    with pytest.raises(ValueError):
        build_state_reference(adata, state_map={('D1',): 'S1'})
    with pytest.raises(ValueError):
        build_state_reference(adata, state_map={('D1', 'S1'): ''})
    with pytest.raises(ValueError):
        build_state_reference(adata, state_map=_BASE_MAP, dataset_column='nope')
    with pytest.raises(ValueError):
        build_state_reference(adata, state_map=_BASE_MAP, min_cells=0)
    with pytest.raises(ValueError):
        build_state_reference(adata, state_map=_BASE_MAP, validate='yes')
    with pytest.raises(ValueError):
        build_state_reference(adata, state_map=_BASE_MAP, lodo_medium_donor=1.5)
    bad = adata.copy()
    bad.obs.loc[bad.obs_names[0], 'age'] = 11.0
    with pytest.raises(ValueError):
        build_state_reference(bad, state_map=_BASE_MAP, age_column='age', min_cells=2,
                              n_top_genes=20, validate=False)
    bad2 = adata.copy()
    bad2.obs['donor'] = bad2.obs['donor'].astype(object)
    bad2.obs.iloc[0, bad2.obs.columns.get_loc('donor')] = None
    with pytest.raises(ValueError):
        build_state_reference(bad2, state_map=_BASE_MAP, min_cells=2, validate=False)
    dup = adata.copy()
    dup.var_names = [f'g{i % 20}' for i in range(N_GENES)]
    with pytest.raises(ValueError):
        build_state_reference(dup, state_map=_BASE_MAP, min_cells=2, validate=False)
    rows = [('D1', 'dA', 'S1', 'S1', 3, 10.0), ('D1', 'dA', 'S2', 'S2', 2, 10.0),
            ('D2', 'dA', 'S1', 'S1', 3, 10.0)]
    one = _make(rows)
    with pytest.raises(ValueError, match='at least two states'):
        build_state_reference(one, state_map={('D1', 'S1'): 'S1', ('D1', 'S2'): 'S2',
                                              ('D2', 'S1'): 'S1'},
                              min_cells=3, n_top_genes=20, validate=False)
    coll = _make([('A|B', 'C', 'S1', 'S1', 3, 10.0), ('A', 'B|C', 'S1', 'S1', 3, 10.0),
                  ('A', 'C', 'S2', 'S2', 3, 10.0)])
    with pytest.raises(ValueError):
        build_state_reference(coll, state_map={('A|B', 'S1'): 'S1', ('A', 'S1'): 'S1',
                                               ('A', 'S2'): 'S2'},
                              min_cells=2, n_top_genes=20, validate=False)


def test_exports_and_method_form():
    assert 'build_state_reference' in sctidy.__all__
    adata = _make(_base_rows())
    kw = dict(state_map=_BASE_MAP, age_column='age', min_cells=2, n_top_genes=20,
              validate=False)
    out = build_state_reference(adata, **kw)
    out2 = sctidy_object(adata).build_state_reference(**kw)
    pd.testing.assert_frame_equal(_adata(out).obs, _adata(out2).obs)
    pd.testing.assert_frame_equal(out['support'], out2['support'])
