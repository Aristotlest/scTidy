"""Synthetic arithmetic and transactional checks for local QC composition."""
from copy import deepcopy
import inspect
import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from sctidy.qc import metrics as qc
from sctidy.core.tidy_object import sctidy_object


def fixture(csr=False):
    x = np.array([[2, 3, 5, 0], [0, 0, 4, 0], [0, 0, 0, 0]])
    a = ad.AnnData(sparse.csr_matrix(x) if csr else x,
        obs=pd.DataFrame({'nested': [[1], [2], [3]]}, index=['a', 'b', 'zero']),
        var=pd.DataFrame({'qc_mt': [0, 1, None, 0], 'qc_ribo': [0]*4,
                          'qc_hb': [pd.NA]*4, 'nested': [[1], [2], [3], [4]]},
                         index=['g1', 'g2', 'g3', 'zero']))
    a.layers['counts'] = a.X.copy()
    a.raw = a.copy()
    a.obsm['frame'] = pd.DataFrame({'nested': [[1], [2], [3]]}, index=a.obs_names)
    a.varm['frame'] = pd.DataFrame({'nested': [[1], [2], [3], [4]]}, index=a.var_names)
    a.uns['sctidy'] = {'sources': {s: {'kind': 'counts'} for s in ('X', 'layer:counts', 'raw')},
                       'defaults': {'source': 'X'}, 'other': {'items': [1]}}
    a.uns['nested'] = {'frame': pd.DataFrame({'nested': [[1]]})}
    return a


def snapshot(a):
    return (deepcopy(a.obs), deepcopy(a.var), deepcopy(a.uns),
            tuple(getattr(a, k) for k in ('X', 'raw', 'obs', 'var', 'uns')))


def unchanged(a, before):
    pd.testing.assert_frame_equal(a.obs, before[0])
    pd.testing.assert_frame_equal(a.var, before[1])
    pd.testing.assert_frame_equal(a.uns['nested']['frame'], before[2]['nested']['frame'])
    assert a.uns['sctidy'] == before[2]['sctidy']
    assert all(getattr(a, k) is v for k, v in zip(('X', 'raw', 'obs', 'var', 'uns'), before[3]))


@pytest.mark.parametrize('csr', [False, True])
@pytest.mark.parametrize('source', ['X', 'layer:counts', 'raw'])
def test_hand_counts_and_children(csr, source):
    a = fixture(csr); before = snapshot(a)
    out = qc.calculate_qc_metrics(a, source=source)
    assert out is not a
    assert out.obs.nCount_RNA.tolist() == [10, 4, 0]
    assert out.obs.nFeature_RNA.tolist() == [3, 1, 0]
    np.testing.assert_allclose(out.obs.pct_mt, [30, 0, np.nan], equal_nan=True)
    np.testing.assert_allclose(out.obs.pct_mt_unknown, [50, 100, np.nan], equal_nan=True)
    np.testing.assert_allclose(out.obs.pct_rb, [0, 0, np.nan], equal_nan=True)
    assert out.obs.pct_hb.isna().all()
    np.testing.assert_allclose(out.obs.pct_hb_unknown, [100, 100, np.nan], equal_nan=True)
    assert out.var.gene_qc_n_cells_detected.tolist() == [1, 1, 2, 0]
    assert out.var.gene_qc_total_counts.tolist() == [2, 3, 9, 0]
    np.testing.assert_allclose(out.var.gene_qc_mean_counts, [2/3, 1, 3, 0])
    np.testing.assert_allclose(out.var.gene_qc_pct_cells_detected, [100/3, 100/3, 200/3, 0])
    independent = qc.calculate_gene_qc(qc.calculate_qc(a, source=source), source=source)
    pd.testing.assert_frame_equal(out.obs, independent.obs)
    pd.testing.assert_frame_equal(out.var, independent.var)
    # Analysis history differs by construction: one combined step versus two steps.
    strip = lambda uns: {k: v for k, v in uns['sctidy'].items() if k != 'history'}
    assert strip(out.uns) == strip(independent.uns)
    assert [e['function'] for e in out.uns['sctidy']['history'].values()] == ['calculate_qc_metrics']
    assert [e['function'] for e in independent.uns['sctidy']['history'].values()] == [
        'calculate_qc', 'calculate_gene_qc']
    unchanged(a, before)
    assert out.shape == a.shape


def test_alias_wrapper_signature_and_inplace():
    assert not hasattr(qc, 'CalculateQCMetrics')
    assert str(inspect.signature(qc.calculate_qc_metrics)) == '(data: ~Data, *, source=None, overwrite=False, inplace=False) -> ~Data'
    for wrapped in (False, True):
        a = fixture(); obj = sctidy_object(a) if wrapped else a
        out = qc.calculate_qc_metrics(obj, source='X')
        assert type(out) is type(obj) and out is not obj
        if wrapped:
            assert isinstance(obj.calculate_qc_metrics(source='X'), sctidy_object)
        refs = (a.X, a.raw, a.layers['counts'], a.obsm['frame'], a.varm['frame'], a.obs.nested.iloc[0])
        assert qc.calculate_qc_metrics(obj, source='X', inplace=True) is obj
        assert all(x is y for x, y in zip(refs, (a.X, a.raw, a.layers['counts'], a.obsm['frame'], a.varm['frame'], a.obs.nested.iloc[0])))
        assert {'qc', 'gene_qc', 'other'} <= a.uns['sctidy'].keys()


@pytest.mark.parametrize('slot', ['obs', 'var', 'raw', 'obsm', 'varm', 'uns'])
def test_nested_copy_isolation(slot):
    a = fixture(); out = qc.calculate_qc_metrics(a, source='X')
    def frame(x):
        return {'obs': x.obs, 'var': x.var, 'raw': x.raw.var,
                'obsm': x.obsm['frame'], 'varm': x.varm['frame'],
                'uns': x.uns['nested']['frame']}[slot]
    frame(out).nested.iloc[0].append(9)
    assert frame(a).nested.iloc[0] == [1]


@pytest.mark.parametrize('inplace', [False, True])
@pytest.mark.parametrize('failure', ['raw_axis', 'gene_collision', 'registry', 'late'])
def test_atomic_child_failure(monkeypatch, inplace, failure):
    a = fixture()
    if failure == 'raw_axis':
        raw = a.raw.to_adata(); raw.var_names = list(reversed(raw.var_names)); a.raw = raw
    elif failure == 'gene_collision': a.var['gene_qc_total_counts'] = -1
    elif failure == 'registry': a.uns['sctidy']['gene_qc'] = []
    else:
        def fail(candidate, **kwargs):
            assert 'qc' in candidate.uns['sctidy']
            candidate.obs.nested.iloc[0].append(9)
            candidate.uns['nested']['frame'].nested.iloc[0].append(9)
            raise RuntimeError('late child')
        monkeypatch.setattr(qc, 'calculate_gene_qc', fail)
    before = snapshot(a)
    with pytest.raises((ValueError, RuntimeError)):
        qc.calculate_qc_metrics(a, source='raw' if failure == 'raw_axis' else 'X', inplace=inplace)
    unchanged(a, before)


@pytest.mark.parametrize('slot', ['obs', 'var', 'uns'])
@pytest.mark.parametrize('after', [False, True])
def test_final_setter_rollback(monkeypatch, slot, after):
    a = fixture(); before = snapshot(a)
    prop = getattr(ad.AnnData, slot)
    def setter(self, value):
        if self is a:
            if after: prop.fset(self, value)
            raise RuntimeError('final setter')
        prop.fset(self, value)
    monkeypatch.setattr(ad.AnnData, slot, property(prop.fget, setter, prop.fdel))
    with pytest.raises(RuntimeError, match='final setter'):
        qc.calculate_qc_metrics(a, source='X', inplace=True)
    unchanged(a, before)


def test_overwrite_and_explicit_source():
    a = fixture(); qc.calculate_qc_metrics(a, source='X', inplace=True)
    before = snapshot(a)
    with pytest.raises(ValueError): qc.calculate_qc_metrics(a, source='X', inplace=True)
    unchanged(a, before)
    a.layers['counts'] = np.zeros(a.shape, dtype=int)
    out = qc.calculate_qc_metrics(a, source='layer:counts', overwrite=True)
    assert out.obs.nCount_RNA.eq(0).all()
    assert out.var.gene_qc_total_counts.eq(0).all()
    assert out.uns['sctidy']['defaults'] == {'source': 'X'}
    # source=None resolves the counts source; the overwrite guard still applies
    with pytest.raises(ValueError, match='QC output exists'): qc.calculate_qc_metrics(a)
    with pytest.raises(ValueError, match='view'): qc.calculate_qc_metrics(a[:2], source='X', inplace=True)
