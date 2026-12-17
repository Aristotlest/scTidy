"""Contract tests for sctidy.annotation.consensus.consensus_labels."""
import anndata as ad
import numpy as np
import pandas as pd
import pytest

from sctidy.annotation.consensus import consensus_labels
from sctidy.core.tidy_object import sctidy_object

TREE = {'PT': ['epi', 'nephron'], 'DT': ['epi', 'nephron'], 'UB': ['epi', 'ureteric'],
        'Mac': ['immune'], 'nephron': ['epi']}


def _adata():
    obs = pd.DataFrame({
        'a': ['PT', 'PT', 'PT', None, 'Mac', 'nephron', 'Unassigned', None],
        'b': ['PT', 'DT', 'UB', 'PT', 'PT', 'PT', 'DT', None],
        'c': pd.Categorical(['PT', 'PT', 'DT', 'PT', 'Mac', 'DT', None, None]),
    }, index=[f'c{i}' for i in range(8)])
    return ad.AnnData(np.zeros((8, 2)), obs=obs)


def _table(**kw):
    return consensus_labels(_adata(), ['a', 'b', 'c'], hierarchy=TREE, abstain=['Unassigned'],
                            return_type='predictions', **kw)


def test_unanimous_lca_rule():
    t = _table()
    assert t['label'].astype(object).where(t['label'].notna(), None).tolist() == \
        ['PT', 'nephron', 'epi', 'PT', None, 'nephron', 'DT', None]
    assert t['status'].astype(str).tolist() == \
        ['agree', 'ancestor', 'ancestor', 'agree', 'conflict', 'ancestor', 'agree', 'none']
    assert t['n_agree'].tolist() == [3, 3, 3, 2, 0, 3, 1, 0]
    assert t['n_voters'].tolist() == [3, 3, 3, 2, 3, 3, 1, 0]
    assert t['depth'].tolist() == [3, 2, 1, 3, 0, 2, 3, 0]
    # Categories follow the hierarchy order of first appearance.
    assert list(t['label'].cat.categories) == ['epi', 'nephron', 'PT', 'DT']


def test_min_agree_majority_and_ties():
    t = _table(min_agree=2)
    assert t['label'].astype(object).where(t['label'].notna(), None).tolist() == \
        ['PT', 'PT', 'nephron', 'PT', 'Mac', 'nephron', None, None]
    assert t['status'].astype(str).tolist() == \
        ['agree', 'majority', 'ancestor', 'agree', 'majority', 'ancestor', 'conflict', 'none']
    assert t['n_agree'].tolist() == [3, 2, 2, 2, 2, 3, 0, 0]
    # min_agree=1 with two different leaves: the tie moves up to their ancestor.
    a = ad.AnnData(np.zeros((1, 1)), obs=pd.DataFrame({'x': ['PT'], 'y': ['DT']}, index=['q']))
    t1 = consensus_labels(a, ['x', 'y'], hierarchy=TREE, min_agree=1, return_type='predictions')
    assert t1['label'].iloc[0] == 'nephron' and t1['status'].iloc[0] == 'ancestor'


def test_dataframe_hierarchy_equals_mapping():
    frame = pd.DataFrame({'l1': ['epi', 'epi', 'epi', 'immune', 'epi'],
                          'l2': ['nephron', 'nephron', 'ureteric', 'Mac', 'nephron'],
                          'l3': ['PT', 'DT', 'UB', None, None]})
    t = consensus_labels(_adata(), ['a', 'b', 'c'], hierarchy=frame, abstain=['Unassigned'],
                         return_type='predictions')
    pd.testing.assert_frame_equal(t, _table())


def test_query_outputs_record_and_input_untouched(tmp_path):
    a = _adata()
    before = a.obs.copy()
    out = consensus_labels(a, ['a', 'b', 'c'], hierarchy=TREE, abstain=['Unassigned'], key_added='cons')
    pd.testing.assert_frame_equal(a.obs, before)
    assert 'sctidy' not in a.uns
    for name in ('label', 'status', 'n_agree', 'n_voters', 'depth'):
        assert f'cons_{name}' in out.obs
    rec = out.uns['sctidy']['annotation']['consensus_labels']['cons']
    assert rec['columns'] == ['a', 'b', 'c'] and rec['min_agree'] == 'all'
    assert rec['abstain'] == ['Unassigned'] and rec['hierarchy']['PT'] == ['epi', 'nephron', 'PT']
    assert rec['status_counts'] == {'agree': 3, 'majority': 0, 'ancestor': 3, 'conflict': 1, 'none': 1}
    path = tmp_path / 'c.h5ad'
    out.write_h5ad(path)
    back = ad.read_h5ad(path)
    pd.testing.assert_series_equal(back.obs['cons_status'], out.obs['cons_status'])
    with pytest.raises(ValueError, match='overwrite=True'):
        consensus_labels(out, ['a', 'b', 'c'], hierarchy=TREE, abstain=['Unassigned'], key_added='cons')
    again = consensus_labels(out, ['a', 'b', 'c'], hierarchy=TREE, abstain=['Unassigned'], key_added='cons',
                             min_agree=2, overwrite=True)
    assert again.uns['sctidy']['annotation']['consensus_labels']['cons']['min_agree'] == 2


def test_inplace_both_and_object_method():
    a = _adata()
    res = consensus_labels(a, ['a', 'b', 'c'], hierarchy=TREE, abstain=['Unassigned'], inplace=True,
                           return_type='both')
    assert 'consensus_label' in a.obs  # written into the input AnnData
    pd.testing.assert_frame_equal(res['predictions'], _table())
    obj = sctidy_object(_adata())
    out = obj.consensus_labels(['a', 'b', 'c'], hierarchy=TREE, abstain=['Unassigned'])
    assert isinstance(out, sctidy_object) and 'consensus_label' not in obj.adata.obs
    assert out.adata.obs['consensus_status'].astype(str).tolist() == _table()['status'].astype(str).tolist()


@pytest.mark.parametrize('kwargs, match', [
    (dict(columns=['a']), 'at least two'),
    (dict(columns=['a', 'a']), 'at least two'),
    (dict(columns=['a', 'zzz']), 'unknown obs'),
    (dict(min_agree=0), 'min_agree'),
    (dict(min_agree=4), 'min_agree'),
    (dict(min_agree=True), 'min_agree'),
    (dict(abstain=None), 'missing from the hierarchy'),
    (dict(abstain=['PT']), 'abstain labels are hierarchy nodes'),
    (dict(hierarchy={'PT': ['epi'], 'DT': ['other', 'epi']}), 'two parents'),
    (dict(hierarchy={'PT': 'epi'}), 'sequences'),
    (dict(hierarchy=['PT']), 'mapping'),
    (dict(hierarchy=pd.DataFrame({'l1': ['epi'], 'l2': [None], 'l3': ['PT']})), 'missing level'),
    (dict(return_type='x'), 'return_type'),
    (dict(return_type='predictions', inplace=True), 'inplace'),
    (dict(key_added='a b'), 'key_added'),
])
def test_errors(kwargs, match):
    args = dict(columns=['a', 'b', 'c'], hierarchy=TREE, abstain=['Unassigned'])
    args.update(kwargs)
    with pytest.raises((ValueError, TypeError), match=match):
        consensus_labels(_adata(), args.pop('columns'), **args)
