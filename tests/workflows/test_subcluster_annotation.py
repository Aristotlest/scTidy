"""annotate_subclusters_by_similarity: synthetic end-to-end tests."""
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse, stats

import sctidy
from sctidy.annotation.reference_similarity import (
    annotate_by_similarity, estimate_reference_similarity,
)
from sctidy.core.tidy_object import sctidy_object

GENES = [f'G{i}' for i in range(30)]
MARKERS = {'R1': list(range(0, 5)), 'R2': list(range(5, 10)), 'R3': list(range(10, 15))}


def _profile(state, scale=1.0):
    p = {}
    for s, idx in MARKERS.items():
        for g in GENES:
            j = int(g[1:])
            p[g] = (400 if (s == state and j in idx) else 5) * scale
    for g in GENES:
        j = int(g[1:])
        if j >= 15:
            p[g] = 20 * scale
    return p


def _counts(profiles, seed):
    rng = np.random.default_rng(seed)
    m = np.zeros((len(profiles), len(GENES)), dtype=np.float32)
    for i, p in enumerate(profiles):
        for j, g in enumerate(GENES):
            m[i, j] = rng.poisson(max(p[g], 0.5))
    return m


@pytest.fixture
def reference():
    rows, profiles = [], []
    for state in ('R1', 'R2', 'R3'):
        for dataset in ('D1', 'D2'):
            rows.append({'cell_type': state, 'dataset': dataset, 'n_cells': 50})
            profiles.append(_profile(state))
    m = _counts(profiles, 11)
    ref = ad.AnnData(sparse.csr_matrix(m))
    ref.obs = pd.DataFrame(rows)
    ref.var_names = GENES
    return ref


@pytest.fixture
def support():
    return pd.DataFrame(
        {'n_datasets': [2, 2, 2], 'support_tier': ['validated'] * 3,
         'lodo_confidence': ['high'] * 3, 'compartment': ['x'] * 3},
        index=['R1', 'R2', 'R3'])


@pytest.fixture
def query():
    rows, profiles = [], []
    for sample in ('s1', 's2'):
        for _ in range(15):
            rows.append({'sample': sample, 'celltype': 'T1'})
            profiles.append(_profile('R1', scale=0.5))
        for _ in range(15):
            rows.append({'sample': sample, 'celltype': 'T1'})
            profiles.append(_profile('R2', scale=0.5))
        for _ in range(30):
            rows.append({'sample': sample, 'celltype': 'Other'})
            profiles.append(_profile('R3', scale=0.5))
    counts = _counts(profiles, 13)
    data = ad.AnnData(sparse.csr_matrix(np.log1p(counts)))
    data.obs = pd.DataFrame(rows, index=[f'c{i}' for i in range(len(rows))])
    data.var_names = GENES
    data.layers['counts'] = sparse.csr_matrix(counts)
    data.uns['sctidy'] = {'species': 'human',
                          'sources': {'layer:counts': {'kind': 'counts'}}}
    return data


KW = dict(groupby='celltype', groups=['T1'], resolutions=[0.3, 0.5, 0.8],
          source='layer:counts', route='scanpy', n_top_genes=20, dims=5,
          min_query_cells=1, min_reference_cells=1, min_datasets=1, min_agree=0.0,
          reference_source='X', random_seed=7, batch_column='sample')


def _run(data, reference, support, **kw):
    args = dict(KW)
    args.update(kw)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return sctidy.annotate_subclusters_by_similarity(data, reference=reference,
                                                          support=support, **args)


def _rerun(data, **kw):
    from sctidy.workflows.samples_workflow import rerun_subclustering
    args = dict(KW)
    args.update(kw)
    args.pop('min_query_cells', None)
    args.pop('min_reference_cells', None)
    args.pop('min_datasets', None)
    args.pop('min_agree', None)
    args.pop('reference_source', None)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return rerun_subclustering(data, **args)


def test_basic_type_and_inplace(query, reference, support):
    before = query.copy()
    out = _run(query, reference, support)
    assert isinstance(out, ad.AnnData)
    pd.testing.assert_frame_equal(query.obs, before.obs)
    assert 'subcluster_annotation' not in query.uns.get('sctidy', {})
    wrapped = sctidy_object(query.copy())
    out_w = _run(wrapped, reference, support)
    assert isinstance(out_w, sctidy_object)
    out_in = _run(query.copy(), reference, support, inplace=True)
    assert isinstance(out_in, ad.AnnData)
    for col in ('T1_state', 'T1_state_subcluster', 'T1_state_score'):
        assert col in out.obs and col in out_w.adata.obs and col in out_in.obs


def test_inplace_returns_same_object(query, reference, support):
    data = query.copy()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        out = sctidy.annotate_subclusters_by_similarity(
            data, reference=reference, support=support, inplace=True, **KW)
    assert out is data
    assert 'T1_state' in data.obs
    assert 'subcluster_annotation' in data.uns['sctidy']


def test_obs_columns(query, reference, support):
    out = _run(query, reference, support)
    rec = out.uns['sctidy']['subcluster_annotation']
    target = query.obs['celltype'] == 'T1'
    other = ~target
    state = out.obs['T1_state']
    sub = out.obs['T1_state_subcluster']
    score = out.obs['T1_state_score']
    assert len(state) == len(sub) == len(score) == query.n_obs
    assert state[other].isna().all()
    assert sub[other].isna().all()
    assert score[other].isna().all()
    assert state[target].notna().all()
    assert sub[target].notna().all()
    assert np.isfinite(score[target]).all()
    assert list(state.cat.categories) == rec['states'] + ['uncertain'] or \
        set(state.cat.categories) == set(rec['states']) | {'uncertain'}
    child = _rerun(query.copy())
    child = child.adata if isinstance(child, sctidy_object) else child
    assert list(sub.cat.categories) == [str(v) for v in
                                        child.obs[rec['selected_column']].cat.categories]
    ann = rec['annotations'][rec['selected_column']]
    mapping = dict(zip(ann['query_cell_type'], ann['similarity_call']))
    assert sub[target].astype(str).map(mapping).notna().all()
    vals = score[target].to_numpy()
    assert vals.min() >= -2 and vals.max() <= 2


def test_state_call_rule(query, reference, support):
    out = _run(query, reference, support)
    rec = out.uns['sctidy']['subcluster_annotation']
    ann = rec['annotations'][rec['selected_column']].set_index('query_cell_type')
    labels = out.obs[rec['subcluster_column']].astype(str)
    state = out.obs[rec['state_column']]
    target = query.obs['celltype'] == 'T1'
    for lab, sub in labels[target].groupby(labels[target]):
        conf = ann.loc[lab, 'call_confidence']
        call = ann.loc[lab, 'similarity_call']
        expected = call if conf in ('strong', 'moderate') else 'uncertain'
        assert (state[sub.index].astype(str) == expected).all()


def test_cell_scores_match_manual(query, reference, support):
    out = _run(query, reference, support)
    rec = out.uns['sctidy']['subcluster_annotation']
    selected = rec['selected_column']
    child = _rerun(query.copy())
    child = child.adata if isinstance(child, sctidy_object) else child
    sub = child.uns['sctidy']['subcluster']
    res = estimate_reference_similarity(
        child, reference, sample_column=sub['batch_column'], cell_type_column=selected,
        source=sub['source'], reference_source='X', min_query_cells=1,
        min_reference_cells=1, n_top_genes=20)
    ann = annotate_by_similarity(res, support, min_datasets=1, min_agree=0.0)
    genes = list(res['genes'])
    ref_prof = res['reference_profile']
    X = child.layers['lognorm'][:, [child.var_names.get_loc(g) for g in genes]]
    X = np.asarray(X.toarray() if sparse.issparse(X) else X, dtype=float)
    cr = stats.rankdata(X, axis=1)
    rr = stats.rankdata(ref_prof.loc[:, genes].to_numpy(float), axis=1)
    c = cr - cr.mean(axis=1, keepdims=True)
    r = rr - rr.mean(axis=1, keepdims=True)
    c /= np.linalg.norm(c, axis=1, keepdims=True)
    r /= np.linalg.norm(r, axis=1, keepdims=True)
    corr = pd.DataFrame(c @ r.T, index=child.obs_names, columns=list(ref_prof.index))
    ann_i = ann.set_index('query_cell_type')
    lab = child.obs[selected].astype(str)
    called = lab.map(ann_i['similarity_call'])
    top2 = lab.map(ann_i['top2_ref_type'])
    manual = pd.Series(
        [corr.loc[i, called[i]] - corr.loc[i, top2[i]] for i in corr.index],
        index=corr.index)
    got = out.obs.loc[child.obs_names, 'T1_state_score']
    np.testing.assert_allclose(got.to_numpy(float), manual.to_numpy(float), atol=1e-10)


def test_uns_record(query, reference, support):
    out = _run(query, reference, support)
    rec = out.uns['sctidy']['subcluster_annotation']
    for key in ('groupby', 'groups', 'target_label', 'state_column', 'subcluster_column',
                'score_column', 'selected_column', 'selected_resolution',
                'resolution_selection', 'resolution_summary', 'ari_matrix', 'annotations',
                'similarity', 'similarities', 'states', 'n_cells', 'n_genes', 'parameters',
                'reference'):
        assert key in rec, key
    child = _rerun(query.copy())
    child = child.adata if isinstance(child, sctidy_object) else child
    assert rec['selected_column'] == child.uns['sctidy']['defaults']['idents']
    sel_res = child.uns['sctidy']['workflows']['run_samples_clustering']['resolutions']
    idx = list(child.uns['sctidy']['subcluster']['cluster_columns']).index(
        rec['selected_column'])
    assert rec['selected_resolution'] == float(sel_res[idx])
    summary = rec['resolution_summary']
    assert len(summary) == 3
    for col in ('resolution', 'column', 'n_clusters', 'n_cells', 'n_strong', 'n_moderate',
                'n_weak', 'median_margin', 'max_margin'):
        assert col in summary.columns
    for s in rec['states']:
        assert f'n_call_{s}' in summary.columns
    ari = rec['ari_matrix']
    assert ari.shape == (3, 3)
    assert np.allclose(ari.to_numpy(), ari.to_numpy().T)
    assert np.allclose(np.diag(ari.to_numpy()), 1.0)
    anns = rec['annotations']
    assert list(anns) == list(child.uns['sctidy']['subcluster']['cluster_columns'])
    for col, ann in anns.items():
        assert ann.equals(_rerun_ann(child, col, reference, support))
    assert rec['resolution_selection']['method'] == 'stability'
    assert rec['parameters']['default_resolution'] == 'stability'
    assert rec['parameters']['n_top_genes'] == 20
    sel = rec['selected_column']
    sim = rec['similarity']
    assert isinstance(sim, pd.DataFrame)
    assert sim.equals(rec['similarities'][sel])
    ann_sel = rec['annotations'][sel]
    assert sim.shape == (len(ann_sel), len(rec['states']))
    assert list(sim.index) == list(ann_sel['query_cell_type'])
    assert list(rec['similarities']) == list(rec['annotations'])


def _rerun_ann(child, col, reference, support):
    sub = child.uns['sctidy']['subcluster']
    res = estimate_reference_similarity(
        child, reference, sample_column=sub['batch_column'], cell_type_column=col,
        source=sub['source'], reference_source='X', min_query_cells=1,
        min_reference_cells=1, n_top_genes=20)
    return annotate_by_similarity(res, support, min_datasets=1, min_agree=0.0)


def test_default_resolution_none_and_numeric(query, reference, support):
    out = _run(query, reference, support, default_resolution=None)
    rec = out.uns['sctidy']['subcluster_annotation']
    child = _rerun(query.copy(), default_resolution=None)
    child = child.adata if isinstance(child, sctidy_object) else child
    cols = list(child.uns['sctidy']['subcluster']['cluster_columns'])
    assert rec['selected_column'] == cols[-1]
    assert rec['resolution_selection'] is None
    out2 = _run(query, reference, support, default_resolution=0.5)
    rec2 = out2.uns['sctidy']['subcluster_annotation']
    assert rec2['resolution_selection']['method'] == 'resolution'
    assert rec2['selected_resolution'] == 0.5


def test_custom_names_and_validation(query, reference, support):
    out = _run(query, reference, support, state_column='my_state',
               subcluster_column='my_sub', score_column='my_score')
    assert {'my_state', 'my_sub', 'my_score'} <= set(out.obs.columns)
    with pytest.raises(ValueError):
        _run(query, reference, support, state_column='celltype')
    with pytest.raises(ValueError):
        _run(query, reference, support, state_column='same', subcluster_column='same')
    with pytest.raises(ValueError):
        _run(query, reference, support, score_column='')
    with pytest.raises((ValueError, TypeError)):
        _run(query, reference, support, inplace='yes')


def test_export_and_method_form(query, reference, support):
    assert 'annotate_subclusters_by_similarity' in sctidy.__all__
    obj = sctidy_object(query.copy())
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        res = obj.annotate_subclusters_by_similarity(reference=reference, support=support, **KW)
    assert isinstance(res, sctidy_object)
    for col in ('T1_state', 'T1_state_subcluster', 'T1_state_score'):
        assert col in res.adata.obs
    mod = _run(query, reference, support)
    for col in ('T1_state', 'T1_state_subcluster', 'T1_state_score'):
        assert col in mod.obs


def test_passthrough_errors(query, reference, support):
    with pytest.raises(ValueError):
        _run(query, reference, support, default_resolution='bogus')
    small = query[query.obs['celltype'] == 'T1'].copy()
    small = small[:3].copy()
    with pytest.raises(ValueError):
        _run(small, reference, support)


KW_CT = {k: v for k, v in KW.items() if k != 'groups'}


def _ct(data, reference, support, **kw):
    args = dict(KW_CT)
    args.update(kw)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return sctidy.annotate_celltype_subclusters(
            data, reference=reference, support=support, **args)


def _record(obj):
    adata = obj.adata if isinstance(obj, sctidy_object) else obj
    return adata.uns['sctidy']['subcluster_annotation']


def test_celltype_subclusters_record(query, reference, support):
    from sctidy.core.tidy_dict import sctidy_dict
    before = query.obs.copy()
    res = _ct(query, reference, support, celltypes=['T1', 'Other'])
    assert isinstance(res, sctidy_dict)
    assert list(res) == ['T1', 'Other', 'summary', 'annotations', 'resolution_summary',
                         'resolution_ari', 'cell_states']
    pd.testing.assert_frame_equal(query.obs, before)
    for ct in ('T1', 'Other'):
        obj = res[ct]
        assert isinstance(obj, sctidy_object)
        obs = obj.adata.obs
        expected_ids = list(query.obs_names[query.obs['celltype'].astype(str) == ct])
        assert list(obs.index) == expected_ids
        assert (obs['celltype'].astype(str) == ct).all()
        for suffix in ('_state', '_state_subcluster', '_state_score'):
            assert f'{ct}{suffix}' in obs
        rec = _record(obj)
        selected = rec['selected_column']
        assert selected in rec['annotations']
        assert rec['n_cells'] == len(expected_ids)
        single = _run(query, reference, support, groups=[ct])
        srec = single.uns['sctidy']['subcluster_annotation']
        assert rec['similarity'].equals(srec['similarity'])
        assert rec['selected_column'] == srec['selected_column']
        assert rec['selected_resolution'] == srec['selected_resolution']
        assert (obs[f'{ct}_state_subcluster'].astype(str)
                == single.obs.loc[expected_ids, srec['subcluster_column']].astype(str)).all()
        assert (obs[f'{ct}_state'].astype(str)
                == single.obs.loc[expected_ids, srec['state_column']].astype(str)).all()


def _celltype_keys(res):
    return [key for key, value in res.items() if not isinstance(value, pd.DataFrame)]


def test_celltype_subclusters_selection_and_invert(query, reference, support):
    res_all = _ct(query, reference, support)
    assert _celltype_keys(res_all) == ['T1', 'Other']
    res_inv = _ct(query, reference, support, celltypes=['T1'], invert=True)
    assert _celltype_keys(res_inv) == ['Other']
    res_other = _ct(query, reference, support, celltypes=['Other'], invert=True)
    assert _celltype_keys(res_other) == ['T1']
    for res, chosen in ((res_all, ['T1', 'Other']), (res_inv, ['Other']),
                        (res_other, ['T1'])):
        for ct in chosen:
            obj = res[ct]
            assert isinstance(obj, sctidy_object)
            mask = query.obs['celltype'].astype(str) == ct
            assert list(obj.adata.obs.index) == list(query.obs_names[mask])


def test_celltype_subclusters_validation(query, reference, support):
    with pytest.raises(ValueError):
        _ct(query, reference, support, celltypes=[])
    with pytest.raises(ValueError):
        _ct(query, reference, support, celltypes=['T1', 'T1'])
    with pytest.raises(ValueError):
        _ct(query, reference, support, celltypes=['Missing'])
    with pytest.raises(ValueError):
        _ct(query, reference, support, invert=True)
    with pytest.raises(ValueError):
        _ct(query, reference, support, celltypes=['T1', 'Other'], invert=True)
    with pytest.raises(ValueError):
        _ct(query, reference, support, celltypes=['Missing'], invert=True)
    with pytest.raises(ValueError):
        _ct(query, reference, support, invert='yes')
    with pytest.raises(TypeError):
        _ct(query, reference, support, celltypes=['T1'], inplace=True)
    bad = query.copy()
    bad.obs['T1_state'] = 'x'
    before = bad.obs.copy()
    with pytest.raises(ValueError):
        _ct(bad, reference, support, celltypes=['T1', 'Other'])
    pd.testing.assert_frame_equal(bad.obs, before)


def test_celltype_subclusters_wrapped_and_method(query, reference, support):
    import inspect
    from sctidy.core.tidy_dict import sctidy_dict
    obj = sctidy_object(query.copy())
    before = query.obs.copy()
    res = _ct(obj, reference, support, celltypes=['T1', 'Other'])
    assert isinstance(res, sctidy_dict)
    assert all(isinstance(res[ct], sctidy_object) for ct in ('T1', 'Other'))
    pd.testing.assert_frame_equal(obj.adata.obs, before)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        res_m = obj.annotate_celltype_subclusters(
            reference=reference, support=support, celltypes=['T1', 'Other'], **KW_CT)
    assert list(res_m) == list(res)
    for ct in ('T1', 'Other'):
        pd.testing.assert_frame_equal(res_m[ct].adata.obs, res[ct].adata.obs)
        assert _record(res_m[ct])['similarity'].equals(_record(res[ct])['similarity'])
    for key in ('summary', 'annotations', 'resolution_summary', 'resolution_ari', 'cell_states'):
        pd.testing.assert_frame_equal(res_m[key], res[key])
    mod = list(inspect.signature(sctidy.annotate_celltype_subclusters).parameters)
    meth = list(inspect.signature(sctidy_object.annotate_celltype_subclusters).parameters)
    assert ['self'] + mod[1:] == meth


def test_celltype_subclusters_summary_tables(query, reference, support):
    res = _ct(query, reference, support, celltypes=['T1', 'Other'])
    summary = res['summary']
    assert list(summary.columns) == [
        'celltype', 'n_cells', 'selected_resolution', 'selected_column', 'n_clusters',
        'n_clusters_annotated', 'n_strong', 'n_moderate', 'n_weak', 'n_uncertain_cells',
        'median_margin', 'max_margin', 'states_called']
    assert list(summary['celltype']) == ['T1', 'Other']
    ann_parts, rsum_parts, ari_rows, state_parts = [], [], [], []
    rows = summary.set_index('celltype')
    for ct in ('T1', 'Other'):
        obj = res[ct]
        rec = _record(obj)
        selected = rec['selected_column']
        picked = rec['resolution_summary'].set_index('column').loc[selected]
        ann = rec['annotations'][selected]
        row = rows.loc[ct]
        assert row['n_cells'] == rec['n_cells']
        assert row['selected_resolution'] == rec['selected_resolution']
        assert row['selected_column'] == selected
        assert row['n_clusters'] == picked['n_clusters']
        assert row['n_clusters_annotated'] == len(ann)
        assert row['n_strong'] == picked['n_strong']
        assert row['n_moderate'] == picked['n_moderate']
        assert row['n_weak'] == picked['n_weak']
        obs = obj.adata.obs
        states = obs[rec['state_column']].astype(str)
        assert row['n_uncertain_cells'] == int((states == 'uncertain').sum())
        assert row['median_margin'] == picked['median_margin']
        assert row['max_margin'] == picked['max_margin']
        assert row['states_called'] == '; '.join(
            sorted(ann['similarity_call'].astype(str).unique()))
        part = ann.copy()
        part.insert(0, 'celltype', ct)
        ann_parts.append(part)
        rs = rec['resolution_summary'].copy()
        rs.insert(0, 'celltype', ct)
        rsum_parts.append(rs)
        ari = rec['ari_matrix']
        for i in range(len(ari)):
            for j in range(i, len(ari.columns)):
                ari_rows.append({'celltype': ct, 'column_a': ari.index[i],
                                 'column_b': ari.columns[j], 'ari': float(ari.iloc[i, j])})
        state_parts.append(pd.DataFrame({
            'celltype': ct,
            'sample_id': obs[rec['parameters']['sample_column']].astype(str),
            'subcluster': obs[rec['subcluster_column']].astype(str),
            'state': states,
            'score': obs[rec['score_column']].astype(float),
        }, index=obs.index.astype(str)))
    pd.testing.assert_frame_equal(res['annotations'], pd.concat(ann_parts))
    pd.testing.assert_frame_equal(res['resolution_summary'],
                                  pd.concat(rsum_parts, ignore_index=True))
    pd.testing.assert_frame_equal(
        res['resolution_ari'],
        pd.DataFrame(ari_rows, columns=['celltype', 'column_a', 'column_b', 'ari']))
    expected = pd.concat(state_parts).reindex(
        pd.Index(query.obs_names.astype(str), name='cell_id'))
    pd.testing.assert_frame_equal(res['cell_states'], expected)
    assert list(res['cell_states'].index) == list(query.obs_names.astype(str))
    assert res['cell_states']['celltype'].notna().all()


def test_celltype_subclusters_reserved_key_collision(query, reference, support):
    bad = query.copy()
    bad.obs['celltype'] = bad.obs['celltype'].replace({'Other': 'summary'})
    with pytest.raises(ValueError, match='reserved'):
        _ct(bad, reference, support, celltypes=['T1', 'summary'])


def test_celltype_subclusters_export():
    assert 'annotate_celltype_subclusters' in sctidy.__all__


def _fake_object(sim, ann, selected='res_0.5'):
    obj = sctidy_object(ad.AnnData(np.zeros((1, 1))))
    obj.adata.uns['sctidy'] = {'subcluster_annotation': {
        'similarity': sim, 'annotations': {selected: ann}, 'selected_column': selected}}
    return obj


def _fake_subcluster_result():
    from sctidy.core.tidy_dict import sctidy_dict
    rows = ['S1', 'S2', 'S3']
    cols = ['R1', 'R2', 'R3', 'R4', 'R5']
    t1 = pd.DataFrame([[0.90, 0.70, 0.10, 0.05, 0.20],
                       [0.80, 0.60, 0.15, 0.10, 0.30],
                       [0.85, 0.65, 0.05, 0.00, 0.25]], index=rows, columns=cols)
    t2 = pd.DataFrame([[0.10, 0.05, 0.60, 0.85, 0.20],
                       [0.05, 0.00, 0.70, 0.90, 0.25],
                       [0.15, 0.10, 0.55, 0.80, 0.30]], index=rows, columns=cols)
    ann1 = pd.DataFrame({'query_cell_type': rows, 'similarity_call': ['R1'] * 3,
                         'top2_ref_type': ['R2'] * 3})
    ann2 = pd.DataFrame({'query_cell_type': rows, 'similarity_call': ['R4'] * 3,
                         'top2_ref_type': ['R3'] * 3})
    res = sctidy_dict()
    res['T1'] = _fake_object(t1, ann1)
    res['T2'] = _fake_object(t2, ann2)
    return res


def _xlabels(ax):
    return [t.get_text() for t in ax.get_xticklabels()]


def _ylabels(ax):
    return [t.get_text() for t in ax.get_yticklabels()]


def test_plot_subcluster_similarity_figure_and_axes():
    import matplotlib
    from matplotlib.figure import Figure
    from matplotlib import pyplot as plt
    from sctidy.workflows.subcluster_annotation import plot_subcluster_similarity
    res = _fake_subcluster_result()
    fig = plot_subcluster_similarity(res, show=False)
    try:
        assert isinstance(fig, Figure)
        assert len(fig.axes) == 3
        fig2 = plot_subcluster_similarity(res, show=False, legend_position='none')
        try:
            assert len(fig2.axes) == 2
        finally:
            plt.close(fig2)
        assert not isinstance(fig, matplotlib.figure.SubFigure)
    finally:
        plt.close(fig)


def test_plot_subcluster_similarity_default_columns():
    from matplotlib import pyplot as plt
    from sctidy.workflows.subcluster_annotation import plot_subcluster_similarity
    res = _fake_subcluster_result()
    fig = plot_subcluster_similarity(res, show=False)
    try:
        fig.canvas.draw()
        assert _xlabels(fig.axes[0]) == ['R1', 'R2']
        assert _xlabels(fig.axes[1]) == ['R4', 'R3']
        for ax in fig.axes[:2]:
            assert 'R5' not in _xlabels(ax)
        assert _ylabels(fig.axes[0]) == ['S1', 'S2', 'S3']
        assert _ylabels(fig.axes[1]) == ['S1', 'S2', 'S3']
        assert [ax.get_title() for ax in fig.axes[:2]] == ['T1', 'T2']
    finally:
        plt.close(fig)


@pytest.mark.parametrize('celltypes', [['T1', 'T1'], ['X'], [], 'T1'])
def test_plot_subcluster_similarity_bad_celltypes(celltypes):
    from sctidy.workflows.subcluster_annotation import plot_subcluster_similarity
    with pytest.raises(ValueError):
        plot_subcluster_similarity(_fake_subcluster_result(), celltypes=celltypes, show=False)


def test_plot_subcluster_similarity_single_celltype():
    from matplotlib import pyplot as plt
    from sctidy.workflows.subcluster_annotation import plot_subcluster_similarity
    fig = plot_subcluster_similarity(_fake_subcluster_result(), celltypes=['T2'], show=False)
    try:
        assert len(fig.axes) == 2
        fig.canvas.draw()
        assert _xlabels(fig.axes[0]) == ['R4', 'R3']
    finally:
        plt.close(fig)


def test_plot_subcluster_similarity_reference_types():
    from matplotlib import pyplot as plt
    from sctidy.workflows.subcluster_annotation import plot_subcluster_similarity
    res = _fake_subcluster_result()
    fig = plot_subcluster_similarity(res, reference_types=['R5', 'R1'], show=False)
    try:
        fig.canvas.draw()
        assert _xlabels(fig.axes[0]) == ['R5', 'R1']
        assert _xlabels(fig.axes[1]) == ['R5', 'R1']
    finally:
        plt.close(fig)
    fig = plot_subcluster_similarity(
        res, reference_types={'T1': ['R1'], 'T2': ['R3', 'R5']}, show=False)
    try:
        fig.canvas.draw()
        assert _xlabels(fig.axes[0]) == ['R1']
        assert _xlabels(fig.axes[1]) == ['R3', 'R5']
    finally:
        plt.close(fig)
    for bad in ({'T1': ['R1']}, {'X': ['R1']}, {'T1': ['R9']}, [], ['R1', 'R1'], 'R1'):
        with pytest.raises(ValueError):
            plot_subcluster_similarity(res, reference_types=bad, show=False)


def test_plot_subcluster_similarity_ncol():
    from matplotlib import pyplot as plt
    from sctidy.workflows.subcluster_annotation import plot_subcluster_similarity
    res = _fake_subcluster_result()
    fig = plot_subcluster_similarity(res, ncol=1, show=False)
    try:
        assert len(fig.axes) == 3
    finally:
        plt.close(fig)
    for bad in (0, True, 'a'):
        with pytest.raises(ValueError):
            plot_subcluster_similarity(res, ncol=bad, show=False)


def test_plot_subcluster_similarity_annotate_and_highlight():
    import re
    from matplotlib import pyplot as plt
    from sctidy.workflows.subcluster_annotation import plot_subcluster_similarity
    res = _fake_subcluster_result()
    fig = plot_subcluster_similarity(res, annotate=False, show=False)
    try:
        texts = [t.get_text() for ax in fig.axes[:2] for t in ax.texts]
        assert not any(re.match(r'^\d+\.\d{2}$', t) for t in texts)
    finally:
        plt.close(fig)
    for bad in ({'annotate': 'yes'}, {'highlight_best': 'yes'}):
        with pytest.raises(ValueError):
            plot_subcluster_similarity(res, show=False, **bad)
    fig = plot_subcluster_similarity(res, show=False)
    try:
        boxes = 0
        for ax in fig.axes[:2]:
            for patch in ax.patches:
                if patch.get_fill():
                    continue
                r, g, b = patch.get_edgecolor()[:3]
                if max(r, g, b) < 0.05 and abs(patch.get_linewidth() - 1.8) < 1e-6:
                    boxes += 1
        assert boxes == 6
    finally:
        plt.close(fig)
    fig = plot_subcluster_similarity(res, highlight_best=False, show=False)
    try:
        assert not any(not p.get_fill() for ax in fig.axes[:2] for p in ax.patches)
    finally:
        plt.close(fig)


def test_plot_subcluster_similarity_save(tmp_path):
    from matplotlib import pyplot as plt
    from sctidy.workflows.subcluster_annotation import plot_subcluster_similarity
    target = tmp_path / 'sub.png'
    fig = plot_subcluster_similarity(_fake_subcluster_result(), save=str(target), show=False)
    plt.close(fig)
    assert target.exists() and target.stat().st_size > 0
    with pytest.raises(Exception):
        plot_subcluster_similarity(_fake_subcluster_result(), save='x.xyz', show=False)


def test_plot_subcluster_similarity_does_not_modify_input():
    from pandas.testing import assert_frame_equal
    from matplotlib import pyplot as plt
    from sctidy.workflows.subcluster_annotation import plot_subcluster_similarity
    res = _fake_subcluster_result()
    before = {ct: (_record(obj)['similarity'].copy(),
                   _record(obj)['annotations']['res_0.5'].copy())
              for ct, obj in res.items()}
    keys = set(res)
    fig = plot_subcluster_similarity(res, show=False)
    plt.close(fig)
    assert set(res) == keys
    for ct, (sim, ann) in before.items():
        assert_frame_equal(_record(res[ct])['similarity'], sim)
        assert_frame_equal(_record(res[ct])['annotations']['res_0.5'], ann)


def test_plot_subcluster_similarity_bad_result():
    from sctidy.workflows.subcluster_annotation import plot_subcluster_similarity
    res = _fake_subcluster_result()
    df = _record(res['T1'])['similarity']
    ann = _record(res['T1'])['annotations']['res_0.5']
    dup = df.copy()
    dup.columns = ['R1', 'R1', 'R2', 'R3', 'R4']

    def _with_record(record):
        obj = sctidy_object(ad.AnnData(np.zeros((1, 1))))
        obj.adata.uns['sctidy'] = {'subcluster_annotation': record}
        return {'T1': obj}

    no_record = sctidy_object(ad.AnnData(np.zeros((1, 1))))
    bad = [
        {}, [], 'x',
        {'T1': no_record}, {'T1': 5}, {1: res['T1']},
        _with_record({'similarity': df, 'annotations': {'res_0.5': ann}}),
        _with_record({'similarity': df, 'selected_column': 'res_0.5'}),
        _with_record({'similarity': df, 'annotations': {'res_0.5': ann},
                      'selected_column': 'missing'}),
        _with_record({'similarity': df, 'annotations': {'res_0.5': ann.drop(columns=['top2_ref_type'])},
                      'selected_column': 'res_0.5'}),
        _with_record({'similarity': df, 'annotations': 'x', 'selected_column': 'res_0.5'}),
        _with_record({'similarity': dup, 'annotations': {'res_0.5': ann},
                      'selected_column': 'res_0.5'}),
        _with_record({'annotations': {'res_0.5': ann}, 'selected_column': 'res_0.5'}),
    ]
    bad.append({'summary': pd.DataFrame({'celltype': ['T1']})})
    for value in bad:
        with pytest.raises(ValueError):
            plot_subcluster_similarity(value, show=False)


def test_plot_subcluster_similarity_real_result(query, reference, support):
    from matplotlib import pyplot as plt
    from sctidy.workflows.subcluster_annotation import plot_subcluster_similarity
    res = _ct(query, reference, support, celltypes=['T1', 'Other'])
    fig = plot_subcluster_similarity(res, show=False)
    try:
        assert len(fig.axes) == 3
        fig.canvas.draw()
        assert [ax.get_title() for ax in fig.axes[:2]] == ['T1', 'Other']
        for ct, ax in zip(('T1', 'Other'), fig.axes[:2]):
            sim = _record(res[ct])['similarity']
            assert _ylabels(ax) == [str(r) for r in sim.index]
            assert set(_xlabels(ax)) <= set(sim.columns)
    finally:
        plt.close(fig)


def test_plot_subcluster_similarity_exported():
    assert 'plot_subcluster_similarity' in sctidy.__all__
