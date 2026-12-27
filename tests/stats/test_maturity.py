"""estimate_maturity on synthetic age gradients (no R; R oracles in test_maturity_r_oracle.py).

Synthetic data: genes with log-linear trends in age (per cell type), dataset-specific gene
offsets, Poisson counts. Passing here shows the method recovers a planted gradient; it says
nothing about real reference data.
"""
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from sctidy.stats.maturity import (estimate_maturity, sample_clock_sensitivity, _combine_rho,
                                   _consistency, _strip_gene_versions, _parse_ages)

TYPES = ('A', 'B')


def test_combine_rho_returns_none_when_no_dataset_is_eligible():
    # Batch a has only three donors; batch b has four but only two distinct ages.
    ages = np.array([1, 2, 3, 1, 1, 2, 2])
    batches = np.repeat(['a', 'b'], [3, 4])
    blocks = ages[:, None]

    combined, count, agreement = _combine_rho(blocks, ages, batches, 1)

    assert (combined, count, agreement) == (None, 0, None)


def test_combine_rho_weights_only_defined_correlations_per_gene():
    ages = np.r_[1:5, 1:6]
    batches = np.repeat(['a', 'b'], [4, 5])
    # Spearman rho in a: 0.8, 0.8, undefined, 0; in b: undefined, -0.9, undefined, 0.9.
    blocks = np.column_stack([
        [1, 2, 4, 3, 0, 0, 0, 0, 0],
        [1, 2, 4, 3, 5, 4, 3, 1, 2],
        np.ones(9),
        [2, 4, 1, 3, 1, 2, 3, 5, 4],
    ])
    combined, count, agreement = _combine_rho(blocks, ages, batches, 4)

    assert count == 2
    both = np.tanh((np.arctanh(0.8) + 2 * np.arctanh(-0.9)) / 3)
    with_zero = np.tanh(2 * np.arctanh(0.9) / 3)
    np.testing.assert_allclose(combined, [0.8, both, np.nan, with_zero])
    np.testing.assert_allclose(agreement, [1, 0.5, np.nan, 1])


def _cells(rng, base, slope, age, offset, n):
    mu = np.exp(base + slope * (age - 90) + offset)
    mu = mu / mu.sum() * 3000
    return rng.poisson(np.outer(rng.lognormal(0, 0.3, n), mu))


def _make(seed=1, query_ages=(60, 90, 120), n_genes=600, n_age=60, cells=25, datasets=3, donors=5):
    rng = np.random.default_rng(seed)
    genes = [f'G{i}' for i in range(n_genes)]
    base = rng.normal(0, 1.2, n_genes) - 0.5
    slope = {}
    for t in TYPES:
        s = np.zeros(n_genes)
        idx = rng.choice(n_genes, 2 * n_age, replace=False)
        s[idx[:n_age]] = rng.uniform(0.015, 0.03, n_age)
        s[idx[n_age:]] = -rng.uniform(0.015, 0.03, n_age)
        slope[t] = s
    blocks, obs = [], []
    for d in range(datasets):
        offset = rng.normal(0, 0.3, n_genes)
        for k, age in enumerate(np.linspace(50, 130, donors) + rng.uniform(-4, 4, donors)):
            for t in TYPES:
                blocks.append(_cells(rng, base, slope[t], age, offset, cells))
                obs += [{'dataset': f'D{d}', 'donor': f'd{k}', 'age': round(float(age), 1), 'cell_type': t}] * cells
    ref = ad.AnnData(sparse.csr_matrix(np.vstack(blocks)), obs=pd.DataFrame(obs),
                     var=pd.DataFrame(index=genes))
    ref.obs_names = [f'r{i}' for i in range(ref.n_obs)]
    offset = rng.normal(0, 0.3, n_genes)
    blocks, obs = [], []
    for k, age in enumerate(query_ages):
        for t in TYPES:
            blocks.append(_cells(rng, base, slope[t], age, offset, cells))
            obs += [{'sample': f's{k}', 'cell_type': t}] * cells
    query = ad.AnnData(sparse.csr_matrix(np.vstack(blocks)), obs=pd.DataFrame(obs),
                       var=pd.DataFrame(index=genes))
    query.obs_names = [f'q{i}' for i in range(query.n_obs)]
    return query, ref, slope, genes


REF_ARGS = dict(source='X', sample_column='sample', cell_type_column='cell_type', reference_source='X',
                reference_age_column='age', reference_donor_column='donor', reference_batch_column='dataset',
                reference_cell_type_column='cell_type', exclude_genes=None, n_bootstrap=20)


@pytest.fixture(scope='module')
def synthetic():
    return _make()


@pytest.fixture(scope='module')
def reference_result(synthetic):
    query, ref, _, _ = synthetic
    return estimate_maturity(query, reference=ref, **REF_ARGS)


def test_reference_mode_recovers_planted_age(synthetic, reference_result):
    _, _, slope, genes = synthetic
    est = reference_result['estimates']
    truth = est['sample'].map({'s0': 60, 's1': 90, 's2': 120})
    assert (est['age'] - truth).abs().max() < 15
    # the index orders samples like the ages
    for t in TYPES:
        part = est[est.cell_type == t].sort_values('sample')
        assert part['index'].is_monotonic_increasing
        assert part['age'].is_monotonic_increasing
    # the clock's weight sits on planted genes of the right direction
    sig = reference_result['signatures']
    position = {g: i for i, g in enumerate(genes)}
    for t in TYPES:
        part = sig[sig.cell_type == t]
        s = slope[t][part.gene.map(position).to_numpy()]
        w = part.weight.to_numpy()
        assert np.abs(w)[np.sign(s) == np.sign(w)].sum() / np.abs(w).sum() > 0.9
    cal = reference_result['calibration']
    assert set(cal.cell_type) == set(TYPES)
    assert (cal.validation_basis == 'dataset').all()
    assert (cal.mae < 15).all() and (cal.mae < cal.baseline_mae / 2).all()
    assert (cal.n_clock_genes > 0).all() and (cal.n_clock_genes <= cal.n_candidate_genes).all()
    assert (est.age_low < est.age).all() and (est.age_high > est.age).all()
    val = reference_result['validation']
    assert set(val.held_out) == {'D0', 'D1', 'D2'} and len(val) == 30


def test_result_containers(reference_result):
    res = reference_result
    assert list(res) == ['estimates', 'signatures', 'calibration', 'validation', 'consistency',
                         'query', 'summary', 'mapping', 'markers', 'sensitivity']
    assert res['mapping'] is None and res['markers'] is None and res['sensitivity'] is None
    query = res['query']
    obs = query.obs
    for column in ('maturity_index', 'maturity_age', 'maturity_age_low', 'maturity_age_high'):
        assert column in obs
    est = res['estimates'].set_index(['sample', 'cell_type'])
    cell = obs.iloc[0]
    assert cell['maturity_age'] == est.loc[(cell['sample'], cell['cell_type']), 'age']
    assert 'maturity' in query.uns['sctidy']['maturity']
    sig = res['signatures']
    assert list(sig.columns) == ['cell_type', 'stage', 'stage_value', 'sign', 'gene', 'present', 'weight',
                                 'reference_rho']
    assert ((sig.weight > 0) == (sig.stage == 'late')).all() and sig.weight.ne(0).all()
    assert (np.sign(sig.reference_rho) == np.sign(sig.weight)).mean() > 0.95
    val = res['validation']
    np.testing.assert_allclose(val['error'], val['age_estimate'] - val['age'])
    cons = res['consistency']
    assert set(cons) == {'pairs', 'samples'}
    assert len(cons['pairs']) == 3 and set(cons['samples']['sample']) == {'s0', 's1', 's2'}


def test_consistency_invalid_widths():
    estimates = pd.DataFrame({
        'sample': ['mixed'] * 4 + ['one'] * 2 + ['none'] * 2,
        'cell_type': list('ABCDABAB'),
        'age': [10, 16, 30, 40, 10, 20, 10, 20],
        'age_low': [9, 14, 30, np.nan, 9, 21, 10, 19],
        'age_high': [11, 18, 30, np.nan, 11, 19, 10, np.inf],
    })
    result = _consistency(estimates)
    samples = result['samples'].set_index('sample')
    assert samples.loc['mixed', 'age'] == pytest.approx(12)
    assert samples.loc['mixed', 'age_weighted_sd'] == pytest.approx(np.sqrt(8))
    assert samples.loc['one', 'age'] == 10
    assert samples.loc['none', 'age'] == 15
    assert samples.loc[['one', 'none'], 'age_weighted_sd'].isna().all()
    pairs = result['pairs']
    missing = pairs.loc[(pairs.cell_type_2 == 'D') | (pairs['sample'] == 'none'), 'beyond_intervals']
    assert missing.tolist() == [None] * 4
    assert samples.loc['none', 'n_pairs_beyond_intervals'] == 0


def test_input_not_modified(synthetic):
    query, ref, _, _ = synthetic
    before_q, before_r = query.copy(), ref.copy()
    estimate_maturity(query, reference=ref, **REF_ARGS)
    for a, b in ((query, before_q), (ref, before_r)):
        assert (a.X != b.X).nnz == 0
        pd.testing.assert_frame_equal(a.obs, b.obs)
        assert set(a.uns) == set(b.uns)


def test_signatures_only_index(synthetic, reference_result):
    query, _, _, _ = synthetic
    table = reference_result['signatures']
    res = estimate_maturity(query, signatures=table[table.cell_type == 'A'][['gene', 'stage']],
                            source='X', sample_column='sample', cell_type_column='cell_type', n_bootstrap=20)
    est = res['estimates']
    assert res['calibration'] is None and res['validation'] is None and res['consistency'] is None
    assert 'age' not in est
    assert est['index'].notna().all()       # flat signatures apply to every cell type
    # (type B's planted trends are independent of A's, so only A is ordered)
    assert est[est.cell_type == 'A'].sort_values('sample')['index'].is_monotonic_increasing
    a = est[est.cell_type == 'A'].sort_values('sample')
    assert list(a.dominant_stage) == ['early', 'early', 'late'] or a['index'].iloc[0] < 0 < a['index'].iloc[-1]
    np.testing.assert_allclose(a['index'], a['score_late'] - a['score_early'])
    assert 'maturity_index' in res['query'].obs and 'maturity_age' not in res['query'].obs


def test_signature_formats_agree(synthetic, reference_result):
    query, _, _, _ = synthetic
    table = reference_result['signatures']
    part = table[table.cell_type == 'A']
    early, late = list(part.gene[part.stage == 'early']), list(part.gene[part.stage == 'late'])
    common = dict(source='X', sample_column='sample', cell_type_column='cell_type', n_bootstrap=20)
    staged = estimate_maturity(query, signatures={'early': early, 'late': late}, **common)['estimates']
    signed = estimate_maturity(query, signatures={'m': [g + '+' for g in late] + [g + '-' for g in early]},
                               **common)['estimates']
    nested = estimate_maturity(query, signatures={'A': {'early': early, 'late': late}}, **common)['estimates']
    numeric = estimate_maturity(query, signatures={10: early, 20: late}, **common)['estimates']
    # numeric stages keep the set order -> same random sets -> identical z; the signed set
    # draws its random sets in another order (+ genes first), so z agrees only closely
    np.testing.assert_allclose(staged['index'], numeric['index'])
    assert np.corrcoef(staged['index'], signed['index'])[0, 1] > 0.97
    # stage_value orders the stages even when the table lists late genes first
    flipped = estimate_maturity(query, signatures=part.iloc[::-1][['gene', 'stage', 'stage_value']],
                                **common)['estimates']
    assert np.corrcoef(staged['index'], flipped['index'])[0, 1] > 0.97
    a = nested[nested.cell_type == 'A']
    np.testing.assert_allclose(a['index'], staged.loc[staged.cell_type == 'A', 'index'])
    assert nested.loc[nested.cell_type == 'B', 'index'].isna().all()


def test_signatures_with_reference_and_round_trip(synthetic, reference_result):
    query, ref, _, _ = synthetic
    table = reference_result['signatures']
    res = estimate_maturity(query, signatures=table, reference=ref, **REF_ARGS)
    # the clock is refitted on the signature genes only: ages stay close
    assert (res['estimates']['age'] - reference_result['estimates']['age']).abs().max() < 10
    assert res['signatures']['weight'].notna().all()
    assert res['query'].uns['sctidy']['maturity']['maturity']['parameters']['mode'] == 'signatures+reference'


def test_constant_reference_gene_signature_round_trip(synthetic):
    query, ref, _, _ = synthetic
    ref = ref.copy()
    # Fixed library size: G0 is constant even after CPM normalization. G1 swaps
    # the last two age ranks in each five-donor dataset, giving Spearman rho 0.9.
    counts = np.zeros(ref.shape, dtype=int)
    counts[:, 0] = 10
    counts[:, 1] = ref.obs['donor'].map(dict(zip(['d0', 'd1', 'd2', 'd3', 'd4'], [1, 2, 3, 5, 4])))
    counts[:, 2] = 10 - counts[:, 1]
    ref.X = sparse.csr_matrix(counts)
    signatures = {'early': ['G0', 'G2'], 'late': ['G1']}
    first = estimate_maturity(query, reference=ref, signatures=signatures, **REF_ARGS)['signatures']
    second = estimate_maturity(query, reference=ref, signatures=first, **REF_ARGS)['signatures']
    for table in (first, second):
        rho = table.pivot(index='cell_type', columns='gene', values='reference_rho')
        assert set(rho.index) == set(TYPES)
        assert rho['G0'].isna().all()
        np.testing.assert_allclose(rho['G1'], 0.9)
        np.testing.assert_allclose(rho['G2'], -0.9)


def test_three_stages_weighted_index(synthetic, reference_result):
    query, _, _, _ = synthetic
    table = reference_result['signatures']
    part = table[table.cell_type == 'A']
    early, late = list(part.gene[part.stage == 'early']), list(part.gene[part.stage == 'late'])
    half = len(early) // 2
    res = estimate_maturity(query, signatures={'early': early[:half], 'mid': early[half:], 'late': late},
                            source='X', sample_column='sample', cell_type_column='cell_type', n_bootstrap=20)
    est = res['estimates']
    assert {'score_early', 'score_mid', 'score_late'} <= set(est)
    a = est[est.cell_type == 'A']
    assert a['index'].between(0, 2).all() and a['index'].is_monotonic_increasing


def test_extrapolated_flag():
    query, ref, _, _ = _make(seed=3, query_ages=(20, 90))
    res = estimate_maturity(query, reference=ref, **REF_ARGS)
    est = res['estimates'].set_index(['sample', 'cell_type'])
    young = est.loc['s0']
    assert young['extrapolated'].all()
    assert (young['age'] <= res['calibration']['age_min'].max() + 1).all()
    assert not est.loc['s1', 'extrapolated'].any()


def test_low_information_warning(synthetic, monkeypatch):
    import sctidy.stats.maturity as maturity
    query, ref, _, _ = synthetic
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        estimate_maturity(query, reference=ref, **REF_ARGS)
    assert not [w for w in caught if 'carry little information' in str(w.message)]
    # a gain threshold of 100% turns every informative clock into a warning
    monkeypatch.setattr(maturity, '_MIN_GAIN', 1.0)
    with pytest.warns(UserWarning, match="cell type 'A': held-out MAE .* carry little information"):
        estimate_maturity(query, reference=ref, **REF_ARGS)


def test_without_sample_or_cell_type_columns(synthetic):
    query, ref, _, _ = synthetic
    args = {k: v for k, v in REF_ARGS.items() if k not in ('sample_column', 'cell_type_column',
                                                            'reference_cell_type_column')}
    one = query[query.obs['sample'] == 's1'].copy()
    one_ref = ref[ref.obs.cell_type == 'A'].copy()
    res = estimate_maturity(one, reference=one_ref, **args)
    est = res['estimates']
    assert list(est['sample']) == ['all'] and list(est['cell_type']) == ['all']
    assert abs(est['age'].iloc[0] - 90) < 20
    assert res['consistency'] is None


def test_cell_type_map_and_missing_reference_type(synthetic):
    query, ref, _, _ = synthetic
    q = query.copy()
    q.obs['cell_type'] = q.obs['cell_type'].map({'A': 'alpha', 'B': 'beta'})
    with pytest.warns(UserWarning, match='without reference units'):
        res = estimate_maturity(q, reference=ref, cell_type_map={'alpha': 'A'}, **REF_ARGS)
    est = res['estimates']
    assert est.loc[est.cell_type == 'alpha', 'age'].notna().all()
    assert est.loc[est.cell_type == 'beta', 'age'].isna().all()
    assert (est.loc[est.cell_type == 'alpha', 'reference_cell_type'] == 'A').all()


def test_celltypes_restricts_query_cells(synthetic):
    query, ref, _, _ = synthetic
    sub = query[query.obs['cell_type'] == 'A'].copy()
    full = estimate_maturity(query, reference=ref, celltypes=['A'], **REF_ARGS)
    manual = estimate_maturity(sub, reference=ref, **REF_ARGS)
    assert full['query'].n_obs == sub.n_obs
    pd.testing.assert_frame_equal(full['estimates'], manual['estimates'])
    assert set(full['estimates']['cell_type']) == {'A'}
    params = full['query'].uns['sctidy']['maturity']['maturity']['parameters']
    assert params['celltypes'] == ['A']
    both = estimate_maturity(query, reference=ref, celltypes=('A',), level='both', **REF_ARGS)
    manual_both = estimate_maturity(sub, reference=ref, level='both', **REF_ARGS)
    for k in ('estimates', 'signatures', 'calibration', 'validation'):
        pd.testing.assert_frame_equal(both[k], manual_both[k])
        pd.testing.assert_frame_equal(both['sample_level'][k], manual_both['sample_level'][k])
    sample = both['sample_level']['estimates']
    assert (sample['n_cells'] == 25).all()
    all_types = estimate_maturity(query, reference=ref, celltypes=('A', 'B'), **REF_ARGS)
    default = estimate_maturity(query, reference=ref, **REF_ARGS)
    pd.testing.assert_frame_equal(all_types['estimates'], default['estimates'])


def test_celltypes_errors(synthetic):
    query, ref, _, _ = synthetic
    sig = {'m': ['G0', 'G1', 'G2']}
    with pytest.raises(ValueError, match='celltypes needs cell_type_column'):
        estimate_maturity(query, signatures=sig, source='X', sample_column='sample',
                          celltypes=['A'])
    with pytest.raises(ValueError, match='not found'):
        estimate_maturity(query, reference=ref, celltypes=['Z'], **REF_ARGS)
    with pytest.raises(ValueError, match='nonempty sequence'):
        estimate_maturity(query, reference=ref, celltypes=[], **REF_ARGS)
    with pytest.raises(ValueError, match='nonempty sequence'):
        estimate_maturity(query, reference=ref, celltypes=['A', 'A'], **REF_ARGS)
    with pytest.raises(ValueError, match='nonempty sequence'):
        estimate_maturity(query, reference=ref, celltypes='A', **REF_ARGS)
    with pytest.raises(ValueError, match='nonempty sequence'):
        estimate_maturity(query, reference=ref, celltypes={'A': 1}, **REF_ARGS)
    with pytest.raises(ValueError, match='nonempty sequence'):
        estimate_maturity(query, reference=ref, celltypes=['A', 1], **REF_ARGS)


def test_min_reference_cells(synthetic):
    query, ref, _, _ = synthetic
    default = estimate_maturity(query, reference=ref, **REF_ARGS)
    params = default['query'].uns['sctidy']['maturity']['maturity']['parameters']
    assert params['min_reference_cells'] == 20
    ok = estimate_maturity(query, reference=ref, min_cells=5, min_reference_cells=25, **REF_ARGS)
    pd.testing.assert_frame_equal(ok['estimates'], default['estimates'])
    params = ok['query'].uns['sctidy']['maturity']['maturity']['parameters']
    assert params['min_cells'] == 5 and params['min_reference_cells'] == 25
    with pytest.raises(ValueError, match=r'no reference .*has >= 30 cells'):
        estimate_maturity(query, reference=ref, min_cells=5, min_reference_cells=30, **REF_ARGS)
    with pytest.raises(ValueError, match=r'no query .*has >= 30 cells'):
        estimate_maturity(query, reference=ref, min_cells=30, min_reference_cells=1, **REF_ARGS)
    for bad in (0, True, 1.5, 'a'):
        with pytest.raises(ValueError, match='min_reference_cells'):
            estimate_maturity(query, reference=ref, min_reference_cells=bad, **REF_ARGS)


def test_sample_clock_sensitivity_min_reference_cells(synthetic):
    query, ref, _, _ = synthetic
    base = _sensitivity(query, ref, {'A': 'A', 'B': 'B'})
    ok = _sensitivity(query, ref, {'A': 'A', 'B': 'B'}, min_cells=5, min_reference_cells=50)
    np.testing.assert_allclose(ok['estimates']['age'], base['estimates']['age'])
    with pytest.raises(ValueError, match=r'no reference .*has >= 60 cells'):
        _sensitivity(query, ref, {'A': 'A', 'B': 'B'}, min_cells=5, min_reference_cells=60)


def test_leave_one_donor_out_with_two_datasets():
    query, ref, _, _ = _make(seed=4, datasets=2, donors=6)
    res = estimate_maturity(query, reference=ref, **REF_ARGS)
    assert (res['calibration']['validation_basis'] == 'donor').all()
    assert len(res['validation']) == 24


def test_ensembl_versions_and_week_day_ages():
    assert list(_strip_gene_versions(['ENSG00000141510.18', 'ENSMUSG00000059552.4', 'TP53', 'X.1'])) == [
        'ENSG00000141510', 'ENSMUSG00000059552', 'TP53', 'X.1']
    ages = _parse_ages(pd.Series(['12+3', '7+0', '80']), 'days', 'age')
    np.testing.assert_allclose(ages, [87, 49, 80])
    np.testing.assert_allclose(_parse_ages(pd.Series(['12+3']), 'weeks', 'age'), [12 + 3 / 7])
    with pytest.raises(ValueError, match='age_unit'):
        _parse_ages(pd.Series(['12+3']), 'months', 'age')
    with pytest.raises(ValueError, match='cannot read age'):
        _parse_ages(pd.Series(['twelve']), 'days', 'age')


def test_versioned_query_ids_match_reference(synthetic):
    query, ref, _, _ = synthetic
    ref = ref.copy()
    ref.var_names = [f'ENSG{i:011d}' for i in range(ref.n_vars)]
    q = query.copy()
    q.var_names = [f'ENSG{i:011d}.7' for i in range(q.n_vars)]
    res = estimate_maturity(q, reference=ref, **REF_ARGS)
    assert res['estimates']['age'].notna().all()
    assert not res['signatures']['gene'].str.contains(r'\.').any()


def test_errors(synthetic):
    query, ref, _, _ = synthetic
    with pytest.raises(ValueError, match='signatures, reference or both'):
        estimate_maturity(query, source='X')
    with pytest.raises(ValueError, match='need reference'):
        estimate_maturity(query, signatures={'m': ['G1', 'G2']}, source='X', reference_age_column='age')
    with pytest.raises(ValueError, match='update_gene_symbols'):
        estimate_maturity(query, signatures={'m': ['G1', 'NOPE1', 'NOPE2', 'NOPE3']}, source='X')
    with pytest.raises(ValueError, match='reference_age_column is required'):
        estimate_maturity(query, reference=ref, source='X', reference_source='X', reference_donor_column='donor')
    with pytest.raises(ValueError, match='together'):
        estimate_maturity(query, reference=ref, source='X', reference_source='X', reference_age_column='age',
                          reference_donor_column='donor', cell_type_column='cell_type')
    with pytest.raises(ValueError, match='more than one stage'):
        estimate_maturity(query, signatures={'early': ['G1', 'G2'], 'late': ['G2', 'G3']}, source='X')
    with pytest.raises(ValueError, match='one number per stage'):
        estimate_maturity(query, signatures=pd.DataFrame({'gene': ['G1', 'G2'], 'stage': ['a', 'a'],
                                                          'stage_value': [0, 1]}), source='X')
    with pytest.raises(ValueError, match='no query sample'):
        estimate_maturity(query, signatures={'m': ['G1', 'G2']}, source='X', min_cells=10_000)
    bad = ref.copy()
    bad.obs.loc[bad.obs_names[0], 'age'] = 1.0
    with pytest.raises(ValueError, match='single age'):
        estimate_maturity(query, reference=bad, **REF_ARGS)
    other = ref.copy()
    other.var_names = [f'X{i}' for i in range(other.n_vars)]
    with pytest.raises(ValueError, match='share no gene'):
        estimate_maturity(query, reference=other, **REF_ARGS)
    floats = query.copy()
    floats.X = floats.X.astype(float) * 0.5
    with pytest.raises(ValueError, match='integers'):
        estimate_maturity(floats, signatures={'m': ['G1', 'G2']}, source='X')


def test_overwrite(synthetic):
    query, _, _, _ = synthetic
    first = estimate_maturity(query, signatures={'m': ['G1', 'G2', 'G3']}, source='X', n_bootstrap=5)['query']
    with pytest.raises(ValueError, match='overwrite=True'):
        estimate_maturity(first, signatures={'m': ['G1', 'G2', 'G3']}, source='X', n_bootstrap=5)
    again = estimate_maturity(first, signatures={'m': ['G4', 'G5', 'G6']}, source='X', n_bootstrap=5,
                              overwrite=True)['query']
    assert not np.allclose(again.obs['maturity_index'], first.obs['maturity_index'])
    other = estimate_maturity(first, signatures={'m': ['G4', 'G5', 'G6']}, source='X', n_bootstrap=5,
                              key_added='m2')['query']
    assert {'maturity_index', 'm2_index'} <= set(other.obs)


def test_reproducible_with_seed(synthetic):
    query, ref, _, _ = synthetic
    a = estimate_maturity(query, reference=ref, **REF_ARGS)['estimates']
    b = estimate_maturity(query, reference=ref, **REF_ARGS)['estimates']
    pd.testing.assert_frame_equal(a, b)


# ---------------------------------------------------------------- level argument
def test_level_default_unchanged(synthetic, reference_result):
    query, ref, _, _ = synthetic
    default = estimate_maturity(query, reference=ref, **REF_ARGS)
    cell = estimate_maturity(query, reference=ref, level='cell_type', **REF_ARGS)
    assert 'sample_level' not in default
    pd.testing.assert_frame_equal(default['estimates'], cell['estimates'])
    assert default['consistency'] is not None
    params = default['query'].uns['sctidy']['maturity']['maturity']['parameters']
    assert params['level'] == 'cell_type'


def test_level_sample_recovers_planted_ages(synthetic):
    query, ref, _, _ = synthetic
    res = estimate_maturity(query, reference=ref, level='sample', **REF_ARGS)
    est = res['estimates']
    assert len(est) == 3
    assert set(est['sample']) == {'s0', 's1', 's2'}
    assert (est['cell_type'] == 'all').all()
    assert res['consistency'] is None
    obs = res['query'].obs
    for column in ('maturity_index', 'maturity_age', 'maturity_age_low', 'maturity_age_high'):
        assert column in obs
    truth = est['sample'].map({'s0': 60, 's1': 90, 's2': 120})
    assert (est['age'] - truth).abs().max() < 15
    assert est.set_index('sample').loc[['s0', 's1', 's2'], 'age'].corr(
        pd.Series({'s0': 60, 's1': 90, 's2': 120}), method='spearman') == 1.0
    params = res['query'].uns['sctidy']['maturity']['maturity']['parameters']
    assert params['level'] == 'sample'


def test_level_sample_treats_missing_cell_types_as_sample_cells(synthetic):
    query, ref, _, _ = synthetic
    nan_query = query.copy()
    is_s0 = (nan_query.obs['sample'] == 's0').to_numpy()
    nan_mask = np.zeros(nan_query.n_obs, dtype=bool)
    for t in TYPES:
        idx = np.flatnonzero(is_s0 & (nan_query.obs['cell_type'] == t).to_numpy())
        nan_mask[idx[::3]] = True
    n_nan = int(nan_mask.sum())
    assert n_nan > 0
    not_nan = nan_query.obs['cell_type'].astype(object).copy()
    not_nan[nan_mask] = np.nan
    nan_query.obs['cell_type'] = not_nan

    clean = estimate_maturity(query, reference=ref, level='sample', **REF_ARGS)
    dirty = estimate_maturity(nan_query, reference=ref, level='sample', **REF_ARGS)
    for key in ('estimates', 'signatures', 'calibration', 'validation'):
        pd.testing.assert_frame_equal(clean[key], dirty[key])
    row = dirty['estimates'].set_index('sample').loc['s0']
    assert row['n_cells'] == int(is_s0.sum())

    args = {**REF_ARGS, 'min_cells': 5}
    by_type = estimate_maturity(nan_query, reference=ref, level='cell_type', **args)
    est = by_type['estimates']
    s0 = est[est['sample'] == 's0']
    assert int(s0['n_cells'].sum()) == int(is_s0.sum() - n_nan)


def test_level_both_matches_separate_runs(synthetic):
    query, ref, _, _ = synthetic
    cell = estimate_maturity(query, reference=ref, level='cell_type', **REF_ARGS)
    sample = estimate_maturity(query, reference=ref, level='sample', **REF_ARGS)
    both = estimate_maturity(query, reference=ref, level='both', **REF_ARGS)
    assert 'sample_level' in both
    assert set(both['sample_level']) == {'estimates', 'signatures', 'calibration', 'validation'}
    for k in ('estimates', 'signatures', 'calibration', 'validation'):
        pd.testing.assert_frame_equal(both[k], cell[k])
        pd.testing.assert_frame_equal(both['sample_level'][k], sample[k])
    obs = both['query'].obs
    for prefix in ('maturity', 'maturity_sample'):
        for name in ('index', 'age', 'age_low', 'age_high'):
            assert f'{prefix}_{name}' in obs
    params = both['query'].uns['sctidy']['maturity']['maturity']['parameters']
    assert params['level'] == 'both'


def test_level_both_whole_sample_uses_retained_cells(synthetic):
    query, ref, _, _ = synthetic
    drop_ids = query.obs_names[(query.obs['sample'] == 's0') & (query.obs['cell_type'] == 'B')]
    small = query[~query.obs_names.isin(drop_ids[:20])].copy()
    assert int(((small.obs['sample'] == 's0') & (small.obs['cell_type'] == 'B')).sum()) == 5
    both = estimate_maturity(small, reference=ref, level='both',
                             cell_type_map={'A': 'A', 'B': 'B'},
                             sensitivity_exclude=('A',), **REF_ARGS)
    sample = both['sample_level']['estimates'].set_index('sample')
    assert sample.loc['s0', 'n_cells'] == 25
    assert sample.loc['s1', 'n_cells'] == 50
    retained = small.obs_names[(small.obs['sample'] != 's0') | (small.obs['cell_type'] != 'B')]
    manual = estimate_maturity(small[retained].copy(), reference=ref, level='sample', **REF_ARGS)
    pd.testing.assert_frame_equal(both['sample_level']['estimates'], manual['estimates'])
    obs = both['query'].obs
    dropped = small.obs_names.difference(retained)
    assert obs.loc[dropped, 'maturity_sample_age'].isna().all()
    assert obs.loc[dropped, 'maturity_age'].isna().all()
    assert both['sensitivity']['query'].n_obs == 50
    alone = estimate_maturity(small, reference=ref, level='sample', **REF_ARGS)
    assert alone['estimates'].set_index('sample').loc['s0', 'n_cells'] == 30


def test_level_errors(synthetic):
    query, _, _, _ = synthetic
    sig = {'m': ['G0', 'G1', 'G2']}
    with pytest.raises(ValueError):
        estimate_maturity(query, signatures=sig, source='X', level='all')
    with pytest.raises(ValueError):
        estimate_maturity(query, signatures=sig, source='X', level=None)
    with pytest.raises(ValueError, match='cell_type_column'):
        estimate_maturity(query, signatures=sig, source='X', sample_column='sample', level='both')


def test_level_sample_signatures_only(synthetic, reference_result):
    query, ref, _, _ = synthetic
    sig = {'early': ['G0', 'G1', 'G2'], 'late': ['G3', 'G4', 'G5']}
    res = estimate_maturity(query, signatures=sig, source='X', sample_column='sample',
                            level='sample', n_bootstrap=20)
    est = res['estimates']
    assert len(est) == 3 and (est['cell_type'] == 'all').all()
    assert 'index' in est and 'age' not in est
    assert res['consistency'] is None
    assert 'maturity_index' in res['query'].obs

    named = reference_result['signatures']
    assert set(named['cell_type']) - {'all'}
    with pytest.raises(ValueError):
        estimate_maturity(query, signatures=named, source='X', sample_column='sample', level='sample')
    with pytest.raises(ValueError):
        estimate_maturity(query, signatures=named, source='X', sample_column='sample',
                          cell_type_column='cell_type', level='both')


def test_level_both_overwrite_and_reproducible(synthetic):
    query, ref, _, _ = synthetic
    first = estimate_maturity(query, reference=ref, level='both', **REF_ARGS)
    with pytest.raises(ValueError, match='maturity'):
        estimate_maturity(first['query'], reference=ref, level='both', **REF_ARGS)
    again = estimate_maturity(first['query'], reference=ref, level='both', **REF_ARGS, overwrite=True)
    pd.testing.assert_frame_equal(again['estimates'], first['estimates'])
    pd.testing.assert_frame_equal(again['sample_level']['estimates'], first['sample_level']['estimates'])
    fresh = estimate_maturity(query.copy(), reference=ref, level='both', **REF_ARGS)
    pd.testing.assert_frame_equal(fresh['estimates'], first['estimates'])
    pd.testing.assert_frame_equal(fresh['sample_level']['estimates'], first['sample_level']['estimates'])


# ---------------------------------------------------------------- condition and summary
CONDITIONS = {'s0': 'A', 's1': 'B', 's2': 'A'}


def test_condition_mapping_and_summary(synthetic):
    query, ref, _, _ = synthetic
    res = estimate_maturity(query, reference=ref, level='both', condition=CONDITIONS, **REF_ARGS)
    est = res['estimates']
    sample_est = res['sample_level']['estimates']
    for frame in (est, sample_est):
        assert list(frame.columns)[-1] == 'condition'
        assert (frame['condition'] == frame['sample'].map(CONDITIONS)).all()
    series_res = estimate_maturity(query, reference=ref, level='both',
                                   condition=pd.Series(CONDITIONS), **REF_ARGS)
    pd.testing.assert_frame_equal(series_res['estimates'], est)
    pd.testing.assert_frame_equal(series_res['sample_level']['estimates'], sample_est)
    summary = res['summary']
    assert set(summary) == {'by_cell_type', 'overall', 'by_condition', 'by_condition_overall'}
    assert len(summary['by_cell_type']) == len(TYPES)
    assert len(summary['overall']) == 3
    assert len(summary['by_condition']) == 2 * len(TYPES)
    assert len(summary['by_condition_overall']) == 2
    aged = est[est['age'].notna()]
    expected = (aged.groupby(['cell_type', 'reference_cell_type'])
                .agg(n_units=('unit', 'size'), mean_age_days=('age', 'mean'),
                     sd_age_days=('age', 'std'), min_age_days=('age', 'min'),
                     max_age_days=('age', 'max'), mean_index=('index', 'mean'),
                     sd_index=('index', 'std')).round(2).reset_index())
    pd.testing.assert_frame_equal(summary['by_cell_type'], expected)
    expected_bc = (aged.groupby(['condition', 'cell_type', 'reference_cell_type'])
                   .agg(n_samples=('sample', 'nunique'), n_units=('unit', 'size'),
                        mean_age_days=('age', 'mean'), sd_age_days=('age', 'std'),
                        min_age_days=('age', 'min'), max_age_days=('age', 'max'),
                        mean_index=('index', 'mean')).round(2).reset_index())
    pd.testing.assert_frame_equal(summary['by_condition'], expected_bc)
    expected_overall = (sample_est[['sample', 'condition', 'n_cells', 'index', 'age', 'age_low',
                                    'age_high', 'extrapolated']].round(2).reset_index(drop=True))
    pd.testing.assert_frame_equal(summary['overall'], expected_overall)
    s = sample_est[sample_est['age'].notna()]
    expected_bco = (s.groupby('condition')
                    .agg(n_samples=('sample', 'nunique'), n_cells=('n_cells', 'sum'),
                         mean_age_days=('age', 'mean'), sd_age_days=('age', 'std'),
                         min_age_days=('age', 'min'), max_age_days=('age', 'max'),
                         min_age_low=('age_low', 'min'), max_age_high=('age_high', 'max'),
                         n_extrapolated=('extrapolated', 'sum'))
                    .assign(n_extrapolated=lambda d: d['n_extrapolated'].astype(int))
                    .round(2).reset_index())
    pd.testing.assert_frame_equal(summary['by_condition_overall'], expected_bco)
    none_res = estimate_maturity(query, reference=ref, level='both', **REF_ARGS)
    for frame in (none_res['estimates'], none_res['sample_level']['estimates']):
        assert (frame['condition'] == frame['sample'].astype(str)).all()


def test_condition_obs_column_and_errors(synthetic):
    query, ref, _, _ = synthetic
    q = query.copy()
    q.obs['cond'] = q.obs['sample'].map(CONDITIONS).astype(object)
    res = estimate_maturity(q, reference=ref, condition='cond', **REF_ARGS)
    est = res['estimates']
    assert (est['condition'] == est['sample'].map(CONDITIONS)).all()
    with pytest.raises(KeyError, match='s2'):
        estimate_maturity(q, reference=ref, condition={'s0': 'A', 's1': 'B'}, **REF_ARGS)
    with pytest.raises(ValueError):
        estimate_maturity(q, reference=ref, condition='missing_col', **REF_ARGS)
    with pytest.raises(ValueError):
        estimate_maturity(q, reference=ref, condition=3, **REF_ARGS)
    mixed = q.copy()
    mixed.obs['mixed'] = 'A'
    mixed.obs.iloc[0, mixed.obs.columns.get_loc('mixed')] = 'B'
    with pytest.raises(ValueError, match='sample'):
        estimate_maturity(mixed, reference=ref, condition='mixed', **REF_ARGS)
    missing = q.copy()
    missing.obs['withnan'] = 'A'
    missing.obs.iloc[0, missing.obs.columns.get_loc('withnan')] = np.nan
    with pytest.raises(ValueError, match='missing'):
        estimate_maturity(missing, reference=ref, condition='withnan', **REF_ARGS)


def test_condition_summary_levels(synthetic):
    query, ref, _, _ = synthetic
    cell = estimate_maturity(query, reference=ref, level='cell_type', **REF_ARGS)
    assert cell['summary']['by_cell_type'] is not None
    assert cell['summary']['by_condition'] is not None
    assert cell['summary']['overall'] is None
    assert cell['summary']['by_condition_overall'] is None
    sample = estimate_maturity(query, reference=ref, level='sample', **REF_ARGS)
    assert sample['summary']['overall'] is not None
    assert len(sample['summary']['overall']) == 3
    assert sample['summary']['by_condition_overall'] is not None
    assert len(sample['summary']['by_condition_overall']) == 3
    assert len(sample['summary']['by_condition']) == 3


def test_summary_none_without_reference(synthetic):
    query, _, _, _ = synthetic
    sig = {'early': ['G0', 'G1', 'G2'], 'late': ['G3', 'G4', 'G5']}
    res = estimate_maturity(query, signatures=sig, source='X', sample_column='sample', n_bootstrap=20)
    assert res['summary'] == {'by_cell_type': None, 'overall': None,
                              'by_condition': None, 'by_condition_overall': None}
    assert 'condition' in res['estimates']

SENSITIVITY_COLUMNS = ['sample', 'condition', 'n_cells_all_types', 'age_all_types',
                       'age_low_all_types', 'age_high_all_types', 'extrapolated_all_types',
                       'n_cells_sensitivity', 'age_sensitivity', 'age_low_sensitivity',
                       'age_high_sensitivity', 'extrapolated_sensitivity', 'delta_age',
                       'rank_all_types', 'rank_sensitivity']


SENS_ARGS = {k: v for k, v in REF_ARGS.items() if k != 'exclude_genes'}


def _sensitivity(query, ref, cell_type_map, **extra):
    return sample_clock_sensitivity(query, reference=ref, cell_type_map=cell_type_map,
                                    **{**SENS_ARGS, **extra})


def test_sample_clock_sensitivity_returns_the_sample_fit(synthetic):
    query, ref, _, _ = synthetic
    res = _sensitivity(query, ref, {'A': 'A', 'B': 'B'})
    assert list(res) == ['estimates', 'signatures', 'calibration', 'validation', 'consistency',
                         'query', 'summary', 'mapping', 'markers', 'sensitivity',
                         'warnings', 'comparison']
    assert res['comparison'] is None
    assert isinstance(res['warnings'], list)
    assert all(isinstance(w, str) for w in res['warnings'])
    est = res['estimates']
    assert len(est) == 3 and est['sample'].is_unique
    assert (est['condition'] == est['sample']).all()
    assert res['query'].n_obs == query.n_obs
    assert res['summary']['overall'] is not None
    direct = estimate_maturity(query, reference=ref, cell_type_map=None, level='sample',
                               condition=None, **REF_ARGS)
    columns = [c for c in direct['estimates'].columns
               if c not in ('unit', 'sample', 'cell_type', 'reference_cell_type', 'condition', 'note')
               and pd.api.types.is_numeric_dtype(direct['estimates'][c])
               and not pd.api.types.is_bool_dtype(direct['estimates'][c])]
    np.testing.assert_allclose(est[columns].to_numpy(float),
                               direct['estimates'][columns].to_numpy(float))


def test_sample_clock_sensitivity_keeps_only_mapped_types(synthetic):
    query, ref, _, _ = synthetic
    only_a = _sensitivity(query, ref, {'A': 'A'})
    assert only_a['query'].n_obs == int((query.obs['cell_type'] == 'A').sum())
    excluded = _sensitivity(query, ref, {'A': 'A', 'B': 'B'}, exclude=('B',))
    assert excluded['query'].n_obs == only_a['query'].n_obs
    np.testing.assert_allclose(excluded['estimates']['age'], only_a['estimates']['age'])


def test_sample_clock_sensitivity_argument_errors(synthetic):
    query, ref, _, _ = synthetic
    with pytest.raises(ValueError):
        _sensitivity(query, ref, {'A': 'A'}, exclude=('A',))
    with pytest.raises(ValueError):
        _sensitivity(query, ref, {'A': 'A'}, exclude=('Missing',))
    with pytest.raises(ValueError):
        _sensitivity(query, ref, {'A': 'A'}, exclude='A')
    with pytest.raises(ValueError):
        _sensitivity(query, ref, {})
    with pytest.raises(ValueError):
        sample_clock_sensitivity(query, reference=ref, cell_type_map={'A': 'A'},
                                 **{**SENS_ARGS, 'cell_type_column': None})
    with pytest.raises(ValueError):
        sample_clock_sensitivity(query, reference=None, cell_type_map={'A': 'A'}, **SENS_ARGS)
    with pytest.raises(ValueError):
        _sensitivity(query, ref, {'A': 1})


def test_sample_clock_sensitivity_passes_condition(synthetic):
    query, ref, _, _ = synthetic
    res = _sensitivity(query, ref, {'A': 'A', 'B': 'B'},
                       condition={'s0': 'X', 's1': 'Y', 's2': 'X'})
    est = res['estimates'].set_index('sample')
    assert est.loc['s0', 'condition'] == 'X' and est.loc['s1', 'condition'] == 'Y'
    with pytest.raises(KeyError):
        _sensitivity(query, ref, {'A': 'A', 'B': 'B'}, condition={'s0': 'X'})


def test_sample_clock_sensitivity_comparison_table(synthetic):
    query, ref, _, _ = synthetic
    base = estimate_maturity(query, reference=ref, level='both', **REF_ARGS)
    before = (base['estimates'].copy(), base['sample_level']['estimates'].copy())
    res = _sensitivity(query, ref, {'A': 'A'}, baseline=base)
    cmp = res['comparison']
    assert list(cmp.columns) == SENSITIVITY_COLUMNS
    assert len(cmp) == 3
    base_table = base['sample_level']['estimates'].set_index('sample')
    np.testing.assert_allclose(cmp['age_all_types'],
                               base_table.loc[cmp['sample'], 'age'].to_numpy(float).round(2))
    expected = (res['estimates'].set_index('sample').loc[cmp['sample'], 'age'].to_numpy(float)
                - base_table.loc[cmp['sample'], 'age'].to_numpy(float)).round(2)
    np.testing.assert_allclose(cmp['delta_age'], expected, atol=1e-9)
    for column in ('rank_all_types', 'rank_sensitivity'):
        assert cmp[column].dtype == int
        assert cmp[column].max() == 3 and cmp[column].min() == 1
    pd.testing.assert_frame_equal(base['estimates'], before[0])
    pd.testing.assert_frame_equal(base['sample_level']['estimates'], before[1])


def test_sample_clock_sensitivity_object_input_and_method(synthetic):
    import sctidy
    from sctidy import sctidy_object
    query, ref, _, _ = synthetic
    obj = sctidy_object(query.copy())
    module = _sensitivity(obj, ref, {'A': 'A', 'B': 'B'})
    method = obj.sample_clock_sensitivity(reference=ref, cell_type_map={'A': 'A', 'B': 'B'},
                                          **SENS_ARGS)
    pd.testing.assert_frame_equal(module['estimates'], method['estimates'])
    assert 'sample_clock_sensitivity' in sctidy.__all__


def test_sample_clock_sensitivity_leaves_inputs_untouched(synthetic):
    query, ref, _, _ = synthetic
    before = query.obs.copy()
    _sensitivity(query, ref, {'A': 'A', 'B': 'B'})
    pd.testing.assert_frame_equal(query.obs, before)
    assert not [c for c in query.obs if c.startswith('maturity_')]


MAPPING_COLUMNS = ['query_cell_type', 'n_cells', 'reference_cell_type', 'mapping_reason',
                   'top1_ref_type', 'top1_score', 'top2_ref_type', 'top2_score', 'mapped_rank',
                   'mapped_score', 'mapped_n_datasets', 'lodo_confidence', 'lodo_mae_days',
                   'lodo_baseline_mae_days', 'lodo_spearman']
MARKER_COLUMNS = ['query_cell_type', 'gene', 'query_log1p_cpm', 'top1_ref_type',
                  'top1_ref_log1p_cpm', 'mapped_ref_type', 'mapped_ref_log1p_cpm']


def _fake_similarity():
    sim = pd.DataFrame([[0.80, 0.20, 0.10], [0.30, 0.90, 0.05]],
                       index=['A', 'B'], columns=['A', 'B', 'C'])
    genes = ['G0', 'G1', 'G2']
    qp = pd.DataFrame([[5.123, 2.457, np.nan], [1.0, 7.891, 0.5]],
                      index=['A', 'B'], columns=genes)
    rp = pd.DataFrame([[3.333, 1.111, 0.0], [0.0, 4.444, 2.222], [0.5, 0.5, 0.5]],
                      index=['A', 'B', 'C'], columns=genes)
    top = pd.DataFrame({'query_cell_type': ['A', 'B'], 'n_cells': [30, 25]})
    return {'similarity': sim, 'query_profile': qp, 'reference_profile': rp, 'top_matches': top}


def _lodo_table():
    return pd.DataFrame({'mae': [1.234, 2.345, 3.456], 'baseline_mae': [10.111, 20.222, 30.333],
                         'spearman': [0.8123, 0.6543, 0.4321],
                         'confidence': ['high', 'moderate', 'low']}, index=['A', 'B', 'C'])


def test_maturity_mapping_table(synthetic):
    query, ref, _, _ = synthetic
    support = pd.DataFrame({'n_datasets': [6, 4, 2]}, index=['A', 'B', 'C'])
    res = estimate_maturity(query, reference=ref, similarity=_fake_similarity(),
                            cell_type_map={'A': 'A', 'B': 'C'}, mapping_reason={'A': 'same name'},
                            support=support, lodo=_lodo_table(), **REF_ARGS)
    mapping = res['mapping']
    assert list(mapping.columns) == MAPPING_COLUMNS
    assert list(mapping['query_cell_type']) == ['A', 'B']
    a = mapping.iloc[0]
    assert a['n_cells'] == 30 and a['reference_cell_type'] == 'A'
    assert a['mapping_reason'] == 'same name'
    assert (a['top1_ref_type'], a['top1_score']) == ('A', 0.8)
    assert (a['top2_ref_type'], a['top2_score']) == ('B', 0.2)
    assert a['mapped_rank'] == 1 and a['mapped_score'] == 0.8 and a['mapped_n_datasets'] == 6
    assert a['lodo_confidence'] == 'high' and a['lodo_mae_days'] == 1.2
    assert a['lodo_baseline_mae_days'] == 10.1 and a['lodo_spearman'] == 0.81
    b = mapping.iloc[1]
    assert b['n_cells'] == 25 and b['reference_cell_type'] == 'C'
    assert pd.isna(b['mapping_reason'])
    assert (b['top1_ref_type'], b['top1_score']) == ('B', 0.9)
    assert (b['top2_ref_type'], b['top2_score']) == ('A', 0.3)
    assert b['mapped_rank'] == 3 and b['mapped_score'] == 0.05 and b['mapped_n_datasets'] == 2
    assert b['lodo_confidence'] == 'low' and b['lodo_mae_days'] == 3.5
    assert b['lodo_baseline_mae_days'] == 30.3 and b['lodo_spearman'] == 0.43


def test_maturity_mapping_unmapped_and_missing_tables(synthetic):
    query, ref, _, _ = synthetic
    res = estimate_maturity(query, reference=ref, similarity=_fake_similarity(), **REF_ARGS)
    mapping = res['mapping']
    assert list(mapping['reference_cell_type']) == ['unmapped', 'unmapped']
    for column in ('mapped_rank', 'mapped_score', 'mapped_n_datasets', 'lodo_mae_days',
                   'lodo_baseline_mae_days', 'lodo_spearman'):
        assert mapping[column].isna().all()
    assert mapping['lodo_confidence'].isna().all()
    assert mapping['mapping_reason'].isna().all()
    support = pd.DataFrame({'datasets_ge20': [7, 3, 1]}, index=['A', 'B', 'C'])
    lodo = _lodo_table()
    res2 = estimate_maturity(query, reference=ref, similarity=_fake_similarity(),
                             cell_type_map={'A': 'Z', 'B': 'B'}, support=support, lodo=lodo,
                             **REF_ARGS)
    mapping2 = res2['mapping']
    z = mapping2.iloc[0]
    assert z['reference_cell_type'] == 'Z'
    assert pd.isna(z['mapped_rank']) and pd.isna(z['mapped_score'])
    assert pd.isna(z['mapped_n_datasets']) and pd.isna(z['lodo_mae_days'])
    assert pd.isna(z['lodo_confidence'])
    assert mapping2.iloc[1]['mapped_n_datasets'] == 3


def test_maturity_mapping_datasets_column_priority(synthetic):
    query, ref, _, _ = synthetic
    both = pd.DataFrame({'n_datasets': [5, 5, 5], 'datasets_ge20': [1, 1, 1]}, index=['A', 'B', 'C'])
    res = estimate_maturity(query, reference=ref, similarity=_fake_similarity(),
                            cell_type_map={'A': 'A', 'B': 'B'}, support=both, **REF_ARGS)
    assert res['mapping']['mapped_n_datasets'].tolist() == [5, 5]
    only = pd.DataFrame({'datasets_ge20': [7, 3, 1]}, index=['A', 'B', 'C'])
    res2 = estimate_maturity(query, reference=ref, similarity=_fake_similarity(),
                             cell_type_map={'A': 'A', 'B': 'B'}, support=only, **REF_ARGS)
    assert res2['mapping']['mapped_n_datasets'].tolist() == [7, 3]
    outside = pd.DataFrame({'n_datasets': [4]}, index=['A'])
    res3 = estimate_maturity(query, reference=ref, similarity=_fake_similarity(),
                             cell_type_map={'A': 'A', 'B': 'B'}, support=outside, **REF_ARGS)
    assert res3['mapping']['mapped_n_datasets'].iloc[0] == 4
    assert pd.isna(res3['mapping']['mapped_n_datasets'].iloc[1])


def test_maturity_markers_table(synthetic):
    query, ref, _, _ = synthetic
    markers = {'A': ['G0', 'MISSING', 'G1'], 'B': ['G2']}
    res = estimate_maturity(query, reference=ref, similarity=_fake_similarity(),
                            markers=markers, cell_type_map={'A': 'A'}, **REF_ARGS)
    table = res['markers']
    assert list(table.columns) == MARKER_COLUMNS
    assert list(table['gene']) == ['G0', 'MISSING', 'G1', 'G2']
    assert list(table['query_cell_type']) == ['A', 'A', 'A', 'B']
    a0 = table.iloc[0]
    assert a0['query_log1p_cpm'] == 5.12
    assert a0['top1_ref_type'] == 'A' and a0['top1_ref_log1p_cpm'] == 3.33
    assert a0['mapped_ref_type'] == 'A' and a0['mapped_ref_log1p_cpm'] == 3.33
    missing = table.iloc[1]
    assert np.isnan(missing['query_log1p_cpm']) and np.isnan(missing['top1_ref_log1p_cpm'])
    assert np.isnan(missing['mapped_ref_log1p_cpm'])
    a1 = table.iloc[2]
    assert a1['query_log1p_cpm'] == 2.46 and a1['top1_ref_log1p_cpm'] == 1.11
    b0 = table.iloc[3]
    assert b0['query_log1p_cpm'] == 0.5 and b0['top1_ref_type'] == 'B'
    assert b0['top1_ref_log1p_cpm'] == 2.22
    assert b0['mapped_ref_type'] == 'unmapped' and np.isnan(b0['mapped_ref_log1p_cpm'])


def test_maturity_extras_keys_and_early_exit(synthetic):
    query, ref, _, _ = synthetic
    sim = _fake_similarity()
    base_keys = ['estimates', 'signatures', 'calibration', 'validation', 'consistency',
                 'query', 'summary', 'mapping', 'markers', 'sensitivity']
    res = estimate_maturity(query, reference=ref, similarity=sim, markers={'A': ['G0']},
                            **REF_ARGS)
    assert list(res) == base_keys
    assert isinstance(res['mapping'], pd.DataFrame) and isinstance(res['markers'], pd.DataFrame)
    assert res['sensitivity'] is None
    both = estimate_maturity(query, reference=ref, level='both', similarity=sim, **REF_ARGS)
    assert list(both) == base_keys[:5] + ['sample_level'] + base_keys[5:]
    assert both['markers'] is None and both['sensitivity'] is None
    sig = {'early': ['G0', 'G1', 'G2'], 'late': ['G3', 'G4', 'G5']}
    early = estimate_maturity(query, signatures=sig, source='X', sample_column='sample',
                              n_bootstrap=20)
    assert list(early) == base_keys
    assert early['mapping'] is None and early['markers'] is None and early['sensitivity'] is None


def test_maturity_sensitivity_matches_direct_call(synthetic):
    query, ref, _, _ = synthetic
    mapping = {'A': 'A', 'B': 'B'}
    base = estimate_maturity(query, reference=ref, level='both', cell_type_map=mapping,
                             **REF_ARGS)
    res = estimate_maturity(query, reference=ref, level='both', cell_type_map=mapping,
                            sensitivity_exclude=('B',), **REF_ARGS)
    direct = sample_clock_sensitivity(query, reference=ref, cell_type_map=mapping,
                                      exclude=('B',), baseline=base,
                                      key_added='maturity_sensitivity', **SENS_ARGS)
    sens = res['sensitivity']
    assert sens is not None and sens['comparison'] is not None
    pd.testing.assert_frame_equal(sens['comparison'], direct['comparison'])
    pd.testing.assert_frame_equal(sens['calibration'], direct['calibration'])
    np.testing.assert_allclose(sens['estimates']['age'], direct['estimates']['age'])
    assert len(sens['comparison']) == 3
    pd.testing.assert_frame_equal(res['estimates'], base['estimates'])
    pd.testing.assert_frame_equal(res['sample_level']['estimates'],
                                  base['sample_level']['estimates'])


def test_maturity_sensitivity_argument_errors(synthetic):
    query, ref, _, _ = synthetic
    mapping = {'A': 'A', 'B': 'B'}
    with pytest.raises(ValueError):
        estimate_maturity(query, reference=ref, cell_type_map=mapping, sensitivity_exclude=('B',),
                          **REF_ARGS)
    with pytest.raises(ValueError):
        estimate_maturity(query, reference=ref, level='sample', cell_type_map=None,
                          sensitivity_exclude=('B',), **REF_ARGS)
    with pytest.raises(ValueError):
        estimate_maturity(query, reference=ref, level='sample', cell_type_map=mapping,
                          sensitivity_exclude=('Missing',), **REF_ARGS)
    with pytest.raises(ValueError):
        estimate_maturity(query, reference=ref, level='sample', cell_type_map=mapping,
                          sensitivity_exclude='A', **REF_ARGS)
    with pytest.raises(ValueError):
        estimate_maturity(query, reference=None, level='sample', cell_type_map=mapping,
                          sensitivity_exclude=('A',), source='X', sample_column='sample',
                          cell_type_column='cell_type', n_bootstrap=20)
    with pytest.raises(ValueError):
        estimate_maturity(query, reference=ref, level='sample', cell_type_map=mapping,
                          sensitivity_exclude=('A',), **{**REF_ARGS, 'cell_type_column': None})


def test_maturity_extra_argument_errors(synthetic):
    query, ref, _, _ = synthetic
    sim = _fake_similarity()
    bad_support = pd.DataFrame({'other': [1]}, index=['A'])
    bad_lodo = pd.DataFrame({'mae': [1.0]}, index=['A'])
    cases = [
        dict(markers={'A': ['G0']}),
        dict(similarity=sim, markers={'Z': ['G0']}),
        dict(similarity=sim, markers={'A': 'G0'}),
        dict(similarity=sim, markers={'A': []}),
        dict(similarity=sim, markers=['G0']),
        dict(similarity=sim, mapping_reason={'Z': 'x'}),
        dict(similarity=sim, mapping_reason={'A': 1}),
        dict(similarity=sim, lodo=bad_lodo),
        dict(similarity=sim, support=bad_support),
        dict(similarity={'similarity': sim['similarity']}),
        dict(similarity=sim, level='sample'),
        dict(similarity=sim, **{**REF_ARGS, 'cell_type_column': None}),
        dict(similarity=sim, **{**REF_ARGS, 'reference_cell_type_column': None}),
    ]
    for kwargs in cases:
        with pytest.raises(ValueError):
            estimate_maturity(query, reference=ref, **{**REF_ARGS, **kwargs})
    with pytest.raises(ValueError):
        estimate_maturity(query, similarity=sim, **REF_ARGS)


# ---------------------------------------------------------------- reference bundles
def _assert_same(left, right):
    if isinstance(left, pd.DataFrame):
        pd.testing.assert_frame_equal(left, right)
    elif isinstance(left, dict):
        assert list(left) == list(right)
        for key in left:
            _assert_same(left[key], right[key])
    elif hasattr(left, 'obs'):
        pd.testing.assert_frame_equal(left.obs, right.obs)
    else:
        assert left == right


@pytest.fixture(scope='module')
def maturity_bundle(synthetic):
    from sctidy.io.reference_io import read_reference
    from sctidy.stats.maturity_reference import build_maturity_reference
    _, ref, _, _ = synthetic
    pseudobulk = build_maturity_reference(
        ref, donor_column='donor', age_column='age', cell_type_column='cell_type',
        dataset_column='dataset', source='X')
    bundle = read_reference(pseudobulk)
    assert list(bundle) == ['reference', 'support']
    index = pd.Index(['A', 'B'], name='reference_cell_type')
    bundle['support'] = pd.DataFrame({'n_datasets': [3, 3], 'datasets_ge20': [3, 3]}, index=index)
    bundle['lodo'] = pd.DataFrame({'mae': [1.2, 2.3], 'baseline_mae': [10.1, 20.2],
                                   'spearman': [0.8, 0.7], 'confidence': ['high', 'moderate']},
                                  index=index)
    return bundle


BUNDLE_ARGS = dict(source='X', sample_column='sample', cell_type_column='cell_type',
                   cell_type_map={'A': 'A', 'B': 'B'}, exclude_genes=None, n_bootstrap=20)


def test_bundle_maturity_matches_explicit_reference(synthetic, maturity_bundle):
    query, _, _, _ = synthetic
    similarity = _fake_similarity()
    via_bundle = estimate_maturity(query, reference=maturity_bundle, similarity=similarity,
                                   **BUNDLE_ARGS)
    explicit = estimate_maturity(
        query, reference=maturity_bundle['reference'], source='X', sample_column='sample',
        cell_type_column='cell_type', reference_source='X', reference_age_column='age',
        reference_donor_column='donor', reference_batch_column='dataset',
        reference_cell_type_column='cell_type', support=maturity_bundle['support'],
        lodo=maturity_bundle['lodo'], similarity=similarity, cell_type_map={'A': 'A', 'B': 'B'},
        exclude_genes=None, n_bootstrap=20)
    assert list(via_bundle) == list(explicit)
    for key in via_bundle:
        _assert_same(via_bundle[key], explicit[key])
    mapping = via_bundle['mapping']
    assert list(mapping['query_cell_type']) == ['A', 'B']
    assert mapping['mapped_n_datasets'].tolist() == [3, 3]
    assert mapping['lodo_confidence'].tolist() == ['high', 'moderate']
    assert mapping['lodo_mae_days'].tolist() == [1.2, 2.3]
    assert mapping['lodo_baseline_mae_days'].tolist() == [10.1, 20.2]
    assert mapping['lodo_spearman'].tolist() == [0.8, 0.7]
    assert via_bundle['estimates']['age'].notna().all()


def test_bundle_maturity_without_similarity_and_sample_level(synthetic, maturity_bundle):
    query, _, _, _ = synthetic
    plain = estimate_maturity(query, reference=maturity_bundle, **BUNDLE_ARGS)
    assert plain['mapping'] is None
    assert plain['estimates']['age'].notna().all()
    sample = estimate_maturity(query, reference=maturity_bundle, level='sample', **BUNDLE_ARGS)
    assert list(sample['estimates']['cell_type'].unique()) == ['all']


def test_bundle_explicit_support_and_lodo_override(synthetic, maturity_bundle):
    query, _, _, _ = synthetic
    index = pd.Index(['A', 'B'], name='reference_cell_type')
    support = pd.DataFrame({'n_datasets': [7, 2]}, index=index)
    lodo = pd.DataFrame({'mae': [1.0, 2.0], 'baseline_mae': [5.0, 6.0],
                         'spearman': [0.5, 0.4], 'confidence': ['low', 'low']}, index=index)
    result = estimate_maturity(query, reference=maturity_bundle, similarity=_fake_similarity(),
                               support=support, lodo=lodo, **BUNDLE_ARGS)
    mapping = result['mapping']
    assert mapping['mapped_n_datasets'].tolist() == [7, 2]
    assert mapping['lodo_confidence'].tolist() == ['low', 'low']
    assert mapping['lodo_mae_days'].tolist() == [1.0, 2.0]


def test_standard_reference_counts_units_by_n_cells(synthetic, maturity_bundle):
    from sctidy.io.reference_io import read_reference
    query, _, _, _ = synthetic
    ref = maturity_bundle['reference']
    obs = ref.adata.obs.copy()
    obs.loc[(obs['cell_type'] == 'B') & (obs['dataset'] == 'D0'), 'n_cells'] = 5
    updated = read_reference(ad.AnnData(ref.adata.X.copy(), obs=obs, var=ref.adata.var.copy()))
    bundle = dict(maturity_bundle)
    bundle['reference'] = updated['reference']
    result = estimate_maturity(query, reference=bundle, similarity=_fake_similarity(),
                               **BUNDLE_ARGS)
    calibration = result['calibration'].set_index('cell_type')
    assert calibration.loc['A', 'n_reference_units'] == 15
    assert calibration.loc['B', 'n_reference_units'] == 10
    plain = ad.AnnData(ref.adata.X.copy(), obs=obs, var=ref.adata.var.copy())
    explicit_args = dict(reference_source='X', reference_age_column='age',
                         reference_donor_column='donor', reference_batch_column='dataset',
                         reference_cell_type_column='cell_type')
    with pytest.raises(ValueError, match='no reference'):
        estimate_maturity(query, reference=plain, **explicit_args, **BUNDLE_ARGS)
    with pytest.raises(ValueError, match='reference_age_column is required'):
        estimate_maturity(query, reference=plain, reference_source='X', **BUNDLE_ARGS)


def test_sample_clock_sensitivity_accepts_bundle(synthetic, maturity_bundle):
    query, _, _, _ = synthetic
    mapping = {'A': 'A', 'B': 'B'}
    common = dict(cell_type_map=mapping, source='X', sample_column='sample',
                  cell_type_column='cell_type', n_bootstrap=20)
    via_bundle = sample_clock_sensitivity(query, reference=maturity_bundle, **common)
    explicit = sample_clock_sensitivity(
        query, reference=maturity_bundle['reference'], reference_source='X',
        reference_age_column='age', reference_donor_column='donor',
        reference_batch_column='dataset', reference_cell_type_column='cell_type', **common)
    assert via_bundle['estimates']['age'].notna().all()
    _assert_same(via_bundle['estimates'], explicit['estimates'])
    assert via_bundle['estimates']['age'].notna().all()
