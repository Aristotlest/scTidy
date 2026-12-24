"""build_maturity_reference and pseudobulk references in estimate_maturity (synthetic only)."""
import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from sctidy.core.tidy_object import sctidy_object
from sctidy.stats.maturity import estimate_maturity
from sctidy.stats.maturity_reference import build_maturity_reference
from tests.stats.test_maturity import REF_ARGS, _make

BUILD_ARGS = dict(donor_column='donor', age_column='age', cell_type_column='cell_type',
                  dataset_column='dataset', source='X')


def _mini(var_names, rows, donors=('d0', 'd1', 'd2'), ages=None, cell_types=None):
    donors = list(donors)
    ages = [10.0, 20.0, 30.0][:len(donors)] if ages is None else list(ages)
    cell_types = ['A'] * len(donors) if cell_types is None else list(cell_types)
    obs = pd.DataFrame({'donor': donors, 'cell_type': cell_types, 'age': ages})
    a = ad.AnnData(X=sparse.csr_matrix(np.asarray(rows, dtype=np.int64)), obs=obs,
                   var=pd.DataFrame(index=pd.Index(list(var_names))))
    a.obs_names = [f'c{i}' for i in range(a.n_obs)]
    return a


def _same(out, other):
    pd.testing.assert_frame_equal(out.adata.obs, other.adata.obs)
    assert list(out.adata.var_names) == list(other.adata.var_names)
    assert (out.adata.X != other.adata.X).nnz == 0


@pytest.fixture(scope='module')
def small():
    # cells=22 >= default min_cells=20; multipletypes; donors=4; datasets=3
    return _make(seed=3, n_genes=240, n_age=20, cells=22, datasets=3, donors=4)


@pytest.fixture(scope='module')
def built(small):
    _, ref, _, _ = small
    return build_maturity_reference(ref, **BUILD_ARGS)


def test_output_structure_values_and_input_unchanged(small, built):
    query, ref, _, genes = small
    obs_before = ref.obs.copy()
    var_before = ref.var.copy()
    X_before = ref.X.copy()
    out = build_maturity_reference(ref, **BUILD_ARGS)
    assert isinstance(out, sctidy_object)
    a = out.adata
    assert a.shape == (3 * 4 * 2, len(genes))
    assert list(a.obs.columns) == ['donor', 'cell_type', 'dataset', 'age', 'n_cells', 'total_counts']
    assert sparse.isspmatrix_csr(a.X) and a.X.dtype == np.int64
    assert list(a.var_names) == list(genes)
    assert a.obs_names.is_unique
    for name, row in zip(a.obs_names, a.obs.itertuples(index=False)):
        assert name == f'{row.dataset}|{row.donor}|{row.cell_type}'
    assert (a.obs['n_cells'] == 22).all()
    np.testing.assert_array_equal(np.asarray(a.X.sum(axis=1)).ravel(), a.obs['total_counts'].to_numpy())
    truth = ref.obs.groupby(['dataset', 'donor'], observed=True)['age'].first().to_dict()
    np.testing.assert_allclose(
        a.obs['age'].to_numpy(),
        [truth[(d, k)] for d, k in zip(a.obs['dataset'], a.obs['donor'])])
    root = a.uns['sctidy']
    assert root['data_type'] == 'bulk' and root['value_type'] == 'counts'
    assert root['sources'] == {'X': {'kind': 'counts'}}
    meta = root['maturity_reference']
    assert meta['kind'] == 'sctidy_maturity_reference_v1'
    assert meta['n_units'] == 24 and meta['n_genes'] == len(genes)
    assert list(meta['datasets'].columns) == ['dataset', 'units', 'donors', 'n_cells', 'age_min', 'age_max']
    assert list(meta['datasets']['dataset']) == ['D0', 'D1', 'D2']
    assert (meta['datasets']['units'] == 8).all()
    assert (meta['datasets']['donors'] == 4).all()
    assert (meta['datasets']['n_cells'] == 8 * 22).all()
    assert list(meta['summary'].columns) == ['cell_type', 'units', 'donors', 'datasets', 'n_cells', 'age_min', 'age_max']
    assert list(meta['summary']['cell_type']) == ['A', 'B']
    assert (meta['summary']['units'] == 12).all()
    assert (meta['summary']['donors'] == 12).all()
    assert (meta['summary']['datasets'] == 3).all()
    assert (meta['summary']['n_cells'] == 12 * 22).all()
    params = meta['parameters']
    assert params['level'] == 'cell_type' and params['min_cells'] == 20 and params['min_donors'] == 3
    assert params['donor_ages'] is False and params['age_unit'] == 'days' and params['source'] == 'X'
    pd.testing.assert_frame_equal(ref.obs, obs_before)
    pd.testing.assert_frame_equal(ref.var, var_before)
    assert (ref.X != X_before).nnz == 0


def test_single_object_without_dataset_column(small):
    query, ref, _, _ = small
    same = ref.copy()
    same.obs['age'] = same.obs['donor'].map({'d0': 51.0, 'd1': 73.0, 'd2': 96.0, 'd3': 118.0})
    out = build_maturity_reference(same, donor_column='donor', age_column='age',
                                   cell_type_column='cell_type', source='X')
    a = out.adata
    assert set(a.obs['dataset']) == {'reference'}
    assert len(a.obs) == 4 * 2
    assert list(a.obs_names) == sorted(f'reference|{k}|{t}' for k in ['d0', 'd1', 'd2', 'd3'] for t in ['A', 'B'])
    meta = a.uns['sctidy']['maturity_reference']
    assert list(meta['datasets']['dataset']) == ['reference']
    assert meta['datasets']['units'].iloc[0] == 8
    assert (meta['summary']['datasets'] == 1).all()
    assert meta['parameters']['dataset_column'] is None


def test_pseudobulk_reference_matches_cell_level_reference(small, built):
    query, ref, _, _ = small
    args = dict(REF_ARGS, source='X', reference_source=None)
    via_pb = estimate_maturity(query, reference=built, **args)
    via_raw = estimate_maturity(query, reference=ref, **dict(REF_ARGS, min_cells=1))
    for name in ('estimates', 'signatures'):
        a, b = via_pb[name], via_raw[name]
        assert list(a.columns) == list(b.columns) and list(a.index) == list(b.index)
        for col in a.columns:
            if pd.api.types.is_numeric_dtype(a[col]) and pd.api.types.is_numeric_dtype(b[col]):
                np.testing.assert_allclose(a[col].to_numpy(float), b[col].to_numpy(float),
                                           rtol=1e-10, atol=1e-12, equal_nan=True)
            else:
                assert a[col].tolist() == b[col].tolist()
    # default min_cells (20) keeps the 22-cell pseudobulk units
    assert (via_pb['estimates']['n_cells'] == 22).all()


def test_pseudobulk_reference_uses_obs_n_cells_for_min_cells(small, built):
    query, ref, _, _ = small
    reduced = built.adata.copy()
    reduced.obs['n_cells'] = 5
    with pytest.raises(ValueError, match='no reference'):
        estimate_maturity(query, reference=reduced, **dict(REF_ARGS, source='X', reference_source=None, min_cells=20))
    bad = built.adata.copy()
    bad.obs['n_cells'] = 0
    with pytest.raises(ValueError, match='positive integers'):
        estimate_maturity(query, reference=bad, **dict(REF_ARGS, source='X', reference_source=None))
    missing = built.adata.copy()
    del missing.obs['n_cells']
    with pytest.raises(ValueError, match='n_cells'):
        estimate_maturity(query, reference=missing, **dict(REF_ARGS, source='X', reference_source=None))


def test_mapping_input_with_per_dataset_columns(small, built):
    _, ref, _, _ = small
    parts = {d: ref[ref.obs['dataset'].to_numpy() == d].copy() for d in ['D0', 'D1', 'D2']}
    parts['D0'].obs['d1'] = parts['D0'].obs['donor'].astype(str)
    cols = {'D0': 'd1', 'D1': 'donor', 'D2': 'donor'}
    via_map = build_maturity_reference(parts, donor_column=cols, age_column='age',
                                       cell_type_column='cell_type', source='X')
    _same(via_map, built)
    assert via_map.adata.uns['sctidy']['maturity_reference']['parameters']['donor_column'] == cols
    with pytest.raises(ValueError):
        build_maturity_reference(parts, donor_column={'D0': 'd1', 'D1': 'donor'}, age_column='age',
                                 cell_type_column='cell_type', source='X')
    with pytest.raises(ValueError):
        build_maturity_reference(parts, donor_column=dict(cols, D9='donor'), age_column='age',
                                 cell_type_column='cell_type', source='X')
    with pytest.raises(ValueError):
        build_maturity_reference(parts, donor_column='donor', age_column='age',
                                 cell_type_column='cell_type', dataset_column='dataset', source='X')


def test_donor_ages_table_and_extra_rows(small, built):
    _, ref, _, _ = small
    table = ref.obs.groupby(['dataset', 'donor'], observed=True)['age'].first().reset_index()
    extra = pd.DataFrame({'dataset': ['D9'], 'donor': ['zz'], 'age': [1.0]})
    via_table = build_maturity_reference(ref, donor_column='donor', donor_ages=pd.concat([table, extra]),
                                         cell_type_column='cell_type', dataset_column='dataset', source='X')
    _same(via_table, built)
    assert via_table.adata.uns['sctidy']['maturity_reference']['parameters']['donor_ages'] is True


def test_donor_ages_mapping_dataframe_and_week_day_strings(small):
    _, ref, _, _ = small
    same = ref.copy()
    days = {'d0': 51, 'd1': 73, 'd2': 96, 'd3': 118}
    same.obs['age'] = same.obs['donor'].map(days).astype(float)
    base = build_maturity_reference(same, **BUILD_ARGS)
    via_map = build_maturity_reference(
        same, donor_column='donor', donor_ages={k: float(v) for k, v in days.items()},
        cell_type_column='cell_type', dataset_column='dataset', source='X')
    via_df = build_maturity_reference(
        same, donor_column='donor', donor_ages=pd.DataFrame({'donor': list(days), 'age': list(days.values())}),
        cell_type_column='cell_type', dataset_column='dataset', source='X')
    _same(via_map, base)
    _same(via_df, base)
    week_day = {k: f'{v // 7}+{v % 7}' for k, v in days.items()}
    via_wd = build_maturity_reference(
        same, donor_column='donor', donor_ages=week_day, cell_type_column='cell_type',
        dataset_column='dataset', source='X', age_unit='days')
    np.testing.assert_allclose(via_wd.adata.obs['age'].to_numpy(), base.adata.obs['age'].to_numpy())
    via_weeks = build_maturity_reference(
        same, donor_column='donor', donor_ages={k: v / 7 for k, v in days.items()},
        cell_type_column='cell_type', dataset_column='dataset', source='X', age_unit='weeks')
    via_weeks_wd = build_maturity_reference(
        same, donor_column='donor', donor_ages=week_day, cell_type_column='cell_type',
        dataset_column='dataset', source='X', age_unit='weeks')
    np.testing.assert_allclose(via_weeks.adata.obs['age'].to_numpy(), via_weeks_wd.adata.obs['age'].to_numpy())
    np.testing.assert_allclose(via_weeks.adata.obs['age'].to_numpy(), base.adata.obs['age'].to_numpy() / 7)


def test_sample_level_and_missing_cell_types(small):
    query, ref, _, _ = small
    ref2 = ref.copy()
    ct = ref2.obs['cell_type'].astype(object).to_numpy().copy()
    mask = ((ref2.obs['dataset'] == 'D0') & (ref2.obs['donor'] == 'd0')
            & (ref2.obs['cell_type'] == 'A')).to_numpy()
    ct[np.flatnonzero(mask)[:2]] = None
    ref2.obs['cell_type'] = pd.Series(ct, index=ref2.obs.index)
    at_ct = build_maturity_reference(ref2, **BUILD_ARGS)
    assert 'nan' not in set(at_ct.adata.obs['cell_type'])
    row = at_ct.adata.obs[(at_ct.adata.obs['dataset'] == 'D0') & (at_ct.adata.obs['donor'] == 'd0')
                          & (at_ct.adata.obs['cell_type'] == 'A')]
    assert row['n_cells'].iloc[0] == 20
    # level='sample' ignores cell_type_column and cell_type_map and counts every cell
    sampled = build_maturity_reference(
        ref2, donor_column='donor', age_column='age', cell_type_column='cell_type',
        dataset_column='dataset', source='X', level='sample', cell_type_map={'D9': {'A': 'B'}})
    assert set(sampled.adata.obs['cell_type']) == {'all'}
    assert (sampled.adata.obs['n_cells'] == 44).all()
    assert len(sampled.adata.obs) == 3 * 4
    assert list(sampled.adata.obs_names) == sorted(f'{d}|{k}|all' for d in ['D0', 'D1', 'D2']
                                                   for k in ['d0', 'd1', 'd2', 'd3'])
    res = estimate_maturity(query, reference=sampled,
                            **dict(REF_ARGS, source='X', reference_source=None, level='sample'))
    assert set(res['estimates']['cell_type']) == {'all'}
    assert len(res['estimates']) == 3


def test_cell_type_map_both_forms_merge_counts(small, built):
    _, ref, _, _ = small
    base = built.adata
    merged = build_maturity_reference(ref, **dict(BUILD_ARGS, cell_type_map={'A': 'X', 'B': 'X'}))
    a = merged.adata
    assert set(a.obs['cell_type']) == {'X'}
    assert len(a.obs) == 12 and (a.obs['n_cells'] == 44).all()
    for i in range(a.n_obs):
        row = a.obs.iloc[i]
        part = base.obs[(base.obs['dataset'] == row['dataset']) & (base.obs['donor'] == row['donor'])]
        pos = base.obs_names.get_indexer(part.index)
        assert row['total_counts'] == part['total_counts'].sum()
        np.testing.assert_array_equal(a.X[i].toarray().ravel(),
                                      np.asarray(base.X[pos].sum(axis=0)).ravel())
    # unmapped labels are kept
    partial = build_maturity_reference(ref, **dict(BUILD_ARGS, cell_type_map={'A': 'proximal'}))
    assert set(partial.adata.obs['cell_type']) == {'proximal', 'B'}
    # per-dataset form
    per_dataset = build_maturity_reference(
        ref, **dict(BUILD_ARGS, cell_type_map={'D0': {'A': 'X', 'B': 'X'}, 'D1': {'A': 'Y'}, 'D2': {}}))
    obs = per_dataset.adata.obs
    assert set(obs.loc[obs['dataset'] == 'D0', 'cell_type']) == {'X'}
    assert set(obs.loc[obs['dataset'] == 'D1', 'cell_type']) == {'Y', 'B'}
    assert set(obs.loc[obs['dataset'] == 'D2', 'cell_type']) == {'A', 'B'}
    # mixed forms or unknown dataset
    with pytest.raises(ValueError):
        build_maturity_reference(ref, **dict(BUILD_ARGS, cell_type_map={'A': 'X', 'D0': {'B': 'Y'}}))
    with pytest.raises(ValueError):
        build_maturity_reference(ref, **dict(BUILD_ARGS, cell_type_map={'D9': {'A': 'X'}}))


def test_min_cells_drops_units(small):
    _, ref, _, _ = small
    with pytest.raises(ValueError, match='no reference units'):
        build_maturity_reference(ref, **dict(BUILD_ARGS, min_cells=23))
    keep = np.ones(ref.n_obs, dtype=bool)
    hit = np.flatnonzero((ref.obs['dataset'].to_numpy() == 'D0') & (ref.obs['donor'].to_numpy() == 'd0')
                         & (ref.obs['cell_type'].to_numpy() == 'A'))
    keep[hit[:15]] = False
    partial = build_maturity_reference(ref[keep].copy(), **BUILD_ARGS)
    obs = partial.adata.obs
    assert len(obs) == 23
    assert not ((obs['dataset'] == 'D0') & (obs['donor'] == 'd0') & (obs['cell_type'] == 'A')).any()
    summary = partial.adata.uns['sctidy']['maturity_reference']['summary'].set_index('cell_type')
    assert summary.loc['A', 'units'] == 11 and summary.loc['B', 'units'] == 12


def test_species_renames_deprecated_symbols(small, built):
    _, ref, _, _ = small
    ref2 = ref.copy()
    names = list(ref.var_names)
    names[0] = 'A-C1'
    ref2.var_names = names
    out = build_maturity_reference(ref2, **dict(BUILD_ARGS, species='human'))
    assert 'PLAAT1' in out.adata.var_names and 'A-C1' not in out.adata.var_names
    assert out.adata.var_names[0] == 'PLAAT1'
    assert out.adata.uns['sctidy']['species'] == 'human'
    assert (out.adata.X != built.adata.X).nnz == 0
    with pytest.raises(ValueError):
        build_maturity_reference(ref, **dict(BUILD_ARGS, species='rat'))


def test_shared_genes_and_ensembl_version_merging():
    ds1 = _mini(['G0', 'G1', 'ONLY1'], [[1, 2, 3], [4, 5, 6], [7, 8, 9]])
    ds2 = _mini(['G2', 'G1', 'G0'], [[10, 20, 30], [40, 50, 60], [70, 80, 90]])
    out = build_maturity_reference({'DS1': ds1, 'DS2': ds2}, donor_column='donor',
                                   age_column='age', cell_type_column='cell_type', source='X', min_cells=1)
    a = out.adata
    assert list(a.var_names) == ['G0', 'G1']
    assert list(a.obs['dataset']) == ['DS1'] * 3 + ['DS2'] * 3
    np.testing.assert_array_equal(a.X[:3].toarray(), [[1, 2], [4, 5], [7, 8]])
    np.testing.assert_array_equal(a.X[3:].toarray(), [[30, 20], [60, 50], [90, 80]])
    assert list(a.uns['sctidy']['maturity_reference']['datasets']['dataset']) == ['DS1', 'DS2']
    disjoint = _mini(['H0', 'H1'], [[1, 2], [3, 4], [5, 6]])
    with pytest.raises(ValueError, match='share no gene'):
        build_maturity_reference({'DS1': ds1, 'DS2': disjoint}, donor_column='donor',
                                 age_column='age', cell_type_column='cell_type', source='X', min_cells=1)
    # versions stripped and duplicates summed
    vds = _mini(['ENSG00000141510.1', 'ENSG00000141510.2', 'G0'], [[1, 2, 5], [0, 3, 4], [2, 2, 1]])
    vo = build_maturity_reference(vds, donor_column='donor', age_column='age',
                                  cell_type_column='cell_type', source='X', min_cells=1)
    assert list(vo.adata.var_names) == ['ENSG00000141510', 'G0']
    np.testing.assert_array_equal(vo.adata.X[:, 0].toarray().ravel(), [3, 3, 4])
    np.testing.assert_array_equal(vo.adata.X[:, 1].toarray().ravel(), [5, 4, 1])
    assert list(vo.adata.obs['total_counts']) == [8, 7, 5]
    cross = build_maturity_reference(
        {'A': _mini(['ENSG00000141510.1'], [[1], [2], [3]]),
         'B': _mini(['ENSG00000141510.2'], [[4], [5], [6]])},
        donor_column='donor', age_column='age', cell_type_column='cell_type', source='X', min_cells=1)
    assert list(cross.adata.var_names) == ['ENSG00000141510']
    np.testing.assert_array_equal(cross.adata.X.toarray().ravel(), [1, 2, 3, 4, 5, 6])


def test_write_h5ad_round_trip(small, built, tmp_path):
    query, _, _, _ = small
    path = tmp_path / 'maturity_ref.h5ad'
    built.adata.copy().write_h5ad(path)
    reloaded = ad.read_h5ad(path)
    root = reloaded.uns['sctidy']
    assert root['maturity_reference']['kind'] == 'sctidy_maturity_reference_v1'
    assert list(reloaded.obs.columns) == ['donor', 'cell_type', 'dataset', 'age', 'n_cells', 'total_counts']
    res = estimate_maturity(query, reference=reloaded, **dict(REF_ARGS, source='X', reference_source=None))
    assert len(res['estimates']) == 6
    assert res['estimates']['age'].notna().all()


def test_sctidy_object_input_and_method_form(small, built):
    _, ref, _, _ = small
    obj = sctidy_object(ref)
    via_obj = build_maturity_reference(obj, **BUILD_ARGS)
    via_method = obj.build_maturity_reference(
        donor_column='donor', age_column='age', cell_type_column='cell_type',
        dataset_column='dataset', source='X')
    assert isinstance(via_obj, sctidy_object) and isinstance(via_method, sctidy_object)
    _same(via_obj, built)
    _same(via_method, built)


def test_validation_errors(small):
    _, ref, _, _ = small

    def call(**overrides):
        return build_maturity_reference(ref, **dict(BUILD_ARGS, **overrides))

    with pytest.raises(ValueError):
        call(level='all')
    with pytest.raises(ValueError):
        call(cell_type_column=None)
    with pytest.raises(ValueError, match='exactly one'):
        call(age_column=None)
    with pytest.raises(ValueError, match='exactly one'):
        call(donor_ages={'d0': 1.0})
    with pytest.raises(ValueError):
        call(age_unit='months')
    with pytest.raises(ValueError):
        call(donor_column='nope')
    with pytest.raises(ValueError):
        call(age_column='nope')
    with pytest.raises(ValueError):
        call(cell_type_column='nope')
    with pytest.raises(ValueError):
        call(min_cells=0)
    with pytest.raises(ValueError):
        call(min_cells=True)
    with pytest.raises(ValueError):
        call(min_donors=2)
    with pytest.raises(ValueError):
        call(min_donors=True)
    with pytest.raises(ValueError):
        call(species='rat')
    with pytest.raises(ValueError):
        call(age_column=None, donor_ages={'d0': 51.0})
    # missing age in the column
    missing_age = ref.copy()
    missing_age.obs.iloc[0, missing_age.obs.columns.get_loc('age')] = np.nan
    with pytest.raises(ValueError, match='missing age'):
        build_maturity_reference(missing_age, **BUILD_ARGS)
    # conflicting ages within one (dataset, donor)
    conflict = ref.copy()
    hit = np.flatnonzero((conflict.obs['dataset'].to_numpy() == 'D0')
                         & (conflict.obs['donor'].to_numpy() == 'd0'))[0]
    conflict.obs.iloc[hit, conflict.obs.columns.get_loc('age')] += 1.0
    with pytest.raises(ValueError, match='conflicting'):
        build_maturity_reference(conflict, **BUILD_ARGS)
    # donor_ages without dataset: conflicting rows and NaN
    with pytest.raises(ValueError, match='conflicting'):
        call(age_column=None, donor_ages=pd.DataFrame({'donor': ['d0', 'd0'], 'age': [10.0, 20.0]}))
    with pytest.raises(ValueError, match='missing age'):
        call(age_column=None, donor_ages={'d0': np.nan})
    # bad reference inputs
    with pytest.raises(ValueError):
        build_maturity_reference({}, donor_column='donor', age_column='age', cell_type_column='cell_type')
    with pytest.raises((TypeError, ValueError)):
        build_maturity_reference({'D0': 'not an object'}, donor_column='donor', age_column='age',
                                 cell_type_column='cell_type')
    with pytest.raises(TypeError):
        build_maturity_reference('not an object', donor_column='donor', age_column='age',
                                 cell_type_column='cell_type')


def test_min_donors_and_age_spread_errors():
    two = _mini(['G0', 'G1'], [[1, 2], [3, 4]], donors=['d0', 'd1'], ages=[10.0, 20.0])
    with pytest.raises(ValueError, match=r"'A' \(2 donors, 2 ages\)"):
        build_maturity_reference(two, donor_column='donor', age_column='age',
                                 cell_type_column='cell_type', source='X', min_cells=1)
    flat = _mini(['G0', 'G1'], [[1, 2], [3, 4], [5, 6]], ages=[50.0, 50.0, 50.0])
    with pytest.raises(ValueError, match=r"'A' \(3 donors, 1 ages\)"):
        build_maturity_reference(flat, donor_column='donor', age_column='age',
                                 cell_type_column='cell_type', source='X', min_cells=1)
    ok = _mini(['G0', 'G1'], [[1, 2], [3, 4], [5, 6]])
    out = build_maturity_reference(ok, donor_column='donor', age_column='age',
                                   cell_type_column='cell_type', source='X', min_cells=1)
    assert len(out.adata.obs) == 3
