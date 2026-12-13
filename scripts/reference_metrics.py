"""Recompute selected README measurements with the repository's synthetic fixtures.

Run from the repository root with python -B -m scripts.reference_metrics.
Requires the test dependencies. No network or R installation is needed.
"""
import json

import numpy as np
import pandas as pd
import pytest

from tests.annotation import test_sc_find_all_markers_oracle as markers
from tests.annotation import test_score_markers_oracle as scran
from tests.integration import test_harmony_r_port as harmony
from tests.pp import test_sc_cell_cycle_oracle as cycle
from tests.pp import test_scale_data_seurat as scaling
from tests.pp import test_seurat_lognorm_hvg_consensus as seurat


def preprocessing():
    a = seurat.w.normalize_log1p(seurat._cc_counts(), source='layer:counts',
                                 target_sum=1e4, route='seurat')
    got, ref = a.layers['lognorm'].tocsr(), seurat._cc_seurat_data()
    got.sort_indices()
    ref.sort_indices()
    np.testing.assert_array_equal(got.indptr, ref.indptr)
    np.testing.assert_array_equal(got.indices, ref.indices)
    np.testing.assert_array_equal(got.data.view('uint64'), ref.data.view('uint64'))
    print('normalize_log1p: bitwise matches', got.nnz)

    _, consensus = seurat._split_oracle()
    out = seurat.w.select_highly_variable(seurat._vst_adata(), source='layer:counts',
                                         route='seurat', n_top_genes=200,
                                         batch_column='sample', batch_combine='seurat')
    ordered = out.var.loc[out.var.highly_variable, 'highly_variable_rank'].sort_values().index
    np.testing.assert_array_equal(sorted(ordered), sorted(consensus))
    positions = sum(x == y for x, y in zip(ordered, consensus, strict=True))
    if positions < 180:
        raise AssertionError('Fewer than 180 matching ranks')
    print('select_highly_variable: same set', len(ordered), 'same rank', positions)

    a, genes = scaling.oracle.__wrapped__()
    errors = []
    for case, (regress, clip) in scaling.CASES.items():
        out = scaling.scale_data(a, source='layer:data', route='seurat',
                                 vars_to_regress=regress or None, max_value=clip,
                                 mask_var='use', allow_dense=True)
        expected = np.fromfile(scaling.FIX / f'scale_{case}.f64', '<f8').reshape(a.n_obs, len(genes))
        actual = out.layers['scaled'][:, a.var_names.get_indexer(genes)].toarray()
        np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=0)
        errors.append(np.max(np.abs(actual - expected)))
    print('scale_data: cases', len(errors), 'max absolute error', max(errors))


def scoring():
    a, ref = cycle.adata.__wrapped__(), cycle.expected.__wrapped__()
    errors = []
    for name, split in [('joined', None), ('split', 'sample')]:
        out = cycle.score_cell_cycle(a, source='layer:data', split_column=split, **cycle._cc_lists(a))
        np.testing.assert_array_equal(out.obs['Phase'].to_numpy(), ref[f'{name}_Phase'].to_numpy())
        for phase in ['S', 'G2M']:
            actual = out.obs[f'{phase}_Score'].to_numpy()
            expected = cycle._num(ref, f'{name}_{phase}')
            np.testing.assert_allclose(actual, expected, **cycle.TOL)
            errors.append(np.max(np.abs(actual - expected)))
    print('score_cell_cycle: phase matches', 2 * len(ref), 'max absolute error', max(errors))

    errors = []
    modules = json.loads((cycle.FIX / 'modules.json').read_text())
    for bins, controls, seed, name in [(24, 50, 1, 'mod1'), (10, 100, 7, 'mod2')]:
        with pytest.warns(UserWarning, match='absent from the source'):
            out = cycle.add_module_score(a, source='layer:data', features=modules,
                                         n_bins=bins, n_ctrl=controls, random_seed=seed)
        for group in 'AB':
            actual = out.obs[f'Mod{group}'].to_numpy()
            expected = cycle._num(ref, f'{name}_{group}')
            np.testing.assert_allclose(actual, expected, **cycle.TOL)
            errors.append(np.max(np.abs(actual - expected)))
    print('add_module_score: scores', 4 * len(ref), 'max absolute error', max(errors))


def marker_results():
    data = markers.data.__wrapped__()
    n_rows, errors = 0, []
    for case, options in markers.CASES.items():
        with pytest.warns(UserWarning, match="'tiny'"):
            got = markers.find_all_markers(data, source='layer:data', groupby='cl', **options)
        ref = pd.read_csv(markers.FIX / f'markers_{case}.tsv', sep='\t').rename(columns={
            'pct.1': 'pct_1', 'pct.2': 'pct_2', 'gene': 'gene_id', 'p_val': 'p_value',
            'p_val_adj': 'adjusted_p_value', 'avg_log2FC': 'avg_log2_fc'})
        for col in ['gene_id', 'cluster']:
            np.testing.assert_array_equal(got[col].astype(str).to_numpy(), ref[col].astype(str).to_numpy())
        n_rows += len(ref)
        for col in ['avg_log2_fc', 'p_value', 'adjusted_p_value', 'pct_1', 'pct_2']:
            x, y = got[col].to_numpy(), ref[col].to_numpy()
            np.testing.assert_allclose(x, y, rtol=1e-12, atol=0)
            nz = y != 0
            errors.append(np.max(np.abs((x[nz] - y[nz]) / y[nz]), initial=0))
    print('find_all_markers: ordered rows', n_rows, 'max relative error', max(errors))

    n_ranks = 0
    for case in ['main', 'tiny']:
        tables = scran.score_markers(scran._adata(case), source='X', groupby='g')
        groups = (scran.FIX / f'{case}_names.txt').read_text().split()
        np.testing.assert_array_equal(list(tables), groups)
        for group, table in tables.items():
            expected = scran._read(f'{case}_{group}.tsv').set_index('gene')
            scran._check(table, expected)
            n_ranks += int(expected.filter(regex=r'^rank\.').notna().sum().sum())
    print('score_markers: matching nonmissing ranks', n_ranks)


def integration():
    a = harmony.HarmonyRBackendApiTests()._adata()
    out = harmony.run_harmony(a, batch_column='batch', backend='harmony_r', random_seed=42, lamb=1)
    ref = harmony._reference('seurat')
    error = np.max(np.abs(out.obsm['X_pca_harmony'] - ref)) / np.max(np.abs(ref))
    if not error < 1e-4:
        raise AssertionError(f'Harmony scaled error {error} exceeds limit')
    print('run_harmony: max absolute error / max absolute reference', error)


if __name__ == '__main__':
    preprocessing()
    scoring()
    marker_results()
    integration()
