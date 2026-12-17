"""Vendored infercnvpy 0.6.1 (sc_cnv): oracle equality, contracts, storage (synthetic only)."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from sctidy.core.history import get_history, methods_text
from sctidy.annotation.cnv import run_infercnv, score_cnv, score_ithcna, score_ithgex
from sctidy.core.tidy_object import sctidy_object

ROOT = Path(__file__).resolve().parents[2]
needs_infercnvpy = pytest.mark.skipif(importlib.util.find_spec('infercnvpy') is None,
                                       reason='optional upstream infercnvpy (oracle) not installed')
CHROMOSOMES = ['chr1', 'chr2', 'chr10', 'chr3', 'chrX', 'chrM', '7']
SIZES = [90, 70, 60, 50, 30, 10, 10]


def _adata(storage=sparse.csr_matrix, n=48, seed=0):
    """Log-normalised-like counts with a chr2 gain and chr3 loss in tumour cells."""
    rng = np.random.default_rng(seed)
    chromosome = np.repeat(CHROMOSOMES, SIZES).astype(object)
    g = len(chromosome)
    var = pd.DataFrame({'chromosome': chromosome, 'start': rng.permutation(g) * 1000 + 1},
                       index=[f'g{i}' for i in range(g)])
    var['end'] = var['start'] + 500
    var.loc['g4', 'chromosome'] = np.nan
    cell_type = np.array(['T', 'B', 'tumor', 'tumor'] * (n // 4))
    lam = np.full((n, g), 1.5)
    tumor = cell_type == 'tumor'
    lam[np.ix_(tumor, np.flatnonzero(chromosome == 'chr2')[10:50])] *= 3
    lam[np.ix_(tumor, np.flatnonzero(chromosome == 'chr3')[:40])] *= .2
    x = np.log1p(rng.poisson(lam).astype(np.float64))
    obs = pd.DataFrame({'cell_type': pd.Categorical(cell_type),
                        'patient': np.where(np.arange(n) < n // 2, 'p1', 'p2')},
                       index=[f'c{i}' for i in range(n)])
    a = ad.AnnData(storage(x), obs=obs, var=var)
    a.layers['lognorm'] = storage(x * 1.0)
    a.uns['sctidy'] = {'sources': {'X': {'kind': 'log1p_normalized'}}}   # source=None reads X
    return a


def _quiet(function, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return function(*args, **kwargs)


def _strip_history(a):
    a = a.copy()
    a.uns.pop('sctidy', None)
    return a


def _assert_same_sparse(actual, expected):
    assert sparse.issparse(actual) and sparse.issparse(expected)
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert (actual != expected).nnz == 0


REFERENCES = {
    'categories': dict(reference_column='cell_type', reference_categories=['T', 'B']),
    'single': dict(reference_column='cell_type', reference_categories='T'),
    'mean': dict(),
    'array': 'array',
}


def _upstream_reference(name, a):
    if name == 'categories':
        return dict(reference_key='cell_type', reference_cat=['T', 'B'])
    if name == 'single':
        return dict(reference_key='cell_type', reference_cat='T')
    if name == 'array':
        return dict(reference=_reference_array(a))
    return {}


def _reference_array(a):
    x = a.X.toarray() if sparse.issparse(a.X) else np.asarray(a.X)
    return np.vstack([x[:8].mean(axis=0), x[8:16].mean(axis=0)])


@needs_infercnvpy
@pytest.mark.parametrize('storage,reference,chunk,genes,threshold', [
    (sparse.csr_matrix, 'categories', 7, True, 1.5),
    (np.asarray, 'categories', 5000, False, 1.5),
    (sparse.csc_matrix, 'single', 10, True, 1.0),
    (sparse.csr_matrix, 'mean', 16, False, None),
    (np.asarray, 'array', 9, True, 1.5),
    (sparse.csr_matrix, 'single', 48, False, 2.0),
])
def test_matches_installed_infercnvpy(storage, reference, chunk, genes, threshold):
    import infercnvpy  # Independent installed upstream oracle only.
    a = _adata(storage)
    before = a.copy()
    options = dict(window_size=25, step=4, dynamic_threshold=threshold, lfc_clip=2.5)
    expected = a.copy()
    _quiet(infercnvpy.tl.infercnv, expected, **_upstream_reference(reference, a), chunksize=chunk,
           n_jobs=1, calculate_gene_values=genes, **options)
    ours = REFERENCES[reference]
    ours = dict(reference=_reference_array(a)) if ours == 'array' else ours
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        actual = run_infercnv(a, **ours, chunk_size=chunk, calculate_gene_values=genes, **options)
    messages = [str(w.message) for w in caught]
    assert any('Skipped 1 genes' in m for m in messages)
    assert any('mean of all cells' in m for m in messages) == (reference == 'mean')
    _assert_same_sparse(actual.obsm['X_cnv'], expected.obsm['X_cnv'])
    assert actual.uns['cnv']['chr_pos'] == {k: int(v) for k, v in expected.uns['cnv']['chr_pos'].items()}
    assert list(actual.uns['cnv']['chr_pos']) == ['chr1', 'chr2', 'chr3', 'chr10']
    assert all(type(v) is int for v in actual.uns['cnv']['chr_pos'].values())
    if genes:
        np.testing.assert_array_equal(actual.layers['cnv_gene_values'], expected.layers['gene_values_cnv'])
        assert 'gene_values_cnv' not in actual.layers
    else:
        assert 'cnv_gene_values' not in actual.layers
    assert actual.obsm['X_cnv'].nnz > 0
    # Scores on the same CNV matrix and groupings.
    for column in ('cell_type', 'patient'):
        scored = score_ithgex(score_ithcna(score_cnv(actual, groupby=column), groupby=column),
                              groupby=column)
        _quiet(infercnvpy.tl.cnv_score, expected, groupby=column)
        _quiet(infercnvpy.tl.ithcna, expected, column)
        _quiet(infercnvpy.tl.ithgex, expected, column)
        for key in ('cnv_score', 'ithcna', 'ithgex'):
            assert scored.obs[key].dtype == np.float64
            np.testing.assert_array_equal(scored.obs[key].to_numpy(), expected.obs[key].to_numpy())
        if threshold is None:  # thresholded all-zero CNV rows make upstream correlations NaN
            assert np.isfinite(scored.obs['ithcna']).all()
    pd.testing.assert_frame_equal(a.obs, before.obs)
    assert not a.obsm and a.uns == before.uns and list(a.layers) == ['lognorm']


@needs_infercnvpy
def test_layer_and_raw_sources_match_upstream():
    import infercnvpy
    a = _adata()
    a.X = sparse.csr_matrix(a.shape)  # Must not be used.
    expected = a.copy()
    _quiet(infercnvpy.tl.infercnv, expected, reference_key='cell_type', reference_cat=['T', 'B'],
           window_size=20, step=3, chunksize=11, n_jobs=1, layer='lognorm',
           calculate_gene_values=True)
    layer = _quiet(run_infercnv, a, source='layer:lognorm', reference_column='cell_type',
                   reference_categories=['T', 'B'], window_size=20, step=3, chunk_size=11,
                   calculate_gene_values=True)
    _assert_same_sparse(layer.obsm['X_cnv'], expected.obsm['X_cnv'])
    np.testing.assert_array_equal(layer.layers['cnv_gene_values'], expected.layers['gene_values_cnv'])
    b = a.copy()
    b.raw = ad.AnnData(a.layers['lognorm'].copy(), obs=a.obs[[]], var=a.var.copy())
    raw = _quiet(run_infercnv, b, source='raw', reference_column='cell_type',
                 reference_categories=['T', 'B'], window_size=20, step=3, chunk_size=11,
                 calculate_gene_values=True)
    _assert_same_sparse(raw.obsm['X_cnv'], expected.obsm['X_cnv'])
    np.testing.assert_array_equal(raw.layers['cnv_gene_values'], expected.layers['gene_values_cnv'])
    up = expected.copy()
    up.obs['cluster'] = np.where(np.arange(a.n_obs) % 3 == 0, 'k0', 'k1')
    ours = layer.copy()
    ours.obs['cluster'] = up.obs['cluster'].to_numpy()
    _quiet(infercnvpy.tl.ithgex, up, 'cluster', layer='lognorm')
    scored = _quiet(score_ithgex, ours, groupby='cluster', source='layer:lognorm')
    np.testing.assert_array_equal(scored.obs['ithgex'].to_numpy(), up.obs['ithgex'].to_numpy())


def test_scanpy_free_runtime_and_vendor_provenance(tmp_path):
    script = tmp_path / 'smoke.py'
    script.write_text('import sys\nsys.path.insert(0, ' + repr(str(ROOT)) + ')\n' + textwrap.dedent('''
        import importlib.abc
        class Reject(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in {'infercnvpy', 'scanpy', 'tqdm'}:
                    raise AssertionError('Forbidden import: ' + fullname)
        sys.meta_path.insert(0, Reject())
        import warnings
        import numpy as np, pandas as pd, anndata as ad
        from sctidy.annotation.cnv import run_infercnv, score_cnv, score_ithcna, score_ithgex
        rng = np.random.default_rng(1)
        var = pd.DataFrame({'chromosome': ['chr1'] * 30 + ['chr2'] * 30, 'start': np.arange(60),
                            'end': np.arange(60) + 1}, index=[f'g{i}' for i in range(60)])
        a = ad.AnnData(np.log1p(rng.poisson(2., (12, 60)).astype(float)), var=var,
                       obs=pd.DataFrame({'g': ['a', 'b'] * 6}, index=[f'c{i}' for i in range(12)]))
        out = run_infercnv(a, source='X', reference_column='g', reference_categories='a',
                           window_size=10, step=2, chunk_size=5)
        out = score_ithgex(score_ithcna(score_cnv(out, groupby='g'), groupby='g'), groupby='g',
                           source='X')
        assert out.obsm['X_cnv'].shape == (12, 22)
        assert not any(n.split('.')[0] in {'infercnvpy', 'scanpy', 'tqdm'} for n in sys.modules)
        print('vendored infercnv smoke passed')
    '''))
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MPLBACKEND='Agg')
    result = subprocess.run([sys.executable, '-B', '-I', str(script)], cwd=tmp_path, env=env,
                            text=True, capture_output=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'smoke passed' in result.stdout
    vendor = ROOT / 'sctidy' / '_vendor' / 'infercnvpy'
    manifest = json.loads((vendor / 'SOURCE_MANIFEST.json').read_text())
    import hashlib
    assert manifest['version'] == '0.6.1'
    assert hashlib.sha256((vendor / 'LICENSE').read_bytes()).hexdigest() == manifest['license_sha256']
    for name in ('_infercnv.py', '_scores.py', '_util.py', '__init__.py', 'omitted'):
        assert name in manifest['changes']
    from sctidy._vendor import infercnvpy as backend
    assert backend.__version__ == '0.6.1'


def test_default_copy_inplace_and_wrapper_passthrough():
    a = _adata()
    before = a.copy()
    out = _quiet(run_infercnv, a, reference_column='cell_type', reference_categories=['T', 'B'],
                 window_size=20, step=5)
    assert out is not a and isinstance(out, ad.AnnData)
    assert not a.obsm and 'cnv' not in a.uns
    np.testing.assert_array_equal(a.X.toarray(), before.X.toarray())
    pd.testing.assert_frame_equal(a.var, before.var)
    out.obs['cluster'] = np.where(np.arange(a.n_obs) < 20, 'x', 'y')
    snapshot = out.copy()
    scored = score_cnv(out, groupby='cluster')
    assert 'cnv_score' not in out.obs
    _assert_same_sparse(out.obsm['X_cnv'], snapshot.obsm['X_cnv'])
    obj = sctidy_object(a.copy())
    wrapped = _quiet(run_infercnv, obj, reference_column='cell_type',
                     reference_categories=['T', 'B'], window_size=20, step=5)
    assert isinstance(wrapped, sctidy_object) and wrapped is not obj
    _assert_same_sparse(wrapped.adata.obsm['X_cnv'], out.obsm['X_cnv'])
    assert 'X_cnv' not in obj.adata.obsm
    same = _quiet(run_infercnv, obj, reference_column='cell_type', reference_categories=['T', 'B'],
                  window_size=20, step=5, inplace=True)
    assert same is obj and 'X_cnv' in obj.adata.obsm
    obj.adata.obs['cluster'] = out.obs['cluster'].to_numpy()
    for function, key in ((score_cnv, 'cnv_score'), (score_ithcna, 'ithcna'), (score_ithgex, 'ithgex')):
        result = function(obj, groupby='cluster')
        assert isinstance(result, sctidy_object) and key not in obj.adata.obs
        np.testing.assert_array_equal(result.adata.obs[key], function(out, groupby='cluster').obs[key])
        assert function(obj, groupby='cluster', inplace=True) is obj and key in obj.adata.obs
    assert scored.obs['cnv_score'].nunique() == 2


def test_overwrite_family_and_singleton_groups():
    a = _quiet(run_infercnv, _adata(), reference_column='cell_type', reference_categories='T',
               window_size=20, step=5, dynamic_threshold=None, calculate_gene_values=True)
    for kwargs in ({}, dict(calculate_gene_values=True)):
        with pytest.raises(ValueError, match='CNV outputs exist'):
            run_infercnv(a, reference_column='cell_type', reference_categories='T', **kwargs)
    other = _quiet(run_infercnv, a, reference_column='cell_type', reference_categories='T',
                   window_size=20, step=5, key_added='cnv_t')
    assert {'X_cnv', 'X_cnv_t'} <= set(other.obsm) and 'cnv_gene_values' in other.layers
    replaced = _quiet(run_infercnv, a, reference_column='cell_type', reference_categories='B',
                      window_size=20, step=5, overwrite=True)
    assert 'cnv_gene_values' not in replaced.layers
    assert (replaced.obsm['X_cnv'] != a.obsm['X_cnv']).nnz > 0
    a.obs['group'] = ['solo'] + ['rest'] * (a.n_obs - 1)
    for function, key in ((score_ithcna, 'ithcna'), (score_ithgex, 'ithgex'), (score_cnv, 'cnv_score')):
        out = _quiet(function, a, groupby='group')
        assert np.isfinite(out.obs[key].iloc[1:]).all()
        assert np.isnan(out.obs[key].iloc[0]) == (key != 'cnv_score')
        with pytest.raises(ValueError, match='exists'):
            function(out, groupby='group')
        again = _quiet(function, out, groupby='group', overwrite=True)
        np.testing.assert_array_equal(again.obs[key], out.obs[key])


def test_h5ad_round_trip_history_and_methods_text(tmp_path):
    a = _adata()
    out = _quiet(run_infercnv, a, reference_column='cell_type', reference_categories=['T', 'B'],
                 window_size=20, step=5, chunk_size=13, calculate_gene_values=True)
    out = score_ithgex(score_ithcna(score_cnv(out, groupby='patient'), groupby='patient'),
                       groupby='patient')
    path = tmp_path / 'cnv.h5ad'
    out.write_h5ad(path)
    back = ad.read_h5ad(path)
    _assert_same_sparse(back.obsm['X_cnv'], out.obsm['X_cnv'])
    assert {k: int(v) for k, v in back.uns['cnv']['chr_pos'].items()} == out.uns['cnv']['chr_pos']
    np.testing.assert_array_equal(back.layers['cnv_gene_values'], out.layers['cnv_gene_values'])
    for key in ('cnv_score', 'ithcna', 'ithgex'):
        np.testing.assert_array_equal(back.obs[key].to_numpy(), out.obs[key].to_numpy())
    functions = list(get_history(back)['function'])
    assert functions == ['run_infercnv', 'score_cnv', 'score_ithcna', 'score_ithgex']
    text = methods_text(back)
    assert 'vendored infercnvpy 0.6.1' in text and 'ITHCNA' in text and 'ITHGEX' in text
    assert "reference_column='cell_type'" in text and 'window_size=20' in text
    body = text.split('\nReferences\n')[0]
    assert 'chunk_size=13' in body  # result-affecting execution parameter is stated
    assert 'key_added' not in body and 'n_jobs' not in body


def test_validation_errors_do_not_mutate():
    a = _adata()
    before = a.copy()
    bad = [
        (dict(n_jobs=2), ValueError, 'multi-threaded'),
        (dict(source='lognorm'), ValueError, 'source'),
        (dict(source='layer:absent'), ValueError, 'source'),
        (dict(reference=np.zeros(3)), ValueError, 'shape'),
        (dict(reference=np.zeros(a.n_vars), reference_column='cell_type'), ValueError, 'mutually exclusive'),
        (dict(reference_column='cell_type'), ValueError, 'together'),
        (dict(reference_column='absent', reference_categories='T'), ValueError, 'existing obs column'),
        (dict(reference_column='cell_type', reference_categories=['T', 'NK']), ValueError, 'NK'),
        (dict(window_size=0), ValueError, 'window_size'),
        (dict(step=1.5), ValueError, 'step'),
        (dict(chunk_size=True), ValueError, 'chunk_size'),
        (dict(lfc_clip=-1), ValueError, 'lfc_clip'),
        (dict(dynamic_threshold=np.inf), ValueError, 'dynamic_threshold'),
        (dict(exclude_chromosomes='chrX'), TypeError, 'exclude_chromosomes'),
        (dict(key_added='CNV'), ValueError, 'snake_case'),
        (dict(key_added='cnv.v1'), ValueError, 'snake_case'),
        (dict(calculate_gene_values=1), TypeError, 'calculate_gene_values'),
        (dict(overwrite=None), TypeError, 'overwrite'),
        (dict(inplace=np.bool_(True)), TypeError, 'inplace'),
        (dict(exclude_chromosomes=['chr1', 'chr2', 'chr3', 'chr10', 'chrX']), ValueError, "'chr'-prefixed"),
    ]
    for kwargs, error, match in bad:
        with pytest.raises(error, match=match):
            run_infercnv(a, **kwargs)
    for column, message in (('end', 'missing'), ('start', 'missing')):
        b = a.copy()
        del b.var[column]
        with pytest.raises(ValueError, match=message):
            run_infercnv(b)
    b = a.copy()
    b.var['start'] = b.var['start'].astype(str)
    with pytest.raises(ValueError, match='start must be numeric'):
        run_infercnv(b)
    b = a.copy()
    b.X = b.X.toarray()
    b.X[0, 0] = np.nan
    with pytest.raises(ValueError, match='finite'):
        run_infercnv(b)
    b = a.copy()
    b.raw = ad.AnnData(a.X.copy(), obs=a.obs[[]], var=a.var.rename(index=lambda s: s + '_raw'))
    with pytest.raises(ValueError, match='raw.var_names'):
        run_infercnv(b, source='raw', calculate_gene_values=True)
    with pytest.raises(ValueError, match='view inplace'):
        run_infercnv(a[:10], inplace=True)
    with pytest.raises(TypeError, match='AnnData or sctidy_object'):
        run_infercnv(a.X)
    out = _quiet(run_infercnv, a, window_size=20, step=5)
    out.obs['cluster'] = 'one'
    out.obs.loc['c0', 'cluster'] = np.nan
    for function in (score_cnv, score_ithcna, score_ithgex):
        with pytest.raises(ValueError, match='groupby'):
            function(out, groupby='absent')
        with pytest.raises(ValueError, match='missing values'):
            function(out, groupby='cluster')
        with pytest.raises(ValueError, match='differ from groupby'):
            function(out, groupby='patient', key_added='patient')
    for function in (score_cnv, score_ithcna):
        with pytest.raises(ValueError, match="use reduction='cnv'"):
            function(out, groupby='patient', reduction='X_cnv')
        with pytest.raises(KeyError, match='unknown reduction'):
            function(out, groupby='patient', reduction='cnv_other')
    with pytest.raises(ValueError, match='source'):
        score_ithgex(out, groupby='patient', source='counts')
    np.testing.assert_array_equal(a.X.toarray(), before.X.toarray())
    pd.testing.assert_frame_equal(a.obs, before.obs)
    pd.testing.assert_frame_equal(a.var, before.var)
    assert not a.obsm and a.uns == before.uns
