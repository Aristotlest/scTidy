"""Vendored pyMN (gillislab commit 6a2ef10) behind run_metaneighbor: oracle equality and contracts.

Synthetic data only. The installed pyMN (distribution pyMetaNeighbor, import ``pymn``) is a
test-only oracle, imported inside the tests and skipped when absent. Its package
``__init__`` imports matplotlib/seaborn/upsetplot through ``pymn.plotting``; the oracle is
imported before any warnings filter is tightened.
"""
import base64
import copy
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from sctidy.annotation.metaneighbor import run_metaneighbor
from sctidy.core.tidy_object import sctidy_object

ROOT = Path(__file__).resolve().parents[2]
VENDOR = ROOT / 'sctidy' / '_vendor' / 'pymn'
FORBIDDEN = ('pymn', 'bottleneck', 'networkx', 'matplotlib', 'seaborn', 'upsetplot')
needs_oracle = pytest.mark.skipif(importlib.util.find_spec('pymn') is None,
                                  reason='optional upstream pyMN (oracle) not installed')


def _adata(n_per=30, n_genes=200, seed=0, dense=False, constant_cell=False):
    """Three studies x four cell types; each type raises its own block of 15 genes."""
    rng = np.random.default_rng(seed)
    blocks, obs = [], []
    for s in range(3):
        for t in range(4):
            mu = np.full(n_genes, 1.0)
            mu[t * 15:(t + 1) * 15] = 6.0
            mu *= 1 + 0.4 * s                        # study-specific depth
            blocks.append(rng.poisson(mu, size=(n_per, n_genes)))
            obs += [(f'study{s}', f'type{t}')] * n_per
    x = np.vstack(blocks).astype(np.float32)
    if constant_cell:
        x[0] = 0
    perm = rng.permutation(len(obs))
    x = x[perm]
    obs = pd.DataFrame([obs[i] for i in perm], columns=['dataset', 'cell_type'],
                       index=[f'c{i}' for i in range(len(obs))])
    obs['dataset'] = pd.Categorical(obs['dataset'])
    obs['cell_type'] = pd.Categorical(obs['cell_type'])
    a = ad.AnnData(X=x if dense else sparse.csr_matrix(x), obs=obs,
                   var=pd.DataFrame(index=[f'g{i}' for i in range(n_genes)]))
    a.layers['counts'] = a.X.copy()
    return a


def _run(a, **kwargs):
    kwargs.setdefault('source', 'X')
    return run_metaneighbor(a, study_column='dataset', label_column='cell_type', **kwargs)


def _oracle_input(a, features=None):
    import pymn
    b = ad.AnnData(X=a.X.copy(), obs=pd.DataFrame({'dataset': a.obs['dataset'].astype(str),
                                                   'cell_type': a.obs['cell_type'].astype(str)},
                                                  index=a.obs_names.copy()),
                   var=pd.DataFrame(index=a.var_names.copy()))
    if features is None:
        b.var['hv'] = pymn.variableGenes(b, study_col='dataset', return_vect=True)
    else:
        b.var['hv'] = b.var_names.isin(features)
    return pymn, b


# ------------------------------------------------------------------ oracle

@needs_oracle
@pytest.mark.parametrize('kwargs', [
    {},
    {'one_vs_best': True},
    {'symmetric_output': False},
    {'node_degree_normalization': False},
    {'fast_version': False},
    {'fast_version': False, 'symmetric_output': False},
])
@pytest.mark.parametrize('dense', [False, True])
def test_matches_installed_pymn(kwargs, dense):
    a = _adata(dense=dense)
    pymn, b = _oracle_input(a)
    ours = _run(a, **kwargs)
    assert ours['features'] == list(b.var_names[b.var['hv']])
    options = dict(study_col='dataset', ct_col='cell_type', var_genes='hv', save_uns=False,
                   fast_version=kwargs.get('fast_version', True),
                   node_degree_normalization=kwargs.get('node_degree_normalization', True))
    ref = pymn.MetaNeighborUS(b, symmetric_output=kwargs.get('symmetric_output', True), **options)
    pd.testing.assert_index_equal(ours['auroc'].index, ref.index)
    pd.testing.assert_index_equal(ours['auroc'].columns, ref.columns)
    np.testing.assert_allclose(ours['auroc'].to_numpy(float), ref.to_numpy(float), rtol=0, atol=1e-12)
    hits = pymn.topHits(b, cell_nv=ref, save_uns=False, threshold=0.95)
    expected = hits.rename(columns={'Study_ID|Celltype_1': 'group_1', 'Study_ID|Celltype_2': 'group_2',
                                    'Mean_AUROC': 'mean_auroc', 'Match_type': 'match_type'})
    got = ours['top_hits'][['group_1', 'group_2', 'mean_auroc', 'match_type']]
    pd.testing.assert_frame_equal(got, expected.reset_index(drop=True), check_dtype=False)
    if kwargs.get('one_vs_best'):
        best = pymn.MetaNeighborUS(b, symmetric_output=False, one_vs_best=True, **options)
        np.testing.assert_allclose(ours['auroc_one_vs_best'].to_numpy(float), best.to_numpy(float),
                                   rtol=0, atol=1e-12)
        pd.testing.assert_index_equal(ours['auroc_one_vs_best'].index, best.index)
    else:
        assert ours['auroc_one_vs_best'] is None


@needs_oracle
def test_matches_installed_pymn_with_given_features_and_a_constant_cell():
    a = _adata(constant_cell=True)
    features = [f'g{i}' for i in range(0, 200, 3)]
    pymn, b = _oracle_input(a, features)
    ours = _run(a, features=features)
    ref = pymn.MetaNeighborUS(b, study_col='dataset', ct_col='cell_type', var_genes='hv',
                              fast_version=True, save_uns=False)
    np.testing.assert_allclose(ours['auroc'].to_numpy(float), ref.to_numpy(float), rtol=0, atol=1e-12)
    assert ours['features'] == features
    assert ours['diagnostics']['n_constant_cells'] == 1


# --------------------------------------------------------------- behaviour

def test_matching_types_are_reciprocal_top_hits_and_split_columns():
    out = _run(_adata())
    hits = out['top_hits']
    assert list(hits.columns) == ['group_1', 'group_2', 'study_1', 'label_1', 'study_2', 'label_2',
                                  'mean_auroc', 'match_type']
    reciprocal = hits[hits['match_type'] == 'Reciprocal_top_hit']
    assert len(reciprocal) and (reciprocal['label_1'] == reciprocal['label_2']).all()
    assert (reciprocal['study_1'] != reciprocal['study_2']).all()
    assert (hits['group_1'] == hits['study_1'] + '|' + hits['label_1']).all()
    auroc = out['auroc']
    assert auroc.shape == (12, 12) and list(auroc.index) == list(auroc.columns)
    np.testing.assert_allclose(auroc.to_numpy(float), auroc.to_numpy(float).T, atol=1e-12)
    sizes = out['diagnostics']['group_sizes']
    assert list(sizes.columns) == ['study', 'label', 'n_cells'] and sizes['n_cells'].sum() == 360


def test_no_top_hits_gives_an_empty_table_with_the_columns():
    rng = np.random.default_rng(3)
    lab = np.repeat(np.arange(6), 25)
    x = rng.poisson(np.ones((len(lab), 120))).astype(float)      # no shared structure
    obs = pd.DataFrame({'dataset': [f's{i // 3}' for i in lab], 'cell_type': [f't{i % 3}' for i in lab]},
                       index=[f'c{i}' for i in range(len(lab))])
    a = ad.AnnData(sparse.csr_matrix(x), obs=obs, var=pd.DataFrame(index=[f'g{i}' for i in range(120)]))
    hits = _run(a, top_hits_threshold=1.0)['top_hits']
    assert hits.empty
    assert list(hits.columns) == ['group_1', 'group_2', 'study_1', 'label_1', 'study_2', 'label_2',
                                  'mean_auroc', 'match_type']


def test_per_cell_monotone_normalization_and_storage_do_not_change_aurocs():
    a = _adata()
    x = a.X.toarray()
    a.layers['lognorm'] = sparse.csr_matrix(np.log1p(x / x.sum(1, keepdims=True) * 1e4))
    features = [f'g{i}' for i in range(60)] + [f'g{i}' for i in range(100, 140)]
    counts = _run(a, source='layer:counts', features=features)['auroc']
    lognorm = _run(a, source='layer:lognorm', features=features)['auroc']
    dense = a.copy()
    dense.X = dense.X.toarray()
    stored = _run(dense, features=features)['auroc']
    np.testing.assert_allclose(counts.to_numpy(float), lognorm.to_numpy(float), rtol=0, atol=1e-12)
    np.testing.assert_allclose(counts.to_numpy(float), stored.to_numpy(float), rtol=0, atol=1e-12)


def test_features_as_var_column_and_source_none_uses_counts_layer():
    a = _adata()
    a.X = sparse.csr_matrix(np.log1p(a.X.toarray()))     # X is not counts; layer:counts is
    a.var['chosen'] = np.arange(a.n_vars) % 2 == 0
    a.uns['sctidy'] = {'sources': {'layer:counts': {'kind': 'counts'}}, 'schema_version': '1.0'}
    out = run_metaneighbor(a, study_column='dataset', label_column='cell_type', features='chosen')
    assert out['parameters']['source'] == 'layer:counts'
    assert out['parameters']['features'] == "var['chosen']"
    assert out['features'] == list(a.var_names[a.var['chosen']])
    explicit = _run(a, source='layer:counts', features='chosen')
    pd.testing.assert_frame_equal(out['auroc'], explicit['auroc'])


def test_object_method_equals_function_and_inputs_are_not_mutated():
    a = _adata()
    before = a.copy()
    obs_before, var_before, uns_before = a.obs.copy(), a.var.copy(), copy.deepcopy(a.uns)
    out = _run(a, one_vs_best=True)
    obj = sctidy_object(a)
    method = obj.run_metaneighbor(study_column='dataset', label_column='cell_type', source='X',
                                  one_vs_best=True)
    for key in ('auroc', 'auroc_one_vs_best', 'top_hits'):
        pd.testing.assert_frame_equal(method[key], out[key])
    assert method['features'] == out['features']
    pd.testing.assert_frame_equal(a.obs, obs_before)
    pd.testing.assert_frame_equal(a.var, var_before)
    assert a.uns == uns_before and set(a.layers) == {'counts'}
    assert (a.X != before.X).nnz == 0


@pytest.mark.parametrize('change,kwargs,error,match', [
    (None, {'study_column': 'missing'}, ValueError, 'study_column must name'),
    (None, {'label_column': 'dataset'}, ValueError, 'must differ'),
    ('numeric', {}, ValueError, 'as strings'),
    ('nan', {}, ValueError, 'missing values'),
    ('blank', {}, ValueError, 'nonblank'),
    ('bar', {}, ValueError, "must not contain '\\|'"),
    ('one_study', {}, ValueError, 'at least two studies'),
    (None, {'one_vs_best': True, 'fast_version': False}, ValueError, 'one_vs_best needs'),
    (None, {'fast_version': 1}, TypeError, 'fast_version must be Python bool'),
    (None, {'top_hits_threshold': 1.5}, ValueError, 'top_hits_threshold'),
    (None, {'top_hits_threshold': True}, ValueError, 'top_hits_threshold'),
    (None, {'max_dense_bytes': 0}, ValueError, 'max_dense_bytes must be'),
    (None, {'features': ['g1', 'nope']}, ValueError, 'not in the source feature axis'),
    (None, {'features': ['g1', 'g1', 'g2']}, ValueError, 'duplicate'),
    (None, {'features': ['g1', 'g2']}, ValueError, 'at least three features'),
    (None, {'features': 'absent'}, ValueError, 'existing boolean var column'),
    (None, {'features': 7}, TypeError, 'features must be'),
    (None, {'features': ['g1', 'g2', 'g3'], 'max_dense_bytes': 10}, ValueError, 'exceeds max_dense_bytes'),
    (None, {'fast_version': False, 'max_dense_bytes': 10**5}, ValueError, 'exceeds max_dense_bytes'),
    ('inf', {}, ValueError, 'nonfinite'),
    (None, {'source': 'layer:absent'}, ValueError, 'source must be'),
])
def test_validation_errors_do_not_mutate(change, kwargs, error, match):
    a = _adata(n_per=10)
    if change == 'numeric':
        a.obs['cell_type'] = a.obs['cell_type'].cat.codes
    elif change == 'nan':
        a.obs['cell_type'] = a.obs['cell_type'].astype(object)
        a.obs.iloc[0, 1] = np.nan
    elif change == 'blank':
        a.obs['cell_type'] = a.obs['cell_type'].astype(str)
        a.obs.iloc[0, 1] = ' '
    elif change == 'bar':
        a.obs['dataset'] = a.obs['dataset'].astype(str).str.replace('study', 'st|')
    elif change == 'one_study':
        a.obs['dataset'] = 'only'
    elif change == 'inf':
        a.X = a.X.toarray()
        a.X[0, 0] = np.inf
    before = a.copy()
    options = {'study_column': 'dataset', 'label_column': 'cell_type', 'source': 'X', **kwargs}
    with pytest.raises(error, match=match):
        run_metaneighbor(a, **options)
    pd.testing.assert_frame_equal(a.obs, before.obs)


def test_rejects_backed_input(tmp_path):
    a = _adata(n_per=5)
    path = tmp_path / 'a.h5ad'
    a.write_h5ad(path)
    backed = ad.read_h5ad(path, backed='r')
    try:
        with pytest.raises(ValueError, match='backed'):
            _run(backed)
    finally:
        backed.file.close()


# ------------------------------------------------------------- provenance

def test_runtime_closure_imports_no_upstream(tmp_path):
    script = tmp_path / 'smoke.py'
    script.write_text('import sys\nsys.path.insert(0, ' + repr(str(ROOT)) + ')\n' + textwrap.dedent(f'''
        import importlib.abc
        FORBIDDEN = {set(FORBIDDEN)!r}
        class Reject(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in FORBIDDEN:
                    raise ImportError('Forbidden import: ' + fullname)
        sys.meta_path.insert(0, Reject())
        for name in list(sys.modules):
            if name.split('.')[0] in FORBIDDEN:
                del sys.modules[name]
        import warnings
        warnings.simplefilter('error')
        import numpy as np, pandas as pd, anndata as ad
        from scipy import sparse
        from sctidy.annotation.metaneighbor import run_metaneighbor
        rng = np.random.default_rng(3)
        lab = np.repeat(np.arange(6), 25)
        mu = np.ones((6, 120)); mu[np.arange(6), np.arange(6)] = 8
        mu[np.arange(6) % 3 == 1] *= 1.5
        x = rng.poisson(mu[lab]).astype(float)
        obs = pd.DataFrame({{'study': [f's{{i // 3}}' for i in lab], 'label': [f't{{i % 3}}' for i in lab]}},
                           index=[f'c{{i}}' for i in range(len(lab))])
        a = ad.AnnData(sparse.csr_matrix(x), obs=obs,
                       var=pd.DataFrame(index=[f'g{{i}}' for i in range(120)]))
        out = run_metaneighbor(a, study_column='study', label_column='label', source='X',
                               one_vs_best=True)
        assert out['auroc'].shape == (6, 6)
        loaded = {{name.split('.')[0] for name in sys.modules}}
        assert not loaded & FORBIDDEN, loaded & FORBIDDEN
        print('vendored pymn smoke passed')
    '''))
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MPLBACKEND='Agg')
    result = subprocess.run([sys.executable, '-B', '-I', str(script)], cwd=tmp_path, env=env,
                            text=True, capture_output=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip() == 'vendored pymn smoke passed'


def test_vendor_manifest_hashes():
    manifest = json.loads((VENDOR / 'SOURCE_MANIFEST.json').read_text())
    assert manifest['version'] == '1.0.0'
    assert manifest['commit'] == '6a2ef103b759d8f2a70a4b9fe6db330035ebdbb6'
    sha = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
           for p in VENDOR.iterdir() if p.is_file() and p.name != 'SOURCE_MANIFEST.json'}
    assert sha == manifest['vendored_sha256']
    assert sha['LICENSE'] == manifest['license_sha256'] == manifest['source_sha256']['LICENSE']
    assert set(manifest['changes']) == set(sha) - {'NOTICE'} | {'omitted'}
    assert sha['topHits.py'] == manifest['source_sha256']['pymn/topHits.py']
    for omitted in ('plotting.py', 'metaClusters.py', 'MetaNeighbor.py', 'trainModel.py', 'splitClusters.py'):
        assert not (VENDOR / omitted).exists()
    from sctidy._vendor import pymn
    assert pymn.__version__ == '1.0.0' and pymn.__commit__ == manifest['commit']


@needs_oracle
def test_sources_match_installed_distribution_record():
    manifest = json.loads((VENDOR / 'SOURCE_MANIFEST.json').read_text())
    distribution = importlib.metadata.distribution('pyMetaNeighbor')
    assert distribution.version == manifest['version']
    site = Path(distribution.locate_file(''))
    record = {}
    for f in distribution.files:
        if f.hash is not None and f.hash.mode == 'sha256':
            record[str(f)] = base64.urlsafe_b64decode(f.hash.value + '=' * (-len(f.hash.value) % 4)).hex()
    installed = {relative: relative for relative in manifest['source_sha256']}
    installed['LICENSE'] = f'pymetaneighbor-{manifest["version"]}.dist-info/licenses/LICENSE'
    for relative, digest in manifest['source_sha256'].items():
        assert record[installed[relative]] == digest, relative
        assert hashlib.sha256((site / installed[relative]).read_bytes()).hexdigest() == digest, relative
    marker = '# scTidy: no bottleneck dependency'
    for ours, theirs in manifest['vendored_from'].items():
        vendored = (VENDOR / ours).read_text()
        upstream = (site / installed[theirs]).read_text()
        if manifest['changes'][ours].startswith('Byte-identical'):
            assert vendored == upstream, ours
        else:                                     # only the bottleneck import line differs
            restored = [('import bottleneck' if marker in line else line) for line in vendored.splitlines()]
            assert restored == upstream.splitlines(), ours
