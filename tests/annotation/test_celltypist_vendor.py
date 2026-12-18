"""Vendored CellTypist 1.7.1 behind train_celltypist/run_celltypist: oracle equality and contracts.

Synthetic data only. The installed celltypist distribution is a test-only oracle, imported inside
the tests and skipped when absent. Importing it configures the root logger, installs global
warning filters and creates its model folder, so it is imported with CELLTYPIST_FOLDER pointing to
a temporary directory.
"""
import base64
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from sctidy.annotation.celltypist import run_celltypist, train_celltypist
from sctidy.core.tidy_object import sctidy_object

ROOT = Path(__file__).resolve().parents[2]
VENDOR = ROOT / 'sctidy' / '_vendor' / 'celltypist'
FORBIDDEN = ('celltypist', 'click', 'openpyxl', 'requests')
needs_oracle = pytest.mark.skipif(importlib.util.find_spec('celltypist') is None,
                                  reason='optional upstream celltypist (oracle) not installed')


def _adata(seed=0, n_per=60, n_genes=200, n_types=4, dense=False):
    """Log1p CP10k cells of ``n_types`` types; each type raises its own block of 15 genes."""
    rng = np.random.default_rng(seed)
    blocks, labels = [], []
    for t in range(n_types):
        mu = np.full(n_genes, 0.6)
        mu[t * 15:(t + 1) * 15] = 4.0
        blocks.append(rng.poisson(mu * rng.uniform(0.7, 1.3), size=(n_per, n_genes)))
        labels += [f'type{t}'] * n_per
    counts = np.vstack(blocks).astype(np.float64)
    counts[counts.sum(axis=1) == 0, 0] = 1
    perm = rng.permutation(len(labels))
    counts = counts[perm]
    lognorm = np.log1p(counts / counts.sum(axis=1, keepdims=True) * 1e4)
    obs = pd.DataFrame({'cell_type': pd.Categorical([labels[i] for i in perm]),
                        'cluster': pd.Categorical([labels[i][-1] for i in perm])},
                       index=[f's{seed}c{i}' for i in range(len(labels))])
    a = ad.AnnData(X=sparse.csr_matrix(counts), obs=obs,
                   var=pd.DataFrame(index=[f'g{i}' for i in range(n_genes)]))
    a.layers['counts'] = a.X.copy()
    a.layers['lognorm'] = lognorm if dense else sparse.csr_matrix(lognorm)
    return a


def _oracle():
    os.environ.setdefault('CELLTYPIST_FOLDER', str(Path(tempfile.gettempdir()) / 'sctidy_celltypist_oracle'))
    import celltypist
    return celltypist


def _upstream_input(a, features=None):
    b = ad.AnnData(X=a.layers['lognorm'].copy(), obs=a.obs.copy(), var=pd.DataFrame(index=a.var_names.copy()))
    return b if features is None else b[:, features].copy()


def _model_equal(ours, ref):
    assert list(ours.features) == list(ref.features)
    assert list(ours.cell_types) == list(ref.cell_types)
    np.testing.assert_allclose(ours.classifier.coef_, ref.classifier.coef_, rtol=0, atol=1e-12)
    np.testing.assert_allclose(ours.classifier.intercept_, ref.classifier.intercept_, rtol=0, atol=1e-12)
    np.testing.assert_allclose(ours.scaler.scale_, ref.scaler.scale_, rtol=0, atol=1e-12)
    if ref.scaler.with_mean:
        np.testing.assert_allclose(ours.scaler.mean_, ref.scaler.mean_, rtol=0, atol=1e-12)


# ------------------------------------------------------------------ oracle

@needs_oracle
@pytest.mark.parametrize('kwargs', [
    {},
    {'with_mean': False},
    {'C': 0.1, 'solver': 'saga', 'max_iter': 300},
    {'use_SGD': True, 'alpha': 0.001},
    {'use_SGD': True, 'mini_batch': True, 'batch_number': 5, 'batch_size': 40, 'n_epochs': 3,
     'balance_cell_type': True},
    {'feature_selection': True, 'top_genes': 20},
])
@pytest.mark.parametrize('dense', [False, True])
def test_training_matches_installed_celltypist(kwargs, dense):
    ct = _oracle()
    a = _adata(dense=dense)
    ours = train_celltypist(a, label_column='cell_type', source='layer:lognorm', **kwargs)
    # upstream celltypist.train names the SGD epochs 'epochs'
    up_kwargs = {('epochs' if k == 'n_epochs' else k): v for k, v in kwargs.items()}
    up_kwargs['random_state'] = 0
    np.random.seed(0)                       # our wrapper seeds the global RNG the same way
    ref = ct.train(_upstream_input(a), labels='cell_type', **up_kwargs)
    _model_equal(ours, ref)


@needs_oracle
def test_training_on_features_matches_upstream_on_the_subset():
    ct = _oracle()
    a = _adata()
    keep = list(a.var_names[::3])
    ours = train_celltypist(a, label_column='cell_type', source='layer:lognorm', features=keep)
    ref = ct.train(_upstream_input(a, keep), labels='cell_type', check_expression=False, random_state=0)
    _model_equal(ours, ref)
    a.var['hv'] = a.var_names.isin(keep)
    again = train_celltypist(a, label_column='cell_type', source='layer:lognorm', features='hv')
    _model_equal(again, ref)


@needs_oracle
@pytest.mark.parametrize('kwargs', [
    {},
    {'mode': 'prob match', 'p_threshold': 0.3},
    {'majority_voting': True, 'groupby': 'cluster', 'min_prop': 0.6},
    {'majority_voting': True},
])
def test_prediction_matches_installed_celltypist(kwargs):
    ct = _oracle()
    ref, query = _adata(0), _adata(1, n_per=40)
    model = ct.train(_upstream_input(ref), labels='cell_type', random_state=0)
    ours = run_celltypist(query, model, source='layer:lognorm', return_type='predictions', **kwargs)
    up = ct.annotate(_upstream_input(query), model=model, mode=kwargs.get('mode', 'best match'),
                     p_thres=kwargs.get('p_threshold', 0.5),
                     majority_voting=kwargs.get('majority_voting', False),
                     over_clustering=kwargs.get('groupby'), min_prop=kwargs.get('min_prop', 0))
    labels = up.predicted_labels
    assert list(ours['labels'].astype(str)) == list(labels['predicted_labels'].astype(str))
    prob = ours[[f'prob.{c}' for c in model.cell_types]].to_numpy()
    np.testing.assert_allclose(prob, up.probability_matrix.to_numpy(), rtol=0, atol=1e-12)
    np.testing.assert_allclose(ours['conf_score'], up.probability_matrix.max(axis=1), rtol=0, atol=1e-12)
    if kwargs.get('majority_voting'):
        assert list(ours['majority_voting'].astype(str)) == list(labels['majority_voting'].astype(str))
        assert list(ours['over_clustering'].astype(str)) == list(labels['over_clustering'].astype(str))
    else:
        assert 'majority_voting' not in ours


@needs_oracle
def test_upstream_model_and_pkl_path_are_accepted_and_not_mutated(tmp_path):
    ct = _oracle()
    ref, query = _adata(0), _adata(1, n_per=30)
    model = ct.train(_upstream_input(ref), labels='cell_type', random_state=0)
    coef = model.classifier.coef_.copy()
    query.var_names = [f'g{i}' if i % 4 else f'x{i}' for i in range(query.n_vars)]  # partial overlap
    a = run_celltypist(query, model, source='layer:lognorm', return_type='predictions')
    np.testing.assert_array_equal(model.classifier.coef_, coef)
    assert len(model.features) == ref.n_vars
    path = tmp_path / 'model.pkl'
    model.write(str(path))
    b = run_celltypist(query, path, source='layer:lognorm', return_type='predictions')
    pd.testing.assert_frame_equal(a, b)
    up = ct.annotate(_upstream_input(query), model=model)
    assert list(a['labels'].astype(str)) == list(up.predicted_labels['predicted_labels'].astype(str))


# ------------------------------------------------------------- behaviour

def test_query_outputs_record_and_types_are_recovered():
    ref, query = _adata(0), _adata(1, n_per=40)
    model = train_celltypist(ref, label_column='cell_type', source='layer:lognorm')
    out = run_celltypist(query, model, source='layer:lognorm', majority_voting=True, groupby='cluster')
    assert [c for c in out.obs.columns if c.startswith('celltypist_')] == [
        'celltypist_labels', 'celltypist_conf_score', 'celltypist_over_clustering',
        'celltypist_majority_voting']
    assert (out.obs['celltypist_labels'].astype(str) == query.obs['cell_type'].astype(str)).mean() > 0.95
    probs = out.obsm['celltypist_probabilities']
    assert list(probs.columns) == ['type0', 'type1', 'type2', 'type3']
    np.testing.assert_allclose(probs.max(axis=1), out.obs['celltypist_conf_score'])
    record = out.uns['sctidy']['annotation']['run_celltypist']['celltypist']
    assert record['celltypist_version'] == '1.7.1' and record['groupby'] == 'cluster'
    assert record['n_features_used'] == record['n_model_features'] == 200
    assert record['n_cells_off_cp10k'] == 0


def test_object_method_equals_function_and_inputs_are_not_mutated():
    ref, query = _adata(0), _adata(1, n_per=30)
    ref_before, query_before = ref.copy(), query.copy()
    model = sctidy_object(ref).train_celltypist(label_column='cell_type', source='layer:lognorm')
    direct = train_celltypist(ref, label_column='cell_type', source='layer:lognorm')
    _model_equal(model, direct)
    coef = model.classifier.coef_.copy()
    obj = sctidy_object(query).run_celltypist(model, source='layer:lognorm')
    assert isinstance(obj, sctidy_object)
    fn = run_celltypist(query, model, source='layer:lognorm')
    pd.testing.assert_frame_equal(obj.adata.obs, fn.obs)
    np.testing.assert_array_equal(model.classifier.coef_, coef)
    for a, before in ((ref, ref_before), (query, query_before)):
        pd.testing.assert_frame_equal(a.obs, before.obs)
        assert set(a.obsm) == set(before.obsm) and a.uns.keys() == before.uns.keys()
        assert (a.layers['lognorm'] != before.layers['lognorm']).nnz == 0


def test_return_types_overwrite_and_inplace():
    ref, query = _adata(0), _adata(1, n_per=30)
    model = train_celltypist(ref, label_column='cell_type', source='layer:lognorm')
    both = run_celltypist(query, model, source='layer:lognorm', return_type='both')
    assert set(both) == {'query', 'predictions'}
    assert list(both['predictions'].index) == list(query.obs_names)
    with pytest.raises(ValueError, match='overwrite=True'):
        run_celltypist(both['query'], model, source='layer:lognorm')
    again = run_celltypist(both['query'], model, source='layer:lognorm', overwrite=True)
    pd.testing.assert_frame_equal(again.obs, both['query'].obs)
    same = run_celltypist(query, model, source='layer:lognorm', inplace=True)
    assert getattr(same, 'adata', same) is query
    assert 'celltypist_labels' in query.obs
    other = run_celltypist(query, model, source='layer:lognorm', key_added='ct2')
    assert {'celltypist_labels', 'ct2_labels'} <= set(other.obs.columns)


def test_missing_reference_labels_are_dropped_and_seed_is_reproducible():
    ref = _adata(0)
    labels = ref.obs['cell_type'].astype(object)
    labels.iloc[:10] = None
    ref.obs['partial'] = labels
    model = train_celltypist(ref, label_column='partial', source='layer:lognorm', use_SGD=True)
    again = train_celltypist(ref[10:].copy(), label_column='cell_type', source='layer:lognorm', use_SGD=True)
    _model_equal(model, again)
    state = np.random.get_state()[1].copy()
    train_celltypist(ref, label_column='cell_type', source='layer:lognorm', use_SGD=True, mini_batch=True,
                     batch_number=2, batch_size=50, n_epochs=2)
    np.testing.assert_array_equal(np.random.get_state()[1], state)


def test_small_query_skips_majority_voting_with_a_warning():
    ref, query = _adata(0), _adata(1, n_per=10)
    model = train_celltypist(ref, label_column='cell_type', source='layer:lognorm')
    with pytest.warns(UserWarning, match='too few'):
        out = run_celltypist(query, model, source='layer:lognorm', majority_voting=True)
    assert 'celltypist_majority_voting' not in out.obs
    assert out.uns['sctidy']['annotation']['run_celltypist']['celltypist']['majority_voting'] is False


def test_majority_voting_over_clusters_large_queries():
    # >= 8192 cells (euclidean): scanpy switches from exact sklearn to pynndescent, whose
    # csr_array graph scanpy 1.11 with scipy 1.15 cannot read (getnnz); upstream
    # celltypist.annotate fails there, scTidy builds the same graph through _scanpy_neighbors.
    ref, query = _adata(0), _adata(1, n_per=2100)
    model = train_celltypist(ref, label_column='cell_type', source='layer:lognorm')
    table = run_celltypist(query, model, source='layer:lognorm', majority_voting=True,
                           return_type='predictions')
    assert query.n_obs >= 8192
    best = table['labels'].astype(str)
    vote = table['majority_voting'].astype(str)
    assert table['over_clustering'].nunique() >= 4
    for _, rows in table.groupby('over_clustering', observed=True):
        assert vote[rows.index].nunique() == 1
        assert vote[rows.index].iloc[0] == best[rows.index].value_counts().index[0]
    assert (vote == query.obs['cell_type'].astype(str)).mean() > 0.95


def test_query_on_a_gene_subset_warns_and_counts_input_rejected():
    ref, query = _adata(0), _adata(1, n_per=20)
    model = train_celltypist(ref, label_column='cell_type', source='layer:lognorm')
    with pytest.warns(UserWarning, match='sum\\(expm1'):
        run_celltypist(query[:, :150].copy(), model, source='layer:lognorm')
    with pytest.raises(ValueError, match='outside'):
        run_celltypist(query, model, source='layer:counts')
    with pytest.raises(ValueError, match='normalized to'):
        train_celltypist(ref, label_column='cell_type', source='layer:counts')


@pytest.mark.parametrize('kwargs, error, match', [
    ({'mode': 'best'}, ValueError, 'mode'),
    ({'p_threshold': 1.0}, ValueError, 'p_threshold'),
    ({'min_prop': 2}, ValueError, 'min_prop'),
    ({'groupby': 'cluster'}, ValueError, 'majority_voting=True'),
    ({'majority_voting': True, 'groupby': 'nope'}, ValueError, 'groupby'),
    ({'majority_voting': 1}, TypeError, 'bool'),
    ({'return_type': 'all'}, ValueError, 'return_type'),
    ({'return_type': 'predictions', 'inplace': True}, ValueError, 'inplace'),
    ({'key_added': 'a b'}, ValueError, 'key_added'),
])
def test_prediction_validation_errors_do_not_mutate(kwargs, error, match):
    ref, query = _adata(0), _adata(1, n_per=20)
    model = train_celltypist(ref, label_column='cell_type', source='layer:lognorm')
    before = query.copy()
    with pytest.raises(error, match=match):
        run_celltypist(query, model, source='layer:lognorm', **kwargs)
    pd.testing.assert_frame_equal(query.obs, before.obs)


@pytest.mark.parametrize('kwargs, error, match', [
    ({'label_column': 'nope'}, ValueError, 'label_column'),
    ({'features': ['g1', 'missing']}, ValueError, 'not in the source'),
    ({'features': 'cell_type'}, ValueError, 'boolean var column'),
    ({'solver': 'adam'}, ValueError, 'solver'),
    ({'C': 0}, ValueError, 'C must'),
    ({'max_dense_bytes': 1000}, ValueError, 'max_dense_bytes'),
    ({'random_state': -1}, ValueError, 'random_state'),
    ({'use_SGD': 'yes'}, TypeError, 'bool'),
])
def test_training_validation_errors(kwargs, error, match):
    ref = _adata(0)
    kwargs = {'label_column': 'cell_type', **kwargs}
    with pytest.raises(error, match=match):
        train_celltypist(ref, source='layer:lognorm', **kwargs)


def test_model_argument_errors(tmp_path):
    query = _adata(1, n_per=20)
    with pytest.raises(FileNotFoundError, match='no model file'):
        run_celltypist(query, str(tmp_path / 'missing.pkl'), source='layer:lognorm')
    with pytest.raises(TypeError, match='CellTypist Model'):
        run_celltypist(query, object(), source='layer:lognorm')
    ref = _adata(0)
    ref.var_names = [f'h{i}' for i in range(ref.n_vars)]
    model = train_celltypist(ref, label_column='cell_type', source='layer:lognorm')
    with pytest.raises(ValueError, match='no query genes overlap'):
        run_celltypist(query, model, source='layer:lognorm')


# ------------------------------------------------------------- provenance

def test_runtime_closure_imports_no_upstream_and_has_no_import_side_effects(tmp_path):
    script = tmp_path / 'smoke.py'
    folder = tmp_path / 'ct_home'
    script.write_text('import sys\nsys.path.insert(0, ' + repr(str(ROOT)) + ')\n' + textwrap.dedent(f'''
        import importlib.abc, logging, os, warnings
        FORBIDDEN = {set(FORBIDDEN)!r}
        class Reject(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in FORBIDDEN:
                    raise ImportError('Forbidden import: ' + fullname)
        sys.meta_path.insert(0, Reject())
        for name in list(sys.modules):
            if name.split('.')[0] in FORBIDDEN:
                del sys.modules[name]
        import scanpy                     # imports matplotlib, which warns under pyparsing 3.3
        warnings.simplefilter('error')
        filters = list(warnings.filters)
        import numpy as np, pandas as pd, anndata as ad
        from scipy import sparse
        from sctidy.annotation.celltypist import train_celltypist, run_celltypist
        import sctidy._vendor.celltypist as ct
        assert ct.__version__ == '1.7.1'
        assert warnings.filters == filters, 'vendored import changed warning filters'
        assert not logging.getLogger().handlers, 'vendored import configured the root logger'
        rng = np.random.default_rng(3)
        lab = np.repeat(np.arange(3), 40)
        mu = np.ones((3, 60)); mu[np.arange(3), np.arange(3)] = 8
        x = rng.poisson(mu[lab]).astype(float) + np.eye(60)[0]
        x = np.log1p(x / x.sum(1, keepdims=True) * 1e4)
        a = ad.AnnData(sparse.csr_matrix(x), obs=pd.DataFrame({{'t': [f't{{i}}' for i in lab]}},
                       index=[f'c{{i}}' for i in range(len(lab))]),
                       var=pd.DataFrame(index=[f'g{{i}}' for i in range(60)]))
        model = train_celltypist(a, label_column='t', source='X')
        out = run_celltypist(a, model, source='X')
        assert (out.obs['celltypist_labels'].astype(str) == a.obs['t']).mean() > 0.9
        loaded = {{name.split('.')[0] for name in sys.modules}}
        assert not loaded & FORBIDDEN, loaded & FORBIDDEN
        assert not os.path.exists(os.environ['CELLTYPIST_FOLDER']), 'model folder created'
        print('vendored celltypist smoke passed')
    '''))
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MPLBACKEND='Agg',
               CELLTYPIST_FOLDER=str(folder))
    result = subprocess.run([sys.executable, '-B', '-I', str(script)], cwd=tmp_path, env=env,
                            text=True, capture_output=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip() == 'vendored celltypist smoke passed'


def test_vendor_manifest_hashes():
    manifest = json.loads((VENDOR / 'SOURCE_MANIFEST.json').read_text())
    assert manifest['version'] == '1.7.1'
    sha = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
           for p in VENDOR.iterdir() if p.is_file() and p.name != 'SOURCE_MANIFEST.json'}
    assert sha == manifest['vendored_sha256']
    assert sha['LICENSE'] == manifest['license_sha256'] == manifest['source_sha256']['LICENSE']
    assert set(manifest['changes']) == set(sha) - {'NOTICE'} | {'omitted'}
    assert sha['annotate.py'] == manifest['source_sha256']['celltypist/annotate.py']
    for omitted in ('plot.py', 'command_line.py', 'samples.py', 'data'):
        assert not (VENDOR / omitted).exists()
    from sctidy._vendor import celltypist
    assert celltypist.__version__ == manifest['version']


# Every line that differs from upstream, per file: (removed lines, added lines), stripped.
_EDITS = {
    'logger.py': ({'logging.basicConfig(level=logging.INFO, format="%(message)s")',
                   'logger = logging.getLogger(__name__)'},
                  {'logger = logging.getLogger(__name__)  # scTidy: no logging.basicConfig at import',
                   'logger.addHandler(logging.NullHandler())  # scTidy: library logger, silent unless configured'}),
    'models.py': ({'import requests', 'from .samples import _get_sample_data',
                   'pathlib.Path(celltypist_path).mkdir(parents=True, exist_ok=True)',
                   'pathlib.Path(models_path).mkdir(parents=True, exist_ok=True)',
                   "map_file = _get_sample_data('Ensembl105_Human2Mouse_Genes.csv') if map_file is None else map_file",
                   'if not os.path.isfile(map_file):', 'try_file = _get_sample_data(map_file)',
                   'if not os.path.isfile(try_file):', 'raise FileNotFoundError(',
                   'f"🛑 No such file: {map_file}")', 'map_file = try_file'},
                  {'import requests  # scTidy: imported on use',
                   'if map_file is None or not os.path.isfile(map_file):  # scTidy: bundled mapping files are not vendored',
                   'raise FileNotFoundError(',
                   'f"🛑 No such file: {map_file}; pass a two-column gene mapping file")',
                   'pathlib.Path(models_path).mkdir(parents=True, exist_ok=True)  # scTidy: created on use, not at import'}),
    'classifier.py': ({'from matplotlib import pyplot as plt', 'import warnings',
                       "warnings.simplefilter(action='ignore', category=FutureWarning)",
                       "warnings.simplefilter(action='ignore', category=UserWarning)",
                       "warnings.simplefilter(action='ignore', category=RuntimeWarning)"},
                      {'from matplotlib import pyplot as plt  # scTidy: imported on use'}),
    'train.py': ({'classifier.fit(indata, labels)'},
                 {'import warnings  # scTidy: scoped filter in _LRClassifier',
                  'with warnings.catch_warnings():  # scTidy: sklearn 1.5-1.7 deprecates multi_class; same fit',
                  "warnings.filterwarnings('ignore', message=\".*'multi_class' was deprecated\", category=FutureWarning)",
                  'classifier.fit(indata, labels)'}),
}


@needs_oracle
def test_sources_match_installed_distribution_record():
    import difflib
    manifest = json.loads((VENDOR / 'SOURCE_MANIFEST.json').read_text())
    distribution = importlib.metadata.distribution('celltypist')
    assert distribution.version == manifest['version']
    site = Path(distribution.locate_file(''))
    record = {}
    for f in distribution.files:
        if f.hash is not None and f.hash.mode == 'sha256':
            record[str(f)] = base64.urlsafe_b64decode(f.hash.value + '=' * (-len(f.hash.value) % 4)).hex()
    installed = {relative: relative for relative in manifest['source_sha256']}
    installed['LICENSE'] = f'celltypist-{manifest["version"]}.dist-info/LICENSE'
    for relative, digest in manifest['source_sha256'].items():
        assert record[installed[relative]] == digest, relative
        assert hashlib.sha256((site / installed[relative]).read_bytes()).hexdigest() == digest, relative
    for ours, theirs in manifest['vendored_from'].items():
        vendored = (VENDOR / ours).read_text().splitlines()
        upstream = (site / installed[theirs]).read_text().splitlines()
        removed, added = set(), set()
        for line in difflib.unified_diff(upstream, vendored, lineterm='', n=0):
            if line.startswith('-') and not line.startswith('---'):
                removed.add(line[1:].strip())
            elif line.startswith('+') and not line.startswith('+++'):
                added.add(line[1:].strip())
        assert (removed, added) == _EDITS.get(ours, (set(), set())), ours
