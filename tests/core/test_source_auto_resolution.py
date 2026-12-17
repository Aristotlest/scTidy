"""source=None: the expression source is taken from the source registry; synthetic data only.

Counts functions take the registered raw-counts source ('layer:counts' first), log1p functions
the one registered natural-log1p source ('layer:lognorm' after normalize_log1p).
"""
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import sctidy.core._sources as S
from sctidy.annotation.markers import (find_conserved_markers, score_markers,
                                       summarize_marker_consistency)
from sctidy.annotation.singler import run_singler
from sctidy.communication.cellchat import infer_cellchat_communication
from sctidy.communication.cellphonedb import run_cellphonedb_statistical
from sctidy.communication.nichenet import run_nichenet
from sctidy.core.tidy_dict import sctidy_dict
from sctidy.core.tidy_object import sctidy_object
from sctidy.integration.seurat_integration import run_seurat_integration
from sctidy.plotting.dotplot import prepare_dotplot
from sctidy.plotting.embedding_plotting import prepare_umap
from sctidy.plotting.expression_violin import prepare_sc_violin
from sctidy.plotting.visualization import plot_feature
from sctidy.pp.cell_cycle import add_module_score, score_cell_cycle
from sctidy.pp.scanpy_workflow import (mark_low_expression, normalize_log1p, scale_data,
                                       select_highly_variable)
from sctidy.pp.sctransform import run_sctransform
from sctidy.qc.doublets import run_scdblfinder, run_scrublet
from sctidy.qc.metrics import add_qc_metrics, calculate_gene_qc, calculate_qc, calculate_qc_metrics
from sctidy.qc.sample_split import split_by_ident
from sctidy.workflows.samples_workflow import run_samples_integration

pytestmark = pytest.mark.filterwarnings('ignore::UserWarning')

GENES = ['MT-CO1', 'XIST', 'RPS4Y1', 'DDX3Y'] + [f'G{i}' for i in range(56)]


def _loaded(n=90, seed=0, genes=GENES):
    """Counts as the loaders leave them: X and layers['counts'], both registered as counts."""
    rng = np.random.default_rng(seed)
    group = np.repeat(['a', 'b', 'c'], n // 3)
    rate = rng.gamma(2.0, 1.5, size=(n, len(genes)))
    rate[group == 'a', 4:9] *= 6
    rate[group == 'b', 9:14] *= 6
    rate[::2, 1] *= 20                                 # XIST in "female" cells
    rate[1::2, 2:4] *= 20                              # RPS4Y1, DDX3Y in "male" cells
    counts = sparse.csr_matrix(rng.poisson(rate).astype(np.int64))
    obs = pd.DataFrame({'cl': pd.Categorical(group), 'donor': np.tile(['d1', 'd2'], n // 2),
                        'sample_id': 's1'}, index=[f'c{i}' for i in range(n)])
    var = pd.DataFrame({'qc_mt': [float(g.startswith('MT-')) for g in genes],
                        'qc_ribo': 0.0, 'qc_hb': 0.0}, index=genes)
    a = ad.AnnData(counts.copy(), obs=obs, var=var)
    a.layers['counts'] = counts.copy()
    a.obsm['X_umap'] = rng.normal(size=(n, 2))
    a.uns['sctidy'] = {'sources': {'X': {'kind': 'counts'}, 'layer:counts': {'kind': 'counts'}},
                       'defaults': {'source': 'X'}, 'schema_version': '1.0', 'species': 'human'}
    return a


def _normalized(**kwargs):
    return normalize_log1p(_loaded(**kwargs), source='layer:counts')


def _log1p_only():
    """A log1p layer registered, no counts registration."""
    a = _normalized()
    del a.uns['sctidy']['sources']['X'], a.uns['sctidy']['sources']['layer:counts']
    return a


# ---- the resolver -------------------------------------------------------------------------

def test_resolver_order_ties_and_errors():
    a = _normalized()
    assert S.resolve_source(a, None, S.COUNTS) == 'layer:counts'
    assert S.resolve_source(a, None, S.LOG1P) == 'layer:lognorm'
    assert S.resolve_source(sctidy_object(a), None, S.LOG1P) == 'layer:lognorm'
    del a.layers['counts']                             # a registered but absent layer is skipped
    assert S.resolve_source(a, None, S.COUNTS) == 'X'
    b = normalize_log1p(_loaded(), source='layer:counts', set_x=True)
    assert S.resolve_source(b, None, S.LOG1P) == 'layer:lognorm'   # layer before X
    two = normalize_log1p(_normalized(), source='layer:counts', layer='lognorm2')
    with pytest.raises(ValueError, match=r"several sources are registered as kind='log1p_normalized' "
                                         r"\(layer:lognorm, layer:lognorm2\)"):
        S.resolve_source(two, None, S.LOG1P)
    chosen = sctidy_object(two).set_default_source('layer:lognorm2')
    assert S.resolve_source(chosen, None, S.LOG1P) == 'layer:lognorm2'
    with pytest.raises(ValueError, match="kind='log1p_normalized'.*there is none; pass source"):
        S.resolve_source(_loaded(), None, S.LOG1P)
    with pytest.raises(ValueError, match="kind='counts'.*there is none"):
        S.resolve_source(_log1p_only(), None, S.COUNTS)
    with pytest.raises(TypeError, match='AnnData or sctidy_object'):
        S.resolve_source({'x': 1}, None, S.COUNTS)
    # Explicit sources pass unchanged; strict rejects the other registered kind.
    assert S.resolve_source(_loaded(), 'layer:any', S.LOG1P) == 'layer:any'
    with pytest.raises(ValueError, match='registered as raw counts; this function needs natural-log1p'):
        S.resolve_source(_normalized(), 'X', S.LOG1P, strict=True)


# ---- counts functions: None equals the explicit counts source ---------------------------------

def _same(left, right):
    if isinstance(left, pd.DataFrame):
        pd.testing.assert_frame_equal(left, right)
        return
    assert isinstance(left, ad.AnnData) and isinstance(right, ad.AnnData)
    pd.testing.assert_frame_equal(left.obs, right.obs)
    pd.testing.assert_frame_equal(left.var, right.var)
    assert set(left.layers) == set(right.layers)
    for key in left.layers:
        l, r = left.layers[key], right.layers[key]
        l = l.toarray() if sparse.issparse(l) else np.asarray(l)
        r = r.toarray() if sparse.issparse(r) else np.asarray(r)
        np.testing.assert_array_equal(l, r)


@pytest.mark.parametrize('call', [
    lambda a, **s: calculate_qc(a, **s),
    lambda a, **s: calculate_gene_qc(a, **s),
    lambda a, **s: calculate_qc_metrics(a, **s),
    lambda a, **s: add_qc_metrics(a, species='human', **s),
    lambda a, **s: normalize_log1p(a, **s),
    lambda a, **s: mark_low_expression(a, **s),
    lambda a, **s: select_highly_variable(a, route='seurat', n_top_genes=20, **s),
], ids=['calculate_qc', 'calculate_gene_qc', 'calculate_qc_metrics', 'add_qc_metrics',
        'normalize_log1p', 'mark_low_expression', 'hvg_seurat'])
def test_counts_functions(call):
    auto, explicit = call(_loaded()), call(_loaded(), source='layer:counts')
    _same(auto, explicit)
    with pytest.raises(ValueError, match="kind='counts'.*there is none"):
        call(_log1p_only())


@pytest.mark.parametrize('call', [
    lambda a: run_scrublet(a, library_column='sample_id'),
    lambda a: run_scdblfinder(a, library_column='sample_id'),
    lambda a: run_sctransform(a),
    lambda a: split_by_ident(a, identity_column='donor'),
], ids=['run_scrublet', 'run_scdblfinder', 'run_sctransform', 'split_by_ident'])
def test_counts_functions_resolve_before_running(call):
    with pytest.raises(ValueError, match="kind='counts'.*there is none"):
        call(_log1p_only())


# ---- log1p functions: None equals the explicit log1p source -----------------------------------

@pytest.mark.parametrize('call', [
    lambda a, **s: select_highly_variable(a, route='scanpy', n_top_genes=20, **s),
    lambda a, **s: scale_data(a, allow_dense=True, **s),
    lambda a, **s: add_module_score(a, features={'m': ['G4', 'G5', 'G6']}, n_ctrl=5, n_bins=5, **s),
    lambda a, **s: score_markers(a, groupby='cl', **s)['a'],
    lambda a, **s: prepare_dotplot(a, cell_type_column='cl', features=['G4', 'G9'], **s),
    lambda a, **s: prepare_sc_violin(a, features=['G4'], groupby='cl', **s),
    lambda a, **s: prepare_umap(a, features='G4', **s)['df'],
], ids=['hvg_scanpy', 'scale_data', 'add_module_score', 'score_markers', 'prepare_dotplot',
        'prepare_sc_violin', 'prepare_umap'])
def test_log1p_functions(call):
    auto, explicit = call(_normalized()), call(_normalized(), source='layer:lognorm')
    _same(auto, explicit)
    with pytest.raises(ValueError, match="kind='log1p_normalized'.*there is none"):
        call(_loaded())


def test_dotplot_linear_needs_an_explicit_source():
    with pytest.raises(ValueError, match="input_scale='linear'"):
        prepare_dotplot(_normalized(), cell_type_column='cl', features=['G4'], input_scale='linear')


@pytest.mark.parametrize('call', [
    lambda a: score_cell_cycle(a),
    lambda a: find_conserved_markers(a, groupby='cl', group='a', grouping_column='donor'),
    lambda a: summarize_marker_consistency(a, groupby='cl', sample_column='donor',
                                           markers=pd.DataFrame({'cluster': ['a'], 'gene_id': ['G4']})),
    lambda a: run_seurat_integration(a, batch_column='donor'),
    lambda a: run_singler(a, _loaded(), label_column='cl', reference_source='X'),
    lambda a: infer_cellchat_communication(a, groupby='cl', resource=None),
    lambda a: run_cellphonedb_statistical(a, groupby='cl', counts_data='hgnc_symbol',
                                                    database_zip='absent.zip'),
    lambda a: run_nichenet(a, groupby='cl', receiver='a', condition_column='donor',
                           condition_oi='d1', condition_reference='d2'),
    lambda a: plot_feature(a, reduction='umap', feature='G4'),
], ids=['score_cell_cycle', 'find_conserved_markers', 'summarize_marker_consistency',
        'run_seurat_integration', 'run_singler', 'cellchat', 'cellphonedb', 'nichenet', 'plot_feature'])
def test_log1p_functions_resolve_before_running(call):
    with pytest.raises(ValueError, match="kind='log1p_normalized'.*there is none"):
        call(_loaded())


def test_object_methods_default_to_none():
    obj = sctidy_object(_loaded())
    auto = obj.normalize_log1p().calculate_qc_metrics()
    explicit = obj.normalize_log1p(source='layer:counts').calculate_qc_metrics(source='layer:counts')
    _same(auto.adata, explicit.adata)
    table = auto.prepare_dotplot(cell_type_column='cl', features=['G4'])
    assert table.attrs['source'] == 'layer:lognorm'


# ---- run_samples_integration ---------------------------------------------------------------

def _integrate(data, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return run_samples_integration(data, variable_feature_count=30, **kwargs)


def test_integration_picks_counts_for_object_and_mapping():
    auto = _integrate(_loaded())
    explicit = _integrate(_loaded(), source='layer:counts')
    assert auto.uns['sctidy']['workflows']['run_samples_integration']['source'] == 'layer:counts'
    np.testing.assert_array_equal(auto.obsm['X_pca_harmony'], explicit.obsm['X_pca_harmony'])
    one = _integrate(sctidy_dict({'s1': sctidy_object(_loaded())}))
    np.testing.assert_allclose(one.obsm['X_pca'], auto.obsm['X_pca'])
    other = _loaded(seed=1)
    del other.layers['counts']                         # resolves to X here
    with pytest.raises(ValueError, match=r'different sources across samples \(s1: layer:counts, s2: X\)'):
        _integrate({'s1': _loaded(), 's2': other})


def test_exclude_sex_genes():
    base = _integrate(_loaded())
    chosen = set(base.var_names[base.var['highly_variable']])
    sex = {'XIST', 'RPS4Y1', 'DDX3Y'}
    assert {'XIST', 'RPS4Y1'} <= chosen
    out = _integrate(_loaded(), exclude_sex_genes=True)
    kept = set(out.var_names[out.var['highly_variable']])
    assert kept == chosen - sex
    record = out.uns['sctidy']['workflows']['run_samples_integration']
    assert record['sex_genes'] == 'human' and record['n_sex_genes_excluded'] == 3
    assert set(record['excluded_genes']) == sex
    off = base.uns['sctidy']['workflows']['run_samples_integration']
    assert off['sex_genes'] == 'off' and off['n_sex_genes_excluded'] == 0
    mouse = _loaded()
    mouse.uns['sctidy']['species'] = 'mouse'       # the species of the object picks the list
    with pytest.warns(UserWarning, match='none of the built-in mouse sex genes'):
        run_samples_integration(mouse, exclude_sex_genes=True, variable_feature_count=30)
    for value in ('human', 'yes'):
        with pytest.raises(TypeError, match='exclude_sex_genes must be True or False'):
            _integrate(_loaded(), exclude_sex_genes=value)
    via_dict = sctidy_dict({'s1': sctidy_object(_loaded())}).run_samples_integration(
        exclude_sex_genes=True, variable_feature_count=30)
    assert set(via_dict.adata.var_names[via_dict.adata.var['highly_variable']]) == kept
