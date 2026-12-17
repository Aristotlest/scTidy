import hashlib
import socket
import subprocess
import sqlite3
from pathlib import Path
import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from sctidy.io.object_io import create_sc_object
from sctidy.pp.features import annotate_sc_features
from sctidy.core.tidy_object import sctidy_object
from sctidy.core import gene_annotation_db


@pytest.fixture(autouse=True)
def internal_db(tmp_path, monkeypatch):
    for species, taxid, schema, prefix, records in (
        ('hsa', '9606', 'HUMAN_DB', 'ENSG', [
            ('7157','TP53'),('1','MT-CO1'),('2','RPS6'),('3','RPS6'),
            ('4','MT-'),('5','mt-CO1'),('6','RPfoo'),('7','RPS'),
            ('8','RPLP4'),('9','HBB'),('10','HBB1'),('11','mt-'),
            ('12','RpS6'),('13','Rpsa'),('14','Hba-a1'),
        ]),
        ('mmu', '10090', 'MOUSE_DB', 'ENSMUSG', [
            ('101','mt-Co1'),('102','Rps6'),('103','rps6'),('104','rpfoo'),
            ('105','Rplp4'),('106','Hba-a1'),('107','Hba-A1'),
            ('108','Hbb-bs'),('109','Hbb-BS'),
        ]),
    ):
        source, target = tmp_path / f'{species}-source.sqlite', tmp_path / f'{species}.sqlite'
        with sqlite3.connect(source) as c:
            c.executescript("CREATE TABLE metadata(name TEXT,value TEXT); CREATE TABLE genes(_id INTEGER,gene_id TEXT); CREATE TABLE gene_info(_id INTEGER,gene_name TEXT,symbol TEXT); CREATE TABLE ensembl(_id INTEGER,ensembl_id TEXT);")
            c.executemany('INSERT INTO metadata VALUES (?,?)', [('TAXID',taxid),('DBSCHEMA',schema)])
            c.executemany('INSERT INTO genes VALUES (?,?)', [(i, gene) for i, (gene, _) in enumerate(records, 1)])
            c.executemany('INSERT INTO gene_info VALUES (?,?,?)', [(i, symbol, symbol) for i, (_, symbol) in enumerate(records, 1)])
            ensembl_ids = (['ENSG00000141510','ENSG00000198727','ENSG000001','ENSG000002','ENSG3','ENSG4','ENSG5','ENSG6','ENSG7','ENSG8','ENSG9','ENSG10','ENSG11','ENSG12','ENSG13'] if species == 'hsa' else [prefix + str(i) for i in range(1, len(records)+1)])
            c.executemany('INSERT INTO ensembl VALUES (?,?)', [(i, ensembl_ids[i-1]) for i in range(1, len(records)+1)])
        gene_annotation_db.build_gene_annotation_db(source, target, species={'hsa': 'human', 'mmu': 'mouse'}[species], source_version='synthetic-fixture-1')
    monkeypatch.setattr(gene_annotation_db, '_internal_db_path', lambda species: tmp_path / ('hsa.sqlite' if species in ('hsa','human') else 'mmu.sqlite'))


def fixture(species='human'):
    if species == 'mouse':
        ids = ['ENSMUSG1', 'ENSMUSG2', 'ENSMUSG3', 'ENSMUSG4', 'ENSMUSG5', 'ENSMUSG6', 'ENSMUSG7', 'ENSMUSG8', 'ENSMUSG9']
        return ad.AnnData(sparse.csr_matrix(np.zeros((2, len(ids)))), obs=pd.DataFrame(index=['c1','c2']), var=pd.DataFrame(index=ids))
    ids = ['ENSG00000141510', 'ENSG00000198727', 'ENSG000001', 'ENSG_UNKNOWN']
    obj = create_sc_object(sparse.csr_matrix(np.arange(8).reshape(2, 4)),
        obs=pd.DataFrame({'nested': [[1], [2]]}, index=['c1','c2']), obs_ids=['c1','c2'], feature_ids=ids,
        var=pd.DataFrame({'nested': [[1], [2], [3], [4]]}, index=ids))
    obj.adata.raw = obj.adata.copy()
    return obj.adata


def test_symbols_flags_copy_alias_and_wrapper():
    a = fixture(); before = a.X.copy(); out = annotate_sc_features(a, species='human')
    assert out is not a and np.array_equal(out.X.toarray(), before.toarray())
    assert out.var.gene_symbol.iloc[:3].tolist() == ['TP53','MT-CO1','RPS6']
    assert pd.isna(out.var.gene_symbol.iloc[3])
    assert out.var.gene_label.tolist() == ['TP53','MT-CO1','RPS6','ENSG_UNKNOWN']
    assert out.var.qc_mt.dtype == np.float64 and out.var.qc_mt.iloc[1] == 1.
    assert out.var.qc_ribo.iloc[2] == 1. and out.raw.var.columns.tolist() == a.raw.var.columns.tolist()
    assert out.var.iloc[0].nested is not a.var.iloc[0].nested
    wrapped = sctidy_object(a).annotate_sc_features(species='human')
    assert isinstance(wrapped, sctidy_object)


def test_species_case_and_approximate_symbol_rules_are_synthetic_only():
    # Symbols below are synthetic rule probes, not claims about real annotations.
    cases = {
        'human': {
            'MT-CO1': (1,0,0), 'MT-': (1,0,0), 'mt-CO1': (0,0,0),
            'RPS6': (0,1,0), 'RPfoo': (0,0,0), 'RPS': (0,0,0),
            'RPLP4': (0,0,0), 'RpS6': (0,0,0), 'Rpsa': (0,0,0),
            'HBB': (0,0,1), 'HBB1': (0,0,0), 'Hba-a1': (0,0,0),
        },
        'mouse': {
            'mt-Co1': (1,0,0), 'Rps6': (0,1,0), 'rps6': (0,0,0),
            'rpfoo': (0,0,0), 'Rplp4': (0,0,0), 'Hba-a1': (0,0,1),
            'Hba-A1': (0,0,0), 'Hbb-bs': (0,0,1), 'Hbb-BS': (0,0,0),
        },
    }
    for species, expected in cases.items():
        a = ad.AnnData(np.zeros((1,len(expected))), var=pd.DataFrame(index=list(expected)))
        out = annotate_sc_features(a, species=species)
        assert out.var.gene_symbol.tolist() == list(expected)
        assert out.var[['qc_mt','qc_ribo','qc_hb']].to_numpy().tolist() == [list(v) for v in expected.values()]


def test_custom_sets_storage_and_h5ad(tmp_path):
    a = fixture(); a.obsm['spatial'] = np.ones((2,2)); a.obsp['connectivities'] = sparse.eye(2, format='csr')
    a.uns['other'] = {'nested':[1]}; out = annotate_sc_features(a, species='human', qc_feature_sets={'hb':[], 'mt':['ENSG_UNKNOWN']})
    assert out.var.qc_hb.eq(0).all() and out.var.qc_mt.iloc[-1] == 1.
    assert out.uns['other']['nested'] == [1] and out.var_names.equals(a.var_names)
    path = tmp_path/'synthetic.h5ad'
    out.obs['nested'] = ['x'] * out.n_obs; out.var['nested'] = ['x'] * out.n_vars; out.raw.var['nested'] = ['x'] * out.raw.n_vars
    out.write_h5ad(path); loaded = ad.read_h5ad(path)
    assert loaded.var.gene_symbol.dropna().tolist() == ['TP53','MT-CO1','RPS6']


def test_default_copy_preserves_and_isolates_all_slots_and_inplace_refs():
    a = fixture()
    a.var_names = ['ENSG00000141510','ENSG00000198727','ENSG000001','ENSG000002']
    a.layers['counts'] = a.X.copy()
    a.obsm['embedding'] = np.ones((2, 2))
    a.obsp['graph'] = sparse.eye(2, format='csr')
    a.varm['loadings'] = np.ones((4, 2))
    a.varp['similarity'] = sparse.eye(4, format='csr')
    a.uns['nested'] = {'items': [1]}
    a.obs.iloc[0, 0] = [1]
    a.var.iloc[0, 0] = [1]
    a.raw.var.iloc[0, 0] = [1]
    out = annotate_sc_features(a, species='human')
    assert out is not a and out.raw is not a.raw
    for slot, key in [('layers','counts'),('obsm','embedding'),('obsp','graph'),('varm','loadings'),('varp','similarity')]:
        left, right = getattr(a, slot)[key], getattr(out, slot)[key]
        assert np.array_equal(left.toarray() if sparse.issparse(left) else left, right.toarray() if sparse.issparse(right) else right)
        assert left is not right
    assert out.uns['nested'] == a.uns['nested'] and out.uns['nested'] is not a.uns['nested']
    assert out.obs.iloc[0,0] == [1] and out.obs.iloc[0,0] is not a.obs.iloc[0,0]
    assert out.var.iloc[0,0] == [1] and out.var.iloc[0,0] is not a.var.iloc[0,0]
    assert out.raw.var.iloc[0,0] == [1] and out.raw.var.iloc[0,0] is not a.raw.var.iloc[0,0]
    assert out.raw.var.columns.tolist() == a.raw.var.columns.tolist()

    refs = {name: getattr(a, name) for name in ('X','uns','obs','raw')}
    slots = {slot: getattr(a, slot)[key] for slot, key in [('layers','counts'),('obsm','embedding'),('obsp','graph'),('varm','loadings'),('varp','similarity')]}
    assert annotate_sc_features(a, species='human', inplace=True, overwrite=True) is a
    assert all(getattr(a, name) is ref for name, ref in refs.items())
    for slot, key in [('layers','counts'),('obsm','embedding'),('obsp','graph'),('varm','loadings'),('varp','similarity')]:
        assert getattr(a, slot)[key] is slots[slot]


def test_inplace_precheck_and_registry_atomic():
    a = fixture(); assert annotate_sc_features(a, species='human', inplace=True) is a
    before = a.var.copy(deep=True)
    with pytest.raises(ValueError): annotate_sc_features(a, species='human', inplace=True)
    pd.testing.assert_frame_equal(a.var, before)
    annotate_sc_features(a, species='human', overwrite=True, inplace=True)
    a.uns['sctidy'] = []
    before = a.var.copy(deep=True)
    with pytest.raises(ValueError): annotate_sc_features(a, species='human', overwrite=True, inplace=True)
    pd.testing.assert_frame_equal(a.var, before)


@pytest.mark.parametrize('legacy', ['gtf_path','symbol_column','annotation','annotation_source','annotation_db'])
def test_removed_high_level_arguments(legacy):
    with pytest.raises(TypeError): annotate_sc_features(fixture(), species='human', **{legacy:'x'})
    with pytest.raises(TypeError): sctidy_object(fixture()).annotate_sc_features(species='human', **{legacy:'x'})


@pytest.mark.parametrize('kwargs,error', [({'species':'rat'},ValueError),({'species':'hsa'},ValueError),({'species':'human','overwrite':1},TypeError),({'species':'human','qc_feature_sets':{'bad':[]}},ValueError),({'species':'human','qc_feature_sets':{'mt':['missing']}},ValueError)])
def test_invalid_options_preflight(kwargs,error):
    with pytest.raises(error): annotate_sc_features(fixture(), **kwargs)


def test_all_preflight_errors_happen_before_query(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('query must not run during preflight failure')
    monkeypatch.setattr(gene_annotation_db, 'convert_gene_ids', forbidden)
    bad_registry = fixture(); bad_registry.uns['sctidy'] = []
    bad_options = [
        (fixture(), {'species':'rat'}),
        (fixture(), {'species':'human','from_type':'bad'}),
        (fixture(), {'species':'human','overwrite':1}),
        (fixture(), {'species':'human','qc_feature_sets':{'bad':[]}}),
        (fixture(), {'species':'human','qc_feature_sets':{'mt':['absent']}}),
        (bad_registry, {'species':'human'}),
    ]
    existing = fixture(); existing.var['gene_symbol'] = 'old'
    bad_options.append((existing, {'species':'human'}))
    for obj, kwargs in bad_options:
        with pytest.raises((TypeError, ValueError)):
            annotate_sc_features(obj, **kwargs)


def test_missing_database_cwd_and_network_free(tmp_path, monkeypatch):
    internal = gene_annotation_db._internal_db_path('human')
    before = hashlib.sha256(internal.read_bytes()).hexdigest()
    monkeypatch.setattr(gene_annotation_db, '_internal_db_path', lambda species: internal)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(socket, 'socket', lambda *a, **k: (_ for _ in ()).throw(AssertionError('socket forbidden')))
    monkeypatch.setattr(subprocess, 'Popen', lambda *a, **k: (_ for _ in ()).throw(AssertionError('subprocess forbidden')))
    out = annotate_sc_features(fixture(), species='human')
    assert out.var.gene_symbol.iloc[0] == 'TP53'
    assert Path(out.uns['sctidy']['feature_annotation']['annotation_db']) == internal
    assert hashlib.sha256(internal.read_bytes()).hexdigest() == before
    monkeypatch.setattr(gene_annotation_db, '_internal_db_path', lambda species: tmp_path/'absent.sqlite')
    with pytest.raises(FileNotFoundError): annotate_sc_features(fixture(), species='human')
    with pytest.raises(FileNotFoundError): gene_annotation_db.convert_gene_ids(['x'], species='human')


def test_view_backed_and_lazy_rejected(tmp_path):
    a=fixture()
    with pytest.raises(ValueError): annotate_sc_features(a[:1], species='human', inplace=True)
    a.obs['nested'] = ['x'] * a.n_obs; a.var['nested'] = ['x'] * a.n_vars; a.raw.var['nested'] = ['x'] * a.raw.n_vars
    path=tmp_path/'backed.h5ad'; a.write_h5ad(path); backed=ad.read_h5ad(path, backed='r')
    try:
        with pytest.raises(ValueError, match='backed'): annotate_sc_features(backed, species='human')
    finally: backed.file.close()
    class LazyArray:
        def __array__(self, *args, **kwargs):
            raise AssertionError('lazy array coerced')
        def compute(self):
            raise AssertionError('lazy array computed')
    lazy=ad.AnnData(np.ones((2,2)),var=pd.DataFrame(index=['a','b']))
    lazy._X = LazyArray()
    with pytest.raises(ValueError,match='lazy'): annotate_sc_features(lazy,species='human')

