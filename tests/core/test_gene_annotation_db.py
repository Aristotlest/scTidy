"""Synthetic OrgDb-shaped fixtures, not claims about real release content."""
import hashlib
import os
import socket
import sqlite3
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from sctidy.core.gene_annotation_db import build_gene_annotation_db as build, convert_gene_ids as query
from sctidy.io.object_io import create_sc_object
from sctidy.pp.features import annotate_sc_features


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def fail(*a, **k):
        raise AssertionError('network forbidden')
    monkeypatch.setattr(socket, 'socket', fail)


def source(path, species='human'):
    tax, schema, prefix = ('9606','HUMAN_DB','ENSG') if species in ('hsa', 'human') else ('10090','MOUSE_DB','ENSMUSG')
    with sqlite3.connect(path) as c:
        c.executescript('''CREATE TABLE metadata(name TEXT,value TEXT);
        CREATE TABLE genes(_id INTEGER,gene_id TEXT);
        CREATE TABLE gene_info(_id INTEGER,gene_name TEXT,symbol TEXT);
        CREATE TABLE ensembl(_id INTEGER,ensembl_id TEXT);''')
        c.executemany('INSERT INTO metadata VALUES (?,?)', [('TAXID',tax),('DBSCHEMA',schema)])
        c.executemany('INSERT INTO genes VALUES (?,?)', [(1,'101'),(2,'102'),(3,'103'),(4,'104'),(5,'105')])
        c.executemany('INSERT INTO gene_info VALUES (?,?,?)', [(1,'a','A'),(2,'b','B'),(3,'a','A'),(4,'empty',' '),(5,'null',None)])
        c.executemany('INSERT INTO ensembl VALUES (?,?)', [(1,prefix+'1'),(1,prefix+'1'),(2,prefix+'1.2'),(3,prefix+'3'),(2,prefix+'4'),(1,prefix+'4')])
    return path


@pytest.fixture
def db(tmp_path):
    src = source(tmp_path/'source with spaces.sqlite')
    dst = tmp_path/'db # ? spaces.sqlite'
    before = hashlib.sha256(src.read_bytes()).hexdigest()
    src.chmod(0o444)
    build(src,dst,species='human',source_version='fixture')
    assert hashlib.sha256(src.read_bytes()).hexdigest() == before
    return src,dst


def test_modes_candidates(db):
    src,dst=db
    ids=['A','ENSG1','101','absent','ENSG4','ENSG1','a',"' OR 1=1 --"]
    result=query(ids,db_path=dst,species='human',strip_ensembl_version=False)  # exact-key semantics
    assert type(result) is pd.DataFrame
    assert list(result.columns)==['gene_symbol']
    assert result.index.tolist()==ids[:4]+['ENSG4','ENSG4']+ids[5:]
    assert result.loc['ENSG4','gene_symbol'].tolist()==['A','B']
    assert pd.isna(result.loc['absent','gene_symbol'])
    assert pd.isna(result.loc['a','gene_symbol'])
    assert result.attrs['taxid']=='9606'
    assert result.attrs['source_version']=='fixture'
    assert query([],db_path=dst,species='human').shape==(0,1)
    assert query(['101'],db_path=dst,species='human',from_type='ENTREZID').iloc[0,0]=='A'
    assert pd.isna(query(['ENSG1'],db_path=dst,species='human',from_type='SYMBOL').iloc[0,0])
    assert ids[0]=='A'


def test_versions(db):
    _,dst=db
    assert query(['ENSG1.2'],db_path=dst,species='human',strip_ensembl_version=False).iloc[0,0]=='B'
    assert pd.isna(query(['ENSG1.9'],db_path=dst,species='human',strip_ensembl_version=False).iloc[0,0])
    # default: the version suffix is removed before lookup
    assert query(['ENSG1.9'],db_path=dst,species='human').gene_symbol.tolist()==['A','B']
    r=query(['ENSG1.9','ENSG1.9'],db_path=dst,species='human',strip_ensembl_version=True)
    assert r.gene_symbol.tolist()==['A','B','A','B']
    assert r.index.tolist()==['ENSG1.9']*4
    with pytest.raises(ValueError, match="species='human', but the Ensembl gene IDs are mouse"):
        query(['ENSMUSG1.2'],db_path=dst,species='human',from_type='ENSEMBL',strip_ensembl_version=True)


def test_low_level_query_is_not_one_row_per_input_renaming(db):
    ids = ['ENSG4', 'absent']
    result = query(ids, db_path=db[1], species='human')
    assert ids == ['ENSG4', 'absent']
    assert result.index.tolist() == ['ENSG4', 'ENSG4', 'absent']
    assert result.gene_symbol.iloc[:2].tolist() == ['A', 'B']
    assert pd.isna(result.gene_symbol.iloc[2])
    assert not {'output_id', 'status', 'duplicate_symbol'} & set(result)
    for keyword in ['inplace', 'old_assay', 'return_type', 'ambiguous']:
        with pytest.raises(TypeError, match=keyword):
            query(ids, db_path=db[1], species='human', **{keyword: True})


def test_batches_and_indexes(db):
    _,dst=db
    r=query([str(i) for i in range(1500)],db_path=dst,species='human')
    assert len(r)==1500
    with sqlite3.connect(dst) as c:
        for column in ('lookup_id','normalized_id'):
            plan=str(c.execute(f'EXPLAIN QUERY PLAN SELECT gene_symbol FROM mapping WHERE id_type=? AND {column} IN (?,?)',('ENSEMBL','ENSG1','ENSG2')).fetchall())
            assert 'SEARCH' in plan and 'INDEX' in plan


@pytest.mark.parametrize('code,species',[('hsa','human'),('mmu','mouse')])
def test_taxa(tmp_path,code,species):
    src=source(tmp_path/'s',code); dst=tmp_path/'d'
    build(src,dst,species=species,source_version='f')
    assert query(['101'],db_path=dst,species=species).iloc[0,0]=='A'
    wrong='mouse' if species=='human' else 'human'
    with pytest.raises(ValueError, match=f"use species={species!r}"): query(['101'],db_path=dst,species=code)
    with pytest.raises(ValueError, match=f"use species={species!r}"): build(src,tmp_path/'c',species=code,source_version='f')
    with pytest.raises(ValueError): query(['101'],db_path=dst,species=wrong)
    with pytest.raises(ValueError): build(src,tmp_path/'bad',species=wrong,source_version='f')


def test_errors_and_atomic(db,tmp_path,monkeypatch):
    src,dst=db
    before=dst.read_bytes()
    with pytest.raises(FileExistsError): build(src,dst,species='human',source_version='f')
    with pytest.raises(ValueError): build(src,src,species='human',source_version='f',overwrite=True)
    link=tmp_path/'hardlink'; os.link(src,link)
    with pytest.raises(ValueError): build(src,link,species='human',source_version='f',overwrite=True)
    def fail(*a): raise OSError('publication failure')
    monkeypatch.setattr(os,'replace',fail)
    with pytest.raises(OSError): build(src,dst,species='human',source_version='f',overwrite=True)
    assert dst.read_bytes()==before
    assert not list(tmp_path.glob('.*.tmp'))
    with pytest.raises(FileNotFoundError): query([],db_path=tmp_path/'missing',species='human')
    assert not (tmp_path/'missing').exists()
    with pytest.raises(ValueError): build('https://invalid',tmp_path/'x',species='human',source_version='f')
    with pytest.raises(ValueError): query([],db_path=src,species='human')


@pytest.mark.parametrize('kwargs',[{'species':'rat'},{'species':None},{'species':'hsa','from_type':'alias'}, {'species':'hsa','strip_ensembl_version':1}])
def test_invalid_options(db,kwargs):
    with pytest.raises((TypeError,ValueError)): query([],db_path=db[1],**kwargs)


@pytest.mark.parametrize('ids',['A',[None],[' '],[1],42])
def test_invalid_ids(db,ids):
    with pytest.raises((TypeError,ValueError)): query(ids,db_path=db[1],species='human')


def test_bad_sources(tmp_path):
    src=tmp_path/'bad'; src.write_text('not sqlite\n')
    with pytest.raises(ValueError): build(src,tmp_path/'out',species='human',source_version='f')
    assert not (tmp_path/'out').exists()
    with pytest.raises(FileNotFoundError): build(tmp_path/'missing',tmp_path/'out',species='human',source_version='f')
    with pytest.raises(ValueError): build(src,tmp_path/'out',species='human',source_version='')
    src.unlink()
    with sqlite3.connect(src) as c: c.execute('CREATE TABLE metadata(name,value)')
    with pytest.raises(ValueError,match='schema'): build(src,tmp_path/'out',species='human',source_version='f')


def test_annotation_and_io(db,tmp_path,monkeypatch):
    monkeypatch.setattr('sctidy.core.gene_annotation_db._internal_db_path',lambda species: db[1])
    counts=pd.DataFrame([[1,2,3,0]],index=['c'],columns=['ENSG1.9','ENSG3','ENSG4','absent'])
    obj=create_sc_object(counts); original=obj.adata.copy()
    result=obj.annotate_sc_features(species='human',strip_ensembl_version=True)
    assert obj.features.equals(original.var) and np.array_equal(result.adata.X,original.X)
    assert result.features.loc['ENSG1.9','gene_label']=='ENSG1.9_A;ENSG1.9_B'
    assert pd.isna(result.features.loc['ENSG1.9','gene_symbol'])
    assert result.features.loc['ENSG3','gene_label']=='ENSG3_A'
    record=result.adata.uns['sctidy']['feature_annotation']
    assert record['input_kind']=='sqlite' and record['db_species']=='human'
    assert record['species']=='human' and record['source_version']=='fixture'
    assert result.adata.uns['sctidy']['sources']==original.uns['sctidy']['sources']
    result.adata.write_h5ad(tmp_path/'x.h5ad')
    loaded=ad.read_h5ad(tmp_path/'x.h5ad')
    assert loaded.uns['sctidy']['feature_annotation']['taxid']=='9606'
    native=annotate_sc_features(original,species='human')
    assert type(native) is ad.AnnData
    assert obj.annotate_sc_features(species='human',inplace=True) is obj


def test_preflight_and_no_partial_writes(db,monkeypatch):
    monkeypatch.setattr('sctidy.core.gene_annotation_db._internal_db_path',lambda species: db[1])
    obj=create_sc_object(pd.DataFrame([[1]],index=['c'],columns=['ENSG1']))
    before=obj.adata.copy()
    for kwargs in ({'species':'mmu'}, {'species':'hsa','qc_feature_sets':{'bad':[]}}):
        with pytest.raises(ValueError): obj.annotate_sc_features(inplace=True,**kwargs)
        assert obj.features.equals(before.var) and obj.adata.uns==before.uns
    with pytest.raises(ValueError): obj.annotate_sc_features(species='human',from_type='BAD')
    obj.annotate_sc_features(species='human',inplace=True)
    def fail(*a,**k): raise AssertionError('query before conflict check')
    monkeypatch.setattr('sctidy.core.gene_annotation_db.convert_gene_ids',fail)
    with pytest.raises(ValueError): obj.annotate_sc_features(species='human',inplace=True)
    with pytest.raises(ValueError): annotate_sc_features(before[:,:],species='human',inplace=True)


def test_gtf_module_and_api_removed():
    import importlib.util
    from pathlib import Path
    root=Path(__file__).resolve().parents[2]
    assert importlib.util.find_spec('gene_annotation') is None
    assert not (root/'gene_annotation.py').exists()
