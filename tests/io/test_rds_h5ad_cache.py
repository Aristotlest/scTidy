"""read_sc_object reads an RDS/RData/rda file through R once and loads the same-name h5ad in the working
directory afterwards."""
import os
import shutil
import warnings
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from sctidy.io import r_object_bridge
from sctidy.io.object_io import read_sc_object
from tests.io.test_seurat_import import fixtures as source_fixtures, R  # noqa: F401
from tests.io.test_seurat_h5ad_roundtrip import assert_adata_equal


def _imported():
    x = sparse.csr_matrix(np.array([[1, 0, 2], [0, 3, 1]], dtype=np.float32))
    a = ad.AnnData(x, obs=pd.DataFrame({'percent.mt': [1.5, 2.0]}, index=['c1', 'c2']),
                   var=pd.DataFrame(index=['g1', 'g2', 'g3']))
    a.layers['counts'] = x.copy()
    a.uns['sctidy'] = {'import': {'format': 'rds'}, 'sources': {'X': {'kind': 'counts'}}}
    return a


@pytest.fixture
def fake_r(monkeypatch):
    calls = []

    def read(path, **kwargs):
        calls.append(kwargs)
        warnings.warn('Seurat object has no umap reduction', UserWarning)
        return _imported()
    monkeypatch.setattr(r_object_bridge, '_read_r_object', read)
    return calls


@pytest.fixture
def workdir(tmp_path, monkeypatch):
    work = tmp_path / 'work'
    work.mkdir()
    monkeypatch.chdir(work)
    return work


@pytest.fixture
def rds(tmp_path, workdir):
    data = tmp_path / 'data'
    data.mkdir()
    path = data / 'sample.rds'
    path.write_bytes(b'stand-in; R is mocked')
    return path


def _cache(rds):
    return Path.cwd() / f'{rds.stem}.h5ad'


def _read(path, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        obj = read_sc_object(path, **kwargs)
    return obj, [str(w.message) for w in caught]


def test_second_read_loads_the_h5ad_and_replays_warnings(fake_r, rds, capsys):
    first, messages = _read(rds)
    printed = capsys.readouterr().out
    assert 'converting it to sample.h5ad' in printed and 'Saved' in printed
    assert len(fake_r) == 1 and _cache(rds).is_file()
    assert 'in the working directory' in printed
    # The data directory is left as it was: only the RDS.
    assert [x.name for x in rds.parent.iterdir()] == ['sample.rds']
    assert any('no umap' in m for m in messages)
    record = first.adata.uns['sctidy']['import']['h5ad_cache']
    assert record['path'] == str(_cache(rds))
    second, messages = _read(rds)
    assert len(fake_r) == 1
    assert 'Loading' in capsys.readouterr().out
    assert any('no umap' in m for m in messages)
    # Renaming runs after the cache on both paths.
    assert list(first.adata.obs) == list(second.adata.obs) == ['pct_mt']
    assert (first.adata.X != second.adata.X).nnz == 0
    assert second.adata.uns['sctidy']['import']['h5ad_cache']['key'] == record['key']
    plain, _ = _read(rds, rename_columns=False)
    assert len(fake_r) == 1 and list(plain.adata.obs) == ['percent_mt']


def test_changed_rds_or_options_reread_through_r(fake_r, rds):
    _read(rds)
    _read(rds, data_layer=False)
    assert len(fake_r) == 2
    _read(rds, data_layer=False)
    assert len(fake_r) == 2
    stat = rds.stat()
    os.utime(rds, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))
    _read(rds, data_layer=False)
    assert len(fake_r) == 3


def test_foreign_h5ad_is_neither_read_nor_overwritten(fake_r, rds):
    foreign = _cache(rds)
    ad.AnnData(np.ones((1, 1))).write_h5ad(foreign)
    before = foreign.read_bytes()
    for _ in range(2):
        _, messages = _read(rds)
        assert any('not written by the scTidy R-object cache' in m for m in messages)
    assert len(fake_r) == 2 and foreign.read_bytes() == before


def test_derived_object_saved_under_the_cache_name_is_not_the_cache(fake_r, rds):
    obj, _ = _read(rds)
    assert len(fake_r) == 1
    # A processed object keeps the import record in uns; saved over the cache it is foreign.
    obj.adata.X = obj.adata.X * 100
    obj.adata.write_h5ad(_cache(rds))
    before = _cache(rds).read_bytes()
    again, messages = _read(rds)
    assert len(fake_r) == 2 and any('not written by the scTidy R-object cache' in m for m in messages)
    assert again.adata.X.max() == 3 and _cache(rds).read_bytes() == before


def test_opt_out_and_failed_write(fake_r, rds, monkeypatch):
    obj, _ = _read(rds, cache_h5ad=False)
    assert len(fake_r) == 1 and not _cache(rds).exists()
    assert 'h5ad_cache' not in obj.adata.uns['sctidy']['import']
    with pytest.raises(TypeError, match='cache_h5ad'):
        read_sc_object(rds, cache_h5ad='yes')

    def refuse(self, *args, **kwargs):
        raise PermissionError('read-only directory')
    monkeypatch.setattr(ad.AnnData, 'write_h5ad', refuse)
    obj, messages = _read(rds)
    assert any('could not write the h5ad cache' in m for m in messages)
    assert 'h5ad_cache' not in obj.adata.uns['sctidy']['import']
    assert not list(Path.cwd().glob('*.h5ad')) and not list(Path.cwd().glob('.*.tmp'))


def test_real_seurat_rds_second_read_needs_no_r(source_fixtures, tmp_path, workdir):
    rds = tmp_path / 'v3.rds'
    shutil.copy(source_fixtures / 'v3.rds', rds)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        first = read_sc_object(rds, rscript=R, data_layer='data').adata
        # A missing Rscript proves the second read never starts R.
        second = read_sc_object(rds, rscript=tmp_path / 'no-Rscript', data_layer='data').adata
    assert (workdir / 'v3.h5ad').is_file() and not (tmp_path / 'v3.h5ad').exists()
    for a in (first, second):
        a.uns['sctidy'].pop('history', None)
    assert_adata_equal(first, second)


def test_old_cache_next_to_the_rds_is_ignored(fake_r, rds):
    # A cache an earlier version wrote beside the RDS is neither read nor touched.
    beside = rds.with_suffix('.h5ad')
    ad.AnnData(np.ones((1, 1))).write_h5ad(beside)
    before = beside.read_bytes()
    _read(rds)
    _read(rds)
    assert len(fake_r) == 1 and _cache(rds).is_file() and beside.read_bytes() == before


@pytest.mark.parametrize('name', ['seu.RData', 'seu.rda'])
def test_rdata_is_cached_like_rds(fake_r, tmp_path, workdir, name, capsys):
    path = tmp_path / name
    path.write_bytes(b'stand-in; R is mocked')
    first, _ = _read(path)
    assert len(fake_r) == 1 and (workdir / 'seu.h5ad').is_file() and 'Saved' in capsys.readouterr().out
    assert [x.name for x in tmp_path.iterdir() if x.is_file()] == [name]
    second, messages = _read(path)
    assert len(fake_r) == 1 and 'Loading' in capsys.readouterr().out
    assert any('no umap' in m for m in messages)
    assert (first.adata.X != second.adata.X).nnz == 0
    # object_name is part of the RData key: another object is read through R again.
    _read(path, object_name='other')
    assert len(fake_r) == 2 and fake_r[-1]['object_name'] == 'other'
    _read(path, object_name='other')
    assert len(fake_r) == 2


def test_rdata_opt_out(fake_r, tmp_path, workdir):
    path = tmp_path / 'seu.RData'
    path.write_bytes(b'stand-in; R is mocked')
    _read(path, cache_h5ad=False)
    _read(path, cache_h5ad=False)
    assert len(fake_r) == 2 and not list(workdir.glob('*.h5ad'))


def test_real_seurat_rdata_second_read_needs_no_r(source_fixtures, tmp_path, workdir):
    path = tmp_path / 'v3.RData'
    shutil.copy(source_fixtures / 'v3.RData', path)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        first = read_sc_object(path, rscript=R, data_layer='data').adata
        # A missing Rscript proves the second read never starts R.
        second = read_sc_object(path, rscript=tmp_path / 'no-Rscript', data_layer='data').adata
    assert (workdir / 'v3.h5ad').is_file()
    for a in (first, second):
        a.uns['sctidy'].pop('history', None)
    assert_adata_equal(first, second)
