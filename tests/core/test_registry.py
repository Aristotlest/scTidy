"""Registry read policies, detached writes and core consumer contracts."""
import re
import warnings
from collections import UserDict
from types import MappingProxyType

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from sctidy.core import _artifacts, _idents, _library, _sources, _species, history, records
from sctidy.core import _registry as registry
from sctidy.core.tidy_object import sctidy_object

ROOT_ERROR = 'uns[sctidy] must be a mapping'
DEFAULTS_ERROR = "uns[sctidy]['defaults'] must be a mapping"


@pytest.fixture
def a():
    return ad.AnnData(np.ones((2, 3)))


def test_constants():
    assert registry.ROOT == 'sctidy'
    assert registry.SCHEMA_VERSION == '1.0'
    assert registry.SOURCES == 'sources'
    assert registry.DEFAULTS == 'defaults'
    assert registry.REDUCTIONS == 'reductions'
    assert registry.HISTORY == 'history'
    assert registry.ANALYSES == 'analyses'
    assert registry.SAMPLES == 'samples'
    assert registry.SPATIAL == 'spatial'
    assert registry.SPECIES == 'species'
    assert registry.CLUSTER_COLUMNS == 'cluster_columns'
    assert registry.SUBCLUSTER_ANNOTATION == 'subcluster_annotation'
    assert registry.WORKFLOWS == 'workflows'
    assert registry.IMPORT == 'import'
    assert registry.ANNOTATION == 'annotation'
    assert registry.MANUAL_ANNOTATION == 'manual_annotation'
    assert registry.PSEUDOBULK == 'pseudobulk'
    assert registry.SCTRANSFORM == 'sctransform'
    assert registry.MATURITY == 'maturity'
    assert registry.MATURITY_REFERENCE == 'maturity_reference'
    assert registry.REFERENCE == 'reference'
    assert registry.STATE_REFERENCE == 'state_reference'
    assert registry.AMBIENT_RNA == 'ambient_rna'
    assert registry.SUBCLUSTER == 'subcluster'
    assert registry.QC == 'qc'
    assert registry.GENE_QC == 'gene_qc'
    assert registry.QC_FLAGS == 'qc_flags'
    assert registry.QC_FILTER == 'qc_filter'
    assert registry.QC_FLAG_FILTER == 'qc_flag_filter'
    assert registry.FASTQ_WORKFLOW == 'fastq_workflow'
    assert registry.SCRUBLET == 'scrublet'
    assert registry.SCDBLFINDER == 'scdblfinder'
    assert registry.ASSAY == 'assay'
    assert registry.MODULE_SCORE == 'module_score'
    assert registry.DIMENSIONALITY == 'dimensionality'
    assert registry.FEATURE_ANNOTATION == 'feature_annotation'
    assert registry.SCANPY_WORKFLOW == 'scanpy_workflow'
    assert registry.SNN_CLUSTERING == 'snn_clustering'
    assert registry.CLUSTERING == 'clustering'
    assert registry.INTEGRATION == 'integration'
    assert registry.TRAJECTORY == 'trajectory'
    assert registry.TRAJECTORY_INPUT == 'trajectory_input'
    assert registry.SAMPLING == 'sampling'


def test_as_adata_and_wrapped_writes(a):
    obj = sctidy_object(a)
    assert registry.as_adata(a) is a
    assert registry.as_adata(obj) is obj.adata
    assert registry.as_adata(None) is None
    assert registry.as_adata(pd.DataFrame()) is None
    assert registry.set_field(obj, 'species', 'mouse')
    assert registry.root(obj) is a.uns['sctidy']
    assert a.uns['sctidy']['species'] == 'mouse'
    assert registry.drop_field(obj, 'species')
    assert 'species' not in a.uns['sctidy']
    with pytest.raises(TypeError):
        registry.set_field(None, 'x', 1)
    with pytest.raises(TypeError):
        registry.drop_field(None, 'x')
    with pytest.raises(TypeError):
        registry.update_root(None, {})


def test_missing_root(a):
    assert registry.root(a, strict=True) == {}
    assert registry.section(a, 'defaults', strict=True) == {}
    assert registry.field(a, 'x', default=1) == 1
    assert not registry.drop_field(a, 'x')
    assert 'sctidy' not in a.uns
    assert registry.set_field(a, 'x', None)
    assert a.uns['sctidy'] == {'x': None}


@pytest.mark.parametrize('bad', [[], 'x', 5, None])
def test_bad_root(a, bad):
    a.uns['sctidy'] = bad
    assert registry.root(a) == {}
    assert registry.section(a, 'defaults') == {}
    assert registry.field(a, 'x', default=42) == 42
    assert registry.string(a, 'x', section='defaults', default='fallback') == 'fallback'
    with pytest.raises(ValueError) as exc:
        registry.root(a, strict=True)
    assert str(exc.value) == ROOT_ERROR
    with pytest.raises(ValueError, match=re.escape(ROOT_ERROR)):
        registry.section(a, 'defaults', strict=True)


@pytest.mark.parametrize('bad', [[], 'x', None])
def test_bad_section(a, bad):
    a.uns['sctidy'] = {'defaults': bad}
    assert registry.section(a, 'defaults') == {}
    assert registry.field(a, 'x', section='defaults', default=42) == 42
    with pytest.raises(ValueError, match=re.escape(DEFAULTS_ERROR)):
        registry.section(a, 'defaults', strict=True)


@pytest.mark.parametrize('section', [None, 'defaults'])
@pytest.mark.parametrize('value, expected', [(None, 'fallback'), (1, 'fallback'), ('', ''), ('pt', 'pt')])
def test_field_and_string(a, section, value, expected):
    assert registry.set_field(a, 'x', value, section=section)
    assert registry.field(a, 'x', section=section, default='fallback') == value
    assert registry.string(a, 'x', section=section, default='fallback') == expected


def test_copy_on_write(a):
    old_defaults = {'idents': 'c'}
    old_root = {'defaults': old_defaults, 'sources': {'X': {'kind': 'counts'}}}
    a.uns['sctidy'] = old_root
    assert registry.root(a) is old_root
    assert registry.section(a, 'defaults') is old_defaults
    assert registry.set_field(a, 'idents', 'new', section='defaults')
    assert old_defaults == {'idents': 'c'}
    assert old_root['defaults'] is old_defaults
    assert a.uns['sctidy'] is not old_root
    assert a.uns['sctidy']['defaults'] is not old_defaults
    assert a.uns['sctidy'] == {'defaults': {'idents': 'new'}, 'sources': {'X': {'kind': 'counts'}}}


@pytest.mark.parametrize('drop_empty', [True, False])
def test_drop(a, drop_empty):
    old = {'defaults': {'x': None}}
    a.uns['sctidy'] = old
    assert not registry.drop_field(a, 'missing', section='defaults')
    assert a.uns['sctidy'] is old
    assert registry.drop_field(a, 'x', section='defaults', drop_empty_section=drop_empty)
    assert a.uns['sctidy'] is not old
    assert old == {'defaults': {'x': None}}
    assert a.uns['sctidy'] == ({} if drop_empty else {'defaults': {}})


@pytest.mark.parametrize('bad, error', [([], ROOT_ERROR), ({'defaults': []}, DEFAULTS_ERROR)])
def test_malformed_write_policies(a, bad, error):
    a.uns['sctidy'] = bad
    assert not registry.set_field(a, 'reduction', 'pca', section='defaults', on_malformed='skip')
    assert a.uns['sctidy'] is bad
    with pytest.raises(ValueError, match=re.escape(error)):
        registry.set_field(a, 'reduction', 'pca', section='defaults', on_malformed='raise')
    assert a.uns['sctidy'] is bad
    assert registry.set_field(a, 'reduction', 'pca', section='defaults', on_malformed='replace')
    assert a.uns['sctidy'] == {'defaults': {'reduction': 'pca'}}


@pytest.mark.parametrize('policy', ['skip', 'replace'])
@pytest.mark.parametrize('old', [None, {'defaults': None}])
def test_null_write(a, old, policy):
    a.uns['sctidy'] = old
    assert registry.set_field(a, 'x', 1, section='defaults', on_malformed=policy)
    assert a.uns['sctidy'] == {'defaults': {'x': 1}}


def test_write_errors(a):
    with pytest.raises(ValueError, match="unknown on_malformed policy 'bad'"):
        registry.set_field(a, 'x', 1, on_malformed='bad')
    a.uns['sctidy'] = None
    with pytest.raises(ValueError, match=re.escape(ROOT_ERROR)):
        registry.update_root(a, {'x': 1}, on_malformed='raise')
    a.uns['sctidy'] = {'defaults': None}
    with pytest.raises(ValueError, match=re.escape(DEFAULTS_ERROR)):
        registry.drop_field(a, 'x', section='defaults', on_malformed='raise')


@pytest.mark.parametrize('overwrite', [True, False])
def test_empty_update_does_not_publish_root(a, overwrite):
    assert not registry.update_root(a, {}, overwrite=overwrite)
    assert 'sctidy' not in a.uns
    old = {'species': 'human'}
    a.uns['sctidy'] = old
    assert not registry.update_root(a, {}, overwrite=overwrite)
    assert a.uns['sctidy'] is old


def test_update_root(a):
    old = {'x': None}
    a.uns['sctidy'] = old
    assert registry.update_root(a, {'x': 1, 'y': 2}, overwrite=False)
    filled = a.uns['sctidy']
    assert filled is not old and old == {'x': None}
    assert filled == {'x': None, 'y': 2}
    assert not registry.update_root(a, {'x': 3}, overwrite=False)
    assert a.uns['sctidy'] is filled
    assert registry.update_root(a, {'x': 3}, overwrite=True)
    assert a.uns['sctidy'] is not filled
    assert a.uns['sctidy'] == {'x': 3, 'y': 2}


def test_sources_and_records(a):
    a.uns['sctidy'] = []
    assert _sources.registered_kind(a, 'X') is None
    assert records._uns_record(a, 'data') == {}
    a.uns['sctidy'] = {'sources': {'X': {'kind': 'counts'}}}
    assert _sources.registered_kind(a, 'X') == 'counts'
    assert records._uns_record(a, 'data') is a.uns['sctidy']


def test_artifacts(a):
    a.uns['sctidy'] = []
    assert _artifacts.default_reduction(a) is None
    a.obs['pt'] = [1, 2]
    _artifacts.record_pseudotime(a, 'pt')
    assert _artifacts.default_pseudotime(a) == 'pt'
    _artifacts.record_pseudotime(a, None)
    assert 'pseudotime' not in a.uns['sctidy']['defaults']


@pytest.mark.parametrize('uns', [
    {}, {'sctidy': []}, {'sctidy': None}, {'sctidy': {}},
    {'sctidy': {'defaults': None}}, {'sctidy': {'defaults': []}},
])
def test_clear_absent_pseudotime_normalizes_defaults(a, uns):
    a.uns = uns
    _artifacts.record_pseudotime(a, None)
    assert a.uns['sctidy'] == {'defaults': {}}


def test_clear_absent_pseudotime_copies_existing_defaults(a):
    old = {'defaults': {'source': 'X'}, 'species': 'human'}
    a.uns['sctidy'] = old
    _artifacts.record_pseudotime(a, None)
    assert a.uns['sctidy'] == old == {'defaults': {'source': 'X'}, 'species': 'human'}
    assert a.uns['sctidy'] is not old
    assert a.uns['sctidy']['defaults'] is not old['defaults']


@pytest.fixture
def root_writes(a):
    writes = []

    class TrackingUns(dict):
        def __setitem__(self, key, value):
            if key == 'sctidy':
                writes.append(value)
            super().__setitem__(key, value)

    a.uns = TrackingUns()
    return writes


def test_idents_publish_once(a, root_writes):
    old = {'defaults': {'source': 'X'}, 'sources': {'X': {}}, 'schema_version': 'custom'}
    a.uns['sctidy'] = old
    root_writes.clear()
    _idents.record_idents(a, 'c', ['A', 'B'])
    assert root_writes == [{**old, 'defaults': {'source': 'X', 'idents': 'c'}, 'reductions': {}}]
    assert old['defaults'] == {'source': 'X'}
    assert 'reductions' not in old


def test_swap_obs_records(a, root_writes):
    old = {'defaults': {'idents': 'c', 'pseudotime': 'pt', 'source': 'X'},
           'spatial': {'library_column': 'c'}}
    a.uns['sctidy'] = old
    root_writes.clear()
    _artifacts._rename_obs_records(a, {'missing': 'other'})
    assert a.uns['sctidy'] is old
    _artifacts._rename_obs_records(a, {'c': 'pt', 'pt': 'c'})
    assert a.uns['sctidy'] == {
        'defaults': {'idents': 'pt', 'pseudotime': 'c', 'source': 'X'},
        'spatial': {'library_column': 'pt'},
    }
    assert old['defaults'] == {'idents': 'c', 'pseudotime': 'pt', 'source': 'X'}
    assert root_writes == [a.uns['sctidy']]
    assert old['spatial'] == {'library_column': 'c'}


def test_library(a):
    _library.record_library_column(a, 'lib')
    assert a.uns['sctidy']['spatial']['library_column'] == 'lib'
    _library.prune_library_record(a)
    assert 'spatial' not in a.uns['sctidy']


def test_species(a):
    _species.record_species(a, 'human')
    assert _species.recorded_species(a) == 'human'
    a.uns['sctidy']['species'] = 'bad'
    with pytest.raises(ValueError):
        _species.recorded_species(a)


def test_history(a):
    a.uns['sctidy'] = []
    assert history._history_of(a) == {}
    history._write(a, {}, {'function': 'f'}, None)
    assert a.uns['sctidy'] == []
    a.uns['sctidy'] = None
    history._write(a, {}, {'function': 'f'}, None)
    assert a.uns['sctidy']['history']['0001'] == {'step': 1, 'function': 'f'}


@pytest.mark.parametrize('bad', [[], 'invalid'])
def test_history_replaces_malformed_section(a, bad):
    old = {'history': bad, 'species': 'human'}
    a.uns['sctidy'] = old
    history._write(a, history._history_of(a), {'function': 'f'}, None)
    assert a.uns['sctidy'] == {'history': {'0001': {'step': 1, 'function': 'f'}}, 'species': 'human'}
    assert old['history'] is bad


def test_history_write_preserves_view_and_parent(a):
    old = {'history': {'0001': {'step': 1}}}
    a.uns['sctidy'] = old
    view = a[:1]
    backing = view._uns
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        history._write(view, history._history_of(view), {'function': 'f'}, [a._uns])
    assert view.is_view
    assert view._uns is backing
    assert backing['sctidy']['history'] == {
        '0001': {'step': 1}, '0002': {'step': 2, 'function': 'f'},
    }
    assert a.uns['sctidy'] is old
    assert old == {'history': {'0001': {'step': 1}}}


def test_idents(a):
    values = ['A', 'B']
    for bad, error in (([], ROOT_ERROR), ({'defaults': []}, DEFAULTS_ERROR)):
        a.uns['sctidy'] = bad
        assert _idents.active_ident(a) is None
        with pytest.raises(ValueError, match=re.escape(error)):
            _idents.record_idents(a, 'c', values)
        assert 'c' not in a.obs
    del a.uns['sctidy']
    _idents.record_idents(a, 'c', values)
    assert a.obs['c'].tolist() == values
    assert _idents.active_ident(a) == 'c'
    assert a.uns['sctidy'] == {'defaults': {'idents': 'c'}, 'sources': {},
                               'reductions': {}, 'schema_version': '1.0'}


@pytest.mark.parametrize('mapping', [UserDict, MappingProxyType])
def test_dict_only_consumers_ignore_or_reject_non_dict_root(a, mapping):
    old = mapping({'history': {'0001': {'step': 1}}, 'species': 'human'})
    a.uns['sctidy'] = old
    assert registry.root(a, strict=True) is old
    assert records._uns_record(a, 'data') == {}
    assert records.tidy_records(a).empty
    assert history._history_of(a) == {}
    history._write(a, {}, {'function': 'f'}, None)
    assert a.uns['sctidy'] is old
    with pytest.raises(ValueError, match=re.escape(ROOT_ERROR)):
        _idents.record_idents(a, 'c', ['A', 'B'])
    assert a.uns['sctidy'] is old
    assert 'c' not in a.obs


@pytest.mark.parametrize('mapping', [UserDict, MappingProxyType])
def test_dict_only_consumers_ignore_or_reject_non_dict_sections(a, mapping):
    old = {'defaults': mapping({}), 'history': mapping({'0003': {'step': 3}})}
    a.uns['sctidy'] = old
    assert registry.section(a, 'defaults', strict=True) is old['defaults']
    with pytest.raises(ValueError, match=re.escape(DEFAULTS_ERROR)):
        _idents.record_idents(a, 'c', ['A', 'B'])
    assert a.uns['sctidy'] is old
    assert 'c' not in a.obs
    base = history._history_of(a)
    assert base == {}
    history._write(a, base, {'function': 'f'}, None)
    assert a.uns['sctidy']['history'] == {'0001': {'step': 1, 'function': 'f'}}
    assert old['history'] == {'0003': {'step': 3}}


def test_set_root_and_remove_root(a):
    old = {'species': 'human'}
    a.uns['sctidy'] = old
    registry.set_field(a, 'species', 'mouse')
    assert a.uns['sctidy'] is not old and old == {'species': 'human'}
    assert registry.set_root(a, old)
    assert a.uns['sctidy'] is old
    assert registry.remove_root(a)
    assert 'sctidy' not in a.uns
    assert not registry.remove_root(a)
    with pytest.raises(TypeError):
        registry.set_root(object(), {})
    with pytest.raises(TypeError):
        registry.remove_root(object())
