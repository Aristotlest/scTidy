import warnings
import numpy as np
import pandas as pd
import importlib.util
import pytest
from pandas.testing import assert_series_equal, assert_frame_equal
from sctidy.stats.gsea_plotting import (
    prepare_preranked_gsea_curve as prepare,
    plot_preranked_gsea_gene as plot,
)
from sctidy.stats.preranked_gsea import run_preranked_gsea

needs_gseapy = pytest.mark.skipif(importlib.util.find_spec('gseapy') is None, reason='optional gseapy backend not installed')


@needs_gseapy
def test_curve_hand_oracle_active_kernel_and_render_nonmember_marker():
    ranking = pd.Series([3.,2.,1.,-1.,-2.], index=list('abcde'))
    before = ranking.copy()
    curve = prepare(ranking, gene_sets={'set':['a','b']}, gene_set_id='set')
    assert_series_equal(ranking, before)
    np.testing.assert_allclose(curve.running_es, [0.6,1,2/3,1/3,0], atol=1e-12)
    assert curve.attrs['es'] == pytest.approx(1.)
    assert not {'nes','pval','fdr'} & set(curve.attrs)
    assert curve.is_hit.tolist() == [True,True,False,False,False]
    original = curve.copy(deep=True)
    p = plot(curve, gene_set_id='set', gene_id='d', gene_label='Not a member')
    assert p.gene_marker['rank'].tolist() == [4]
    es, hits, metric = p.items
    assert metric.layers[1]._data.xintercept.tolist() == [4.]
    assert not curve.loc[curve.gene_id == 'd','is_hit'].item()
    p.draw()
    # Three gseaplot2 panels stacked like the R patchwork.
    assert [type(layer.geom).__name__ for layer in es.layers] == ['geom_line']
    assert [type(layer.geom).__name__ for layer in hits.layers] == ['geom_linerange', 'geom_rect']
    assert [type(layer.geom).__name__ for layer in metric.layers] == ['geom_segment', 'geom_vline', 'geom_text']
    assert (es.labels.y, metric.labels.x, metric.labels.y) == (
        'Running Enrichment Score', 'Rank in Ordered Dataset', 'Ranked List Metric')
    assert_frame_equal(curve, original)
    result = run_preranked_gsea(ranking, gene_sets={'set':['a','b']}, min_gene_set_size=1, max_gene_set_size=4, n_permutations=20)
    assert float(result.ES.iloc[0]) == pytest.approx(curve.attrs['es'])


@needs_gseapy
def test_negative_unweighted_ties_and_missing_marker():
    ranking = pd.Series([2.,2.,0.,-1.], index=list('abcd'))
    with pytest.warns(UserWarning, match='Tied'):
        curve = prepare(ranking, gene_sets={'s':['d']}, gene_set_id='s', weight=0)
    assert curve.gene_id.tolist() == list('abcd')
    np.testing.assert_allclose(curve.running_es, [-1/3,-2/3,-1,0], atol=1e-12)
    with pytest.warns(UserWarning, match='absent'):
        p = plot(curve, gene_set_id='s', gene_id='absent')
    p.draw()


@needs_gseapy
def test_validation():
    ranking = pd.Series([3.,2.,-1.], index=list('abc'))
    for members in [[], list('abc'), ['x']]:
        with pytest.raises(ValueError):
            prepare(ranking, gene_sets={'s':members}, gene_set_id='s')
    with pytest.raises(ValueError):
        prepare(ranking, gene_sets={'s':['a']}, gene_set_id='missing')
    curve = prepare(ranking, gene_sets={'s':['a']}, gene_set_id='s')
    with pytest.raises(ValueError):
        plot(curve, gene_set_id='wrong')
    with pytest.raises(ValueError):
        plot(curve.assign(rank=[3,2,1]), gene_set_id='s')


@needs_gseapy
def test_r_lookup_and_significance_keywords_are_not_noops():
    # The formerly unsupported keywords now have explicit semantics; retain
    # this test's no-silent-noop contract rather than expecting TypeError.
    curve = prepare(pd.Series([3., 2., -1.], index=list('abc')),
                    gene_sets={'s': ['a']}, gene_set_id='s')
    with pytest.warns(UserWarning, match='Gene symbol is not in the annotation database: a'):
        assert plot(curve, gene_set_id='s', gene_symbol='a', species='human').gene_marker is None
    with pytest.raises(ValueError, match='species'):
        plot(curve, gene_set_id='s', species='unknown')
    with pytest.raises(ValueError, match='curve.attrs.*nes.*p_value'):
        plot(curve, gene_set_id='s', show_pvalue=True)


@pytest.fixture
def annotation_snapshot(tmp_path, monkeypatch):
    """Synthetic hsa/mmu snapshots through the real builder and query code."""
    import socket
    import sqlite3
    from sctidy.core import gene_annotation_db as db
    paths = {}
    for species, symbol, taxid, schema in [('hsa', 'MARK', '9606', 'HUMAN_DB'),
                                           ('mmu', 'Mark', '10090', 'MOUSE_DB')]:
        src, dst = tmp_path / (species + '-src'), tmp_path / (species + '.sqlite')
        with sqlite3.connect(src) as con:
            con.executescript('''CREATE TABLE metadata(name TEXT,value TEXT);
                CREATE TABLE genes(_id INTEGER,gene_id TEXT);
                CREATE TABLE gene_info(_id INTEGER,gene_name TEXT,symbol TEXT);
                CREATE TABLE ensembl(_id INTEGER,ensembl_id TEXT);''')
            con.executemany('INSERT INTO metadata VALUES (?,?)', [('TAXID', taxid), ('DBSCHEMA', schema)])
            con.executemany('INSERT INTO genes VALUES (?,?)', [(1, '101'), (2, '102'), (3, '103'), (4, '999')])
            con.executemany('INSERT INTO gene_info VALUES (?,?,?)',
                            [(1, 'hit', 'OTHER'), (2, 'marker', symbol),
                             (3, 'marker2', symbol), (4, 'unranked', 'UNRANKED')])
        db.build_gene_annotation_db(src, dst, species={'hsa': 'human', 'mmu': 'mouse'}[species], source_version='synthetic-gsea')
        paths[species] = dst
    monkeypatch.setattr(db, '_internal_db_path', lambda species: paths[species])
    def no_network(*args, **kwargs):
        raise AssertionError('network forbidden')
    monkeypatch.setattr(socket, 'socket', no_network)
    return paths


def _synthetic_curve(ids=('101', '102', '103', '104')):
    return prepare(pd.Series([4., 2., 1., -2.], index=ids),
                   gene_sets={'s': [ids[0]]}, gene_set_id='s')


@needs_gseapy
@pytest.mark.parametrize('species,symbol', [('human', 'MARK'), ('mouse', 'Mark')])
def test_offline_symbol_multi_id_nonmember_marker(annotation_snapshot, species, symbol):
    curve = _synthetic_curve()
    before = curve.copy(deep=True)
    before_attrs = dict(curve.attrs)
    with pytest.warns(UserWarning, match='multiple ranked ENTREZIDs; all positions are marked: 102, 103'):
        p = plot(curve, gene_set_id='s', gene_symbol=symbol, species=species)
    assert p.items[2].layers[1]._data.xintercept.tolist() == [2., 3.]
    assert p.gene_marker.columns.tolist() == ['gene_symbol', 'entrez_id', 'rank', 'statistic', 'in_pathway']
    assert p.gene_marker.gene_symbol.tolist() == [symbol, symbol]
    assert p.gene_marker.entrez_id.tolist() == ['102', '103']
    assert p.gene_marker['rank'].tolist() == [2, 3]
    assert p.gene_marker.statistic.tolist() == [2., 1.]
    assert p.gene_marker.in_pathway.tolist() == [False, False]
    assert p.gene_marker.attrs['species'] == species
    assert p.gene_marker.attrs['source_version'] == 'synthetic-gsea'
    assert p.gene_marker.attrs['db_path'] == str(annotation_snapshot[{'human': 'hsa', 'mouse': 'mmu'}[species]])
    p.draw()
    assert_frame_equal(curve, before)
    assert curve.attrs == before_attrs


@pytest.mark.parametrize('symbol,message', [('MISSING', 'not in the annotation database'),
                                            ('UNRANKED', 'absent from the ranked list'),
                                            ('101', 'not in the annotation database'),
                                            ('Mark', 'not in the annotation database')])
@needs_gseapy
def test_unmatched_symbol_never_falls_back_to_gene_id(annotation_snapshot, symbol, message):
    with pytest.warns(UserWarning, match=message + ': ' + symbol):
        p = plot(_synthetic_curve(), gene_set_id='s', gene_symbol=symbol, species='human')
    assert p.gene_marker is None
    assert len(p.items[2].layers) == 1


@needs_gseapy
def test_symbol_literal_ranking_is_not_an_id_lookup(annotation_snapshot):
    with pytest.warns(UserWarning, match='absent from the ranked list: MARK'):
        p = plot(_synthetic_curve(('101', 'MARK', '104', '105')),
                 gene_set_id='s', gene_symbol='MARK', species='human')
    assert p.gene_marker is None
    # Explicit exact-ID path remains available in any namespace.
    p = plot(_synthetic_curve(('101', 'MARK', '104', '105')),
             gene_set_id='s', gene_id='MARK', gene_label='display only')
    assert p.gene_marker.entrez_id.tolist() == ['MARK']
    assert p.gene_marker.gene_symbol.isna().all()


@needs_gseapy
@pytest.mark.parametrize('species,symbol', [('human', 'MARK'), ('mouse', 'Mark')])
def test_offline_single_id_symbol_marker(annotation_snapshot, species, symbol):
    curve = _synthetic_curve(('101', '102', '104', '105'))
    with warnings.catch_warnings():
        warnings.simplefilter('error', UserWarning)
        p = plot(curve, gene_set_id='s', gene_symbol=symbol,
                 gene_label='display only', species=species)
    assert p.gene_marker.entrez_id.tolist() == ['102']
    assert p.gene_marker.gene_symbol.tolist() == [symbol]
    assert p.items[2].layers[2]._data.label.tolist() == ['display only']


@needs_gseapy
def test_explicit_nes_fdr_without_raw_pvalue():
    curve = _synthetic_curve()
    curve.attrs.update(nes=1.25, fdr=0.01)
    p = plot(curve, gene_set_id='s')
    assert p.gsea_stat_label == 'NES = 1.250\nFDR = 0.010'  # R formatC(digits = 3, format = "f")
    assert 'p_value' not in p.gsea_statistics
    assert p.gsea_statistics == {'nes': 1.25, 'fdr': 0.01}


@needs_gseapy
def test_stat_columns_and_backend_es_are_not_significance():
    curve = _synthetic_curve().assign(nes=9., fdr=0., p_value=0.)
    assert plot(curve, gene_set_id='s').gsea_stat_label is None
    with pytest.raises(ValueError, match='missing required explicit statistics'):
        plot(curve, gene_set_id='s', show_pvalue=True)


@needs_gseapy
def test_shipped_snapshots_hsa_mmu():
    for species, symbol, identifier in [('human', 'TP53', '7157'), ('mouse', 'Trp53', '22059')]:
        curve = _synthetic_curve(('unmapped', identifier, 'other', 'last'))
        p = plot(curve, gene_set_id='s', gene_symbol=symbol, species=species)
        assert p.gene_marker.entrez_id.tolist() == [identifier]
        assert p.gene_marker['rank'].tolist() == [2]


@needs_gseapy
@pytest.mark.parametrize('adjusted_key', ['fdr', 'adjusted_p_value'])
@pytest.mark.parametrize('show_pvalue', [False, True])
def test_explicit_stats_labels_and_input_unchanged(adjusted_key, show_pvalue):
    curve = _synthetic_curve()
    curve.attrs.update(nes=-1.75, p_value=0.003, description='Explicit pathway')
    curve.attrs[adjusted_key] = 0.02
    before = curve.copy(deep=True)
    attrs = dict(curve.attrs)
    p = plot(curve, gene_set_id='s', gene_id='102', show_pvalue=show_pvalue)
    expected = 'NES = -1.750\nFDR = 0.020' + ('\np = 0.003' if show_pvalue else '')
    assert p.gsea_stat_label == expected
    assert p.items[0].layers[-1]._data.label.tolist() == [expected]
    assert p.items[0].labels.title == 'Explicit pathway'
    assert p.gsea_statistics[adjusted_key] == 0.02
    p.draw()
    assert_frame_equal(curve, before)
    assert curve.attrs == attrs


@pytest.mark.parametrize('attrs,show', [({}, True), ({'nes': 1.2}, False),
    ({'fdr': 0.02}, False), ({'p_value': 0.1}, False),
    ({'nes': 1.2, 'fdr': 0.02}, True)])
@needs_gseapy
def test_missing_explicit_statistics_rejected(attrs, show):
    curve = _synthetic_curve()
    curve.attrs.update(attrs)
    with pytest.raises(ValueError, match='curve.attrs missing required explicit statistics'):
        plot(curve, gene_set_id='s', show_pvalue=show)


@pytest.mark.parametrize('attrs', [
    {'nes': np.nan, 'fdr': 0.1}, {'nes': True, 'fdr': 0.1},
    {'nes': '1.2', 'fdr': 0.1}, {'nes': 1., 'fdr': -0.1},
    {'nes': 1., 'fdr': 0.1, 'p_value': np.inf},
    {'nes': 1., 'fdr': 0.1, 'adjusted_p_value': 0.2}, {'description': ''}])
@needs_gseapy
def test_invalid_statistics_rejected(attrs):
    curve = _synthetic_curve()
    curve.attrs.update(attrs)
    with pytest.raises(ValueError, match='curve.attrs'):
        plot(curve, gene_set_id='s')


@needs_gseapy
def test_no_stats_or_description_only_remains_plain():
    curve = _synthetic_curve()
    for extra in ({}, {'description': 'Only title'}):
        curve.attrs.update(extra)
        p = plot(curve, gene_set_id='s')
        assert p.gsea_stat_label is None
        assert p.gsea_statistics == {}
        assert p.gene_marker is None


@pytest.mark.parametrize('kwargs,error', [({'gene_symbol': ''}, ValueError),
    ({'gene_symbol': ['MARK']}, ValueError), ({'species': 'hsa'}, ValueError),
    ({'species': None, 'gene_symbol': 'MARK'}, ValueError), ({'show_pvalue': 1}, TypeError),
    ({'gene_symbol': 'MARK', 'gene_id': '102'}, ValueError)])
@needs_gseapy
def test_new_parameter_validation(kwargs, error):
    with pytest.raises(error):
        plot(_synthetic_curve(), gene_set_id='s', **kwargs)


_RESULT_COLUMNS = {
    'gseapy': ['Term', 'ES', 'NES', 'NOM p-val', 'FDR q-val'],
    'clusterprofiler': ['term_id', 'enrichment_score', 'nes', 'p_value', 'adjusted_p_value'],
}


def _result_table(fmt):
    return pd.DataFrame([['s', 1., 1.5, 0.02, 0.04]], columns=_RESULT_COLUMNS[fmt])


def _prepare_bound(table, fmt='gseapy', **kwargs):
    return prepare(pd.Series([4., 2., 1., -2.], index=list('abcd')),
                   gene_sets={'s': ['a']}, gene_set_id='s',
                   gsea_result=table, result_format=fmt, **kwargs)


@needs_gseapy
@pytest.mark.parametrize('weight', [0., 1., 1.5])
def test_native_result_binding_real_draw_and_no_mutation(weight):
    # Low permutations exercise plumbing only, not scientific inference.
    ranking = pd.Series([5., 4., 3., 2., 1., -1., -2., -3., -4., -5.],
                        index=[str(i) for i in range(10)])
    sets = {'positive': ['0', '1', '3'], 'negative': ['7', '8', '9']}
    ranking_before = ranking.copy()
    sets_before = {key: list(value) for key, value in sets.items()}
    table = run_preranked_gsea(ranking, gene_sets=sets, min_gene_set_size=3,
                              max_gene_set_size=4, n_permutations=40, random_seed=17, weight=weight)
    before = table.copy(deep=True)
    rng_before = np.random.get_state()
    for term in sets:
        curve = prepare(ranking, gene_sets=sets, gene_set_id=term,
                        weight=weight, gsea_result=table)
        row = table.loc[table.Term == term].iloc[0]
        assert curve.attrs['nes'] == row['NES']
        assert curve.attrs['p_value'] == row['NOM p-val']
        assert curve.attrs['fdr'] == row['FDR q-val']
        assert curve.attrs['nperm'] == 0  # Curve kernel only, not external inference.
        assert 'description' not in curve.attrs
        assert curve.attrs['statistics_source']['result_format'] == 'gseapy'
        p = plot(curve, gene_set_id=term, show_pvalue=True)
        assert p.gsea_statistics == {k: curve.attrs[k] for k in ('nes', 'fdr', 'p_value')}
        figure = p.draw()
        import matplotlib.pyplot as plt
        plt.close(figure)
    after_rng = np.random.get_state()
    assert rng_before[0] == after_rng[0]
    np.testing.assert_array_equal(rng_before[1], after_rng[1])
    assert rng_before[2:] == after_rng[2:]
    assert_frame_equal(table, before)
    assert_series_equal(ranking, ranking_before)
    assert sets == sets_before


@needs_gseapy
@pytest.mark.parametrize('fmt', list(_RESULT_COLUMNS))
def test_bound_stats_selected_row_only_and_legacy_curve(fmt):
    table = _result_table(fmt)
    # Unselected missing/duplicate IDs and invalid statistics are not relevant.
    table = pd.concat([pd.DataFrame([[None]*5, ['other', True, None, np.inf, -1.],
                                    ['other', None, None, None, None]],
                                   columns=table.columns), table], ignore_index=True)
    if fmt == 'clusterprofiler':
        table['term_description'] = [None, None, None, 'Selected pathway']
    table.attrs['unrelated'] = {'nested': [1]}
    before = table.copy(deep=True)
    bound = _prepare_bound(table, fmt)
    legacy = _prepare_bound(None, fmt)
    assert_frame_equal(bound, legacy)  # Data columns are unchanged.
    assert legacy.attrs == {'gene_set_id': 's', 'weight': 1., 'es': 1.,
                            'backend': 'gseapy.gse.prerank_rs', 'nperm': 0}
    assert bound.attrs['nes'] == 1.5
    assert bound.attrs['p_value'] == 0.02
    assert bound.attrs['fdr'] == 0.04
    assert ('description' in bound.attrs) == (fmt == 'clusterprofiler')
    assert 'unrelated' not in bound.attrs
    assert_frame_equal(table, before)
    assert table.attrs == before.attrs
    bound.attrs['statistics_source']['es_check']['rtol'] = 0
    assert_frame_equal(table, before)


@pytest.mark.parametrize('fmt', list(_RESULT_COLUMNS))
@pytest.mark.parametrize('position', [1, 2, 3, 4])
@pytest.mark.parametrize('value', [None, pd.NA, np.nan, np.inf, -np.inf,
                                  True, np.bool_(False), '0.1', 1+0j])
def test_bound_invalid_selected_statistics(fmt, position, value):
    table = _result_table(fmt).astype(object)
    table.iat[0, position] = value
    with pytest.raises(ValueError, match='finite real statistic'):
        _prepare_bound(table, fmt)


@pytest.mark.parametrize('fmt', list(_RESULT_COLUMNS))
@pytest.mark.parametrize('position', [3, 4])
@pytest.mark.parametrize('value', [-0.001, 1.001])
def test_bound_probability_range(fmt, position, value):
    table = _result_table(fmt)
    table.iat[0, position] = value
    with pytest.raises(ValueError, match='between 0 and 1'):
        _prepare_bound(table, fmt)


@needs_gseapy
@pytest.mark.parametrize('fmt', list(_RESULT_COLUMNS))
def test_bound_schema_exact_selection_and_es_check(fmt):
    table = _result_table(fmt)
    for column in table.columns:
        with pytest.raises(ValueError, match='missing required columns'):
            _prepare_bound(table.drop(columns=column), fmt)
    with pytest.raises(ValueError, match='unique columns'):
        _prepare_bound(pd.concat([table, table.iloc[:, :1]], axis=1), fmt)
    for bad in [table.iloc[:0], pd.concat([table, table]),
                table.assign(**{table.columns[0]: ['S']}),
                table.assign(**{table.columns[0]: [None]})]:
        with pytest.raises(ValueError, match='exactly one row'):
            _prepare_bound(bad, fmt)
    with pytest.raises(ValueError, match='ES does not match'):
        _prepare_bound(table.assign(**{table.columns[1]: [-1.]}), fmt)
    with pytest.raises(ValueError, match='ES does not match'):
        _prepare_bound(table.assign(**{table.columns[1]: [1.00001]}), fmt)
    _prepare_bound(table.assign(**{table.columns[1]: [1. + 1e-10]}), fmt)
    for value in [0., 1.]:
        bound = _prepare_bound(table.assign(**{table.columns[3]: value,
                                               table.columns[4]: value}), fmt)
        assert bound.attrs['p_value'] == value
        assert bound.attrs['fdr'] == value
    with pytest.raises(ValueError, match='missing required columns'):
        _prepare_bound(table, 'clusterprofiler' if fmt == 'gseapy' else 'gseapy')


@pytest.mark.parametrize('fmt', [None, 'auto', 'GSEApy', [], True])
def test_result_format_always_validated(fmt):
    with pytest.raises(ValueError, match='result_format'):
        _prepare_bound(None, fmt)


@pytest.mark.parametrize('table', [{}, [], 'result', 1])
def test_result_must_be_dataframe(table):
    with pytest.raises(ValueError, match='DataFrame'):
        _prepare_bound(table)


@pytest.mark.parametrize('description', [None, pd.NA, '', ' ', True, 123])
def test_bound_description_validation(description):
    with pytest.raises(ValueError, match='term_description'):
        _prepare_bound(_result_table('clusterprofiler').assign(term_description=description),
                       'clusterprofiler')


@needs_gseapy
def test_es_detects_obvious_different_ranking_sets_weight():
    ranking = pd.Series([4., 2., 1., -2.], index=list('abcd'))
    sets = {'s': ['a', 'c']}
    original = prepare(ranking, gene_sets=sets, gene_set_id='s')
    table = _result_table('gseapy').assign(ES=original.attrs['es'])
    for ranks, pathways, weight in [(ranking.iloc[::-1].set_axis(ranking.index), sets, 1.),
                                     (ranking, {'s': ['b', 'd']}, 1.),
                                     (ranking, sets, 0.)]:
        with pytest.raises(ValueError, match='ES does not match'):
            prepare(ranks, gene_sets=pathways, gene_set_id='s', weight=weight,
                    gsea_result=table)


@needs_gseapy
def test_clusterprofiler_dotted_p_adjust_rejected_with_hint():
    table = _result_table('clusterprofiler').rename(columns={'adjusted_p_value': 'p.adjust'})
    with pytest.raises(ValueError, match="'p.adjust' was renamed to 'adjusted_p_value'"):
        _prepare_bound(table, 'clusterprofiler')


@needs_gseapy
def test_clusterprofiler_vendor_id_rejected_with_hint():
    table = _result_table('clusterprofiler').rename(columns={'term_id': 'ID'})
    with pytest.raises(ValueError, match="'ID' was renamed to 'term_id'"):
        _prepare_bound(table, 'clusterprofiler')


@needs_gseapy
def test_retired_curve_attr_keys_are_not_aliases():
    for old, new in (('pvalue', 'p_value'), ('p_adjust', 'adjusted_p_value')):
        curve = _synthetic_curve()
        curve.attrs.update(nes=1., fdr=0.02, **{old: 0.01})
        with pytest.raises(ValueError, match=f"'{old}' was renamed to '{new}'"):
            plot(curve, gene_set_id='s', show_pvalue=(old == 'pvalue'))
