"""Behavior checks against hand calculations (clusterProfiler 4.22 / enrichit 0.2.7 semantics)."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sctidy.stats.overrepresentation import run_overrepresentation_analysis


def markers(genes=("TP53", "EGFR")):
    return pd.DataFrame({'cluster': ['A'] * len(genes), 'gene_id': genes,
                         'adjusted_p_value': [0.001] * len(genes), 'avg_log2_fc': [1.] * len(genes)})


@pytest.fixture
def kegg(monkeypatch):
    # 10 annotated genes; one two-hit term, one one-hit term, and a zero-hit term.
    links = [('hsa00001', ['7157', '1956']), ('hsa00002', ['7157', '1', '2']),
             ('hsa00003', ['3', '4', '5', '6', '7', '8'])]
    responses = {
        'link/hsa/pathway': ''.join(f'path:{term}\thsa:{g}\n' for term, genes in links for g in genes),
        'list/pathway/hsa': ''.join(f'{term}\t{term} - Homo sapiens (human)\n' for term, _ in links),
        'conv/ncbi-geneid/hsa': ''.join(f'hsa:{g}\tncbi-geneid:{g}\n' for g in ['7157','1956','1','2','3','4','5','6','7','8']),
        # synthetic BRITE br08901 excerpt; 00002 has no category (R gives NA)
        'get/br:br08901': '+C\tMap number\n!\nASynthetic A\nB  Synthetic B\nC    00001  Term one\n!\n',
    }
    from sctidy.stats import _ora_data
    _ora_data._kegg_data.cache_clear()
    _ora_data._kegg_categories.cache_clear()
    def get(url):
        return responses[url.removeprefix('https://rest.kegg.jp/')]
    monkeypatch.setattr(_ora_data, '_fetch', get)
    yield
    _ora_data._kegg_data.cache_clear()
    _ora_data._kegg_categories.cache_clear()


def test_marker_statistics_overlap_family_and_columns(kegg):
    original = markers()
    result = run_overrepresentation_analysis(original, min_gene_set_size=1,
                                             p_value_cutoff=1, q_value_cutoff=1, species='human')
    assert result.term_id.tolist() == ['hsa00001', 'hsa00002']
    np.testing.assert_allclose(result.p_value, [1/45, 24/45])
    np.testing.assert_allclose(result['adjusted_p_value'], [2/45, 24/45])
    np.testing.assert_allclose(result.q_value, np.array([2/45, 24/45]) / 1.9)
    assert result.gene_ratio.tolist() == ['2/2', '1/2']
    assert result.bg_ratio.tolist() == ['2/10', '3/10']
    assert result['overlap'].tolist() == [2, 1]
    assert result.genes.tolist() == ['7157/1956', '7157']
    assert result.gene_symbols.tolist() == ['TP53/EGFR', 'TP53']      # default scTidy column
    assert result.cluster.tolist() == ['A', 'A']
    from sctidy.stats._ora_stats import _COLUMNS, PUBLIC_COLUMNS
    public = [PUBLIC_COLUMNS.get(c, c) for c in _COLUMNS]
    public.insert(public.index('genes') + 1, 'gene_symbols')
    assert result.columns.tolist() == ['category', 'subcategory'] + public + ['cluster']
    assert result.category.tolist() == ['Synthetic A', None]
    assert result.subcategory.tolist() == ['Synthetic B', None]
    # Fisher odds ratio k(N-M-n+k)/((n-k)(M-k)); a zero cell gives Inf, as in R.
    assert result.odds_ratio.tolist() == [np.inf, 3.]
    assert result.gene_set_size.tolist() == [2, 3]
    assert result.query_size.tolist() == [2, 2] and result.background_size.tolist() == [10, 10]
    pd.testing.assert_frame_equal(original, markers())


def test_selection_is_strict_padj_absolute_fc_and_top_before_mapping(kegg):
    frame = markers(('NO_SUCH_GENE', 'TP53', 'EGFR', 'BRCA1'))
    frame.loc[1, 'avg_log2_fc'] = -1
    frame.loc[2, 'adjusted_p_value'] = .05
    frame.loc[3, 'avg_log2_fc'] = .1
    assert run_overrepresentation_analysis(frame, top_n=1, species='human').empty
    result = run_overrepresentation_analysis(frame, min_gene_set_size=1,
                                             p_value_cutoff=1, q_value_cutoff=1, species='human')
    assert set(result.genes) == {'7157'}
    assert set(result.gene_ratio) == {'1/1'}


def test_universe_intersection_and_r_denominator(kegg):
    result = run_overrepresentation_analysis(markers(), universe_genes=['TP53','A1BG'],
               min_gene_set_size=1, p_value_cutoff=1, q_value_cutoff=1, species='human')
    # A1BG=1. enrichit counts only query genes inside the restricted background
    # (EGFR is outside it), so the GeneRatio denominator is 1.
    assert set(result.gene_ratio) == {'1/1'}
    assert set(result.bg_ratio) == {'1/2', '2/2'}
    assert set(result.overlap) == {1}
    with pytest.raises(ValueError, match='mapped'):
        run_overrepresentation_analysis(markers(), universe_genes=['NOT_A_GENE'], species='human')


def test_cutoffs_and_failed_qvalue(kegg):
    result = run_overrepresentation_analysis(markers(), min_gene_set_size=1,
                                             p_value_cutoff=.05, q_value_cutoff=.03, species='human')
    assert result.term_id.tolist() == ['hsa00001']
    # A single p-value cannot be smoothed by qvalue: NA qvalue, q cutoff not applied.
    with pytest.warns(UserWarning) as caught:
        result = run_overrepresentation_analysis(markers(), min_gene_set_size=2,
                     max_gene_set_size=2, p_value_cutoff=.05, q_value_cutoff=0, species='human')
    assert [str(w.message) for w in caught] == [
        "qvalue::qvalue() could not estimate q-values; the qvalue column is NA and p.adjust "
        "is unaffected. Reason: missing values and NaN's not allowed if 'na.rm' is FALSE",
        'q_value could not be estimated for any term; q_value_cutoff = 0 was not applied. '
        'Filter on adjusted_p_value instead.']
    assert result.term_id.tolist() == ['hsa00001']
    assert result.q_value.isna().all()


def test_network_failure_is_explicit(monkeypatch):
    from sctidy.stats import _ora_data
    _ora_data._kegg_data.cache_clear()
    def fail(*args, **kwargs):
        import urllib.error
        raise urllib.error.URLError('synthetic unavailable')
    monkeypatch.setattr(_ora_data, '_fetch', fail)
    with pytest.raises(RuntimeError, match='KEGG.*rest.kegg.jp'):
        run_overrepresentation_analysis(markers(), species='human')


def test_wang_and_simplify_ties():
    from sctidy.stats._ora_go import _simplify, _semantic_values, _wang
    graph = {'child': [('parent','is_a')], 'sibling':[('parent','part_of')],
             'parent':[('root','is_a')], 'root':[('all','isa')]}
    a = _semantic_values('child', graph)
    b = _semantic_values('sibling', graph)
    assert a == pytest.approx({'child':1., 'parent':.8, 'root':.64, 'all':0.})
    assert _wang(a,b) == .558
    # GOSemSim 2.40 gotbl spells relations 'isa' / 'part of'; getSV normalizes them.
    spelled = {'child': [('parent','isa')], 'sibling':[('parent','part of')],
               'parent':[('root','isa')], 'root':[('all','isa')]}
    assert _semantic_values('child', spelled) == a
    assert _semantic_values('sibling', spelled) == b
    assert _semantic_values('child', {'child': [('parent', 'regulates')]})['parent'] == .7
    frame = pd.DataFrame({'ID':['parent','child','sibling'], 'adjusted_p_value':[.01,.01,.02]})
    # Equal adjusted p: greater ancestor count wins; removal is simultaneous.
    assert _simplify(frame, graph, .6).ID.tolist() == ['child']


@pytest.mark.parametrize('kwargs', [dict(species='rat'),dict(species='hsa'),dict(pathway_database='reactome'),
    dict(top_n=True),dict(top_n=0),dict(min_gene_set_size=0),
    dict(p_value_cutoff=-1),dict(ontology='wrong'),dict(log2_fc_cutoff=float('nan'))])
def test_validation(kwargs):
    with pytest.raises((ValueError, TypeError)):
        run_overrepresentation_analysis(markers(), **{'species': 'human', **kwargs})


@pytest.mark.network
@pytest.mark.parametrize('species,organism,genes', [('human','hsa',('TP53','EGFR','BRCA1')),
                                                    ('mouse','mmu',('Trp53','Egfr','Brca1'))])
def test_live_kegg(species, organism, genes):
    result = run_overrepresentation_analysis(markers(genes), species=species,
                  p_value_cutoff=1, q_value_cutoff=1, min_gene_set_size=1)
    assert not result.empty
    assert result.term_id.str.startswith(organism).all()
    assert result.p_value.between(0,1).all()
    assert result.category.notna().all()   # TP53/EGFR/BRCA1 pathways are all classified


def test_urllib_fetch_and_http_error_mapping(monkeypatch):
    import http.server
    import threading
    import urllib.error
    from sctidy.stats import _ora_data

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            body = b'path:a\thsa:1\n'
            self.send_response(200 if self.path == '/ok' else 404)
            self.send_header('Content-Type', 'text/plain; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = http.server.HTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f'http://127.0.0.1:{server.server_port}'
        assert _ora_data._fetch(base + '/ok') == 'path:a\thsa:1\n'
        with pytest.raises(urllib.error.HTTPError):
            _ora_data._fetch(base + '/missing')
    finally:
        server.shutdown()
        server.server_close()
    assert (_ora_data._CONNECT_TIMEOUT, _ora_data._READ_TIMEOUT) == (15, 120)

    def http_fail(url):
        raise urllib.error.HTTPError(url, 503, 'Service Unavailable', {}, None)
    monkeypatch.setattr(_ora_data, '_fetch', http_fail)
    with pytest.raises(RuntimeError, match=r'KEGG live REST request failed at https://rest.kegg.jp/x: .*503.*no offline fallback'):
        _ora_data._rest('x')
    monkeypatch.setattr(_ora_data, '_fetch', lambda url: 'malformed')
    with pytest.raises(RuntimeError, match='malformed two-column'):
        _ora_data._rest('x')


def test_br08901_categories_parse_and_fail_explicitly(monkeypatch):
    from sctidy.stats import _ora_data
    text = ('+C\tMap number\n!\nAMetabolism\nB  Global and overview maps\n'
            'C    01100  Metabolic pathways\nB  Carbohydrate metabolism\nC    00010  Glycolysis\n'
            'AOrganismal Systems\nB  Immune system\nC    04640  Hematopoietic cell lineage\n!\n')
    assert _ora_data._br08901(text) == {
        '01100': ('Metabolism', 'Global and overview maps'),
        '00010': ('Metabolism', 'Carbohydrate metabolism'),
        '04640': ('Organismal Systems', 'Immune system')}
    for bad in ('', 'AMetabolism\nC    01100  Metabolic pathways\n', 'AA\nB  B\nC    1100  x\n'):
        with pytest.raises(ValueError):
            _ora_data._br08901(bad)
    _ora_data._kegg_categories.cache_clear()
    monkeypatch.setattr(_ora_data, '_fetch', lambda url: '<html>maintenance</html>')
    with pytest.raises(RuntimeError, match=r'failed at https://rest.kegg.jp/get/br:br08901: .*no offline fallback'):
        _ora_data._kegg_categories()
    _ora_data._kegg_categories.cache_clear()


def test_kegg_key_types_match_download_kegg(monkeypatch):
    # keyType "kegg" keeps KEGG gene IDs; "ncbi-geneid" drops genes without a conversion entry
    from sctidy.stats import _ora_data
    responses = {'link/mmu/pathway': 'path:mmu00001\tmmu:1\npath:mmu00001\tmmu:2\npath:mmu09999\tmmu:1\n',
                 'list/pathway/mmu': 'path:mmu00001\tTerm one - Mus musculus (house mouse)\n',
                 'conv/ncbi-geneid/mmu': 'mmu:1\tncbi-geneid:1\n'}
    monkeypatch.setattr(_ora_data, '_fetch', lambda url: responses[url.removeprefix('https://rest.kegg.jp/')])
    _ora_data._kegg_data.cache_clear()
    try:
        assert _ora_data._kegg_data('mmu', 'kegg') == ({'mmu00001': {'1', '2'}}, {'mmu00001': 'Term one'})
        assert _ora_data._kegg_data('mmu') == ({'mmu00001': {'1'}}, {'mmu00001': 'Term one'})
        with pytest.raises(ValueError, match='key_type'):
            _ora_data._kegg_data('mmu', 'uniprot')
    finally:
        _ora_data._kegg_data.cache_clear()
