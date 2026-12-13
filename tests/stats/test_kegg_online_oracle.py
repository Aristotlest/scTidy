"""Opt-in online KEGG oracle: live R clusterProfiler 4.22.0 against live scTidy.

Runs only with ``SCTIDY_RUN_NETWORK_TESTS=1`` (marker ``network``) and the R 4.6.2
reference Rscript plus the original R scripts (``SCTIDY_R_SCRIPTS_DIR``). R
(``benchmarks/ora/run_oracle.R`` and ``benchmarks/regulon_ora/exporter.R`` in ``kegg``
mode) and Python each download KEGG membership/names from rest.kegg.jp in the same
module run; R's category table is clusterProfiler's ``kegg_category_data()`` download
from the YuLab server, Python's is KEGG BRITE br08901. Outputs go to pytest's temporary
directory; no KEGG data are committed. A KEGG release between the two downloads can
make the comparison fail.
"""
import os
from pathlib import Path
import subprocess

import pandas as pd
import pytest

from tests import _paths
from tests.stats.test_overrepresentation_oracle import compare_to_r as compare_ora, run_case
from tests.regulon.test_regulon_clusterprofiler_oracle import (CASES as REGULON_CASES, _regulons, check_categories,
                                                 compare_to_r as compare_regulon)

pytestmark = pytest.mark.network
ROOT = Path(__file__).resolve().parents[2]
ORA_CASES = [('hsa', 'all'), ('hsa', 'significant'), ('mmu', 'all'), ('mmu', 'significant'),
             ('hsa', 'universe')]


def _run_r(script, source, out):
    if not source.is_file():
        pytest.skip(f'original R script not available: {source}')
    env = _paths.r_env(dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1'))
    proc = subprocess.run([_paths.RSCRIPT, '--vanilla', str(script), str(out), str(source), 'kegg'],
                          cwd=ROOT, env=env, capture_output=True, text=True, timeout=3600)
    assert proc.returncode == 0, proc.stderr[-3000:]
    # Python downloads afresh right after R, in the same window.
    from sctidy.stats import _ora_data
    _ora_data._kegg_data.cache_clear()
    _ora_data._kegg_categories.cache_clear()
    return out


@pytest.fixture(scope='module')
def ora_r(tmp_path_factory):
    return _run_r(ROOT / 'benchmarks' / 'ora' / 'run_oracle.R',
                  _paths.r_script('run_overrepresentation_analysis.R'), tmp_path_factory.mktemp('ora_kegg'))


@pytest.fixture(scope='module')
def regulon_r(tmp_path_factory):
    out = _run_r(ROOT / 'benchmarks' / 'regulon_ora' / 'exporter.R',
                 _paths.r_script('annotate_pyscenic_regulons.R'), tmp_path_factory.mktemp('regulon_kegg'))
    # the R helper's tryCatch turns a failed download into "no result": require KEGG rows
    assert len(pd.read_csv(out / 'mouse_full.tsv', sep='\t')) > 0
    return out


def r_category_ids(out):
    return set(pd.read_csv(out / 'kegg_category.tsv', sep='\t', dtype=str, keep_default_na=False)['id'])


@pytest.mark.parametrize('organism,mode', ORA_CASES)
def test_ora_kegg_matches_live_r(ora_r, organism, mode):
    expected = pd.read_csv(ora_r / f'{organism}_kegg_{mode}.tsv.gz', sep='\t',
                           float_precision='round_trip').rename(columns={'pvalue': 'p_value', 'p.adjust': 'adjusted_p_value', 'qvalue': 'q_value'})
    assert len(expected) > 0
    result = run_case(organism, 'kegg', mode)
    compare_ora(result, expected)
    pairs = lambda frame: list(zip(frame['category'].fillna('NA'), frame['subcategory'].fillna('NA')))
    check_categories(result['ID'], pairs(result), pairs(expected), r_category_ids(ora_r))


@pytest.mark.parametrize('case', list(REGULON_CASES))
def test_regulon_kegg_matches_live_r(regulon_r, case):
    source, kwargs = REGULON_CASES[case]
    kwargs = dict(kwargs, enrichment_type=['KEGG'])
    compare_regulon(regulon_r, case, _regulons(f'{source}_regulons.tsv'),
                    kwargs, category_ids=r_category_ids(regulon_r), check_warnings=False,
                    full_results_kwargs=dict(kwargs, apply_cutoffs=False))
