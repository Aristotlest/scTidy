"""Session configuration shared by the scTidy test suite.

R oracles
---------
Many tests compare against R through an external ``Rscript`` (pinned conda
environments on the development machine).  Those executables and R packages
are not part of the repository.  Every subprocess launch whose executable is
``Rscript``/``R`` is therefore guarded: the calling test is *skipped* (not
failed) when

* ``SCTIDY_SKIP_R_ORACLES=1`` is set (as in CI), or
* the requested executable does not exist / is not on ``PATH``.

Negative tests that deliberately pass a bogus Rscript path opt out with the
``no_r_guard`` marker.

Tests in modules that use R -- the text contains ``Rscript``, ``RSCRIPT``
(e.g. ``_paths.RSCRIPT``) or ``r_script(``, or the module imports the shared
harness ``_oracle`` -- also receive the ``r_oracle`` marker so that
``-m "not r_oracle"`` deselects them explicitly.

Online tests
------------
Tests marked ``network`` download from external services (live KEGG REST, and for
the KEGG R oracle also the clusterProfiler YuLab server). They are skipped unless
``SCTIDY_RUN_NETWORK_TESTS=1`` is set.

Annotation databases
--------------------
The org/GO sqlite files are not shipped (see ``sctidy.core.gene_annotation_db``).  A test
that fails only because the lookup raised its "scTidy annotation database ... was
not found" ``FileNotFoundError`` is reported as *skipped*.
"""
import os
from pathlib import Path
import re
import shutil
import subprocess

import pytest

_R_EXECUTABLES = {'Rscript', 'R'}
_TESTS = Path(__file__).resolve().parent


def network_tests_enabled():
    return os.environ.get('SCTIDY_RUN_NETWORK_TESTS', '').strip().lower() in {'1', 'true', 'yes'}


def r_oracles_disabled():
    return os.environ.get('SCTIDY_SKIP_R_ORACLES', '').strip().lower() in {'1', 'true', 'yes'}


def _argv0(args, shell):
    if isinstance(args, (str, bytes, os.PathLike)):
        text = os.fsdecode(args)
        return text.split()[0] if shell and text.split() else text
    try:
        return os.fsdecode(args[0]) if len(args) else None
    except TypeError:
        return None


def _r_unavailable(executable):
    if r_oracles_disabled():
        return 'SCTIDY_SKIP_R_ORACLES=1'
    if os.sep in executable:
        if not (os.path.isfile(executable) and os.access(executable, os.X_OK)):
            return f'{executable} not found'
    elif shutil.which(executable) is None:
        return f'{executable} not on PATH'
    return None


_original_popen_init = subprocess.Popen.__init__
# Disabled for tests marked ``no_r_guard`` (negative tests that pass a bogus Rscript path).
_GUARD = {'enabled': True}


def _guarded_popen_init(self, args, *pargs, **kwargs):
    executable = kwargs.get('executable') or _argv0(args, kwargs.get('shell', False))
    if (_GUARD['enabled'] and executable is not None
            and Path(os.fsdecode(executable)).name in _R_EXECUTABLES):
        reason = _r_unavailable(os.fsdecode(executable))
        if reason is not None:
            raise pytest.skip.Exception(f'R oracle unavailable: {reason}', allow_module_level=True)
    _original_popen_init(self, args, *pargs, **kwargs)


@pytest.fixture(autouse=True)
def _fastq_host_memory_floor(monkeypatch):
    """Plan FASTQ tests as on a >= 64 GiB host, whatever the runner's RAM.

    FASTQ planning refuses hosts below 28 GiB (``sctidy.fastq.resources``); CI
    runners have ~16 GiB. The real reader still runs (so its error paths stay
    tested) and only its result is raised to the 64 GB tier, which is what the
    development machine reports. Tests that inject their own reader override this.
    """
    from sctidy.fastq import resources as fr
    reader = fr._physical_memory_gb
    monkeypatch.setattr(fr, '_physical_memory_gb', lambda: max(reader(), 64.0))


_READS_SC_OBJECT = {}


@pytest.fixture(autouse=True)
def _rds_cache_in_scratch_dir(request, monkeypatch, tmp_path_factory):
    """Run tests of modules that call ``read_sc_object`` in a fresh working directory.

    ``read_sc_object`` caches an ``.rds`` as ``<cwd>/<stem>.h5ad``; without this the cache
    would land in the directory pytest was started from and carry over between tests.
    """
    path = Path(str(request.node.fspath))
    if path not in _READS_SC_OBJECT:
        try:
            _READS_SC_OBJECT[path] = 'read_sc_object' in path.read_text(encoding='utf-8')
        except OSError:
            _READS_SC_OBJECT[path] = False
    if _READS_SC_OBJECT[path]:
        monkeypatch.chdir(tmp_path_factory.mktemp('cwd'))


# Modules that define warning categories raised in the tests. pytest-xdist's controller
# rebuilds each worker warning in execnet receiver threads and imports the category's
# module there; workers reporting at the same time then import e.g. pandas concurrently,
# and Python's import deadlock avoidance can hand one thread a partially initialised
# module (CI run 48934726296: INTERNALERROR "partially initialized module 'pandas'").
_WARNING_MODULES = ('numpy', 'pandas', 'scipy.sparse', 'anndata', 'sklearn.exceptions',
                    'pyparsing', 'plotnine.exceptions', 'sctidy.core.column_names')


def pytest_configure(config):
    subprocess.Popen.__init__ = _guarded_popen_init
    if getattr(config.option, 'numprocesses', None) and not hasattr(config, 'workerinput'):
        import importlib
        for name in _WARNING_MODULES:      # import once in the main thread of the controller
            try:
                importlib.import_module(name)
            except ImportError:
                pass


def pytest_unconfigure(config):
    subprocess.Popen.__init__ = _original_popen_init


@pytest.hookimpl(wrapper=True)
def pytest_runtest_protocol(item, nextitem):
    _GUARD['enabled'] = item.get_closest_marker('no_r_guard') is None
    try:
        return (yield)
    finally:
        _GUARD['enabled'] = True


def _missing_annotation_database(exc):
    """Return the lookup error if ``exc`` (or its cause chain) is a missing annotation database."""
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if isinstance(exc, FileNotFoundError) and str(exc).startswith('scTidy annotation database'):
            return exc
        exc = exc.__cause__ or exc.__context__
    return None


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item, call):
    # Report a test that failed only because an annotation sqlite is absent as skipped.
    # Works for plain tests, fixtures and unittest.TestCase (whose errors are collected
    # by pytest's unittest plugin and only surface here).
    report = yield
    if report.failed and call.excinfo is not None:
        missing = _missing_annotation_database(call.excinfo.value)
        if missing is not None:
            path, lineno, _ = item.reportinfo()
            report.outcome = 'skipped'
            report.longrepr = (str(path), (lineno or 0) + 1,
                               'Skipped: annotation database unavailable: '
                               + str(missing).split(' was not found')[0])
    return report


_R_MODULE_CACHE = {}
# R use: an Rscript launch or path (incl. _paths.RSCRIPT), an original R script
# (_paths.r_script(...)), or the shared R-oracle harness tests/_oracle.py.
_R_USE = re.compile(r'Rscript|RSCRIPT|r_script\(|^\s*(?:from\s+tests\s+import\s+_oracle\b|from\s+tests\._oracle\s+import\b)',
                    re.MULTILINE)


def _module_calls_r(path):
    path = Path(path)
    if path not in _R_MODULE_CACHE:
        try:
            _R_MODULE_CACHE[path] = _R_USE.search(path.read_text(encoding='utf-8')) is not None
        except OSError:
            _R_MODULE_CACHE[path] = False
    return _R_MODULE_CACHE[path]


def pytest_collection_modifyitems(config, items):
    from tests.ci_selection import CI_TEST_FILES
    ci_files = set(CI_TEST_FILES)
    offline = pytest.mark.skip(reason='online test: set SCTIDY_RUN_NETWORK_TESTS=1 to run')
    run_network = network_tests_enabled()
    for item in items:
        if not run_network and item.get_closest_marker('network') is not None:
            item.add_marker(offline)
        path = Path(str(item.fspath))
        if _module_calls_r(path):
            item.add_marker(pytest.mark.r_oracle)
        try:
            relative = path.resolve().relative_to(_TESTS.parent).as_posix()
        except ValueError:
            continue
        if relative in ci_files:
            item.add_marker(pytest.mark.ci)
