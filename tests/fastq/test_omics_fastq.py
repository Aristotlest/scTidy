"""Unified upstream contracts; synthetic subprocesses, never vendor alignment."""
import copy
from pathlib import Path
import sys

import pandas as pd
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sctidy.fastq.omics_workflow import run_omics_workflow, run_omics_workflow_batch
from sctidy.core.tidy_object import sctidy_object
from tests.fastq.test_spatial_fastq import inputs, executable, saw_inputs, synthetic_saw, PYTHON
from tests.io.test_spatial_io import fixture_10x, snapshot


KEYS = {'platform', 'status', 'workflow', 'outputs', 'logs', 'validation',
        'reader_options', 'result'}


def prepare(root, platform):
    if platform == 'stereoseq':
        return saw_inputs(root)
    kw = inputs(root)
    if platform == '10x_chromium':
        for name in ('slide', 'area', 'image'):
            kw.pop(name)
    elif platform == 'visium_hd':
        probe = root / 'probe.csv'
        probe.touch()
        kw.update(probe_set=probe, cytaimage=kw['image'], bin_size=8)
    return kw


@pytest.mark.parametrize('platform', ['10x_chromium', 'visium', 'visium_hd', 'stereoseq'])
def test_dry_run_real_planners_no_writes(tmp_path, platform):
    kw = prepare(tmp_path, platform)
    before = snapshot(tmp_path)
    original = copy.deepcopy(kw)
    output = run_omics_workflow(platform=platform, return_result=True, **kw)
    assert set(output) == KEYS
    assert output['platform'] == platform
    assert output['status'] == 'planned'
    assert output['result'] is None and output['logs'] == [] and output['validation'] == {}
    assert len(output['workflow']['steps']) == 1
    stage = output['workflow']['steps'][0]['stage']
    assert stage == ('cellranger_count' if platform == '10x_chromium' else
                     'spaceranger_count' if platform.startswith('visium') else 'saw_count')
    assert not kw['output_dir'].exists()
    assert snapshot(tmp_path) == before and kw == original


def synthetic_cellranger(root, source, mode='success'):
    tool = root / 'synthetic-cellranger'
    tool.write_text(f'''#!{PYTHON} -B
# SYNTHETIC COUNT EXECUTABLE, NOT ALIGNMENT OR CELL RANGER.
import pathlib, shutil, sys
print('SYNTHETIC CELLRANGER')
if {mode!r} == 'fail': sys.exit(7)
args=sys.argv[1:]
assert args[0] == 'count'
sample=args[args.index('--id')+1]
out=pathlib.Path(sample)/'outs'
shutil.copytree({str(source)!r},out)
(out/'possorted_genome_bam.bam').write_bytes(b'SYNTHETIC BAM')
''')
    tool.chmod(0o755)
    return tool


@pytest.mark.parametrize('platform', ['10x_chromium', 'visium', 'visium_hd', 'stereoseq'])
@pytest.mark.parametrize('return_result', [False, True])
def test_synthetic_subprocess_and_real_import(tmp_path, monkeypatch, platform, return_result):
    total = 6
    if platform == 'stereoseq':
        # Synthetic `saw` stand-in writing SAW 8.3-shaped GEF outputs.
        kw = synthetic_saw(tmp_path)
        kw['bin_size'] = 2
        opts = None
        total = 11
    else:
        kw = prepare(tmp_path, platform)
        source = tmp_path / 'native-fixture'
        matrix = source / 'binned_outputs' / 'square_008um' if platform == 'visium_hd' else source
        fixture_10x(matrix)
        if platform == '10x_chromium':
            kw['cellranger'] = str(synthetic_cellranger(tmp_path, source))
            opts = None
        else:
            kw['spaceranger'] = str(executable(tmp_path, source))
            opts = {'positions_file': 'spatial/tissue_positions.csv', 'load_images': False}
    before_options = copy.deepcopy(opts)
    output = run_omics_workflow(platform=platform, run=True, return_result=return_result,
                                reader_options=opts, **kw)
    assert set(output) == KEYS and output['status'] == 'validated'
    assert output['validation']['n_obs'] > 0 and output['validation']['n_vars'] > 0
    assert output['logs'] and all(Path(p).is_file() for p in output['logs'])
    assert all('SYNTHETIC' in Path(p).read_text() for p in output['logs'])
    assert output['outputs']['output_dir'] == str(kw['output_dir'].resolve())
    assert 'result' not in output['workflow'] and opts == before_options
    if return_result:
        obj = output['result']
        assert isinstance(obj, sctidy_object)
        assert obj.adata.layers['counts'].sum() == total
        observed = obj.adata.X.data if hasattr(obj.adata.X, 'data') else obj.adata.X
        if len(observed):
            observed[0] = 100
        else:
            obj.adata.X[0, 0] = 100
        assert obj.adata.layers['counts'].sum() == total
        if platform != '10x_chromium':
            assert obj.adata.obs['platform'].eq(platform).all()
            assert 'spatial' in obj.adata.obsm
    else:
        assert output['result'] is None
    assert not list(tmp_path.rglob('*.h5ad'))


@pytest.mark.parametrize('platform', ['auto', 'spatial', 'unknown', ''])
def test_no_fastq_platform_guess(tmp_path, platform):
    with pytest.raises(ValueError, match='explicitly'):
        run_omics_workflow(platform=platform, sample_id='s', output_dir=tmp_path / 'out', run=True)
    assert not (tmp_path / 'out').exists()


def test_former_single_cell_name_points_to_10x_chromium(tmp_path):
    with pytest.raises(ValueError, match="use platform='10x_chromium'"):
        run_omics_workflow(platform='single_cell', sample_id='s', output_dir=tmp_path / 'out')
    with pytest.raises(ValueError, match="use platform='10x_chromium'"):
        run_omics_workflow_batch(['s'], platform='single_cell', output_dir=tmp_path / 'out')
    assert not (tmp_path / 'out').exists()


@pytest.mark.parametrize('option', [{'run': 1}, {'return_result': 'yes'},
                                  {'reader_options': []}, {'reader_options': {'bad': 1}},
                                  {'reader_options': {'load_images': 1}}])
def test_invalid_controls_no_writes(tmp_path, option):
    before = snapshot(tmp_path)
    with pytest.raises((ValueError, TypeError)):
        run_omics_workflow(platform='visium', sample_id='s', output_dir=tmp_path / 'out', **option)
    assert snapshot(tmp_path) == before


@pytest.mark.parametrize('platform', ['10x_chromium', 'visium', 'visium_hd', 'stereoseq'])
def test_unknown_platform_parameters_fail_before_execution(tmp_path, platform):
    kw = prepare(tmp_path, platform)
    before = snapshot(tmp_path)
    with pytest.raises(TypeError):
        run_omics_workflow(platform=platform, run=True, imaginary_parameter='bad', **kw)
    assert snapshot(tmp_path) == before


def test_stereo_outputs_are_validated_gef_and_gem(tmp_path):
    kw = synthetic_saw(tmp_path)
    output = run_omics_workflow(platform='stereoseq', run=True, return_result=True, create_gem=True, **kw)
    assert output['status'] == 'validated' and output['validation']['total_counts'] == 11
    outs = output['outputs']
    assert outs['native_gef'].endswith('SYNTH_A1.tissue.gef') and outs['gem_path'].endswith('SYNTH_A1.tissue.gem.gz')
    assert outs['bam_dir'].endswith('annotated_bam') and Path(outs['run_dir']).is_dir()
    assert output['logs'] == [str(kw['output_dir'].resolve() / 'logs' / 's_saw_count.log')]
    assert output['result'].adata.n_obs == output['validation']['n_obs']


@pytest.mark.parametrize('platform', ['10x_chromium', 'visium', 'visium_hd', 'stereoseq'])
def test_missing_tools_never_report_success(tmp_path, platform):
    kw = prepare(tmp_path, platform)
    if platform == '10x_chromium':
        kw['cellranger'] = str(tmp_path / 'missing')
    elif platform.startswith('visium'):
        kw['spaceranger'] = str(tmp_path / 'missing')
    # Stereo: saw_inputs names an executable that is not on PATH.
    with pytest.raises((FileNotFoundError, ValueError)):
        run_omics_workflow(platform=platform, run=True, **kw)
    assert not kw['output_dir'].exists()


@pytest.mark.parametrize('platform', ['10x_chromium', 'visium', 'stereoseq'])
def test_failed_subprocess_retains_logs(tmp_path, monkeypatch, platform):
    if platform == 'stereoseq':
        kw = synthetic_saw(tmp_path, mode='fail')
    else:
        kw = prepare(tmp_path, platform)
        source = fixture_10x(tmp_path / 'source')
        if platform == '10x_chromium':
            kw['cellranger'] = str(synthetic_cellranger(tmp_path, source, mode='fail'))
        else:
            kw['spaceranger'] = str(executable(tmp_path, source, mode='fail'))
    with pytest.raises(RuntimeError):
        run_omics_workflow(platform=platform, run=True, **kw)
    logs = list(kw['output_dir'].rglob('*.log'))
    assert logs and any('SYNTHETIC' in p.read_text() for p in logs)


def test_zero_exit_invalid_counts_not_success(tmp_path):
    kw = prepare(tmp_path, '10x_chromium')
    source = fixture_10x(tmp_path / 'source')
    matrix = source / 'filtered_feature_bc_matrix' / 'matrix.mtx'
    matrix.write_text(matrix.read_text().replace('1 1 1', '1 1 -1'))
    # Corruption must actually change a fixture value.
    assert '-1' in matrix.read_text()
    kw['cellranger'] = str(synthetic_cellranger(tmp_path, source))
    with pytest.raises(RuntimeError, match='output validation failed'):
        run_omics_workflow(platform='10x_chromium', run=True, **kw)
    assert (kw['output_dir'] / 'logs' / 's_cellranger_count.log').is_file()


def batch_inputs(root, extra=('t',)):
    kw = prepare(root, '10x_chromium')
    kw.pop('sample_id')
    for sid in extra:
        for lane in (1, 2):
            for r in (1, 2):
                (kw['fastq_dir'] / f'{sid}_S2_L{lane:03d}_R{r}_001.fastq.gz').touch()
    return kw


def test_batch_plan_matches_single_calls_without_writes(tmp_path):
    kw = batch_inputs(tmp_path)
    before = snapshot(tmp_path)
    out = run_omics_workflow_batch(['s', 't'], platform='10x_chromium', **kw)
    assert set(out) == {'platform', 'status', 'samples', 'failed', 'sample_paths'}
    assert (out['platform'], out['status'], out['failed']) == ('10x_chromium', 'planned', {})
    assert list(out['samples']) == ['s', 't']
    for sid, plan in out['samples'].items():
        assert plan == run_omics_workflow(platform='10x_chromium', sample_id=sid, **kw)
        assert plan['status'] == 'planned' and plan['result'] is None
    assert snapshot(tmp_path) == before and not kw['output_dir'].exists()
    frame = pd.DataFrame({'sample_id': ['s', 't'], 'chemistry': ['SC3Pv3', None]})
    by_frame = run_omics_workflow_batch(frame, platform='10x_chromium', **kw)
    by_dict = run_omics_workflow_batch({'s': {'chemistry': 'SC3Pv3'}, 't': None}, platform='10x_chromium', **kw)
    assert by_frame == by_dict
    chem = {sid: r['workflow']['chemistry'] for sid, r in by_frame['samples'].items()}
    assert chem == {'s': 'SC3Pv3', 't': 'auto'}


def test_batch_runs_samples_sequentially(tmp_path):
    kw = batch_inputs(tmp_path)
    source = fixture_10x(tmp_path / 'source')
    kw['cellranger'] = str(synthetic_cellranger(tmp_path, source))
    out = run_omics_workflow_batch(('s', 't'), platform='10x_chromium', run=True, return_result=True, **kw)
    assert out['status'] == 'completed' and out['failed'] == {}
    for sid in ('s', 't'):
        one = out['samples'][sid]
        assert one['status'] == 'validated' and isinstance(one['result'], sctidy_object)
        assert one['result'].adata.layers['counts'].sum() == 6
        assert Path(one['outputs']['run_dir']).name == sid
    assert not list(tmp_path.rglob('*.h5ad'))


def test_batch_planning_failure_runs_nothing(tmp_path):
    kw = batch_inputs(tmp_path)
    source = fixture_10x(tmp_path / 'source')
    kw['cellranger'] = str(synthetic_cellranger(tmp_path, source))
    with pytest.raises(ValueError, match=r'planning failed; no sample was run:\n  absent:'):
        run_omics_workflow_batch(['s', 'absent'], platform='10x_chromium', run=True, **kw)
    assert not kw['output_dir'].exists()


def test_batch_on_error(tmp_path):
    kw = batch_inputs(tmp_path)
    source = fixture_10x(tmp_path / 'source')
    (tmp_path / 'ok').mkdir()
    (tmp_path / 'bad').mkdir()
    samples = {'s': {'cellranger': str(synthetic_cellranger(tmp_path / 'ok', source))},
               't': {'cellranger': str(synthetic_cellranger(tmp_path / 'bad', source, mode='fail'))}}
    with pytest.warns(UserWarning, match="sample 't' failed and was skipped"):
        out = run_omics_workflow_batch(samples, platform='10x_chromium', run=True, on_error='continue', **kw)
    assert out['status'] == 'partial' and list(out['samples']) == ['s']
    assert list(out['failed']) == ['t'] and out['failed']['t'].startswith('RuntimeError')
    assert out['samples']['s']['result'] is None
    kw['output_dir'] = tmp_path / 'second'
    with pytest.raises(RuntimeError, match=r"sample 't' failed after 1 completed sample\(s\) \['s'\]"):
        run_omics_workflow_batch(samples, platform='10x_chromium', run=True, **kw)


def test_batch_rejects_bad_inputs(tmp_path):
    kw = batch_inputs(tmp_path)
    cases = [
        ([], {}, ValueError, 'empty'),
        (['s', 's'], {}, ValueError, 'duplicated'),
        (['s', 1], {}, ValueError, 'nonempty str'),
        ('s', {}, TypeError, 'samples must be'),
        ({'s': ['x']}, {}, TypeError, 'per-sample'),
        ({'s': {'output_dir': 'x'}}, {}, ValueError, 'cannot set'),
        ({'s': {'chemistry': 'SC3Pv3'}}, {'chemistry': 'SC3Pv2'}, ValueError, 'both per sample'),
        (pd.DataFrame({'id': ['s']}), {}, ValueError, "'sample_id' column"),
        (['s'], {'on_error': 'skip'}, ValueError, 'on_error'),
        (['s'], {'run': 1}, ValueError, 'bool'),
        (['s'], {'platform': 'auto'}, ValueError, 'explicitly'),
    ]
    for samples, extra, error, match in cases:
        options = {'platform': '10x_chromium', **kw, **extra}
        with pytest.raises(error, match=match):
            run_omics_workflow_batch(samples, **options)
    assert not kw['output_dir'].exists()


# ------------------------------------------- find_fastq_paths -> batch -> load_samples
def touch_pair(folder, sample, lanes=(1,), s=1):
    folder.mkdir(parents=True, exist_ok=True)
    for lane in lanes:
        for r in (1, 2):
            (folder / f'{sample}_S{s}_L{lane:03d}_R{r}_001.fastq.gz').touch()
        (folder / f'{sample}_S{s}_L{lane:03d}_I1_001.fastq.gz').touch()


def test_find_fastq_paths_layouts(tmp_path):
    from sctidy.fastq.omics_workflow import find_fastq_paths
    from sctidy.core.tidy_dict import sctidy_dict
    flat = tmp_path / 'flat'
    touch_pair(flat, 'donorB', lanes=(1, 2))
    touch_pair(flat, 'donorA', s=2)
    (flat / 'notes.txt').touch()
    before = snapshot(flat)
    found = find_fastq_paths(flat, platform='10x_chromium')
    assert snapshot(flat) == before                   # file names only, nothing written
    assert type(found) is sctidy_dict and list(found) == ['donorA', 'donorB']
    assert set(found.values()) == {str(flat.resolve())}
    nested = tmp_path / 'nested'
    touch_pair(nested / 'run1', 'donorA')
    touch_pair(nested / 'run2', 'donorB')
    found = find_fastq_paths(nested, platform='visium')
    assert found == {'donorA': str((nested / 'run1').resolve()), 'donorB': str((nested / 'run2').resolve())}
    assert list(find_fastq_paths(nested, platform='10x_chromium', pattern='B$')) == ['donorB']


def test_find_fastq_paths_rejects(tmp_path):
    from sctidy.fastq.omics_workflow import find_fastq_paths
    touch_pair(tmp_path / 'a', 'x')
    touch_pair(tmp_path / 'b', 'x')
    with pytest.raises(ValueError, match="sample 'x' has FASTQ files in two folders"):
        find_fastq_paths(tmp_path, platform='10x_chromium')
    single = tmp_path / 'single'
    single.mkdir()
    (single / 'y_S1_L001_R1_001.fastq.gz').touch()
    with pytest.raises(ValueError, match='unpaired lanes for: y'):
        find_fastq_paths(single, platform='10x_chromium')
    empty = tmp_path / 'empty'
    empty.mkdir()
    for args, error, match in [((empty,), ValueError, 'no Illumina-named FASTQ'),
                               ((tmp_path / 'absent',), ValueError, 'existing directory')]:
        with pytest.raises(error, match=match):
            find_fastq_paths(*args, platform='10x_chromium')
    with pytest.raises(ValueError, match='SAW takes explicit'):
        find_fastq_paths(empty, platform='stereoseq')
    with pytest.raises(ValueError, match='explicitly'):
        find_fastq_paths(empty, platform='auto')


def test_fastq_dict_batch_then_load_samples_chain(tmp_path):
    from sctidy.fastq.omics_workflow import find_fastq_paths
    from sctidy.io.object_io import load_samples
    from sctidy.core.tidy_dict import sctidy_dict
    kw = batch_inputs(tmp_path)
    fastq_dir = kw.pop('fastq_dir')
    fastqs = find_fastq_paths(fastq_dir, platform='10x_chromium')
    assert list(fastqs) == ['s', 't']
    # the dict input plans exactly as the list input with a shared fastq_dir
    planned = run_omics_workflow_batch(fastqs, platform='10x_chromium', **kw)
    assert planned == dict(run_omics_workflow_batch(['s', 't'], platform='10x_chromium',
                                                    fastq_dir=fastq_dir, **kw))
    assert planned['sample_paths'] is None
    with pytest.raises(ValueError, match='both per sample'):
        run_omics_workflow_batch(fastqs, platform='10x_chromium', fastq_dir=fastq_dir, **kw)
    source = fixture_10x(tmp_path / 'source')
    kw['cellranger'] = str(synthetic_cellranger(tmp_path, source))
    runs = run_omics_workflow_batch(fastqs, platform='10x_chromium', run=True, **kw)
    paths = runs['sample_paths']
    assert type(paths) is sctidy_dict and list(paths) == ['s', 't']
    assert all(Path(p) == kw['output_dir'].resolve() / sid for sid, p in paths.items())
    samples = load_samples(paths, platform='10x_chromium', min_cells=0, min_features=0, species='human')
    assert type(samples) is sctidy_dict and list(samples) == ['s', 't']
    for one in samples.values():
        assert one.adata.layers['counts'].sum() == 6
    assert not list(tmp_path.rglob('*.h5ad'))
