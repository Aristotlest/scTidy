"""Explicit single-sample 10x orchestration: Cell Ranger gene counts and STARsolo splice counts."""

from pathlib import Path
import re, os, subprocess, tempfile, warnings, shutil, copy
import numpy as np
import pandas as pd
from sctidy.fastq.starsolo_workflow import plan_starsolo_workflow, run_starsolo, read_starsolo_velocity
from sctidy.fastq.resources import resolve_fastq_resources, _reject_renamed_plan_fields
from sctidy.core._threads import single_threaded
from sctidy._utils.paths import SKIP_PACKAGE_FRAMES
from sctidy._utils import vendor_env as _vendor_env
from sctidy.core._boundary import sctidy_io
from sctidy.core import _registry
from sctidy.fastq.resources import _reference_bytes
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from sctidy.core.tidy_dict import sctidy_dict


_SAFE = re.compile(r'^[A-Za-z0-9_-]+$')
_FASTQ = re.compile(r'^(?P<prefix>.+)_S\d+_L\d{3}_R(?P<read>[12])_\d{3}\.fastq(?:\.gz)?$', re.I)
# Illumina index reads (I1/I2) written by bcl2fastq / cellranger mkfastq; tolerated, never paired.
_INDEX_FASTQ = re.compile(r'^.+_S\d+_L\d{3}_I[12]_\d{3}\.fastq(?:\.gz)?$', re.I)


@sctidy_io
@single_threaded
def run_omics_workflow(
    *, platform, sample_id, output_dir, run=False, return_result=False, reader_options=None, **kwargs
):
    """One FASTQ entry, one dict; delegate to existing vendor workflows.

    platform is explicitly 10x_chromium, visium, visium_hd or stereoseq; FASTQ
    filenames cannot establish the assay. Default run=False plans without writes.
    Single-cell uses Cell Ranger count only, not implicit velocity analysis;
    stereoseq uses SAW 8.3 ``saw count`` and always validates the chosen GEF.
    kwargs are the selected workflow's existing parameters. reader_options
    supports matrix_file, positions_file and load_images for Visium/HD only.
    result is None unless run=True and return_result=True, when it is always
    a sctidy_object. No H5AD is automatically saved. Native vendor outputs/logs
    are retained, including on failure; exceptions propagate, not partial success.

    Parameters
    ----------
    platform : required
        Required; one of ``'10x_chromium'`` (10x Chromium single-cell or single-nucleus Gene
        Expression), ``'visium'``, ``'visium_hd'``, ``'stereoseq'``. The assay is never inferred
        from FASTQ names; the former name ``'single_cell'`` raises with this hint.
    sample_id : required
        Sample identifier forwarded to the selected workflow.
    output_dir : required
        Output directory forwarded to the selected workflow.
    run : default False
        Bool. ``False`` returns the plan only; ``True`` launches the vendor tool. For
        ``10x_chromium``, the Cell Ranger output is read as
        ``load_samples(platform='10x_chromium')`` reads it, validating the counts.
    return_result : default False
        Bool. When ``True`` together with ``run=True``, the imported data are returned as a
        ``sctidy_object`` in ``result``.
    reader_options : default None
        Dict for Visium/Visium HD only, with keys limited to ``matrix_file``, ``positions_file``
        and ``load_images`` (bool; set to ``False`` if absent). Rejected for other platforms.
    **kwargs
        Parameters of the selected workflow (``run_cellranger_workflow``, ``run_visium_workflow``,
        ``run_visium_hd_workflow`` or ``run_stereoseq_workflow``).

    Returns
    -------
    ``dict`` with keys ``platform``, ``status`` (``'planned'``, ``'validated'`` or ``'raw_only'``),
    ``workflow`` (the plan or executed plan, without data), ``outputs`` (paths such as
    ``output_dir``, ``run_dir``, ``outs_dir``, ``matrix_path``, ``bam``, ``native_gef``), ``logs``,
    ``validation``, ``reader_options`` and ``result`` (``sctidy_object`` only when ``run=True`` and
    ``return_result=True``, else ``None``).

    Examples
    --------
    >>> from sctidy.fastq.omics_workflow import run_omics_workflow
    >>> result = run_omics_workflow(platform='10x_chromium', sample_id='PBMC1', output_dir='runs/',
    ...                             fastq_dir='fastq/', transcriptome='refdata-gex-GRCh38-2024-A')
    """
    from sctidy.io.object_io import _check_platform

    platform = _check_platform(platform)
    if type(run) is not bool or type(return_result) is not bool:
        raise ValueError('run and return_result must be bool')
    if reader_options is not None and not isinstance(reader_options, dict):
        raise TypeError('reader_options must be a dict or None')
    options = dict(reader_options or {})
    if platform not in ('visium', 'visium_hd') and options:
        raise ValueError('reader_options applies only to Visium/HD')
    if set(options) - {'matrix_file', 'positions_file', 'load_images'}:
        raise ValueError('unsupported reader_options; use matrix_file, positions_file, load_images')
    if 'load_images' in options and type(options['load_images']) is not bool:
        raise ValueError('load_images must be bool')
    args = dict(kwargs, sample_id=sample_id, output_dir=output_dir)
    if platform == '10x_chromium':
        if run:
            from sctidy._utils.checks import _require_backend

            _require_backend('scanpy', 'h5py')
        workflow = run_cellranger_workflow(**args, run=run)
    else:
        from sctidy.fastq.spatial_fastq import (
            run_visium_workflow,
            run_visium_hd_workflow,
            run_stereoseq_workflow,
        )

        if platform == 'stereoseq':
            workflow = run_stereoseq_workflow(**args, run=run, return_result=return_result)
        else:
            # Image import is opt-in, consistent with the result readers.
            options.setdefault('load_images', False)
            runner = run_visium_workflow if platform == 'visium' else run_visium_hd_workflow
            workflow = runner(**args, run=run, **options)
    native = None
    validation = dict(workflow.get('verified_output', {}))
    if run and platform == '10x_chromium':
        # Existing executor checks files; parsing additionally verifies counts. Same reader and
        # names as fastq_to_object and load_samples, so raw droplets of the run pair with it.
        try:
            native = _read_cellranger_counts(workflow['run_dir'], sample_id=sample_id)
            if not native.n_obs or not native.n_vars:
                raise ValueError('empty count axes')
        except Exception as exc:
            log = Path(workflow['output_dir']) / 'logs' / f'{sample_id}_cellranger_count.log'
            raise RuntimeError(f'Cell Ranger output validation failed; outputs retained; see {log}') from exc
        validation = {
            'n_obs': native.n_obs,
            'n_vars': native.n_vars,
            'total_counts': int(native.layers['counts'].data.sum(dtype=np.float64)),
        }
    elif run and return_result:
        if platform == 'stereoseq':
            native = workflow['result']
        else:
            from sctidy.io.spatial_io import read_visium, read_visium_hd

            reader = read_visium_hd if platform == 'visium_hd' else read_visium
            extra = {'bin_size': workflow['bin_size']} if platform == 'visium_hd' else {}
            native = reader(workflow['outs_dir'], sample_id=sample_id, **extra, **options)
    result = None
    if run and return_result:
        from sctidy.core.tidy_object import sctidy_object

        result = sctidy_object(native)
    # Keep large data only at result, not duplicated inside workflow metadata.
    workflow = {k: v for k, v in workflow.items() if k != 'result'}
    output_keys = (
        'run_dir',
        'outs_dir',
        'matrix_path',
        'matrix_dir',
        'matrix_h5',
        'bam',
        'bam_dir',
        'native_gef',
        'gem_path',
    )
    outputs = {k: workflow[k] for k in output_keys if k in workflow}
    outputs['output_dir'] = workflow['output_dir']
    logs = []
    if run:
        logs = (
            [workflow['log']]
            if 'log' in workflow
            else [str(Path(workflow['output_dir']) / 'logs' / f'{sample_id}_cellranger_count.log')]
        )
    return {
        'platform': platform,
        'status': ('planned' if not run else 'validated' if validation else 'raw_only'),
        'workflow': workflow,
        'outputs': outputs,
        'logs': logs,
        'validation': validation,
        'reader_options': options,
        'result': result,
    }


@single_threaded
def find_fastq_paths(fastq_directory, *, platform, pattern=None):
    """Collect FASTQ samples into a ``{sample_id: fastq_dir}`` dict for run_omics_workflow_batch.

    ``platform='10x_chromium'``, ``'visium'`` or ``'visium_hd'``: a sample is the prefix of
    Illumina-named reads ``<sample>_S<n>_L<nnn>_R1/R2_<nnn>.fastq[.gz]`` (the ``--sample`` that
    Cell Ranger / Space Ranger select by), found in ``fastq_directory`` itself (several samples
    in one folder) and in each of its direct subdirectories (one or more samples per folder).
    Index reads (``I1``/``I2``) are ignored. Every sample must have paired R1/R2 files and occur in
    one folder only. ``platform='stereoseq'`` raises: SAW takes explicit ``fastq_r1``/``fastq_r2``
    lists per sample. Only file names are inspected; no file is opened.

    Parameters
    ----------
    fastq_directory : required
        Existing directory holding the FASTQ files or one subdirectory per sample.
    platform : required
        Required: ``'10x_chromium'``, ``'visium'`` or ``'visium_hd'``; never inferred.
    pattern : default None
        Optional regular expression (``re.search``); only matching sample IDs are kept.

    Returns
    -------
    ``sctidy_dict`` mapping sample ID -> absolute FASTQ directory (``str``), sorted by sample ID;
    pass it to ``run_omics_workflow_batch`` as ``samples``.

    Examples
    --------
    >>> from sctidy.fastq.omics_workflow import find_fastq_paths
    >>> fastqs = find_fastq_paths('fastq', platform='10x_chromium')
    """
    from sctidy.io.object_io import _check_platform
    from sctidy.core.tidy_dict import sctidy_dict

    platform = _check_platform(platform)
    if platform == 'stereoseq':
        raise ValueError("platform='stereoseq': SAW takes explicit fastq_r1/fastq_r2 lists per sample; "
                         'pass {sample_id: {"fastq_r1": [...], "fastq_r2": [...], ...}} to '
                         'run_omics_workflow_batch')
    if not isinstance(fastq_directory, (str, Path)) or not Path(fastq_directory).is_dir():
        raise ValueError('fastq_directory must be one existing directory')
    if pattern is not None and not isinstance(pattern, str):
        raise TypeError('pattern must be None or one regular expression string')
    regex = re.compile(pattern) if pattern is not None else None
    root = Path(fastq_directory).resolve()
    reads = {}                                   # (sample, folder) -> {lane/chunk key: {read}}
    for folder in [root, *sorted(p for p in root.iterdir() if p.is_dir())]:
        for f in sorted(p for p in folder.iterdir() if p.is_file()):
            if _INDEX_FASTQ.fullmatch(f.name):
                continue
            m = _FASTQ.fullmatch(f.name)
            if m is None:
                continue
            key = re.sub(r'_R[12]_', '_R_', f.name, flags=re.I)
            reads.setdefault((m.group('prefix'), folder), {}).setdefault(key, set()).add(m.group('read'))
    found, unpaired = {}, []
    for (sample, folder), pairs in sorted(reads.items(), key=lambda kv: (kv[0][0], str(kv[0][1]))):
        if regex is not None and not regex.search(sample):
            continue
        if any(v != {'1', '2'} for v in pairs.values()):
            unpaired.append(f'{sample} ({folder})')
            continue
        if sample in found:
            raise ValueError(f'sample {sample!r} has FASTQ files in two folders: {found[sample]} and '
                             f'{folder}; keep one folder per sample')
        found[sample] = str(folder)
    if unpaired:
        raise ValueError('FASTQ R1/R2 files must be paired; unpaired lanes for: ' + ', '.join(unpaired))
    if not found:
        raise ValueError(f'no Illumina-named FASTQ samples (<sample>_S<n>_L<nnn>_R1/R2_<nnn>.fastq.gz) '
                         f'found in {root} or its subdirectories')
    return sctidy_dict((k, found[k]) for k in sorted(found))


_BATCH_RESERVED = ('platform', 'sample_id', 'output_dir', 'run', 'return_result', 'reader_options')


def _batch_samples(samples):
    """Normalise ``samples`` to an ordered ``{sample_id: per-sample kwargs}`` dict."""
    if isinstance(samples, pd.DataFrame):
        if 'sample_id' not in samples.columns:
            raise ValueError("samples DataFrame needs a 'sample_id' column")
        rows = []
        for record in samples.to_dict('records'):
            sid = record.pop('sample_id')
            # Missing cells mean "not set for this sample", not a NaN argument.
            rows.append((sid, {k: v for k, v in record.items() if not (v is None or (np.isscalar(v) and pd.isna(v)))}))
    elif isinstance(samples, dict):
        rows = []
        for sid, extra in samples.items():
            if extra is None:
                extra = {}
            elif isinstance(extra, (str, Path)):
                # find_fastq_paths result: {sample_id: fastq_dir}
                extra = {'fastq_dir': extra}
            if not isinstance(extra, dict):
                raise TypeError(f'samples[{sid!r}] must be a FASTQ directory, a dict of per-sample '
                                'parameters or None')
            rows.append((sid, dict(extra)))
    elif isinstance(samples, (list, tuple, pd.Index, pd.Series)):
        rows = [(sid, {}) for sid in samples]
    else:
        raise TypeError('samples must be a list of sample IDs, a {sample_id: fastq_dir or dict} mapping '
                        '(e.g. from find_fastq_paths) or a DataFrame')
    if not rows:
        raise ValueError('samples is empty')
    out = {}
    for sid, extra in rows:
        if not isinstance(sid, str) or not sid:
            raise ValueError(f'sample IDs must be nonempty str, got {sid!r}')
        if sid in out:
            raise ValueError(f'duplicated sample ID {sid!r}')
        bad = sorted(set(extra) & set(_BATCH_RESERVED))
        if bad:
            raise ValueError(f'per-sample parameters cannot set {bad} (sample {sid!r}); pass them once')
        out[sid] = extra
    return out


@sctidy_io
@single_threaded
def run_omics_workflow_batch(
    samples, *, platform, output_dir, run=False, return_result=False, on_error='error', reader_options=None,
    **kwargs,
):
    """Run run_omics_workflow for several samples, one after another.

    Every sample is planned first, so an invalid sample fails before any vendor
    tool starts. Samples then run sequentially into output_dir. kwargs are
    shared by all samples; per-sample parameters come from samples and may not
    repeat a shared one.

    Parameters
    ----------
    samples : required
        A ``{sample_id: fastq_dir}`` mapping such as ``find_fastq_paths`` returns, a list of sample
        IDs (all other parameters shared; for Cell Ranger one ``fastq_dir`` can hold every sample
        because FASTQ files are selected by the ``<sample_id>_S..`` prefix), a ``{sample_id:
        dict}`` mapping of per-sample parameters (``None`` for none), or a DataFrame with a
        ``sample_id`` column whose other columns are per-sample parameters (missing cells are left
        unset).
    platform : required
        Required; as in ``run_omics_workflow``, shared by all samples.
    output_dir : required
        Output directory shared by all samples. Cell Ranger runs go to
        ``<output_dir>/<sample_id>``; Space Ranger and SAW, whose output root must be new, use
        ``<output_dir>/<sample_id>`` as each sample's root (run directory
        ``<output_dir>/<sample_id>/<sample_id>``).
    run : default False
        Bool. ``False`` returns the plans only.
    return_result : default False
        Bool. When ``True`` together with ``run=True``, every sample result holds its
        ``sctidy_object``.
    on_error : default 'error'
        ``'error'`` stops at the first failed sample with a ``RuntimeError`` naming it and the
        completed samples; ``'continue'`` warns, records the error in ``failed`` and goes on.
        Outputs of completed samples are kept in both cases.
    reader_options : default None
        As in ``run_omics_workflow``, shared by all samples.
    **kwargs
        Parameters of the selected workflow shared by all samples. A parameter set both here and
        per sample raises an error.

    Returns
    -------
    ``dict`` with keys ``platform``, ``status`` (``'planned'``, ``'completed'``, ``'partial'`` or
    ``'failed'``), ``samples`` (``{sample_id: run_omics_workflow result}`` in input order,
    successful samples only), ``failed`` (``{sample_id: error message}``) and ``sample_paths``
    (``sctidy_dict`` ``{sample_id: path}`` of the successful samples for ``load_samples``: the Cell
    Ranger run directory, the Space Ranger ``outs`` directory or the SAW GEF; ``None`` when
    planned).

    Examples
    --------
    >>> from sctidy.fastq.omics_workflow import run_omics_workflow_batch
    >>> from sctidy import find_fastq_paths, load_samples
    >>> runs = run_omics_workflow_batch(find_fastq_paths('fastq', platform='10x_chromium'),
    ...                                 platform='10x_chromium', output_dir='runs/',
    ...                                 transcriptome='refdata-gex-GRCh38-2024-A', run=True)
    >>> samples = load_samples(runs['sample_paths'], platform='10x_chromium')
    """
    if on_error not in ('error', 'continue'):
        raise ValueError("on_error must be 'error' or 'continue'")
    if type(run) is not bool or type(return_result) is not bool:
        raise ValueError('run and return_result must be bool')
    table = _batch_samples(samples)
    for sid, extra in table.items():
        clash = sorted(set(extra) & set(kwargs))
        if clash:
            raise ValueError(f'sample {sid!r} sets {clash} both per sample and as shared parameters')
    common = dict(platform=platform, reader_options=reader_options)

    def root(sid):
        # Space Ranger and SAW need a new output root per run (it holds their logs and staged
        # FASTQs); Cell Ranger runs share output_dir.
        return output_dir if platform == '10x_chromium' else Path(output_dir) / sid

    plans, problems = {}, []
    for sid, extra in table.items():
        try:
            plans[sid] = run_omics_workflow(sample_id=sid, run=False, output_dir=root(sid),
                                            **common, **kwargs, **extra)
        except Exception as exc:
            problems.append(f'{sid}: {type(exc).__name__}: {exc}')
    if problems:
        raise ValueError('planning failed; no sample was run:\n  ' + '\n  '.join(problems))
    if not run:
        return {'platform': platform, 'status': 'planned', 'samples': plans, 'failed': {},
                'sample_paths': None}
    done, failed = {}, {}
    for sid, extra in table.items():
        try:
            done[sid] = run_omics_workflow(sample_id=sid, run=True, return_result=return_result,
                                           output_dir=root(sid), **common, **kwargs, **extra)
        except Exception as exc:
            if on_error == 'error':
                raise RuntimeError(f'sample {sid!r} failed after {len(done)} completed sample(s) '
                                   f'{list(done)}; outputs retained') from exc
            failed[sid] = f'{type(exc).__name__}: {exc}'
            warnings.warn(f'sample {sid!r} failed and was skipped: {failed[sid]}', UserWarning,
                          skip_file_prefixes=SKIP_PACKAGE_FRAMES)
    status = 'completed' if not failed else 'partial' if done else 'failed'
    return {'platform': platform, 'status': status, 'samples': done, 'failed': failed,
            'sample_paths': _batch_sample_paths(platform, done)}


def _batch_sample_paths(platform, done):
    """``sctidy_dict`` {sample_id: path that ``load_samples(platform=...)`` reads} of finished runs."""
    from sctidy.core.tidy_dict import sctidy_dict

    paths = {}
    for sid, one in done.items():
        out = one['outputs']
        if platform == '10x_chromium':
            paths[sid] = out['run_dir']                  # Cell Ranger run: filtered and raw matrices
        elif platform in ('visium', 'visium_hd'):
            paths[sid] = out['outs_dir']
        else:
            paths[sid] = out.get('native_gef') or out.get('gem_path')
    return sctidy_dict(paths)


def _plan_count(
    sample_id,
    fastq_dir,
    transcriptome,
    output_dir,
    *,
    cellranger='cellranger',
    n_jobs=None,
    memory_gb=None,
    include_introns=True,
    chemistry='auto',
    total_memory_gb=None,
):
    resources = resolve_fastq_resources(
        memory_gb=memory_gb,
        total_memory_gb=total_memory_gb,
        n_jobs=n_jobs,
        reference_index_bytes=_reference_bytes(transcriptome),
    )
    n_jobs, memory_gb = resources['n_jobs'], resources['memory_gb']
    if (
        not isinstance(sample_id, str)
        or not sample_id
        or sample_id.strip() != sample_id
        or not _SAFE.fullmatch(sample_id)
    ):
        raise ValueError('sample_id must contain only ASCII letters, digits, underscore, hyphen')
    fq = Path(fastq_dir).resolve()
    ref = Path(transcriptome).resolve()
    out = Path(output_dir).resolve()
    if not fq.is_dir():
        raise FileNotFoundError(fq)
    if not ref.is_dir():
        raise FileNotFoundError(ref)
    all_fastq = [
        p.name
        for p in fq.iterdir()
        if p.is_file()
        and re.search(r'\.fastq(?:\.gz)?$', p.name, re.I)
        and not _INDEX_FASTQ.fullmatch(p.name)
    ]
    files = []
    for name in all_fastq:
        match = _FASTQ.fullmatch(name)
        if match is None:
            raise ValueError(f'unsupported FASTQ filename {name!r}')
        if match.group('prefix') == sample_id:
            files.append(name)
    pairs = {}
    for name in files:
        m = _FASTQ.fullmatch(name)
        if not m:
            raise ValueError(
                f'unsupported FASTQ filename {name!r}; expected 10x sample_Sn_Lnnn_R1/2_nnn.fastq[.gz]'
            )
        prefix = m.group('prefix')
        if prefix != sample_id:
            continue
        key = re.sub(r'_R[12]_', '_R_', name, flags=re.I)
        pairs.setdefault(key, set()).add(m.group('read'))
    if not pairs or any(v != {'1', '2'} for v in pairs.values()):
        raise ValueError('FASTQ R1/R2 lane/chunk files must be paired')
    if type(include_introns) is not bool:
        raise ValueError('include_introns must be bool')
    if type(n_jobs) is not int or type(memory_gb) is not int or n_jobs < 1 or memory_gb < 1:
        raise ValueError('n_jobs and memory_gb must be positive integers')
    run_dir = out / sample_id
    matrix = run_dir / 'outs' / 'filtered_feature_bc_matrix'
    bam = run_dir / 'outs' / 'possorted_genome_bam.bam'
    count = [
        str(cellranger),
        'count',
        '--id',
        sample_id,
        '--transcriptome',
        str(ref),
        '--fastqs',
        str(fq),
        '--sample',
        sample_id,
        '--localcores',
        str(n_jobs),
        '--localmem',
        str(memory_gb),
        '--create-bam',
        'true',
        '--include-introns',
        str(bool(include_introns)).lower(),
        '--chemistry',
        chemistry,
    ]
    return {
        'resources': resources,
        'max_concurrent_samples': 1,
        'create_bam': True,
        'sample_id': sample_id,
        'fastq_dir': str(fq),
        'transcriptome': str(ref),
        'include_introns': include_introns,
        'chemistry': chemistry,
        'n_jobs': n_jobs,
        'memory_gb': memory_gb,
        'output_dir': str(out),
        'run_dir': str(run_dir),
        'matrix_dir': str(matrix),
        'matrix_h5': str(matrix) + '.h5',
        'matrix_path': str(matrix) + '.h5',
        'bam': str(bam),
        'steps': [{'stage': 'cellranger_count', 'argv': count, 'cwd': str(out)}],
        'tools': {'cellranger': str(cellranger)},
    }


_BACKENDS = ('cellranger', 'starsolo', 'both')


def _check_backend(backend):
    if isinstance(backend, str) and backend == 'velocyto':
        raise ValueError(
            "backend='velocyto' was removed: scTidy no longer runs velocyto. Use "
            "backend='starsolo' for spliced/unspliced/ambiguous layers from STARsolo Velocyto "
            "matrices, or backend='cellranger' for gene-expression counts only; loom files "
            "made by velocyto elsewhere are read with "
            "velocity_loom.add_velocity_layers_from_loom."
        )
    if backend is None:
        raise ValueError(
            f'backend is required and must be explicitly one of {_BACKENDS}: '
            "'cellranger' = gene counts only, 'starsolo' = counts plus "
            "spliced/unspliced/ambiguous, 'both' = independent objects for each"
        )
    if not isinstance(backend, str) or backend not in _BACKENDS:
        raise ValueError(f'backend must be one of {_BACKENDS}; got {backend!r}')
    return backend


@sctidy_io
@single_threaded
def plan_cellranger_workflow(
    sample_id,
    fastq_dir,
    transcriptome,
    output_dir,
    *,
    cellranger='cellranger',
    n_jobs=None,
    memory_gb=None,
    include_introns=True,
    chemistry='auto',
    total_memory_gb=None,
) -> 'sctidy_dict':
    """Plan Cell Ranger count only: gene-expression counts with the retained BAM.

    No splice counts are planned here; spliced/unspliced/ambiguous layers come
    from the STARsolo backend (fastq_to_object(..., backend='starsolo')).

    Parameters
    ----------
    sample_id : required
        Sample name; ASCII letters, digits, underscore and hyphen only. Must equal the FASTQ
        filename prefix; passed as ``--id`` and ``--sample``.
    fastq_dir : required
        Existing directory containing the FASTQ files.
    transcriptome : required
        Existing Cell Ranger reference directory (``--transcriptome``). Sizes of ``star/Genome``,
        ``SA``, ``SAindex`` enter the resource check.
    output_dir : required
        Directory in which the run directory ``<output_dir>/<sample_id>`` is planned.
    cellranger : default 'cellranger'
        Cell Ranger executable name or path.
    n_jobs : default None
        Cores (``--localcores``); resolved by ``resolve_fastq_resources``.
    memory_gb : default None
        Memory budget in GiB (``--localmem``); explicit value selects manual resource mode.
    include_introns : default True
        Bool passed as ``--include-introns true/false``.
    chemistry : default 'auto'
        Value passed verbatim as Cell Ranger ``--chemistry``.
    total_memory_gb : default None
        Physical RAM override for auto resource mode.

    Returns
    -------
    ``dict`` plan with keys including ``resources``, ``max_concurrent_samples``, ``create_bam``,
    ``sample_id``, ``fastq_dir``, ``transcriptome``, ``include_introns``, ``chemistry``,
    ``n_jobs``, ``memory_gb``, ``output_dir``, ``run_dir``, ``matrix_dir``, ``matrix_h5``,
    ``matrix_path``, ``bam``, ``steps`` (argv and cwd) and ``tools``.

    Examples
    --------
    >>> from sctidy.fastq.omics_workflow import plan_cellranger_workflow
    >>> plan = plan_cellranger_workflow('PBMC1', 'fastq/', 'refdata-gex-GRCh38-2024-A', 'runs/', n_jobs=16, memory_gb=64)
    """
    resources = resolve_fastq_resources(
        memory_gb=memory_gb,
        total_memory_gb=total_memory_gb,
        n_jobs=n_jobs,
        reference_index_bytes=_reference_bytes(transcriptome),
    )
    p = _plan_count(
        sample_id,
        fastq_dir,
        transcriptome,
        output_dir,
        cellranger=cellranger,
        n_jobs=resources['n_jobs'],
        memory_gb=resources['memory_gb'],
        include_introns=include_introns,
        chemistry=chemistry,
    )
    p['resources'] = resources
    return p


@sctidy_io(wrap='input')
@single_threaded
def execute_cellranger_workflow(plan, *, run=False):
    """Execute a canonical Cell Ranger count plan; run=False returns the plan unchanged.

    Parameters
    ----------
    plan : required
        Plan returned by ``plan_cellranger_workflow``.
    run : default False
        Bool; ``True`` launches Cell Ranger.

    Returns
    -------
    the input plan (``run=False``) or the canonical plan updated with execution fields (resolved
    tool path, ``matrix_path``, ``log_redaction``).

    Examples
    --------
    >>> from sctidy.fastq.omics_workflow import plan_cellranger_workflow, execute_cellranger_workflow
    >>> plan = plan_cellranger_workflow('PBMC1', 'fastq/', 'refdata-gex-GRCh38-2024-A', 'runs/', memory_gb=64)
    >>> plan = execute_cellranger_workflow(plan, run=True)
    """
    if type(run) is not bool:
        raise ValueError('run must be bool')
    if not run:
        return plan
    _reject_renamed_plan_fields(plan, 'plan_cellranger_workflow')
    original = copy.deepcopy(plan)
    canonical = plan_cellranger_workflow(
        original['sample_id'],
        original['fastq_dir'],
        original['transcriptome'],
        original['output_dir'],
        cellranger=original['tools']['cellranger'],
        n_jobs=original['n_jobs'],
        memory_gb=original['memory_gb'],
        include_introns=original['include_introns'],
        chemistry=original['chemistry'],
    )
    for key in ('steps', 'run_dir', 'matrix_dir', 'bam'):
        if original.get(key) != canonical[key]:
            raise ValueError(f'workflow plan {key} does not match canonical plan')
    found = shutil.which(str(canonical['tools']['cellranger']))
    if not found:
        raise FileNotFoundError(f'required executable not found: {canonical["tools"]["cellranger"]}')
    count = run_cellranger_workflow(
        canonical['sample_id'],
        canonical['fastq_dir'],
        canonical['transcriptome'],
        canonical['output_dir'],
        cellranger=str(Path(found).resolve()),
        n_jobs=canonical['n_jobs'],
        memory_gb=canonical['memory_gb'],
        include_introns=canonical['include_introns'],
        chemistry=canonical['chemistry'],
        run=True,
    )
    canonical.update({k: v for k, v in count.items() if k != 'resources'})
    # BAM is fixed project policy for BAM-capable vendors; plan fields cannot disable it.
    canonical['create_bam'] = True
    canonical['resources'] = {**copy.deepcopy(original['resources']), 'create_bam': True}
    return canonical


_CELLRANGER_MATRICES = ('filtered', 'raw')


def _cellranger_matrix_path(root, matrix):
    """H5 if present (authoritative; corrupt H5 raises, no MTX fallback), else the MTX directory."""
    mtx = root / 'outs' / f'{matrix}_feature_bc_matrix'
    h5 = root / 'outs' / f'{matrix}_feature_bc_matrix.h5'
    return h5 if h5.exists() else mtx


def _read_cellranger_counts(cellranger_dir, *, sample_id, matrix='filtered'):
    """Cell Ranger filtered (called cells) or raw (all droplets) Gene Expression counts as native
    AnnData through the shared 10x reader (``load_samples`` conventions); no splice layers."""
    from sctidy.io.object_io import _read_10x_sample

    if (
        not isinstance(sample_id, str)
        or not sample_id
        or sample_id.strip() != sample_id
        or not _SAFE.fullmatch(sample_id)
    ):
        raise ValueError('invalid sample_id')
    if not isinstance(matrix, str) or matrix not in _CELLRANGER_MATRICES:
        raise ValueError(f'matrix must be one of {_CELLRANGER_MATRICES}; got {matrix!r}')
    root = Path(cellranger_dir)
    mtx = _cellranger_matrix_path(root, matrix)
    if not mtx.exists():
        raise FileNotFoundError(f'Cell Ranger {matrix} matrix not found under {root / "outs"}')
    a = _read_10x_sample(mtx, sample_id, matrix=matrix)
    a.obs = a.obs[['sample_id']]
    definition = {
        'filtered': 'Cell Ranger filtered gene-expression counts',
        'raw': 'Cell Ranger raw (unfiltered, all droplets) gene-expression counts',
    }[matrix]
    sources = {
        k: {
            'kind': 'counts',
            'origin': 'Cell Ranger raw counts',
            'backend': 'cellranger',
            'counting_definition': definition,
        }
        for k in ('X', 'layer:counts')
    }
    if matrix == 'filtered':
        raw = _cellranger_matrix_path(root, 'raw')
        sizes = {
            'filtered_cells': a.n_obs,
            'filtered_genes': a.n_vars,
            # Unfiltered droplets of the run (load_samples(..., matrix='raw') reads them for SoupX).
            'raw_counts_path': str(raw.resolve()) if raw.exists() else None,
        }
    else:
        sizes = {'raw_droplets': a.n_obs, 'raw_genes': a.n_vars}
    _registry.update_root(a, {
        'schema_version': _registry.SCHEMA_VERSION,
        _registry.DEFAULTS: {'source': 'layer:counts'},
        _registry.SOURCES: sources,
        _registry.IMPORT: dict(_registry.section(a, _registry.IMPORT)),
        _registry.FASTQ_WORKFLOW: {
            'backend': 'cellranger',
            'sample_id': sample_id,
            'cellranger_dir': str(root.resolve()),
            'matrix': matrix,
            'counts_path': str(mtx.resolve()),
            'counts_format': '10x-h5' if mtx.is_file() else '10x-mtx',
            'bam': str((root / 'outs' / 'possorted_genome_bam.bam').resolve()),
            **sizes,
            'velocity_layers': False,
        },
    })
    return a


def _private_write_h5ad(a, dest, *, overwrite=False):
    fd, tmp = tempfile.mkstemp(suffix='.h5ad', dir=dest.parent)
    os.close(fd)
    try:
        a.write_h5ad(tmp)
        if overwrite:
            os.replace(tmp, dest)
        else:
            os.link(tmp, dest)
            os.unlink(tmp)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


@sctidy_io(wrap='input')
@single_threaded
def fastq_to_h5ad(
    sample_id, fastq_dir, transcriptome, output_dir, *, output_h5ad, backend=None, run=False, **kwargs
):
    """fastq_to_object with a mandatory explicit output_h5ad; run=True returns native AnnData.

    backend has the same explicit choices as fastq_to_object. 'both' needs an
    output_h5ad mapping and returns {'cellranger': AnnData, 'starsolo': AnnData}.

    Parameters
    ----------
    sample_id : required
        As in ``fastq_to_object``.
    fastq_dir : required
        As in ``fastq_to_object``.
    transcriptome : required
        As in ``fastq_to_object``.
    output_dir : required
        As in ``fastq_to_object``.
    output_h5ad : required
        Required save path (not ``None``); for ``backend='both'`` a mapping with exactly the keys
        ``'cellranger'`` and ``'starsolo'``. Existing files are not overwritten.
    backend : default None
        Required; ``'cellranger'``, ``'starsolo'`` or ``'both'`` (``None`` raises ``ValueError``).
    run : default False
        Bool; ``False`` returns the plan.
    **kwargs
        Forwarded to ``fastq_to_object``.

    Returns
    -------
    the plan when ``run=False``; otherwise ``AnnData``, or for ``backend='both'`` a ``dict``
    ``{'cellranger': AnnData, 'starsolo': AnnData}``.

    Examples
    --------
    >>> from sctidy.fastq.omics_workflow import fastq_to_h5ad
    >>> adata = fastq_to_h5ad('PBMC1', 'fastq/', 'refdata-gex-GRCh38-2024-A', 'runs/',
    ...                       output_h5ad='PBMC1.h5ad', backend='cellranger', run=True)
    """
    if output_h5ad is None:
        raise ValueError('output_h5ad is required for fastq_to_h5ad')
    result = fastq_to_object(
        sample_id,
        fastq_dir,
        transcriptome,
        output_dir,
        backend=backend,
        output_h5ad=output_h5ad,
        run=run,
        **kwargs,
    )
    if not run:
        return result
    return {k: v.adata for k, v in result.items()} if isinstance(result, dict) else result.adata


@sctidy_io
@single_threaded
def run_cellranger_workflow(
    sample_id,
    fastq_dir,
    transcriptome,
    output_dir,
    *,
    cellranger='cellranger',
    n_jobs=None,
    memory_gb=None,
    include_introns=True,
    chemistry='auto',
    total_memory_gb=None,
    run=False,
) -> 'sctidy_dict':
    """Plan or run Cell Ranger count only; keep the native H5, MTX and BAM outputs.

    Parameters
    ----------
    sample_id : required
        As in ``plan_cellranger_workflow``.
    fastq_dir : required
        As in ``plan_cellranger_workflow``.
    transcriptome : required
        As in ``plan_cellranger_workflow``.
    output_dir : required
        As in ``plan_cellranger_workflow``; a ``logs/`` subdirectory receives
        ``<sample_id>_cellranger_count.log``.
    cellranger : default 'cellranger'
        Cell Ranger executable name or path; must be on ``PATH`` when ``run=True``.
    n_jobs : default None
        As in ``plan_cellranger_workflow``.
    memory_gb : default None
        As in ``plan_cellranger_workflow``.
    include_introns : default True
        As in ``plan_cellranger_workflow``.
    chemistry : default 'auto'
        As in ``plan_cellranger_workflow``.
    total_memory_gb : default None
        As in ``plan_cellranger_workflow``.
    run : default False
        Bool; ``True`` launches Cell Ranger and checks that the BAM and a filtered H5 or complete
        MTX exist.

    Returns
    -------
    ``dict`` plan (same keys as ``plan_cellranger_workflow``); after ``run=True``, ``matrix_path``
    points to the produced H5 (else MTX directory), ``tools`` holds the resolved executable and
    ``log_redaction`` lists the redacted log lines per file.

    Examples
    --------
    >>> from sctidy.fastq.omics_workflow import run_cellranger_workflow
    >>> plan = run_cellranger_workflow('PBMC1', 'fastq/', 'refdata-gex-GRCh38-2024-A', 'runs/', memory_gb=64, run=True)
    """
    if type(run) is not bool:
        raise ValueError('run must be bool')
    plan = _plan_count(
        sample_id,
        fastq_dir,
        transcriptome,
        output_dir,
        cellranger=cellranger,
        n_jobs=n_jobs,
        memory_gb=memory_gb,
        include_introns=include_introns,
        chemistry=chemistry,
        total_memory_gb=total_memory_gb,
    )
    plan['steps'] = plan['steps'][:1]
    plan['tools'] = {'cellranger': str(cellranger)}
    if not run:
        return plan
    found = shutil.which(str(cellranger))
    if not found:
        raise FileNotFoundError(f'required executable not found: {cellranger}')
    if Path(plan['run_dir']).exists():
        raise FileExistsError(plan['run_dir'])
    Path(plan['output_dir']).mkdir(parents=True, exist_ok=True)
    log = Path(plan['output_dir']) / 'logs'
    log.mkdir(exist_ok=True)
    step = plan['steps'][0]
    step['argv'][0] = found
    logfile = log / (sample_id + '_cellranger_count.log')
    print(f'Running cellranger_count; log: {logfile}')
    # Allowlisted child environment; thread variables pinned to 1 as before.
    env = _vendor_env.vendor_env(martian=True, threads=_vendor_env.pinned_threads('1'))
    with logfile.open('w') as stream:
        try:
            result = subprocess.run(
                step['argv'], cwd=step['cwd'], stdout=stream, stderr=subprocess.STDOUT, shell=False, env=env
            )
        finally:
            # Martian dumps [environ] NAME=value lines into _log and its .mri.tgz copy.
            redaction = _vendor_env.redact_martian_logs(plan['run_dir'], sample_id)
    plan['log_redaction'] = redaction
    if result.returncode:
        raise RuntimeError(
            f'cellranger_count failed; environment values redacted in {_vendor_env.total_redacted(redaction)} Martian log lines; see {logfile}'
        )
    if not Path(plan['bam']).is_file():
        raise RuntimeError('Cell Ranger BAM output missing')
    h5 = Path(plan['matrix_h5'])
    mtx = Path(plan['matrix_dir'])
    if h5.is_file():
        plan['matrix_path'] = str(h5)
    elif mtx.is_dir() and all(
        any((mtx / (n + suffix)).is_file() for suffix in ('', '.gz'))
        for n in ('matrix.mtx', 'features.tsv', 'barcodes.tsv')
    ):
        plan['matrix_path'] = str(mtx)
    else:
        raise RuntimeError('Cell Ranger filtered H5 or complete MTX output missing')
    plan['tools'] = {'cellranger': str(Path(found).resolve())}
    return plan


@sctidy_io
@single_threaded
def fastq_to_object(
    sample_id,
    fastq_dir,
    transcriptome,
    output_dir,
    *,
    backend=None,
    cellranger='cellranger',
    samtools='samtools',
    n_jobs=None,
    memory_gb=None,
    include_introns=True,
    chemistry='auto',
    output_h5ad=None,
    run=False,
    star='STAR',
    starsolo_genome_dir=None,
    starsolo_whitelist=None,
    starsolo_chemistry=None,
    starsolo_strand='Forward',
    bam_sort_memory_gb=None,
    total_memory_gb=None,
):
    """Plan or sequentially execute explicit 10x counting backends; save only explicitly.

    backend must be given: 'cellranger' (Cell Ranger count; gene counts only,
    no velocity layers), 'starsolo' (STARsolo Gene + Velocyto; counts plus
    spliced/unspliced/ambiguous layers) or 'both' (independent objects keyed
    by backend). The None sentinel only exists to raise a ValueError listing
    the choices; it is not a usable default.

    Parameters
    ----------
    sample_id : required
        Sample name; ASCII letters, digits, underscore and hyphen; must equal the FASTQ filename
        prefix.
    fastq_dir : required
        Directory with paired ``<sample_id>_S<n>_L<nnn>_R1/R2_<nnn>.fastq[.gz]`` files.
    transcriptome : required
        Cell Ranger reference directory; required for ``'cellranger'`` and ``'both'``, may be
        ``None`` for ``'starsolo'``.
    output_dir : required
        Parent directory for the native run directory/directories.
    backend : default None
        Required; ``'cellranger'``, ``'starsolo'`` or ``'both'``. ``None`` or another value raises
        ``ValueError`` (``'velocyto'`` was removed).
    cellranger : default 'cellranger'
        Cell Ranger executable name or path.
    samtools : default 'samtools'
        samtools executable used by STARsolo for BAM ``quickcheck``, ``index`` and ``idxstats``.
    n_jobs : default None
        Cores; resolved by ``resolve_fastq_resources``.
    memory_gb : default None
        Memory budget in GiB; explicit value selects manual resource mode.
    include_introns : default True
        Cell Ranger ``--include-introns`` value (not equivalent to spliced + unspliced).
    chemistry : default 'auto'
        Cell Ranger ``--chemistry`` value.
    output_h5ad : default None
        Optional explicit save path (parent must exist, never overwritten). For ``'both'``, a
        mapping with exactly the keys ``'cellranger'`` and ``'starsolo'`` to distinct paths; must
        not overlap a run directory.
    run : default False
        Bool; ``False`` returns the plan(s) only.
    star : default 'STAR'
        STAR executable name or path.
    starsolo_genome_dir : default None
        STAR genome index directory with ``Genome``, ``SA``, ``SAindex``, ``genomeParameters.txt``;
        required for STARsolo and never inferred from ``transcriptome``.
    starsolo_whitelist : default None
        Uncompressed ``.txt`` cell-barcode whitelist; required for STARsolo.
    starsolo_chemistry : default None
        Required for STARsolo; ``'10x_3prime_v2'`` (UMI length 10) or ``'10x_3prime_v3'`` (UMI
        length 12).
    starsolo_strand : default 'Forward'
        STARsolo ``--soloStrand``; ``'Forward'``, ``'Reverse'`` or ``'Unstranded'``.
    bam_sort_memory_gb : default None
        STARsolo BAM sorting memory (GiB); at most half of the budget.
    total_memory_gb : default None
        Physical RAM override for auto resource mode.

    Returns
    -------
    with ``run=False``, the plan ``dict`` (for ``'both'``, ``{'cellranger': plan, 'starsolo':
    plan}``); with ``run=True``, a ``sctidy_object`` (for ``'both'``, ``{'cellranger':
    sctidy_object, 'starsolo': sctidy_object}``). Provenance (paths, argv, BAM, tools, resources)
    is stored in ``adata.uns['sctidy']['fastq_workflow']``.

    Examples
    --------
    >>> from sctidy.fastq.omics_workflow import fastq_to_object
    >>> obj = fastq_to_object('PBMC1', 'fastq/', 'refdata-gex-GRCh38-2024-A', 'runs/', backend='cellranger', run=True)
    """
    from collections.abc import Mapping
    from sctidy.fastq.starsolo_workflow import _preflight, _destination

    backend = _check_backend(backend)
    if type(run) is not bool:
        raise ValueError('run must be bool')
    names = ('cellranger', 'starsolo') if backend == 'both' else (backend,)
    if 'cellranger' in names and transcriptome is None:
        raise ValueError('the cellranger backend requires an explicit Cell Ranger transcriptome')
    destinations = {}
    if output_h5ad is not None:
        if backend == 'both':
            if not isinstance(output_h5ad, Mapping) or set(output_h5ad) != set(names):
                raise ValueError(
                    'both output_h5ad must map exactly cellranger and starsolo to independent paths'
                )
            if any(v is None for v in output_h5ad.values()):
                raise ValueError('both save paths must not be None')
            destinations = {k: _destination(output_h5ad[k]) for k in names}
        else:
            if isinstance(output_h5ad, Mapping):
                raise ValueError('single backend output_h5ad must be a path')
            destinations = {backend: _destination(output_h5ad)}
        if len(set(destinations.values())) != len(destinations):
            raise ValueError('backend save paths must be distinct')
    plans = {}
    for name in names:
        out = Path(output_dir) / name if backend == 'both' else output_dir
        if name == 'cellranger':
            plans[name] = plan_cellranger_workflow(
                sample_id,
                fastq_dir,
                transcriptome,
                out,
                cellranger=cellranger,
                n_jobs=n_jobs,
                memory_gb=memory_gb,
                include_introns=include_introns,
                chemistry=chemistry,
                total_memory_gb=total_memory_gb,
            )
            plans[name]['backend'] = 'cellranger'
        else:
            plans[name] = plan_starsolo_workflow(
                sample_id,
                fastq_dir,
                starsolo_genome_dir,
                starsolo_whitelist,
                out,
                chemistry=starsolo_chemistry,
                strand=starsolo_strand,
                star=star,
                samtools=samtools,
                n_jobs=n_jobs,
                memory_gb=memory_gb,
                bam_sort_memory_gb=bam_sort_memory_gb,
                total_memory_gb=total_memory_gb,
            )
        if name in destinations:
            plans[name]['output_h5ad'] = str(destinations[name])
    # Never allow a save path to collide with a native run directory or its contents.
    for dest in destinations.values():
        for p in plans.values():
            root = Path(p['run_dir'])
            if dest == root or root in dest.parents or dest in root.parents:
                raise ValueError('output_h5ad must not overlap a native run directory')
    if not run:
        return plans if backend == 'both' else plans[backend]
    # Complete both-backend preflight before starting count or creating directories.
    for name, p in plans.items():
        if Path(p['run_dir']).exists():
            raise FileExistsError(p['run_dir'])
        if name == 'starsolo':
            _preflight(p)
        elif not shutil.which(str(cellranger)):
            raise FileNotFoundError(f'required executable not found: {cellranger}')
    from sctidy.core.tidy_object import sctidy_object

    results = {}
    for name, p in plans.items():
        try:
            if name == 'cellranger':
                done = execute_cellranger_workflow(p, run=True)
                a = _read_cellranger_counts(done['run_dir'], sample_id=sample_id)
                workflow = dict(_registry.section(a, _registry.FASTQ_WORKFLOW))
                workflow.update(
                    {
                        'include_introns': done['include_introns'],
                        'transcriptome': done['transcriptome'],
                        'chemistry': done['chemistry'],
                        'tools': done['tools'],
                        'counts_path': done['matrix_path'],
                        'bam': done['bam'],
                        'cellranger_argv': done['steps'][0]['argv'],
                        'n_jobs': done['n_jobs'],
                        'memory_gb': done['memory_gb'],
                    }
                )
                _registry.set_field(a, _registry.FASTQ_WORKFLOW, workflow)
                obj = sctidy_object(a, validate='strict')
            else:
                done = run_starsolo(
                    sample_id,
                    fastq_dir,
                    starsolo_genome_dir,
                    starsolo_whitelist,
                    p['output_dir'],
                    chemistry=starsolo_chemistry,
                    strand=starsolo_strand,
                    star=star,
                    n_jobs=p['n_jobs'],
                    memory_gb=p['memory_gb'],
                    samtools=samtools,
                    bam_sort_memory_gb=p['bam_sort_memory_gb'],
                    run=True,
                )
                obj = read_starsolo_velocity(done['run_dir'], sample_id=sample_id)
                workflow = dict(_registry.section(obj.adata, _registry.FASTQ_WORKFLOW))
                workflow.update(
                    {
                        'star_argv': done['steps'][0]['argv'],
                        **{
                            key: done['steps'][i]['argv']
                            for i, key in enumerate(
                                ('bam_quickcheck_argv', 'bam_index_argv', 'bam_index_verify_argv'), 1
                            )
                        },
                        'bam': done['bam'],
                        'bai': done['bai'],
                        'tools': done['tools'],
                        'genome_dir': done['genome_dir'],
                        'whitelist': done['whitelist'],
                        'protocol': starsolo_chemistry,
                        'strand': starsolo_strand,
                        'n_jobs': done['n_jobs'],
                        'memory_gb': done['memory_gb'],
                        'bam_sort_memory_gb': done['bam_sort_memory_gb'],
                    }
                )
                _registry.set_field(obj.adata, _registry.FASTQ_WORKFLOW, workflow)
            if name in destinations:
                _private_write_h5ad(obj.adata, destinations[name], overwrite=False)
            results[name] = obj
        except Exception as exc:
            if backend == 'both':
                raise RuntimeError(
                    f"both backend {name} failed; completed backends={list(results)}; native outputs and explicit saves retained; no rollback: {exc}"
                ) from exc
            raise
    return results if backend == 'both' else results[backend]
