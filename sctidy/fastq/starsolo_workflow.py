"""Explicit 10x 3-prime STARsolo planning, execution and sparse velocity import."""

from pathlib import Path
import gzip
import re
import shutil
import subprocess
from itertools import islice
import numpy as np
from scipy import io, sparse
from threadpoolctl import threadpool_limits
from sctidy.fastq.resources import resolve_fastq_resources
from sctidy.core._threads import single_threaded
from sctidy._utils import vendor_env as _vendor_env
from sctidy.core._boundary import sctidy_io
from sctidy.core import _registry
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from sctidy.core.tidy_object import sctidy_object
    from sctidy.core.tidy_dict import sctidy_dict


def _destination(path, overwrite=False):
    if type(overwrite) is not bool:
        raise ValueError('overwrite must be bool')
    if path is None:
        return None
    p = Path(path).resolve()
    if not p.parent.is_dir():
        raise FileNotFoundError(p.parent)
    if p.exists() and not overwrite:
        raise FileExistsError(p)
    return p


@sctidy_io
@single_threaded
def plan_starsolo_workflow(
    sample_id,
    fastq_dir,
    genome_dir,
    whitelist,
    output_dir,
    *,
    chemistry=None,
    strand='Forward',
    star='STAR',
    samtools='samtools',
    n_jobs=None,
    memory_gb=None,
    bam_sort_memory_gb=None,
    total_memory_gb=None,
) -> 'sctidy_dict':
    """Validate explicit inputs and return a command plan without writes or tool probes.

    Parameters
    ----------
    sample_id : required
        Sample name; ASCII letters, digits, underscore and hyphen; must match the FASTQ filename
        prefix.
    fastq_dir : required
        Existing FASTQ directory.
    genome_dir : required
        Existing STAR index directory containing ``Genome``, ``SA``, ``SAindex``,
        ``genomeParameters.txt``; not built or modified.
    whitelist : required
        Existing uncompressed ``.txt`` barcode whitelist.
    output_dir : required
        Parent directory; the run directory ``<output_dir>/<sample_id>`` must not exist.
    chemistry : default None
        Required; ``'10x_3prime_v2'`` (UMI length 10) or ``'10x_3prime_v3'`` (UMI length 12). 5' is
        rejected.
    strand : default 'Forward'
        ``--soloStrand``; ``'Forward'``, ``'Reverse'`` or ``'Unstranded'``.
    star : default 'STAR'
        STAR executable name or path.
    samtools : default 'samtools'
        samtools executable name or path.
    n_jobs : default None
        STAR ``--runThreadN``; samtools index uses ``max(0, n_jobs - 1)`` extra threads. Resolved
        by ``resolve_fastq_resources``.
    memory_gb : default None
        Memory budget in GiB; explicit value selects manual resource mode.
    bam_sort_memory_gb : default None
        ``--limitBAMsortRAM`` (GiB); default ``min(4, budget/4)``, at most half of the budget.
    total_memory_gb : default None
        Physical RAM override for auto resource mode.

    Returns
    -------
    ``dict`` plan with keys including ``create_bam``, ``resources``, ``max_concurrent_samples``,
    ``backend``, ``sample_id``, ``fastq_dir``, ``genome_dir``, ``whitelist``, ``chemistry``,
    ``strand``, ``n_jobs``, ``memory_gb``, ``bam_sort_memory_gb``, ``index_threads``,
    ``index_file_bytes``, ``output_dir``, ``run_dir``, ``bam``, ``bai``, ``tools``, ``gzip`` and
    ``steps``.

    Examples
    --------
    >>> from sctidy.fastq.starsolo_workflow import plan_starsolo_workflow
    >>> plan = plan_starsolo_workflow('PBMC1', 'fastq/', 'star_index/', '3M-february-2018.txt', 'runs/', chemistry='10x_3prime_v3', memory_gb=64)
    """
    if not isinstance(sample_id, str) or not re.fullmatch(r'[A-Za-z0-9_-]+', sample_id):
        raise ValueError('invalid sample_id')
    if chemistry not in ('10x_3prime_v2', '10x_3prime_v3'):
        raise ValueError(
            'starsolo_chemistry must explicitly be 10x_3prime_v2 or 10x_3prime_v3; 5prime is unvalidated and unsupported'
        )
    if strand not in ('Forward', 'Reverse', 'Unstranded'):
        raise ValueError('starsolo_strand must be Forward, Reverse or Unstranded')
    resources = resolve_fastq_resources(
        memory_gb=memory_gb,
        total_memory_gb=total_memory_gb,
        n_jobs=n_jobs,
        bam_sort_memory_gb=bam_sort_memory_gb,
    )
    n_jobs, memory_gb, bam_sort_memory_gb = (
        resources['n_jobs'],
        resources['memory_gb'],
        resources['bam_sort_memory_gb'],
    )
    if genome_dir is None or whitelist is None:
        raise ValueError(
            'starsolo_genome_dir and starsolo_whitelist must be explicit; Cell Ranger transcriptome is not inferred'
        )
    genome = Path(genome_dir).resolve()
    wl = Path(whitelist).resolve()
    fq = Path(fastq_dir).resolve()
    for name in ('Genome', 'SA', 'SAindex', 'genomeParameters.txt'):
        if not (genome / name).is_file():
            raise FileNotFoundError(genome / name)
    if wl.suffix != '.txt':
        raise ValueError('starsolo_whitelist must be an uncompressed .txt file')
    if not wl.is_file():
        raise FileNotFoundError(wl)
    if not fq.is_dir():
        raise FileNotFoundError(fq)
    sort_bytes = int(bam_sort_memory_gb * 1024**3)
    index_bytes = sum((genome / n).stat().st_size for n in ('Genome', 'SA', 'SAindex'))
    resources = resolve_fastq_resources(
        memory_gb=memory_gb,
        n_jobs=n_jobs,
        bam_sort_memory_gb=bam_sort_memory_gb,
        reference_index_bytes=index_bytes,
    ) | {
        k: resources[k]
        for k in ('mode', 'total_memory_gb', 'reserved_memory_gb', 'available_memory_gb', 'tier', 'reason')
    }
    pattern = re.compile(
        r'(?P<sample>.+)_S(?P<s>\d+)_L(?P<lane>\d{3})_R(?P<read>[12])_(?P<chunk>\d{3})\.fastq(?P<gz>\.gz)?$',
        re.I,
    )
    slots = {}
    compressed = set()
    for p in sorted(fq.iterdir()):
        if not p.is_file() or not re.search(r'\.fastq(?:\.gz)?$', p.name, re.I):
            continue
        if re.fullmatch(r'.+_S\d+_L\d{3}_I[12]_\d{3}\.fastq(?:\.gz)?', p.name, re.I):
            continue  # Illumina index read (bcl2fastq / mkfastq); not a STARsolo input
        m = pattern.fullmatch(p.name)
        if not m:
            raise ValueError(f'unsupported FASTQ filename {p.name!r}')
        if m['sample'] != sample_id:
            continue
        slot = (m['s'], m['lane'], m['chunk'], m['read'])
        if slot in slots:
            raise ValueError('duplicate FASTQ slot after removing compression suffix')
        slots[slot] = str(p)
        compressed.add(bool(m['gz']))
    pairs = sorted(set(k[:3] for k in slots))
    if not pairs or any((*k, r) not in slots for k in pairs for r in ('1', '2')):
        raise ValueError('FASTQ R1/R2 lane/chunk files must be paired')
    if len(compressed) != 1:
        raise ValueError('mixed plain and gzip FASTQ is unsupported')
    # STAR separates the files of one mate in --readFilesIn by ','.
    with_comma = sorted(p for p in slots.values() if ',' in p)
    if with_comma:
        raise ValueError(f'FASTQ paths must not contain "," (STAR --readFilesIn separator): {with_comma[0]}')
    out = Path(output_dir).resolve()
    root = out / sample_id
    if root.exists():
        raise FileExistsError(root)
    argv = [
        str(star),
        '--runThreadN',
        str(n_jobs),
        '--genomeDir',
        str(genome),
        '--genomeLoad',
        'NoSharedMemory',
        '--readFilesIn',
        ','.join(slots[(*k, '2')] for k in pairs),
        ','.join(slots[(*k, '1')] for k in pairs),
    ]
    if True in compressed:
        argv += ['--readFilesCommand', 'zcat']
    argv += [
        '--soloType',
        'CB_UMI_Simple',
        '--soloCBstart',
        '1',
        '--soloCBlen',
        '16',
        '--soloUMIstart',
        '17',
        '--soloUMIlen',
        '10' if chemistry.endswith('v2') else '12',
        '--soloBarcodeReadLength',
        '0',
        '--soloCBwhitelist',
        str(wl),
        '--soloStrand',
        strand,
        '--soloCellFilter',
        'EmptyDrops_CR',
        '--soloFeatures',
        'Gene',
        'Velocyto',
        '--outSAMtype',
        'BAM',
        'SortedByCoordinate',
        '--outSAMattributes',
        'NH',
        'HI',
        'AS',
        'nM',
        'CR',
        'CY',
        'UR',
        'UY',
        'CB',
        'UB',
        '--outBAMsortingThreadN',
        '1',
        '--limitBAMsortRAM',
        str(sort_bytes),
        '--outFileNamePrefix',
        str(root) + '/',
    ]
    bam = str(root / 'Aligned.sortedByCoord.out.bam')
    bai = bam + '.bai'
    index_threads = max(0, n_jobs - 1)
    steps = [
        dict(stage='starsolo', argv=argv, cwd=str(out)),
        dict(stage='bam_quickcheck', argv=[str(samtools), 'quickcheck', bam], cwd=str(out)),
        dict(
            stage='bam_index',
            argv=[str(samtools), 'index', '-@', str(index_threads), '-b', bam, bai],
            cwd=str(out),
        ),
        dict(stage='bam_index_verify', argv=[str(samtools), 'idxstats', bam], cwd=str(out)),
    ]
    return dict(
        create_bam=True,
        resources=resources,
        max_concurrent_samples=1,
        backend='starsolo',
        sample_id=sample_id,
        fastq_dir=str(fq),
        genome_dir=str(genome),
        whitelist=str(wl),
        chemistry=chemistry,
        strand=strand,
        n_jobs=n_jobs,
        memory_gb=memory_gb,
        bam_sort_memory_gb=bam_sort_memory_gb,
        index_threads=index_threads,
        index_file_bytes=index_bytes,
        output_dir=str(out),
        run_dir=str(root),
        bam=bam,
        bai=bai,
        tools={'star': str(star), 'samtools': str(samtools)},
        gzip=True in compressed,
        steps=steps,
    )


def _preflight(plan):
    tools = [plan['tools']['star']]
    tools.append(plan['tools']['samtools'])
    if plan['gzip']:
        tools.append('zcat')
    for tool in tools:
        if not shutil.which(tool):
            raise FileNotFoundError(f'required executable not found: {tool}')
    if Path(plan['run_dir']).exists():
        raise FileExistsError(plan['run_dir'])


@sctidy_io
@single_threaded
def run_starsolo(
    sample_id,
    fastq_dir,
    genome_dir,
    whitelist,
    output_dir,
    *,
    chemistry=None,
    strand='Forward',
    star='STAR',
    samtools='samtools',
    n_jobs=None,
    memory_gb=None,
    bam_sort_memory_gb=None,
    total_memory_gb=None,
    run=False,
):
    """Plan or execute one STAR command, preserving native outputs on failure.

    Parameters
    ----------
    sample_id : required
        As in ``plan_starsolo_workflow``.
    fastq_dir : required
        As in ``plan_starsolo_workflow``.
    genome_dir : required
        As in ``plan_starsolo_workflow``.
    whitelist : required
        As in ``plan_starsolo_workflow``.
    output_dir : required
        As in ``plan_starsolo_workflow``.
    chemistry : default None
        As in ``plan_starsolo_workflow``.
    strand : default 'Forward'
        As in ``plan_starsolo_workflow``.
    star : default 'STAR'
        As in ``plan_starsolo_workflow``; must be on ``PATH`` when ``run=True``.
    samtools : default 'samtools'
        As in ``plan_starsolo_workflow``; must be on ``PATH`` when ``run=True`` (gzip FASTQ also
        needs ``zcat``).
    n_jobs : default None
        As in ``plan_starsolo_workflow``.
    memory_gb : default None
        As in ``plan_starsolo_workflow``.
    bam_sort_memory_gb : default None
        As in ``plan_starsolo_workflow``.
    total_memory_gb : default None
        As in ``plan_starsolo_workflow``.
    run : default False
        Bool; ``True`` executes the plan.

    Returns
    -------
    the plan ``dict``; after execution, ``tools`` holds resolved executable paths and each samtools
    step records its ``returncode``.

    Examples
    --------
    >>> from sctidy.fastq.starsolo_workflow import run_starsolo
    >>> plan = run_starsolo('PBMC1', 'fastq/', 'star_index/', '3M-february-2018.txt', 'runs/', chemistry='10x_3prime_v3', memory_gb=64, run=True)
    """
    if type(run) is not bool:
        raise ValueError('run must be bool')
    plan = plan_starsolo_workflow(
        sample_id,
        fastq_dir,
        genome_dir,
        whitelist,
        output_dir,
        chemistry=chemistry,
        strand=strand,
        star=star,
        samtools=samtools,
        n_jobs=n_jobs,
        memory_gb=memory_gb,
        bam_sort_memory_gb=bam_sort_memory_gb,
        total_memory_gb=total_memory_gb,
    )
    if not run:
        return plan
    _preflight(plan)
    out = Path(plan['output_dir'])
    out.mkdir(parents=True, exist_ok=True)
    logdir = out / 'logs'
    logdir.mkdir(exist_ok=True)
    log = logdir / (sample_id + '_starsolo.log')
    argv = plan['steps'][0]['argv']
    argv[0] = str(Path(shutil.which(str(star))).resolve())
    plan['tools']['star'] = argv[0]
    plan['tools']['samtools'] = str(Path(shutil.which(str(samtools))).resolve())
    for step in plan['steps'][1:]:
        step['argv'][0] = plan['tools']['samtools']
    # Allowlisted child environment, thread variables pinned to 1. STAR's Log.out
    # and samtools record no environment, so no post-run redaction is needed.
    env = _vendor_env.vendor_env(threads=_vendor_env.pinned_threads('1'))
    print(f'Running STARsolo; log: {log}', flush=True)
    with log.open('w') as stream:
        result = subprocess.run(argv, cwd=out, stdout=stream, stderr=subprocess.STDOUT, shell=False, env=env)
    if result.returncode:
        raise RuntimeError(f'STARsolo failed; native outputs retained; see {log}')
    if not Path(plan['bam']).is_file():
        raise RuntimeError('STARsolo BAM output missing')
    for step in plan['steps'][1:]:
        with log.open('a') as stream:
            stream.write('\n$ ' + ' '.join(step['argv']) + '\n')
            stream.flush()
            result = subprocess.run(
                step['argv'], cwd=out, stdout=stream, stderr=subprocess.STDOUT, shell=False, env=env
            )
        step['returncode'] = result.returncode
        if result.returncode:
            raise RuntimeError(f"{step['stage']} failed; native BAM retained; see {log}")
        if step['stage'] == 'bam_index':
            bai = Path(plan['bai'])
            if not bai.is_file() or bai.stat().st_size == 0:
                raise RuntimeError('samtools index did not create a non-empty BAI; native BAM retained')
    root = Path(plan['run_dir']) / 'Solo.out'
    _file(root / 'Gene/filtered', 'matrix.mtx')
    _axes(root / 'Gene/filtered')
    velocity, _ = _velocity_folder(root)
    _axes(velocity)
    for name in ('spliced.mtx', 'unspliced.mtx', 'ambiguous.mtx'):
        _file(velocity, name)
    return plan


def _velocity_folder(solo_root):
    filtered = solo_root / 'Velocyto/filtered'
    # An existing but invalid filtered output must never silently select raw.
    return (filtered, 'filtered') if filtered.exists() else (solo_root / 'Velocyto/raw', 'raw')


def _file(folder, name):
    found = [folder / (name + s) for s in ('', '.gz') if (folder / (name + s)).is_file()]
    if len(found) != 1:
        raise ValueError(f'exactly one required STARsolo file expected: {folder / name}')
    return found[0]


def _open(path, mode):
    return gzip.open(path, mode) if path.suffix == '.gz' else path.open(mode)


def _axes(folder):
    fp = _file(folder, 'features.tsv')
    bp = _file(folder, 'barcodes.tsv')
    with _open(fp, 'rt') as f:
        rows = [line.rstrip('\r\n').split('\t') for line in f]
    if not rows or any(len(r) not in (2, 3) for r in rows) or len(set(map(len, rows))) != 1:
        raise ValueError('features.tsv must have two or three columns')
    with _open(bp, 'rt') as f:
        bars = [line.rstrip('\r\n') for line in f]
    genes = [r[0] for r in rows]
    for ids in (genes, bars):
        if not ids or len(set(ids)) != len(ids) or any(not x or any(c.isspace() for c in x) for x in ids):
            raise ValueError('feature/barcode IDs must be unique, nonempty and whitespace-free')
    return rows, genes, bars


def _matrix(path, shape):
    with _open(path, 'rb') as f, threadpool_limits(limits=1):
        x = io.mmread(f)
    if not sparse.issparse(x):
        raise ValueError('STARsolo matrices must be sparse Matrix Market coordinate matrices')
    values = x.data
    if (
        np.iscomplexobj(values)
        or not np.isfinite(values).all()
        or (values < 0).any()
        or not np.equal(values, np.floor(values)).all()
    ):
        raise ValueError('counts must be finite nonnegative integers')
    if x.shape != shape:
        raise ValueError('matrix dimensions do not match feature/barcode IDs')
    x = x.tocsr()
    if not np.isfinite(x.data).all():
        raise ValueError('counts overflow after summing duplicate entries')
    return x


@single_threaded
def read_starsolo_velocity(run_dir, *, sample_id, output_h5ad=None, overwrite=False) -> 'sctidy_object':
    """Read Gene filtered counts and strictly ID-align filtered (else raw) splice layers.

    Parameters
    ----------
    run_dir : required
        STARsolo run directory containing ``Solo.out`` (and optionally ``Log.out`` and the BAM).
    sample_id : required
        Sample name (letters, digits, underscore, hyphen) stored in the ``sample_id`` column.
    output_h5ad : default None
        Optional explicit H5AD save path; the parent directory must exist.
    overwrite : default False
        Bool; allow replacing an existing ``output_h5ad``.

    Returns
    -------
    ``sctidy_object`` with sparse ``X``/``layers['counts']`` (Gene counts) and ``spliced``,
    ``unspliced``, ``ambiguous`` layers; provenance (paths, ``velocity_matrix_scope``, STAR version
    and command from ``Log.out``, strand, extra cell/gene counts) is in
    ``uns['sctidy']['fastq_workflow']``.

    Examples
    --------
    >>> from sctidy.fastq.starsolo_workflow import read_starsolo_velocity
    >>> obj = read_starsolo_velocity('runs/PBMC1', sample_id='PBMC1', output_h5ad='PBMC1_velocity.h5ad')
    """
    from sctidy.core.tidy_object import sctidy_object

    if not isinstance(sample_id, str) or not re.fullmatch(r'[A-Za-z0-9_-]+', sample_id):
        raise ValueError('invalid sample_id')
    dest = _destination(output_h5ad, overwrite)
    root = Path(run_dir).resolve()
    filtered = root / 'Solo.out/Gene/filtered'
    velocity, scope = _velocity_folder(root / 'Solo.out')
    _, source_genes, source_cells = _axes(velocity)
    from sctidy.io.object_io import _read_10x_sample
    # Counts through the shared 10x reader: Seurat feature names (symbols, IDs in var['gene_ids'])
    # and the Cell Ranger GEM suffix '-1' on bare STARsolo barcodes, as load_samples does.
    a = _read_10x_sample(filtered, sample_id, matrix='filtered')
    genes = a.var['gene_ids'].tolist()
    cells = a.obs['original_barcode'].tolist()
    suffixed = [n != c for n, c in zip(a.obs_names, cells)]
    a.obs = a.obs[['sample_id', 'original_barcode']]
    gi = {g: i for i, g in enumerate(source_genes)}
    ci = {c: i for i, c in enumerate(source_cells)}
    target_genes = set(genes)
    target_cells = set(cells)
    missingg = [g for g in genes if g not in gi]
    missingc = [c for c in cells if c not in ci]
    if missingg or missingc:
        raise ValueError(f'{scope} Velocyto missing target IDs: genes={missingg[:5]}, cells={missingc[:5]}')
    paths = {'counts': str(_file(filtered, 'matrix.mtx'))}
    for name in ('spliced', 'unspliced', 'ambiguous'):
        path = _file(velocity, name + '.mtx')
        paths[name] = str(path)
        m = _matrix(path, (len(source_genes), len(source_cells)))
        a.layers[name] = m[[gi[g] for g in genes], :][:, [ci[c] for c in cells]].T.tocsr()
    version = 'unknown'
    log = root / 'Log.out'
    command = 'unknown'
    chemistry = 'unknown'
    strand = 'unknown'
    observed_umi_length = None
    if log.is_file():
        with log.open(errors='replace') as stream:
            text = ''.join(islice(stream, 8))
        match = re.search(r'(?mi)^\s*STAR version\s*[:=]\s*(\S+)', text)
        if match:
            version = match[1]
        match = re.search(r'(?m)^\s*##### Command Line:\s*$', text)
        if match:
            command = next(
                (line.strip() for line in text[match.end() :].splitlines() if line.strip()), 'unknown'
            )
        match = re.search(r'(?m)^\s*##### Command Line:\s*(.+)$', text)
        if not match:
            match = re.search(r'(?m)^\s*Command Line:\s*(.+)$', text)
        if match:
            command = match[1]
        match = re.search(r'--soloUMIlen\s+(\d+)\b', command)
        if match:
            observed_umi_length = int(match[1])
        match = re.search(r'--soloStrand\s+(Forward|Reverse|Unstranded)', command)
        if match:
            strand = match[1]
    extra_genes = sum(g not in target_genes for g in source_genes)
    extra_cells = sum(c not in target_cells for c in source_cells)
    bam_path = root / 'Aligned.sortedByCoord.out.bam'
    provenance = dict(
        backend='starsolo',
        sample_id=sample_id,
        run_dir=str(root),
        counts_path=paths['counts'],
        layer_paths=paths,
        velocity_matrix_scope=scope,
        bam=str(bam_path),
        **({'bai': str(bam_path) + '.bai'} if (bam_path.with_name(bam_path.name + '.bai')).is_file() else {}),
        star_version=version,
        version_source=str(log) if version != 'unknown' else 'unknown',
        command=command,
        protocol=chemistry,
        strand=strand,
        filtered_cells=len(cells),
        filtered_genes=len(genes),
        extra_velocity_cell_count=extra_cells,
        extra_velocity_gene_count=extra_genes,
        obs_barcode_suffix_added_cells=int(sum(suffixed)),
    )
    if observed_umi_length is not None:
        provenance['observed_umi_length'] = observed_umi_length
    sources = {}
    for key in ('X', 'layer:counts', 'layer:spliced', 'layer:unspliced', 'layer:ambiguous'):
        definition = (
            'STARsolo Gene filtered gene-expression counts'
            if key in ('X', 'layer:counts')
            else 'STARsolo Velocyto ' + scope + ' ' + key.split(':')[1] + ' counts'
        )
        sources[key] = dict(
            kind='counts', origin='STARsolo', backend='starsolo', counting_definition=definition
        )
    _registry.update_root(a, {
        'schema_version': _registry.SCHEMA_VERSION,
        _registry.DEFAULTS: {'source': 'layer:counts'},
        _registry.SOURCES: sources,
        _registry.FASTQ_WORKFLOW: provenance,
    })
    obj = sctidy_object(a, validate='strict')
    if dest is not None:
        from sctidy.fastq.omics_workflow import _private_write_h5ad

        _private_write_h5ad(a, dest, overwrite=overwrite)
    return obj
