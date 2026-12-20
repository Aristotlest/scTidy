"""NicheNet v2 prior models: one-time download/conversion and loading.

The prior (ligand-target regulatory potential matrix, ligand-receptor network
and weighted signaling/gene-regulatory networks) is published by Browaeys et
al. on Zenodo (DOI 10.5281/zenodo.7074291, CC-BY 4.0) as R ``.rds`` files.
scTidy never redistributes it. :func:`download_nichenet_prior` fetches the
three files of one species from Zenodo (or takes them from a local
``source_dir``), verifies their MD5 against the published ``MD5SUMS``,
converts them once with a pure-Python rds reader to a single HDF5 file and
writes a JSON manifest (DOI, source files and MD5, converted SHA-256,
conversion time, scTidy version). :func:`load_nichenet_prior` reads that HDF5
file back. ``h5py`` is imported lazily.

Cache directory: explicit ``cache_dir`` argument, else ``$SCTIDY_NICHENET_DIR``,
else ``~/.cache/sctidy/nichenet``.
"""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np
import pandas as pd

from sctidy.core._species import check_species
from sctidy.core._threads import single_threaded
from sctidy.core._boundary import sctidy_io

ZENODO_RECORD = '7074291'
ZENODO_DOI = '10.5281/zenodo.7074291'
PRIOR_LICENSE = 'CC-BY-4.0'
CACHE_ENV = 'SCTIDY_NICHENET_DIR'
_URL = 'https://zenodo.org/records/' + ZENODO_RECORD + '/files/{name}?download=1'
_FORMAT = 'sctidy-nichenet-prior'
_FORMAT_VERSION = 1
_CONNECT_TIMEOUT = 30
_READ_TIMEOUT = 300

# Copied from the MD5SUMS file of Zenodo record 7074291 (NicheNet v2 models).
SOURCE_FILES = {
    'human': {
        'ligand_target_matrix': ('ligand_target_matrix_nsga2r_final.rds',
                                 'b09606b04b2d4490418d9028c0e58b9f'),
        'lr_network': ('lr_network_human_21122021.rds', '2a155f81e9ffffd5d5e709fe66bcc465'),
        'weighted_networks': ('weighted_networks_nsga2r_final.rds',
                              '80014dee22df42e98d1c608731c685b5'),
    },
    'mouse': {
        'ligand_target_matrix': ('ligand_target_matrix_nsga2r_final_mouse.rds',
                                 'ac80d846fe0bfc4879a5b52ca85ffeb9'),
        'lr_network': ('lr_network_mouse_21122021.rds', 'cf33ee8b6bf84bdf2d11cab9c8f94b9e'),
        'weighted_networks': ('weighted_networks_nsga2r_final_mouse.rds',
                              '6620b465a566a9e556ee0f49f5f19cfa'),
    },
}


def _cache_dir(cache_dir):
    """Resolve the NicheNet conversion output cache directory.

    When cache_dir is explicitly given or $SCTIDY_NICHENET_DIR is set, that
    directory serves as both the resource-layer cache root (for original .rds
    files in nichenet_prior/<version>/) and the conversion output directory
    (for nichenet_v2_<species>.h5/.json).

    When neither is set, converted files go to ~/.cache/sctidy/nichenet and
    the resource layer uses its own default cache root (~/.cache/sctidy).
    """
    if cache_dir is not None:
        if not isinstance(cache_dir, (str, os.PathLike)) or not str(cache_dir).strip():
            raise ValueError('cache_dir must be a path')
        return Path(cache_dir).expanduser()
    env = os.environ.get(CACHE_ENV, '').strip()
    if env:
        return Path(env).expanduser()
    return Path.home() / '.cache' / 'sctidy' / 'nichenet'


def _paths(directory, species):
    return directory / f'nichenet_v2_{species}.h5', directory / f'nichenet_v2_{species}.json'


def _digest(path, algorithm):
    digest = hashlib.new(algorithm)
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 22), b''):
            digest.update(block)
    return digest.hexdigest()


def _download(url, destination):
    """Stream ``url`` to ``destination`` (HTTPS, explicit timeouts); raise on HTTP errors."""
    import urllib.request
    request = urllib.request.Request(url, headers={'User-Agent': 'sctidy'})
    with urllib.request.urlopen(request, timeout=_CONNECT_TIMEOUT) as response, \
            open(destination, 'wb') as out:
        if getattr(response, 'fp', None) is not None and hasattr(response.fp, 'raw'):
            try:
                response.fp.raw._sock.settimeout(_READ_TIMEOUT)
            except AttributeError:
                pass
        shutil.copyfileobj(response, out, length=1 << 22)


def _string_dataset(group, name, values, h5py):
    values = np.asarray(values, dtype=object)
    missing = np.array([v is None for v in values], dtype=bool)
    data = np.array(['' if v is None else v for v in values], dtype=object)
    group.create_dataset(name, data=data, dtype=h5py.string_dtype('utf-8'))
    if missing.any():
        group.create_dataset(name + '__na', data=missing)


def _coded_strings(group, name, values, h5py):
    values = np.asarray(values, dtype=object)
    if any(v is None for v in values):
        raise ValueError(f'unexpected NA in network column {name!r}')
    codes, categories = pd.factorize(values, sort=False)
    sub = group.create_group(name)
    sub.create_dataset('categories', data=np.asarray(categories, dtype=object),
                       dtype=h5py.string_dtype('utf-8'))
    sub.create_dataset('codes', data=codes.astype(np.int32), compression='gzip',
                       compression_opts=4, shuffle=True)


def _read_strings(group, name):
    data = group[name].asstr()[...].astype(object)
    if name + '__na' in group:
        data[group[name + '__na'][...]] = None
    return data


def _read_coded(group, name):
    sub = group[name]
    categories = sub['categories'].asstr()[...].astype(object)
    return categories[sub['codes'][...]]


def _frame_columns(obj, required, what):
    from sctidy.io._rds_reader import STRSXP, REALSXP, INTSXP, VECSXP
    if obj is None or obj.sexptype != VECSXP or 'data.frame' not in obj.r_class:
        raise ValueError(f'{what}: expected an R data.frame/tibble')
    names = list(obj.attr('names').value)
    if any(col not in names for col in required):
        raise ValueError(f'{what}: missing columns {[c for c in required if c not in names]}')
    columns = {}
    for name, column in zip(names, obj.value):
        if column.sexptype not in (STRSXP, REALSXP, INTSXP):
            raise ValueError(f'{what}: column {name!r} has unsupported type {column.type_name}')
        columns[name] = column
    return names, columns


def _convert(paths, destination, h5py):
    """Read the three rds files and write one HDF5 file; return shape summary."""
    from sctidy.io._rds_reader import read_rds, REALSXP, STRSXP, VECSXP
    shapes = {}
    with h5py.File(destination, 'w') as h5:
        h5.attrs['format'] = _FORMAT
        h5.attrs['format_version'] = _FORMAT_VERSION
        matrix = read_rds(paths['ligand_target_matrix'])
        dim, dimnames = matrix.attr('dim'), matrix.attr('dimnames')
        if (matrix.sexptype != REALSXP or dim is None or len(dim.value) != 2
                or dimnames is None or any(x is None for x in dimnames.value)):
            raise ValueError('ligand_target_matrix: expected a double matrix with dimnames')
        n_genes, n_ligands = (int(x) for x in dim.value)
        genes, ligands = (list(x.value) for x in dimnames.value)
        group = h5.create_group('ligand_target_matrix')
        # R stores column-major: the flat vector is ligand-major (ligands x genes, C order).
        group.create_dataset('values_by_ligand', data=matrix.value.reshape(n_ligands, n_genes),
                             chunks=(1, n_genes), compression='gzip', compression_opts=4,
                             shuffle=True)
        _string_dataset(group, 'genes', genes, h5py)
        _string_dataset(group, 'ligands', ligands, h5py)
        shapes['ligand_target_matrix'] = [n_genes, n_ligands]
        del matrix

        network = read_rds(paths['lr_network'])
        names, columns = _frame_columns(network, ('from', 'to'), 'lr_network')
        group = h5.create_group('lr_network')
        group.attrs['columns'] = json.dumps(names)
        for name in names:
            column = columns[name]
            if column.sexptype == STRSXP:
                _string_dataset(group, name, column.value, h5py)
            else:
                raise ValueError(f'lr_network: column {name!r} is not character')
        shapes['lr_network'] = [len(columns['from'].value), len(names)]

        weighted = read_rds(paths['weighted_networks'])
        if weighted.sexptype != VECSXP or weighted.attr('names') is None:
            raise ValueError('weighted_networks: expected a named R list')
        parts = dict(zip(weighted.attr('names').value, weighted.value))
        if set(parts) != {'lr_sig', 'gr'}:
            raise ValueError(f'weighted_networks: expected elements lr_sig and gr, got {sorted(parts)}')
        group = h5.create_group('weighted_networks')
        for key in ('lr_sig', 'gr'):
            names, columns = _frame_columns(parts[key], ('from', 'to', 'weight'),
                                            f'weighted_networks${key}')
            if names != ['from', 'to', 'weight'] or columns['weight'].sexptype != REALSXP:
                raise ValueError(f'weighted_networks${key}: expected columns from, to, weight (double)')
            sub = group.create_group(key)
            _coded_strings(sub, 'from', columns['from'].value, h5py)
            _coded_strings(sub, 'to', columns['to'].value, h5py)
            sub.create_dataset('weight', data=columns['weight'].value, compression='gzip',
                               compression_opts=4, shuffle=True)
            shapes[key] = [len(columns['weight'].value), 3]
    return shapes


@sctidy_io
@single_threaded
def download_nichenet_prior(*, species, cache_dir=None, source_dir=None, overwrite=False):
    """Fetch, verify and convert the NicheNet v2 prior of one species (run once).

    ``source_dir`` takes the three published ``.rds`` files from a local
    directory instead of downloading them from Zenodo record 7074291. When
    ``source_dir=None``, this function calls
    :func:`sctidy.resources.fetch_resource('nichenet_prior', species=...)` to
    download and verify the files via the unified resource layer. Every file
    must match the MD5 published in the record's ``MD5SUMS``; a mismatch
    raises ``ValueError`` and nothing is converted. Downloads go to a temporary
    directory inside the cache and are removed after conversion; files in
    ``source_dir`` are never modified. An existing conversion is kept unless
    ``overwrite=True``.

    **Cache directory behavior**: converted output (``nichenet_v2_<species>.h5``
    and ``.json``) uses the directory resolved by: explicit ``cache_dir``,
    ``$SCTIDY_NICHENET_DIR``, or ``~/.cache/sctidy/nichenet``. Original ``.rds``
    files fetched via the resource layer are cached in
    ``<cache_dir>/nichenet_prior/7074291/`` when an explicit ``cache_dir`` or
    ``$SCTIDY_NICHENET_DIR`` is given; otherwise the resource layer's default
    cache root (``~/.cache/sctidy``) is used.

    Returns the manifest dict (also written as ``nichenet_v2_<species>.json``
    next to ``nichenet_v2_<species>.h5``). The data are CC-BY 4.0; cite
    Browaeys et al. 2020 (Nat Methods 17:159-162) and the Zenodo DOI.

    Parameters
    ----------
    species : required
        ``'human'`` or ``'mouse'``.
    cache_dir : default None
        Directory for the converted files (created if missing); ``None`` uses
        ``$SCTIDY_NICHENET_DIR`` or ``~/.cache/sctidy/nichenet``.
    source_dir : default None
        Optional local directory containing the published ``.rds`` files; when given, nothing is
        downloaded.
    overwrite : default False
        Strict bool; ``False`` returns the existing manifest if a conversion already exists,
        ``True`` reconverts.

    Returns
    -------
    ``dict`` manifest with keys ``format``, ``format_version``, ``species``, ``doi``,
    ``zenodo_record``, ``license``, ``source``, ``source_files``, ``converted_file``,
    ``converted_sha256``, ``converted_at``, ``sctidy_version``, ``shapes``, ``citation``,
    and resource-layer provenance (``resource_id``, ``resource_version``, ``source_paths``).

    Examples
    --------
    >>> from sctidy.communication.nichenet_prior import download_nichenet_prior
    >>> manifest = download_nichenet_prior(species='human', cache_dir='nichenet_cache')
    >>> # Equivalent resource-layer call:
    >>> # from sctidy.resources import fetch_resource
    >>> # fetch_resource('nichenet_prior', species='human', cache_dir='nichenet_cache')
    """
    species = check_species(species)
    if type(overwrite) is not bool:
        raise TypeError('overwrite must be bool')
    directory = _cache_dir(cache_dir)
    h5_path, manifest_path = _paths(directory, species)
    if h5_path.exists() and manifest_path.exists() and not overwrite:
        return json.loads(manifest_path.read_text())
    try:
        import h5py
    except ImportError as exc:      # pragma: no cover - h5py ships with anndata
        raise ImportError('download_nichenet_prior requires h5py') from exc
    directory.mkdir(parents=True, exist_ok=True)
    files = SOURCE_FILES[species]
    workdir = None
    try:
        if source_dir is not None:
            base = Path(source_dir).expanduser()
            if not base.is_dir():
                raise FileNotFoundError(f'source_dir {base} is not a directory')
            paths = {role: base / name for role, (name, _) in files.items()}
            missing = [str(p.name) for p in paths.values() if not p.is_file()]
            if missing:
                raise FileNotFoundError(f'source_dir lacks NicheNet files: {", ".join(missing)}')
        else:
            # Fetch via resource layer
            from sctidy.resources import fetch_resource, OfflineError
            resource_cache_dir = None
            # When explicit cache_dir or env is set, use it as the resource cache root.
            # Otherwise let the resource layer use its own default.
            if cache_dir is not None or os.environ.get(CACHE_ENV, '').strip():
                resource_cache_dir = directory
            try:
                resource_root = fetch_resource('nichenet_prior', species=species,
                                               cache_dir=resource_cache_dir, verify=True, force=False)
            except OfflineError:
                raise
            # resource_root is <cache>/nichenet_prior/<version>/; list the 3 rds files
            rds_files = list(resource_root.glob('*.rds'))
            if len(rds_files) != 3:
                raise ValueError(f'Expected 3 .rds files in {resource_root}, got {len(rds_files)}')
            paths = {}
            for role, (name, _) in files.items():
                found = [p for p in rds_files if p.name == name]
                if not found:
                    raise FileNotFoundError(f'Resource layer did not return {name}')
                paths[role] = found[0]
        sources = []
        for role, (name, expected) in files.items():
            observed = _digest(paths[role], 'md5')
            if observed != expected:
                raise ValueError(f'MD5 mismatch for {name}: expected {expected} (Zenodo '
                                 f'{ZENODO_DOI} MD5SUMS), got {observed}; refusing to convert')
            sources.append({'role': role, 'file': name, 'md5': observed})
        handle, temporary = tempfile.mkstemp(suffix='.h5.part', dir=directory)
        os.close(handle)
        umask = os.umask(0)
        os.umask(umask)
        os.chmod(temporary, 0o666 & ~umask)
        try:
            shapes = _convert(paths, temporary, h5py)
            os.replace(temporary, h5_path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
    finally:
        if workdir is not None:
            shutil.rmtree(workdir, ignore_errors=True)
    from sctidy import __version__
    manifest = {
        'format': _FORMAT, 'format_version': _FORMAT_VERSION, 'species': species,
        'doi': ZENODO_DOI, 'zenodo_record': ZENODO_RECORD, 'license': PRIOR_LICENSE,
        'source': 'local source_dir' if source_dir is not None else 'resource_layer',
        'source_files': sources, 'converted_file': h5_path.name,
        'converted_sha256': _digest(h5_path, 'sha256'),
        'converted_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'sctidy_version': __version__, 'shapes': shapes,
        'citation': 'Browaeys R, Saelens W, Saeys Y. NicheNet: modeling intercellular '
                    'communication by linking ligands to target genes. Nat Methods '
                    '17, 159-162 (2020).',
        'resource_id': 'nichenet_prior' if source_dir is None else None,
        'resource_version': ZENODO_RECORD if source_dir is None else None,
        'source_paths': {role: str(paths[role]) for role in paths},
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    return manifest


@sctidy_io
@single_threaded
def load_nichenet_prior(*, species, cache_dir=None):
    """Load a converted NicheNet v2 prior.

    Returns ``{'ligand_target_matrix': DataFrame (genes x ligands),
    'lr_network': DataFrame (from, to, database, source), 'weighted_networks':
    {'lr_sig': DataFrame, 'gr': DataFrame} (from, to, weight), 'manifest':
    dict}``. The HDF5 file must match the SHA-256 in its manifest. When no
    conversion exists, the error explains how to run
    :func:`download_nichenet_prior` or the equivalent resource-layer call; nothing is
    downloaded implicitly.

    Parameters
    ----------
    species : required
        ``'human'`` or ``'mouse'``.
    cache_dir : default None
        Directory holding the conversion; ``None`` uses ``$SCTIDY_NICHENET_DIR`` or
        ``~/.cache/sctidy/nichenet``.

    Returns
    -------
    ``dict`` with keys ``ligand_target_matrix`` (``pandas.DataFrame``, genes x ligands),
    ``lr_network`` (``pandas.DataFrame`` with ``from``, ``to``, ``database``, ``source``),
    ``weighted_networks`` (dict with ``lr_sig`` and ``gr`` DataFrames of ``from``, ``to``,
    ``weight``) and ``manifest`` (dict).

    Examples
    --------
    >>> from sctidy.communication.nichenet_prior import load_nichenet_prior
    >>> prior = load_nichenet_prior(species='human', cache_dir='nichenet_cache')
    """
    species = check_species(species)
    directory = _cache_dir(cache_dir)
    h5_path, manifest_path = _paths(directory, species)
    if not h5_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError(
            f"NicheNet v2 prior for species={species!r} not found in {directory} (expected "
            f"{h5_path.name} and {manifest_path.name}; cache lookup: cache_dir argument, then "
            f"${CACHE_ENV}, then ~/.cache/sctidy/nichenet). Run once: "
            f"from sctidy.communication.nichenet_prior import download_nichenet_prior; "
            f"download_nichenet_prior(species={species!r}) to convert, or equivalently: "
            f"from sctidy.resources import fetch_resource; "
            f"fetch_resource('nichenet_prior', species={species!r})")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get('format') != _FORMAT or manifest.get('species') != species:
        raise ValueError(f'{manifest_path.name} is not a NicheNet prior manifest for {species!r}')
    observed = _digest(h5_path, 'sha256')
    if observed != manifest.get('converted_sha256'):
        raise ValueError(f'{h5_path.name} does not match the SHA-256 in {manifest_path.name}; '
                         're-run download_nichenet_prior(overwrite=True)')
    import h5py
    with h5py.File(h5_path, 'r') as h5:
        group = h5['ligand_target_matrix']
        values = group['values_by_ligand'][...]
        genes = _read_strings(group, 'genes')
        ligands = _read_strings(group, 'ligands')
        matrix = pd.DataFrame(values.T, index=pd.Index(genes, dtype=object),
                              columns=pd.Index(ligands, dtype=object), copy=False)
        group = h5['lr_network']
        names = json.loads(group.attrs['columns'])
        lr_network = pd.DataFrame({name: _read_strings(group, name) for name in names})
        weighted = {}
        for key in ('lr_sig', 'gr'):
            sub = h5['weighted_networks'][key]
            weighted[key] = pd.DataFrame({'from': _read_coded(sub, 'from'),
                                          'to': _read_coded(sub, 'to'),
                                          'weight': sub['weight'][...]})
    return {'ligand_target_matrix': matrix, 'lr_network': lr_network,
            'weighted_networks': weighted, 'manifest': manifest}
