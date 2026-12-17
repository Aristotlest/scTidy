"""Species convention: the user-facing value is exactly 'human' or 'mouse'.

The species belongs to the data. It is recorded once per object, in
``uns['sctidy']['species']``: ``load_samples`` and ``read_sc_object`` record it
from ``species=`` or from the Ensembl gene IDs, and ``set_species`` records it for
any other object. The record survives subsetting, merging (all samples must
agree) and saving.

Functions that read an object resolve the species with :func:`resolve_species`:
an explicit ``species=`` argument, else the recorded species, else the Ensembl
gene-ID prefixes (``ENSG`` human, ``ENSMUSG`` mouse; a deterministic rule, not
a guess from symbol casing), else an error. An explicit value that contradicts
the record or the Ensembl IDs raises; the species is never switched or
assumed.

Result tables carry the species too: marker and DE tables computed from an
object with a recorded species get ``table.attrs['species']``
(:func:`tag_table_species`), and table-consuming functions read it when
``species=None`` (:func:`table_species`; an explicit value that contradicts it
raises, as for objects). Functions that take an ID list have no record to read
and require ``species=``.

Species-dependent rules live in one table (:data:`_INFO`): resource keys (KEGG
'hsa'/'mmu', NCBI taxon IDs, genome builds), the Ensembl gene-ID prefix and the
Seurat-style QC gene patterns.
"""
from collections.abc import Mapping

import pandas as pd

SPECIES = ('human', 'mouse')

_INFO = {
    'human': {'kegg': 'hsa', 'taxon_id': 9606, 'genome_build': 'GRCh38', 'ucsc_build': 'hg38',
              'scientific_name': 'Homo sapiens', 'ensembl_prefix': 'ENSG',
              'mitochondrial_pattern': '^MT-', 'hemoglobin_pattern': '^HB[^P]',
              'ribosomal_pattern': '^RP[SL]'},
    'mouse': {'kegg': 'mmu', 'taxon_id': 10090, 'genome_build': 'GRCm38', 'ucsc_build': 'mm10',
              'scientific_name': 'Mus musculus', 'ensembl_prefix': 'ENSMUSG',
              'mitochondrial_pattern': '^mt-', 'hemoglobin_pattern': '^Hb[^p]',
              'ribosomal_pattern': '^Rp[sl]'},
}

# Common non-conforming spellings and the value to use instead.
_SUGGEST = {
    'hsa': 'human', 'hs': 'human', 'hg38': 'human', 'hg19': 'human', 'grch38': 'human',
    'homo sapiens': 'human', 'homo_sapiens': 'human', '9606': 'human', 'h': 'human',
    'mmu': 'mouse', 'mm': 'mouse', 'mm10': 'mouse', 'mm39': 'mouse', 'grcm38': 'mouse',
    'grcm39': 'mouse', 'mus musculus': 'mouse', 'mus_musculus': 'mouse', '10090': 'mouse',
    'm': 'mouse',
}

# Bare Ensembl gene IDs of any species, with an optional version suffix.
ENSEMBL_GENE_ID = r'^ENS[A-Z]*G\d+(?:\.\d+)?$'
# Var columns holding Ensembl IDs: 10x/Space Ranger features, GTF imports and the IDs kept by
# convert_gene_ids_to_symbol.
_ID_COLUMNS = ('gene_ids', 'gene_id', 'original_id')


def check_species(species, *, param='species'):
    """Validate and return a plain 'human'/'mouse' string."""
    if isinstance(species, str) and str(species) in SPECIES:
        return str(species)
    key = species.strip().lower() if isinstance(species, str) else str(species)
    hint = _SUGGEST.get(key)
    message = f"{param} must be 'human' or 'mouse'; got {species!r}"
    if hint is not None:
        message += f"; use {param}={hint!r}"
    raise ValueError(message)


def species_info(species):
    """KEGG code, NCBI taxon ID and genome builds for a species."""
    return dict(_INFO[check_species(species)])


def kegg_code(species):
    """'hsa' or 'mmu' (also the internal annotation-database key)."""
    return _INFO[check_species(species)]['kegg']


def species_from_code(code):
    """Inverse of :func:`kegg_code` for internal keys ('hsa' -> 'human')."""
    for name, info in _INFO.items():
        if info['kegg'] == code:
            return name
    raise ValueError(f'unknown internal species key {code!r}')


def qc_patterns(species):
    """Seurat ``PercentageFeatureSet`` patterns: (mitochondrial, hemoglobin, ribosomal)."""
    info = _INFO[check_species(species)]
    return info['mitochondrial_pattern'], info['hemoglobin_pattern'], info['ribosomal_pattern']


def mitochondrial_pattern(species):
    """'^MT-' (human) or '^mt-' (mouse)."""
    return _INFO[check_species(species)]['mitochondrial_pattern']


def feature_names(data):
    """var_names of an AnnData/sctidy_object (None for anything else)."""
    adata = _adata(data)
    return getattr(adata, 'var_names', None)


def _adata(data):
    for name in ('_adata', 'adata'):
        value = getattr(data, name, None)
        if value is not None and hasattr(value, 'uns'):
            return value
    return data if hasattr(data, 'uns') and hasattr(data, 'var') else None


def recorded_species(data):
    """Species recorded on an object (``uns['sctidy']['species']``), or None."""
    adata = _adata(data)
    root = adata.uns.get('sctidy') if adata is not None else None
    value = root.get('species') if isinstance(root, Mapping) else None
    return None if value is None else check_species(value, param="uns['sctidy']['species']")


def record_species(adata, species):
    """Write ``species`` to ``uns['sctidy']['species']`` (the uns root is copied, not mutated)."""
    root = adata.uns.get('sctidy')
    root = dict(root) if isinstance(root, Mapping) else {}
    root['species'] = check_species(species)
    adata.uns['sctidy'] = root


def ensembl_species(data, *, caller='species'):
    """Species from Ensembl gene-ID prefixes, or None when there are no human/mouse Ensembl IDs.

    Reads ``var['gene_ids']``/``var['gene_id']``/``var['original_id']`` and ``var_names`` of an object, or
    the values of an ID sequence. Human (``ENSG``) and mouse (``ENSMUSG``) IDs
    together (a combined reference) raise: the species must then be given.
    """
    adata = _adata(data)
    if adata is not None:
        parts = [pd.Index(adata.var_names).astype(str)]
        parts += [pd.Index(adata.var[c].dropna().astype(str)) for c in _ID_COLUMNS if c in adata.var]
        values = pd.Index([]).append(parts) if len(parts) > 1 else parts[0]
    else:
        values = pd.Index([str(x) for x in data])
    found = values.str.extract(r'^(ENSG|ENSMUSG)\d+(?:\.\d+)?$', expand=False).dropna().unique()
    if len(found) > 1:
        raise ValueError(f'{caller}: the gene IDs contain both human (ENSG) and mouse (ENSMUSG) '
                         "Ensembl IDs (a combined reference?); pass species='human' or 'mouse'")
    if len(found) == 0:
        return None
    return 'human' if found[0] == 'ENSG' else 'mouse'


def resolve_species(species, data=None, *, caller, required=True, accepts_species=True):
    """Species of ``data``: explicit argument > recorded > Ensembl gene IDs > error.

    ``species`` is None when the caller omitted it. An explicit value is checked
    against the record and the Ensembl IDs of ``data`` and raises on a
    contradiction. Returns a plain 'human'/'mouse' string; with
    ``required=False`` an unknown species returns None instead of raising.
    ``accepts_species=False`` drops the ``species=`` hint from the error, for
    callers that have no such parameter.
    """
    recorded = recorded_species(data) if data is not None else None
    if species is not None:
        species = check_species(species)
        if recorded is not None and recorded != species:
            raise ValueError(f"{caller}: species={species!r}, but the object is recorded as "
                             f"{recorded!r} (uns['sctidy']['species']); omit species or correct the "
                             "record with set_species")
        try:
            inferred = ensembl_species(data, caller=caller) if data is not None and recorded is None else None
        except ValueError:
            inferred = None         # human and mouse IDs together: the explicit species decides
        if inferred is not None and inferred != species:
            raise ValueError(f"{caller}: species={species!r}, but the Ensembl gene IDs are {inferred} "
                             f"({_INFO[inferred]['ensembl_prefix']}...)")
        return species
    if recorded is not None:
        return recorded
    inferred = ensembl_species(data, caller=caller) if data is not None else None
    if inferred is not None or not required:
        return inferred
    message = (f"{caller}: the species is unknown. Record it once with "
               "set_species(data, 'human' or 'mouse') (load_samples and read_sc_object record it "
               "from species= or the Ensembl gene IDs)")
    raise ValueError(message + (", or pass species='human' or 'mouse'." if accepts_species else '.'))


def tag_table_species(table, data):
    """Copy the species recorded on ``data`` to ``table.attrs['species']``; return ``table``.

    For marker/DE result tables computed from an object. Nothing is written when
    ``data`` records no species (no Ensembl-ID inference here: only a recorded
    species travels with the table).
    """
    species = recorded_species(data)
    if species is not None and isinstance(table, (pd.DataFrame, pd.Series)):
        table.attrs['species'] = species
    return table


def table_species(species, table, *, caller, required=False):
    """``species``, else the species recorded on a result table (``attrs['species']``).

    An explicit value that contradicts ``table.attrs['species']`` raises, as
    :func:`resolve_species` does for an object record. Without either, returns
    None, or raises with ``required=True``.
    """
    attrs = getattr(table, 'attrs', None)
    value = attrs.get('species') if isinstance(attrs, Mapping) else None
    recorded = None if value is None else check_species(value, param="table.attrs['species']")
    if species is not None:
        species = check_species(species)
        if recorded is not None and recorded != species:
            raise ValueError(f"{caller}: species={species!r}, but the table is recorded as "
                             f"{recorded!r} (table.attrs['species']); omit species or pass a "
                             "table of that species")
        return species
    if recorded is None and required:
        raise ValueError(f"{caller}: the species is unknown: the table records none in "
                         "attrs['species'] (marker and DE tables computed from an object with a "
                         "recorded species carry it); pass species='human' or 'mouse'.")
    return recorded


def require_species(species, ids=None, *, caller):
    """Explicit species of a table/ID-input function, checked against Ensembl IDs in ``ids``."""
    return resolve_species(check_species(species), ids, caller=caller)


def samples_species(samples, *, caller):
    """The one species shared by a mapping of samples, or None when none of them has one.

    Each sample resolves as in :func:`resolve_species` without an explicit value
    (record, else Ensembl IDs). Different species raise, and so does a mix of
    samples with and without a species, since the merged object would otherwise
    take a species that some samples never stated.
    """
    found = {name: resolve_species(None, value, caller=f'{caller} (sample {name!r})', required=False)
             for name, value in samples.items()}
    distinct = sorted({v for v in found.values() if v is not None})
    if len(distinct) > 1:
        raise ValueError(f'{caller}: the samples have different species: {found}')
    unknown = [name for name, v in found.items() if v is None]
    if distinct and unknown:
        raise ValueError(f'{caller}: samples {unknown} have no recorded species while the others are '
                         f'{distinct[0]!r}; record it with set_species on every sample')
    return distinct[0] if distinct else None
