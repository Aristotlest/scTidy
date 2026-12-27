"""Offline update of outdated gene symbols (previous/alias -> current) before a cross-study join."""
from collections import Counter
from collections.abc import Mapping
from functools import lru_cache
import gzip
from importlib import resources
from typing import Any

import numpy as np

from sctidy.core._boundary import sctidy_io
from sctidy.core._species import resolve_species
from sctidy.core import _registry

_RECORD = 'gene_symbol_update'
_COLUMN = 'original_symbol'
_EXAMPLES = 5


@lru_cache(maxsize=2)
def _alias_table(species):
    """({alias: (current symbols, ...)}, header) from the built-in gene_aliases_<species>.tsv.gz."""
    path = resources.files('sctidy.core') / f'gene_aliases_{species}.tsv.gz'
    header, table = {}, {}
    with path.open('rb') as raw, gzip.open(raw, 'rt', encoding='utf-8') as handle:
        for line in handle:
            line = line.rstrip('\n')
            if line.startswith('# '):
                key, _, value = line[2:].partition(': ')
                header[key] = value
            elif line and line != 'alias\tsymbols':
                alias, symbols = line.split('\t')
                table[alias] = tuple(symbols.split(';'))
    return table, header


def _plan(names, species):
    """(renames {old: new}, ambiguous names, names whose current symbol is taken) for var_names."""
    table, _ = _alias_table(species)
    present = set(names)
    single, ambiguous = {}, []
    for name in names:
        targets = table.get(name)
        if targets is None:
            continue
        if len(targets) > 1:
            ambiguous.append(name)
        else:
            single[name] = targets[0]
    shared = Counter(single.values())
    renames, taken = {}, []
    for name, target in single.items():
        # Current symbols are never renamed, so a target already present stays present.
        if target in present or shared[target] > 1:
            taken.append(name)
        else:
            renames[name] = target
    return renames, ambiguous, taken


def _message(label, renames, ambiguous, taken, source, names):
    from sctidy.core.gene_annotation_db import _ENSEMBL_ID
    head = f'update_gene_symbols{label}: '
    if renames:
        examples = ', '.join(f'{a} -> {b}' for a, b in list(renames.items())[:_EXAMPLES])
        more = ', ...' if len(renames) > _EXAMPLES else ''
        text = f'{len(renames)} outdated symbols renamed to current {source} symbols ({examples}{more})'
    else:
        text = f'no outdated symbols found ({source})'
    if ambiguous or taken:
        text += (f'; kept {len(ambiguous)} aliases of several genes and {len(taken)} whose current '
                 f"symbol is already present or shared (uns['sctidy']['{_RECORD}'])")
    if len(names) and np.mean([bool(_ENSEMBL_ID.match(str(n))) for n in names]) > .5:
        text += '; most var_names are Ensembl IDs, convert them first with convert_gene_ids_to_symbol'
    return head + text


def _update_one(adata, species, reference_policy, label):
    import anndata as ad
    from sctidy.core.gene_annotation_db import _commit_var_names, _feature_reference_paths
    from sctidy.core.single_cell import _shared_copy

    if not isinstance(adata, ad.AnnData):
        raise TypeError('data must be an AnnData, sctidy_object or a mapping of them')
    if adata.isbacked:
        raise ValueError('backed AnnData is unsupported; call .to_memory() explicitly')
    names = adata.var_names
    if not names.is_unique:
        raise ValueError('var_names must be unique; call var_names_make_unique() first')
    species = resolve_species(species, adata, caller='update_gene_symbols')
    renames, ambiguous, taken = _plan(names.astype(str), species)
    _, header = _alias_table(species)
    if renames:
        paths = _feature_reference_paths(adata.uns, set(renames))
        if reference_policy == 'error' and paths:
            raise ValueError('existing uns feature references: ' + '; '.join(paths) +
                             "; explicitly select reference_policy='preserve' to retain old references")
    print(_message(label, renames, ambiguous, taken, header['source'], names))
    target = _shared_copy(adata)                          # matrices shared read-only
    root = dict(_registry.root(target))
    previous = root.get(_RECORD, {})
    old = np.asarray(previous.get('original', []), dtype=str)
    new = np.asarray(previous.get('updated', []), dtype=str)
    root[_RECORD] = {
        'source': header['source'], 'gene_source_date': header['gene_source_date'],
        'species': species, 'reference_policy': reference_policy,
        'original': np.concatenate([old, np.asarray(list(renames), dtype=str)]),
        'updated': np.concatenate([new, np.asarray(list(renames.values()), dtype=str)]),
        'kept_ambiguous': np.asarray(ambiguous, dtype=str),
        'kept_target_present': np.asarray(taken, dtype=str),
    }
    uns = dict(target.uns)
    uns[_registry.ROOT] = root
    if not renames:
        target.uns = uns
        return target
    original = [str(n) for n in names]
    if _COLUMN in target.var.columns:                     # keep the name before any earlier update
        earlier = target.var[_COLUMN]
        original = [e if isinstance(e, str) and e else o for e, o in zip(earlier, original)]
    _commit_var_names(target, [renames.get(n, n) for n in names.astype(str)],
                      {_COLUMN: original}, uns)
    return target


@sctidy_io
def update_gene_symbols(data, *, species=None, reference_policy='error') -> Any:
    """Rename outdated gene symbols (previous or alias symbols) in var_names to current symbols.

    Run it on each study before a cross-study join on symbols. Offline: uses the built-in alias
    table of the same OrgDb release as the annotation databases (NCBI Gene aliases, HGNC/MGI
    previous and alias symbols included). Only safe one-to-one renames are made: a name that is a
    current symbol is never changed, an alias of several genes is kept, and an alias whose current
    symbol is already present (or shared with another alias in the data) is kept. Expression values
    and ``raw`` are unchanged; ``var['original_symbol']`` keeps the old names and
    ``uns['sctidy']['gene_symbol_update']`` records the renames and kept aliases. Prints one line per
    object.

    Parameters
    ----------
    data : required
        ``AnnData`` or ``sctidy_object`` with symbols as ``var_names``, or a mapping of them (each
        updated on its own).
    species : default None
        ``'human'`` or ``'mouse'``; ``None`` uses the species recorded on each object (or its
        Ensembl gene IDs) and raises when it is unknown.
    reference_policy : default 'error'
        ``'error'`` raises if ``uns`` contains references to names that would change;
        ``'preserve'`` keeps them unchanged (recorded, not migrated).

    Returns
    -------
    ``sctidy_object`` with updated ``var_names`` (AnnData input is returned wrapped); a mapping
    gives a dict of them in input order.

    Examples
    --------
    >>> from sctidy.core.gene_symbol_update import update_gene_symbols
    >>> samples = update_gene_symbols(samples, species='human')
    """
    if not isinstance(reference_policy, str) or reference_policy not in ('error', 'preserve'):
        raise ValueError("reference_policy must be 'error' or 'preserve'")
    if isinstance(data, Mapping):
        return {name: _update_one(obj, species, reference_policy, f' [{name}]')
                for name, obj in data.items()}
    return _update_one(data, species, reference_policy, '')
