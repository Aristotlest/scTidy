"""Main-var feature annotation from the delivered internal SQLite database only."""
import re
from copy import deepcopy

import anndata as ad
import numpy as np
import pandas as pd
from sctidy.core.single_cell import _validate, _ids, _detach_target_metadata, _shared_copy
from sctidy.core._api_utils import is_name_sequence
from sctidy._utils.tidy_table import _copy_metadata
from sctidy.core._species import DEFAULT_SPECIES, resolve_species
from sctidy.core._threads import single_threaded
from sctidy._utils.typing import Data
from sctidy.core._adata_utils import _memory_only

_OUTPUTS = ('gene_symbol', 'gene_label', 'qc_mt', 'qc_ribo', 'qc_hb')
_RULES_VERSION = 'symbol-heuristics-2'
_REGEX = {
    'human': {
        'mt': '^MT-',
        'ribo': r'^(?:RP[SL][0-9]+(?:A(?:L)?|B|C|D)?|RPLP[0-2]|RPSA)$',
    },
    'mouse': {
        'mt': '^mt-',
        'ribo': r'^(?:Rp[sl][0-9]+(?:a(?:l)?|b|c|d)?|Rplp[0-2]|Rpsa)$',
    },
}
_HB = {
    'human': ['HBA1', 'HBA2', 'HBB', 'HBD', 'HBE1', 'HBG1', 'HBG2', 'HBM', 'HBQ1', 'HBZ'],
    'mouse': ['Hba-a1', 'Hba-a2', 'Hbb-bs', 'Hbb-bt', 'Hbb-b1', 'Hbb-b2', 'Hbb-y', 'Hbb-bh1', 'Hbb-bh2', 'Hbz', 'Hba-x', 'Hbq1'],
}


def _symbols(values):
    result = []
    for value in values:
        if isinstance(value, str):
            if not value.strip():
                raise ValueError('symbols must be nonblank strings or NA')
            result.append(value)
        elif pd.api.types.is_scalar(value) and pd.isna(value):
            result.append(np.nan)
        else:
            raise ValueError('symbols must be nonblank strings or NA')
    return np.array(result, dtype=object)


def _custom_sets(value, ids):
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise TypeError('qc_feature_sets must be a dict')
    result = {}
    for key, items in value.items():
        if key not in ('mt', 'ribo', 'hb'):
            raise ValueError('qc_feature_sets keys must be mt/ribo/hb')
        if not is_name_sequence(items):
            raise TypeError('custom feature IDs must be a sequence, not a string')
        selected = _ids(items, 'custom feature IDs')
        if not selected.isin(ids).all():
            raise ValueError('unknown feature ID in qc_feature_sets')
        result[key] = selected.tolist()
    return result


@single_threaded
def annotate_sc_features(data: Data, *, species=DEFAULT_SPECIES, from_type='auto', strip_ensembl_version=True,
                         qc_feature_sets=None, overwrite=False, inplace=False) -> Data:
    """Annotate original feature IDs using only the internal species SQLite snapshot.

    Return the same type; expression, IDs and raw annotation remain untouched.
    All ordinary validation and candidate construction precede inplace commit.

    Parameters
    ----------
    data : required
        In-memory AnnData or sctidy_object (same type returned).
    species : default DEFAULT_SPECIES
        ``'human'`` or ``'mouse'``; when omitted, defaults to human and warns if features look
        mouse-like.
    from_type : default 'auto'
        Input ID type: ``'auto'``, ``'ENSEMBL'``, ``'ENTREZID'`` or ``'SYMBOL'``.
    strip_ensembl_version : default True
        Bool; look up Ensembl IDs without their ``.N`` version suffix (``ENSG00000129824.16`` ->
        ``ENSG00000129824``); the original IDs are kept. ``False`` only for exact versioned lookup.
    qc_feature_sets : default None
        Optional dict with keys among ``'mt'``, ``'ribo'``, ``'hb'``, each a sequence of existing
        feature IDs that replaces the symbol rule for that flag.
    overwrite : default False
        Allow replacing existing annotation columns and record.
    inplace : default False
        Modify and return ``data`` instead of a copy.

    Returns
    -------
    Object of the input type with var columns ``gene_symbol`` (categorical, NA when unmapped or
    ambiguous), ``gene_label``, and float flags ``qc_mt``, ``qc_ribo``, ``qc_hb`` (NaN when no
    symbol), plus a record in ``uns['sctidy']['feature_annotation']``.

    Examples
    --------
    >>> from sctidy.pp.features import annotate_sc_features
    >>> adata = annotate_sc_features(adata, species='human', from_type='SYMBOL')
    """
    from sctidy.core.tidy_object import sctidy_object
    for name, value in (('overwrite', overwrite), ('inplace', inplace), ('strip_ensembl_version', strip_ensembl_version)):
        if not isinstance(value, bool):
            raise TypeError(f'{name} must be bool')
    if not isinstance(from_type, str) or from_type not in ('auto', 'ENSEMBL', 'ENTREZID', 'SYMBOL'):
        raise ValueError('from_type must be auto/ENSEMBL/ENTREZID/SYMBOL')
    wrapper = isinstance(data, sctidy_object)
    a = data.adata if wrapper else data
    if not isinstance(a, ad.AnnData):
        raise TypeError('data must be AnnData or sctidy_object')
    species = resolve_species(species, a.var_names, caller='annotate_sc_features')
    _memory_only(a)
    if a.is_view and inplace:
        raise ValueError('view inplace writes rejected; use inplace=False')
    _validate(a)
    root = a.uns.get('sctidy', {})
    if not isinstance(root, dict):
        raise ValueError("uns['sctidy'] must be a dict")
    if 'feature_annotation' in root and not isinstance(root['feature_annotation'], dict):
        raise ValueError('feature_annotation must be a dict')
    if not overwrite and (any(c in a.var for c in _OUTPUTS) or 'feature_annotation' in root):
        raise ValueError('feature annotation output exists; use overwrite=True')
    custom = _custom_sets(qc_feature_sets, a.var_names)
    from sctidy.core.gene_annotation_db import convert_gene_ids
    annotation = convert_gene_ids(list(a.var_names), species=species,
                                from_type=from_type, strip_ensembl_version=strip_ensembl_version)
    # Query preserves all candidates, including normalization collisions.
    candidate_map = {}
    for identifier, symbol in zip(annotation.index, _symbols(annotation['gene_symbol'])):
        candidates = candidate_map.setdefault(identifier, [])
        if pd.notna(symbol) and symbol not in candidates:
            candidates.append(symbol)
    per_feature = [candidate_map.get(identifier, []) for identifier in a.var_names]
    symbols = np.array([values[0] if len(values) == 1 else np.nan
                        for values in per_feature], dtype=object)
    # Count feature identities independently, including ambiguous candidate edges.
    uses = {}
    for feature_i, candidates in enumerate(per_feature):
        for candidate in candidates:
            uses.setdefault(candidate, set()).add(feature_i)
    labels = np.empty(a.n_vars, dtype=object)
    for i, candidates in enumerate(per_feature):
        if not candidates:
            labels[i] = a.var_names[i]
        elif len(candidates) > 1 or any(len(uses[s]) > 1 for s in candidates):
            labels[i] = ';'.join(f'{a.var_names[i]}_{s}' for s in candidates)
        else:
            labels[i] = candidates[0]
    flags, rules = {}, {}
    known = pd.notna(symbols)
    for key in ('mt', 'ribo', 'hb'):
        if key in custom:
            flags[key] = a.var_names.isin(custom[key]).astype(np.float64)
            rules[key] = {'kind': 'custom_ids', 'ids': list(custom[key])}
        else:
            values = np.full(a.n_vars, np.nan, dtype=np.float64)
            if key == 'hb':
                values[known] = [float(s in _HB[species]) for s in symbols[known]]
                rules[key] = {'kind': 'symbol_list', 'symbols': list(_HB[species])}
            else:
                regex = _REGEX[species][key]
                values[known] = [float(re.search(regex, s) is not None) for s in symbols[known]]
                rules[key] = {'kind': 'symbol_regex', 'regex': regex}
            flags[key] = values
    record = {
        'input_kind': 'sqlite', 'source': annotation.attrs['annotation_source'],
        'annotation_db': annotation.attrs['db_path'],
        'from_type': from_type, 'strip_ensembl_version': strip_ensembl_version,
        'species': species, 'db_species': annotation.attrs['species'],
        'source_version': annotation.attrs['source_version'], 'taxid': annotation.attrs['taxid'],
        'source_metadata': annotation.attrs['source_metadata'], 'source_stat': annotation.attrs['source_stat'],
        'rules_version': _RULES_VERSION, 'qc_rules': rules,
        'annotated': int(known.sum()), 'unmapped': int((~known).sum()),
    }
    # Complete all ordinary validation and build candidates before committing.
    new_var = a.var.copy(deep=True) if inplace else _copy_metadata(a.var)
    # All-unmapped object arrays are not writable by h5py as strings.
    # Categorical storage retains true NA, including an all-missing column.
    new_var['gene_symbol'] = pd.Categorical(symbols)
    new_var['gene_label'] = pd.Series(labels, index=a.var_names, dtype=object)
    for key in ('mt', 'ribo', 'hb'):
        new_var['qc_' + key] = flags[key]
    target = a if inplace else _shared_copy(a)          # matrices shared read-only
    if not inplace:
        target.obs = _copy_metadata(target.obs)
        _detach_target_metadata(target)
    new_root = dict(root) if inplace else deepcopy(target.uns.get('sctidy', {}))
    new_root['feature_annotation'] = record
    target.var = new_var
    target.uns['sctidy'] = new_root
    if inplace:
        return data
    return sctidy_object(target, validate=False) if wrapper else target
