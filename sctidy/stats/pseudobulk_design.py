"""Explicit, ID-aligned numeric pseudobulk designs; the native DESeq2 1.54.0
Wald port (method='deseq2') or the native edgeR 5.0.0 quasi-likelihood port
(method='edger_qlf').

Subject fixed effects are not a mixed model or an arbitrary covariance model.
No formula evaluation, shrinkage, automatic row removal, or input writes.
"""
from collections.abc import Mapping
from numbers import Real

import numpy as np
import pandas as pd

from sctidy.stats.differential_expression import (
    _positive,
    _label,
    _method,
    _fit_pseudobulk,
    DE_METHOD_ALIASES,
)
from sctidy._utils.checks import _column, _strings
from sctidy.core.single_cell import _validate, _ids
from sctidy._utils.tidy_table import _metadata_columns as _columns
from sctidy.core._threads import single_threaded
from sctidy.core.history import _record_aliases
from sctidy.core._boundary import sctidy_io
from sctidy.core._species import tag_table_species
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from sctidy.core.tidy_dict import sctidy_dict


def _numeric(frame, label):
    for dtype in frame.dtypes:
        if (not pd.api.types.is_numeric_dtype(dtype) or pd.api.types.is_bool_dtype(dtype)
                or pd.api.types.is_complex_dtype(dtype)):
            raise ValueError(f'{label} must contain real non-bool numeric values')
    values = frame.to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(values).all():
        raise ValueError(f'{label} must be finite and nonmissing')
    return values


def _roles(frame, condition, biological_unit, sample_key, group_key, design_mode):
    if not isinstance(frame, pd.DataFrame):
        raise TypeError('samples must be a pandas.DataFrame')
    _columns(frame)
    names = [condition, biological_unit, sample_key, group_key]
    for name in names:
        _label(name, 'metadata role')
    if len(set(names)) != len(names):
        raise ValueError('condition/biological_unit/sample/group roles must be unique')
    if design_mode not in ('independent', 'subject_fixed_effect'):
        raise ValueError('design_mode must be independent or subject_fixed_effect')
    ids = _ids(_column(frame, sample_key), sample_key)
    if not len(ids):
        raise ValueError('selected group has no samples')
    for name in [condition, biological_unit, group_key]:
        _strings(_column(frame, name), name)
    if frame[group_key].nunique() != 1:
        raise ValueError('samples must contain exactly one selected group')
    if frame[condition].nunique() < 2:
        raise ValueError('at least two observed conditions are required')
    if frame.groupby(condition, observed=True)[biological_unit].nunique().lt(2).any():
        raise ValueError('each condition requires at least 2 independent biological units')
    if design_mode == 'independent':
        if frame[biological_unit].duplicated().any():
            raise ValueError('repeated/technical units require declared subject_fixed_effect mode')
    else:
        if frame.duplicated([biological_unit, condition]).any():
            raise ValueError('technical repeats: multiple samples per biological_unit-condition are unsupported')
        if frame.groupby(biological_unit, observed=True).size().gt(1).sum() < 2:
            raise ValueError('at least 2 repeated independent biological units are required')
    return ids


def _matrix(design, ids):
    if not isinstance(design, pd.DataFrame):
        raise TypeError('design must be a pandas.DataFrame keyed by sample_id')
    index = _ids(design.index, 'design sample IDs')
    _ids(design.columns, 'design columns')
    if not len(design.columns):
        raise ValueError('design has no columns')
    if len(index) != len(ids) or set(index) != set(ids):
        raise ValueError('design sample IDs must match exactly: missing/extra sample IDs')
    aligned = design.loc[ids].copy(deep=True)
    x = _numeric(aligned, 'design')
    if np.linalg.matrix_rank(x) != x.shape[1]:
        raise ValueError('design must be full rank: unidentifiable/confounded columns')
    if len(ids) <= x.shape[1]:
        raise ValueError('design requires residual_df > 0')
    if not np.allclose(x @ np.linalg.lstsq(x, np.ones(len(ids)), rcond=None)[0], 1., rtol=1e-8, atol=1e-8):
        raise ValueError('design column space must contain an intercept')
    return aligned.astype(float), x


def _contrast(contrast, columns):
    if isinstance(contrast, Mapping):
        contrast = pd.Series(dict(contrast))
    if not isinstance(contrast, pd.Series):
        raise TypeError('contrast must be a named numeric Series or dict; no positional vectors')
    keys = _ids(contrast.index, 'contrast names')
    if len(keys) != len(columns) or set(keys) != set(columns):
        raise ValueError('contrast must name every exact design column once (explicit zeros required)')
    vector = _numeric(contrast.reindex(columns).to_frame(), 'contrast').ravel()
    if not np.any(vector):
        raise ValueError('contrast must be nonzero')
    return vector


def _estimable(x, vector):
    # Normalize validation only: rescaling a contrast cannot create estimability.
    target = vector / np.max(np.abs(vector))
    return np.allclose(np.linalg.lstsq(x.T, target, rcond=None)[0] @ x,
                       target, rtol=1e-8, atol=1e-8)


def _verify_units(frame, x, vector, biological_unit, design_mode):
    units = frame[biological_unit].to_numpy()
    if not _estimable(x, vector):
        raise ValueError('contrast is not estimable')
    if design_mode == 'subject_fixed_effect':
        indicators = pd.get_dummies(frame[biological_unit], dtype=float).to_numpy()
        coefficients = np.linalg.lstsq(x, indicators, rcond=None)[0]
        if not np.allclose(x @ coefficients, indicators, rtol=1e-8, atol=1e-8):
            raise ValueError('subject fixed effects are absent from supplied design column space')
        if not np.allclose((vector / np.max(np.abs(vector))) @ coefficients, 0., rtol=1e-8, atol=1e-8):
            raise ValueError('contrast must not test subject nuisance fixed effects')
    # A contrast supported by only one unit is pseudoreplication even if the
    # complete matrix is full rank. Removing any single unit must leave it estimable.
    for unit in pd.unique(units):
        if not _estimable(x[units != unit], vector):
            raise ValueError('contrast lacks adequate independent units: not estimable after removing one biological unit')


@sctidy_io
@single_threaded
def build_pseudobulk_design(samples, *, condition, biological_unit, design_mode,
                            categorical_references, numeric_terms=None, interactions=None,
                            subject_reference=None, sample_column='sample_id', groupby='group') -> 'sctidy_dict':
    """Return {'design_matrix': DataFrame, 'column_mapping': DataFrame}.

    categorical_references maps each categorical term (including condition) to
    an explicit observed reference. Other levels use sorted exact strings.
    Pairwise interactions multiply all encoded columns of two declared terms;
    main effects are mandatory. No formulas, higher orders or subject interactions.
    The input must already be the one explicitly selected group, one row/sample.

    Parameters
    ----------
    samples : required
        DataFrame of one selected group, one row per sample.
    condition : required
        Column of string conditions (at least two, each with at least 2 biological units); must be
        a key of ``categorical_references``.
    biological_unit : required
        Column of string biological unit IDs.
    design_mode : required
        ``'independent'`` (units must not repeat) or ``'subject_fixed_effect'`` (units repeated
        across conditions, added as a fixed effect; at most one sample per unit x condition).
    categorical_references : required
        Mapping of each categorical term (including ``condition``) to an observed reference level;
        other levels are coded in sorted order.
    numeric_terms : default None
        List of finite real numeric columns entered as is.
    interactions : default None
        List of two-term pairs of declared non-subject terms; all encoded columns of the two terms
        are multiplied.
    subject_reference : default None
        Reference biological unit; required in ``'subject_fixed_effect'`` mode and rejected
        otherwise.
    sample_column : default 'sample_id'
        Column of unique sample IDs used as the design index.
    groupby : default 'group'
        Column of group labels; must hold exactly one group.

    Returns
    -------
    dict with ``design_matrix`` (float DataFrame indexed by sample ID with safe column names
    ``intercept``, ``c<i>_<j>``, ``n<i>``, ``i<i>_<j>_<k>``) and ``column_mapping`` (DataFrame
    mapping each column to ``kind``, ``term``, ``level``, ``reference``, ``left``, ``right``).

    Examples
    --------
    >>> from sctidy.stats.pseudobulk_design import build_pseudobulk_design
    >>> design_res = build_pseudobulk_design(sample_table, condition='condition', biological_unit='donor', design_mode='independent', categorical_references={'condition': 'control'})
    >>> design = design_res['design_matrix']
    """
    ids = _roles(samples, condition, biological_unit, sample_column, groupby, design_mode)
    if not isinstance(categorical_references, Mapping):
        raise TypeError('categorical_references must map terms to explicit reference levels')
    cats = dict(categorical_references)
    _ids(cats, 'categorical terms')
    nums = [] if numeric_terms is None else _ids(numeric_terms, 'numeric terms').tolist()
    if condition not in cats or set(cats) & set(nums):
        raise ValueError('condition must be categorical; categorical/numeric terms must be disjoint')
    if (set(cats) | set(nums)) & {biological_unit, sample_column, groupby}:
        raise ValueError('term roles collide with biological_unit/sample/group roles')
    if design_mode == 'subject_fixed_effect':
        _label(subject_reference, 'subject_reference')
        cats[biological_unit] = subject_reference
    elif subject_reference is not None:
        raise ValueError('subject_reference is only valid in subject_fixed_effect mode')
    values = {'intercept': np.ones(len(ids))}
    mapping = [{'column': 'intercept', 'kind': 'intercept', 'term': None,
                'level': None, 'reference': None, 'left': None, 'right': None}]
    encoded = {}
    for i, (name, reference) in enumerate(cats.items()):
        _label(reference, f'reference for {name!r}')
        col = _column(samples, name)
        _strings(col, name)
        levels = sorted(pd.unique(col))
        if reference not in levels:
            raise ValueError(f'explicit reference for {name!r} must be observed')
        if len(levels) < 2:
            raise ValueError(f'categorical term {name!r} must have at least two levels')
        encoded[name] = []
        for j, level in enumerate(x for x in levels if x != reference):
            safe = f'c{i}_{j}'
            values[safe] = (col == level).to_numpy(dtype=float)
            encoded[name].append(safe)
            mapping.append(dict(column=safe, kind='subject' if name == biological_unit else 'categorical',
                                term=name, level=level, reference=reference, left=None, right=None))
    for i, name in enumerate(nums):
        safe = f'n{i}'
        values[safe] = _numeric(samples[[name]], name).ravel()
        encoded[name] = [safe]
        mapping.append(dict(column=safe, kind='numeric', term=name, level=None,
                            reference=None, left=None, right=None))
    seen = set()
    if interactions is None:
        interactions = []
    if not isinstance(interactions, (list, tuple)):
        raise TypeError('interactions must be a list of term-name pairs')
    for i, pair in enumerate(interactions):
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError('each interaction must be an explicit pair')
        a, b = pair
        if not isinstance(a, str) or not isinstance(b, str) or a == b or a not in encoded or b not in encoded or biological_unit in pair:
            raise ValueError('interactions require two distinct declared non-subject terms')
        key = frozenset(pair)
        if key in seen:
            raise ValueError('duplicate interaction')
        seen.add(key)
        for j, left in enumerate(encoded[a]):
            for k, right in enumerate(encoded[b]):
                safe = f'i{i}_{j}_{k}'
                values[safe] = values[left] * values[right]
                mapping.append(dict(column=safe, kind='interaction', term=None, level=None,
                                    reference=None, left=left, right=right))
    design, _ = _matrix(pd.DataFrame(values, index=ids), ids)
    return {'design_matrix': design, 'column_mapping': pd.DataFrame(mapping)}


@sctidy_io(wrap='input')
@single_threaded
@_record_aliases(method=DE_METHOD_ALIASES)
def run_pseudobulk_design_de(data, *, source=None, group, condition, biological_unit,
                             design_mode, design, contrast, sample_column='sample_id',
                             groupby=None, min_count=10, min_samples=2,
                             alpha=0.05, max_values=1000000, method='deseq2', robust=False):
    """Return all original source features and genuine unshrunken backend stats.

    Design rows align by exact sample IDs, never position. Contrast must name ALL
    columns with explicit zeros. Positive LFC is vector dot log2 coefficients.
    ``method='deseq2'`` (default; ``'pydeseq2'`` is a deprecated alias with
    identical results, a FutureWarning and ``'deseq2'`` recorded in attrs and
    history) runs the native DESeq2 1.54.0 port exactly as
    :func:`run_pseudobulk_de` does
    (count filter, poscounts size factors, parametric trend and prior, MAP
    dispersions, Wald test with the L-BFGS-B fallback, Cook replacement/refit
    with >= 7 replicates, Cook and independent filtering; on a parametric
    failure DESeq2's locfit local trend, ported, with a UserWarning), with the same attrs
    (``method``, ``backend``, ``backend_version``, ``cooks_two_group_heuristic``,
    ``dispersion_trend``, ``dispersion_prior``, ``dispersion_rule``). An
    explicit numeric design is not a design formula, so DESeq2's two-group
    Cook heuristic is not applied. PyDESeq2 is not used. No optional
    shrinkage is exposed for arbitrary contrasts.

    ``method='edger_qlf'`` fits the same design and contrast with the native
    edgeR 5.0.0 QL port exactly as :func:`run_pseudobulk_de` does (filterByExpr
    on the design with min.count ``min_count``; ``min_samples``/``alpha``
    unused; TMM; glmQLFit legacy=FALSE with ``robust``; glmQLFTest). There
    log2_fold_change is edgeR logFC (contrast dot coefficients / log 2, glmFit
    prior.count 0.125), stat the QL F, lfc_se NaN and an extra ``log_cpm``
    column holds AveLogCPM.

    Parameters
    ----------
    data : required
        In-memory pseudobulk AnnData or ``sctidy_object`` (e.g. from ``aggregate_pseudobulk``).
    source : default None
        Count source: ``'X'``, ``'layer:<key>'`` or ``'raw'``; nonnegative integer counts. ``None``
        picks the source registered as raw counts in ``uns['sctidy']['sources']``:
        ``'layer:counts'``, else ``X``, else the only counts source (the object default from
        ``set_default_source`` chooses among several); it raises when there is none.
        ``aggregate_pseudobulk`` registers its ``X`` as counts.
    group : required
        Group label selecting rows where ``obs[groupby] == group``.
    condition : required
        ``obs`` condition column (at least two conditions, each with at least 2 units).
    biological_unit : required
        ``obs`` biological unit column.
    design_mode : required
        ``'independent'`` or ``'subject_fixed_effect'``; in the latter the subject indicators must
        lie in the design column space and the contrast must not test them.
    design : required
        Full-rank numeric DataFrame indexed by exactly the selected sample IDs, containing an
        intercept in its column space and with positive residual df (e.g. from
        ``build_pseudobulk_design``).
    contrast : required
        Named Series or dict giving a weight for every design column (explicit zeros required);
        must be nonzero and estimable.
    sample_column : default 'sample_id'
        ``obs`` column of sample IDs.
    groupby : default None
        ``obs`` column of group labels. ``None`` uses the active identity
        (``uns['sctidy']['defaults']['idents']``), else the ``'group'`` column written by
        ``aggregate_pseudobulk``; it raises when neither exists.
    min_count : default 10
        Positive integer; ``'deseq2'``: minimum count per sample for the filter; ``'edger_qlf'``:
        ``filterByExpr`` ``min.count``.
    min_samples : default 2
        Positive integer; ``'deseq2'``: number of samples that must reach ``min_count``. Unused by
        ``'edger_qlf'``.
    alpha : default 0.05
        Real in (0, 1); DESeq2 independent-filtering target. Unused by ``'edger_qlf'``.
    max_values : default 1000000
        Positive integer bound on selected matrix elements before densification.
    method : default 'deseq2'
        ``'deseq2'`` (native DESeq2 1.54.0 Wald port; ``'pydeseq2'`` is a deprecated alias) or
        ``'edger_qlf'`` (native edgeR 5.0.0 QL F-test).
    robust : default False
        Bool; robust QL prior, only valid with ``method='edger_qlf'``.

    Returns
    -------
    DataFrame with one row per source feature: ``feature_id``, ``base_mean``, ``log2_fold_change``,
    ``lfc_se``, ``stat``, ``p_value``, ``fdr``, ``passed_filter`` (plus ``log_cpm`` for
    ``'edger_qlf'``, where ``stat`` is the QL F and ``lfc_se`` is NaN); filtered features have NaN
    statistics. Design, contrast and backend metadata are in ``attrs``. When the input records a
    species, the table carries it in ``attrs['species']``.

    Examples
    --------
    >>> from sctidy.stats.pseudobulk_design import run_pseudobulk_design_de
    >>> de_table = run_pseudobulk_design_de(pseudobulk, source='X', group='T cell', condition='condition', biological_unit='donor', design_mode='independent', design=design, contrast=contrast_weights)
    """
    _validate(data)
    from sctidy.core._idents import resolve_pseudobulk_groupby
    groupby = resolve_pseudobulk_groupby(data, groupby, caller='run_pseudobulk_design_de')
    from sctidy.core._sources import COUNTS, resolve_source
    source = resolve_source(data, source, COUNTS)
    method = _method(method, robust)
    if data.isbacked:
        raise ValueError('backed data require explicit to_memory()')
    _label(group, 'group')
    for name, value in [('min_count', min_count), ('min_samples', min_samples), ('max_values', max_values)]:
        _positive(value, name)
    if (isinstance(alpha, (bool, np.bool_)) or not isinstance(alpha, Real)
            or not np.isfinite(alpha) or not 0 < alpha < 1):
        raise ValueError('alpha must be finite non-bool real in (0, 1)')
    labels = _column(data.obs, groupby)
    _strings(labels, groupby, allow_na=True)
    rows = np.flatnonzero((labels == group).fillna(False).to_numpy(dtype=bool))
    obs = data.obs.iloc[rows]
    ids = _roles(obs, condition, biological_unit, sample_column, groupby, design_mode)
    aligned, x = _matrix(design, ids)
    vector = _contrast(contrast, aligned.columns)
    _verify_units(obs, x, vector, biological_unit, design_mode)
    # An explicit matrix never enables DESeq2's two-group formula heuristic.
    result, backend_attrs = _fit_pseudobulk(
        data, source, rows, ids, aligned, vector, min_count, min_samples, alpha, max_values,
        method=method, robust=robust)
    result.attrs = _design_attrs(group, source, design_mode, sample_column, groupby, condition,
                                 biological_unit, ids, obs, aligned, vector)
    result.attrs.update({'residual_df': len(ids) - aligned.shape[1],
                         'scope': 'fixed effects only; not arbitrary within-subject covariance or a causal guarantee'})
    if method == 'edger_qlf':
        result.attrs['log2_fold_change'] = 'named contrast dot log2 coefficients; edgeR logFC'
    else:
        result.attrs.update({'log2_fold_change': 'named contrast dot log2 coefficients; unshrunken',
                             'shrinkage': 'not provided for arbitrary contrasts',
                             'fdr_scope': 'this group and contrast; backend testable/independently filtered genes'})
    result.attrs.update(backend_attrs)
    return tag_table_species(result, data)


def _design_attrs(group, source, design_mode, sample_column, groupby, condition, biological_unit,
                  ids, obs, aligned, vector):
    return {'group': group, 'source': source, 'design_mode': design_mode,
            'sample_column': sample_column, 'group_key': groupby, 'condition': condition,
            'biological_unit': biological_unit, 'sample_ids': ids.tolist(),
            'sample_to_unit': dict(zip(ids, obs[biological_unit])),
            'design_matrix': aligned.to_dict(orient='split'),
            'contrast': dict(zip(aligned.columns, vector.tolist()))}
