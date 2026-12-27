"""Bounded native CellChat DB import and standard-Wilcoxon selection (GPL-3)."""
from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from scipy import sparse
from sctidy.core._species import check_species, resolve_species
from sctidy.core._threads import single_threaded
from sctidy._r.stats import r_wilcox_test_p
from sctidy.core._idents import resolve_groupby
from sctidy.core import _registry

SOURCE_SHA = "623f48f7bb0ddf3b317055d1581150fcc5fad4e3"
TABLES = ("interaction", "complex", "cofactor", "geneInfo")
MODIFIERS = ("agonist", "antagonist", "co_A_receptor", "co_I_receptor")
INTERACTION_COLUMNS = ('interaction_name', 'pathway_name', 'ligand', 'receptor', *MODIFIERS,
    'annotation', 'interaction_name_2', 'evidence', 'is_neurotransmitter', 'ligand.symbol',
    'ligand.family', 'ligand.location', 'ligand.keyword', 'ligand.secreted_type',
    'ligand.transmembrane', 'receptor.symbol', 'receptor.family', 'receptor.location',
    'receptor.keyword', 'receptor.surfaceome_main', 'receptor.surfaceome_sub',
    'receptor.adhesome', 'receptor.secreted_type', 'receptor.transmembrane', 'version')
GENE_COLUMNS = ('EntryID.uniprot', 'Symbol', 'Synonym', 'Reviewed', 'EntryName',
                'ProteinName', 'Keywords', 'Location', 'AntibodyName')


def _axis(values, name):
    if not pd.Index(values).is_unique or any(not isinstance(v, str) or not v.strip() for v in values):
        raise ValueError(f"{name}: IDs must be unique nonblank strings")


def _members(table):
    return {k: tuple(v for v in row if v != '') for k, row in zip(table.index, table.to_numpy())}


@single_threaded
def import_cellchat_db(*, species, metadata, tables=None, directory=None):
    """Import explicit native tables, or canonical indexed TSV exports; never execute R.

    ``species`` is 'human' or 'mouse' (required) and must match the metadata.
    """
    species = check_species(species)
    if not isinstance(metadata, Mapping):
        raise TypeError('metadata must be a mapping')
    required = {'species': species, 'package_version': '2.2.0', 'source_commit': SOURCE_SHA,
                'schema': 'CellChatDB-2.2.0-native', 'database_version': 'CellChatDB v1+v2'}
    for k, v in required.items():
        if metadata.get(k) != v:
            raise ValueError(f'unsupported or mismatching metadata {k}; expected {v}')
    if not isinstance(metadata.get('provenance'), str) or not metadata['provenance'].strip():
        raise ValueError('explicit provenance is required')
    if (tables is None) == (directory is None):
        raise ValueError('supply exactly one of tables or directory')
    hashes = {}
    if directory is not None:
        tables = {}
        for n in TABLES:
            p = Path(directory) / (n + '.tsv')
            hashes[n] = hashlib.sha256(p.read_bytes()).hexdigest()
            tables[n] = pd.read_csv(p, sep='\t', keep_default_na=False, dtype=str)
            tables[n] = tables[n].set_index(tables[n].columns[0])
            tables[n].index.name = None
    if not isinstance(tables, Mapping) or set(tables) != set(TABLES):
        raise ValueError(f'exact named tables required: {TABLES}')
    expected = {'interaction': INTERACTION_COLUMNS, 'complex': tuple(f'subunit_{i}' for i in range(1,6)),
                'cofactor': tuple(f'cofactor{i}' for i in range(1,17)), 'geneInfo': GENE_COLUMNS}
    t = {}
    for n in TABLES:
        df = tables[n]
        if not isinstance(df, pd.DataFrame) or not df.columns.is_unique or set(df.columns) != set(expected[n]):
            raise ValueError(f'unknown native {n} schema')
        _axis(df.index, n)
        if df.isna().any().any():
            raise ValueError(f'{n}: native missing values must be explicit empty strings, not NA')
        t[n] = df.copy(deep=True)
    symbols = t['geneInfo'].Symbol
    _axis(symbols, 'geneInfo.Symbol')
    sy = set(symbols)
    complexes, cofactors = _members(t['complex']), _members(t['cofactor'])
    if sy.intersection(complexes):
        raise ValueError('ambiguous gene/complex IDs')
    for name, groups in [('complex', complexes), ('cofactor', cofactors)]:
        for key, members in groups.items():
            if not members or set(members) - sy:
                raise ValueError(f'{name} {key}: empty or absent gene subunits')
    r = t['interaction']
    _axis(r.interaction_name, 'interaction_name')
    if not r.index.equals(pd.Index(r.interaction_name)):
        raise ValueError('native row IDs must equal interaction_name')
    for col in ('ligand', 'receptor'):
        if any(v not in sy and v not in complexes for v in r[col]):
            raise ValueError(f'dangling {col} references')
    for col in MODIFIERS:
        if any(v != '' and v not in cofactors for v in r[col]):
            raise ValueError(f'dangling {col} cofactor references')
    for col in ('pathway_name', 'annotation'):
        if any(not isinstance(v, str) or not v.strip() for v in r[col]):
            raise ValueError(f'{col} must be nonblank')
    if not set(r.version) <= {'CellChatDB v1', 'CellChatDB v2'}:
        raise ValueError('unknown DB row version')
    # extractGene: only referenced LR complexes and referenced cofactor groups.
    signaling = set()
    for col in ('ligand', 'receptor'):
        for v in r[col]:
            signaling.update(complexes[v] if v in complexes else (v,))
    for col in MODIFIERS:
        for v in r[col]:
            signaling.update(cofactors.get(v, ()))
    return {'tables': t, 'metadata': deepcopy(dict(metadata)),
            'signaling_genes': tuple(sorted(signaling)), 'file_sha256': hashes,
            'counts': {n: len(t[n]) for n in TABLES}}


def _flatten_interactions(tables, interactions, genes):
    """One resource row per native interaction; ``genes=None`` keeps every member."""
    complexes, cofactors = _members(tables['complex']), _members(tables['cofactor'])
    rows = []
    for key, row in interactions.iterrows():
        members = {side: complexes.get(row[side], (row[side],)) for side in ('ligand', 'receptor')}
        if genes is not None and not all(set(m) <= genes for m in members.values()):
            continue
        out = {'interaction_id': key, 'ligand': row.ligand, 'receptor': row.receptor,
               'pathway_name': row.pathway_name}
        for side in ('ligand', 'receptor'):
            out[side + '_subunits'] = list(members[side]) if row[side] in complexes else []
        for col in MODIFIERS:
            # Pinned computeExpr_coreceptor/agonist/antagonist intersect the native group's
            # members with the measured genes.
            out[col] = [g for g in cofactors.get(row[col], ()) if genes is None or g in genes]
        rows.append(out)
    return rows


def flatten_cellchat_db(database, *, pathways=None, genes=None):
    """Flatten a native CellChatDB into the ligand-receptor resource table.

    Complexes become their subunit genes and cofactor groups their member genes, the same
    resolution ``infer_cellchat_native`` applies to a native selection. The table is the
    caller-curated ``resource`` of ``infer_cellchat_communication``.

    Parameters
    ----------
    database : required
        Dict returned by ``import_cellchat_db``.
    pathways : default None
        Pathway names (``pathway_name``) to keep; ``None`` keeps all.
    genes : default None
        Measured genes, for example ``adata.var_names``. Interactions with a ligand or receptor
        gene (or complex subunit) outside them are dropped, and cofactor members are restricted
        to them. ``None`` keeps every interaction and member.

    Returns
    -------
    ``DataFrame`` checked by ``validate_resource``: one row per interaction with
    ``interaction_id``, ``ligand``, ``receptor``, ``pathway_name``, the subunit lists and the
    cofactor lists.

    Examples
    --------
    >>> from sctidy.communication.cellchat import flatten_cellchat_db
    >>> resource = flatten_cellchat_db(cellchat_db, pathways=['MIF', 'CD99'], genes=adata.var_names)
    """
    from sctidy.communication.cellchat import validate_resource
    if not isinstance(database, Mapping) or 'tables' not in database:
        raise TypeError('database must be the dict returned by import_cellchat_db')
    tables = database['tables']
    interactions = tables['interaction']
    if pathways is not None:
        wanted = [pathways] if isinstance(pathways, str) else list(pathways)
        unknown = sorted(set(wanted) - set(interactions['pathway_name']))
        if unknown:
            raise ValueError(f'pathways absent from the database: {unknown}')
        interactions = interactions.loc[interactions['pathway_name'].isin(wanted)]
    rows = _flatten_interactions(tables, interactions, None if genes is None else set(genes))
    if not rows:
        raise ValueError('no interaction has all its ligand and receptor genes in genes')
    return validate_resource(pd.DataFrame(rows))


def _wilcoxon(x, y):
    # CellChat do.fast = FALSE: stats::wilcox.test(x, y) defaults (R 4.6: exact under ties when both n < 50).
    # Constant input: exact branch gives 1, asymptotic NaN (as in R 4.6).
    return r_wilcox_test_p(x, y)


@single_threaded
def select_cellchat_resource(data, *, database, source=None, groupby=None, species=None,
                            min_pct=0, log_fc_cutoff=0, p_value_cutoff=0.05, only_pos=True,
                            variable_both=True, do_fast=False, design='one-versus-rest',
                            max_memory_bytes=512 * 1024 ** 2):
    """Source-matched slow Wilcoxon branch on declared natural-log1p expression.

    ``source=None`` picks the one source registered as natural-log1p normalized
    in ``uns['sctidy']['sources']`` (``'layer:lognorm'`` after ``normalize_log1p``);
    among several the object default (``set_default_source``) chooses, otherwise
    it raises, as it does when there is none.
    """
    groupby = resolve_groupby(data, groupby, caller='select_cellchat_resource')
    from sctidy.communication.cellchat import _bytes_budget, _matrix, _real_scalar
    if do_fast is not False or design != 'one-versus-rest':
        raise ValueError('only do_fast=False, unpaired one-versus-rest is supported; no covariates/datasets')
    if type(only_pos) is not bool or type(variable_both) is not bool:
        raise ValueError('only_pos and variable_both must be bool')
    for n,v in [('min_pct',min_pct),('log_fc_cutoff',log_fc_cutoff),('p_value_cutoff',p_value_cutoff)]:
        _real_scalar(v,n)
    budget = _bytes_budget(max_memory_bytes)
    if not 0 <= min_pct <= 1 or not 0 <= p_value_cutoff <= 1 or log_fc_cutoff < 0:
        raise ValueError('invalid selection thresholds')
    species = resolve_species(species, data, caller='select_cellchat_resource')
    # Revalidate mutable dict input rather than trusting a marker or attrs.
    db = import_cellchat_db(species=species, metadata=database['metadata'], tables=database['tables'])
    db['file_sha256'] = deepcopy(database.get('file_sha256', {}))
    from sctidy.core._sources import LOG1P, resolve_source
    source = resolve_source(data, source, LOG1P)
    a,x,genes = _matrix(data,source)
    entry = _registry.section(a, _registry.SOURCES).get(source, {})
    if not isinstance(entry, Mapping) or entry.get('kind') != 'log1p_normalized':
        raise ValueError('selection requires declared log1p_normalized (natural log), not linear normalized')
    if groupby not in a.obs:
        raise ValueError('unknown groupby')
    labels = a.obs[groupby].to_numpy()
    if any(not isinstance(v,str) or not v.strip() for v in labels):
        raise ValueError('group labels must be nonmissing strings')
    groups = sorted(set(labels))
    if len(groups)<2:
        raise ValueError('at least two observed groups required')
    signaling = genes[genes.isin(db['signaling_genes'])]
    if len(signaling)<3:
        raise ValueError('subsetData branch requires at least three signaling genes')
    # Process one gene at a time: no full expression densification.
    estimate = len(signaling)*len(groups)*2048 + len(labels)*128
    if estimate > budget:
        raise MemoryError('selection work/results exceed max_memory_bytes')
    cols = genes.get_indexer(signaling)
    rows=[]
    for group in groups:
        mask=labels==group
        for gene,col in zip(signaling,cols):
            z=x[:,col].toarray().ravel() if sparse.issparse(x) else np.asarray(x[:,col]).ravel()
            u,v=z[mask],z[~mask]
            p1,p2=np.round(np.mean(u>0),3),np.round(np.mean(v>0),3)
            # Stable log(mean(expm1(x))+1), equal to log(mean(exp(x))).
            fc=float(_logmeanexp(u)-_logmeanexp(v))
            detect=max(p1,p2)>min_pct
            effect=(fc>log_fc_cutoff) if only_pos else (abs(fc)>log_fc_cutoff)
            p=_wilcoxon(u,v) if detect and effect else np.nan
            selected=bool(np.isfinite(p) and p<p_value_cutoff)
            reason='selected' if selected else ('detection' if not detect else 'fold_change' if not effect else 'test_NA' if np.isnan(p) else 'pvalue')
            rows.append((group,gene,p,fc,p1,p2,min(p*len(signaling),1) if np.isfinite(p) else np.nan,selected,reason))
    evidence=pd.DataFrame(rows,columns=['clusters','gene_id','pvalues','logFC','pct_1','pct_2','pvalues_adj','selected','reason'])
    markers=evidence.loc[evidence.selected].sort_values(['clusters','pvalues','logFC'],ascending=[True,True,False]).copy()
    selected_genes=tuple(pd.unique(markers.gene_id))
    sig=set(selected_genes); available=set(signaling)
    complexes=_members(db['tables']['complex'])
    def eligible(v):
        members=set(complexes.get(v,(v,)))
        return members<=available, bool(members&sig)
    r=db['tables']['interaction']
    audits=[]
    for key,row in r.iterrows():
        l,ls=eligible(row.ligand); rr,rs=eligible(row.receptor)
        keep=l and rr and ((ls and rs) if variable_both else (ls or rs))
        audits.append((key,keep,'selected' if keep else 'absent_LR_subunits' if not(l and rr) else 'not_overexpressed'))
    audit=pd.DataFrame(audits,columns=['interaction_id','selected','reason']).set_index('interaction_id')
    selected=r.loc[audit.index[audit.selected]].copy()
    return {'database': db, 'selected_interactions': selected, 'selected_genes': selected_genes,
            'signaling_genes': tuple(signaling), 'gene_evidence': evidence, 'markers': markers,
            'interaction_audit': audit, 'counts': {'signaling_genes':len(signaling),'selected_genes':len(sig),
            'selected_interactions':len(selected)}, 'provenance': {'source':source,'groupby':groupby,
            'species':species,'cellchat_selection_commit':SOURCE_SHA,'do_fast':False,'design':design,
            'min_pct':min_pct,'log_fc_cutoff':log_fc_cutoff,'p_value_cutoff':p_value_cutoff,'only_pos':only_pos,
            'variable_both':variable_both,'cell_ids':tuple(a.obs_names),'cell_labels':tuple(labels),'adjustment':'Bonferroni n=all data.signaling genes; selection uses raw p',
            'inference_unit':'cell labels, not patient replication or causal evidence'}}


def _logmeanexp(x):
    from scipy.special import logsumexp
    return logsumexp(x)-np.log(len(x))
