"""Cell Ranger count planning/execution and backend selection; synthetic data and mock tools only."""
from pathlib import Path
import sys
import shutil
from types import SimpleNamespace
import numpy as np
import pytest
from scipy import io, sparse
import anndata as ad
from sctidy.fastq import omics_workflow as fw
from sctidy.fastq.omics_workflow import plan_cellranger_workflow, execute_cellranger_workflow, fastq_to_h5ad


def write_10x_h5(path, values=((7, 0), (0, 11)), barcodes=('AAAC-1', 'CCCG-2')):
    import h5py
    matrix=sparse.csc_matrix(np.asarray(values,dtype=np.int32))
    with h5py.File(path,'w') as h:
        g=h.create_group('matrix')
        for name,x in [('data',matrix.data),('indices',matrix.indices),('indptr',matrix.indptr),('shape',matrix.shape)]: g.create_dataset(name,data=x)
        g.create_dataset('barcodes',data=np.asarray(list(barcodes),dtype='S'))
        f=g.create_group('features')
        for name,x in [('id',['id1','id2']),('name',['SYM','SYM']),('feature_type',['Gene Expression']*2),('genome',['synthetic']*2),('_all_tag_keys',['genome'])]: f.create_dataset(name,data=np.asarray(x,dtype='S'))


def setup_paths(tmp_path):
    fq=tmp_path/'fastq space'; fq.mkdir(); ref=tmp_path/'ref'; ref.mkdir()
    for lane in ('001','002'):
        for read in ('1','2'): (fq/f'S1_S1_L{lane}_R{read}_001.fastq.gz').write_bytes(b'')
    return fq,ref


def synthetic_cellranger(tmp_path, *, extra_feature=None, values=((2,0),(0,3))):
    """Synthetic Cell Ranger run directory with a filtered MTX (no H5)."""
    run=tmp_path/'run'; m=run/'outs'/'filtered_feature_bc_matrix'; m.mkdir(parents=True)
    rows=[('id1','SYM','Gene Expression'),('id2','SYM','Gene Expression')]
    values=[list(v) for v in values]
    if extra_feature is not None:
        rows.append(extra_feature); values.append([5,5])
    io.mmwrite(m/'matrix.mtx',sparse.coo_matrix(np.asarray(values)))
    (m/'barcodes.tsv').write_text('AAAC-1\nCCCG-2\n')
    (m/'features.tsv').write_text(''.join('\t'.join(r)+'\n' for r in rows))
    return run


RAW_BARCODES=('GGGT-1','AAAC-1','TTTA-1','CCCG-2','ACGT-1')
RAW_VALUES=((1,2,0,0,1),(0,0,1,3,1))   # features x droplets; AAAC-1/CCCG-2 equal the filtered cells


def add_raw_matrix(run, *, extra_feature=None):
    """Raw (all droplets) MTX for a synthetic_cellranger run: the filtered cells plus three empties."""
    m=run/'outs'/'raw_feature_bc_matrix'; m.mkdir(parents=True)
    rows=[('id1','SYM','Gene Expression'),('id2','SYM','Gene Expression')]
    values=[list(v) for v in RAW_VALUES]
    if extra_feature is not None:
        rows.append(extra_feature); values.append([4,5,4,5,4])
    io.mmwrite(m/'matrix.mtx',sparse.coo_matrix(np.asarray(values)))
    (m/'barcodes.tsv').write_text(''.join(b+'\n' for b in RAW_BARCODES))
    (m/'features.tsv').write_text(''.join('\t'.join(r)+'\n' for r in rows))
    return m


def test_plan_pairs_many_lanes_count_only_and_no_writes(tmp_path):
    fq,ref=setup_paths(tmp_path); out=tmp_path/'new output'
    p=plan_cellranger_workflow('S1',fq,ref,out,n_jobs=2,memory_gb=64)
    assert [s['stage'] for s in p['steps']]==['cellranger_count']
    count_argv=p['steps'][0]['argv']
    assert count_argv[-1]=='auto'
    assert count_argv[count_argv.index('--localcores')+1]=='2'
    assert count_argv[count_argv.index('--localmem')+1]=='64'
    assert count_argv[count_argv.index('--create-bam')+1]=='true' and p['create_bam'] is True
    assert set(p['tools'])=={'cellranger'}
    assert not {'gtf','repeat_mask','loom_dir','samtools_threads','samtools_memory_mb','velocity_enabled'} & set(p)
    assert not out.exists() and 'shell' not in p
    same = execute_cellranger_workflow(p)
    assert same == p and type(same).__name__ == 'sctidy_dict'


def test_bad_prefix_and_legacy_names_rejected(tmp_path):
    fq,ref=setup_paths(tmp_path); (fq/'S10_S1_L001_R1_001.fastq.gz').touch()
    assert len(plan_cellranger_workflow('S1',fq,ref,tmp_path/'o',memory_gb=64)['steps'])==1
    (fq/'legacy.fastq.gz').touch()
    with pytest.raises(ValueError): plan_cellranger_workflow('S1',fq,ref,tmp_path/'o')


def test_run_missing_tools_fails_early(tmp_path):
    fq,ref=setup_paths(tmp_path); p=plan_cellranger_workflow('S1',fq,ref,tmp_path/'o',cellranger='missing-cr',memory_gb=64)
    with pytest.raises(FileNotFoundError): execute_cellranger_workflow(p,run=True)
    assert not (tmp_path/'o').exists()


@pytest.mark.parametrize('name', ['gtf','repeat_mask','velocyto','samtools_threads','samtools_memory_mb'])
def test_removed_velocyto_parameters_raise_type_error(tmp_path,name):
    fq,ref=setup_paths(tmp_path)
    with pytest.raises(TypeError,match=name):
        plan_cellranger_workflow('S1',fq,ref,tmp_path/'o',memory_gb=64,**{name:None})
    with pytest.raises(TypeError,match=name):
        fw.fastq_to_object('S1',fq,ref,tmp_path/'o',backend='cellranger',memory_gb=64,**{name:None})
    assert not (tmp_path/'o').exists()


def test_removed_loom_functions_absent():
    for name in ('run_velocity_quantification','merge_cellranger_velocity','read_cellranger_velocity'):
        assert not hasattr(fw,name)


def test_backend_is_required_and_velocyto_is_rejected(tmp_path,monkeypatch):
    fq,ref=setup_paths(tmp_path); out=tmp_path/'o'
    monkeypatch.setattr(fw.shutil,'which',lambda *a:pytest.fail('backend validation probed tools'))
    monkeypatch.setattr(fw.subprocess,'run',lambda *a,**k:pytest.fail('backend validation started a tool'))
    for kwargs in ({}, {'backend':None}):
        with pytest.raises(ValueError,match="required.*'cellranger', 'starsolo', 'both'"):
            fw.fastq_to_object('S1',fq,ref,out,memory_gb=64,run=True,**kwargs)
    with pytest.raises(ValueError,match="backend='velocyto' was removed.*backend='starsolo'"):
        fw.fastq_to_object('S1',fq,ref,out,backend='velocyto',memory_gb=64)
    for bad in ('STARsolo','auto',1,('starsolo',)):
        with pytest.raises(ValueError,match="one of \\('cellranger', 'starsolo', 'both'\\)"):
            fw.fastq_to_object('S1',fq,ref,out,backend=bad,memory_gb=64)
    with pytest.raises(ValueError,match='required'):
        fastq_to_h5ad('S1',fq,ref,out,output_h5ad=tmp_path/'x.h5ad',memory_gb=64)
    with pytest.raises(ValueError,match='transcriptome'):
        fw.fastq_to_object('S1',fq,None,out,backend='cellranger',memory_gb=64)
    assert not out.exists()


def test_cellranger_backend_dry_plan_records_output(tmp_path):
    fq,ref=setup_paths(tmp_path); dest=tmp_path/'result.h5ad'
    p=fastq_to_h5ad('S1',fq,ref,tmp_path/'out',output_h5ad=dest,backend='cellranger',memory_gb=64)
    assert p['output_h5ad']==str(dest.resolve()) and p['backend']=='cellranger' and not dest.exists()
    q=fw.fastq_to_object('S1',fq,ref,tmp_path/'out',backend='cellranger',memory_gb=64)
    assert [s['stage'] for s in q['steps']]==['cellranger_count'] and not (tmp_path/'out').exists()


def test_cellranger_reader_gene_counts_only(tmp_path):
    run=synthetic_cellranger(tmp_path)
    before={p:p.read_bytes() for p in run.rglob('*') if p.is_file()}
    a=fw._read_cellranger_counts(run,sample_id='S1')
    # load_samples conventions: bare barcodes, Seurat symbols made unique, IDs in var['gene_ids']
    assert a.obs_names.tolist()==['AAAC-1','CCCG-2'] and a.var_names.tolist()==['SYM','SYM.1']
    assert a.var['gene_ids'].tolist()==['id1','id2'] and list(a.obs)==['sample_id']
    assert set(a.obs['sample_id'])=={'S1'}
    assert set(a.layers)=={'counts'} and sparse.issparse(a.X)
    np.testing.assert_array_equal(a.X.toarray(),[[2,0],[0,3]])
    assert (a.X!=a.layers['counts']).nnz==0 and a.X is not a.layers['counts']
    reg=a.uns['sctidy']
    assert reg['defaults']['source']=='layer:counts' and set(reg['sources'])=={'X','layer:counts'}
    record=reg['fastq_workflow']
    assert record['backend']=='cellranger' and record['velocity_layers'] is False
    assert record['counts_format']=='10x-mtx' and record['filtered_cells']==2
    assert all(p.read_bytes()==b for p,b in before.items())


def test_cellranger_reader_excludes_non_gene_expression_features(tmp_path):
    run=synthetic_cellranger(tmp_path,extra_feature=('ab1','CD3','Antibody Capture'))
    a=fw._read_cellranger_counts(run,sample_id='S1')
    assert a.var_names.tolist()==['SYM','SYM.1'] and a.var['gene_ids'].tolist()==['id1','id2']
    assert set(a.var['feature_type'])=={'Gene Expression'}


def test_cellranger_reader_rejects_noninteger_counts_and_bad_sample(tmp_path):
    run=synthetic_cellranger(tmp_path,values=((1.5,0),(0,3)))
    with pytest.raises(ValueError,match='integer'): fw._read_cellranger_counts(run,sample_id='S1')
    with pytest.raises(ValueError): fw._read_cellranger_counts(run,sample_id='S 1')


def test_h5_preferred_corrupt_h5_does_not_fallback(tmp_path,monkeypatch):
    from sctidy.io import object_io
    run=synthetic_cellranger(tmp_path); h5=run/'outs'/'filtered_feature_bc_matrix.h5'
    write_10x_h5(h5)
    calls=[]; reader=object_io._read_10x_files
    def tracked(path,*args,**kwargs):
        calls.append(Path(path)); return reader(path,*args,**kwargs)
    monkeypatch.setattr(object_io,'_read_10x_files',tracked)
    a=fw._read_cellranger_counts(run,sample_id='S1')
    assert calls==[h5] and a.uns['sctidy']['fastq_workflow']['counts_format']=='10x-h5'
    np.testing.assert_array_equal(a.X.toarray(),[[7,0],[0,11]])
    assert a.var_names.tolist()==['SYM','SYM.1'] and a.var['gene_ids'].tolist()==['id1','id2']
    h5.write_bytes(b'corrupt')
    with pytest.raises((OSError,ValueError)): fw._read_cellranger_counts(run,sample_id='S1')
    h5.unlink()
    assert fw._read_cellranger_counts(run,sample_id='S1').layers['counts'][0,0]==2


def test_execute_prechecks_tools_before_count(tmp_path,monkeypatch):
    fq,ref=setup_paths(tmp_path)
    p=plan_cellranger_workflow('S1',fq,ref,tmp_path/'out',cellranger='missing',memory_gb=64)
    monkeypatch.setattr(fw.shutil,'which',lambda tool:None)
    monkeypatch.setattr(fw.subprocess,'run',lambda *a,**k:pytest.fail('count started'))
    with pytest.raises(FileNotFoundError): execute_cellranger_workflow(p,run=True)
    with pytest.raises(FileNotFoundError):
        fw.fastq_to_object('S1',fq,ref,tmp_path/'out',backend='cellranger',cellranger='missing',memory_gb=64,run=True)
    assert not (tmp_path/'out').exists()


def test_cellranger_backend_single_count_mock_and_explicit_save(tmp_path,monkeypatch):
    from sctidy.core.tidy_object import sctidy_object
    fq,ref=setup_paths(tmp_path)
    original=synthetic_cellranger(tmp_path/'fixtures')
    target=tmp_path/'out/S1'; seen=[]
    def execute(argv,**kw):
        seen.append(argv)
        assert kw['shell'] is False and kw['env']['OMP_NUM_THREADS']=='1'
        shutil.copytree(original,target); (target/'outs/possorted_genome_bam.bam').write_bytes(b'synthetic-bam')
        write_10x_h5(target/'outs/filtered_feature_bc_matrix.h5')
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(fw.shutil,'which',lambda tool:sys.executable)
    monkeypatch.setattr(fw.subprocess,'run',execute)
    obj=fw.fastq_to_object('S1',fq,ref,tmp_path/'out',backend='cellranger',output_h5ad=tmp_path/'result.h5ad',memory_gb=64,run=True)
    assert isinstance(obj,sctidy_object) and [x[1] for x in seen]==['count']
    a=obj.adata
    assert a.shape==(2,2) and set(a.layers)=={'counts'}
    assert not {'spliced','unspliced','ambiguous'} & set(a.layers)
    back=ad.read_h5ad(tmp_path/'result.h5ad'); record=back.uns['sctidy']['fastq_workflow']
    argv=list(record['cellranger_argv'])
    assert record['backend']=='cellranger' and argv[1]=='count'
    assert argv[argv.index('--create-bam')+1]=='true'
    assert Path(record['bam']).read_bytes()==b'synthetic-bam'
    assert record['matrix']=='filtered' and record['raw_counts_path'] is None   # fixture has no raw matrix
    assert not any('velocyto' in k for k in record)
    np.testing.assert_array_equal(back.X.toarray(),[[7,0],[0,11]])
    with pytest.raises(FileExistsError):
        fw.fastq_to_object('S1',fq,ref,tmp_path/'out2',backend='cellranger',output_h5ad=tmp_path/'result.h5ad',memory_gb=64,run=True)
    assert len(seen)==1


def test_fastq_to_h5ad_returns_native_anndata(tmp_path,monkeypatch):
    fq,ref=setup_paths(tmp_path)
    original=synthetic_cellranger(tmp_path/'fixtures'); target=tmp_path/'out/S1'
    def execute(argv,**kw):
        shutil.copytree(original,target); (target/'outs/possorted_genome_bam.bam').touch()
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(fw.shutil,'which',lambda tool:sys.executable)
    monkeypatch.setattr(fw.subprocess,'run',execute)
    a=fastq_to_h5ad('S1',fq,ref,tmp_path/'out',output_h5ad=tmp_path/'r.h5ad',backend='cellranger',memory_gb=64,run=True)
    assert isinstance(a,ad.AnnData) and (tmp_path/'r.h5ad').is_file()
    assert ad.read_h5ad(tmp_path/'r.h5ad').uns['sctidy']['fastq_workflow']['backend']=='cellranger'


def test_index_reads_from_bcl2fastq_are_tolerated(tmp_path):
    # Public 10x FASTQ directories ship I1 index reads next to R1/R2.
    fq,ref=setup_paths(tmp_path)
    for lane in ('001','002'): (fq/f'S1_S1_L{lane}_I1_001.fastq.gz').write_bytes(b'')
    (fq/'S1_S1_L001_I2_001.fastq.gz').write_bytes(b'')
    p=plan_cellranger_workflow('S1',fq,ref,tmp_path/'out',n_jobs=2,memory_gb=64)
    argv=p['steps'][0]['argv']
    assert argv[argv.index('--fastqs')+1]==str(fq.resolve()) and argv[argv.index('--sample')+1]=='S1'
    (fq/'S1_S1_L001_R3_001.fastq.gz').write_bytes(b'')
    with pytest.raises(ValueError,match='unsupported FASTQ'):
        plan_cellranger_workflow('S1',fq,ref,tmp_path/'out',n_jobs=2,memory_gb=64)


def test_cellranger_minimal_env_and_martian_log_redaction(tmp_path,monkeypatch):
    """Child env is the allowlist with pinned threads; Martian _log and .mri.tgz [environ] values are redacted."""
    import io, tarfile
    from sctidy._utils import vendor_env as ve
    fake='sctidy-fake-secret-value-0451'
    monkeypatch.setenv('SCTIDY_TEST_API_KEY',fake); monkeypatch.setenv('SCTIDY_TEST_UNLISTED','synthetic')
    monkeypatch.setenv('MRO_SCTIDY_TEST','martian-setting'); monkeypatch.setenv('OMP_NUM_THREADS','7')
    fq,ref=setup_paths(tmp_path); original=synthetic_cellranger(tmp_path/'fixtures'); target=tmp_path/'out/S1'; seen={}
    def execute(argv,**kw):
        env=kw['env']; seen.update(env)
        stamp='2026-11-29 10:00:00 '
        text=('\n'.join(['Martian Runtime - v4.0.14']+[stamp+'[environ] '+k+'='+v for k,v in env.items()]
                        +[stamp+'[runtime] synthetic token '+fake])+'\n').encode()
        shutil.copytree(original,target); (target/'outs/possorted_genome_bam.bam').write_bytes(b'synthetic-bam')
        (target/'_log').write_bytes(text)
        with tarfile.open(target/'S1.mri.tgz','w:gz') as t:
            info=tarfile.TarInfo('S1/_log'); info.size=len(text); t.addfile(info,io.BytesIO(text))
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(fw.shutil,'which',lambda tool:sys.executable)
    monkeypatch.setattr(fw.subprocess,'run',execute)
    p=fw.run_cellranger_workflow('S1',fq,ref,tmp_path/'out',memory_gb=64,run=True)
    allowed=set(ve.BASE_NAMES)|set(ve.THREAD_NAMES)
    assert all(k in allowed or k.startswith(('LC_','MRO_')) for k in seen) and seen['MRO_SCTIDY_TEST']=='martian-setting'
    assert all(seen[k]=='1' for k in ve.THREAD_NAMES)
    assert not {'SCTIDY_TEST_API_KEY','SCTIDY_TEST_UNLISTED'}&set(seen) and fake not in seen.values()
    n=len(seen); expected={'exists':True,'environ_lines':n,'secret_value_lines':1,'redacted_lines':n+1}
    assert p['log_redaction']==[{'path':str(target/'_log'),**expected},{'path':str(target/'S1.mri.tgz'),**expected,'members':['S1/_log']}]
    lines=(target/'_log').read_text().splitlines()
    assert len(lines)==n+2 and all(x.endswith('='+ve.REDACTED) for x in lines if ' [environ] ' in x)
    with tarfile.open(target/'S1.mri.tgz','r:gz') as t: assert t.extractfile('S1/_log').read()==(target/'_log').read_bytes()
    for path in (tmp_path/'out').rglob('*'):
        if path.is_file() and path.suffix!='.tgz': assert fake.encode() not in path.read_bytes()


def test_cellranger_failure_still_redacts(tmp_path,monkeypatch):
    from sctidy._utils import vendor_env as ve
    fq,ref=setup_paths(tmp_path); target=tmp_path/'out/S1'
    def execute(argv,**kw):
        target.mkdir(parents=True)
        (target/'_log').write_text(''.join(f'2026-11-29 10:00:00 [environ] {k}={v}\n' for k,v in kw['env'].items()))
        return SimpleNamespace(returncode=3)
    monkeypatch.setattr(fw.shutil,'which',lambda tool:sys.executable)
    monkeypatch.setattr(fw.subprocess,'run',execute)
    with pytest.raises(RuntimeError,match=r'cellranger_count failed; environment values redacted in \d+ Martian log lines'):
        fw.run_cellranger_workflow('S1',fq,ref,tmp_path/'out',memory_gb=64,run=True)
    assert all(x.endswith('='+ve.REDACTED) for x in (target/'_log').read_text().splitlines())


def test_removed_import_cellranger_result():
    assert not hasattr(fw,'import_cellranger_result')


def test_cellranger_raw_pairs_with_filtered_for_ambient_rna(tmp_path):
    from sctidy.io.object_io import load_samples
    from sctidy.qc.ambient_rna import estimate_ambient_profile, correct_ambient_counts
    extra=('ab1','CD3','Antibody Capture')
    run=synthetic_cellranger(tmp_path,extra_feature=extra); raw_dir=add_raw_matrix(run,extra_feature=extra)
    before={p:p.read_bytes() for p in run.rglob('*') if p.is_file()}
    c=fw._read_cellranger_counts(run,sample_id='S1',matrix='filtered')
    r=fw._read_cellranger_counts(str(run),sample_id='S1',matrix='raw')
    assert r.obs_names.tolist()==list(RAW_BARCODES) and set(r.obs['sample_id'])=={'S1'}
    assert r.var_names.tolist()==c.var_names.tolist()==['SYM','SYM.1']
    np.testing.assert_array_equal(r.X.toarray(),np.asarray(RAW_VALUES).T)
    assert (r.X!=r.layers['counts']).nnz==0 and r.X is not r.layers['counts']
    assert set(c.obs_names)<set(r.obs_names)
    np.testing.assert_array_equal(r[c.obs_names].layers['counts'].toarray(),c.layers['counts'].toarray())
    src=r.uns['sctidy']['sources']
    assert {k:v['kind'] for k,v in src.items()}=={'X':'counts','layer:counts':'counts'}
    assert 'raw (unfiltered' in src['layer:counts']['counting_definition']
    rec=r.uns['sctidy']['fastq_workflow']
    assert rec['matrix']=='raw' and rec['raw_droplets']==5 and rec['raw_genes']==2
    assert rec['counts_path']==str(raw_dir.resolve()) and 'filtered_cells' not in rec
    crec=c.uns['sctidy']['fastq_workflow']
    assert crec['matrix']=='filtered' and crec['filtered_cells']==2 and crec['raw_counts_path']==str(raw_dir.resolve())
    # load_samples on the run directory gives the same names and counts.
    same=load_samples({'S1':run},platform='10x_chromium',matrix='raw',add_qc_metrics=False,return_type='anndata', species='human')['S1']
    assert same.obs_names.equals(r.obs_names) and same.var_names.equals(r.var_names)
    assert (same.X!=r.X).nnz==0
    # The pair satisfies the ambient-RNA provenance checks without renaming.
    profile=estimate_ambient_profile(r,source='layer:counts',capture_column='sample_id',
                                     raw_unfiltered=True,called_cells=c.obs_names)
    assert profile['counters'].loc['S1','n_droplets']==3 and profile['counters'].loc['S1','n_excluded_called']==2
    np.testing.assert_allclose(profile['profile']['S1'].to_numpy(),[0.5,0.5])
    out=correct_ambient_counts(c,profile=profile,contamination=0.2,source='layer:counts',capture_column='sample_id')
    assert out['corrected_counts'].shape==c.shape
    assert all(p.read_bytes()==b for p,b in before.items())


def test_cellranger_raw_h5_preferred(tmp_path):
    run=synthetic_cellranger(tmp_path); add_raw_matrix(run)
    h5=run/'outs'/'raw_feature_bc_matrix.h5'
    write_10x_h5(h5,values=RAW_VALUES,barcodes=RAW_BARCODES)
    r=fw._read_cellranger_counts(run,sample_id='S1',matrix='raw')
    rec=r.uns['sctidy']['fastq_workflow']
    assert rec['counts_format']=='10x-h5' and rec['counts_path']==str(h5.resolve())
    np.testing.assert_array_equal(r.X.toarray(),np.asarray(RAW_VALUES).T)
    c=fw._read_cellranger_counts(run,sample_id='S1',matrix='filtered')
    assert c.uns['sctidy']['fastq_workflow']['raw_counts_path']==str(h5.resolve())
    h5.write_bytes(b'corrupt')
    with pytest.raises((OSError,ValueError)): fw._read_cellranger_counts(run,sample_id='S1',matrix='raw')


def test_cellranger_counts_reader_rejects_bad_inputs(tmp_path):
    run=synthetic_cellranger(tmp_path)
    for bad in ('unfiltered','Raw',None,1):
        with pytest.raises(ValueError,match='matrix must be one of'):
            fw._read_cellranger_counts(run,sample_id='S1',matrix=bad)
    with pytest.raises(FileNotFoundError,match='raw matrix not found'):
        fw._read_cellranger_counts(run,sample_id='S1',matrix='raw')
    with pytest.raises(ValueError,match='invalid sample_id'):
        fw._read_cellranger_counts(run,sample_id='S 1',matrix='filtered')
    # Without a raw matrix the filtered read still works and records its absence.
    c=fw._read_cellranger_counts(run,sample_id='S1',matrix='filtered')
    assert c.uns['sctidy']['fastq_workflow']['raw_counts_path'] is None
