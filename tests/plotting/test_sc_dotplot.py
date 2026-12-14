import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from scipy.sparse import csr_matrix
from pandas.testing import assert_frame_equal
from sctidy.plotting.dotplot import prepare_dotplot as prepare, plot_dotplot as plot


def data(sparse=False):
    x=np.array([[0.,1.,0.],[2.,1.,0.],[4.,1.,0.],[6.,1.,0.],[8.,1.,0.],[10.,1.,0.]])
    a=AnnData(csr_matrix(np.log1p(x)) if sparse else np.log1p(x),
        obs=pd.DataFrame({'celltype':['A','A','B','B','C','C']},index=list('abcdef')),
        var=pd.DataFrame(index=['g1','constant','zero']))
    a.layers['linear']=csr_matrix(x) if sparse else x.copy()
    return a


def prep(a,**kw):
    return prepare(a,source='X',cell_type_column='celltype',features=['g1','constant','zero'],**kw)


def test_mean_expm1_percent_sample_sd_and_constants():
    t=prep(data(),scale_min=-2)
    g=t.loc[t.feature.eq('g1')]
    np.testing.assert_allclose(g.avg_exp,[1,5,9])
    np.testing.assert_allclose(g.pct_exp,[50,100,100])
    v=np.log1p([1,5,9]); expected=(v-v.mean())/v.std(ddof=1)
    np.testing.assert_allclose(g.avg_exp_scaled,expected)
    assert t.loc[t.feature.isin(['constant','zero']),'avg_exp_scaled'].isna().all()
    assert t.loc[t.feature.eq('zero'),'pct_exp'].eq(0).all()
    assert g.n_valid.eq(2).all()


def test_sparse_dense_and_source_linear_equivalence():
    assert_frame_equal(prep(data()),prep(data(True)))
    t=prepare(data(True),source='layer:linear',input_scale='linear',cell_type_column='celltype',features=['g1','constant','zero'])
    expected=prep(data()); t.attrs={};expected.attrs={}
    assert_frame_equal(t,expected,check_exact=False,rtol=1e-12,atol=1e-12)


def test_group_order_filters_before_scaling_and_na_support():
    a=data();a.X[0,0]=np.nan
    with pytest.warns(UserWarning,match='drops'):
        t=prep(a,group_order=['C','A'],scale_min=-2)
    assert t.group.cat.categories.tolist()==['C','A']
    g=t.loc[t.feature.eq('g1')]
    np.testing.assert_allclose(g.avg_exp,[9,2])
    assert g.n_valid.tolist()==[2,1] and g.n_missing.tolist()==[0,1]
    np.testing.assert_allclose(g.avg_exp_scaled,[1/np.sqrt(2),-1/np.sqrt(2)])


def test_selection_immutability_rng_and_errors():
    a=data(); before=a.X.copy(); obs=a.obs.copy(deep=True);state=np.random.get_state()
    with pytest.warns(UserWarning,match='absent'):
        t=prepare(a,source='X',cell_type_column='celltype',features=['g1','absent'],additional_features=['g1','zero'])
    assert t.feature.cat.categories.tolist()==['g1','zero']
    np.testing.assert_array_equal(a.X,before);assert_frame_equal(a.obs,obs)
    assert np.array_equal(state[1],np.random.get_state()[1])
    with pytest.raises(ValueError):prepare(a,source='X',cell_type_column='celltype',features={'p1':['g1'],'p2':['g1']})
    with pytest.raises(ValueError):prep(a,input_scale='unknown')
    with pytest.raises(ValueError):prep(a,scale_min=4)
    a.X[0,0]=-1
    with pytest.raises(ValueError,match='nonnegative'):prep(a)


def test_unscaled_mean_is_log1p_mean_not_mean_log_and_render():
    t=prep(data(),scale=False)
    np.testing.assert_allclose(t.loc[t.feature.eq('g1'),'avg_exp_scaled'],np.log1p([1,5,9]))
    before=t.copy(deep=True)
    p=plot(t,point_size=8,title='Dotplot',x_axis_text_angle=30)
    fig=p.draw()
    assert {'g1','constant','zero'} <= set(x.get_text() for x in fig.axes[0].get_xticklabels())
    with tempfile.TemporaryDirectory() as d:
        f=Path(d)/'dot.png';p.save(f,width=5,height=3,dpi=80,verbose=False)
        assert f.stat().st_size>1000
    assert not f.exists()
    assert_frame_equal(t,before)


def test_named_feature_panels_render():
    t=prepare(data(),source='X',cell_type_column='celltype',
        features={'Signal':['g1'],'Background':['constant']},additional_features=['zero'])
    # R c(features, list(additional_features)): an unnamed ('') last panel.
    assert t.feature_panel.cat.categories.tolist()==['Signal','Background','']
    p=plot(t);p.draw()
    assert len(p.layout.layout)==3
    with tempfile.TemporaryDirectory() as d:
        f=Path(d)/'panels.png';p.save(f,dpi=70,verbose=False);assert f.stat().st_size>1000


def _drawn_sizes(p, strips):
    from matplotlib.text import Text
    fig=p.draw();ax=fig.axes[0]
    return ({l.get_fontsize() for l in ax.get_xticklabels()},
            {l.get_fontsize() for l in ax.get_yticklabels()},
            {t.get_fontsize() for t in fig.findobj(Text) if t.get_text() in strips})


def test_axis_and_strip_font_sizes():
    t=prepare(data(),source='X',cell_type_column='celltype',
        features={'Signal':['g1'],'Background':['constant']},additional_features=['zero'])
    # Defaults are the former fixed sizes (strips: theme_sctidy(base_size=13) * 0.9).
    assert _drawn_sizes(plot(t),{'Signal','Background'})==({12.0},{12.0},{11.7})
    p=plot(t,x_axis_text_size=7,y_axis_text_size=15,strip_text_size=20)
    assert _drawn_sizes(p,{'Signal','Background'})==({7.0},{15.0},{20.0})
    a=data();a.obs['batch']=['x','y']*3
    rows=prepare(a,source='X',cell_type_column='celltype',features={'Signal':['g1']},facet_column='batch')
    assert _drawn_sizes(plot(rows,strip_text_size=9),{'Signal','x','y'})[2]=={9.0}
    for name in ('x_axis_text_size','y_axis_text_size','strip_text_size'):
        for bad in (0,-1,float('inf'),True,'9'):
            with pytest.raises(ValueError,match=name):
                plot(t,**{name:bad})


def test_sort_by_percent_is_global_within_panel_and_ties_keep_input_order():
    a=data()
    a.X[:,0]=np.log1p([0,1,1,1,0,0])
    a.X[:,1]=np.log1p([1,1,1,1,0,0])
    sorted_table=prepare(a,source='X',cell_type_column='celltype',
        features={'panel':['zero','g1']},sort_by_percent=True)
    assert sorted_table.feature.cat.categories.tolist()==['g1','zero']
    raw=prepare(a,source='X',cell_type_column='celltype',
        features=['zero','g1'],sort_by_percent=False)
    assert raw.feature.cat.categories.tolist()==['zero','g1']
    with pytest.raises(ValueError):prepare(a,source='X',cell_type_column='celltype',
        features=['g1'],sort_by_percent='yes')
