import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from pandas.testing import assert_frame_equal
from sctidy.plotting.embedding_plotting import prepare_umap as prepare, plot_umap as plot


def data():
    a=AnnData(np.arange(6,dtype=float)[:,None],
        obs=pd.DataFrame({'celltype':['10','2',None,'2','10',''],
            'patient':['P1']*3+['P2']*3,'score':[2,0,np.nan,5,3,1]},index=list('abcdef')),
        var=pd.DataFrame(index=['gene']))
    a.obsm['X_umap']=np.array([[0.,0],[1,2],[2,1],[3,4],[4,3],[5,5]])
    return a


def test_category_counts_medians_and_metadata():
    a=data();obs=a.obs.copy(deep=True);xy=a.obsm['X_umap'].copy()
    n=prepare(a,cell_type_column='celltype',split_by='patient')
    assert n['df'].ColorValue.cat.categories.tolist()==['2','10','unassigned']
    assert n['df'].selected.all() and 'obs:patient' in n['df']
    sums=n['counts'].groupby('Split',observed=True).percent.sum()
    np.testing.assert_allclose(sums,[100,100])
    assert n['counts'].n.sum()==6
    m=n['medians']; row=m.loc[m.Split.eq('P2') & m.ColorValue.eq('10')].iloc[0]
    assert row.umap_1==4 and row.umap_2==3
    assert_frame_equal(a.obs,obs);np.testing.assert_array_equal(a.obsm['X_umap'],xy)


def test_selection_and_continuous_order_sources():
    n=prepare(data(),cell_type_column='celltype',filter_unassigned=True,split_by='patient',split_levels=['P2'])
    assert n['df'].selected.sum()==2
    n=prepare(data(),features='score',source='obs')
    assert n['df'].loc[n['df'].selected,'ColorValue'].tolist()==[0,1,2,3,5]
    assert n['df'].shape[0]==6 and n['df'].selected.sum()==5
    assert n['counts'].empty
    t=prepare(data(),features='gene',source='X')
    np.testing.assert_array_equal(t['df'].ColorValue,np.arange(6))
    with pytest.raises(ValueError):prepare(data(),features='gene')
    panels=prepare(data(),features=['gene'],source='X')
    assert list(panels['feature_panels'])==['gene']


def test_umap_expanded_palette_and_partial_override():
    from sctidy.plotting.palettes import sctidy_palette

    labels = [f'g{i}' for i in range(1, 19)]
    obs = pd.DataFrame({'group': labels[::-1]}, index=labels)
    a = AnnData(np.zeros((18, 1)), obs=obs)
    a.obsm['X_umap'] = np.arange(36, dtype=float).reshape(18, 2)
    prepared = prepare(a, cell_type_column='group')
    expected = sctidy_palette(18, 'topic_regulatory')
    assert len(set(expected)) == 18
    default = plot(prepared, show=False)
    assert list(default.scales.get_scales('color').map(labels)) == expected

    override = {'g2': '#123456'}
    custom = plot(prepared, color_values=override, show=False)
    assert list(custom.scales.get_scales('color').map(labels)) == [expected[0], '#123456', *expected[2:]]
    assert override == {'g2': '#123456'}


def test_split_categorical_partial_palette_counts_draw_save():
    n=prepare(data(),cell_type_column='celltype',split_by='patient')
    before=n['df'].copy(deep=True)
    p=plot(n,color_values={'2':'red'},count_position=0,facet_n_columns=2)
    p.draw()
    assert len(p.layout.layout)==2
    # R layer order: points, median labels (label_repel=TRUE default), count text.
    assert p.layers[1]._data.ColorValue.tolist()==n['medians'].ColorValue.tolist()
    assert len(p.layers[2]._data)==2   # one count block per panel
    with tempfile.TemporaryDirectory() as d:
        f=Path(d)/'umap.png';p.save(f,width=6,height=4,dpi=80,verbose=False)
        assert f.stat().st_size>1000
    assert_frame_equal(n['df'],before)
    labeled=plot(n,label_repel=True,show_counts=False)
    labeled.draw()
    with tempfile.TemporaryDirectory() as d:
        f=Path(d)/'labels.png';labeled.save(f,dpi=70,verbose=False);assert f.stat().st_size>1000
    assert_frame_equal(n['df'],before)


def test_count_labels_one_multiline_block_per_panel():
    # R: one geom_text row per panel; lines joined with "\n" in category order;
    # x = max(Dim_1) - count_position, y = max(Dim_2) over the drawn cells.
    n=prepare(data(),cell_type_column='celltype',split_by='patient',filter_unassigned=True)
    p=plot(n,count_position=1,label_repel=False)
    p.draw()
    counts=p.layers[1]._data
    np.testing.assert_allclose(counts._x,[3,3])      # max drawn Dim_1 (e: 4) - 1
    np.testing.assert_allclose(counts._y,[4,4])      # max drawn Dim_2 (d: 4)
    assert counts.label.tolist()==['2: 50.00% 0.00k\n10: 50.00% 0.00k']*2


def test_count_size_sets_the_count_text_size():
    # count_size is in ggplot2 mm (geom_text size); the default 3.2 keeps the former size.
    from sctidy.plotting.embedding_plotting import _PT
    n=prepare(data(),cell_type_column='celltype')
    default=plot(n,label_repel=False)
    larger=plot(n,label_repel=False,count_size=6)
    assert default.layers[1].geom.aes_params['size']==pytest.approx(3.2*_PT)
    assert larger.layers[1].geom.aes_params['size']==pytest.approx(6*_PT)
    larger.draw()
    for bad in (0,-1,float('nan'),True,'6'):
        with pytest.raises(ValueError,match='count_size'):
            plot(n,count_size=bad)


def test_continuous_legend_squish_does_not_change_values():
    n=prepare(data(),features='gene',source='X',split_by='patient')
    p=plot(n,expression_range=(1,3),expression_colors=['black','yellow'])
    p.draw()
    np.testing.assert_array_equal(p.data.ColorValue,np.arange(6))
    with tempfile.TemporaryDirectory() as d:
        f=Path(d)/'gene.png';p.save(f,width=6,height=3,dpi=80,verbose=False)
        assert f.stat().st_size>1000
    with pytest.raises(ValueError):plot(n,color_values=['red'])
    # R drops cells with nonfinite coordinates (message) instead of failing.
    a=data();a.obsm['X_umap'][0,0]=np.nan
    n=prepare(a,cell_type_column='celltype')
    assert n['df'].selected.tolist()==[False]+[True]*5 and n['counts'].n.sum()==5
    assert n['n_invalid']==1
    with pytest.warns(UserWarning,match='Removed 1 cells with nonfinite'):plot(n)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        plot(prepare(data(),cell_type_column='celltype'))          # nothing removed: no warning
    a.obsm['X_umap'][:,0]=np.inf
    with pytest.raises(ValueError,match='No finite'):prepare(a,cell_type_column='celltype')
