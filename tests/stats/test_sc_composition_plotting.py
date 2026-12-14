import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from sctidy.stats.composition_plotting import (
    prepare_cell_type_percentage as prepare,
    plot_cell_type_percentage as plot,
)

def meta():
 return pd.DataFrame({'group':['s1']*5+['s2']*4,'celltype':['A','A','B','C','C','A','B','B','C']},index=[f'c{i}' for i in range(9)])

def test_counts_orders_zero_categories_and_source_immutable():
 m=meta();before=m.copy(deep=True);p=prepare(m,groupby='group',group_order=['s2','s1'],cell_type_order=['C','B','A'])
 t=p['table'];assert p['group_levels']==['s2','s1'] and p['cell_type_levels']==['C','B','A']
 assert t.loc[(t.group=='s1')&(t.cell_category=='B'),'n'].iloc[0]==1
 assert t.loc[(t.group=='s2')&(t.cell_category=='C'),'n'].iloc[0]==1
 np.testing.assert_allclose(t.groupby('group',observed=False).percentage.sum(),[100,100])
 pd.testing.assert_frame_equal(m,before)

def test_render_labels_lines_and_invalid_inputs():
 p=plot(prepare(meta(),groupby='group',cell_type_order=['A','B','C']),color_values={'A':'red','B':'blue','C':'green'},show_value=True,show_line=True)
 p.draw()
 with tempfile.TemporaryDirectory() as d:
  f=Path(d)/'composition.png';p.save(f,width=6,height=4,dpi=80,verbose=False);assert f.stat().st_size>1000
 with pytest.raises(ValueError):prepare(meta(),groupby='group',group_order=['s1','s1'])
 with pytest.raises(ValueError):plot(prepare(meta(),groupby='group'),color_values={'A':'bad','B':'blue','C':'green'})

def _drawn(p):
 from matplotlib.text import Text
 fig=p.draw();ax=fig.axes[0]
 # plotnine draws the axis title as a figure text, not ax.yaxis.label.
 title,=[t.get_fontsize() for t in fig.findobj(Text) if t.get_text()=='Cell proportion']
 return ({l.get_fontsize() for l in ax.get_xticklabels()},{l.get_rotation() for l in ax.get_xticklabels()},
         {l.get_fontsize() for l in ax.get_yticklabels()},title,
         {t.get_fontsize() for t in ax.texts if '(n=' in t.get_text()})

def test_axis_title_text_angle_and_value_sizes():
 pr=prepare(meta(),groupby='group')
 # Defaults are the former fixed values; value_size is in ggplot2 mm (3 mm = 8.54 pt).
 x,rot,y,title,value=_drawn(plot(pr))
 assert (x,rot,y,title)==({12.0},{30.0},{11.7},13.0) and sorted(value)==pytest.approx([3*72.27/25.4])
 x,rot,y,title,value=_drawn(plot(pr,y_axis_title_size=20,y_axis_text_size=6,x_axis_text_size=16,
                                 x_axis_text_angle=90,value_size=5))
 assert (x,rot,y,title)==({16.0},{90.0},{6.0},20.0) and sorted(value)==pytest.approx([5*72.27/25.4])
 assert _drawn(plot(pr,x_axis_text_angle=0))[1]=={0.0}
 for name in ('y_axis_title_size','y_axis_text_size','x_axis_text_size','value_size'):
  for bad in (0,-1,float('nan'),True,'9'):
   with pytest.raises(ValueError,match=name):plot(pr,**{name:bad})
 for bad in (float('inf'),True,'30'):
  with pytest.raises(ValueError,match='x_axis_text_angle'):plot(pr,x_axis_text_angle=bad)
