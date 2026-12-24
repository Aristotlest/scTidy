"""Regenerate the two default grouping plots and the expanded palette swatch."""
from pathlib import Path
import sys

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parents[2]))

import anndata as ad
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

from sctidy.plotting.embedding_plotting import plot_umap, prepare_umap
from sctidy.plotting.palettes import sctidy_palette
from sctidy.plotting.visualization import plot_embedding


def main():
    rng = np.random.default_rng(42)
    groups = np.repeat(list('ABCDEF'), 60)
    obs = pd.DataFrame({'group': groups}, index=[f'cell{i}' for i in range(len(groups))])
    data = ad.AnnData(np.zeros((len(groups), 1)), obs=obs)
    centers = np.array([[0, 2], [2, 2], [4, 2], [0, 0], [2, 0], [4, 0]])
    data.obsm['X_umap'] = centers.repeat(60, axis=0) + rng.normal(0, .3, (len(groups), 2))
    style = dict(point_alpha=1, figsize=(7, 4), show=False, dpi=140)
    ax = plot_embedding(data, color='group', point_size=18, **style,
                        save=str(OUT / 'plot_embedding.png'))
    plt.close(ax.figure)
    plot_umap(prepare_umap(data, cell_type_column='group'), point_size=1.8,
              label_repel=False, show_counts=False, **style, save=str(OUT / 'plot_umap.png'))

    fig, ax = plt.subplots(figsize=(10, 3), layout='constrained')
    ax.set(title='topic_regulatory · 18 groups', xlim=(0, 6), ylim=(0, 3))
    ax.set_axis_off()
    for i, color in enumerate(sctidy_palette(18, 'topic_regulatory')):
        x, y = i % 6, 2 - i // 6
        ax.add_patch(Rectangle((x + .03, y + .35), .94, .6, color=color))
        ax.text(x + .5, y + .17, f'{i + 1:02}  {color}', ha='center', va='center', family='monospace')
    fig.savefig(OUT / 'topic_regulatory_18.png', dpi=140)
    plt.close(fig)


if __name__ == '__main__':
    main()
