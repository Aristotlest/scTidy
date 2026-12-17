# Hierarchical consensus of label predictions

```python
from sctidy.annotation.consensus import consensus_labels

consensus_labels(data, columns, *, hierarchy, min_agree=None, abstain=None,
                 return_type='query', key_added='consensus', overwrite=False,
                 inplace=False)
```

Reference-based annotation methods (SingleR, CellTypist, Seurat anchor
transfer) often agree on the broad cell class but not on the fine label.
`consensus_labels` combines their prediction columns with a label tree: where
the methods name the same label it is kept, and where they disagree the
result moves up to the deepest node they share (their lowest common
ancestor). A cell predicted `PT` by one method and `DT` by another becomes
`nephron`, not an arbitrary choice between the two; predictions in different
branches (`PT` versus `macrophage`) give no label.

## Inputs

* `columns`: two or more `obs` columns of predicted labels, for example
  `singler_labels`, `celltypist_labels` and `transfer_predicted_id`. Missing
  values, and any label listed in `abstain` (such as `'Unassigned'`), are not
  counted as predictions.
* `hierarchy`: the label tree, either
  * a mapping `label -> ancestors` listed root first, e.g.
    `{'PT': ['epithelial', 'nephron'], 'DT': ['epithelial', 'nephron']}`
    (the label may also end the list), or
  * a DataFrame with one column per level, coarse to fine, one path per row
    (missing values end a path early), e.g. a `level1`/`level2` annotation
    table.

  Node names must be unique in the tree (a name with two different parents
  raises). Every predicted label must be a node at any depth; a label missing
  from the tree raises, listing the missing labels.

## Rule

For each cell, let *n* be the number of non-missing predictions.

* `min_agree=None` (default): the result is the deepest node that all *n*
  predictions lie under. If all predictions are that node the status is
  `agree`; if they only share an ancestor it is `ancestor`; if they share no
  node, the label is missing and the status is `conflict`.
* `min_agree=k`: the result is the deepest node supported by at least *k*
  predictions. Status `agree` (all *n* predictions are that label), `majority`
  (at least *k* are, others dissent) or `ancestor` (resolved at a coarser
  node). If two nodes at one depth tie, the search moves up a level; if no
  node reaches *k* (including *n* < *k*) the status is `conflict`.
* No predictions: status `none`.

A prediction that is itself an internal node (e.g. a method predicting
`nephron`) supports that node and its ancestors only.

## Outputs

`return_type='query'` returns a copy (or the input with `inplace=True`) with
obs `<key>_label` (categorical, NaN for `conflict`/`none`), `<key>_status`,
`<key>_n_agree` (predictions under the result), `<key>_n_voters`
(non-missing predictions) and `<key>_depth` (1 = top level, 0 without a
label), and the record `uns['sctidy']['annotation']['consensus_labels'][key]`
(`columns`, `min_agree`, `abstain`, the tree as label -> path, status counts).
`'predictions'` returns the five columns as a DataFrame; `'both'` returns
`{'query', 'predictions'}`. Existing outputs require `overwrite=True`.

## Choosing methods

On the fetal-kidney leave-one-dataset-out benchmark (11 held-out datasets,
default parameters), CellTypist alone gave a label consistent with the author
annotation hierarchy for 71% of cells; the unanimous consensus of CellTypist
and Seurat LogNormalize anchor transfer raised this to 81%, leaving 9% of
cells without a label (predictions in different compartments). Three methods
gave 82% and all four (adding SingleR and SCT transfer) 78%, because each
extra method adds disagreements. Use `n_agree`, `status` and the per-method
scores to decide which cells need review.
