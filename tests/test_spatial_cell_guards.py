"""Doublet and ambient-RNA steps model single cells: spatial spots and bins are rejected."""
import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from sctidy.core._api_utils import require_cells
from sctidy.workflows.ambient_workflow import remove_ambient_rna
from sctidy.qc.doublets import remove_doublets_scdblfinder, run_scdblfinder, run_scrublet
from sctidy.core.tidy_object import sctidy_object


def _spatial(unit):
    x = sparse.csr_matrix(np.ones((6, 4), dtype=np.float32))
    obs = pd.DataFrame({'sample_id': 's1', 'observation_unit': unit},
                       index=[f'b{i}' for i in range(6)])
    a = ad.AnnData(x, obs=obs, var=pd.DataFrame(index=[f'g{i}' for i in range(4)]))
    a.layers['counts'] = x.copy()
    return a


CALLS = [
    (run_scrublet, dict(source='layer:counts', library_column='sample_id')),
    (run_scdblfinder, dict(source='layer:counts', library_column='sample_id')),
    (remove_doublets_scdblfinder, dict(source='layer:counts', library_column='sample_id')),
    (remove_ambient_rna, dict(method='decontx')),
]


@pytest.mark.parametrize('unit', ['spot', 'square_bin'])
@pytest.mark.parametrize('function, options', CALLS, ids=lambda v: getattr(v, '__name__', ''))
def test_spots_and_bins_are_rejected_before_any_work(function, options, unit):
    a = _spatial(unit)
    before = a.copy()
    for data in (a, sctidy_object(a), {'s1': a}):
        if isinstance(data, dict) and function in (run_scrublet, run_scdblfinder):
            continue  # these take one object
        with pytest.raises(ValueError, match='spots and bins are not cells'):
            function(data, **options)
    assert (a.X != before.X).nnz == 0 and a.obs.equals(before.obs)


def test_cells_and_objects_without_the_column_pass():
    require_cells(_spatial('cell'), 'f')
    plain = _spatial('spot')
    del plain.obs['observation_unit']
    require_cells(plain, 'f')
    with pytest.raises(ValueError, match=r"f\(\) models single cells .* spot "):
        require_cells(_spatial('spot'), 'f')
