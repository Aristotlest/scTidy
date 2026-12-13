"""Small CI cases from the synthetic donor stress benchmark."""
import json

import numpy as np
import pytest

from benchmarks.tidy_samples.sensitivity import design_support, imbalance, rare_support, simulate


def test_cell_multiplicity_can_reverse_pooled_detection_only():
    rows = imbalance()
    np.testing.assert_allclose([r['pooled'] for r in rows], [.025, -43 / 170, -493 / 1070])
    np.testing.assert_allclose([r['donor_mean'] for r in rows], .025)


def test_rare_target_support_tracks_donors_after_deletion():
    rows = rare_support()
    assert [r['target_cells'] for r in rows] == [2, 3, 6, 24]
    assert [r['unavailable'] for r in rows] == [8, 1, 0, 0]


def test_batch_overlap_controls_hc3_availability():
    result = design_support()
    assert result['confounded'] == 'rejected'
    assert result['partial'] == {'unit_leverage': 2, 'ok': 10}
    assert result['balanced'] == {'ok': 12}


def test_matched_controls_thresholds_and_reproducibility():
    rows = simulate(trials=3, seed=42)
    assert json.loads(json.dumps(rows, allow_nan=False)) == simulate(trials=3, seed=42)
    keyed = {(r['targets_per_method'], r['policy']): r for r in rows}
    for row in rows:
        assert row['hits'] + row['misses'] == row['planted_donors'] == 3
        assert 0 <= row['sole_hits'] <= row['hits']
        assert 0 <= row['newly_flagged_hits'] <= row['hits']
        assert 0 <= row['other_flags'] <= row['other_donors'] == 21
        assert 0 <= row['control_runs_flagged'] <= row['control_flags'] <= row['control_donors'] == 24
    for field in ['hits', 'control_flags', 'other_flags', 'control_runs_flagged']:
        for n in [1, 16]:
            assert keyed[n, 'filtered'][field] <= keyed[n, 'default'][field]
        for policy in ['default', 'filtered']:
            assert keyed[1, policy][field] <= keyed[16, policy][field]
    with pytest.raises(ValueError, match='positive'):
        simulate(0, 42)


def test_calibration_uses_separate_controls_and_preserves_matched_draws():
    rows = simulate(2, seed=53, controls=3)
    assert [r for r in rows if r['policy'] != 'reference'] == simulate(2, seed=53)
    refs = [r for r in rows if r['policy'] == 'reference']
    assert [r['targets_per_method'] for r in refs] == [1, 16]
    # Three controls give a minimum tail of 1/4, above the prespecified 0.05.
    assert all(r['hits'] == r['other_flags'] == r['control_flags'] == 0 for r in refs)
    with pytest.raises(ValueError, match='controls'):
        simulate(2, seed=53, controls=-1)
