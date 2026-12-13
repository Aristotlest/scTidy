"""Synthetic donor sensitivity checks. Run from the checkout with python -B -m benchmarks.tidy_samples.sensitivity."""
import argparse
import json

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from sctidy.annotation.markers import summarize_marker_consistency
from sctidy.stats.gsva_analysis import compare_score_conditions
from sctidy.stats.sample_analysis import calibrate_unit_sensitivity, summarize_unit_sensitivity
from sctidy.stats.sample_differential_abundance import run_sample_differential_abundance


def _cells(target, background, matrix):
    """Cells are ordered by donor, then target before background."""
    size = np.array([target, background]).T
    obs = pd.DataFrame({
        'donor': np.repeat([f'd{i}' for i in range(len(size))], size.sum(axis=1)),
        'kind': np.repeat(np.tile(['T', 'B'], len(size)), size.ravel()),
    }, index=[f'c{i}' for i in range(size.sum())])
    return ad.AnnData(sparse.csr_matrix(matrix), obs=obs)


def _markers(a):
    pairs = pd.DataFrame({'cluster': 'T', 'gene_id': a.var_names})
    return summarize_marker_consistency(a, source='X', sample_column='donor', groupby='kind',
                                        markers=pairs, min_cells=3, leave_one_out=True)


def imbalance():
    # The first donor has detection difference -0.5, all seven others +0.1.
    profiles = np.array([[1, 6]] + [[6, 5]] * 7)
    rows = []
    for copies in (1, 10, 100):
        repeats = np.array([copies] + [1] * 7)
        sizes = repeats * 10
        hits = profiles * repeats[:, None]
        values = np.concatenate([np.arange(n) < count for n, pair in zip(sizes, hits)
                                 for count in pair])
        a = _cells(sizes, sizes, values.astype(float)[:, None])
        d = _markers(a)['leave_one_out']
        pooled = float((hits[:, 0].sum() - hits[:, 1].sum()) / sizes.sum())
        np.testing.assert_allclose(d.full_effect, .025, atol=1e-14)
        np.testing.assert_allclose(d.effect_without_unit, [.1] + [.1 / 7] * 7, atol=1e-14)
        rows.append(dict(copies=copies, pooled=pooled, donor_mean=float(d.full_effect.iloc[0])))
    return rows


def rare_support():
    # 8,000 cells. Keep the marker label observed even with no eligible donor.
    rows = []
    for n in (0, 1, 2, 8):
        target = np.zeros(8, dtype=int)
        target[:n] = 3
        if n == 0:
            target[0] = 2
        a = _cells(target, 1000 - target, np.zeros((8000, 1)))
        a.X = sparse.csr_matrix(a.obs.kind.eq('T').to_numpy(float)[:, None])
        d = _markers(a)['leave_one_out']
        left = n - (target >= 3)
        np.testing.assert_array_equal(d.n_eligible_remaining, left)
        np.testing.assert_array_equal(d.status.eq('no_eligible_units'), left == 0)
        np.testing.assert_allclose(d.effect_without_unit, np.where(left > 0, 1., np.nan))
        rows.append(dict(eligible=n, target_cells=int(target.sum()),
                         unavailable=int(d.direction_reversed.isna().sum())))
    return rows


def design_support():
    target = np.array([12, 14, 10, 9, 11, 13, 25, 28, 39, 33, 37, 34])
    a = _cells(target, 100 - target, np.zeros((1200, 1)))
    ids = [f'd{i}' for i in range(12)]
    samples = pd.DataFrame(dict(sample_id=ids, donor=ids, arm=list('AAAAAABBBBBB')))

    def fit(meta):
        return run_sample_differential_abundance(
            a, sample_column='donor', samples=meta, groupby='kind', groups=['T'],
            biological_unit='donor', condition='arm', reference='A', contrast='B',
            categorical_covariates=['batch'], leave_one_out=True)['leave_one_out'].set_index('omitted_unit')

    try:
        fit(samples.assign(batch=samples.arm))
    except ValueError as exc:
        if 'rank deficient' not in str(exc):
            raise
    else:
        raise AssertionError('a completely confounded full fit was accepted')

    # Two treated donors share batch X with all controls. Only X identifies the contrast.
    d = fit(samples.assign(batch=list('XXXXXXXXYYYY')))
    np.testing.assert_array_equal(sorted(d.index[d.status.eq('unit_leverage')]), ['d6', 'd7'])
    y = np.arcsin(np.sqrt(target / 100))
    for i, unit in enumerate(ids):
        other = np.arange(12) != i
        if i in (6, 7):
            assert pd.isna(d.loc[unit, 'effect_without_unit'])
        else:
            expected = y[6:8].mean() - y[:6][other[:6]].mean()
            np.testing.assert_allclose(d.loc[unit, 'effect_without_unit'], expected, atol=1e-12)
    balanced = fit(samples.assign(batch=list('XY' * 6)))
    assert balanced.status.eq('ok').all()
    return dict(confounded='rejected', partial=d.status.value_counts().to_dict(),
                balanced=balanced.status.value_counts().to_dict())


def _run_panel(detection, scores, metadata):
    # Two populations per donor, with the same number of cells per population.
    n, units = scores.shape
    sizes = [detection.shape[2]] * units
    cells = _cells(sizes, sizes, detection.reshape(-1, n))
    marker = _markers(cells)
    score = compare_score_conditions(
        pd.DataFrame(scores, columns=metadata.index, index=[f'p{i}' for i in range(n)]),
        sample_metadata=metadata, condition='arm', biological_unit='donor',
        reference='A', contrast='B', design='independent', descriptive=True, leave_one_out=True)
    # Independent oracle from the generating arrays. Explicitly delete, then average.
    difference = detection[:, 0].mean(axis=1) - detection[:, 1].mean(axis=1)
    want = {'marker': [], 'score': []}
    treated = metadata.arm.eq('B').to_numpy()
    for i in range(units + 1):
        keep = np.arange(units) != i
        want['marker'].append(difference[keep].mean(axis=0))
        want['score'].append(scores[:, keep & treated].mean(axis=1)
                             - scores[:, keep & ~treated].mean(axis=1))
    inputs = dict(marker=marker, score=score)
    for name, result in inputs.items():
        table = result['leave_one_out']
        np.testing.assert_array_equal(table.omitted_unit, np.tile(metadata.donor, n))
        np.testing.assert_allclose(table.full_effect, np.repeat(want[name][-1], units), atol=1e-13)
        np.testing.assert_allclose(table.effect_without_unit, np.array(want[name][:-1]).T.ravel(), atol=1e-13)
    return inputs, want


def _draw(rng):
    detection = (rng.random((8, 2, 32, 16)) < .5).astype(float)
    detection[:, 0, :, 0] = rng.random((8, 32)) < .42
    scores = rng.normal(0., .35, (16, 8))
    scores[0, 4:] -= .25
    return detection, scores


def _changes(want):
    # Independent calculation using explicit deletions. Ignore roundoff near exact zeros.
    changes = {}
    for name, values in want.items():
        full, reduced = values[-1], np.array(values[:-1])
        flipped = (np.sign(full) * np.sign(reduced) < 0)
        flipped &= (np.abs(full) > 1e-13) & (np.abs(reduced) > 1e-13)
        changes[name] = np.where(flipped, np.abs(full - reduced), 0.).max(axis=1)
    return changes


def _joint(changes, scales):
    # Two distinct methods, so the smaller maximum sets the joint score.
    return np.minimum(changes['marker'] / scales['marker'], changes['score'] / scales['score'])


def _reference(n, controls, seed, meta, scales):
    rng = np.random.default_rng([seed, 1])
    maxima = []

    def panels():
        for _ in range(controls):
            detection, scores = _draw(rng)
            inputs, want = _run_panel(detection[..., :n], scores[:n], meta)
            maxima.append(_joint(_changes(want), scales).max())
            yield inputs

    reference = calibrate_unit_sensitivity(panels(), scales=scales)
    np.testing.assert_allclose(reference.max_joint_change, maxima, atol=1e-13)
    return reference, np.asarray(maxima)


def simulate(trials, seed, controls=0):
    """Compare donor flags with a known perturbation and with matched unmodified data."""
    if trials < 1:
        raise ValueError('trials must be positive')
    rng = np.random.default_rng(seed)
    meta = pd.DataFrame(dict(donor=[f'd{i}' for i in range(8)], arm=list('AAAABBBB')),
                        index=[f's{i}' for i in range(8)])
    if controls < 0:
        raise ValueError('controls must be nonnegative')
    scales = {'marker': .05, 'score': .25}
    thresholds = {'default': {}, 'filtered': scales}
    if controls:
        thresholds['reference'] = {}
        references = {n: _reference(n, controls, seed, meta, scales) for n in (1, 16)}
    counts = {(n, policy): dict(hits=0, sole_hits=0, newly_flagged_hits=0,
                                other_flags=0, control_flags=0, control_runs_flagged=0)
              for n in (1, 16) for policy in thresholds}
    for _ in range(trials):
        # Reuse the same draw for both panel sizes and for the matched control.
        detection, scores = _draw(rng)
        donor = rng.integers(4, 8)
        matched = {}
        for planted in (False, True):
            if planted:
                detection[donor, :, :, 0] = np.array([[1.], [0.]])
                scores[0, donor] += 2.
            for n in (1, 16):
                inputs, want = _run_panel(detection[..., :n], scores[:n], meta)
                changes = _changes(want)
                for policy, cutoffs in thresholds.items():
                    if policy == 'reference':
                        ref, maxima = references[n]
                        report = summarize_unit_sensitivity(inputs, reference=ref)
                        rows = report['summary'].set_index('omitted_unit').loc[meta.donor]
                        joint = _joint(changes, scales)
                        tails = (1 + (maxima[:, None] >= joint).sum(axis=0)) / (controls + 1)
                        np.testing.assert_allclose(rows.joint_change, joint, atol=1e-13)
                        np.testing.assert_array_equal(rows.reference_tail, tails)
                        flags, expected = rows.reference_tail.le(.05), tails <= .05
                    else:
                        report = summarize_unit_sensitivity(inputs, min_abs_change=cutoffs)
                        flags = report['summary'].set_index('omitted_unit').loc[meta.donor, 'multiple_methods']
                        expected = np.logical_and.reduce([(v > 0) & (v >= cutoffs.get(k, 0.))
                                                          for k, v in changes.items()])
                    np.testing.assert_array_equal(flags.to_numpy(dtype=bool), expected)
                    count = counts[n, policy]
                    if planted:
                        hit = bool(flags.iloc[donor])
                        count['hits'] += int(hit)
                        count['sole_hits'] += int(hit and flags.sum() == 1)
                        count['newly_flagged_hits'] += int(hit and not matched[n, policy])
                        count['other_flags'] += int(flags.sum()) - int(hit)
                    else:
                        matched[n, policy] = bool(flags.iloc[donor])
                        count['control_flags'] += int(flags.sum())
                        count['control_runs_flagged'] += int(flags.any())
    return [dict(targets_per_method=n, policy=policy, cutoffs=thresholds[policy],
                 **(dict(n_controls=controls, scales=scales, tail_cutoff=.05) if policy == 'reference' else {}),
                 planted_donors=trials, other_donors=7*trials, control_donors=8*trials,
                 misses=trials-row['hits'], **row) for (n, policy), row in counts.items()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trials', type=int, default=100)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--controls', type=int, default=0,
                        help='independent calibration panels per target count, zero disables calibration')
    args = parser.parse_args()
    if args.trials < 1 or args.seed < 0 or args.controls < 0:
        parser.error('trials must be positive and seed and controls must be nonnegative')
    report = dict(seed=args.seed, trials=args.trials, imbalance=imbalance(),
                  rare=rare_support(), design=design_support(),
                  simulation=simulate(args.trials, args.seed, args.controls))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
