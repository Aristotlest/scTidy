"""Stress the same reference rule under changes to the joint distribution."""
import argparse
import json

import numpy as np
import pandas as pd

from benchmarks.tidy_samples.sensitivity import _changes, _joint, _run_panel
from sctidy.stats.sample_analysis import calibrate_unit_sensitivity, summarize_unit_sensitivity


def simulate(scenario, *, seed, controls, trials):
    n = 16 if scenario == 'more_units' else 8
    meta = pd.DataFrame({'arm': ['A'] * (n // 2) + ['B'] * (n // 2),
                         'donor': [f'd{i}' for i in range(n)]}, index=[f's{i}' for i in range(n)])
    scales = {'marker': .05, 'score': .25}
    calibrate, evaluate, choose = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3)]

    def draw(rng, noise=.35):
        x = (rng.random((n, 2, 32, 16)) < .5).astype(float)
        x[:, 0, :, 0] = rng.random((n, 32)) < .42
        y = rng.normal(0, noise, (16, n))
        y[0, n//2:] -= .25
        if scenario == 'correlated':
            # Eight pairs of perfectly correlated targets, preserving marginal distributions.
            x[..., 8:] = x[..., :8]
            y[8:] = y[:8]
        return x, y

    maxima = []
    def panels():
        for _ in range(controls):
            inputs, want = _run_panel(*draw(calibrate), meta)
            maxima.append(_joint(_changes(want), scales).max())
            yield inputs

    ref = calibrate_unit_sensitivity(panels(), scales=scales)
    np.testing.assert_allclose(ref.max_joint_change, maxima, atol=1e-13)
    count = 2 if scenario == 'two_units' else 1
    result = dict(scenario=scenario, seed=seed, trials=trials, controls=controls, units=n,
                  planted=trials * count, hits=0, exact_sets=0, other_flags=0, controls_flagged=0)
    for _ in range(trials):
        x, y = draw(evaluate, noise=.7 if scenario == 'noise_shift' else .35)
        selected = choose.choice(np.arange(n//2, n), size=count, replace=False)
        for planted in (False, True):
            if planted:
                x[selected, 0, :, 0] = 1.
                x[selected, 1, :, 0] = 0.
                y[0, selected] += 2.
            inputs, want = _run_panel(x, y, meta)
            out = summarize_unit_sensitivity(inputs, reference=ref)['summary'].set_index('omitted_unit')
            tail = out.loc[meta.donor, 'reference_tail'].to_numpy()
            joint = _joint(_changes(want), scales)
            expected = (1 + (np.asarray(maxima)[:, None] >= joint).sum(axis=0)) / (controls + 1)
            np.testing.assert_array_equal(tail, expected)
            flags = tail <= .05
            if planted:
                hits = int(flags[selected].sum())
                result['hits'] += hits
                result['exact_sets'] += int(hits == count == int(flags.sum()))
                result['other_flags'] += int(flags.sum()) - hits
            else:
                result['controls_flagged'] += int(flags.any())
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scenario', choices=['baseline', 'more_units', 'correlated', 'noise_shift', 'two_units'])
    parser.add_argument('--controls', type=int, default=199)
    parser.add_argument('--trials', type=int, default=100)
    parser.add_argument('--seed', type=int, default=317)
    args = parser.parse_args()
    if min(args.trials, args.controls) < 1:
        parser.error('trials and controls must be positive')
    print(json.dumps(simulate(**vars(args)), allow_nan=False))
