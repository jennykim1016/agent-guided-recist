"""Dataset-free checks of the released geometry and analysis contracts."""
import importlib.util
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'analysis'))
from axis_geometry import axes_from_slice, check_geometry
from response_core import category, build_responses

spec = importlib.util.spec_from_file_location('release_statistics', ROOT / 'analysis/statistics.py')
statistics = importlib.util.module_from_spec(spec)
spec.loader.exec_module(statistics)


class MethodsTests(unittest.TestCase):
    def test_geometry_spacing_rotation_holes(self):
        check_geometry()

    def test_separated_component_affects_long_axis(self):
        mask = np.zeros((30, 90), dtype=bool)
        mask[10:15, 10:15] = True
        single = axes_from_slice(mask, np.ones(2))['long_axis_mm']
        mask[10:15, 75:80] = True
        self.assertGreater(axes_from_slice(mask, np.ones(2))['long_axis_mm'], single * 5)

    def test_progression_requires_both_relative_and_absolute_increase(self):
        self.assertEqual(category([12.], [False], 10., 10.), 'SD')
        self.assertEqual(category([15.], [False], 10., 10.), 'PD')
        self.assertEqual(category([7.], [False], 10., 10.), 'PR')

    def test_missing_visit_does_not_poison_later_complete_visit(self):
        # Synthetic records only: one target, complete baseline, missing visit,
        # and later complete visit reaching the PR threshold.
        refs = [dict(date=str(i), lesion='T', case_id=f'fake_{i}', patient_id='synthetic',
                     reference_state='present', is_lymph_node=False,
                     reference_sa_mm=5., reference_la_mm=length,
                     reported_target_response=None if i == 0 else 'PR')
                for i, length in enumerate([20., 15., 14.])]
        measurements = {(f'fake_{i}', 'baseline'): dict(axes=dict(report_slice=dict(long_axis_mm=v, short_axis_mm=5.)))
                        for i, v in [(0, 20.), (2, 14.)]}
        result = build_responses(refs, measurements, 'baseline', 'report_slice', True)
        self.assertEqual(result[1]['predicted_target_response'], 'NE')
        self.assertEqual(result[2]['predicted_target_response'], 'PR')
        self.assertEqual(result[2]['previous_nadir_sod_mm'], 20.)

    def test_bootstrap_keeps_observations_clustered_and_observation_weighted(self):
        ids = ['A', 'B', 'B', 'B']
        result = statistics.paired_cluster_bootstrap(ids, [0.]*4, [1., 0., 0., 0.], resamples=1000)
        rng = np.random.default_rng(20261120)
        draw = rng.integers(0, 2, size=(1000, 2))
        want = np.array([1., 0.])[draw].sum(1) / np.array([1, 3])[draw].sum(1)
        self.assertEqual(result['mean_change'], .25)
        np.testing.assert_array_equal(result['percentile_95_ci'], np.quantile(want, [.025, .975]))


if __name__ == '__main__':
    unittest.main()
