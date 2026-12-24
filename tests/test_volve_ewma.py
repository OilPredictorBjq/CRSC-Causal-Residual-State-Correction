"""Coverage, aggregation and fixed-strength safeguards for Volve EWMA."""
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from crsc.archive import CONFIG, RESULTS, read, settings
from crsc.evaluation import check
from experiments.volve_ewma import fixed_ewma, summarize, validate_claims, validate_inputs


class VolveEwmaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parameters = settings(CONFIG / 'volve_ewma.json')
        cls.units = read(RESULTS / 'comparisons/volve_ewma_units.csv')

    def test_nine_case_coverage(self):
        validate_inputs(self.parameters, self.units)
        self.assertEqual(self.units.groupby(['model', 'horizon']).site.nunique().tolist(), [4] * 9)
        self.assertEqual(self.units.groupby(['model', 'horizon']).seed.nunique().tolist(), [5] * 9)

    def test_missing_case_rejected(self):
        incomplete = dict(self.parameters)
        incomplete.pop('oil_transformer_14')
        with self.assertRaises(ValueError):
            validate_inputs(incomplete, self.units)

    def test_fixed_output_not_adaptive(self):
        shadow = np.arange(15, dtype=float).reshape(3, 5)
        with patch('experiments.volve_ewma.run', return_value={'shadow': shadow, 'prediction': np.full(3, -99.)}) as mocked:
            np.testing.assert_array_equal(fixed_ewma({'id': 'example'}, 0.05), shadow[:, -1])
            mocked.assert_called_once_with({'id': 'example'}, 'EWMA', {'alpha': 0.05})

    def test_equal_weight_aggregation(self):
        frame = pd.DataFrame(dict(dataset=['Volve'] * 2, model=['test'] * 2, horizon=[1, 1], n=[1, 100],
                                  base_RMSE=[1., 9.], base_MAE=[1., 9.], kf_RMSE=[2., 6.], kf_MAE=[2., 6.],
                                  ewma_RMSE=[4., 8.], ewma_MAE=[4., 8.]))
        summary = summarize(frame).iloc[0]
        self.assertEqual(summary.kf_RMSE, 4.)
        self.assertEqual(summary.ewma_RMSE, 6.)
        self.assertEqual(summary.units, 2)

    def test_seven_day_reference_unchanged(self):
        existing = read(RESULTS / 'comparisons/A_units.csv')
        existing = existing[(existing.dataset == 'Volve') & (existing.method == 'EWMA') & (existing['mode'] == 'fixed')]
        expected = existing.rename(columns={'RMSE': 'ewma_RMSE', 'MAE': 'ewma_MAE'})
        check(self.units[self.units.horizon == 7], expected, ['id'], ['n', 'ewma_RMSE', 'ewma_MAE'])

    def test_primary_references_unchanged(self):
        primary = read(RESULTS / 'unit_metrics.csv')
        primary = primary[(primary.dataset == 'Volve') & (primary.phase == 'evaluation')]
        primary = primary.rename(columns={'original_RMSE': 'kf_RMSE', 'original_MAE': 'kf_MAE'})
        check(self.units, primary, ['id'], ['n', 'base_RMSE', 'base_MAE', 'kf_RMSE', 'kf_MAE'])

    def test_paper_claims_and_counterexamples(self):
        summary = summarize(self.units)
        validate_claims(summary)
        exceptions = set(zip(summary.loc[~summary.kf_lower_RMSE, 'model'], summary.loc[~summary.kf_lower_RMSE, 'horizon']))
        self.assertEqual(exceptions, {('lstm', 1), ('xgboost', 14)})
        summary.loc[summary.model == 'lstm', 'kf_lower_RMSE'] = False
        with self.assertRaises(ValueError):
            validate_claims(summary)


if __name__ == '__main__':
    unittest.main(verbosity=2)
