from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPOSITORY = Path(__file__).resolve().parents[2]
if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))

from intervention_analysis.run_geo_biometaclock_gse import summarize_comparisons


class GeoSummarySignatureRegressionTests(unittest.TestCase):
    def test_signature_column_does_not_change_donor_level_statistics(self) -> None:
        rows = []
        differences = np.array([1.0, 2.0, 3.0, 4.0])
        controls = np.array([10.0, 11.0, 13.0, 12.0])
        for donor_index, (control, difference) in enumerate(zip(controls, differences), 1):
            for group, value in (("control", control), ("experiment", control + difference)):
                rows.append({
                    "comparison_id": "cmp_paired",
                    "gse_id": "GSE123",
                    "comparison_name": "synthetic paired comparison",
                    "canonical_comparison_id": "cmp_paired",
                    "analysis_method": "donor_level_paired_no_age_correction",
                    "group": group,
                    "donor_id": f"donor_{donor_index}",
                    "sample_id": f"gsm_{donor_index}_{group}",
                    "chronological_age": float(60 + donor_index),
                    "predicted_bioage": float(value),
                    "analysis_predicted_age": float(value),
                    # The two samples must still group together by donor.
                    "sample_signature_id": f"signature_{donor_index}_{group}",
                })
        with_signature = pd.DataFrame(rows)
        without_signature = with_signature.drop(columns="sample_signature_id")

        results_with, donor_with = summarize_comparisons(with_signature)
        results_without, donor_without = summarize_comparisons(without_signature)

        pd.testing.assert_frame_equal(donor_with, donor_without)
        pd.testing.assert_frame_equal(results_with, results_without)
        result = results_with.iloc[0]
        expected_test = stats.ttest_rel(controls + differences, controls)
        self.assertEqual(result["gse_id"], "GSE123")
        self.assertAlmostEqual(result["mean_diff_experiment_minus_control"], 2.5)
        self.assertAlmostEqual(result["test_statistic_experiment_minus_control"],
                               float(expected_test.statistic))
        self.assertAlmostEqual(result["two_sided_p_value"], float(expected_test.pvalue))


if __name__ == "__main__":
    unittest.main()
