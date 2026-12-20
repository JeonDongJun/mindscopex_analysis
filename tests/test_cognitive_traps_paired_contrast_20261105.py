import unittest
import numpy as np
from scripts import cognitive_traps_paired_contrast_20261105 as s


class PairedContrastTests(unittest.TestCase):
    def test_ratio_scale_invariance_and_zeros(self):
        c, t = np.array([0., 4., 2., 0.]), np.array([0., 0., 2., 5.])
        np.testing.assert_array_equal(s.ratio(c, t), [0, 1, 0, -1])
        np.testing.assert_array_equal(s.ratio(c * 71, t * 71), s.ratio(c, t))

    def test_sign_test_and_conservative_ties(self):
        self.assertEqual(s.sign_p(12, 12), 1/4096)
        self.assertEqual(s.sign_p(0, 0), 1)
        m = s.metrics([1., 1., 0.])
        self.assertEqual(m["sign_p"], .5)
        self.assertEqual(m["positive"], 2)
        self.assertEqual(m["ties"], 1)

    def test_padded_holm_includes_missing_slots(self):
        self.assertEqual(s.holm_padded([1/4096]), [192/4096])
        np.testing.assert_allclose(s.holm_padded([.2, .001], 3), [.4, .003])
        with self.assertRaises(ValueError):
            s.holm_padded([.1] * 193)

    def test_sparse_extraction_is_feature_id_not_slot(self):
        i = np.array([[[8, 3, -1]], [[3, 9, 8]]])
        v = np.array([[[2, 7, 0]], [[4, 6, 5]]], dtype=np.float32)
        actual = s.sparse_dense(i, v, [1, 0], np.array([3, 8, 10]))
        np.testing.assert_array_equal(actual, [[4, 5, 0], [7, 2, 0]])

    def test_discovery_rejects_heldout_worlds(self):
        with self.assertRaises(ValueError):
            s.discovery_rows(None, None, [{"split": "reserved_test"}], {})

    def test_fit_first_and_distinct_layers(self):
        base = dict(model_key="9b", family="belief_bias", top_k=50,
                    fit_qualified=True, discovery_positive_fraction=1,
                    discovery_type_specificity_gap=.8,
                    discovery_prompt_end_centered_FVU=.5)
        rows = [dict(base, layer=1, feature_id=1, discovery_mean_ratio=.99, fit_qualified=False),
                dict(base, layer=20, feature_id=2, discovery_mean_ratio=.9),
                dict(base, layer=20, feature_id=3, discovery_mean_ratio=.8),
                dict(base, layer=21, feature_id=4, discovery_mean_ratio=.7)]
        self.assertEqual([r["feature_id"] for r in s.select_across_layers(rows)], [2, 4])

    def test_negative_coefficients_rejected(self):
        with self.assertRaises(ValueError):
            s.ratio([-1], [2])


if __name__ == "__main__":
    unittest.main()
