import unittest
import numpy as np
from scripts import cognitive_traps_rewrite_contrast_math_20261105 as s


class RewriteContrastTests(unittest.TestCase):
    def test_all_four_roles_and_robust_margin(self):
        c=np.array([[[4.,4.],[4.,0.],[1.,1.],[1.,1.]]])
        r,m=s.world_contrasts(c)
        np.testing.assert_allclose(r,[[.6,1/3]])
        np.testing.assert_allclose(m,[[.6,-1.]])

    def test_both_inactive_is_tie(self):
        r,m=s.world_contrasts(np.zeros((3,4,2)))
        self.assertTrue((r==0).all() and (m==0).all())

    def test_scale_invariance(self):
        a=np.array([[[1.,2.],[5.,1.],[3.,2.],[1.,0.]]])
        for x,y in zip(s.world_contrasts(a),s.world_contrasts(a*7)):
            np.testing.assert_allclose(x,y)

    def test_discovery_rejects_holdout(self):
        with self.assertRaises(ValueError):s.discover_checkpoint(None,None,[{'analysis_split':'direction_check'}],{})

    def test_sparse_uses_feature_namespace_ids(self):
        ids=np.array([[[5,2]],[[2,7]],[[2,5]],[[9,2]]])
        values=np.array([[[3,1]],[[4,5]],[[1,2]],[[3,1]]],dtype='float32')
        c=s.sparse_coefficients(ids,values,[{'indices':[0,1,2,3]}],np.array([2,5]))
        np.testing.assert_array_equal(c,[[[1,3],[4,0],[1,2],[1,0]]])

    def test_fit_first_distinct_layer_selection(self):
        base=dict(model_key='9b',family='belief_bias',top_k=50,branch='TSP_control_high',fit_qualified=True,discovery_strong_fraction=1.,discovery_mean_ratio=.8,discovery_prompt_end_centered_FVU=.4,feature_id=1)
        rows=[dict(base,layer=2,fit_qualified=False),dict(base,layer=25),dict(base,layer=25,feature_id=2),dict(base,layer=26,discovery_mean_ratio=.7)]
        self.assertEqual([r['layer'] for r in s.select_candidates(rows)],[25,26])

    def test_ties_are_failures_sign_p_not_confirmation(self):
        self.assertEqual(s.describe([1,1,0])['unadjusted_sign_p'],.5)
        self.assertEqual(s.describe([1,1,1])['unadjusted_sign_p'],.125)


if __name__=='__main__':unittest.main()
