import unittest
import numpy as np
from scripts.cognitive_traps_multi_feature_math_20261104 import joint_unit_template,matched_orthogonal_null,global_norm
from scripts.analyze_cognitive_traps_multi_feature_20261104 import readout

class MultiDirectionTests(unittest.TestCase):
    def test_layers_are_separate_and_total_budget_is_one(self):
        x=joint_unit_template([{'layer':1,'reference_coefficient':2,'decoder':[1,0,0]},
            {'layer':2,'reference_coefficient':1,'decoder':[0,1,0]}])
        self.assertEqual(set(x),{1,2});self.assertAlmostEqual(global_norm(x),1,places=6)
        self.assertAlmostEqual(float(x[1][0]/x[2][1]),2,places=6)
    def test_same_layer_features_are_added_before_normalizing(self):
        x=joint_unit_template([{'layer':0,'reference_coefficient':1,'decoder':[1,0]},
            {'layer':0,'reference_coefficient':1,'decoder':[0,1]}])
        np.testing.assert_allclose(x[0],[2**-.5,2**-.5],rtol=1e-6)
    def test_null_matches_each_layer_and_is_orthogonal(self):
        x=joint_unit_template([{'layer':0,'reference_coefficient':1,'decoder':[1,2,3,4]},
            {'layer':4,'reference_coefficient':2,'decoder':[2,0,1,0]}]);q=matched_orthogonal_null(x,42)
        for l in x:
            self.assertAlmostEqual(float(np.linalg.norm(x[l])),float(np.linalg.norm(q[l])),places=6)
            self.assertAlmostEqual(float(x[l]@q[l]),0,places=6)
        self.assertAlmostEqual(global_norm(q),1,places=6)
    def test_null_seed_is_reproducible(self):
        x={0:np.array([1,0,0],dtype='float32')}
        np.testing.assert_array_equal(matched_orthogonal_null(x,3)[0],matched_orthogonal_null(x,3)[0])
    def test_zero_joint_is_not_silently_normalized(self):
        with self.assertRaises(ValueError):joint_unit_template([{'layer':0,'reference_coefficient':1,'decoder':[0,0]}])

class CounterfactualReadoutTests(unittest.TestCase):
    def setUp(self):
        self.base={k:{'outcome':v} for k,v in {'source_control':'correct','matched_control':'correct','candidate':'lure','wrapper_replication':'lure',
            'probe_counterfactual':'correct','probe_counterfactual_clean':'correct'}.items()}
    def test_TSP_rescue_can_still_damage_counterfactual(self):
        edit={k:{'outcome':'correct'} for k in self.base};edit['probe_counterfactual']['outcome']='other_incorrect'
        x=readout(self.base,edit);self.assertTrue(x['strict_rescue']);self.assertFalse(x['strict_rescue_all_CF_correct']);self.assertTrue(x['CF_harm'])
    def test_partial_wrapper_change_is_not_full_rescue(self):
        edit={k:dict(v) for k,v in self.base.items()};edit['candidate']['outcome']='correct'
        x=readout(self.base,edit);self.assertTrue(x['partial_rescue']);self.assertFalse(x['strict_rescue'])
    def test_originally_wrong_probe_not_counted_as_damage(self):
        base={k:dict(v) for k,v in self.base.items()};base['probe_counterfactual']['outcome']='other_incorrect'
        x=readout(base,base);self.assertFalse(x['CF_harm']);self.assertEqual(x['n_CF_baseline_correct'],1)

if __name__=='__main__':unittest.main()
