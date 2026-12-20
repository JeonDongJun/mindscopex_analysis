import unittest
from scripts.analyze_cognitive_traps_tsp_steering_20261104 import world_metrics
from scripts.prepare_cognitive_traps_tsp_steering_20261104 import final_possible_outcomes

def rows(**outcomes):return {k:{'outcome':v,'generated_ids':[i]} for i,(k,v) in enumerate(outcomes.items())}

class TSPReadoutTests(unittest.TestCase):
    def setUp(self):self.base=rows(source_control='correct',matched_control='correct',candidate='lure',wrapper_replication='lure')
    def test_both_traps_and_controls_required(self):
        x=world_metrics(self.base,rows(source_control='correct',matched_control='correct',candidate='correct',wrapper_replication='correct'))
        self.assertTrue(x['strict_rescue']);self.assertTrue(x['baseline_TSP_reproduced'])
    def test_control_damage_is_not_strict_rescue(self):
        x=world_metrics(self.base,rows(source_control='correct',matched_control='other_incorrect',candidate='correct',wrapper_replication='correct'))
        self.assertFalse(x['strict_rescue']);self.assertTrue(x['control_harm'])
    def test_wrapper_failure_is_only_partial(self):
        x=world_metrics(self.base,rows(source_control='correct',matched_control='correct',candidate='correct',wrapper_replication='lure'))
        self.assertFalse(x['strict_rescue']);self.assertTrue(x['any_trap_correct_controls_preserved'])
    def test_other_error_is_not_improvement(self):
        x=world_metrics(self.base,rows(source_control='correct',matched_control='correct',candidate='other_incorrect',wrapper_replication='manual_review'))
        self.assertFalse(x['strict_rescue']);self.assertTrue(x['lure_escape_without_full_correct_rescue'])
    def test_baseline_nonreproduction_retained_explicitly(self):
        b=rows(trap='correct',control='correct');x=world_metrics(b,b)
        self.assertFalse(x['baseline_TSP_reproduced']);self.assertFalse(x['strict_rescue'])
        # An already-correct new baseline is never counted as a rescue, including in full-cohort rows.
    def test_secondary_resolved_grade_has_only_final_outcome(self):
        g={'outcome':'correct','semantic_review':{'possible_outcomes':['correct','lure']}}
        self.assertEqual(final_possible_outcomes(g),['correct'])
    def test_unresolved_semantic_ambiguity_is_retained(self):
        g={'outcome':'manual_review','semantic_review':{'possible_outcomes':['correct','lure']}}
        self.assertEqual(final_possible_outcomes(g),['correct','lure'])

if __name__=='__main__':unittest.main()
