import unittest
import json
from pathlib import Path
from scripts import cognitive_traps_v3_frontier_off_20261105 as f


class FrontierOFFTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases=json.loads((Path(__file__).resolve().parents[1]/'experiments/assets/cognitive_traps_open_response_v3_20261105/en/core.json').read_text(encoding='utf-8'))['cases']

    def test_ambiguous_negative_stays_manual_without_adapter_exception(self):
        c=next(c for c in self.cases if c['family']=='belief_bias')
        self.assertEqual(f.score(c,'False','stop')['outcome'],'manual_review')

    def test_secondary_paraphrase_receives_complete_grade(self):
        c=next(c for c in self.cases if c['family']=='false_premise')
        self.assertEqual(f.score(c,'No such ticket','stop')['outcome'],'correct')

    def test_truncated_or_empty_never_lure(self):
        self.assertEqual(f.score(self.cases[0],'','stop')['outcome'],'not_evaluable')
        self.assertEqual(f.score(self.cases[0],'1400 won','length')['outcome'],'not_evaluable')

    def test_reported_reasoning_rejects_off_row(self):
        response={'choices':[{'message':{'content':'True','reasoning':'some thinking'}}],'usage':{'completion_tokens_details':{'reasoning_tokens':1}}}
        self.assertTrue(f.off_evidence(response)['off_violation'])

    def test_missing_token_metric_is_not_claimed_zero(self):
        response={'choices':[{'message':{'content':'True'}}],'usage':{}}
        e=f.off_evidence(response);self.assertIsNone(e['reported_reasoning_tokens']);self.assertFalse(e['off_violation'])

    def test_all_gold_aliases_compatible_with_new_v3_roles(self):
        for c in self.cases:
            self.assertEqual(f.score(c,c['answer_spec']['gold']['canonical'],'stop')['outcome'],'correct',c['case_id'])


if __name__=='__main__':unittest.main()
