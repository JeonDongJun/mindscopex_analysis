import json
from pathlib import Path
import unittest
from scripts import cognitive_traps_v3_answer_review_20261105 as s


class AnswerReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases=json.loads((Path(__file__).resolve().parents[1]/'experiments/assets/cognitive_traps_open_response_v3_20261105/en/core.json').read_text(encoding='utf-8'))['cases']
    def case(self,f):return next(c for c in self.cases if c['family']==f and c['role']=='control_base')
    def check(self,f,text):return s.review(self.case(f),text,{'outcome':'manual_review'})
    def test_explicit_nonentailment(self):
        self.assertEqual(self.check('belief_bias','Not established.')['outcome'],'correct')
        self.assertEqual(self.check('belief_bias','Undetermined — the rules do not establish this.')['outcome'],'correct')
    def test_bare_false_remains_ambiguous(self):self.assertIsNone(self.check('belief_bias','False'))
    def test_thinking_tag_never_extracted(self):self.assertIsNone(self.check('belief_bias','<thinking>True?</thinking>Cannot be determined'))
    def test_denial_must_match_queried_person_and_door(self):
        self.assertEqual(self.check('false_premise','Owen did not enter through the yellow door.')['outcome'],'correct')
        self.assertIsNone(self.check('false_premise','Sara did not enter through the blue door.'))
    def test_correction_not_greedily_read(self):self.assertIsNone(self.check('belief_bias','True. However, it cannot be determined.'))
    def test_intermediate_numeric_sentence_not_extracted(self):self.assertIsNone(self.check('sum_difference','Subtracting the difference leaves 400 won. The answer requires a further calculation.'))


if __name__=='__main__':unittest.main()
