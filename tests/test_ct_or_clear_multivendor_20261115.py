"""Meaningful grading/OFF guard checks for the frozen transfer protocol."""
import importlib.util
import sys
from pathlib import Path
import unittest

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import run_ct_or_clear_multivendor_20261115 as runner
from scripts import audit_ct_or_clear_rounding_20261114 as rounding
from scripts import ct_or_clear_multivendor_semantic_20261115 as semantic
from scripts import resume_ct_or_clear_multivendor_20261115 as recovery

class GradingTests(unittest.TestCase):
    def setUp(self):runner.bind()
    def test_intermediate_lure_is_not_final_answer(self):
        spec={'kind':'number','gold':'50','lure':'40'}
        result=runner.E.grade(spec,'40 is the old percentage.\nFINAL: 50','stop')
        self.assertEqual(result['outcome'],'correct')
        self.assertEqual(runner.E.grade(spec,'FINAL: 40','length')['outcome'],'truncated')
    def test_sets_do_not_use_partial_match(self):
        spec={'kind':'set','gold':['A1','D1'],'lure':['A1','C1']}
        self.assertEqual(runner.E.grade(spec,'FINAL: D1, A1','stop')['outcome'],'correct')
        self.assertEqual(runner.E.grade(spec,'FINAL: A1, C1, D1','stop')['outcome'],'other_incorrect')
    def test_percentage_rounding_is_distinct_audit(self):
        case={'question':'What percentage? Give only the number.','answer_spec':{'kind':'number','gold':'600/37','lure':'20'}}
        row={'status':'ok','finish_reason':'stop','response':'FINAL: 16.22','grade':{'outcome':'other_incorrect'}}
        result=rounding.audit(case,row)
        self.assertEqual(result['semantic_outcome'],'correct')
        self.assertEqual(row['grade']['outcome'],'other_incorrect')
        case['question']='Give only an exact fraction.'
        self.assertEqual(rounding.audit(case,row)['semantic_outcome'],'other_incorrect')
    def test_off_guard_includes_encrypted_reasoning(self):
        response={'choices':[{'message':{'content':'29','reasoning_details':[{'type':'reasoning.encrypted','data':'opaque'}]}}],'usage':{'completion_tokens_details':{'reasoning_tokens':0}}}
        ev=runner.E.evidence(response)
        self.assertEqual(ev['reasoning_tokens'],0)
        self.assertIn('reasoning_details',ev['trace_fields'])
    def test_terminal_answer_audit_never_searches_intermediate_numbers(self):
        case={'question':'Give only the number.','answer_spec':{'kind':'number','gold':'7','lure':'14'}}
        row={'status':'ok','finish_reason':'stop','response':'14 is the shortcut. Concise.FINAL: 7','grade':{'outcome':'manual_review'}}
        self.assertEqual(semantic.semantic(case,row)['semantic_outcome'],'correct')
        row['response']='I considered 7 and 14 but have not decided.'
        self.assertEqual(semantic.semantic(case,row)['semantic_outcome'],'manual_review')
        row['response']=r'The final answer is $\boxed{7}$'
        self.assertEqual(semantic.semantic(case,row)['semantic_outcome'],'correct')
    def test_only_empty_filtered_row_is_requalification_eligible(self):
        row={'status':'mode_unverified','finish_reason':'content_filter','response':'','usage':{},'off_evidence':{'reasoning_tokens':None,'trace_fields':[],'visible_thinking_tags':False}}
        self.assertTrue(recovery.eligible(row))
        row['status']='mode_violation';row['response']='<thinking>reason</thinking>7';row['usage']={'completion_tokens_details':{'reasoning_tokens':0}}
        self.assertFalse(recovery.eligible(row))

if __name__=='__main__':unittest.main()
