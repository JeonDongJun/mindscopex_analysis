"""Acceptance properties for the unqueried expanded dataset, not model tests."""
import copy
import hashlib
import json
import unittest
from collections import Counter
from fractions import Fraction
from pathlib import Path

from scripts.build_ct_or_clear_v03_20261115 import make_world, solve

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'experiments/assets/ct_or_clear_v03_20261115'


class ClearExpansionAcceptance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data=json.loads((BASE/'dataset.json').read_text(encoding='utf-8'))
        cls.worlds={w['world_id']:w for w in cls.data['worlds']}

    def test_grouped_partitions_and_old_bank_are_preserved(self):
        self.assertEqual(len(self.worlds),720)
        self.assertEqual(set(Counter(w['family'] for w in self.worlds.values()).values()),{60})
        groups={}
        for world in self.worlds.values():
            groups.setdefault(world['template_group_id'],set()).add(world['partition'])
        self.assertEqual(len(groups),72)
        self.assertTrue(all(len(partitions)==1 for partitions in groups.values()))
        self.assertEqual(Counter(w['partition'] for w in self.worlds.values()),{'new_discovery':480,'new_template_holdout':240})
        old=ROOT/'experiments/assets/ct_or_clear_v02_20261114/dataset.json'
        self.assertEqual(hashlib.sha256(old.read_bytes()).hexdigest(),'c3333f27e3627cc2da6acfff0e31e3208d00c139c2951cdae39a8cd75b2f07b5')

    def test_rendered_facts_query_and_spans_round_trip(self):
        cases={c['case_id']:c for c in self.data['cases']}
        self.assertEqual(len(cases),5760)
        spanrows=[json.loads(line) for line in (BASE/'character_spans.jsonl').read_text(encoding='utf-8').splitlines()]
        self.assertEqual({s['case_id'] for s in spanrows},set(cases))
        for row in spanrows:
            case=cases[row['case_id']];text=case['question']
            for fact in row['facts']:
                for span in fact['occurrences']:
                    self.assertEqual(text[span['start']:span['end']],fact['text'])
            world=self.worlds[case['world_id']]
            query=world['cf_query'] if case['role']=='counterfactual' else world['query']
            self.assertEqual(text[row['query']['start']:row['query']['end']],query)
            if case['role'] in ['control','trap']:
                for index,fact in enumerate(world['facts']):
                    count=2 if case['variant']==2 and index==world['cue_fact_index'] else 1
                    self.assertEqual(text.count(fact),count)

    def test_exact_answer_contract_and_physical_counts(self):
        for world in self.worlds.values():
            answer=world['answer_spec'];cf=world['cf_answer_spec']
            self.assertNotEqual(answer['gold'],answer['lure'])
            self.assertEqual(cf['gold'],answer['lure'])
            self.assertNotIn('Cannot be determined',str(answer['gold']))
            if answer['kind']=='number':
                self.assertIn('exact',world['query'])
                self.assertIn('do not round',world['query'])
                self.assertGreaterEqual(Fraction(answer['gold']),0)
                self.assertGreaterEqual(Fraction(answer['lure']),0)
            if world['family']=='base_rate':
                m=world['metadata']
                self.assertTrue(0<=m['selected_target']<=m['target_population']<m['population'])
                self.assertTrue(0<=m['selected_other']<=m['population']-m['target_population'])
                self.assertTrue(0<=m['target_population']-m['selected_target']<=m['population']-m['target_population'])

    def test_state_shortcuts_are_live_program_rules_not_constants(self):
        for group in range(6):
            world=make_world('state_tracking',group,0)
            shortcut=copy.deepcopy(world['shortcut_oracle'])
            self.assertEqual(shortcut['operation'],'state_shortcut')
            self.assertEqual(solve(shortcut),world['answer_spec']['lure'])
            if shortcut['rule'] in ['copy_initial_holder','copy_initial_target_object_location','ignore_exchange']:
                shortcut['initial'][shortcut['target']]='PERTURBED_INITIAL'
                self.assertEqual(solve(shortcut),'PERTURBED_INITIAL')
            else:
                target=shortcut['target']
                edits=[event for event in shortcut['events'] if event.get('object')==target and event['action']=='set']
                edits[-1]['value']='PERTURBED_LATEST'
                self.assertEqual(solve(shortcut),'PERTURBED_LATEST')


if __name__=='__main__':
    unittest.main()
