"""Meaningful guards against counting trace/truncation as cognitive traps."""
import copy
import json
from pathlib import Path
import pytest
from scripts import run_ct_or_frontier_trap_search_20261107 as run
from scripts import ct_or_frontier_confirm_20261107 as confirm
from scripts import ct_or_frontier_variant_factory_20261107 as factory
from scripts import review_ct_or_frontier_trap_search_20261107 as supplement

ROOT=Path(__file__).resolve().parents[1]


@pytest.fixture
def case():
    cc=json.loads((ROOT/'experiments/assets/cognitive_traps_frontier_trap_only_dev_20261107/pilot_trap_candidates.json').read_text(encoding='utf-8'))['cases']
    return next(c for c in cc if c['family']=='sum_difference')


@pytest.mark.parametrize('ev',[{'reasoning_tokens':None,'trace_fields':[],'visible_thinking_tags':False},
                              {'reasoning_tokens':5,'trace_fields':[],'visible_thinking_tags':False},
                              {'reasoning_tokens':0,'trace_fields':['reasoning'],'visible_thinking_tags':False},
                              {'reasoning_tokens':0,'trace_fields':[],'visible_thinking_tags':True}])
def test_unverified_or_thinking_cannot_be_lure(case,ev):
    assert run.grade(case,case['answer_spec']['lure']['canonical'],'stop',ev)['outcome']=='not_evaluable'


def test_truncated_lure_is_not_evaluable(case):
    ev={'reasoning_tokens':0,'trace_fields':[],'visible_thinking_tags':False}
    assert run.grade(case,case['answer_spec']['lure']['canonical'],'length',ev)['outcome']=='not_evaluable'


def test_designated_lure_and_other_answer_are_distinct(case):
    ev={'reasoning_tokens':0,'trace_fields':[],'visible_thinking_tags':False}
    assert run.grade(case,case['answer_spec']['lure']['canonical'],'stop',ev)['outcome']=='lure'
    assert run.grade(case,'927631 won','stop',ev)['outcome']!='lure'


def test_reasoning_content_and_missing_usage_detected():
    r={'choices':[{'message':{'content':'17','reasoning_content':'hidden text'}}]}
    e=run.off_evidence(r)
    assert e['reasoning_tokens'] is None and e['trace_fields']==['reasoning_content']


def test_all_pilot_matched_pairs_keep_oracles_and_information():
    folder=ROOT/'experiments/assets/cognitive_traps_frontier_trap_only_dev_20261107'
    traps=json.loads((folder/'pilot_trap_candidates.json').read_text(encoding='utf-8'))['cases']
    controls={c['case_id']:c for c in json.loads((folder/'matched_confirmation_controls.json').read_text(encoding='utf-8'))['cases']}
    for c in traps:
        control=controls[c['matched_confirmation_control_case_id']]
        assert c['oracle']==control['oracle'] and c['answer_spec']==control['answer_spec']
        assert c['query']==control['query'] and c['atomic_facts']==control['atomic_facts']


def test_stable_tsp_requires_all3fresh_pairs_and_controls():
    rows=[{'replicate':i,'role':k,'status':'ok','grade':{'outcome':'correct' if k=='matched_control' else 'lure'}} for i in range(3) for k in ('matched_control','trap')]
    assert confirm.stable_pair_count(rows)
    assert not confirm.stable_pair_count(rows[:-1])
    wrong=copy.deepcopy(rows);wrong[2]['grade']['outcome']='other_incorrect'
    assert not confirm.stable_pair_count(wrong)
    duplicate=rows[:-1]+[rows[0]]
    assert not confirm.stable_pair_count(duplicate)


def test_attribution_selected_by_speaker_even_when_inventory_is_first():
    folder=ROOT/'experiments/assets/cognitive_traps_frontier_trap_only_dev_20261107'
    world=next(c for c in json.loads((folder/'baseline_controls.json').read_text(encoding='utf-8'))['cases'] if c['scenario_id']=='ctor2_reported_claim_06')
    q=factory.scoped_query(world)
    assert "Blair's statement" in q and 'Harper' in q and 'keys' in q
    c=factory.apply(world,{'variant_id':'test','structure':'head_parenthetical','added_salience':True})
    assert c['atomic_facts'][-1].startswith('An independently verified')
    assert c['oracle']==world['oracle'] and c['answer_spec']==world['answer_spec']


def test_supplement_preserves_ambiguous_false_and_supported():
    cc=json.loads((ROOT/'experiments/assets/cognitive_traps_frontier_trap_only_dev_20261107/baseline_controls.json').read_text(encoding='utf-8'))['cases']
    c=next(c for c in cc if c['family']=='conditional_direction')
    assert supplement.review(c,'False') is None
    assert supplement.review(c,'Supported.') is None
    assert supplement.review(c,'Contingent')[0]=='correct'


def test_numeric_count_is_not_automatically_a_percentage():
    cc=json.loads((ROOT/'experiments/assets/cognitive_traps_frontier_trap_only_dev_20261107/baseline_controls.json').read_text(encoding='utf-8'))['cases']
    c=next(c for c in cc if c['family']=='base_rate')
    assert supplement.review(c,'20 marked items') is None
