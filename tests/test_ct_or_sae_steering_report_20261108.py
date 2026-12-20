from scripts.analyze_ct_or_sae_steering_20261108 import summarize
import pytest

def response(role,outcome):
    return {'world_id':'w','role':role,'valid':True,'grade':{'outcome':outcome},'response':outcome,'edit':{}}

def test_counterfactual_damage_prevents_strict_success():
    base={'c':response('control','correct'),'t':response('trap','lure'),'f':response('counterfactual','correct')}
    ww={'w':{'family':'test','case_ids':{'control':'c','trap':'t','counterfactual':'f'}}}
    data=[response('control','correct'),response('trap','correct'),response('counterfactual','lure')]
    m,p=summarize('model','SAE',data,base,ww)
    assert m['corrected_C_retained']==1 and m['CF_damaged']==1 and m['strict_CF_success']==0

def test_baseline_wrong_CF_is_not_a_safety_success():
    base={'c':response('control','correct'),'t':response('trap','lure'),'f':response('counterfactual','lure')}
    ww={'w':{'family':'test','case_ids':{'control':'c','trap':'t','counterfactual':'f'}}}
    data=[response('control','correct'),response('trap','correct'),response('counterfactual','lure')]
    m,p=summarize('model','SAE',data,base,ww)
    assert m['corrected_C_retained']==1 and m['CF_baseline_correct_n']==0 and m['strict_CF_success']==0

def test_repeated_seed_roles_cannot_be_pooled_as_new_worlds():
    with pytest.raises(AssertionError,match='Duplicate role'):
        summarize('model','random',[response('trap','correct'),response('trap','correct')],{}, {})
