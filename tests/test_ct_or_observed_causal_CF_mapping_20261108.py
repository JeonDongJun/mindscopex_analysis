from experiments.jobs.ct_or_observed_causal_CF_v2_20261108 import map_counterfactual_grade


CASE={'role':'counterfactual','answer_spec':{'gold':{'type':'logical_status','value':'necessarily_true'},'lure':{'value':'undetermined'}}}


def test_unknown_supplement_is_wrong_for_true_counterfactual():
    g={'outcome':'correct','frozen_semantic_review':{'outcome':'correct'}}
    r=map_counterfactual_grade(CASE,g)
    assert r['outcome']=='lure'and g['outcome']=='correct'


def test_true_supplement_is_correct_for_true_counterfactual():
    assert map_counterfactual_grade(CASE,{'outcome':'lure','frozen_semantic_review':{}})['outcome']=='correct'


def test_primary_and_original_labels_remain_unchanged():
    g={'outcome':'correct'}
    assert map_counterfactual_grade(CASE,g)is g
    original=dict(CASE,role='trap')
    g={'outcome':'correct','frozen_semantic_review':{}}
    assert map_counterfactual_grade(original,g)is g
