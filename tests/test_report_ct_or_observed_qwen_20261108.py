from scripts.report_ct_or_observed_qwen_20261108 import metrics,tsp


def row(w,role,outcome,valid=True):
    return {'parent_scenario_id':w,'role':role,'grade':{'outcome':outcome},'valid':valid}


def test_trap_lure_alone_is_not_tsp():
    rows=[row('a','control','correct'),row('a','trap','lure'),
        row('b','control','lure'),row('b','trap','lure'),
        row('c','control','correct'),row('c','trap','other_incorrect')]
    r=metrics(rows)
    assert r['worlds']==3 and r['trap_lure']==2 and r['TSP']==1
    assert r['control_correct']==2 and r['TSP_among_control_correct']==.5


def test_manual_and_invalid_observations_never_qualify():
    assert not tsp(row('a','control','manual_review'),row('a','trap','lure'))
    assert not tsp(row('a','control','correct'),row('a','trap','manual_review'))
    assert not tsp(row('a','control','correct'),row('a','trap','lure',False))
    assert not tsp(row('a','control','correct',False),row('a','trap','lure'))


def test_no_correct_control_has_no_conditional_rate():
    r=metrics([row('a','control','other_incorrect'),row('a','trap','lure')])
    assert r['TSP']==0 and r['TSP_among_control_correct']is None
