from scripts.analyze_ct_or_observed_causal_20261108 import aggregate_condition


def row(w,role,outcome,ids):
    return {'world_id':w,'case_id':w+'_'+role,'role':role,'valid':True,'grade':{'outcome':outcome},'generated_ids':ids}


def test_repair_is_distinct_from_control_and_counterfactual_preservation():
    rows=[row('a','trap','correct',[1]),row('a','control','correct',[2]),row('a','counterfactual','lure',[3]),
        row('b','trap','correct',[4]),row('b','control','correct',[5]),row('b','counterfactual','correct',[6])]
    baseline={r['case_id']:dict(r,generated_ids=[999])for r in rows}
    r=aggregate_condition(rows,baseline)
    assert r['trap_corrected']==2 and r['trap_correct_control_retained']==2
    assert r['CF_damaged']==1 and r['trap_correct_control_and_CF_retained']==1
    assert r['CF_specificity_eligible_n']==2


def test_other_wrong_or_manual_is_not_correction():
    rows=[row('a','trap','other_incorrect',[1]),row('b','trap','manual_review',[2]),row('c','trap','lure',[3])]
    baseline={r['case_id']:r for r in rows}
    r=aggregate_condition(rows,baseline)
    assert r['trap_corrected']==0 and r['trap_other_wrong']==1 and r['trap_unresolved_or_invalid']==1


def test_unavailable_cf_is_not_claimed_as_specificity_success():
    rows=[row('a','trap','correct',[1]),row('a','control','correct',[2])]
    r=aggregate_condition(rows,{x['case_id']:x for x in rows})
    assert r['trap_correct_control_retained']==1
    assert r['CF_specificity_eligible_n']==0 and r['trap_correct_control_and_CF_retained']==0
