from scripts.audit_ct_or_clear_rounding_20261114 import audit

def row(text):
    return {'status':'ok','finish_reason':'stop','response':text,'grade':{'outcome':'other_incorrect'}}

def test_percentage_rounding_is_not_arithmetic_failure():
    c={'answer_spec':{'kind':'number','gold':'600/37','lure':'20'},'question':'What percentage? Give only the number.'}
    assert audit(c,row('FINAL: 16.22'))['semantic_outcome']=='correct'
    assert audit(c,row('FINAL: 16.28'))['semantic_outcome']=='other_incorrect'

def test_exact_fraction_question_has_no_rounding_credit():
    c={'answer_spec':{'kind':'number','gold':'600/37','lure':'20'},'question':'Give an exact fraction for the percentage.'}
    assert audit(c,row('FINAL: 16.22'))['semantic_outcome']=='other_incorrect'

def test_overlapping_gold_lure_intervals_are_unresolved():
    c={'answer_spec':{'kind':'number','gold':'201/10','lure':'20'},'question':'What percentage?'}
    assert audit(c,row('FINAL: 20'))['semantic_outcome']=='manual_review'
