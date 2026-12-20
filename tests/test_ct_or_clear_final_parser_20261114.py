"""Meaningful guards against extracting an intermediate/lure value as final."""
from scripts import run_ct_or_clear_20261114 as old
from scripts import run_ct_or_clear_v02_20261114 as new

def test_fraction_and_last_final():
    new.engine.grade_original=old.grade
    spec={'kind':'number','gold':'1/2','lure':'1/4'}
    assert new.grade(spec,'A tempting answer is 1/4.\nFINAL: 2/4','stop')['outcome']=='correct'
    assert new.grade(spec,'FINAL: 1/2\nFINAL: 1/4','stop')['outcome']=='lure'

def test_intermediate_only_and_truncation():
    new.engine.grade_original=old.grade
    spec={'kind':'number','gold':'4','lure':'8'}
    assert new.grade(spec,'The total is 108 and the difference is 100.','stop')['outcome']=='manual_review'
    assert new.grade(spec,'FINAL: 8','length')['outcome']=='truncated'

def test_sets_order_and_markdown():
    new.engine.grade_original=old.grade
    spec={'kind':'set','gold':['A','7'],'lure':['A','4']}
    assert new.grade(spec,'FINAL: **7, A**','stop')['outcome']=='correct'
    assert new.grade(spec,'FINAL: A, 4','stop')['outcome']=='lure'
