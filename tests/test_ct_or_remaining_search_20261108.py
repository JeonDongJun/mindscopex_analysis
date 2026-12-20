import collections
from scripts import ct_or_observed_dataset_20261108 as data
from scripts import ct_or_remaining_rewrites_20261108 as variants


def test_three_distinct_candidates_preserve_each_remaining_world():
    worlds=data.original_worlds()
    targets=data.read(data.RUN/'remaining_unobserved.json')['worlds']
    assert len(targets)==64
    old_questions=set()
    for p in data.RUN.glob('round*_candidate_semantics.json'):
        old_questions.update(c['question'] for c in data.read(p)['cases'])
    by_world=collections.defaultdict(list)
    for row in targets:
        w=worlds[row['parent_world_id']]
        for n in (1,2,3):
            c=variants.make(w,n)
            variants.validate(w,c)
            assert c['question'] not in old_questions
            assert c['matched_control_question']!=c['question']
            assert c['additional_attempt']==n
            by_world[w['scenario_id']].append(c['question'])
    assert all(len(set(q))==3 for q in by_world.values())


def test_no_fourth_candidate():
    import pytest
    world=next(iter(data.original_worlds().values()))
    with pytest.raises(AssertionError):variants.make(world,4)
