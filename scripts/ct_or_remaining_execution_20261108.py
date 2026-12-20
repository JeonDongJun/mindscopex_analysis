"""Pre-trap amendment: cover even worlds with unresolved control responses.

Original frozen baseline and plan remain untouched. The amendment is sealed
before the first trap request. Windows status-write contention gets I/O retries,
never another model request.
"""
import json
from pathlib import Path
import time
from scripts import ct_or_remaining_search_20261108 as search
from scripts import ct_or_remaining_rewrites_20261108 as variants

data=search.data;engine=search.engine;OUT=search.OUT
ORIGINAL_WRITE=engine.write_json


def write_json(path,value):
    for attempt in range(20):
        try:return ORIGINAL_WRITE(path,value)
        except PermissionError:
            if attempt==19:raise
            time.sleep(.1)


def prepare_attempt(n):
    assert n in (1,2,3)
    baseline=search.baseline_map();assert len(baseline)==192
    observed={p['parent_world_id'] for p in search.collected()};jobs=[];cases=[];diagnostic=[]
    worlds=data.original_worlds()
    for target in data.read(OUT/'targets.json')['worlds']:
        wid=target['parent_world_id']
        if wid in observed:continue
        eligible=[m for m in data.MODELS if data.valid_response(baseline[(m,wid)]) and baseline[(m,wid)]['grade']['outcome']=='correct']
        if not eligible:
            eligible=list(data.MODELS);diagnostic.append(wid)
        case=variants.make(worlds[wid],n);cases.append(case)
        for model in eligible:jobs.append({'model':model,'case':case,'role':'trap','baseline_job_id':baseline[(model,wid)]['job_id'],
            'original_control_confirmed':baseline[(model,wid)]['grade']['outcome']=='correct'})
    data.dump(OUT/f'attempt{n}_candidate_semantics.json',{'review':'assistant_language_review_and_structured_checks_not_independent_human_review',
        'one_candidate_per_parent_world':True,'original_facts_gold_lure_preserved':True,'cases':cases})
    engine.freeze_stage(f'attempt{n}',jobs,{'target_worlds':len(cases),'diagnostic_no_valid_correct_baseline':diagnostic,
        'attempt':n,'maximum_additional_attempts':3,'amendment_sha256':data.sha(OUT/'pre_trap_amendment.json'),
        'candidate_semantics_sha256':data.sha(OUT/f'attempt{n}_candidate_semantics.json')})
    print(json.dumps({'attempt':n,'worlds':len(cases),'trap_jobs':len(jobs),'diagnostic_worlds':diagnostic}),flush=True)


def main():
    search.bind();engine.write_json=write_json;search.prepare_attempt=prepare_attempt
    amendment=OUT/'pre_trap_amendment.json'
    if not amendment.exists():
        assert len(data.jsonl(OUT/'baseline/responses.jsonl'))==192
        assert not list(OUT.glob('attempt*/jobs.json'))
        data.dump(amendment,{'frozen_utc':engine.utc_now(),'before_any_trap_request':True,
            'original_run_plan_sha256':data.sha(OUT/'run_plan.json'),
            'sources':{Path(__file__).relative_to(data.ROOT).as_posix():data.sha(Path(__file__))},
            'policy':'If no model has a valid correct fresh baseline for a world, test the one candidate in all3models anyway. A lure triggers a fresh exact matched control. Only pairs with a valid correct original or matched control enter the paired observed dataset. Trap-only observations, if any, remain explicitly separate.',
            'maximum_additional_candidates_per_parent_world':3,
            'io_retries':'PermissionError on atomic JSON replacement only; no model request replays.'})
    for p,h in data.read(amendment)['sources'].items():assert data.sha(data.ROOT/p)==h
    search.pipeline()


if __name__=='__main__':main()
