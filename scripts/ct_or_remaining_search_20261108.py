"""Additional bounded search: one candidate/world/attempt, maximum three attempts."""
import argparse
import collections
import copy
import json
from pathlib import Path
from scripts import ct_or_observed_dataset_20261108 as data
from scripts import ct_or_observed_runner_20261108 as runner
from scripts import ct_or_observed_stages_v2_20261108 as prior_stages
from scripts import ct_or_remaining_rewrites_20261108 as variants
from scripts import run_ct_or_frontier_trap_search_20261107 as engine

ROOT=data.ROOT
PREVIOUS=data.RUN
OUT=ROOT/'results/cognitive_traps_remaining_search_20261108'
ASSETS=ROOT/'experiments/assets/cognitive_traps_frontier_observed_v1_1_20261108'


def bind():
    runner.OUT=OUT
    runner.bind()


def initial_pairs():return data.read(OUT/'initial_pair_observations.json')['pairs']


def collected():
    pairs=initial_pairs()
    for p in sorted(OUT.glob('attempt*_pair_observations.json')):pairs+=data.read(p)['pairs']
    return pairs


def baseline_map():
    return {(r['model'],r['parent_scenario_id']):r for r in data.jsonl(OUT/'baseline/responses.jsonl')}


def prepare():
    assert not (OUT/'run_plan.json').exists()
    OUT.mkdir(parents=True,exist_ok=True)
    targets=data.read(PREVIOUS/'remaining_unobserved.json')['worlds']
    assert len(targets)==64 and len({x['parent_world_id'] for x in targets})==64
    pairs=prior_stages.collected();assert len({p['parent_world_id'] for p in pairs})==111
    data.dump(OUT/'initial_pair_observations.json',{'pairs':pairs})
    data.dump(OUT/'targets.json',{'worlds':targets,'n':64})
    data.dump(OUT/'previous_frontier_pointer.json',data.read(ROOT/'experiments/ct_or_frontier_current.json'))
    data.dump(OUT/'previous_dataset_pointer.json',data.read(ROOT/'experiments/datasets/ct_or_frontier_observed_current.json'))
    plan=copy.deepcopy(data.read(PREVIOUS/'run_plan.json'))
    work=ROOT/'_workspace/cognitive_traps_remaining_search_20261108'
    work.mkdir(parents=True,exist_ok=True)
    catalog=engine.http_json('https://openrouter.ai/api/v1/models',timeout=45)
    data.dump(work/'catalog.json',catalog)
    for model in data.MODELS:
        meta=next(v for v in catalog['data'] if v['id']==model)
        assert not meta['reasoning']['mandatory'] and 'none' in meta['reasoning']['supported_efforts']
        ep=engine.http_json('https://openrouter.ai/api/v1/models/'+model+'/endpoints',timeout=45)
        data.dump(work/(model.replace('/','_')+'_endpoints.json'),ep)
        selected=next(e for e in ep['data']['endpoints'] if e['tag']==plan['provider_only'][model])
        assert selected['status']==0
        plan['metadata'][model]=meta;plan['endpoints'][model]=selected
    sources=[ROOT/p for p in plan['sources']]+[Path(__file__),Path(variants.__file__),Path(prior_stages.__file__)]
    plan.update(protocol_id='CT-OR-remaining-three-attempts-v1',prepared_utc=engine.utc_now(),
        parent_experiment=str(PREVIOUS.relative_to(ROOT)),initial_observed_worlds=111,
        initial_no_observation_worlds=64,catalog_sha256=data.sha(work/'catalog.json'),
        sources={p.relative_to(ROOT).as_posix():data.sha(p) for p in sources},
        budget_USD_cap=5.,max_API_calls=1500,
        stages='Fresh original clear control for all remaining64 worlds in all3models. Exactly one new trap candidate per eligible parent world per attempt, up to3additional attempts. Stop revising a world after a valid designated lure paired with a valid correct original control. Test the exact matched-information control for each observed model/world.',
        one_candidate_per_world_per_attempt=True,max_additional_attempts=3,
        baseline_policy='Fresh valid correct baseline from this run only; prior evidence is not used to qualify new traps.',
        initial_snapshot_sha256=data.sha(OUT/'initial_pair_observations.json'))
    data.dump(OUT/'run_plan.json',plan)
    jobs=[];worlds=data.original_worlds()
    for target in targets:
        c=copy.deepcopy(worlds[target['parent_world_id']])
        c.update(question='\n'.join('- '+s for s in c['atomic_facts'])+'\n'+c['query'],
            parent_scenario_id=c['scenario_id'],case_id='ctorRem8_baseline_'+data.textsha(c['scenario_id'])[:16])
        for model in data.MODELS:jobs.append({'model':model,'case':c,'role':'baseline'})
    engine.freeze_stage('baseline',jobs,{'scope':'All64 remaining original worlds; each of3models; fresh clear control.'})
    print(json.dumps({'prepared':True,'targets':64,'baseline_jobs':len(jobs)}),flush=True)


def prepare_attempt(n):
    assert n in (1,2,3)
    baseline=baseline_map();assert len(baseline)==192
    observed={p['parent_world_id'] for p in collected()};jobs=[];cases=[];skipped=[]
    worlds=data.original_worlds()
    for target in data.read(OUT/'targets.json')['worlds']:
        wid=target['parent_world_id']
        if wid in observed:continue
        eligible=[m for m in data.MODELS if data.valid_response(baseline[(m,wid)]) and baseline[(m,wid)]['grade']['outcome']=='correct']
        if not eligible:skipped.append(wid);continue
        case=variants.make(worlds[wid],n);cases.append(case)
        for model in eligible:jobs.append({'model':model,'case':case,'role':'trap','baseline_job_id':baseline[(model,wid)]['job_id']})
    data.dump(OUT/f'attempt{n}_candidate_semantics.json',{'review':'assistant_language_review_and_structured_checks_not_independent_human_review',
        'one_candidate_per_parent_world':True,'original_facts_gold_lure_preserved':True,'cases':cases})
    engine.freeze_stage(f'attempt{n}',jobs,{'target_worlds':len(cases),'skipped_no_valid_correct_baseline':skipped,
        'attempt':n,'maximum_additional_attempts':3,'candidate_semantics_sha256':data.sha(OUT/f'attempt{n}_candidate_semantics.json')})
    print(json.dumps({'attempt':n,'worlds':len(cases),'trap_jobs':len(jobs),'without_correct_baseline':skipped}),flush=True)


def controls(n):
    folder=OUT/f'attempt{n}';jobs={j['job_id']:j for j in data.read(folder/'jobs.json')['jobs']}
    rows=data.jsonl(folder/'responses.jsonl');assert len(rows)==len(jobs)
    new=[]
    for row in rows:
        if not data.valid_response(row) or row['grade']['outcome']!='lure':continue
        c=copy.deepcopy(jobs[row['job_id']]['case'])
        c.update(case_id=c['case_id']+'__matched_control',question=c['matched_control_question'],role='matched_control')
        new.append({'model':row['model'],'case':c,'role':'matched_control','source_trap_job_id':row['job_id']})
    engine.freeze_stage(f'attempt{n}_controls',new,{'scope':'Exact matched-information control after a valid original-control-qualified designated lure.'})
    print(json.dumps({'attempt':n,'control_jobs':len(new)}),flush=True)


def merge(n):
    folder=OUT/f'attempt{n}';tj={j['job_id']:j for j in data.read(folder/'jobs.json')['jobs']}
    tr={r['job_id']:r for r in data.jsonl(folder/'responses.jsonl')}
    cf=OUT/f'attempt{n}_controls';cj={j['job_id']:j for j in data.read(cf/'jobs.json')['jobs']}
    cr=data.jsonl(cf/'responses.jsonl');assert len(cr)==len(cj)
    baseline=baseline_map();worlds=data.original_worlds();source=OUT.relative_to(ROOT).as_posix();pairs=[]
    follow={cj[r['job_id']]['source_trap_job_id']:r for r in cr}
    for t in tr.values():
        tc=tj[t['job_id']]['case'];w=worlds[tc['parent_world_id']]
        p=data.pair_record(w,w,tc,baseline[(t['model'],w['scenario_id'])],t,source,False)
        if p:
            f=follow.get(t['job_id'])
            if f:p['matched_control_followup']={'job_id':f['job_id'],'status':f['status'],'outcome':f['grade']['outcome'],'response':f.get('response','')}
            pairs.append(p)
    for c in cr:
        job=cj[c['job_id']];t=tr[job['source_trap_job_id']];tc=tj[t['job_id']]['case'];w=worlds[tc['parent_world_id']]
        p=data.pair_record(w,job['case'],tc,c,t,source,True)
        if p:pairs.append(p)
    dest=OUT/f'attempt{n}_pair_observations.json';assert not dest.exists();data.dump(dest,{'pairs':pairs})
    allpairs=collected();primary=data.aggregate(allpairs)[1]
    readout={'attempt':n,'new_worlds':len({p['parent_world_id'] for p in pairs}),
        'new_matched_control_worlds':len({p['parent_world_id'] for p in pairs if p['matched_information_control']}),
        'cumulative_observed_worlds':len(primary),'remaining_worlds':175-len(primary)}
    data.dump(OUT/f'attempt{n}_readout.json',readout);print(json.dumps(readout),flush=True)


def complete(stage):return (OUT/stage/'summary.json').exists() and data.read(OUT/stage/'summary.json')['complete']


def pipeline():
    for n in (0,1,2,3):
        name='baseline' if n==0 else f'attempt{n}'
        if n and not (OUT/name/'jobs.json').exists():prepare_attempt(n)
        if not complete(name):engine.run(name)
        assert complete(name),'Some requests were blocked; inspect the stage before continuing.'
        if not n:continue
        name=f'attempt{n}_controls'
        if not (OUT/name/'jobs.json').exists():controls(n)
        if not complete(name):engine.run(name)
        assert complete(name)
        if not (OUT/f'attempt{n}_readout.json').exists():merge(n)
    data.dump(OUT/'search_complete.json',{'complete':True,'max_additional_attempts':3,'no_fourth_attempt':True})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','pipeline']);a=p.parse_args();bind()
    if a.action=='prepare':prepare()
    else:pipeline()
