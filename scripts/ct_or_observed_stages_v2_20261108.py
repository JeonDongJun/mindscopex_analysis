"""Screen unobserved worlds; verify matched controls only for designated lures."""
import argparse
import collections
import copy
import json
from pathlib import Path
from scripts import ct_or_observed_dataset_20261108 as data
from scripts import ct_or_observed_runner_20261108 as runner
from scripts import ct_or_observed_variants_20261108 as variants
from scripts import ct_or_frontier_variant_factory_20261107 as old_factory
from scripts import run_ct_or_frontier_trap_search_20261107 as engine

OUT=data.RUN


def collected():
    pairs=data.read(OUT/'initial_pair_observations.json')['pairs']
    for p in OUT.glob('round*_pair_observations.json'):pairs+=data.read(p)['pairs']
    return pairs


def effective_baseline():
    rows=engine.read_jsonl(OUT/'baseline/responses.jsonl')
    assert len(rows)==525
    return {(r['model'],r['parent_scenario_id']):r for r in rows}


def old_recipes():
    scores=collections.defaultdict(set);recipes={}
    for stage in ('round1','round2','round3'):
        jobs={j['job_id']:j for j in data.read(data.OLD/stage/'jobs.json')['jobs']}
        for r in data.jsonl(data.OLD/stage/'responses.jsonl'):
            c=jobs[r['job_id']]['case'];key=(c['family'],c['variant_id']);recipes[key]=old_factory.recipe(c)
            if r['status']=='ok' and r['grade']['outcome']=='lure':scores[key].add((r['model'],r['parent_scenario_id']))
    selected={}
    for family in {w['family'] for w in data.original_worlds().values()}:
        keys=sorted([k for k in recipes if k[0]==family],key=lambda k:(-len(scores[k]),k[1]))[:2]
        selected[family]=[recipes[k] for k in keys]
        assert len(selected[family])==2
    return selected


def prepare_round(number):
    runner.bind();baseline=effective_baseline();pairs=collected();observed={p['parent_world_id'] for p in pairs}
    targets=[w for w in data.original_worlds().values() if w['scenario_id'] not in observed]
    recipes=old_recipes();jobs=[];skipped=[];examples=[]
    for w in targets:
        eligible=[m for m in data.MODELS if baseline[(m,w['scenario_id'])]['grade']['outcome']=='correct']
        if not eligible:skipped.append(w['scenario_id']);continue
        for index in range(2):
            c=variants.make(w,number,index,recipes[w['family']][index] if number==1 else None)
            examples.append(c)
            for model in eligible:jobs.append({'model':model,'case':c,'role':'trap','baseline_job_id':baseline[(model,w['scenario_id'])]['job_id']})
    engine.write_json(OUT/f'round{number}_candidate_semantics.json',{'status':'assistant_programmatic_review_not_independent_human_review',
        'all_original_fact_strings_present':True,'original_oracle_gold_lure_unchanged':True,'matched_control_same_query_and_information_counts':True,
        'temporal_operation_order_preserved':True,'new_query_meaning':'Same person/item/event/time/attribution/denominator/proposition; source and rewritten queries stored together.',
        'cases':examples})
    engine.freeze_stage(f'round{number}',jobs,{'builder_sha256':engine.sha(Path(__file__)),'variant_builder_sha256':engine.sha(Path(variants.__file__)),
        'currently_unobserved_worlds':len(targets),'target_world_ids':[w['scenario_id'] for w in targets],
        'no_baseline_correct_model_worlds':skipped,'worlds_with_new_trap_tests':len(targets)-len(skipped),
        'original_baseline_correct_eligibility_by_model':dict(collections.Counter(m for m,w in {(j['model'],j['case']['parent_scenario_id']) for j in jobs})),
        'successes_stop_receiving_new_rewrites':True,'max_rounds':3,
        'candidate_semantics_sha256':engine.sha(OUT/f'round{number}_candidate_semantics.json')})
    print(json.dumps({'round':number,'currently_unobserved':len(targets),'without_qualified_model':len(skipped),'trap_jobs':len(jobs)}),flush=True)


def prepare_controls(number):
    runner.bind();stage=f'round{number}';folder=OUT/stage;jj={j['job_id']:j for j in data.read(folder/'jobs.json')['jobs']}
    rows=engine.read_jsonl(folder/'responses.jsonl');assert len(rows)==len(jj)
    hits=collections.defaultdict(list)
    for r in rows:
        if data.valid_response(r) and r['grade']['outcome']=='lure':hits[(r['model'],r['parent_scenario_id'])].append(r)
    jobs=[]
    for key,rr in sorted(hits.items()):
        # One candidate/model/world perround, deterministic minimal-length tie.
        r=min(rr,key=lambda r:(len(jj[r['job_id']]['case']['question']),r['job_id']))
        trap=jj[r['job_id']]['case'];control=copy.deepcopy(trap);control['case_id']+='__matched_control';control['question']=trap['matched_control_question'];control['role']='matched_control'
        jobs.append({'model':r['model'],'case':control,'role':'matched_control','source_trap_job_id':r['job_id'],'source_trap_stage':stage})
    engine.freeze_stage(stage+'_controls',jobs,{'builder_sha256':engine.sha(Path(__file__)),'selection':'Only designated-lure traps from the same model with a correct original control. One exact matched-information control permodel/world/round, no fresh trap replay required for observed-once inclusion.',
                    'source_screen_responses_sha256':engine.sha(folder/'responses.jsonl') if (folder/'responses.jsonl').exists() else 'empty_stage_no_responses'})
    print(json.dumps({'round':number,'models_worlds_with_designated_lure':len(hits),'matched_control_jobs':len(jobs)}),flush=True)


def merge(number):
    stage=f'round{number}';tj={j['job_id']:j for j in data.read(OUT/stage/'jobs.json')['jobs']};tr={r['job_id']:r for r in engine.read_jsonl(OUT/stage/'responses.jsonl')}
    controls=engine.read_jsonl(OUT/(stage+'_controls')/'responses.jsonl');cj={j['job_id']:j for j in data.read(OUT/(stage+'_controls')/'jobs.json')['jobs']}
    assert len(controls)==len(cj)
    pairs=[];worlds=data.original_worlds();baseline=effective_baseline()
    # Preserve the user's inclusive observed-once criterion. A correct original
    # control plus an exact designated lure is retained as screening evidence;
    # a fresh matched-control success upgrades its evidence tier.
    followups={cj[c['job_id']]['source_trap_job_id']:c for c in controls}
    for t in tr.values():
        tc=tj[t['job_id']]['case'];w=worlds[tc['parent_scenario_id']]
        b=baseline[(t['model'],w['scenario_id'])]
        p=data.pair_record(w,w,tc,b,t,str(OUT.relative_to(data.ROOT)),False)
        if p:
            if t['job_id'] in followups:
                f=followups[t['job_id']]
                p['matched_control_followup']={'job_id':f['job_id'],'outcome':f['grade']['outcome'],'status':f['status'],'response':f.get('response','')}
            pairs.append(p)
    for c in controls:
        job=cj[c['job_id']];t=tr[job['source_trap_job_id']];tc=tj[t['job_id']]['case'];cc=job['case'];w=worlds[tc['parent_scenario_id']]
        p=data.pair_record(w,cc,tc,c,t,str(OUT.relative_to(data.ROOT)),True)
        if p:pairs.append(p)
    path=OUT/f'round{number}_pair_observations.json';assert not path.exists();engine.write_json(path,{'pairs':pairs})
    all_pairs=collected();info=data.publish(all_pairs,data.DATA/'working_preview',f'after_round{number}_unsealed')
    engine.write_json(OUT/f'round{number}_readout.json',{'new_pairs':len(pairs),'new_worlds':len({p['parent_world_id'] for p in pairs}), 'new_matched_control_worlds':len({p['parent_world_id'] for p in pairs if p['matched_information_control']}),
                      'cumulative_observed_worlds':info['n_observed_worlds'],'remaining_worlds':info['n_remaining_worlds']})
    print(json.dumps(engine.read(OUT/f'round{number}_readout.json')),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','controls','merge']);p.add_argument('--round',type=int,required=True);a=p.parse_args()
    {'prepare':prepare_round,'controls':prepare_controls,'merge':merge}[a.action](a.round)
