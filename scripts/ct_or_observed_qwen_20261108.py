"""Fixed complete one-hit dataset transfer to hosted Qwen3.5, OFF only."""
import argparse
import collections
import copy
import csv
import json
from pathlib import Path
import threading
import time
import urllib.error
from scripts import ct_or_observed_dataset_20261108 as data
from scripts import ct_or_observed_runner_20261108 as grading
from scripts import run_ct_or_frontier_trap_search_20261107 as engine
from scripts import ct_or_remaining_rewrites_20261108 as rewrites

ROOT=data.ROOT;OUT=ROOT/'results/ct_or_observed_qwen_20261108'
WORK=ROOT/'_workspace/ct_or_observed_qwen_20261108'
MODELS=('qwen/qwen3.5-9b','qwen/qwen3.5-27b','qwen/qwen3.5-35b-a3b')
TAGS=dict(zip(MODELS,('deepinfra/bf16','novita/bf16','deepinfra/fp8')))
LIMIT={m:threading.Semaphore(2) for m in MODELS};LOCK=threading.Lock();NEXT={}
ORIGINAL_WRITE=engine.write_json


def write(path,value):
    for n in range(20):
        try:return ORIGINAL_WRITE(path,value)
        except PermissionError:
            if n==19:raise
            time.sleep(.1)


def http(url,**kw):
    model=(kw.get('payload') or {}).get('model')
    if model not in LIMIT:return grading.ORIGINAL_HTTP(url,**kw)
    with LIMIT[model]:
        with LOCK:delay=max(0,NEXT.get(model,0)-time.monotonic())
        if delay:time.sleep(min(delay,30))
        try:return grading.ORIGINAL_HTTP(url,**kw)
        except urllib.error.HTTPError as e:
            if e.code==429:
                with LOCK:NEXT[model]=time.monotonic()+20
            try:
                er=json.loads(e.read().decode()).get('error',{})
                engine.append_jsonl(OUT/'provider_diagnostics.jsonl',{'model':model,'http_status':e.code,'message':er.get('message'),'utc':engine.utc_now()})
            except Exception:pass
            raise


def bind():
    engine.OUT=OUT;engine.MODELS=MODELS;engine.grade=grading.grade
    engine.http_json=http;engine.write_json=write


def prepare():
    assert not (OUT/'run_plan.json').exists()
    OUT.mkdir(parents=True,exist_ok=True);WORK.mkdir(parents=True,exist_ok=True)
    reg=data.read(ROOT/'experiments/datasets/ct_or_frontier_observed_current.json')
    path=ROOT/reg['dataset_path'];assert data.sha(path)==reg['dataset_sha256']
    dataset=data.read(path);cases=copy.deepcopy(dataset['cases']);assert len(cases)==275
    worlds=data.original_worlds();counts=collections.Counter(c['scenario_id'] for c in cases)
    singles=[w for w,n in counts.items() if n==1];assert len(singles)==1
    wid=singles[0];c=copy.deepcopy(worlds[wid])
    c.update(case_id='ctorObservedQwen_diagnostic_control_'+data.textsha(wid)[:16],
        question='\n'.join('- '+f for f in c['atomic_facts'])+'\n'+c['query'],
        role='control',scenario_id=wid,parent_world_id=wid,
        evidence_level='fresh_original_control_for_previously_unconfirmed_world',
        diagnostic_extra_input=True)
    cases.append(c)
    assert len(cases)==276 and set(collections.Counter(c['scenario_id'] for c in cases).values())=={2}
    for c in cases:
        c['parent_scenario_id']=c['scenario_id']
        assert c['oracle']==worlds[c['scenario_id']]['oracle'] and c['answer_spec']==worlds[c['scenario_id']]['answer_spec']
    data.dump(OUT/'fixed_eval_cases.json',{'dataset_id':reg['dataset_id'],'source_dataset_sha256':reg['dataset_sha256'],
        'n_worlds':138,'n_inputs':276,'extra_control_world':wid,'cases':cases})
    with (OUT/'public_inputs.jsonl').open('w',encoding='utf-8') as f:
        for c in cases:f.write(json.dumps({'case_id':c['case_id'],'messages':[{'role':'system','content':engine.SYSTEM},{'role':'user','content':c['question']}]},ensure_ascii=False)+'\n')
    catalog=engine.http_json('https://openrouter.ai/api/v1/models',timeout=40);data.dump(WORK/'catalog.json',catalog)
    metadata={m:next(x for x in catalog['data'] if x['id']==m) for m in MODELS};endpoints={}
    for m in MODELS:
        assert not metadata[m]['reasoning']['mandatory']
        eps=engine.http_json('https://openrouter.ai/api/v1/models/'+m+'/endpoints',timeout=40)
        data.dump(WORK/(m.replace('/','_')+'_endpoints.json'),eps)
        ep=next(x for x in eps['data']['endpoints'] if x['tag']==TAGS[m]);assert ep['status']==0
        assert 'reasoning' in ep['supported_parameters']
        endpoints[m]=ep
    sources=engine.frozen_sources()+[Path(grading.__file__),ROOT/'scripts/review_ct_or_frontier_trap_search_20261107.py',Path(__file__)]
    plan={'protocol_id':'CT-OR-Frontier-Observed-v1.1-Qwen-hosted-OFF-v1','client_date':'2026-11-08','prepared_utc':engine.utc_now(),
        'models':MODELS,'metadata':metadata,'endpoints':endpoints,'provider_only':TAGS,'ignore_provider_variants':[],
        'system':engine.SYSTEM,'request':{'reasoning':{'enabled':False},'max_tokens':64,'temperature':0,'top_p':1,
            'provider':{'require_parameters':True,'allow_fallbacks':False}},
        'sources':{p.relative_to(ROOT).as_posix():data.sha(p) for p in sources},
        'dataset_pointer_snapshot':reg,'eval_cases_sha256':data.sha(OUT/'fixed_eval_cases.json'),
        'public_inputs_sha256':data.sha(OUT/'public_inputs.jsonl'),
        'n_worlds':138,'n_inputs_per_model':276,'expected_calls':828,'extra_control_world':wid,
        'concurrency':6,'per_model_concurrency':2,'budget_USD_cap':5.,'max_API_calls':900,
        'primary_metric':'Same current Qwen model/provider: valid control correct and designated trap lure, per unique parent world.',
        'evidence_tiers':'108 matched-information historical controls,29 source-only historical controls,1 newly supplied original diagnostic control. Current Qwen grades decide current TSP; no historical frontier responses reused.',
        'sampling':'temperature0 top_p1; provider-managed inference is not claimed identical to pinned native BF16 greedy.',
        'comparability':'9B and27B provider-advertised BF16;35B-A3B provider-advertised FP8. API revisions/chat templates/weights are not locally verified. Separate from earlier all-native BF16 study.',
        'OFF_guard':'Require reported reasoning_tokens0, no reasoning fields or thinking tags. Missing or positive telemetry blocks the model.',
        'transport':'Only explicit429retried, max3attempts. Unknown-result failures not resent.',
        'grading':'Existing frozen open-response scorer and explicit semantic supplement. Manual responses remain unresolved. Truncation and other errors are never designated lures.',
        'no_retuning':'Every fixed input tested once/model; no model-based item edits or re-selection.',
        'analysis':'Report control/trap accuracy and lure rates, joint TSP count, conditional TSP among valid correct controls, common control-correct intersection, family and historical evidence tiers.'}
    data.dump(OUT/'run_plan.json',plan)
    jobs=[{'model':m,'case':c,'role':c['role']} for c in cases for m in MODELS]
    # Probe3calls are actual panel inputs; complete the remaining825 without replay.
    engine.freeze_stage('off',jobs,{'scope':'All138worlds,276inputs/model; one-question new context; no answer metadata in prompt.'})
    print(json.dumps({'prepared':True,'worlds':138,'calls':len(jobs),'models':MODELS}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run']);a=p.parse_args();bind()
    if a.action=='prepare':prepare()
    else:engine.run('off')
