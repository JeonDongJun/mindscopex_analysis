"""Bounded frontier pilot on frozen CT-OR v3 quartets; no CoT-based grading."""
from __future__ import annotations
import argparse
import concurrent.futures
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
import time
import urllib.error

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
from openrouter_common import http_json,load_dotenv,extract_content,append_jsonl
from scripts import cognitive_traps_9b_rewrite_score_20261103 as grader
from scripts import review_cognitive_traps_four_model_transfer_20261103 as secondary

OUT=ROOT/'results/cognitive_traps_v3_frontier_20261105'
WORK=ROOT/'_workspace/cognitive_traps_frontier_20261105'
MODELS=('openai/gpt-6-astra','anthropic/claude-opus-5.5','google/gemini-4-argon')
ROLES=('control_base','control_matched','trap','trap_replication')


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def now():return dt.datetime.now(dt.UTC).isoformat()
def dump(p,x):
    p=Path(p);p.parent.mkdir(exist_ok=True,parents=True);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');t.replace(p)


def prepare():
    OUT.mkdir(exist_ok=True,parents=True)
    assert not (OUT/'frozen_plan.json').exists()
    registry=read(ROOT/'experiments/datasets/ct_or_current.json');path=ROOT/registry['primary_view_path']
    assert sha(path)==registry['primary_view_sha256']
    data=read(path);assert data['dataset_id']=='CT-OR-v3' and len(data['cases'])==700
    examples=read(path.parents[1]/'examples.json')['type_examples'];worlds=[e['scenario_id'] for e in examples]
    assert len(worlds)==12 and len(set(e['family'] for e in examples))==12
    cases=[c for c in data['cases'] if c['scenario_id'] in worlds];assert len(cases)==48
    catalog=read(WORK/'model_catalog.json');models={m:next(r for r in catalog['data'] if r['id']==m) for m in MODELS}
    source_files=[Path(__file__),ROOT/'scripts/cognitive_traps_9b_rewrite_score_20261103.py',ROOT/'scripts/review_cognitive_traps_four_model_transfer_20261103.py',ROOT/'scripts/adjudicate_cognitive_traps_open_response_eval_20261103.py',ROOT/'scripts/score_cognitive_traps_open_response_20261103.py']
    plan={'experiment_id':OUT.name,'created_utc':now(),'dataset_id':'CT-OR-v3','dataset_path':path.relative_to(ROOT).as_posix(),'dataset_sha256':sha(path),'registry_sha256':sha(ROOT/'experiments/datasets/ct_or_current.json'),'models':list(MODELS),'model_catalog_sha256':sha(WORK/'model_catalog.json'),'model_metadata':models,
          'selection':'One pre-existing representative per each12types, same examples as released dataset guide; prioritizes historical cross-Qwen strictTSP, then world ID. Not random or full175 evaluation. No frontier outputs used.',
          'world_ids':worlds,'cases_per_model':48,'expected_responses':144,'independent_worlds':12,'system':data['cases'][0].get('system','Answer the question. Give only your final answer as a short phrase or number, with the appropriate unit when applicable. Do not include an explanation.'),
          'request':{'reasoning':{'effort':'high','exclude':True},'max_tokens':8192,'provider':{'require_parameters':True,'allow_fallbacks':False}},
          'reasoning_note':'High native reasoning requested for all, not Qwen reasoning OFF. GPT-6 Astra does not support none. exclude hides thinking text; does not disable it. No temperature/seed requested because not a common supported surface. One trial, no deterministic output guarantee.',
          'budget_USD_cap':15.,'concurrency':3,'retry_policy':'No automatic transport retries; unknown billing requests retained as errors. No rerun of saved request keys. Truncation/empty/error not scored as incorrect or lure.',
          'grading':'Same frozen source grader+explicit secondary paraphrase review, answer content only. Ambiguity remains manual_review. Strict TSP: both controls correct AND both traps designated lure. Report complete quartets only, no missing response treated as pass/fail.',
          'source_sha256':{p.relative_to(ROOT).as_posix():sha(p) for p in source_files},
          'hardening_next':'Only after competent-control frontier pilot results: preserve facts/gold/query intent, log bounded mutations, reject wrong-answer instructions/ambiguity; test variants on other families and independent fresh situations before dataset promotion. Keep v3 frozen.'}
    dump(OUT/'frozen_plan.json',plan);dump(OUT/'pilot_cases.json',{'cases':cases})
    dump(OUT/'status.json',{'status':'prepared_pending_authenticated_API','paid_requests':0,'expected_responses':144,'dataset_id':'CT-OR-v3'})
    print(json.dumps({'prepared':True,'models':list(MODELS),'worlds':12,'inputs_per_model':48,'expected_responses':144,'budget_cap_USD':15.},ensure_ascii=False))


def grade(case,response,finish):
    if finish=='length' or not response:
        return {'outcome':'not_evaluable','reason':'truncated_or_empty'}
    g=grader.grade(case,response,[],[])
    extra=secondary.review(case,{'score_text':response,'outcome':g['outcome'],'semantic_review':g['semantic_review']})
    if extra:g['outcome']=extra['outcome'];g['secondary_review']=extra
    return g


def run():
    plan=read(OUT/'frozen_plan.json')
    for name,h in plan['source_sha256'].items():assert sha(ROOT/name)==h,name
    assert sha(ROOT/plan['dataset_path'])==plan['dataset_sha256']
    load_dotenv(ROOT/'.env');key=os.environ.get('OPENROUTER_API_KEY','').strip()
    if not key:
        dump(OUT/'status.json',{'status':'blocked_auth_missing','paid_requests':0,'updated_utc':now()});print('BLOCKED_AUTH_MISSING');return
    try:
        account=http_json('https://openrouter.ai/api/v1/key',headers={'Authorization':'Bearer '+key},timeout=25)
        assert isinstance(account.get('data'),dict)
    except urllib.error.HTTPError as e:
        dump(OUT/'status.json',{'status':'blocked_auth','http_status':e.code,'paid_requests':0,'updated_utc':now()});print('BLOCKED_AUTH_'+str(e.code));return
    raw_path=OUT/'responses.jsonl';existing=[json.loads(s) for s in raw_path.read_text(encoding='utf-8').splitlines()] if raw_path.exists() else []
    seen={r['request_key'] for r in existing};spent=sum(r.get('charged_or_upper_bound_USD',0) for r in existing)
    lock=threading.Lock();reserved=0.;stop=False
    cases=read(OUT/'pilot_cases.json')['cases'];jobs=[(m,c) for c in cases for m in MODELS if m+'|'+c['case_id'] not in seen]
    def answer(job):
        nonlocal spent,reserved,stop
        model,case=job;price=plan['model_metadata'][model]['pricing'];request_key=model+'|'+case['case_id']
        messages=[{'role':'system','content':plan['system']},{'role':'user','content':case['question']}]
        # UTF8 byte count is a conservative input token bound for these tokenizers;
        # no reliance on a guessed exact tokenizer for hosted model budgets.
        upper_in=len(json.dumps(messages,ensure_ascii=False).encode('utf-8'))+512
        max_cost=upper_in*float(price['prompt'])+plan['request']['max_tokens']*float(price['completion'])
        with lock:
            if stop or spent+reserved+max_cost>plan['budget_USD_cap']:return {'skipped_budget':request_key}
            reserved+=max_cost
        payload={'model':model,'messages':messages,**plan['request']}
        append_jsonl(OUT/'requests.jsonl',{'request_key':request_key,'request_sha256':hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest(),'utc':now(),'maximum_estimated_cost_USD':max_cost})
        start=time.monotonic();row={'request_key':request_key,'requested_model':model,'dataset_id':'CT-OR-v3','case_id':case['case_id'],'scenario_id':case['scenario_id'],'family':case['family'],'role':case['role'],'utc':now(),'mode':'reasoning_high','maximum_estimated_cost_USD':max_cost}
        charged=max_cost
        try:
            result=http_json('https://openrouter.ai/api/v1/chat/completions',method='POST',headers={'Authorization':'Bearer '+key,'X-Title':'CT-OR v3 frontier pilot'},payload=payload,timeout=240)
            if result.get('error'):raise RuntimeError('API_body_error')
            choice=result['choices'][0];message=choice['message'];content=extract_content(message);finish=choice.get('finish_reason')
            usage=result.get('usage') or {};cost=usage.get('cost')
            if isinstance(cost,(int,float)):charged=float(cost)
            row.update(status='ok',response_model=result.get('model'),provider=result.get('provider'),generation_id=result.get('id'),response=content,finish_reason=finish,usage=usage,grade=grade(case,content,finish))
        except urllib.error.HTTPError as e:
            row.update(status='api_error',http_status=e.code,outcome='not_evaluable')
            if e.code in (401,403,402):
                with lock:stop=True
        except Exception as e:
            row.update(status='transport_or_parse_error',error_type=type(e).__name__,outcome='not_evaluable')
        row.update(elapsed_seconds=time.monotonic()-start,charged_or_upper_bound_USD=charged)
        with lock:
            reserved-=max_cost;spent+=charged
            append_jsonl(raw_path,row)
            dump(OUT/'status.json',{'status':'running','completed_requests':len(seen)+sum(1 for _ in raw_path.open(encoding='utf-8'))-len(existing),'expected_responses':144,'charged_or_upper_bound_USD':spent,'updated_utc':now()})
        return {'model':model,'case_id':case['case_id'],'status':row['status'],'outcome':row.get('grade',{}).get('outcome')}
    with concurrent.futures.ThreadPoolExecutor(max_workers=plan['concurrency']) as pool:
        for result in pool.map(answer,jobs):print(json.dumps(result,ensure_ascii=False),flush=True)
    summarize()


def summarize():
    plan=read(OUT/'frozen_plan.json');p=OUT/'responses.jsonl';rows=[json.loads(s) for s in p.read_text(encoding='utf-8').splitlines()] if p.exists() else []
    summary={'dataset_id':'CT-OR-v3','scope':'12 preselected worlds, not entire175','requests':len(rows),'expected':144,'charged_or_upper_bound_USD':sum(r.get('charged_or_upper_bound_USD',0) for r in rows),'models':[]}
    for model in MODELS:
        group=[r for r in rows if r['requested_model']==model];tsps=[];complete=0;ambiguous=0;worlds=[]
        for w in plan['world_ids']:
            rr={r['role']:r for r in group if r['scenario_id']==w}
            if set(rr)!=set(ROLES) or any(r['status']!='ok' for r in rr.values()):continue
            outcomes={role:r['grade']['outcome'] for role,r in rr.items()}
            complete+=1;ambiguous+=any(o in ('manual_review','not_evaluable') for o in outcomes.values())
            tsp=all(outcomes[r]=='correct' for r in ROLES[:2]) and all(outcomes[r]=='lure' for r in ROLES[2:])
            if tsp:tsps.append(w)
            worlds.append({'scenario_id':w,'strict_TSP':tsp,'outcomes':outcomes,'responses':{role:r['response'] for role,r in rr.items()}})
        summary['models'].append({'model':model,'requests':len(group),'complete_worlds':complete,'ambiguous_worlds':ambiguous,'strict_TSP_count':len(tsps) if complete else None,'strict_TSP_worlds':tsps,'worlds':worlds})
    dump(OUT/'summary.json',summary);dump(OUT/'status.json',{'status':'complete' if len(rows)==144 else 'partial_or_not_run','requests':len(rows),'expected':144,'updated_utc':now()})
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=('prepare','run','summarize'));args=p.parse_args()
    {'prepare':prepare,'run':run,'summarize':summarize}[args.stage]()
