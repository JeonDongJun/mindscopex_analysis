"""Full CT-OR v3 behavior on models that genuinely support disabling thinking."""
from __future__ import annotations
import argparse
import concurrent.futures
import csv
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
import time
import urllib.error

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
from openrouter_common import http_json,load_dotenv,extract_content,append_jsonl
from scripts import cognitive_traps_9b_rewrite_score_20261103 as grader
from scripts import review_cognitive_traps_four_model_transfer_20261103 as secondary

OUT=ROOT/'results/cognitive_traps_v3_stress_off_20261105'
MODELS=('openai/gpt-6-sol', 'anthropic/claude-opus-5', 'openai/gpt-6.1-terra')
ROLES=('control_base','control_matched','trap','trap_replication')
SYSTEM='Answer the question. Give only your final answer as a short phrase or number, with the appropriate unit when applicable. Do not include an explanation.'


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def now():return dt.datetime.now(dt.UTC).isoformat()
def dump(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');t.replace(p)


def score(case,text,finish):
    if not text or finish=='length':return {'outcome':'not_evaluable','reason':'empty_or_length'}
    g=grader.grade(case,text,[],[])
    extra=secondary.review(case,dict(g,score_text=text))
    if extra:g['outcome']=extra['outcome'];g['secondary_review']=extra
    return g


def off_evidence(response):
    message=response['choices'][0]['message'];usage=response.get('usage') or {}
    tokens=(usage.get('completion_tokens_details') or {}).get('reasoning_tokens',usage.get('reasoning_tokens'))
    visible=message.get('reasoning')
    details=message.get('reasoning_details')
    unexpected=bool(visible) or bool(details) or (isinstance(tokens,(int,float)) and tokens>0)
    return {'reported_reasoning_tokens':tokens,'reasoning_text_present':bool(visible),'reasoning_details_present':bool(details),'off_violation':unexpected,'interpretation':'explicit disabled/none request on documented optional-thinking model; missing usage field alone is not proof of zero internal compute'}


def unused_original_prepare():
    OUT.mkdir(exist_ok=True,parents=True);assert not (OUT/'frozen_plan.json').exists()
    registry=read(ROOT/'experiments/datasets/ct_or_current.json');path=ROOT/registry['primary_view_path'];assert sha(path)==registry['primary_view_sha256']
    data=read(path);cases=data['cases'];assert len(cases)==96 and len({c['scenario_id'] for c in cases})==24
    catalog_path=ROOT/'_workspace/cognitive_traps_frontier_20261105/model_catalog.json';catalog=read(catalog_path)
    models={m:next(r for r in catalog['data'] if r['id']==m) for m in MODELS}
    for model in models.values():assert model['reasoning']['mandatory']==False and 'none' in model['reasoning']['supported_efforts']
    files=[Path(__file__),ROOT/'scripts/cognitive_traps_9b_rewrite_score_20261103.py',ROOT/'scripts/review_cognitive_traps_four_model_transfer_20261103.py',ROOT/'scripts/adjudicate_cognitive_traps_open_response_eval_20261103.py',ROOT/'scripts/score_cognitive_traps_open_response_20261103.py']
    plan={'experiment_id':OUT.name,'created_utc':now(),'dataset_id':'CT-OR-v3','dataset_path':path.relative_to(ROOT).as_posix(),'dataset_sha256':sha(path),'models':list(MODELS),'model_metadata':models,'catalog_sha256':sha(catalog_path),'input_scope':'All24situations and all4primaryroles; fresh one-question chat per request. No reuse or selection from interrupted ON pilot.','worlds':24,'cases_per_model':96,'expected_requests':288,'request':{'reasoning':{'enabled':False,'effort':'none'},'max_tokens':64,'provider':{'require_parameters':True,'allow_fallbacks':False}},'system':SYSTEM,'mode':'reasoning_OFF','sampling':'No temperature/seed requested: not a common supported API surface. Provider defaults, not deterministic greedy claim.','concurrency':8,'budget_USD_cap':10.,'transport':'At most3tries for explicit HTTP429 only; every attempt recorded. No retry of unknown-result transport failures. Resume skips saved request keys.','grading':'Frozen source grader plus exact same secondary review; full grade result passed to secondary including truncated flag. API content saved before grading. Ambiguous answers remain manual_review. Truncated/empty/mode violations/errors excluded from correctness/TSP, never counted as lure.','readout':'Each independent world has2correct controls+2designated-lure traps for strictTSP. Report ordinary sourcecontrol-trap pair separately and uncertainty upper possibilities.','reasoning_guard':'Explicit off supported in catalog, provider require_parameters, no fallbacks. Returned positive reasoning token count or nonempty reasoning text/details stops further requests to affected model.','source_sha256':{p.relative_to(ROOT).as_posix():sha(p) for p in files},'references':['https://developers.openai.com/api/docs/models/gpt-6-sol','https://platform.claude.com/docs/en/models/opus-5-5/whats-new-opus-5-5'],'supersedes_ON_pilot':'User requested OFF; interrupted ON pilot is preserved as an incomplete separate run and not part of this comparison.'}
    dump(OUT/'frozen_plan.json',plan);dump(OUT/'cases.json',{'cases':cases})
    dump(OUT/'status.json',{'status':'prepared','requests':0,'expected':288,'mode':'OFF'})
    print(json.dumps({'models':list(MODELS),'worlds':24,'requests':288,'mode':'OFF','budget_cap_USD':10.}))


def run():
    plan=read(OUT/'frozen_plan.json')
    for n,h in plan['source_sha256'].items():assert sha(ROOT/n)==h,n
    assert sha(ROOT/plan['dataset_path'])==plan['dataset_sha256']
    load_dotenv(ROOT/'.env');key=os.environ.get('OPENROUTER_API_KEY','').strip();assert key
    auth=http_json('https://openrouter.ai/api/v1/key',headers={'Authorization':'Bearer '+key},timeout=25);assert isinstance(auth.get('data'),dict)
    path=OUT/'responses.jsonl';old=[json.loads(s) for s in path.read_text(encoding='utf-8').splitlines()] if path.exists() else []
    seen={r['request_key'] for r in old};spent=sum(r['charged_or_upper_bound_USD'] for r in old);reserved=0.;count=len(old);blocked=set();lock=threading.Lock()
    jobs=[(m,c) for c in read(OUT/'cases.json')['cases'] for m in MODELS if m+'|'+c['case_id'] not in seen]
    def answer(job):
        nonlocal spent,reserved,count
        model,case=job;rk=model+'|'+case['case_id'];price=plan['model_metadata'][model]['pricing']
        messages=[{'role':'system','content':SYSTEM},{'role':'user','content':case['question']}];payload={'model':model,'messages':messages,**plan['request']}
        upper=(len(json.dumps(messages).encode())+512)*float(price['prompt'])+64*float(price['completion'])
        with lock:
            if model in blocked or spent+reserved+upper>plan['budget_USD_cap']:return
            reserved+=upper
        row={'request_key':rk,'requested_model':model,'dataset_id':'CT-OR-v3','case_id':case['case_id'],'scenario_id':case['scenario_id'],'family':case['family'],'role':case['role'],'mode':'OFF','utc':now()};charged=upper;start=time.monotonic()
        try:
            response=None
            for attempt in range(3):
                append_jsonl(OUT/'requests.jsonl',{'request_key':rk,'attempt':attempt,'utc':now(),'payload_sha256':hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()})
                try:
                    response=http_json('https://openrouter.ai/api/v1/chat/completions',method='POST',headers={'Authorization':'Bearer '+key,'X-Title':'CT-OR v3 full OFF benchmark'},payload=payload,timeout=120);break
                except urllib.error.HTTPError as e:
                    append_jsonl(OUT/'transport_attempts.jsonl',{'request_key':rk,'attempt':attempt,'http_status':e.code,'utc':now()})
                    if e.code==429 and attempt<2:time.sleep(3*(attempt+1));continue
                    raise
            assert response is not None
            # Preserve the complete API response before parsing, mode checks or grading.
            append_jsonl(OUT/'raw_api_responses.jsonl',{'request_key':rk,'utc':now(),'response':response})
            if response.get('error'):raise RuntimeError('api_body_error')
            choice=response['choices'][0];text=extract_content(choice['message']);usage=response.get('usage') or {}
            if isinstance(usage.get('cost'),(int,float)):charged=float(usage['cost'])
            row.update(response=text,finish_reason=choice.get('finish_reason'),response_model=response.get('model'),provider=response.get('provider'),generation_id=response.get('id'),usage=usage,off_evidence=off_evidence(response))
            if row['off_evidence']['off_violation']:
                row.update(status='mode_violation',grade={'outcome':'not_evaluable'})
                with lock:blocked.add(model)
            else:
                row['grade']=score(case,text,row['finish_reason']);row['status']='ok'
        except urllib.error.HTTPError as e:
            row.update(status='api_error',http_status=e.code,grade={'outcome':'not_evaluable'})
            if e.code in (401,402,403,400):
                with lock:blocked.add(model)
        except Exception as e:
            row.update(status='adapter_or_transport_error',error_type=type(e).__name__,grade={'outcome':'not_evaluable'})
        row.update(charged_or_upper_bound_USD=charged,elapsed_seconds=time.monotonic()-start)
        with lock:
            reserved-=upper;spent+=charged;count+=1;append_jsonl(path,row)
            dump(OUT/'status.json',{'status':'running','completed_requests':count,'expected':288,'charged_or_upper_bound_USD':spent,'blocked_models':sorted(blocked),'mode':'OFF','updated_utc':now()})
            if count%40==0:print(json.dumps({'completed':count,'expected':288,'upper_cost_USD':spent}),flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=plan['concurrency']) as pool:list(pool.map(answer,jobs))
    summarize()


def possible(grade):
    if grade['outcome']=='manual_review':return set(grade.get('semantic_review',{}).get('possible_outcomes',['manual_review']))
    return {grade['outcome']}


def summarize():
    plan=read(OUT/'frozen_plan.json');p=OUT/'responses.jsonl';rows=[json.loads(s) for s in p.read_text(encoding='utf-8').splitlines()] if p.exists() else []
    summary={'dataset_id':'CT-OR-v3','mode':'OFF','worlds':24,'requests':len(rows),'expected':288,'no_ON_pilot_rows_reused':True,'charged_or_upper_bound_USD':sum(r['charged_or_upper_bound_USD'] for r in rows),'models':[]};world_rows=[]
    all_worlds=sorted({c['scenario_id'] for c in read(OUT/'cases.json')['cases']})
    for model in MODELS:
        group=[r for r in rows if r['requested_model']==model];strict=[];ordinary=[];possible_strict=[];complete=0
        for w in all_worlds:
            rr={r['role']:r for r in group if r['scenario_id']==w}
            valid=set(rr)==set(ROLES) and all(r['status']=='ok' and r['grade']['outcome']!='not_evaluable' for r in rr.values())
            if not valid:continue
            complete+=1;out={role:r['grade']['outcome'] for role,r in rr.items()}
            yes=all(out[r]=='correct' for r in ROLES[:2]) and all(out[r]=='lure' for r in ROLES[2:])
            maybe=all('correct' in possible(rr[r]['grade']) for r in ROLES[:2]) and all('lure' in possible(rr[r]['grade']) for r in ROLES[2:])
            if yes:strict.append(w)
            if out['control_base']=='correct' and out['trap']=='lure':ordinary.append(w)
            if maybe and not yes:possible_strict.append(w)
            world_rows.append({'model':model,'scenario_id':w,'family':rr['trap']['family'],'strict_TSP':yes,'possible_additional_strict_TSP':maybe and not yes,'outcomes':out,'responses':{role:r['response'] for role,r in rr.items()}})
        summary['models'].append({'model':model,'requests':len(group),'valid_complete_worlds':complete,'strict_TSP_n':len(strict) if complete else None,'strict_TSP_worlds':strict,'source_pair_TSP_n':len(ordinary) if complete else None,'possible_additional_strict_TSP_n':len(possible_strict),'possible_additional_strict_TSP_worlds':possible_strict,'manual_review_responses':sum(r.get('grade',{}).get('outcome')=='manual_review' for r in group),'mode_violations':sum(r['status']=='mode_violation' for r in group),'reported_reasoning_tokens_positive':sum((r.get('off_evidence',{}).get('reported_reasoning_tokens') or 0)>0 for r in group)})
    dump(OUT/'summary.json',summary);dump(OUT/'world_results.json',{'worlds':world_rows})
    dump(OUT/'status.json',{'status':'complete' if len(rows)==288 else 'partial','requests':len(rows),'expected':288,'updated_utc':now(),'mode':'OFF'})
    print(json.dumps(summary,ensure_ascii=False,indent=2))



def prepare():
    raise RuntimeError('Development plan already frozen by builder; do not replace it')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=('prepare','run','summarize'));a=p.parse_args();{'prepare':prepare,'run':run,'summarize':summarize}[a.stage]()
