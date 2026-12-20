"""Resumable bounded OFF evaluation; stage inputs are frozen before requests."""
from __future__ import annotations
import argparse
import collections
import concurrent.futures
import copy
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import threading
import time
import urllib.error

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts.openrouter_common import append_jsonl, extract_content, http_json, load_dotenv, read_jsonl, utc_now, write_json
from scripts import cognitive_traps_v3_frontier_off_20261105 as original
from scripts import cognitive_traps_v3_answer_review_20261105 as explicit

OUT = ROOT / 'results/cognitive_traps_frontier_trap_search_20261107'
DATA = ROOT / 'experiments/assets/cognitive_traps_frontier_trap_only_dev_20261107'
MODELS = ('openai/gpt-6.1-terra', 'openai/gpt-6-luna', 'deepseek/deepseek-v4-pro-0813')
SYSTEM = original.SYSTEM


def read(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def digest(x): return hashlib.sha256(json.dumps(x, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def grade(case, text, finish, evidence):
    if evidence['reasoning_tokens'] != 0 or evidence['trace_fields'] or evidence['visible_thinking_tags']:
        return {'outcome': 'not_evaluable', 'reason': 'OFF_not_verified'}
    prior = original.score(case, text, finish)
    supplement = explicit.review(case, text, prior)
    if supplement:
        return dict(prior, prior_outcome=prior['outcome'], outcome=supplement['outcome'], explicit_review=supplement)
    return prior


def off_evidence(response):
    message = response['choices'][0]['message']; usage = response.get('usage') or {}
    tokens = (usage.get('completion_tokens_details') or {}).get('reasoning_tokens', usage.get('reasoning_tokens'))
    text = extract_content(message)
    return {'reasoning_tokens': tokens,
            'trace_fields': [k for k in ('reasoning', 'reasoning_content', 'reasoning_details') if message.get(k)],
            'visible_thinking_tags': bool(re.search(r'</?(?:think|thinking|analysis)\b', text, re.I))}


def frozen_sources():
    return [Path(__file__), Path(original.__file__), Path(explicit.__file__),
            ROOT/'scripts/cognitive_traps_9b_rewrite_score_20261103.py',
            ROOT/'scripts/review_cognitive_traps_four_model_transfer_20261103.py',
            ROOT/'scripts/adjudicate_cognitive_traps_open_response_eval_20261103.py',
            ROOT/'scripts/score_cognitive_traps_open_response_20261103.py', ROOT/'scripts/openrouter_common.py']


def prepare():
    assert not (OUT/'run_plan.json').exists()
    OUT.mkdir(parents=True, exist_ok=True)
    pointer = read(ROOT/'experiments/ct_or_frontier_current.json')
    assert sha(ROOT/pointer['plan_path']) == pointer['plan_sha256']
    assert tuple(pointer['active_exact_model_ids']) == MODELS
    work = ROOT/'_workspace/cognitive_traps_frontier_run_20261107'
    catalog = read(work/'catalog.json'); metadata = {m:next(v for v in catalog['data'] if v['id']==m) for m in MODELS}
    endpoints = {}
    for m in MODELS:
        assert not metadata[m]['reasoning']['mandatory'] and 'none' in metadata[m]['reasoning']['supported_efforts']
        ep = read(work/(m.replace('/','_')+'_endpoints.json'))['data']['endpoints']
        tag = 'deepseek' if m.startswith('deepseek/') else 'openai'
        endpoints[m] = next(v for v in ep if v['tag']==tag)
        assert endpoints[m]['status']==0
    request = {'reasoning': {'enabled': False, 'effort':'none'}, 'max_tokens':64,
               'provider': {'require_parameters':True, 'allow_fallbacks':False}}
    plan = {'client_date':'2026-11-07', 'protocol_id':pointer['protocol_id'], 'prepared_utc':utc_now(),
            'source_plan_sha256':sha(DATA/'plan.json'), 'metadata':metadata, 'endpoints':endpoints,
            'catalog_sha256':sha(work/'catalog.json'), 'models':MODELS, 'system':SYSTEM, 'request':request,
            'provider_only': {m:('deepseek' if m.startswith('deepseek/') else 'openai') for m in MODELS},
            'ignore_provider_variants': ['openai/flex','openai/fast'],
            'sources':{p.relative_to(ROOT).as_posix():sha(p) for p in frozen_sources()},
            'budget_USD_cap':10., 'max_API_calls':4500, 'concurrency':6,
            'sampling':'Provider defaults; no temperature or seed requested, no greedy claim.',
            'stages':'35baseline permodel; round1sixtraps/world; up to2additional adaptive rounds on discovery only; frozen winners confirmed in3fresh matched pairs; frozen variants applied to remaining prospective partitions.',
            'transport':'Retry explicit429 only, max3attempts. Unknown-result transport failures saved and never automatically resent. Every request/response is saved before grading.',
            'OFF_guard':'Require reported0 and absent reasoning fields. Positive reasoning or missing telemetry blocks further requests to that model. Visible thinking text invalidates that response, not a lure.',
            'selection':'All3models are adaptive search targets, not independent model holdouts. Rank variants by baseline-qualified designated lure count, then distinctmodelswithhit, then fewer errors/unresolved, then variantID. At most2leading variants pertype for next round.',
            'confirmation':'Winner permodel/family selected from discovery; model-world is not independent across variants or repetitions. Confirm selected discovery and untouched new-expression worlds in3fresh C/T pairs. Stable means3/3bothcontrolcorrect andtraplure.',
            'data_warning':'All175sourceworlds were historically evaluated; prospective partitions refer only to new expressions. No untouched benchmark claim.',
            'precision_warning':'Provider and published quantization metadata preserved. OfficialDeepSeek endpoint precision is unknown; no unquantized weight claim.'}
    write_json(OUT/'run_plan.json',plan)
    write_json(OUT/'stages.json',{'prepared':True})
    jobs = [{'model':m,'case':c,'role':'baseline'} for c in read(DATA/'pilot_baseline_controls.json')['cases'] for m in MODELS]
    freeze_stage('baseline', jobs, {'scope':'All35pilotworlds, fresh once permodel, no reused historical responses'})
    print(json.dumps({'prepared':True,'baseline_calls':len(jobs),'max_calls':4500,'models':MODELS}))


def freeze_stage(stage, jobs, notes):
    folder=OUT/stage; folder.mkdir(parents=True,exist_ok=True)
    for i,j in enumerate(jobs):
        j.setdefault('job_id',f'{stage}|{j["model"]}|{j["case"]["case_id"]}|{j.get("replicate",0)}|{j["role"]}')
        j['job_index']=i
    assert len({j['job_id'] for j in jobs})==len(jobs)
    p=folder/'jobs.json'; assert not p.exists(), 'No overwrite of frozen stage'
    write_json(p,{'stage':stage,'frozen_utc':utc_now(),'jobs':jobs,'notes':notes,'source_run_plan_sha256':sha(OUT/'run_plan.json')})


def all_rows():
    return [r for p in OUT.glob('*/responses.jsonl') for r in read_jsonl(p)]


def run(stage):
    plan=read(OUT/'run_plan.json')
    for name,h in plan['sources'].items(): assert sha(ROOT/name)==h,name
    folder=OUT/stage; stage_plan=read(folder/'jobs.json'); assert stage_plan['source_run_plan_sha256']==sha(OUT/'run_plan.json')
    jobs=stage_plan['jobs']; old=read_jsonl(folder/'responses.jsonl'); seen={r['job_id'] for r in old}
    all_old=all_rows(); spent=sum(r['charged_or_upper_USD'] for r in all_old); count=len(all_old)
    assert count<=plan['max_API_calls']; reserved=0.; blocked=set(); lock=threading.Lock()
    for r in all_old:
        if r['status'] in ('mode_violation','mode_unverified','provider_mismatch') or (r.get('http_status') in (400,401,402,403)):
            blocked.add(r['model'])
    load_dotenv(ROOT/'.env'); key=os.environ.get('OPENROUTER_API_KEY','').strip(); assert key
    def one(job):
        nonlocal spent,reserved,count
        model=job['model'];case=job['case']; provider=copy.deepcopy(plan['request']['provider'])
        provider['only']=[plan['provider_only'][model]]
        if provider['only']==['openai']:provider['ignore']=plan['ignore_provider_variants']
        messages=[{'role':'system','content':plan['system']},{'role':'user','content':case['question']}]
        payload={'model':model,'messages':messages,**plan['request'],'provider':provider}
        price=plan['endpoints'][model]['pricing']
        # Upper bound: UTF8 bytes +512, and worst public time-of-day price override.
        pprice=max([float(price['prompt'])]+[float(v.get('prompt',price['prompt'])) for v in price.get('overrides',[])])
        oprice=max([float(price['completion'])]+[float(v.get('completion',price['completion'])) for v in price.get('overrides',[])])
        upper=(len(json.dumps(messages,ensure_ascii=False).encode())+512)*pprice+64*oprice
        with lock:
            if model in blocked or spent+reserved+upper>plan['budget_USD_cap'] or count>=plan['max_API_calls']:return
            reserved+=upper;count+=1
        row={k:v for k,v in job.items() if k!='case'}
        row.update(model=model,case_id=case['case_id'],parent_scenario_id=case.get('parent_scenario_id',case['scenario_id']),
                   family=case['family'],utc=utc_now(),prompt_sha256=digest(messages),request_sha256=digest(payload))
        charged=upper;start=time.monotonic()
        try:
            response=None
            for attempt in range(3):
                append_jsonl(folder/'requests.jsonl',{'job_id':job['job_id'],'attempt':attempt,'utc':utc_now(),'payload':payload})
                try:
                    response=http_json('https://openrouter.ai/api/v1/chat/completions',method='POST',headers={'Authorization':'Bearer '+key,'X-Title':'CT-OR adaptive trap search OFF'},payload=payload,timeout=90);break
                except urllib.error.HTTPError as exc:
                    append_jsonl(folder/'transport_attempts.jsonl',{'job_id':job['job_id'],'attempt':attempt,'HTTP':exc.code,'utc':utc_now()})
                    if exc.code==429 and attempt<2:time.sleep(2*(attempt+1));continue
                    raise
            append_jsonl(folder/'raw_api_responses.jsonl',{'job_id':job['job_id'],'utc':utc_now(),'response':response})
            choice=response['choices'][0];text=extract_content(choice['message']);usage=response.get('usage') or {}
            if isinstance(usage.get('cost'),(int,float)):charged=float(usage['cost'])
            evidence=off_evidence(response)
            row.update(response=text,finish_reason=choice.get('finish_reason'),usage=usage,off_evidence=evidence,
                       response_model=response.get('model'),provider=response.get('provider'),generation_id=response.get('id'))
            expected_provider=plan['endpoints'][model]['provider_name']
            if response.get('provider')!=expected_provider:
                row.update(status='provider_mismatch',grade={'outcome':'not_evaluable'})
                with lock:blocked.add(model)
            elif evidence['reasoning_tokens'] is None:
                row.update(status='mode_unverified',grade={'outcome':'not_evaluable'})
                with lock:blocked.add(model)
            elif evidence['reasoning_tokens']!=0 or evidence['trace_fields']:
                row.update(status='mode_violation',grade={'outcome':'not_evaluable'})
                with lock:blocked.add(model)
            else:
                row.update(status='ok',grade=grade(case,text,choice.get('finish_reason'),evidence))
        except urllib.error.HTTPError as exc:
            row.update(status='http_error',http_status=exc.code,grade={'outcome':'not_evaluable'})
            if exc.code in (400,401,402,403):
                with lock:blocked.add(model)
        except Exception as exc:
            row.update(status='transport_or_adapter_error',error_type=type(exc).__name__,grade={'outcome':'not_evaluable'})
        row.update(charged_or_upper_USD=charged,elapsed_seconds=time.monotonic()-start)
        with lock:
            spent+=charged;reserved-=upper;append_jsonl(folder/'responses.jsonl',row)
    pending=[j for j in jobs if j['job_id'] not in seen]
    with concurrent.futures.ThreadPoolExecutor(max_workers=plan['concurrency']) as pool:
        futures={pool.submit(one,j) for j in pending}
        while futures:
            done,futures=concurrent.futures.wait(futures,timeout=10,return_when=concurrent.futures.FIRST_COMPLETED)
            for f in done:f.result()
            rows=read_jsonl(folder/'responses.jsonl')
            status={'stage':stage,'saved':len(rows),'expected':len(jobs),'cost_charged_or_upper_USD':spent,'blocked':sorted(blocked),'utc':utc_now()}
            write_json(folder/'status.json',status)
    summarize(stage)


def summarize(stage):
    folder=OUT/stage; jobs=read(folder/'jobs.json')['jobs'];rows=read_jsonl(folder/'responses.jsonl')
    summary={'stage':stage,'requests_saved':len(rows),'expected':len(jobs),'complete':len(rows)==len(jobs),'models':[],
             'cost_USD':sum(r['charged_or_upper_USD'] for r in rows)}
    for model in MODELS:
        rr=[r for r in rows if r['model']==model]
        summary['models'].append({'model':model,'requests':len(rr),'outcomes':dict(collections.Counter(r['grade']['outcome'] for r in rr)),
                                  'statuses':dict(collections.Counter(r['status'] for r in rr)),
                                  'reasoning_tokens_zero':sum(r.get('off_evidence',{}).get('reasoning_tokens')==0 for r in rr),
                                  'providers':dict(collections.Counter(r.get('provider') for r in rr))})
    write_json(folder/'summary.json',summary);print(json.dumps(summary,ensure_ascii=False),flush=True)
    return summary


def round1():
    baseline=read_jsonl(OUT/'baseline/responses.jsonl');assert summarize('baseline')['complete']
    by={(r['model'],r['parent_scenario_id']):r for r in baseline};jobs=[];excluded=[]
    for c in read(DATA/'pilot_trap_candidates.json')['cases']:
        for model in MODELS:
            b=by[(model,c['parent_scenario_id'])]
            if b['grade']['outcome']=='correct':jobs.append({'model':model,'case':c,'role':'trap','baseline_job_id':b['job_id']})
            else:excluded.append({'model':model,'world':c['parent_scenario_id'],'baseline_outcome':b['grade']['outcome']})
    freeze_stage('round1',jobs,{'only_baseline_correct_worlds':True,'excluded_model_worlds':list({(v['model'],v['world'],v['baseline_outcome']) for v in excluded}),'heldout_used':False})
    print(json.dumps({'round1_jobs':len(jobs),'baseline_eligible_worlds':dict(collections.Counter(r['model'] for r in baseline if r['grade']['outcome']=='correct'))}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run','summarize','round1']);p.add_argument('--stage');args=p.parse_args()
    if args.action=='prepare':prepare()
    elif args.action=='round1':round1()
    elif args.action=='run':run(args.stage)
    else:summarize(args.stage)
