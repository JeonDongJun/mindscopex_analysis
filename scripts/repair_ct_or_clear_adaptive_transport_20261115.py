"""Pre-registered transport-only repair; never retry a substantive answer."""
from __future__ import annotations
import argparse, copy, hashlib, json, sys, time, urllib.error
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import run_ct_or_clear_adaptive_20261115 as R

def eligible_error(row, raw):
    if row['status']=='http_error' and row.get('http_status') in [502,504]:return True
    if row['status']=='transport_error' and row.get('error_type') in ['TimeoutError','SocketTimeout','timeout']:return True
    response=raw.get(row['job_id'],{})
    error=response.get('error') or {}
    return row['status']=='malformed_response' and error.get('code')==502 and (error.get('metadata') or {}).get('error_type')=='provider_unavailable'

def send_once(campaign,job,stage,route):
    """One actual send; explicit 429 also returns without an internal retry."""
    m,c=job['model'],job['case']
    payload={'model':m,'messages':[{'role':'system','content':campaign.plan['system']},{'role':'user','content':c['question']}],**copy.deepcopy(campaign.plan['request'])}
    payload['provider']['only']=[route['tag']]
    pricing=route['pricing'];pp=max([float(pricing['prompt'])]+[float(x.get('prompt',pricing['prompt'])) for x in pricing.get('overrides',[])]);op=max([float(pricing['completion'])]+[float(x.get('completion',pricing['completion'])) for x in pricing.get('overrides',[])])
    upper=(len(json.dumps(payload['messages']).encode())+512)*pp+int(payload['max_tokens'])*op
    row={'job_id':job['job_id'],'stage':stage,'model':m,'case_id':c['case_id'],'world_id':c['world_id'],'family':c['family'],'role':c['role'],'revision':c['revision'],'replicate':0,'utc':R.utc_now(),'transport_repair_of':job.get('transport_repair_of')}
    if campaign.count>=campaign.plan['max_actual_model_attempts'] or campaign.spent+upper>campaign.plan['budget_USD_cap'] or m in campaign.blocked:
        return dict(row,status='blocked_or_budget_exhausted',grade={'outcome':'not_evaluable'})
    campaign.count+=1;attempt_id=f'{campaign.count:05d}|{job["job_id"]}|0';charge=upper;started=time.monotonic()
    R.append_jsonl(R.OUT/'requests.jsonl',{'attempt_id':attempt_id,'job_id':job['job_id'],'stage':stage,'attempt':0,'utc':R.utc_now(),'upper_USD':upper,'payload':payload})
    receipt={'attempt_id':attempt_id,'job_id':job['job_id'],'stage':stage,'model':m,'attempt':0,'utc':R.utc_now()}
    try:
        response=R.http_json('https://openrouter.ai/api/v1/chat/completions',method='POST',headers={'Authorization':'Bearer '+campaign.key,'X-Title':'CT-OR transport-only repair OFF'},payload=payload,timeout=90)
        R.append_jsonl(R.OUT/'raw_api_responses.jsonl',{'attempt_id':attempt_id,'job_id':job['job_id'],'utc':R.utc_now(),'response':response})
        cost=(response.get('usage') or {}).get('cost')
        if isinstance(cost,(int,float)):charge=float(cost)
        receipt.update(status='received',generation_id=response.get('id'))
        choices=response.get('choices')
        if not isinstance(choices,list) or not choices or not isinstance(choices[0].get('message'),dict):
            row.update(status='malformed_response',grade={'outcome':'not_evaluable'})
        else:
            choice=choices[0];text=R.extract_content(choice['message']);ev=R.E.evidence(response)
            if response.get('provider')!=route['provider_name']:status='provider_mismatch'
            elif ev['reasoning_tokens'] is None:status='mode_unverified'
            elif ev['reasoning_tokens']!=0 or ev['trace_fields'] or ev['visible_thinking_tags']:status='mode_violation'
            else:status='ok'
            row.update(status=status,response=text,finish_reason=choice.get('finish_reason'),off_evidence=ev,usage=response.get('usage'),response_model=response.get('model'),provider=response.get('provider'),generation_id=response.get('id'))
            row['grade']=R.grade(c['answer_spec'],text,choice.get('finish_reason')) if status=='ok' else {'outcome':'not_evaluable'}
            row['format_grade']=R.format_grade(c['answer_spec'],text,choice.get('finish_reason')) if status=='ok' else {'outcome':'not_evaluable'}
            if status in ['provider_mismatch','mode_unverified','mode_violation']:campaign.blocked.add(m)
    except urllib.error.HTTPError as exc:
        row.update(status='http_error',http_status=exc.code,grade={'outcome':'not_evaluable'});receipt.update(status='http_error',http_status=exc.code)
        if exc.code in [400,401,402,403]:campaign.blocked.add(m)
    except Exception as exc:
        row.update(status='transport_error',error_type=type(exc).__name__,grade={'outcome':'not_evaluable'});receipt.update(status='transport_error',error_type=type(exc).__name__)
    receipt['charged_or_upper_USD']=charge;campaign.spent+=charge
    R.append_jsonl(R.OUT/'attempt_receipts.jsonl',receipt)
    row.update(charged_or_upper_USD=charge,elapsed_seconds=time.monotonic()-started)
    return row

def main(revision):
    plan=R.assert_frozen()
    amendment=R.OUT/f'transport_repair_revision{revision}_amendment.json'
    if not amendment.exists():
        R.write_json(amendment,{'utc':R.utc_now(),'authority':'Root authorizes bounded same-input transport repair at round boundary; not answer based.','runner_sha256':R.sha(Path(__file__)),'base_plan_sha256':R.sha(R.OUT/'run_plan.json'),'revision':revision,'max_additional_sends_per_failed_job':2,'Grok_concurrency':1,'all_repair_concurrency':1,'backoff_seconds':10,'eligible':'HTTP502/504, explicit timeout, or HTTP200 structured502 provider_unavailable. Only transport failures; valid answers never retried.','budget':'Same global10000actualattempts/$10cap including all prior sends; no separate budget.','subsequent_new_lures':'Fresh unchanged same-model control queued if none was yet queried for that revision.'})
    assert R.read(amendment)['runner_sha256']==R.sha(Path(__file__))
    campaign=R.Campaign(plan)
    original=[r for r in R.rows() if r['revision']==revision and r['stage'] in [f'revision{revision}',f'matched{revision}']]
    raw={r['job_id']:r['response'] for r in R.read_jsonl(R.OUT/'raw_api_responses.jsonl')}
    byid={j['job_id']:j for p in R.OUT.glob('stage_*/jobs.json') for j in R.read(p)['jobs']}
    repair_orig=[r for r in original if eligible_error(r,raw)]
    for attempt in [1,2]:
        stage=f'transport_revision{revision}_pass{attempt}'
        already=R.rows()
        jobs=[]
        for orig in repair_orig:
            previous=[r for r in already if r.get('transport_repair_of')==orig['job_id']]
            if any(r['status']=='ok' for r in previous):continue
            if len(previous)>=attempt:continue
            if previous and not eligible_error(previous[-1],raw):continue
            j=copy.deepcopy(byid[orig['job_id']]);j['transport_repair_of']=orig['job_id'];jobs.append(j)
        frozen=R.freeze(stage,jobs,{'transport_only':True,'amendment_sha256':R.sha(amendment),'attempt':attempt})
        folder=R.OUT/('stage_'+stage);seen={r['job_id'] for r in R.read_jsonl(folder/'responses.jsonl')}
        pending=[j for j in frozen if j['job_id'] not in seen]
        for index,j in enumerate(pending):
            time.sleep(10 if index==0 else 1)
            r=send_once(campaign,j,stage,plan['routes'][j['model']]);R.append_jsonl(folder/'responses.jsonl',r)
            if (index+1)%10==0:R.emit({'repair_stage':stage,'saved':index+1,'expected':len(pending),'attempts':campaign.count,'cost_or_upper_USD':campaign.spent})
        raw={r['job_id']:r['response'] for r in R.read_jsonl(R.OUT/'raw_api_responses.jsonl')}
    current=R.rows()
    controls={(r['model'],r['world_id'],r['revision']) for r in current if r['role']=='control'}
    source=R.source_cases();jobs=[];queued=set()
    for t in current:
        key=(t['model'],t['world_id'],t['revision'])
        if t['revision']!=revision or t['role']!='trap' or t['status']!='ok' or t['grade']['outcome']!='lure' or key in controls or key in queued:continue
        c=copy.deepcopy(source[(t['world_id'],'control')]);c.update(case_id=f'{t["world_id"]}__r{revision}_fresh_control',revision=revision,variant=revision,partition='exposed_development')
        jobs.append({'model':t['model'],'case':c});queued.add(key)
    stage=f'transport_matched{revision}'
    frozen=R.freeze(stage,jobs,{'fresh_C_after_transport_repaired_lure':True,'amendment_sha256':R.sha(amendment),'concurrency':1,'single_actual_send_per_new_control':True})
    folder=R.OUT/('stage_'+stage);seen={r['job_id'] for r in R.read_jsonl(folder/'responses.jsonl')}
    for j in frozen:
        if j['job_id'] in seen:continue
        r=send_once(campaign,j,stage,plan['routes'][j['model']]);R.append_jsonl(folder/'responses.jsonl',r)
    R.report()
    R.emit({'repair_eligible_original_errors':len(repair_orig),'fresh_controls':len(jobs),'revision':revision})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--revision',type=int,required=True);a=p.parse_args();main(a.revision)
