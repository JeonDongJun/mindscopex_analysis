"""Scoped continuation after an empty content-filter event with missing usage.

The original row stays mode_unverified/not_evaluable. A fresh zero-token OFF
preflight permits *other unsent questions* to continue; positive reasoning or
unexplained missing telemetry is never exempted.
"""
from __future__ import annotations
import argparse,json,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import run_ct_or_clear_multivendor_20261115 as R
from scripts.openrouter_common import http_json,load_dotenv,append_jsonl,utc_now,extract_content,read_jsonl
OUT=R.OUT
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def eligible(r):
    e=r.get('off_evidence')or{}
    return r.get('status')=='mode_unverified' and r.get('finish_reason')=='content_filter' and not r.get('response','').strip() and not r.get('usage') and e.get('reasoning_tokens')is None and not e.get('trace_fields')and not e.get('visible_thinking_tags')
def qualify():
    rows=R.E.rows();events=[r for r in rows if eligible(r)];assert events
    old=read_jsonl(OUT/'filter_requalification.jsonl');done={j for r in old if r['status']=='PASS'for j in r['exempt_filtered_job_ids']}
    load_dotenv(ROOT/'.env');key=os.environ.get('OPENROUTER_API_KEY','').strip();assert key;plan=read(OUT/'run_plan.json')
    for model in sorted({r['model']for r in events if r['job_id']not in done}):
        route=plan['routes'][model]
        payload={'model':model,'messages':[{'role':'user','content':'What is 12 + 17? Give only the number.'}],**plan['request']}
        payload['provider']=dict(payload['provider'],only=[route['tag']])
        row={'model':model,'utc':utc_now(),'exempt_filtered_job_ids':[r['job_id']for r in events if r['model']==model],'request':payload}
        response=http_json('https://openrouter.ai/api/v1/chat/completions',method='POST',headers={'Authorization':'Bearer '+key,'X-Title':'CT-OR OFF route requalification after filter'},payload=payload,timeout=90)
        ev=R.E.evidence(response);text=extract_content(response['choices'][0]['message'])
        row.update(response=response,off_evidence=ev,status='PASS' if text.rstrip('.')=='29'and ev['reasoning_tokens']==0 and not ev['trace_fields']and not ev['visible_thinking_tags']and response.get('provider')==route['provider_name']else'not_verified')
        append_jsonl(OUT/'filter_requalification.jsonl',row);print(json.dumps({'model':model,'status':row['status'],'exempt_job_ids':row['exempt_filtered_job_ids']}),flush=True)
def prepare(stage):
    original=read(OUT/'stage_initial/jobs.json');seen={r['case_id']+'|'+r['model']for r in R.E.rows()if r.get('replicate',0)==0 and r['role']in['control','trap']}
    jobs=[{'model':j['model'],'case':j['case'],'source_original_job_id':j['job_id']}for j in original['jobs']if j['case']['case_id']+'|'+j['model']not in seen]
    R.E.freeze(stage,jobs,{'only_original_unsubmitted_jobs':True,'original_jobs_sha256':R.sha(OUT/'stage_initial/jobs.json'),'requalification_sha256':R.sha(OUT/'filter_requalification.jsonl'),'original_filtered_row_not_replaced':True})
def run(stage):
    plan=read(OUT/'run_plan.json');assert R.sha(Path(R.__file__))==plan['wrapper_sha256'];assert R.sha(Path(R.V.__file__))==plan['grader_wrapper_sha256']
    records=read_jsonl(OUT/'filter_requalification.jsonl');qualified={r['model']for r in records if r['status']=='PASS'}
    original=R.E.rows
    def budget_and_guard_rows():
        # Only the in-memory scheduling label changes. All raw evidence and costs remain.
        return [dict(r,status='filtered_missing_telemetry_requalified')if r['model']in qualified and eligible(r)else r for r in original()]
    R.E.rows=budget_and_guard_rows
    R.E.run(stage)
    R.V.write_json(OUT/'filter_guard_overrides.json',{'utc':utc_now(),'source_sha256':R.sha(Path(__file__)),
        'reason':'Only empty server content_filter results lacking usage are non-evaluable and do not invalidate subsequent independent OFF requests after route requalification.',
        'qualified_models':sorted(qualified),'filtered_jobs_still_unverified_and_never_scored':[r['job_id']for r in original()if r['model']in qualified and eligible(r)],
        'positive_reasoning_unexplained_missing_usage_or_trace_still_blocks':True,'raw_responses_unchanged':True})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['qualify','prepare','run']);p.add_argument('--stage');a=p.parse_args();R.bind()
    if a.action=='qualify':qualify()
    elif a.action=='prepare':prepare(a.stage or 'initial_continuation')
    else:run(a.stage)
