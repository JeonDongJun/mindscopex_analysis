"""Separately frozen full-96-world BF16 route sensitivity, not primary replacement."""
from __future__ import annotations
import argparse,collections,json,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import run_ct_or_clear_multivendor_20261115 as R
from scripts import ct_or_clear_multivendor_semantic_20261115 as S
from scripts.openrouter_common import http_json,load_dotenv,read_jsonl,utc_now
OUT=ROOT/'results/ct_or_clear_kimi_bf16_20261115';MODEL='moonshotai/kimi-k3.1-pro'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def bind():
    R.bind();R.E.OUT=OUT;R.E.MODELS=[MODEL];R.E.summarize=report
def prepare():
    OUT.mkdir(parents=True,exist_ok=True);assert not(OUT/'run_plan.json').exists()
    main=read(R.OUT/'run_plan.json');ep=read(R.OUT/'moonshotai_kimi-k3.1-pro_endpoints.json');route=next(e for e in ep['data']['endpoints']if e.get('tag')=='deepinfra/bf16'and e.get('status')==0 and e.get('quantization')=='bf16'and'reasoning'in e.get('supported_parameters',[]))
    load_dotenv(ROOT/'.env');key=os.environ.get('OPENROUTER_API_KEY','').strip();assert key
    payload={'model':MODEL,'messages':[{'role':'user','content':'What is 12 + 17? Give only the number.'}],**main['request'],'max_tokens':128}
    payload['provider']=dict(payload['provider'],only=[route['tag']])
    response=http_json('https://openrouter.ai/api/v1/chat/completions',method='POST',headers={'Authorization':'Bearer '+key,'X-Title':'CT-OR BF16 route OFF preflight'},payload=payload,timeout=90)
    ev=R.E.evidence(response);answer=response['choices'][0]['message'].get('content','').strip();passed=answer.rstrip('.')=='29'and ev['reasoning_tokens']==0 and not ev['trace_fields']and not ev['visible_thinking_tags']and response.get('provider')==route['provider_name']
    R.V.write_json(OUT/'preflight.json',{'utc':utc_now(),'request':payload,'response':response,'off_evidence':ev,'route':route,'status':'PASS'if passed else'not_verified'})
    if not passed:print(json.dumps({'status':'preflight_not_verified','off_evidence':ev}));return
    prior_rows=[r for p in R.OUT.glob('stage_*/responses.jsonl')for r in read_jsonl(p)];requal=read_jsonl(R.OUT/'filter_requalification.jsonl')
    oldcost=sum(r['charged_or_upper_USD']for r in prior_rows)+main['preflight_cost_USD']+sum(float(r['response'].get('usage',{}).get('cost')or 0)for r in requal)
    oldcalls=len(prior_rows)+main['preflight_calls']+len(requal);precost=float(response.get('usage',{}).get('cost')or 0)
    plan={'name':'Kimi K3.1 Pro BF16 route sensitivity on all fixed96Clearworlds','created_utc':utc_now(),'date':'2026-11-15','models':[MODEL],
        'dataset_sha256':R.sha(R.DATA),'runner_sha256':R.sha(Path(R.E.__file__)),'wrapper_sha256':R.sha(Path(__file__)),'grader_wrapper_sha256':main['grader_wrapper_sha256'],
        'routes':{MODEL:route},'system':main['system'],'request':main['request'],'budget_USD_cap':10.-oldcost-precost,'max_API_calls':3000-oldcalls-1,
        'prior_total_cost_or_upper_USD':oldcost,'prior_total_API_calls':oldcalls,'preflight_cost_USD':precost,'sampling':main['sampling'],
        'scope':'All96originaldiscoveryworldsv0matchedC/T,192calls.No new rewrites, no new data, no selected-case-only transport.48unqueriedtemplates untouched.',
        'comparison':'Published BF16 DeepInfra route versus earlier fixed Decart MXFP4 route. Serving stack and route also differ, so not isolated quantization causal effect.',
        'precision':'BF16 is provider-published metadata, not independently byte-verified native weights.',
        'no_additional_checks':'No extra CF/P or confirmation calls in this bounded sensitivity phase.'}
    R.V.write_json(OUT/'run_plan.json',plan)
    jobs=[{'model':MODEL,'case':c}for c in read(R.DATA)['cases']if c['partition']=='discovery'and c['variant']==0 and c['role']in['control','trap']]
    R.E.freeze('initial',jobs,{'same96v0cases_sha256':R.sha(R.DATA),'prior_panel_unchanged':True})
    print(json.dumps({'status':'PASS','route':route['tag'],'jobs':len(jobs)}))
def report():
    rows=[r for p in OUT.glob('stage_*/responses.jsonl')for r in read_jsonl(p)]
    data=read(R.DATA);cases={c['case_id']:c for c in data['cases']};lookup={(r['world_id'],r['role']):r for r in rows};pairs=[]
    for w in data['worlds']:
        if w['partition']!='discovery':continue
        c=lookup.get((w['world_id'],'control'));t=lookup.get((w['world_id'],'trap'))
        if not c or not t:continue
        cs=S.semantic(cases[c['case_id']],c);ts=S.semantic(cases[t['case_id']],t)
        pairs.append({'world_id':w['world_id'],'family':w['family'],'control_exact':c['grade']['outcome'],'trap_exact':t['grade']['outcome'],
            'control_semantic':cs['semantic_outcome'],'trap_semantic':ts['semantic_outcome'],
            'strict_TSP':c['status']=='ok'and t['status']=='ok'and c['grade']['outcome']=='correct'and t['grade']['outcome']=='lure',
            'semantic_TSP':c['status']=='ok'and t['status']=='ok'and cs['semantic_outcome']=='correct'and ts['semantic_outcome']=='lure'})
    out={'model':MODEL,'route':'deepinfra/bf16','responses':len(rows),'expected_responses':192,'pairs_received':len(pairs),
        'cost_or_upper_USD':sum(r['charged_or_upper_USD']for r in rows),'status_counts':dict(collections.Counter(r['status']for r in rows)),
        'strict_control_correct':sum(p['control_exact']=='correct'for p in pairs),'strict_trap_correct':sum(p['trap_exact']=='correct'for p in pairs),
        'strict_TSP':sum(p['strict_TSP']for p in pairs),'semantic_TSP':sum(p['semantic_TSP']for p in pairs),
        'semantic_control_correct':sum(p['control_semantic']=='correct'for p in pairs),'semantic_trap_correct':sum(p['trap_semantic']=='correct'for p in pairs),
        'cutoffs':sum(r.get('finish_reason')=='length'for r in rows),'pairs':pairs}
    R.V.write_json(OUT/'summary.json',out);print(json.dumps({k:v for k,v in out.items()if k!='pairs'},ensure_ascii=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run','report']);a=p.parse_args();bind()
    if a.action=='prepare':prepare()
    elif a.action=='run':
        plan=read(OUT/'run_plan.json');assert R.sha(Path(__file__))==plan['wrapper_sha256'];assert R.sha(Path(R.V.__file__))==plan['grader_wrapper_sha256'];R.E.run('initial')
    else:report()
