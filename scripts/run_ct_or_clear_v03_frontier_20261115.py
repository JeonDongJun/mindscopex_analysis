"""Frozen v0.3 validation; holdout requires root frozen-policy release."""
from __future__ import annotations
import argparse,collections,csv,hashlib,json,os,re,sys,urllib.error
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import ct_or_clear_v03_frontier_engine_20261115 as E
from scripts import run_ct_or_clear_v02_20261114 as V
from scripts.ct_or_clear_multivendor_semantic_20261115 import clean_scalar,terminal_box
from scripts.openrouter_common import append_jsonl,extract_content,http_json,load_dotenv,read_jsonl,utc_now

DATA=ROOT/'experiments/assets/ct_or_clear_v03_20261115/dataset.json'
OUT=ROOT/'results/ct_or_clear_v03_frontier_20261115'
MODELS=['anthropic/claude-haiku-5.5','x-ai/grok-4.3','mistralai/mistral-medium-3-5','z-ai/glm-5.2']
SHA='07e241427bd467cae8f2c0047643cfc51cf427e1e57757ca9de07ab0fbf05f93'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def bind():
    E.DATA=DATA;E.OUT=OUT;E.MODELS=MODELS;E.write_json=V.write_json
    if not hasattr(E,'grade_original'):E.grade_original=E.grade
    V.engine.grade_original=E.grade_original
    E.grade=V.grade;E.summarize=report
def semantic(case,row):
    initial=row.get('grade',{}).get('outcome','not_evaluable')
    if row.get('status')!='ok' or row.get('finish_reason')=='length':return initial
    text=row.get('response','').strip()
    if not text:return 'missing_output'
    kind=case['answer_spec']['kind'];final,_=V.extract_final(text,kind)
    if not final:
        fields=list(re.finditer(r'(?i)\bFINAL(?:\s+ANSWER)?\s*(?:\*\*)?\s*:\s*',text))
        if fields:
            candidate=clean_scalar(text[fields[-1].end():])
            if E.normalized(candidate,kind)is not None and(kind!='entity'or len(candidate.split())<=3):final=candidate
    if not final:
        candidate=terminal_box(text)
        if candidate is not None and E.normalized(candidate,kind)is not None:final=candidate
    if not final:return initial
    # Every v0.3 numeric question explicitly requests exact output: no rounding tolerance.
    return E.grade_original(case['answer_spec'],clean_scalar(final),row.get('finish_reason'))['outcome']
def preflight():
    OUT.mkdir(parents=True,exist_ok=True)
    if not(OUT/'catalog.json').exists():V.write_json(OUT/'catalog.json',http_json('https://openrouter.ai/api/v1/models',timeout=60))
    catalog=read(OUT/'catalog.json');prior=read(ROOT/'results/ct_or_clear_multivendor_20261115/run_plan.json')
    done={r['model']for r in read_jsonl(OUT/'preflight.jsonl')}
    load_dotenv(ROOT/'.env');key=os.environ.get('OPENROUTER_API_KEY','').strip();assert key
    for model in MODELS:
        if model in done:continue
        meta=next(m for m in catalog['data']if m['id']==model)
        assert not(meta.get('reasoning')or{}).get('mandatory')
        endpoints=http_json('https://openrouter.ai/api/v1/models/'+model+'/endpoints',timeout=60)
        V.write_json(OUT/(model.replace('/','_')+'_endpoints.json'),endpoints)
        tag=prior['routes'][model]['tag']
        route=next(e for e in endpoints['data']['endpoints']if e.get('tag')==tag and e.get('status')==0 and'reasoning'in e.get('supported_parameters',[]))
        payload={'model':model,'messages':[{'role':'system','content':'Return only the final number. No explanation.'},{'role':'user','content':'What is 12 + 17?'}],
                 'reasoning':{'enabled':False,'effort':'none'},'max_tokens':128,'provider':{'only':[tag],'require_parameters':True,'allow_fallbacks':False}}
        row={'model':model,'utc':utc_now(),'metadata':meta,'route':route,'request':payload}
        try:
            response=http_json('https://openrouter.ai/api/v1/chat/completions',method='POST',headers={'Authorization':'Bearer '+key,'X-Title':'CT-OR Clear v0.3 OFF preflight'},payload=payload,timeout=90)
            ev=E.evidence(response);answer=extract_content(response['choices'][0]['message'])
            row.update(response=response,off_evidence=ev,status='PASS'if ev['reasoning_tokens']==0 and not ev['trace_fields']and not ev['visible_thinking_tags']and answer.strip().rstrip('.')=='29'and response.get('provider')==route['provider_name']and response['choices'][0].get('finish_reason')!='length'else'not_verified')
        except urllib.error.HTTPError as exc:row.update(status='http_error',http_status=exc.code,error_body=exc.read().decode(errors='replace')[:1200])
        except Exception as exc:row.update(status='transport_error',error_type=type(exc).__name__)
        append_jsonl(OUT/'preflight.jsonl',row)
        print(json.dumps({'model':model,'status':row['status'],'reasoning_tokens':row.get('off_evidence',{}).get('reasoning_tokens'),'route':tag}),flush=True)
        if row.get('http_status')in[401,402,403]:break
def prepare():
    assert not(OUT/'run_plan.json').exists();assert sha(DATA)==SHA
    pre=read_jsonl(OUT/'preflight.jsonl');passed={r['model']:r for r in pre if r.get('status')=='PASS'};assert all(m in passed for m in MODELS)
    data=read(DATA);worlds=[w for w in data['worlds']if w['partition']=='new_discovery'];assert len(worlds)==480
    old=read(ROOT/'results/ct_or_clear_multivendor_20261115/run_plan.json')
    cost=sum(float(r.get('response',{}).get('usage',{}).get('cost')or 0)for r in pre)
    plan={'name':'CT-OR Clear v0.3.0-dev frontier fixed discovery','date':'2026-11-15','utc':utc_now(),'models':MODELS,'dataset_sha256':SHA,
          'runner_sha256':sha(Path(E.__file__)),'wrapper_sha256':sha(Path(__file__)),'primary_grader_sha256':sha(Path(V.__file__)),
          'preflight_sha256':sha(OUT/'preflight.jsonl'),'routes':{m:passed[m]['route']for m in MODELS},'system':old['system'],'request':old['request'],
          'budget_USD_cap':10.-cost,'max_API_calls':8000-len(pre),'preflight_calls':len(pre),'preflight_cost_USD':cost,
          'concurrency':6,'per_model_concurrency':2,'sampling':old['sampling'],'OFF_guard':old['OFF_guard'],
          'discovery_worlds':480,'holdout_worlds':240,'initial_calls':3840,
          'scope':'480new_discovery v0matchedC/T permodel, then240new_template_holdout v0matchedC/T permodel only after root frozen-policy release. No wordingsearch.',
          'grading':'Original frozen FINAL exact grader primary; pre-frozen terminal-inline-FINAL/boxed format-only sensitivity. Exact numeric fractions; NO rounding tolerance in v0.3.',
          'followup':'Select deterministic hash-first at most160 observed model-worlds from strict+format-only TSP union, at most40/model; all chosen before followup outputs. Two new C/T pairs plusCF/P=6calls per selectedmodel-world; max960. Separate evidence tiers retained.',
          'selection_budget':'3840initial+atmost960followup+1920releasedholdout=6720jobs,leaving1276APIattempts for explicit429retry within8000 including4preflights.',
          'holdout_policy':'Root release receipt with dataset SHA and frozen policy file+SHA is mandatory before holdout jobs can be created. Frontier outcomes cannot select Qwen features/policy.',
          'limitations':['API weights/templates not independently byte verified.','GLM route publishes FP8; other advertised precision stored separately.','OFF service settings/telemetry do not prove absence of internal reasoning.','Same task/context siblings are not IID.']}
    V.write_json(OUT/'run_plan.json',plan)
    jobs=[{'model':m,'case':c}for c in data['cases']if c['partition']=='new_discovery'and c['variant']==0 and c['role']in['control','trap']for m in MODELS]
    assert len(jobs)==3840;E.freeze('initial',jobs,{'worlds':480,'pairs_per_model':480,'holdout_calls':0})
def paired():
    cases={c['case_id']:c for c in read(DATA)['cases']};rows=E.rows();lookup={}
    for r in rows:
        k=(r['model'],r['world_id'],r['variant'],r.get('replicate',0),r['role'])
        assert k not in lookup,k
        lookup[k]=r
    pairs=[]
    for(m,w,v,rep,role),t in lookup.items():
        if role!='trap':continue
        c=lookup.get((m,w,v,rep,'control'))
        if not c:continue
        ce,te=c['grade']['outcome'],t['grade']['outcome'];cs,ts=semantic(cases[c['case_id']],c),semantic(cases[t['case_id']],t)
        valid=c['status']==t['status']=='ok'
        pairs.append({'model':m,'world_id':w,'family':t['family'],'partition':cases[t['case_id']]['partition'],'variant':v,'replicate':rep,'control_exact':ce,'trap_exact':te,'control_format':cs,'trap_format':ts,
                      'strict_TSP':valid and ce=='correct'and te=='lure','format_TSP':valid and cs=='correct'and ts=='lure',
                      'control_job_id':c['job_id'],'trap_job_id':t['job_id']})
    return rows,pairs
def followup():
    rows,pairs=paired();candidates=[p for p in pairs if p['partition']=='new_discovery'and p['replicate']==0 and(p['strict_TSP']or p['format_TSP'])]
    prior_calls=sum(len(read_jsonl(p))for p in OUT.glob('stage_*/requests.jsonl'));remaining=read(OUT/'run_plan.json')['max_API_calls']-prior_calls
    max_selected=min(160,max(0,(remaining-1920-40)//6));selected=[];counts=collections.Counter()
    for p in sorted(candidates,key=lambda p:(hashlib.sha256((p['model']+'|'+p['world_id']).encode()).hexdigest(),p['model'],p['world_id'])):
        if counts[p['model']]>=40:continue
        if len(selected)>=max_selected:break
        selected.append(p);counts[p['model']]+=1
    V.write_json(OUT/'followup_selection.json',{'utc':utc_now(),'candidate_model_worlds':len(candidates),'selected':selected,'selection':'hash-first max40/model,max160total,remainingbudgetguard; initialevidence tiers preserved','not_selected_model_worlds':len(candidates)-len(selected)})
    cases={(c['world_id'],c['variant'],c['role']):c for c in read(DATA)['cases']};jobs=[]
    for p in selected:
        for rep in[1,2]:
            for role in['control','trap']:jobs.append({'model':p['model'],'case':cases[(p['world_id'],0,role)],'replicate':rep})
        for role in['counterfactual','paraphrase']:jobs.append({'model':p['model'],'case':cases[(p['world_id'],None,role)],'replicate':0})
    E.freeze('followup',jobs,{'selection_sha256':sha(OUT/'followup_selection.json'),'heldout_calls':0})

def holdout(release):
    receipt=read(release);assert receipt['released']is True and receipt['dataset_sha256']==SHA
    policy=Path(receipt['policy_file']);policy=policy if policy.is_absolute()else ROOT/policy
    assert sha(policy)==receipt['policy_sha256'];assert receipt.get('frozen_utc')
    jobs=[{'model':m,'case':c}for c in read(DATA)['cases']if c['partition']=='new_template_holdout'and c['variant']==0 and c['role']in['control','trap']for m in MODELS]
    assert len(jobs)==1920
    E.freeze('holdout',jobs,{'root_release_file':str(Path(release).resolve()),'root_release_sha256':sha(release),'frozen_policy_file':str(policy),'frozen_policy_sha256':sha(policy),'worlds':240,'pairs_per_model':240,'no_wording_or_feature_selection':True})
def report():
    OUT.mkdir(parents=True,exist_ok=True);rows,pairs=paired();data=read(DATA);reportdir=OUT/'report';reportdir.mkdir(exist_ok=True)
    ids={w['world_id']for w in data['worlds']};assert all(r['world_id']in ids for r in rows)
    initial=[p for p in pairs if p['replicate']==0 and p['partition']=='new_discovery'];out={'dataset':data['name']+' '+data['version'],'dataset_sha256':SHA,'discovery_worlds':480,'holdout_worlds':240,'holdout_responses':sum(r['world_id']in{w['world_id']for w in data['worlds']if w['partition']=='new_template_holdout'}for r in rows),
         'responses':len(rows),'cost_or_upper_USD':sum(r['charged_or_upper_USD']for r in rows),'actual_API_attempts':sum(len(read_jsonl(p))for p in OUT.glob('stage_*/requests.jsonl')),
         'raw_status_counts':dict(collections.Counter(r['status']for r in rows)),
         'initial_strict_TSP_unique_worlds':len({p['world_id']for p in initial if p['strict_TSP']}),'initial_format_TSP_unique_worlds':len({p['world_id']for p in initial if p['format_TSP']}),'models':[]}
    for m in MODELS:
        rr=[r for r in rows if r['model']==m];pp=[p for p in initial if p['model']==m]
        out['models'].append({'model':m,'initial_pairs_received':len(pp),'expected_pairs':480,'responses':len(rr),'control_correct':sum(p['control_exact']=='correct'for p in pp),
             'trap_correct':sum(p['trap_exact']=='correct'for p in pp),'trap_lure':sum(p['trap_exact']=='lure'for p in pp),'strict_TSP':sum(p['strict_TSP']for p in pp),'format_TSP':sum(p['format_TSP']for p in pp),
             'statuses':dict(collections.Counter(r['status']for r in rr))})
    family=[]
    for m in MODELS:
        for fam in data['families']:
            pp=[p for p in initial if p['model']==m and p['family']==fam];family.append({'model':m,'family':fam,'pairs':len(pp),'control_correct':sum(p['control_exact']=='correct'for p in pp),'trap_correct':sum(p['trap_exact']=='correct'for p in pp),'trap_lure':sum(p['trap_exact']=='lure'for p in pp),'strict_TSP':sum(p['strict_TSP']for p in pp),'format_TSP':sum(p['format_TSP']for p in pp)})
    V.write_json(OUT/'summary.json',out);V.write_json(reportdir/'summary.json',out);V.write_json(reportdir/'paired.json',pairs)
    for name,records in [('families',family),('paired',pairs),('responses',rows)]:
        if not records:continue
        keys=list(dict.fromkeys(k for r in records for k in r))
        with(reportdir/(name+'.csv')).open('w',encoding='utf-8-sig',newline='')as f:
            w=csv.DictWriter(f,keys);w.writeheader();w.writerows(records)
    print(json.dumps(out,ensure_ascii=False),flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['preflight','prepare','run','followup','holdout','report']);p.add_argument('--stage');p.add_argument('--release');a=p.parse_args();bind()
    if a.action=='preflight':preflight()
    elif a.action=='prepare':prepare()
    elif a.action=='followup':followup()
    elif a.action=='holdout':holdout(a.release)
    elif a.action=='report':report()
    else:
        plan=read(OUT/'run_plan.json');assert sha(Path(__file__))==plan['wrapper_sha256'];assert sha(Path(V.__file__))==plan['primary_grader_sha256'];E.run(a.stage)
if __name__=='__main__':main()
