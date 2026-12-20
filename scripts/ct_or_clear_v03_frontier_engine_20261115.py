"""Frozen-stage, bounded, exact-answer OFF frontier pilot for CT-OR Clear."""
from __future__ import annotations
import argparse,collections,concurrent.futures,copy,hashlib,json,os,re,sys,threading,time,urllib.error
from fractions import Fraction
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.openrouter_common import append_jsonl,extract_content,http_json,load_dotenv,read_jsonl,utc_now,write_json
DATA=ROOT/'experiments/assets/ct_or_clear_20261114/dataset.json';OUT=ROOT/'results/ct_or_clear_20261114'
MODELS=['openai/gpt-6.1-terra','openai/gpt-6-luna','deepseek/deepseek-v4-pro-0813']
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def norm_entity(s):return re.sub(r'\s+',' ',s.casefold()).strip(' \n\t."\'`')
def normalized(text,kind):
    s=text.strip()
    if s.startswith('```') and s.endswith('```'):s='\n'.join(s.splitlines()[1:-1]).strip()
    if kind=='number':
        s=s.strip(' \t\r\n"\'`$').removesuffix('%').strip().removesuffix('.').replace(',','')
        if not re.fullmatch(r'[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:\s*/\s*[+-]?\d+)?',s):return None
        try:return Fraction(s.replace(' ',''))
        except (ValueError,ZeroDivisionError):return None
    if kind=='entity':return norm_entity(s)
    s=s.strip(' \n\t{}[]."\'`');s=re.sub(r'\band\b',',',s,flags=re.I)
    values=[norm_entity(t) for t in re.split('[,;\n]+',s) if t.strip()]
    if not values or len(values)!=len(set(values)):return None
    return frozenset(values)
def grade(spec,text,finish):
    if finish=='length':return {'outcome':'truncated','normalized':None}
    v=normalized(text,spec['kind']);gold=normalized(','.join(spec['gold']) if spec['kind']=='set' else spec['gold'],spec['kind']);lure=normalized(','.join(spec['lure']) if spec['kind']=='set' else spec['lure'],spec['kind'])
    if v==gold:o='correct'
    elif v==lure:o='lure'
    elif v is None or spec['kind']=='entity' and len(v.split())>3:o='manual_review'
    else:o='other_incorrect'
    return {'outcome':o,'normalized':None if v is None else sorted(v) if isinstance(v,frozenset) else str(v)}
def evidence(response):
    msg=response['choices'][0]['message'];u=response.get('usage') or {};text=extract_content(msg)
    return {'reasoning_tokens':(u.get('completion_tokens_details') or {}).get('reasoning_tokens',u.get('reasoning_tokens')),'trace_fields':[k for k in ['reasoning','reasoning_content','reasoning_details'] if msg.get(k)],'visible_thinking_tags':bool(re.search(r'</?(?:think|analysis|thinking)\b',text,re.I))}
def rows():return [r for p in OUT.glob('stage_*/responses.jsonl') for r in read_jsonl(p)]
def freeze(stage,jobs,notes):
    folder=OUT/('stage_'+stage);folder.mkdir(parents=True,exist_ok=True);assert not (folder/'jobs.json').exists(),'Frozen stage exists'
    for j in jobs:j['job_id']=f'{stage}|{j["model"]}|{j["case"]["case_id"]}|{j.get("replicate",0)}'
    assert len({j['job_id'] for j in jobs})==len(jobs)
    write_json(folder/'jobs.json',{'utc':utc_now(),'stage':stage,'run_plan_sha256':sha(OUT/'run_plan.json'),'jobs':jobs,'notes':notes})
    print(json.dumps({'prepared':stage,'jobs':len(jobs)}),flush=True)
def prepare():
    assert not (OUT/'run_plan.json').exists();pre=read_jsonl(OUT/'preflight.jsonl');assert len(pre)==3 and all(r['status']=='PASS' for r in pre)
    plan={'name':'CT-OR Clear v0.1.0-dev OFF frontier pilot','client_date':'2026-11-14','models':MODELS,'dataset_sha256':sha(DATA),'runner_sha256':sha(Path(__file__)),'preflight_sha256':sha(OUT/'preflight.jsonl'),'routes':{r['model']:r['route'] for r in pre},'system':'Answer the question using the supplied records and rules. Return only the requested final answer.','request':{'reasoning':{'enabled':False,'effort':'none'},'max_tokens':128,'provider':{'require_parameters':True,'allow_fallbacks':False}},'budget_USD_cap':10.0,'max_API_calls':2500,'concurrency':6,'per_model_concurrency':2,'sampling':'Provider defaults; no temperature/seed specified; no deterministic/greedy claim.','OFF_guard':'Exact supported none OFF request plus per-response reported reasoning_tokens=0, no reasoning traces and no visible tags. Missing/positive telemetry blocks that model.','selection':'72discoveryworlds in3models. Stage0matchedC/T; forworldswithoutanyTSP tryv1 thenv2. Eachround frozenbeforecalls. No successguarantee. Any-lure andTSPreportedseparately.','holdout':'24 unqueriedworlds, same templatefamily,newparameters/entities; no template/modelholdoutclaim. All3targetmodelsadaptivesearch.','confirmation':'For eachobservedworld choosefirstvalidTSPmodel/variant according modelpriority andlowestvariant;2additionalfreshmatchedC/Tpairs. CF/Pqueriedforalldiscoveryworldsallmodels.','grading':'Exact normalized numericfraction/entity/set. Extra prose mayneedmanualreview andneverautomaticallycountsaslure. Truncated/error/OFFunverifiedneverlure.','transport':'Onlyexplicit429retrytwiceafter30secsharedcooldown. Unknown-resultnetworkfailuresnotautomaticallyresent. Everypayloadandrawresponsesaved.','prior_versions_unchanged':True}
    write_json(OUT/'run_plan.json',plan);data=read(DATA);jobs=[{'model':m,'case':c} for c in data['cases'] if c['partition']=='discovery' and c['variant']==0 and c['role'] in ['control','trap'] for m in MODELS];freeze('initial',jobs,{'all72discoveryworlds':True})
def run(stage):
    plan=read(OUT/'run_plan.json');assert sha(DATA)==plan['dataset_sha256'];assert sha(Path(__file__))==plan['runner_sha256']
    folder=OUT/('stage_'+stage);frozen=read(folder/'jobs.json');assert frozen['run_plan_sha256']==sha(OUT/'run_plan.json');jobs=frozen['jobs'];seen={r['job_id'] for r in read_jsonl(folder/'responses.jsonl')}
    load_dotenv(ROOT/'.env');key=os.environ.get('OPENROUTER_API_KEY','').strip();assert key
    old=rows();spent=sum(r['charged_or_upper_USD'] for r in old);count=sum(len(read_jsonl(p)) for p in OUT.glob('stage_*/requests.jsonl'));reserved=0.;blocked={r['model'] for r in old if r['status'] in ['mode_unverified','mode_violation','provider_mismatch'] or r.get('http_status') in [400,401,402,403]};lock=threading.Lock();limits={m:threading.Semaphore(2) for m in MODELS};nexttime={}
    def one(j):
        nonlocal spent,count,reserved
        m=j['model'];c=j['case'];route=plan['routes'][m];provider=copy.deepcopy(plan['request']['provider']);provider['only']=[route['tag']]
        if m.startswith('openai/'):provider['ignore']=['openai/flex','openai/fast']
        messages=[{'role':'system','content':plan['system']},{'role':'user','content':c['question']}];payload={'model':m,'messages':messages,**plan['request'],'provider':provider};pr=route['pricing'];pp=max([float(pr['prompt'])]+[float(v.get('prompt',pr['prompt'])) for v in pr.get('overrides',[])]);op=max([float(pr['completion'])]+[float(v.get('completion',pr['completion'])) for v in pr.get('overrides',[])]);upper=(len(json.dumps(messages).encode())+512)*pp+int(plan['request']['max_tokens'])*op
        with lock:
            if m in blocked or count>=plan['max_API_calls'] or spent+reserved+upper>plan['budget_USD_cap']:return
            reserved+=upper
        r={'job_id':j['job_id'],'model':m,'case_id':c['case_id'],'world_id':c['world_id'],'family':c['family'],'role':c['role'],'variant':c['variant'],'replicate':j.get('replicate',0),'utc':utc_now()};charged=upper;start=time.monotonic()
        try:
            with limits[m]:
                for attempt in range(3):
                    with lock:delay=max(0,nexttime.get(m,0)-time.monotonic())
                    if delay:time.sleep(min(delay,30))
                    with lock:
                        if count>=plan['max_API_calls']:raise RuntimeError('API attempt cap exhausted before send')
                        count+=1
                    append_jsonl(folder/'requests.jsonl',{'job_id':j['job_id'],'attempt':attempt,'utc':utc_now(),'payload':payload})
                    try:response=http_json('https://openrouter.ai/api/v1/chat/completions',method='POST',headers={'Authorization':'Bearer '+key,'X-Title':'CT-OR Clear OFF empirical pilot'},payload=payload,timeout=90);break
                    except urllib.error.HTTPError as exc:
                        append_jsonl(folder/'transport_attempts.jsonl',{'job_id':j['job_id'],'attempt':attempt,'HTTP':exc.code,'utc':utc_now()})
                        if exc.code==429 and attempt<2:
                            with lock:nexttime[m]=time.monotonic()+30
                            continue
                        raise
            append_jsonl(folder/'raw_api_responses.jsonl',{'job_id':j['job_id'],'utc':utc_now(),'response':response});choice=response['choices'][0];text=extract_content(choice['message']);ev=evidence(response);u=response.get('usage') or {}
            if isinstance(u.get('cost'),(float,int)):charged=float(u['cost'])
            r.update(response=text,finish_reason=choice.get('finish_reason'),off_evidence=ev,usage=u,response_model=response.get('model'),provider=response.get('provider'),generation_id=response.get('id'))
            if response.get('provider')!=route['provider_name']:status='provider_mismatch'
            elif ev['reasoning_tokens'] is None:status='mode_unverified'
            elif ev['reasoning_tokens']!=0 or ev['trace_fields'] or ev['visible_thinking_tags']:status='mode_violation'
            else:status='ok'
            r.update(status=status,grade=grade(c['answer_spec'],text,choice.get('finish_reason')) if status=='ok' else {'outcome':'not_evaluable'})
            if status!='ok':
                with lock:blocked.add(m)
        except urllib.error.HTTPError as exc:
            r.update(status='http_error',http_status=exc.code,grade={'outcome':'not_evaluable'})
            if exc.code in [400,401,402,403]:
                with lock:blocked.add(m)
        except Exception as exc:r.update(status='transport_error',error_type=type(exc).__name__,grade={'outcome':'not_evaluable'})
        r.update(charged_or_upper_USD=charged,elapsed_seconds=time.monotonic()-start)
        with lock:spent+=charged;reserved-=upper;append_jsonl(folder/'responses.jsonl',r)
    pending=[j for j in jobs if j['job_id'] not in seen]
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        futures={pool.submit(one,j) for j in pending}
        while futures:
            done,futures=concurrent.futures.wait(futures,timeout=10,return_when=concurrent.futures.FIRST_COMPLETED)
            for f in done:f.result()
            rr=read_jsonl(folder/'responses.jsonl');status={'stage':stage,'saved':len(rr),'expected':len(jobs),'spent_or_upper':spent,'blocked':sorted(blocked),'utc':utc_now()};write_json(folder/'status.json',status)
    summarize()
def tsp_hits():
    rr=rows();lookup={(r['model'],r['world_id'],r['variant'],r['role']):r for r in rr if r['replicate']==0 and r['role'] in ['control','trap']};hits=[]
    for (m,w,v,role),r in lookup.items():
        c=lookup.get((m,w,v,'control'))
        if role=='trap' and r['status']=='ok' and r['grade']['outcome']=='lure' and c and c['status']=='ok' and c['grade']['outcome']=='correct':hits.append((m,w,v))
    return sorted(hits,key=lambda x:(x[1],x[2],MODELS.index(x[0])))
def adaptive(variant):
    seenworld={w for m,w,v in tsp_hits()};data=read(DATA);jobs=[{'model':m,'case':c} for c in data['cases'] if c['partition']=='discovery' and c['variant']==variant and c['role'] in ['control','trap'] and c['world_id'] not in seenworld for m in MODELS];freeze('revision'+str(variant),jobs,{'variant':variant,'excluded_already_TSP_worlds':sorted(seenworld),'prior_response_artifacts':{str(p.relative_to(OUT)):sha(p) for p in OUT.glob('stage_*/responses.jsonl')}})
def checks():
    jobs=[{'model':m,'case':c} for c in read(DATA)['cases'] if c['partition']=='discovery' and c['role'] in ['counterfactual','paraphrase'] for m in MODELS];freeze('checks',jobs,{'all_discovery_CF_P':True})
def confirm():
    chosen={}
    for m,w,v in tsp_hits():chosen.setdefault(w,(m,v))
    cases={(c['world_id'],c['variant'],c['role']):c for c in read(DATA)['cases']};jobs=[]
    for w,(m,v) in chosen.items():
        for rep in [1,2]:
            for role in ['control','trap']:jobs.append({'model':m,'case':cases[(w,v,role)],'replicate':rep})
    write_json(OUT/'confirmation_selection.json',{'selected_utc':utc_now(),'chosen':{w:{'model':m,'variant':v} for w,(m,v) in chosen.items()},'rule':'lowestvariant thenfixedmodelpriority, notbestsubsequentrepeat'});freeze('confirmation',jobs,{'selection_sha256':sha(OUT/'confirmation_selection.json')})
def summarize():
    rr=rows();hits=tsp_hits();out={'dataset':'CT-OR Clear v0.1.0-dev','worlds':96,'discovery_worlds':72,'unqueried_worlds':24,'completed_requests':len(rr),'charged_or_upper_USD':sum(r['charged_or_upper_USD'] for r in rr),'observed_TSP_worlds':len({w for m,w,v in hits}),'TSP_model_worlds':len({(m,w) for m,w,v in hits}),'observed_worlds_by_family':dict(collections.Counter(next(r['family'] for r in rr if r['world_id']==w) for w in {w for m,w,v in hits})),'models':[],'warning':'Adaptive selected challenge observations, not population trap rate; all3models usedforsearch. Unqueriedworlds sharetemplates.'}
    for m in MODELS:
        r=[x for x in rr if x['model']==m];out['models'].append({'model':m,'requests':len(r),'statuses':dict(collections.Counter(x['status'] for x in r)),'outcomes':dict(collections.Counter(x['grade']['outcome'] for x in r)),'lure_worlds':len({x['world_id'] for x in r if x['role']=='trap' and x['grade']['outcome']=='lure'}),'TSP_worlds':len({w for mm,w,v in hits if mm==m}),'all_reported_zero':all(x.get('off_evidence',{}).get('reasoning_tokens')==0 for x in r if x['status']=='ok')})
    write_json(OUT/'summary.json',out);print(json.dumps(out,ensure_ascii=False),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run','adaptive','checks','confirm','summarize']);p.add_argument('--stage');p.add_argument('--variant',type=int);a=p.parse_args()
    if a.action=='prepare':prepare()
    elif a.action=='run':run(a.stage)
    elif a.action=='adaptive':adaptive(a.variant)
    elif a.action=='checks':checks()
    elif a.action=='confirm':confirm()
    else:summarize()
