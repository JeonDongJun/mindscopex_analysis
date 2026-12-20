"""Protocol 2: balanced Clear bank, uniform1024budget, pre-frozen FINAL parser."""
from __future__ import annotations
import argparse,collections,hashlib,json,os,re,sys,time,uuid
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import ct_or_clear_v02_engine_20261114 as engine
from scripts.openrouter_common import read_jsonl,utc_now
DATA=ROOT/'experiments/assets/ct_or_clear_v02_20261114/dataset.json';OUT=ROOT/'results/ct_or_clear_v02_20261114'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp');temp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    for attempt in range(15):
        try:os.replace(temp,path);return
        except PermissionError:
            if attempt==14:raise
            time.sleep(.1)
def strip_md(s):return s.strip().strip('`* _').strip()
def extract_final(text,kind):
    # Pre-frozen grammar: last explicit FINAL field, otherwise standalone entire
    # response, otherwise a standalone last line. Never scan arbitrary numbers.
    fields=list(re.finditer(r'(?im)^\s*(?:\*\*)?FINAL(?:\s+ANSWER)?\s*(?:\*\*)?\s*:\s*',text))
    if fields:
        tail=strip_md(text[fields[-1].end():].strip());return tail,'explicit_FINAL'
    alltext=strip_md(text)
    if engine.normalized(alltext,kind) is not None and (kind!='entity' or len(alltext.split())<=3):return alltext,'entire_response'
    lines=[strip_md(x) for x in text.splitlines() if x.strip()]
    if lines:
        last=lines[-1]
        if engine.normalized(last,kind) is not None and (kind!='entity' or len(last.split())<=3):return last,'standalone_last_line'
    return '', 'unresolved'
def grade(spec,text,finish):
    if finish=='length':return {'outcome':'truncated','normalized':None,'final_extraction':'not_attempted_truncated'}
    final,rule=extract_final(text,spec['kind'])
    if not final:return {'outcome':'manual_review','normalized':None,'final_extraction':rule}
    g=engine.grade_original(spec,final,finish);return dict(g,final_extraction=rule,extracted_final=final)
def bind():
    engine.DATA=DATA;engine.OUT=OUT;engine.write_json=write_json
    if not hasattr(engine,'grade_original'):engine.grade_original=engine.grade
    engine.grade=grade;engine.summarize=summarize
def prepare():
    assert not (OUT/'run_plan.json').exists();source=ROOT/'results/ct_or_clear_20261114';pre=read_jsonl(source/'preflight.jsonl');assert len(pre)==3 and all(r['status']=='PASS' for r in pre)
    data=read(DATA);n=sum(w['partition']=='discovery' for w in data['worlds']);old=read(source/'run_plan.json');prior=read(source/'summary.json');plan=dict(old)
    recheck=read(ROOT/'results/ct_or_clear_v01_protocol2_20261114/summary.json')
    prior=dict(prior,completed_requests=prior['completed_requests']+recheck['completed_requests']+len(pre),charged_or_upper_USD=prior['charged_or_upper_USD']+recheck['charged_or_upper_USD']+sum(float(r.get('response',{}).get('usage',{}).get('cost') or 0) for r in pre))
    plan.update(name='CT-OR Clear v0.2.0-dev OFF frontier pilot',dataset_sha256=sha(DATA),runner_sha256=sha(Path(engine.__file__)),protocol2_runner_sha256=sha(Path(__file__)),preflight_sha256=sha(source/'preflight.jsonl'),system='Answer using the supplied records and rules. End with FINAL: followed only by the requested number, name, or comma-separated labels. Keep the answer concise.',request={'reasoning':{'enabled':False,'effort':'none'},'max_tokens':1024,'provider':{'require_parameters':True,'allow_fallbacks':False}},budget_USD_cap=10.-prior['charged_or_upper_USD'],max_API_calls=2500-prior['completed_requests'],discovery_worlds=n,worlds=len(data['worlds']),unqueried_worlds=len(data['worlds'])-n,prior_protocol_requests=prior['completed_requests'],prior_protocol_cost=prior['charged_or_upper_USD'],grading='Pre-frozen explicit FINAL field / entire standalone answer / standalone last line, markdown stripped; no arbitrary numeric scanning; exact Fraction/entity/set comparison. Truncated never scored as correct/lure.',selection='InitialmatchedC/T. Adaptivev1,v2trap-only forworldswithnoTSP; exactmatchedcontrolfreshlytestedonlywhenadesignatedlureobserved. Allattemptsretained.',holdout=data.get('holdout_warning','Unqueried_template worlds never sent to any API in this run; review generator for independence.'))
    write_json(OUT/'run_plan.json',plan);jobs=[{'model':m,'case':c} for c in data['cases'] if c['partition']=='discovery' and c['variant']==0 and c['role'] in ['control','trap'] for m in engine.MODELS];engine.freeze('initial',jobs,{'all_discovery_worlds':n})
def adaptive(variant):
    seenworld={w for m,w,v in engine.tsp_hits()};jobs=[{'model':m,'case':c} for c in read(DATA)['cases'] if c['partition']=='discovery' and c['variant']==variant and c['role']=='trap' and c['world_id'] not in seenworld for m in engine.MODELS];engine.freeze('revision'+str(variant),jobs,{'only_traps_now':True,'freshmatchedCqueuedafterdesignatedlure':True,'excluded_already_TSP_worlds':sorted(seenworld),'prior_response_artifacts':{str(p.relative_to(OUT)):sha(p) for p in OUT.glob('stage_*/responses.jsonl')}})
def match(variant):
    rr=engine.rows();have={(r['model'],r['world_id'],r['variant']) for r in rr if r['role']=='control'};cases={(c['world_id'],c['variant']):c for c in read(DATA)['cases'] if c['role']=='control'};jobs=[]
    for r in rr:
        key=(r['model'],r['world_id'],r['variant'])
        if r['role']=='trap' and r['variant']==variant and r['grade']['outcome']=='lure' and key not in have:jobs.append({'model':r['model'],'case':cases[(r['world_id'],variant)]});have.add(key)
    engine.freeze('matched'+str(variant),jobs,{'matched_controls_for_designated_lures':True})
def summarize():
    rr=engine.rows();hits=engine.tsp_hits();data=read(DATA);out={'dataset':data.get('name','CT-OR Clear')+' '+data.get('version','0.2-dev'),'worlds':len(data['worlds']),'discovery_worlds':sum(w['partition']=='discovery' for w in data['worlds']),'unqueried_worlds':sum(w['partition']!='discovery' for w in data['worlds']),'completed_requests':len(rr),'charged_or_upper_USD':sum(r['charged_or_upper_USD'] for r in rr),'observed_TSP_worlds':len({w for m,w,v in hits}),'TSP_model_worlds':len({(m,w) for m,w,v in hits}),'observed_worlds_by_family':dict(collections.Counter(next(r['family'] for r in rr if r['world_id']==w) for w in {w for m,w,v in hits})),'models':[],'warning':'Adaptivechallengecuration, notpopulationfailurerate. All3modelssearchtargets. No guaranteeall12typesyieldTSP.'}
    for m in engine.MODELS:
        r=[x for x in rr if x['model']==m];out['models'].append({'model':m,'requests':len(r),'statuses':dict(collections.Counter(x['status'] for x in r)),'outcomes':dict(collections.Counter(x['grade']['outcome'] for x in r)),'lure_worlds':len({x['world_id'] for x in r if x['role']=='trap' and x['grade']['outcome']=='lure'}),'TSP_worlds':len({w for mm,w,v in hits if mm==m}),'all_reported_zero':all(x.get('off_evidence',{}).get('reasoning_tokens')==0 for x in r if x['status']=='ok')})
    write_json(OUT/'summary.json',out);print(json.dumps(out,ensure_ascii=False),flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run','adaptive','match','checks','confirm','summarize']);p.add_argument('--stage');p.add_argument('--variant',type=int);a=p.parse_args();bind()
    if a.action=='prepare':prepare()
    elif a.action=='run':
        assert sha(Path(__file__))==read(OUT/'run_plan.json')['protocol2_runner_sha256'];engine.run(a.stage)
    elif a.action=='adaptive':adaptive(a.variant)
    elif a.action=='match':match(a.variant)
    elif a.action=='checks':engine.checks()
    elif a.action=='confirm':engine.confirm()
    else:summarize()
if __name__=='__main__':main()
