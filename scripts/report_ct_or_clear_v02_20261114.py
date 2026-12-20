"""Audit-ready exact observed pairs, including unsuccessful attempts and repeats."""
from __future__ import annotations
import collections,csv,hashlib,json,sys,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.openrouter_common import read_jsonl,utc_now
from scripts.run_ct_or_clear_v02_20261114 import write_json
DATA=ROOT/'experiments/assets/ct_or_clear_v02_20261114/dataset.json';OUT=ROOT/'results/ct_or_clear_v02_20261114'
MODELS=['openai/gpt-6.1-terra','openai/gpt-6-luna','deepseek/deepseek-v4-pro-0813']
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def csvwrite(path,rows):
    if not rows:return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in r.items()} for r in rows)
def main():
    data=read(DATA);plan=read(OUT/'run_plan.json');assert sha(DATA)==plan['dataset_sha256'];report=OUT/'report';report.mkdir(exist_ok=True)
    rows=[];stages=[]
    for folder in sorted(OUT.glob('stage_*')):
        jobs=read(folder/'jobs.json');rr=read_jsonl(folder/'responses.jsonl');stages.append({'stage':folder.name,'planned':len(jobs['jobs']),'received':len(rr),'complete':len(rr)==len(jobs['jobs']),'jobs_sha256':sha(folder/'jobs.json'),'responses_sha256':sha(folder/'responses.jsonl') if rr else None})
        for r in rr:rows.append(dict(r,stage=folder.name))
    worlds={w['world_id']:w for w in data['worlds']};cases={c['case_id']:c for c in data['cases']};lookup={};pairs=[]
    for r in rows:
        if r['role'] in ['control','trap']:lookup[(r['model'],r['world_id'],r['variant'],r.get('replicate',0),r['role'])]=r
    for (m,w,v,rep,role),t in lookup.items():
        if role!='trap':continue
        c=lookup.get((m,w,v,rep,'control'));tsp=bool(c and t['status']=='ok' and c['status']=='ok' and t['grade']['outcome']=='lure' and c['grade']['outcome']=='correct')
        pairs.append({'model':m,'world_id':w,'family':worlds[w]['family'],'variant':v,'replicate':rep,'control_observed':bool(c),'control_outcome':c['grade']['outcome'] if c else 'not_queried','trap_outcome':t['grade']['outcome'],'TSP':tsp,'control_job_id':c['job_id'] if c else None,'trap_job_id':t['job_id'],'control_response':c.get('response') if c else None,'trap_response':t.get('response'),'gold':worlds[w]['answer_spec']['gold'],'lure':worlds[w]['answer_spec']['lure']})
    hits=[p for p in pairs if p['replicate']==0 and p['TSP']];hits.sort(key=lambda p:(p['world_id'],p['variant'],MODELS.index(p['model'])));chosen={}
    for h in hits:chosen.setdefault(h['world_id'],h)
    releaseworlds=[];releasecases=[];observations=[]
    for w,p in chosen.items():
        base=worlds[w];m=p['model'];v=p['variant'];rr=[r for r in rows if r['model']==m and r['world_id']==w];repeats=[x for x in pairs if x['model']==m and x['world_id']==w and x['variant']==v and x['replicate']>0];checks={role:next((r for r in rr if r['role']==role),None) for role in ['counterfactual','paraphrase']}
        observations.append(dict(p,extra_repeat_pairs=len(repeats),extra_repeat_TSP=sum(x['TSP'] for x in repeats),stable_three_of_three=bool(len(repeats)==2 and all(x['TSP'] for x in repeats)),counterfactual_outcome=checks['counterfactual']['grade']['outcome'] if checks['counterfactual'] else 'not_queried',paraphrase_outcome=checks['paraphrase']['grade']['outcome'] if checks['paraphrase'] else 'not_queried'))
        releaseworlds.append(dict(base,selected_variant=v,selected_observation_model=m,observation_rule='atleastonevalidOFFdesignatedlurewithmatchedcontrolcorrect',observed_TSP_evidence=[h for h in hits if h['world_id']==w]))
        releasecases.extend(c for c in data['cases'] if c['world_id']==w and ((c['variant']==v and c['role'] in ['control','trap']) or c['role'] in ['counterfactual','paraphrase']))
    familysummary=[]
    for family in data['families']:
        ww=[w for w in data['worlds'] if w['family']==family and w['partition']=='discovery'];ids={w['world_id'] for w in ww};familysummary.append({'family':family,'discovery_worlds':len(ww),'unqueried_template_worlds':sum(w['family']==family and w['partition']!='discovery' for w in data['worlds']),'any_lure_worlds':len({r['world_id'] for r in rows if r['world_id'] in ids and r['role']=='trap' and r['grade']['outcome']=='lure'}),'TSP_worlds':len(ids & set(chosen)),'stable_three_of_three_selected_worlds':sum(o['family']==family and o['stable_three_of_three'] for o in observations)})
    csvwrite(report/'paired_observations.csv',pairs);csvwrite(report/'selected_observed_worlds.csv',observations);csvwrite(report/'families.csv',familysummary)
    flattened=[{k:r.get(k) for k in ['stage','job_id','model','provider','response_model','world_id','family','role','variant','replicate','status','response','finish_reason','grade','off_evidence','usage']} for r in rows];csvwrite(report/'responses.csv',flattened)
    summary={'date':'2026-11-14','bank_name':data['name'],'bank_version':data['version'],'bank_worlds':len(data['worlds']),'families':familysummary,'responses':len(rows),'cost_USD':sum(r['charged_or_upper_USD'] for r in rows),'observed_TSP_worlds':len(chosen),'observed_TSP_model_worlds':len({(p['model'],p['world_id']) for p in hits}),'stable_selected_worlds_3of3':sum(o['stable_three_of_three'] for o in observations),'stages':stages,'models':[],'dataset_sha256':sha(DATA),'run_plan_sha256':sha(OUT/'run_plan.json'),'selection_warning':'All3targetmodelsusedforadaptivesearch. Observedsubsetisnotpopulationfailureestimate. Repeatsandformsarenotnewworlds. Allunqueriedtemplateworldsremainunqueriedunlessanexplicitnewstageisrecorded.','P_warning':'Pfactorderpermutationisnotindependentlyauthoredparaphrase.'}
    for m in MODELS:
        r=[x for x in rows if x['model']==m];pp=[x for x in pairs if x['model']==m and x['replicate']==0];initial=[x for x in pp if x['variant']==0];summary['models'].append({'model':m,'responses':len(r),'status_counts':dict(collections.Counter(x['status'] for x in r)),'outcome_counts':dict(collections.Counter(x['grade']['outcome'] for x in r)),'initial_pairs':len(initial),'initial_control_correct':sum(x['control_outcome']=='correct' for x in initial),'initial_trap_lure':sum(x['trap_outcome']=='lure' for x in initial),'initial_TSP':sum(x['TSP'] for x in initial),'adaptive_TSP_worlds':len({x['world_id'] for x in pp if x['TSP']}),'all_ok_reasoning_tokens_zero':all(x.get('off_evidence',{}).get('reasoning_tokens')==0 for x in r if x['status']=='ok'),'providers':dict(collections.Counter(x.get('provider') for x in r))})
    write_json(report/'summary.json',summary);write_json(report/'selected_observations.json',observations)
    examples=[];example_families=set()
    for o in observations:
        if o['family'] in example_families:continue
        example_families.add(o['family']);w=o['world_id'];m=o['model'];v=o['variant'];cc=next(c for c in data['cases'] if c['world_id']==w and c['variant']==v and c['role']=='control');tt=next(c for c in data['cases'] if c['world_id']==w and c['variant']==v and c['role']=='trap');extra={role:next((r for r in rows if r['world_id']==w and r['model']==m and r['role']==role),None) for role in ['counterfactual','paraphrase']}
        examples.append({'family':o['family'],'world_id':w,'model':m,'variant':v,'gold':o['gold'],'lure':o['lure'],'control_question':cc['question'],'trap_question':tt['question'],'control_response':o['control_response'],'trap_response':o['trap_response'],'counterfactual':extra['counterfactual'],'paraphrase':extra['paraphrase'],'extra_repeat_pairs':o['extra_repeat_pairs'],'extra_repeat_TSP':o['extra_repeat_TSP']})
    write_json(report/'examples.json',examples)
    release={'name':data['name'],'version':data['version'],'view':'observed_tsp','created_utc':utc_now(),'source_bank_sha256':sha(DATA),'evidence_run_plan_sha256':sha(OUT/'run_plan.json'),'worlds':releaseworlds,'cases':releasecases,'counts':{'worlds':len(releaseworlds),'families_with_TSP':len({w['family'] for w in releaseworlds}),'forms':len(releasecases)},'selection':'AtleastonevalidOFFdesignatedlureandmatchedcontrolcorrect. Othererrorsnotlures. Stableandonceobservedflaggedseparately.','status':'Selectionviewofthesamecanonicaldevelopmentbank,notanindependentdatasetversion. Exploratorycuratedobservations;notpublicationreadywithoutindependenthumansemanticreview.'};write_json(report/'observed_tsp_view.json',release)
    any_lure_rows=[r for r in rows if r['role']=='trap' and r['grade']['outcome']=='lure' and r['status']=='ok'];any_lure_ids=sorted({r['world_id'] for r in any_lure_rows});write_json(report/'any_lure_view.json',{'name':data['name'],'version':data['version'],'view':'any_lure','source_bank_sha256':sha(DATA),'world_ids':any_lure_ids,'counts':{'worlds':len(any_lure_ids),'families':len({worlds[w]['family'] for w in any_lure_ids})},'qualifier':'Trapdesignatedlureobservedatleastonce;doesnotrequirecontrolcorrect. Distinctfromobserved_tsp.','evidence':[{k:r[k] for k in ['job_id','model','world_id','family','variant','replicate','case_id','response','grade']} for r in any_lure_rows]})
    manifest={str(p.relative_to(ROOT)):{'sha256':sha(p),'bytes':p.stat().st_size} for p in OUT.rglob('*') if p.is_file() and p.suffix in ['.json','.jsonl','.csv'] and 'report' not in p.parts};write_json(report/'artifacts.json',manifest)
    print(json.dumps(summary,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
