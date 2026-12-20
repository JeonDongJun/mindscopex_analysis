"""Documented OFF-provider fallback and separate chronological-control rescue."""
from __future__ import annotations
import argparse,collections,concurrent.futures,copy,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import run_ct_or_clear_adaptive_20261115 as R

RESCUE=R.ROOT/'experiments/assets/ct_or_clear_adaptive_20261115/control_rescue_candidates.json'
STABLE=['x-ai/grok-4.3','mistralai/mistral-medium-3-5','anthropic/claude-haiku-5.5']

def amendment(name,details):
    p=R.OUT/(name+'_amendment.json')
    if not p.exists():R.write_json(p,dict(utc=R.utc_now(),runner_sha256=R.sha(Path(__file__)),base_plan_sha256=R.sha(R.OUT/'run_plan.json'),authority='Root authorizes after GLM actual OFF violation; shared cap; no SAE.',**details))
    assert R.read(p)['runner_sha256']==R.sha(Path(__file__))
    return p

def fallback():
    R.assert_frozen();rr=R.rows();hit={p['world_id'] for p in R.qualify() if p['strict_TSP']}
    need=set()
    for r in rr:
        if r['model']!='z-ai/glm-5.2' or r['revision']!=1:continue
        if r['role']=='trap' and r['status'] in ['blocked_or_budget_exhausted','mode_violation']:need.add(r['world_id'])
        if r['role']=='control' and r['status']=='blocked_or_budget_exhausted':need.add(r['world_id'])
    e={w['world_id']:w for w in R.read(R.ELIG)['worlds']}
    tested={(r['world_id'],r['model']) for r in rr if r['revision']==1 and r['role']=='trap' and r['status']=='ok'}
    chosen={}
    for w in sorted(need-hit):
        available=[m for m in STABLE[1:] if m in e[w]['eligible_models'] and (w,m) not in tested]
        if available:chosen[w]=available[0]
    p=amendment('stable_model_fallback',{'scope':'R1 worlds still without strict qualification with GLM not-sent/mode-violation trap slot or valid GLM lure whose fresh C blocked. Next eligible stable Mistral/Haiku not already validly queried on same R1 text. Do not replace valid GLM-correct responses.','selected':chosen,'route_excluded':'z-ai/glm-5.2 permanently excluded from new calls; prior explicit0 rows retained individually.','R2_R3_targets':'First2 original-Ccorrect stable models byGrok,Mistral,Haiku; no GLM.','candidate_edits':'R1 unchanged. New model search, not new wording revision.','budget':'All sends shared10000actualattempt/$10cap.'})
    chosen=R.read(p)['selected'];candidates=R.frozen_candidates();jobs=[{'model':m,'case':R.candidate_case(candidates[(w,1)])} for w,m in chosen.items()]
    R.run_stage('fallback_revision1',jobs,{'amendment_sha256':R.sha(p),'same_R1_text_new_stable_model':True})
    fresh=[r for r in R.rows() if r['stage']=='fallback_revision1' and r['status']=='ok' and r['grade']['outcome']=='lure']
    source=R.source_cases();jobs=[]
    for t in fresh:
        c=copy.deepcopy(source[(t['world_id'],'control')]);c.update(case_id=f'{t["world_id"]}__r1_fresh_control',revision=1,variant=1,partition='exposed_development')
        jobs.append({'model':t['model'],'case':c})
    R.run_stage('fallback_matched1',jobs,{'amendment_sha256':R.sha(p),'same_model_fresh_control_after_fallback_lure':True})
    original=R.OUT/'target_selection_original.json'
    if not original.exists():R.write_json(original,R.read(R.OUT/'target_selection.json'))
    targets={w['world_id']:[m for m in STABLE if m in w['eligible_models']][:2] for w in e.values() if w['status']=='adapt_eligible'}
    R.write_json(R.OUT/'target_selection.json',{'utc':R.utc_now(),'amendment_sha256':R.sha(p),'original_target_selection_sha256':R.sha(original),'targets':targets,'zero_stable_targets':[w for w,ms in targets.items() if not ms]})
    R.emit({'fallback_selected_worlds':len(chosen),'fresh_lures':len(fresh),'R2_R3_stable_target_counts':dict(collections.Counter(m for ms in targets.values() for m in ms)),'zero_stable_targets':sum(not ms for ms in targets.values())})

def rescue_rows():return [r for p in sorted((R.OUT/'control_rescue').glob('stage_*/responses.jsonl')) for r in R.read_jsonl(p)]
def rescue_stage(stage,jobs,notes):
    plan=R.assert_frozen();folder=R.OUT/'control_rescue'/('stage_'+stage);folder.mkdir(parents=True,exist_ok=True);frozen=folder/'jobs.json'
    if not frozen.exists():
        for j in jobs:j['job_id']=f'rescue_{stage}|{j["model"]}|{j["case"]["case_id"]}|{j.get("replicate",0)}'
        R.write_json(frozen,{'utc':R.utc_now(),'plan_sha256':R.sha(R.OUT/'run_plan.json'),'jobs':jobs,'notes':notes})
    jobs=R.read(frozen)['jobs'];seen={r['job_id'] for r in R.read_jsonl(folder/'responses.jsonl')};campaign=R.Campaign(plan)
    campaign.blocked.update(r['model'] for r in rescue_rows() if r['status'] in ['mode_unverified','mode_violation','provider_mismatch'] or r.get('http_status') in [400,401,402,403])
    def one(j):
        r=campaign.invoke(j,'rescue_'+stage,plan['routes'][j['model']]);r['control_edited']=True;r['paired_control_edited']=True;r['control_edited_scope']='The matched control of this cohort was reordered; source CF/P diagnostic prompts remain unchanged.';r['source_CF_P_prompt_unchanged']=j['case']['role'] in ['counterfactual','paraphrase'];r['cohort']='separate_chronological_control_rescue8';R.append_jsonl(folder/'responses.jsonl',r)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        for f in concurrent.futures.as_completed([pool.submit(one,j) for j in jobs if j['job_id'] not in seen]):f.result()
    R.emit({'rescue_stage':stage,'saved':len(R.read_jsonl(folder/'responses.jsonl')),'expected':len(jobs),'all_campaign_actual_attempts':campaign.count,'all_campaign_cost_or_upper':campaign.spent})

def rescue_pairs():
    rr=rescue_rows();controls={(r['model'],r['world_id'],r['revision'],r['replicate']):r for r in rr if r['role']=='control' and r['revision']>0};pairs=[]
    for t in rr:
        c=controls.get((t['model'],t['world_id'],t['revision'],t['replicate']))
        if t['role']!='trap' or c is None:continue
        pairs.append({'world_id':t['world_id'],'family':t['family'],'model':t['model'],'revision':t['revision'],'replicate':t['replicate'],'strict_TSP':c['status']==t['status']=='ok' and c['grade']['outcome']=='correct' and t['grade']['outcome']=='lure','control_job_id':c['job_id'],'trap_job_id':t['job_id']})
    return sorted(pairs,key=lambda p:(p['revision'],STABLE.index(p['model']),p['world_id']))

def rescue():
    R.assert_frozen();data=R.read(RESCUE)
    controls={c['world_id']:c for c in data['controls']};candidates={(c['world_id'],c['revision']):c for c in data['candidates']}
    p=amendment('chronological_control_rescue8',{'source_rescue_sha256':R.sha(RESCUE),'cohort':'8 previously no-original-Ccorrect worlds; separate from original694. Every record control_edited=true.','controls':'Same original world facts/query/gold, chronological sentence order. Fresh C first in3 stable OFF models, noGLM.','search':'Only models whose NEW chronology C was correct eligible. First2 byGrok,Mistral,Haiku. Up to3preaudited T wordings, fresh matched C after lure; stop world on strict TSP.','confirmation':'2 additional C/T pairs selected before outputs; original CF/P source comprehension diagnostic only.','budget':'Same global10000attempt/$10cap, ledger shared sequentially with main campaign.'})
    assert R.read(p)['source_rescue_sha256']==R.sha(RESCUE)
    jobs=[]
    for w,c0 in sorted(controls.items()):
        c=copy.deepcopy(c0);c.update(role='control',revision=0)
        for m in STABLE:jobs.append({'model':m,'case':c})
    rescue_stage('initial_controls',jobs,{'amendment_sha256':R.sha(p),'fresh_C_first':True})
    initial=[r for r in rescue_rows() if r['stage']=='rescue_initial_controls']
    targets={w:[m for m in STABLE if any(r['world_id']==w and r['model']==m and r['status']=='ok' and r['grade']['outcome']=='correct' for r in initial)][:2] for w in controls}
    R.write_json(R.OUT/'control_rescue/target_selection.json',{'utc':R.utc_now(),'targets':targets,'initial_control_correct_model_worlds':sum(r['status']=='ok' and r['grade']['outcome']=='correct' for r in initial)})
    for rev in [1,2,3]:
        hits={x['world_id'] for x in rescue_pairs() if x['strict_TSP']};jobs=[]
        for w,ms in targets.items():
            if w in hits:continue
            for m in ms:
                t=copy.deepcopy(candidates[(w,rev)]);t.update(role='trap',revision=rev)
                jobs.append({'model':m,'case':t})
        rescue_stage('revision'+str(rev),jobs,{'amendment_sha256':R.sha(p),'revision':rev})
        lures=[r for r in rescue_rows() if r['stage']=='rescue_revision'+str(rev) and r['status']=='ok' and r['grade']['outcome']=='lure'];jobs=[]
        for t in lures:
            c=copy.deepcopy(controls[t['world_id']]);c.update(case_id=f'{t["world_id"]}__rescue_r{rev}_fresh_control',role='control',revision=rev)
            jobs.append({'model':t['model'],'case':c})
        rescue_stage('matched'+str(rev),jobs,{'fresh_edited_C_after_lure':True,'amendment_sha256':R.sha(p)})
    selected={}
    for pair in rescue_pairs():
        if pair['strict_TSP']:selected.setdefault(pair['world_id'],pair)
    selection=R.OUT/'control_rescue/confirmation_selection.json'
    if not selection.exists():R.write_json(selection,{'utc':R.utc_now(),'chosen':selected})
    selected=R.read(selection)['chosen'];jobs=[];source=R.source_cases()
    for w,pair in selected.items():
        rev=pair['revision'];c=copy.deepcopy(controls[w]);c.update(case_id=f'{w}__rescue_r{rev}_fresh_control',role='control',revision=rev);t=copy.deepcopy(candidates[(w,rev)]);t.update(role='trap',revision=rev)
        for rep in [1,2]:
            for case in [c,t]:jobs.append({'model':pair['model'],'case':case,'replicate':rep})
        for role in ['counterfactual','paraphrase']:
            case=copy.deepcopy(source[(w,role)]);case['revision']=rev;jobs.append({'model':pair['model'],'case':case})
    rescue_stage('confirmation',jobs,{'selection_sha256':R.sha(selection),'original_CF_P_not_edited_syntax_validation':True})
    rr=rescue_rows();byid={r['job_id']:r for r in rr};pairs=rescue_pairs();observed=[]
    for w,s in selected.items():
        repeats=[next((x['strict_TSP'] for x in pairs if x['world_id']==w and x['model']==s['model'] and x['revision']==s['revision'] and x['replicate']==rep),None) for rep in [1,2]]
        observed.append(dict(s,control_edited=True,additional_repeat_TSP=repeats,strict_3_of_3=repeats==[True,True],control_question=controls[w]['question'],trap_question=candidates[(w,s['revision'])]['question'],answer_spec=controls[w]['answer_spec'],control_response=byid[s['control_job_id']]['response'],trap_response=byid[s['trap_job_id']]['response']))
    summary={'cohort':'separate_chronological_control_rescue8','source_rescue_sha256':R.sha(RESCUE),'worlds':8,'initial_C_outputs':len(initial),'initial_C_correct':sum(r['status']=='ok' and r['grade']['outcome']=='correct' for r in initial),'worlds_with_any_new_Ccorrect':sum(bool(ms) for ms in targets.values()),'new_strict_TSP_worlds':len(observed),'strict_3_of_3_worlds':sum(x['strict_3_of_3'] for x in observed),'statuses':dict(collections.Counter(r['status'] for r in rr)),'observed':observed,'unresolved_worlds':[w for w in controls if w not in selected],'all_records_control_edited':True,'warning':'Never merge this cohort into unchanged-original-control694 without provenance flag.'}
    R.write_json(R.OUT/'control_rescue/summary.json',summary);R.write_json(R.OUT/'control_rescue/paired_evidence.json',pairs);R.emit(summary)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['fallback','rescue']);a=p.parse_args()
    if a.action=='fallback':fallback()
    else:rescue()
