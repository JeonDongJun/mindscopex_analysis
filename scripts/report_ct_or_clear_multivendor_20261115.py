"""Audit fixed-world multi-vendor runs; separate primary/transfer/semantic evidence."""
from __future__ import annotations
import collections,csv,hashlib,itertools,json,sys,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import run_ct_or_clear_multivendor_20261115 as R
from scripts import ct_or_clear_multivendor_semantic_20261115 as S
from scripts.openrouter_common import read_jsonl,utc_now
OUT=R.OUT;DATA=R.DATA
OLD=ROOT/'results/ct_or_clear_v02_20261114'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,v):R.V.write_json(p,v)
def csvwrite(p,rows):
    if not rows:return
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with Path(p).open('w',encoding='utf-8-sig',newline='')as f:
        w=csv.DictWriter(f,keys);w.writeheader();w.writerows({k:json.dumps(v,ensure_ascii=False)if isinstance(v,(dict,list))else v for k,v in row.items()}for row in rows)
def valid(r):
    e=r.get('off_evidence')or{}
    return r.get('status')=='ok' and e.get('reasoning_tokens')==0 and not e.get('trace_fields')and not e.get('visible_thinking_tags')
def main():
    R.bind();data=read(DATA);worlds={w['world_id']:w for w in data['worlds']};cases={c['case_id']:c for c in data['cases']};plan=read(OUT/'run_plan.json')
    assert sha(DATA)==plan['dataset_sha256'];report=OUT/'report';report.mkdir(exist_ok=True);rows=[];stages=[]
    for folder in sorted(OUT.glob('stage_*')):
        if not(folder/'jobs.json').exists():continue
        jobs=read(folder/'jobs.json');rr=read_jsonl(folder/'responses.jsonl');assert len({r['job_id']for r in rr})==len(rr)
        assert jobs['run_plan_sha256']==sha(OUT/'run_plan.json')
        stages.append({'stage':folder.name,'expected':len(jobs['jobs']),'received':len(rr),'complete':len(rr)==len(jobs['jobs']),'jobs_sha256':sha(folder/'jobs.json'),'responses_sha256':sha(folder/'responses.jsonl')if rr else None})
        for r in rr:
            assert r['world_id']in worlds and worlds[r['world_id']]['partition']=='discovery'
            assert r['case_id']in cases
            rows.append(dict(r,stage=folder.name))
    assert len({r['job_id']for r in rows})==len(rows)
    original_initial=read(OUT/'stage_initial/jobs.json')['jobs']
    intended={(j['model'],j['case']['case_id'])for j in original_initial}
    received={(r['model'],r['case_id'])for r in rows if r['stage'].startswith('stage_initial')}
    assert received<=intended
    for stage in stages:
        if stage['stage'].startswith('stage_initial'):
            delegated=read(OUT/stage['stage']/'jobs.json')['jobs']
            scope={(j['model'],j['case']['case_id'])for j in delegated}
            stage['coverage_with_continuations']=len(scope&received)
            stage['complete_via_scoped_continuation']=scope<=received
    oldrows=[dict(r,stage='historical_initial_20261114')for r in read_jsonl(OLD/'stage_initial/responses.jsonl')]
    allrows=oldrows+rows;audits=[]
    for r in allrows:
        a=S.semantic(cases[r['case_id']],r)
        audits.append(dict(r,exact_outcome=r['grade']['outcome'],semantic_outcome=a['semantic_outcome'],format_audit=a))
    lookup={};pairs=[]
    for r in audits:
        if r['role']in['control','trap']:lookup[(r['model'],r['world_id'],r['variant'],r.get('replicate',0),r['role'])]=r
    for(m,w,v,rep,role),t in lookup.items():
        if role!='trap':continue
        c=lookup.get((m,w,v,rep,'control'))
        strict=bool(c and valid(c)and valid(t)and c['exact_outcome']=='correct'and t['exact_outcome']=='lure')
        semantic=bool(c and valid(c)and valid(t)and c['semantic_outcome']=='correct'and t['semantic_outcome']=='lure')
        pairs.append({'model':m,'world_id':w,'family':worlds[w]['family'],'variant':v,'replicate':rep,'source_stage':t['stage'],
            'control_job_id':c['job_id']if c else None,'trap_job_id':t['job_id'],'control_status':c['status']if c else 'not_queried','trap_status':t['status'],
            'control_exact':c['exact_outcome']if c else 'not_queried','trap_exact':t['exact_outcome'],
            'control_semantic':c['semantic_outcome']if c else 'not_queried','trap_semantic':t['semantic_outcome'],
            'strict_TSP':strict,'semantic_TSP':semantic,'semantic_added_TSP':semantic and not strict,
            'gold':worlds[w]['answer_spec']['gold'],'lure':worlds[w]['answer_spec']['lure'],
            'control_response':c.get('response')if c else None,'trap_response':t.get('response')})
    initial=[p for p in pairs if p['replicate']==0 and p['variant']==0]
    newpairs=[p for p in pairs if p['model']in R.MODELS and p['replicate']==0]
    newmodels=R.MODELS;oldmodels=read(OLD/'run_plan.json')['models'];models=oldmodels+newmodels
    unstable={r['model']for r in rows if r['status']=='mode_violation'}
    eligible_new=[m for m in newmodels if m not in unstable]
    summary={'date':'2026-11-15','dataset':data['name']+' '+data['version'],'dataset_sha256':sha(DATA),'new_models':len(newmodels),'new_vendors':len({m.split('/')[0]for m in newmodels}),
        'new_responses':len(rows),'new_cost_USD':sum(r['charged_or_upper_USD']for r in rows),'cost_note':'Response-reported cost where present, otherwise conservative upper bound for missing usage.',
        'preflight_calls':plan['preflight_calls'],'preflight_cost_USD':plan['preflight_cost_USD'],
        'all_stages_complete':all(s['complete']or s.get('complete_via_scoped_continuation',False)for s in stages),
        'required_initial_coverage_complete':received==intended,'initial_attempted_inputs':len(received),'initial_expected_inputs':len(intended),'stages':stages,'models':[],
        'fixed_discovery_worlds':96,'unqueried_template_worlds':48,'unqueried_template_API_responses':0,
        'all_new_OFF_verified':all(valid(r)for r in rows),'new_cutoffs':sum(r.get('finish_reason')=='length'for r in rows),
        'new_empty_outputs_OFF_verified_only':sum(valid(r)and not r.get('response','').strip()for r in rows),
        'new_empty_visible_outputs_all_raw':sum(not r.get('response','').strip()for r in rows),
        'empty_output_scope_note':'Study-wide raw empty count includes filtered OFF-unverified responses; OFF-verified empty count excludes them. Per-model initial counts cover only initial96 C/T, including scoped continuations.',
        'new_status_counts':dict(collections.Counter(r['status']for r in rows)),
        'OFF_unstable_models_excluded_from_strict_OFF_primary':sorted(unstable),'strict_OFF_primary_new_models':eligible_new,
        'strict_OFF_primary_model_count':len(eligible_new),'strict_OFF_primary_response_guard_all_verified':all(valid(r)for r in rows if r['model']in eligible_new),
        'initial_new_TSP_worlds':len({p['world_id']for p in initial if p['model']in newmodels and p['strict_TSP']}),
        'all_fixed_panels_new_strict_TSP_worlds':len({p['world_id']for p in newpairs if p['strict_TSP']}),
        'all_fixed_panels_new_semantic_TSP_worlds':len({p['world_id']for p in newpairs if p['semantic_TSP']}),
        'comparison_note':'Historical three-model initial responses are from2026-11-14 with the same frozen v0 C/T/system/outputlimit/grader. They are not new same-day calls or previous adaptive6/2counts.',
        'semantic_note':'Format/rounding sensitivity audit is separate from frozen primary. Rules recorded while initial experiment ran, after formatting problems were noticed. No primary outputs/selection replaced.',
        'sampling_note':plan['sampling']}
    acceptable={'correct','lure','other_incorrect'}
    families=[]
    for m in models:
        pp=[p for p in initial if p['model']==m];rs=[r for r in audits if r['model']==m and r['stage']in['stage_initial','historical_initial_20261114']]
        initialraw=[r for r in audits if r['model']==m and (r['stage'].startswith('stage_initial')or r['stage']=='historical_initial_20261114')]
        mr={'model':m,'vendor':m.split('/')[0],'historical_reference':m in oldmodels,
            'OFF_stability':'unstable_excluded_from_primary'if m in unstable else'historical_verified'if m in oldmodels else'passed_observed_response_guard',
            'model_role':'OFF_unstable_diagnostic'if m in unstable else'legacy_OFF_reference'if m=='google/gemini-2.5-flash'else'openweight_27B_comparator'if m=='qwen/qwen3.8-27b'else'historical_reference'if m in oldmodels else'latest_verified_OFF_compatible_family_member',
            'initial_pairs_received':len(pp),'initial_pairs_expected':96,
            'initial_attempted_inputs':len(initialraw),'initial_OFF_verified_inputs':sum(valid(r)for r in initialraw),
            'initial_empty_visible_outputs':sum(not r.get('response','').strip()for r in initialraw),
            'initial_empty_visible_outputs_OFF_verified_only':sum(valid(r)and not r.get('response','').strip()for r in initialraw),
            'initial_content_filter_outputs':sum(r.get('finish_reason')=='content_filter'for r in initialraw),
            'initial_OFF_verified_pairs':sum(p['control_status']=='ok'and p['trap_status']=='ok'for p in pp)}
        for tier in ['exact','semantic']:
            ccol='control_'+tier;tcol='trap_'+tier;hit='strict_TSP'if tier=='exact'else'semantic_TSP'
            mr.update({tier+'_control_correct':sum(p[ccol]=='correct'for p in pp),tier+'_trap_correct':sum(p[tcol]=='correct'for p in pp),
                tier+'_trap_lure':sum(p[tcol]=='lure'for p in pp),tier+'_TSP':sum(p[hit]for p in pp),
                tier+'_usable_answer_pairs':sum(p[ccol]in acceptable and p[tcol]in acceptable for p in pp),
                tier+'_unresolved_control':sum(p[ccol]not in acceptable for p in pp),tier+'_unresolved_trap':sum(p[tcol]not in acceptable for p in pp)})
        mr['all_fixed_panels_strict_TSP']=len({p['world_id']for p in newpairs if p['model']==m and p['strict_TSP']})if m in newmodels else None
        mr['all_fixed_panels_semantic_TSP']=len({p['world_id']for p in newpairs if p['model']==m and p['semantic_TSP']})if m in newmodels else None
        summary['models'].append(mr)
        for family in data['families']:
            fs=[p for p in pp if p['family']==family]
            families.append({'model':m,'family':family,'pairs':len(fs),'control_correct':sum(p['control_exact']=='correct'for p in fs),
                'trap_correct':sum(p['trap_exact']=='correct'for p in fs),'trap_lure':sum(p['trap_exact']=='lure'for p in fs),
                'TSP':sum(p['strict_TSP']for p in fs),'semantic_TSP':sum(p['semantic_TSP']for p in fs)})
    overlaps=[]
    for wid in sorted(w['world_id']for w in data['worlds']if w['partition']=='discovery'):
        pp=[p for p in initial if p['world_id']==wid]
        strict=[p['model']for p in pp if p['strict_TSP']];sem=[p['model']for p in pp if p['semantic_TSP']]
        ns=[m for m in strict if m in newmodels];nm=[m for m in sem if m in newmodels]
        overlaps.append({'world_id':wid,'family':worlds[wid]['family'],'gold':worlds[wid]['answer_spec']['gold'],'lure':worlds[wid]['answer_spec']['lure'],
            'strict_models':strict,'strict_n_models':len(strict),'strict_n_vendors':len({m.split('/')[0]for m in strict}),
            'semantic_models':sem,'semantic_n_models':len(sem),'semantic_n_vendors':len({m.split('/')[0]for m in sem}),
            'new_strict_models':ns,'new_strict_n_models':len(ns),'new_strict_n_vendors':len({m.split('/')[0]for m in ns}),
            'new_semantic_models':nm,'new_semantic_n_models':len(nm),'new_semantic_n_vendors':len({m.split('/')[0]for m in nm})})
    summary['initial_shared_strict_worlds_atleast2vendors']=sum(o['strict_n_vendors']>=2 for o in overlaps)
    summary['initial_shared_semantic_worlds_atleast2vendors']=sum(o['semantic_n_vendors']>=2 for o in overlaps)
    summary['initial_shared_strict_worlds_atleast2models']=sum(o['strict_n_models']>=2 for o in overlaps)
    summary['initial_shared_new_strict_worlds_atleast2models']=sum(o['new_strict_n_models']>=2 for o in overlaps)
    summary['initial_shared_new_strict_worlds_atleast2vendors']=sum(o['new_strict_n_vendors']>=2 for o in overlaps)
    summary['initial_shared_new_semantic_worlds_atleast2vendors']=sum(o['new_semantic_n_vendors']>=2 for o in overlaps)
    summary['shared_strict_family_counts']=dict(collections.Counter(o['family']for o in overlaps if o['strict_n_vendors']>=2))
    summary['shared_new_strict_family_counts']=dict(collections.Counter(o['family']for o in overlaps if o['new_strict_n_vendors']>=2))
    sourceview=read(OLD/'report/observed_tsp_view.json');selected={w['world_id']:w['selected_variant']for w in sourceview['worlds']};transfer=[]
    for wid,v in selected.items():
        for m in newmodels:
            pp=next((p for p in newpairs if p['model']==m and p['world_id']==wid and p['variant']==v),None)
            transfer.append(dict(pp or {},expected_model=m,expected_world_id=wid,expected_variant=v,observed=pp is not None))
    observations=[]
    for p in newpairs:
        if not(p['strict_TSP']or p['semantic_TSP']):continue
        m,w,v=p['model'],p['world_id'],p['variant'];reps=[x for x in pairs if x['model']==m and x['world_id']==w and x['variant']==v and x['replicate']in[1,2]]
        checks={role:next((r for r in audits if r['model']==m and r['world_id']==w and r['role']==role),None)for role in['counterfactual','paraphrase']}
        observations.append(dict(p,control_question=cases[next(r['case_id']for r in rows if r['job_id']==p['control_job_id'])]['question'],
            trap_question=cases[next(r['case_id']for r in rows if r['job_id']==p['trap_job_id'])]['question'],
            extra_repeat_pairs=len(reps),extra_strict_TSP=sum(r['strict_TSP']for r in reps),extra_semantic_TSP=sum(r['semantic_TSP']for r in reps),
            strict_three_of_three=p['strict_TSP']and len(reps)==2 and all(r['strict_TSP']for r in reps),
            semantic_three_of_three=p['semantic_TSP']and len(reps)==2 and all(r['semantic_TSP']for r in reps),
            **{role+'_'+tier:checks[role][tier+'_outcome']if checks[role]else'not_queried'for role in checks for tier in['exact','semantic']}))
    summary['strict_three_of_three_model_worlds']=len({(o['model'],o['world_id'])for o in observations if o['strict_three_of_three']})
    summary['strict_three_of_three_and_CF_P_correct_model_worlds']=len({(o['model'],o['world_id'])for o in observations if o['strict_three_of_three']and o['counterfactual_semantic']=='correct'and o['paraphrase_semantic']=='correct'})
    summary['semantic_three_of_three_model_worlds']=len({(o['model'],o['world_id'])for o in observations if o['semantic_three_of_three']})
    summary['semantic_three_of_three_and_CF_P_correct_model_worlds']=len({(o['model'],o['world_id'])for o in observations if o['semantic_three_of_three']and o['counterfactual_semantic']=='correct'and o['paraphrase_semantic']=='correct'})
    summary['all_fixed_panels_strict_latest_OFF_compatible_worlds_excluding_legacy_Google']=len({p['world_id']for p in newpairs if p['strict_TSP']and p['model']in eligible_new and p['model']!='google/gemini-2.5-flash'})
    dump(report/'summary.json',summary);dump(report/'observations.json',observations);dump(report/'overlaps.json',overlaps)
    dump(report/'observed_tsp_new_models_view.json',{'dataset':data['name'],'version':data['version'],'view':'new_model_strict_TSP_observations','source_bank_sha256':sha(DATA),
        'unique_worlds':sorted({o['world_id']for o in observations if o['strict_TSP']}),'observations':[o for o in observations if o['strict_TSP']],
        'note':'Same original bank; not an independently named dataset version. Oracle-free behavioral observations. No semantic-only cases silently added.'})
    csvwrite(report/'models.csv',summary['models']);csvwrite(report/'families.csv',families);csvwrite(report/'paired.csv',pairs);csvwrite(report/'old8_transfer.csv',transfer)
    csvwrite(report/'responses.csv',[{k:r.get(k)for k in['stage','job_id','model','provider','response_model','world_id','family','role','variant','replicate','status','response','finish_reason','grade','off_evidence','usage','semantic_outcome','format_audit']}for r in audits])
    manifest={str(p.relative_to(ROOT)):{'bytes':p.stat().st_size,'sha256':sha(p)}for p in OUT.rglob('*')if p.is_file()and 'report'not in p.parts and p.suffix in['.json','.jsonl']}
    dump(report/'artifacts.json',manifest)
    print(json.dumps({k:v for k,v in summary.items()if k not in['stages','models']},ensure_ascii=False))
if __name__=='__main__':main()
