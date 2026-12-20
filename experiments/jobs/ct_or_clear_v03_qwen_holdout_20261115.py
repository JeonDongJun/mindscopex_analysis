"""Frozen-policy, all-world C/T/CF evaluation after an explicit root release."""
from pathlib import Path
import collections,gc,hashlib,json,sys,traceback
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT))
from worker import Native,read,sha,dump,append
def rows(p):return[json.loads(v)for v in p.read_text().splitlines()if v.strip()]if p.exists()else[]
def correct(r):return r['valid']and r['grade']['outcome']=='correct'
def main():
    import numpy as np,torch
    class ActualDeltaNative(Native):
        def editor(self,p,layer,delta,mode='prefill',anchor=1,diag=None):
            # Ordered hooks capture the real residual before and after the tested
            # Native editor. This adds measurement only, not another intervention.
            if diag is None:diag={}
            cache={};pos=p['positions'][anchor];length=len(p['input_ids'])
            def before(module,inputs,output):
                h=output if isinstance(output,torch.Tensor)else output[0]
                if h.shape[1]>=length and'before'not in cache:cache['before']=h[0,pos].detach().float()
            a=self.blocks[layer].register_forward_hook(before);b=super().editor(p,layer,delta,mode,anchor,diag)
            def after(module,inputs,output):
                h=output if isinstance(output,torch.Tensor)else output[0]
                if h.shape[1]>=length and'before'in cache:
                    original=cache.pop('before');actual=h[0,pos].float()-original;requested=torch.as_tensor(delta,device='cuda:0',dtype=torch.float32)
                    diag.update(actual_runtime_prefill_delta_norm=float(actual.norm()),actual_runtime_prefill_delta_fraction_of_hidden=float(actual.norm()/original.norm()),requested_prefill_delta_norm=float(requested.norm()),actual_runtime_prefill_rounding_error_norm=float((actual-requested).norm()),runtime_measured_anchor='prompt_end'if anchor==1 else'user_end',runtime_delta_scope='firstprefillanchor only; decodingpositionsnotmeasured')
            c=self.blocks[layer].register_forward_hook(after)
            class Handles:
                def remove(self):
                    for h in(a,b,c):h.remove()
            return Handles()
    plan=read(ROOT/'baseline_plan.json');test=read(ROOT/'holdout_plan.json');release=read(ROOT/'holdout_release.json');joint=read(ROOT/'causal/joint_frozen_policy.json')
    assert sha(__file__)==test['worker_sha256']
    assert sha(ROOT/'baseline_plan.json')==test['strict_baseline_plan_sha256']
    assert sha(ROOT/'worker.py')==plan['worker_sha256']
    assert sha(ROOT/'dataset.json')==plan['dataset_sha256']
    assert sha(ROOT/'holdout_release.json')==test['root_release_sha256']
    assert sha(ROOT/'root_holdout_release.json')==test['original_root_receipt_sha256']==release['root_receipt_sha256']
    assert sha(ROOT/'combined_frozen_policy.json')==test['combined_manifest_sha256']==release['combined_manifest_sha256']
    original_release=read(ROOT/'root_holdout_release.json');combined=read(ROOT/'combined_frozen_policy.json')
    assert original_release['released']is True and original_release['policy_sha256']==test['combined_manifest_sha256']
    assert original_release['native_joint_policy_sha256']==combined['native_joint_policy_sha256']==test['joint_policy_sha256']
    assert original_release['strict_baseline_plan_sha256']==test['strict_baseline_plan_sha256']
    assert sha(ROOT/'causal/joint_frozen_policy.json')==release['joint_policy_sha256']==test['joint_policy_sha256']
    assert release['root_receipt_observed_before_holdout_generation']is True and release['authorized']is True
    assert joint['all_selection_complete']is True and joint['uses_holdout']is False
    assert set(joint['model_policy_hashes'])==set(plan['model_order'])==set(joint['policies'])
    for model_key in plan['model_order']:
        model_policy=ROOT/'causal'/model_key/'frozen_policy.json'
        assert sha(model_policy)==joint['model_policy_hashes'][model_key]
        sealed=read(model_policy);assert sealed==joint['policies'][model_key]and sealed['model']==model_key and sealed['uses_holdout']is False
        for cfg in sealed['selected']:
            for filename,hashname in(('frozen_vector_file','frozen_vector_sha256'),('raw_mean_file','raw_mean_sha256')):assert sha(model_policy.parent/cfg[filename])==cfg[hashname]
            assert{r['seed']for r in cfg['random_SAE_controls']}=={1115,2115,3115}
            for control in cfg['random_SAE_controls']:
                assert sha(model_policy.parent/control['vector_file'])==control['vector_sha256']and control['uses_holdout']is False
    assert sha(ROOT/'holdout_dataset.json')==test['holdout_dataset_sha256']
    data=read(ROOT/'holdout_dataset.json');discovery=read(ROOT/'dataset.json');worlds=data['worlds'];cases=data['cases'];assert len(worlds)==240
    assert all(w['partition']=='new_template_holdout'for w in worlds)
    assert not({w['world_id']for w in worlds}&{w['world_id']for w in discovery['worlds']})
    cases=[c for c in cases if c['role']=='counterfactual'or(c['variant']==0 and c['role']in('control','trap'))];assert len(cases)==720
    assert len({c['case_id']for c in cases})==720 and{c['world_id']for c in cases}=={w['world_id']for w in worlds}
    lookup={c['case_id']:c for c in cases};world_by_id={w['world_id']:w for w in worlds};case_by_world={}
    for c in cases:case_by_world.setdefault(c['world_id'],{})[c['role']]=c['case_id']
    assert all(set(v)=={'control','trap','counterfactual'}for v in case_by_world.values())
    def status(stage,**kw):dump(ROOT/'holdout_status.json',dict(stage=stage,**kw))
    summaries={}
    for key in plan['model_order']:
        out=ROOT/'holdout'/key;out.mkdir(parents=True,exist_ok=True)
        (out/'states').mkdir(exist_ok=True)
        if(out/'complete.json').exists():
            saved_complete=read(out/'complete.json');assert saved_complete['model']==key and saved_complete['joint_policy_sha256']==release['joint_policy_sha256']
            assert sha(out/'baseline.jsonl')==saved_complete['baseline_sha256']and sha(out/'SAE_policy.jsonl')==saved_complete['policy_outputs_sha256']
            completed_rows=rows(out/'baseline.jsonl');assert len(completed_rows)==720
            for row in completed_rows:assert row['model']==key and row['selection_sha256']==release['joint_policy_sha256']and sha(ROOT/row['state_file'])==row['state_sha256']
            summaries[key]=saved_complete;continue
        policy_path=ROOT/'causal'/key/'frozen_policy.json';assert sha(policy_path)==joint['model_policy_hashes'][key];policy=read(policy_path)
        selected={c['family']:c for c in policy['selected']};vectors={};raw_means={}
        for family,c in selected.items():
            p=policy_path.parent/c['frozen_vector_file'];rp=policy_path.parent/c['raw_mean_file'];assert sha(p)==c['frozen_vector_sha256']and sha(rp)==c['raw_mean_sha256']
            vectors[family]=np.load(p);raw_means[family]=np.load(rp)
            assert vectors[family].shape==(plan['models'][key]['hidden_size'],)and np.isfinite(vectors[family]).all()
        n=ActualDeltaNative(key,plan,status);baseline={r['case_id']:r for r in rows(out/'baseline.jsonl')};treated={r['case_id']:r for r in rows(out/'SAE_policy.jsonl')};controls={r['job_id']:r for r in rows(out/'controls.jsonl')};extensions={r['job_id']:r for r in rows(out/'extensions1024.jsonl')}
        for cached in list(baseline.values())+list(treated.values())+list(controls.values())+list(extensions.values()):
            assert cached['selection_sha256']==release['joint_policy_sha256']and cached['model']==key
            source=lookup[cached['case_id']];assert cached['world_id']==source['world_id']and cached['role']==source['role']and cached['partition']=='new_template_holdout'
        for cached in baseline.values():assert sha(ROOT/cached['state_file'])==cached['state_sha256']
        def extend(c,r,job,**edit):
            if not r['truncated']or job in extensions:return
            original=n.plan;n.plan=dict(original,max_new_tokens=1024)
            try:x,_=n.generate(c,**edit)
            finally:n.plan=original
            x.update(job_id=job,primary_budget=64,extension_budget=1024,used_for_policy_selection=False,selection_sha256=release['joint_policy_sha256']);append(out/'extensions1024.jsonl',x);extensions[job]=x
        ordered=sorted(cases,key=lambda c:hashlib.sha256(('holdout-main1115|'+c['case_id']).encode()).hexdigest())
        # Every C/T/CF is tested before the fixed policy is evaluated. No baseline
        # outcome determines whether a supported family receives treatment.
        for c in ordered:
            cid=c['case_id']
            if cid not in baseline:
                r,state=n.generate(c,capture=True);state_path=out/'states'/(cid+'.npz');np.savez_compressed(state_path,states=state)
                r.update(selection_sha256=release['joint_policy_sha256'],condition='baseline',state_file=str(state_path.relative_to(ROOT)),state_sha256=sha(state_path),state_shape=list(state.shape),state_provenance='baseline postblock all layers, user_end+prompt_end, BF16uint16bits; no intervention')
                assert r['state_shape']==[plan['models'][key]['num_hidden_layers'],2,plan['models'][key]['hidden_size']]
                append(out/'baseline.jsonl',r);baseline[cid]=r
            extend(c,baseline[cid],'baseline|'+cid)
            if len(baseline)%20==0:status('holdout_baseline',model=key,complete=len(baseline),expected=720)
        for c in ordered:
            cid=c['case_id'];family=c['family']
            if cid in treated:continue
            cfg=selected.get(family)
            if cfg is None:
                r=dict(baseline[cid],condition='identity_policy',execution='baseline_reuse_identity_no_intervention',selection_sha256=release['joint_policy_sha256'])
                for field in('state_file','state_sha256','state_shape'):r['baseline_'+field]=r.pop(field)
                r.update(state_provenance='Identity output reuses baseline capture; no separate treated-state measurement',treated_state_captured=False)
            else:
                edit={'layer':cfg['layer'],'delta':vectors[family],'mode':cfg['mode']};r,_=n.generate(c,**edit);r.update(condition='SAE_policy',execution='native_generated',config_id=cfg['id'],selection_sha256=release['joint_policy_sha256']);extend(c,r,'SAE_policy|'+cid,**edit)
                r.update(baseline_state_file=baseline[cid]['state_file'],baseline_state_sha256=baseline[cid]['state_sha256'],baseline_state_shape=baseline[cid]['state_shape'],treated_state_captured=False)
            append(out/'SAE_policy.jsonl',r);treated[cid]=r
            if len(treated)%20==0:status('holdout_fixed_policy',model=key,complete=len(treated),expected=720)
        tsp=[]
        for w in worlds:
            cc=case_by_world[w['world_id']];c=baseline[cc['control']];t=baseline[cc['trap']]
            if correct(c)and t['valid']and t['grade']['outcome']=='lure':tsp.append(w)
        # Causal controls use only a frozen-size hashordered TSP analysis subset;
        # they cannot revise the already sealed family policy.
        control_manifest=[]
        for family,cfg in selected.items():
            chosen=sorted([w for w in tsp if w['family']==family],key=lambda w:hashlib.sha256(('holdout-control1115|'+w['world_id']).encode()).hexdigest())[:4]
            v=vectors[family];norm=float(np.linalg.norm(v));raw=raw_means[family];rn=float(np.linalg.norm(raw));assert norm>0 and rn>0
            directions=[('zero_identity',np.zeros_like(v)),('raw_matched_sameposition_requested_norm',raw*norm/rn),('SAE_negative',-v)]
            for control in cfg['random_SAE_controls']:
                random=np.load(policy_path.parent/control['vector_file']);assert np.isfinite(random).all()and random.shape==v.shape;directions.append((f'random_SAE_{control["seed"]}',random))
            control_manifest.append({'family':family,'worlds':[w['world_id']for w in chosen],'config_id':cfg['id'],'fixed_seeds':[1115,2115,3115],'random_SAE_controls':cfg['random_SAE_controls'],'selection':'hashordered max4 baselineTSP/type forcontrols only; policyunchanged','directions':[{'condition':label,'norm':float(np.linalg.norm(vector)),'dot_SAE':float(np.dot(vector,v))}for label,vector in directions]})
            for w in chosen:
                for role,cid in case_by_world[w['world_id']].items():
                    for label,vector in directions:
                        job=label+'|'+cid
                        if job in controls:continue
                        edit={'layer':cfg['layer'],'delta':vector,'mode':cfg['mode']};r,_=n.generate(lookup[cid],**edit);r.update(job_id=job,condition=label,config_id=cfg['id'],selection_sha256=release['joint_policy_sha256'],used_for_selection=False);append(out/'controls.jsonl',r);controls[job]=r;extend(lookup[cid],r,job,**edit)
                        if label=='zero_identity':assert r['generated_ids']==baseline[cid]['generated_ids']and r['edit']['actual_runtime_prefill_delta_norm']==0
        dump(out/'control_manifest.json',control_manifest);dump(out/'prompts.json',n.prompts)
        metrics={}
        for family in['ALL']+sorted({w['family']for w in worlds}):
            ww=worlds if family=='ALL'else[w for w in worlds if w['family']==family];cc=collections.Counter();active_tsp=[]
            for w in ww:
                ids=case_by_world[w['world_id']];live=w in tsp;cc['worlds']+=1;cc['baseline_TSP']+=live
                if live:active_tsp.append(w['world_id'])
                for role,cid in ids.items():
                    b=baseline[cid];a=treated[cid];cc[role+'_n']+=1;cc[role+'_baseline_correct']+=correct(b);cc[role+'_policy_correct']+=correct(a);cc[role+'_baseline_lure']+=b['valid']and b['grade']['outcome']=='lure';cc[role+'_policy_lure']+=a['valid']and a['grade']['outcome']=='lure'
                    if correct(b):cc[role+'_damaged_among_baseline_correct']+=not correct(a)
                    if role=='trap'and live:cc['TSP_trap_repaired']+=correct(a);cc['TSP_pair_repaired_control_retained']+=correct(a)and correct(treated[ids['control']])
                    if role=='trap'and not live:cc['nonTSP_trap_changed_answer']+=a['generated_ids']!=b['generated_ids'];cc['nonTSP_trap_correct_net']+=int(correct(a))-int(correct(b))
            metrics[family]=dict(cc,TSP_worlds=active_tsp,conditional_TSP_trap_repair_rate=cc['TSP_trap_repaired']/cc['baseline_TSP']if cc['baseline_TSP']else None)
        summary={'model':key,'worlds':240,'all_C_T_CF':720,'policy_identity':policy['identity'],'selected_families':list(selected),'metrics':metrics,'baseline_outcomes':dict(collections.Counter(r['role']+'|'+r['grade']['outcome']for r in baseline.values())),'treated_outcomes':dict(collections.Counter(r['role']+'|'+r['grade']['outcome']for r in treated.values())),'control_outcomes':dict(collections.Counter(r['condition']+'|'+r['role']+'|'+r['grade']['outcome']for r in controls.values())),'actual_primary_baseline_generations':len(baseline),'actual_primary_SAE_generations':sum(r['execution']=='native_generated'for r in treated.values()),'identity_reused_outputs':sum(r['execution']!='native_generated'for r in treated.values()),'actual_control_generations':len(controls),'extension1024_generations':len(extensions),'joint_policy_sha256':release['joint_policy_sha256'],'baseline_sha256':sha(out/'baseline.jsonl'),'policy_outputs_sha256':sha(out/'SAE_policy.jsonl'),'selection_used_holdout':False,'budget_and_prompt_warning':'Nativeuniformstrict64+everytruncated1024extension; frontierconcise1024. No puremodelranking.'}
        summary.update(baseline_state_files=len(baseline),layers_captured=plan['models'][key]['num_hidden_layers'],anchors=['user_end','prompt_end'],baseline_state_dtype='BF16uint16bits',extra_LLM_calls_for_capture=0)
        dump(out/'complete.json',summary);summaries[key]=summary;n.close();del n.blocks;n=None;gc.collect();torch.cuda.empty_cache();status('holdout_model_complete',model=key)
    dump(ROOT/'holdout/complete.json',{'models':summaries,'root_release':release,'holdout_plan_sha256':sha(ROOT/'holdout_plan.json'),'study_complete':True});status('holdout_complete')
if __name__=='__main__':
    try:main()
    except Exception as e:dump(ROOT/'holdout_error.json',{'error':type(e).__name__,'message':str(e),'traceback':traceback.format_exc()});raise
