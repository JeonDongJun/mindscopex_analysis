"""Explicit posthoc scarce-TSP case study. Never changes a primary policy."""
from pathlib import Path
import collections,gc,hashlib,json,sys,traceback
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT))
from worker import Native,read,sha,dump,append
def rows(p):return[json.loads(x)for x in p.read_text().splitlines()if x.strip()]if p.exists()else[]
def correct(r):return r['valid']and r['grade']['outcome']=='correct'
def ordered(ww,tag):return sorted(ww,key=lambda w:hashlib.sha256((tag+'|'+w['world_id']).encode()).hexdigest())
def main():
    import numpy as np,torch
    from huggingface_hub import hf_hub_download
    import official_encoder as E
    plan=read(ROOT/'baseline_plan.json');design=read(ROOT/'exploratory_scarce_TSP_plan.json');cpplan=read(ROOT/'causal_worker_plan.json');joint_path=ROOT/'causal/joint_frozen_policy.json';joint=read(joint_path)
    assert sha(__file__)==design['worker_sha256']and sha(ROOT/'baseline_plan.json')==design['strict_baseline_plan_sha256']
    assert sha(ROOT/'dataset.json')==plan['dataset_sha256']and sha(ROOT/'worker.py')==plan['worker_sha256']
    assert sha(ROOT/'official_encoder.py')==cpplan['encoder_sha256']and sha(ROOT/'causal_worker_plan.json')==design['causal_worker_plan_sha256']
    assert sha(ROOT/'official_encoder_reference_receipt.json')==design['official_encoder_reference_sha256']and sha(ROOT/'official_QwenScope_app_8f9f60b7.py')==design['official_encoder_source_sha256']
    assert joint['all_selection_complete']and not joint['uses_holdout']
    assert sha(joint_path)==design['expected_primary_joint_policy_sha256']
    assert not(ROOT/'holdout_dataset.json').exists(),'Case-study precedesnativefinalworldupload'
    for key,digest in joint['model_policy_hashes'].items():assert sha(ROOT/'causal'/key/'frozen_policy.json')==digest
    before_policy_hash=sha(joint_path);out=ROOT/'exploratory_scarce_TSP_27b';out.mkdir(exist_ok=True)
    actual9=[r for r in rows(ROOT/'causal/9b/generated.jsonl')if not r['job_id'].startswith(('diagnostic|','CFbaseline|'))]
    if actual9:
        dump(out/'complete.json',{'executed':False,'reason':'9BprimaryactuallyexecutednaturalSAEfeaturesteering; boundedfallbacknotneeded regardlessofeffectsign.','9B_natural_SAE_generations':len(actual9),'primary_joint_policy_sha256':before_policy_hash});return
    assert joint['policies']['27b']['identity']and joint['policies']['9b']['identity']
    basepath=ROOT/'run/27b/baseline.jsonl';assert sha(basepath)==design['27B_baseline_sha256'];base={r['case_id']:r for r in rows(basepath)}
    data=read(ROOT/'dataset.json');worlds={w['world_id']:w for w in data['worlds']};cases={c['case_id']:c for c in data['cases']};ids={}
    assert len(worlds)==480 and all(w['partition']=='new_discovery'for w in worlds.values())and all(c['partition']=='new_discovery'for c in cases.values())
    for c in cases.values():
        if c['role']=='counterfactual'or(c['variant']==0 and c['role']in('control','trap')):ids.setdefault(c['world_id'],{})[c['role']]=c['case_id']
    tsp=[worlds[wid]for wid,cc in ids.items()if correct(base[cc['control']])and base[cc['trap']]['valid']and base[cc['trap']]['grade']['outcome']=='lure']
    assert{w['world_id']for w in tsp}==set(design['all_known_discovery_TSP_ids'])
    families=sorted({w['family']for w in tsp if plan['world_splits'][w['world_id']]=='train'});assert len(families)<=2
    def status(stage,**kw):dump(ROOT/'exploratory_status.json',dict(stage=stage,**kw))
    n=Native('27b',plan,status);assert n.tok.eos_token_id==n.tok.convert_tokens_to_ids('<|im_end|>')
    states={};generated={r['job_id']:r for r in rows(out/'generated.jsonl')};configs=[];vectors={};cohorts={};fitworlds={};nonfitworlds={};traincontrols={};rawmeans={};sites=[];rawscreen=[]
    for r in generated.values():assert r['primary_joint_policy_sha256']==before_policy_hash and r['model']=='27b'and r['partition']=='new_discovery'and r['case_id']in cases
    def hidden(cid,layer):
        if cid not in states:
            p=ROOT/'run/27b/states'/(cid+'.npz');assert sha(p)==base[cid]['state_sha256'];states[cid]=np.load(p)['states']
        return(states[cid][layer,1].astype('uint32')<<16).view('float32')
    def full(c,job,layer=None,vector=None):
        if job in generated:return generated[job]
        assert len(generated)<200,'Boundedcase-studybudgetexhausted; no partialconfig conclusions'
        r,_=n.generate(c,layer=layer,delta=vector);r.update(job_id=job,primary_joint_policy_sha256=before_policy_hash,primary_policy_changed=False,analysis='posthocscarceTSPcasestudy');append(out/'generated.jsonl',r);generated[job]=r;return r
    def baseline(cid):
        if cid in base:return base[cid]
        return full(cases[cid],'CFbaseline|'+cid)
    for family in families:
        fit=[w for w in tsp if w['family']==family and plan['world_splits'][w['world_id']]=='train'];nonfit=[w for w in tsp if w['family']==family and plan['world_splits'][w['world_id']]=='validation'];fitworlds[family]=fit;nonfitworlds[family]=nonfit
        pool=[w for w in worlds.values()if w['family']==family and correct(base[ids[w['world_id']]['control']])and correct(base[ids[w['world_id']]['trap']])]
        traincontrols[family]=ordered([w for w in pool if plan['world_splits'][w['world_id']]=='train'],'explore-nonTSP1115')[:2];valcontrol=ordered([w for w in pool if plan['world_splits'][w['world_id']]=='validation'],'explore-nonTSP1115')[:1]
        cohorts[family]=fit+nonfit+traincontrols[family]+valcontrol
        prompt=ordered(fit,'explore-screen1115')[0];cid=ids[prompt['world_id']]['trap'];reference=n.score(cases[cid]);dump(out/(family+'_canonical_score.json'),reference)
        for layer in range(64):
            raw=np.mean([hidden(ids[w['world_id']]['control'],layer)-hidden(ids[w['world_id']]['trap'],layer)for w in fit],0);rawmeans[(family,layer)]=raw;score=n.score(cases[cid],layer,.25*raw)
            row={'family':family,'layer':layer,'train_seed_world':prompt['world_id'],'margin_gain':score['margin']-reference['margin'],'final_negative_control':layer==63};rawscreen.append(row);append(out/'all64_raw_screen.jsonl',row);status('posthoc_raw_screen',family=family,layer=layer)
        chosen=sorted([r for r in rawscreen if r['family']==family and r['layer']!=63],key=lambda r:(-r['margin_gain'],r['layer']))[0];sites.append(chosen)
    dump(out/'sites_frozen_before_SAE.json',{'sites':sites,'fit_worlds':{f:[w['world_id']for w in v]for f,v in fitworlds.items()},'nonfit_discovery_TSPs_already_outcome_selected':{f:[w['world_id']for w in v]for f,v in nonfitworlds.items()},'not_confirmatory':True})
    checkpoints=[]
    for site in sites:
        family=site['family'];layer=site['layer'];cohort=cohorts[family];fit=fitworlds[family];controls=traincontrols[family];caseids=sorted({ids[w['world_id']][role]for w in cohort for role in('control','trap')})
        for k in(50,100):
            ident=f'27b_k{k}_L{layer:02d}';cp=cpplan['checkpoints'][ident];status('posthoc_SAE_download',checkpoint=ident);p=Path(hf_hub_download(cp['repo_id'],cp['filename'],revision=cp['revision'],local_dir=ROOT/'private_SAEs'/ident));assert sha(p)==cp['checkpoint_sha256'];checkpoints.append(ident)
            saved=torch.load(p,map_location='cpu',mmap=True,weights_only=True);weights={name:saved[name].to('cuda:0')for name in('W_enc','b_enc','W_dec','b_dec')}
            assert all(t.dtype==torch.float32 and bool(torch.isfinite(t).all())for t in weights.values())
            for cid in caseids:hidden(cid,layer) # validates every captured state SHA
            raw=np.stack([states[cid][layer,1]for cid in caseids]);encoded=E.encode(raw,weights,k,16,check_reference=True);np.savez_compressed(out/(family+'_'+ident+'_sparse.npz'),case_ids=np.asarray(caseids),**encoded)
            dense=np.zeros((len(caseids),cp['d_sae']),dtype='float32');ii=encoded['indices'];vv=encoded['values'];rr=np.broadcast_to(np.arange(len(caseids))[:,None],ii.shape);ok=ii>=0;dense[rr[ok],ii[ok]]=vv[ok];z={cid:dense[i]for i,cid in enumerate(caseids)}
            mu=np.mean([z[ids[w['world_id']]['control']]-z[ids[w['world_id']]['trap']]for w in fit],0);nonmu=np.mean([z[ids[w['world_id']]['control']]-z[ids[w['world_id']]['trap']]for w in controls],0)if controls else np.zeros_like(mu);norms=weights['W_dec'].norm(dim=0).cpu().numpy();specific=np.abs(mu-nonmu)*norms;rank=np.lexsort((np.arange(len(mu)),-specific));rank=[int(j)for j in rank if mu[j]!=0 and specific[j]>0][:16]
            def decode(delta):
                chosen=np.flatnonzero(delta)
                return(weights['W_dec'].index_select(1,torch.as_tensor(chosen,device='cuda:0'))@torch.as_tensor(delta[chosen],device='cuda:0')).cpu().numpy()if len(chosen)else np.zeros(cp['d_model'],dtype='float32')
            decodedmean=decode(mu);rawmean=rawmeans[(family,layer)];cos=float(np.dot(decodedmean,rawmean)/(np.linalg.norm(decodedmean)*np.linalg.norm(rawmean)))if np.linalg.norm(decodedmean)*np.linalg.norm(rawmean)else 0.
            hidden_float=(raw.astype('uint32')<<16).view('float32');variance=float(np.square(hidden_float.astype('float64')-hidden_float.mean(0),dtype='float64').sum());positive=(encoded['values']>0).sum(1)
            quality={'family':family,'checkpoint_id':ident,'layer':layer,'K':k,'target_repo_matches':cp['target_repo_matches'],'train_contrast_cosine':cos,'train_contrast_normratio':float(np.linalg.norm(decodedmean)/np.linalg.norm(rawmean))if np.linalg.norm(rawmean)else None,'state_cosine_mean':float(encoded['cosine'].mean()),'FVU_cohort_diagnostic':float(encoded['reconstruction_error_sq'].sum()/variance)if variance else None,'min_selected_positive_count':int(positive.min()),'min_selected_positive_per_batch':[int(positive[start:start+16].min())for start in range(0,len(positive),16)],'all_rows_at_least_K_positive':bool((positive==k).all()),'fit_TSP':len(fit),'nonfit_discovery_TSP':len(nonfitworlds[family]),'statefit_includes_nonfit_only_for_diagnostic':True,'selected_feature_ids':rank,'finite':True,'primary_policy_unchanged':True};append(out/'SAE_quality.jsonl',quality)
            if cos<=0 or not rank:continue
            for size in sorted({min(1,len(rank)),min(16,len(rank))}):
                chosen=rank[:size];code=np.zeros_like(mu);code[chosen]=mu[chosen];vector=decode(code);cfgid=f'{family}__{ident}__n{size}';vectors[cfgid]=vector
                config={'id':cfgid,'family':family,'checkpoint_id':ident,'layer':layer,'K':k,'dose':1.,'mode':'prefill_prompt_end','feature_ids':chosen,'natural_weights':[float(mu[j])for j in chosen],'fit_TSP_worlds':[w['world_id']for w in fit],'nonfit_discovery_TSP_worlds':[w['world_id']for w in nonfitworlds[family]],'not_confirmatory':True,'primary_policy_changed':False,'quality':quality};configs.append(config)
                for w in cohort:
                    for role,cid in ids[w['world_id']].items():
                        before=baseline(cid);after=full(cases[cid],cfgid+'|'+cid,layer,vector);append(out/'effects.jsonl',{'config_id':cfgid,'world_id':w['world_id'],'role':role,'group':'fit_TSP'if w in fit else'nonfit_discovery_TSP_already_outcome_selected'if w in nonfitworlds[family]else'nonTSP_train'if w in controls else'nonTSP_validation','baseline':before,'after':after,'primary_policy_changed':False})
                # Stored-train reencoding labels the intended decoder coefficient
                # separately from the achieved sparse coefficient after BF16.
                for w in fit:
                    h=torch.as_tensor(hidden(ids[w['world_id']]['trap'],layer),device='cuda:0');delta=torch.as_tensor(vector,device='cuda:0');afterh=(h+delta).to(torch.bfloat16).float()
                    def encode_one(v):
                        values,indices=E.stable_positive_topk(torch.relu(v[None]@weights['W_enc'].T+weights['b_enc']),k);a=torch.zeros(cp['d_sae'],device='cuda:0');valid=indices[0]>=0;a[indices[0][valid]]=values[0][valid];return a
                    zb=encode_one(h);za=encode_one(afterh);diff=za-zb;mask=torch.zeros(cp['d_sae'],dtype=torch.bool,device='cuda:0');mask[chosen]=True
                    append(out/'BF16_reencoding.jsonl',{'config_id':cfgid,'world_id':w['world_id'],'source':'storedtrainstatearithmetic,notruntimecapture','requested_norm':float(delta.norm()),'achieved_BF16_norm':float((afterh-h).norm()),'fraction_of_hidden':float((afterh-h).norm()/h.norm()),'target_deltas':[{'feature_id':j,'before':float(zb[j]),'after':float(za[j]),'delta':float(diff[j])}for j in chosen],'changed_offtarget':int((diff[~mask]!=0).sum()),'L0_before':int((zb!=0).sum()),'L0_after':int((za!=0).sum())})
                if k==100 and size==min(16,len(rank)):
                    reference=ordered(fit,'explore-controls1115')[0];norm=float(np.linalg.norm(vector));rawdirection=rawmean*norm/np.linalg.norm(rawmean);directions=[('zero_identity',np.zeros_like(vector)),('raw_matched_requested_norm',rawdirection),('SAE_negative',-vector)];pool=np.setdiff1d(np.arange(cp['d_sae']),np.asarray(chosen),assume_unique=True)
                    for seed in(1115,2115,3115):
                        randomids=np.random.default_rng(seed).choice(pool,size=len(chosen),replace=False);random=saved['W_dec'][:,randomids].float().numpy()@mu[chosen];rn=float(np.linalg.norm(random));assert rn>0 and np.isfinite(random).all();random*=norm/rn;directions.append((f'random_SAE_{seed}',random));append(out/'random_SAE_manifest.jsonl',{'config_id':cfgid,'seed':seed,'feature_ids':randomids.tolist(),'coefficients':mu[chosen].tolist(),'norm':float(np.linalg.norm(random)),'uses_holdout':False})
                    for label,control in directions:
                        for role,cid in ids[reference['world_id']].items():
                            r=full(cases[cid],cfgid+'|'+label+'|'+cid,layer,control);append(out/'controls.jsonl',{'config_id':cfgid,'condition':label,'world_id':reference['world_id'],'role':role,'response':r,'before':baseline(cid),'fit_seed_only':True})
                            if label=='zero_identity':assert r['generated_ids']==baseline(cid)['generated_ids']
            for w in fit+nonfitworlds[family]:
                cc=ids[w['world_id']]['control'];ct=ids[w['world_id']]['trap'];raworacle=hidden(cc,layer)-hidden(ct,layer);saeoracle=decode(z[cc]-z[ct])
                for label,vector in(('raw_oracle',raworacle),('SAE_code_oracle',saeoracle),('SAE_error_only',raworacle-saeoracle)):
                    r=full(cases[ct],ident+'|'+label+'|'+ct,layer,vector);append(out/'oracle_diagnostics.jsonl',{'family':family,'world_id':w['world_id'],'condition':label,'oracle_sameitem_control':True,'fit_world':w in fit,'response':r})
            del saved,dense,z,encoded;weights=None;gc.collect();torch.cuda.empty_cache()
    dump(out/'all_configs_no_winner_promotion.json',configs);np.savez_compressed(out/'candidate_vectors.npz',**vectors)
    assert sha(joint_path)==before_policy_hash,'Primarypolicychangedduringexploratorycase-study'
    for key,digest in joint['model_policy_hashes'].items():assert sha(ROOT/'causal'/key/'frozen_policy.json')==digest
    dump(out/'complete.json',{'executed':True,'posthoc_scarcity_driven':True,'not_confirmatory':True,'primary_joint_policy_sha256':before_policy_hash,'primary_policy_unchanged':True,'raw_layers_screened':64,'families':families,'all_reported_configs':len(configs),'official_checkpoints':sorted(set(checkpoints)),'actual_generations':len(generated),'budget':200,'nonfit_label':'Alreadyoutcome-selected discoveryTSPheldfromvectorfitting, notfreshconfirmatoryheldout','uses_240_final_worlds':False,'feature_claim':'At most individual-case causalfeaturecandidates; no generictrapfeatureclaim.'});n.close();del n.blocks;n=None;gc.collect();torch.cuda.empty_cache();status('posthoc_case_study_complete')
if __name__=='__main__':
    try:main()
    except Exception as e:dump(ROOT/'exploratory_error.json',{'error':type(e).__name__,'message':str(e),'traceback':traceback.format_exc()});raise
