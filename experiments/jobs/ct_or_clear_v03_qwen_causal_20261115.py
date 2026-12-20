"""Discovery-only, contrast-selected official SAE steering; separate holdout release.

The physical discovery bundle has no holdout worlds. The causal design was sealed
before native eligibility results. All selection below uses that discovery only.
"""
from pathlib import Path
import collections,gc,hashlib,json,sys,time,traceback
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT))
from worker import Native,read,sha,dump,append
def order(worlds,tag):return sorted(worlds,key=lambda w:hashlib.sha256((tag+'|'+w['world_id']).encode()).hexdigest())
def correct(row):return row['valid']and row['grade']['outcome']=='correct'
def rows(path):return[json.loads(v)for v in path.read_text().splitlines()if v.strip()]if path.exists()else[]
def main():
    import numpy as np,torch
    from huggingface_hub import hf_hub_download
    import official_encoder as E
    plan=read(ROOT/'baseline_plan.json');frozen=read(ROOT/'causal_worker_plan.json')
    assert sha(ROOT/'baseline_plan.json')==frozen['strict_baseline_plan_sha256']
    assert sha(__file__)==frozen['worker_sha256']and sha(ROOT/'worker.py')==plan['worker_sha256']
    assert sha(ROOT/'official_encoder.py')==frozen['encoder_sha256']
    assert sha(ROOT/'dataset.json')==plan['dataset_sha256']
    for filename,key in(('causal_design.json','design_sha256'),('causal_design_amendment1.json','amendment1_sha256'),('causal_design_amendment2_strict.json','strict_amendment2_sha256'),('causal_design_amendment3_random_SAE.json','random_SAE_amendment3_sha256')):assert sha(ROOT/filename)==frozen[key]
    data=read(ROOT/'dataset.json');worlds=data['worlds'];cases={c['case_id']:c for c in data['cases']}
    assert len(worlds)==480 and all(w['partition']=='new_discovery'for w in worlds)
    worlds_by_id={w['world_id']:w for w in worlds};case_lookup={}
    for c in data['cases']:
        if c['role']in('control','trap')and c['variant']!=0:continue
        if c['role']in('control','trap','counterfactual'):case_lookup.setdefault(c['world_id'],{})[c['role']]=c['case_id']
    def status(stage,**kw):dump(ROOT/'causal_status.json',dict(stage=stage,**kw))
    policies={}
    for key in plan['model_order']:
        out=ROOT/'causal'/key;out.mkdir(parents=True,exist_ok=True)
        if(out/'frozen_policy.json').exists():policies[key]=read(out/'frozen_policy.json');continue
        baseline_dir=ROOT/'run'/key;assert(baseline_dir/'baseline_complete.json').exists()
        assert sha(baseline_dir/'baseline.jsonl')==read(baseline_dir/'baseline_complete.json')['baseline_sha256']
        base={r['case_id']:r for r in rows(baseline_dir/'baseline.jsonl')};assert len(base)==960
        pairs={w['world_id']:{role:base[cid]for role,cid in case_lookup[w['world_id']].items()if role!='counterfactual'}for w in worlds}
        tsp=[w for w in worlds if correct(pairs[w['world_id']]['control'])and pairs[w['world_id']]['trap']['valid']and pairs[w['world_id']]['trap']['grade']['outcome']=='lure']
        eligibility=[];eligible=[]
        for family in sorted({w['family']for w in worlds}):
            train=[w for w in tsp if w['family']==family and plan['world_splits'][w['world_id']]=='train'];val=[w for w in tsp if w['family']==family and plan['world_splits'][w['world_id']]=='validation'];contexts=sorted({w['context_family_id']for w in train})
            ok=len(train)>=3 and len(val)>=2 and len(contexts)>=2
            eligibility.append({'family':family,'train_TSP':len(train),'validation_TSP':len(val),'train_contexts':contexts,'eligible':ok})
            if ok:eligible.append(family)
        dump(out/'eligibility.json',{'model':key,'primary64_only':True,'families':eligibility,'TSP_worlds':[w['world_id']for w in tsp],'holdout_used':False})
        # Rerun every truncated primary baseline with the same prompt and larger cap.
        truncated=[cases[cid]for cid,r in base.items()if r['truncated']]
        if not eligible and not truncated:
            policy={'model':key,'identity':True,'reason':'No type meets frozen independent-context TSP minimums.','eligible_types':[],'selected':[],'baseline_sha256':sha(baseline_dir/'baseline.jsonl'),'uses_holdout':False,'pilot_used':False,'causal_layers_tested':[],'SAE_checkpoints_encoded':[],'observed_layers':plan['models'][key]['num_hidden_layers']}
            dump(out/'frozen_policy.json',policy);policies[key]=policy;status('identity_frozen',model=key);continue
        n=Native(key,plan,status)
        assert n.tok.eos_token_id==n.tok.convert_tokens_to_ids('<|im_end|>'),'Canonical response termination must match chatEOT'
        dump(out/'EOT_receipt.json',{'eos_token_id':n.tok.eos_token_id,'chat_im_end_id':n.tok.convert_tokens_to_ids('<|im_end|>'),'canonical_response':'FINAL: '+ '<canonical answer>'+' + chatEOT','sequence_score':'sum log probability, no length normalization','proxy_only':True})
        generated={r['job_id']:r for r in rows(out/'generated.jsonl')}
        extensions={r['job_id']:r for r in rows(out/'extensions1024.jsonl')}
        def extension(c,primary,job,**edit):
            if not primary['truncated']or job in extensions:return
            saved=n.plan;n.plan=dict(saved,max_new_tokens=1024)
            try:r,_=n.generate(c,**edit)
            finally:n.plan=saved
            r.update(job_id=job,primary_budget=64,extension_budget=1024,primary_outcome=primary['grade']['outcome'],primary_used_for_selection=True,supplement_used_for_selection=False)
            append(out/'extensions1024.jsonl',r);extensions[job]=r
        for c in sorted(truncated,key=lambda c:c['case_id']):extension(c,base[c['case_id']],'baseline|'+c['case_id'])
        if not eligible:
            policy={'model':key,'identity':True,'reason':'No type meets frozen independent-context TSP minimums.','eligible_types':[],'selected':[],'baseline_sha256':sha(baseline_dir/'baseline.jsonl'),'uses_holdout':False,'pilot_used':False,'causal_layers_tested':[],'SAE_checkpoints_encoded':[],'observed_layers':len(n.blocks)}
            dump(out/'frozen_policy.json',policy);policies[key]=policy;n.close();continue
        state_cache={}
        def states(cid):
            if cid not in state_cache:
                p=baseline_dir/'states'/(cid+'.npz');assert sha(p)==base[cid]['state_sha256'];state_cache[cid]=np.load(p)['states']
            return state_cache[cid]
        def h(cid,layer):return(states(cid)[layer,1].astype('uint32')<<16).view('float32')
        probe_cache={}
        def probe(cid):
            if cid not in probe_cache:probe_cache[cid]=n.score(cases[cid])
            return probe_cache[cid]['margin']
        screen=[];raw_means={};train_tsp={};val_tsp={};non_tsp={};screen_worlds={}
        for family in eligible:
            train_tsp[family]=[w for w in tsp if w['family']==family and plan['world_splits'][w['world_id']]=='train'];val_tsp[family]=[w for w in tsp if w['family']==family and plan['world_splits'][w['world_id']]=='validation']
            picked=[];contexts=set()
            for w in order(train_tsp[family],'screen1115'):
                if w['context_family_id']not in contexts:picked.append(w);contexts.add(w['context_family_id'])
                if len(picked)==2:break
            assert len(picked)==2;screen_worlds[family]=picked
            identity_case=case_lookup[picked[0]['world_id']]['trap'];identity_baseline=probe(identity_case)
            identity_score=n.score(cases[identity_case],0,np.zeros(plan['models'][key]['hidden_size'],dtype='float32'))['margin']
            assert abs(identity_score-identity_baseline)<1e-5,'Identity hook altered full-answer score'
            append(out/'identity_probe.jsonl',{'family':family,'case_id':identity_case,'baseline':identity_baseline,'zero_hook':identity_score,'absolute_difference':abs(identity_score-identity_baseline)})
            non_tsp[family]={}
            for split in('train','validation'):
                pool=[w for w in worlds if w['family']==family and plan['world_splits'][w['world_id']]==split and correct(pairs[w['world_id']]['control'])and correct(pairs[w['world_id']]['trap'])]
                count=len(train_tsp[family]if split=='train'else val_tsp[family]);non_tsp[family][split]=order(pool,'nonTSP1115')[:count]
            for layer in range(len(n.blocks)):
                raw=np.mean([h(case_lookup[w['world_id']]['control'],layer)-h(case_lookup[w['world_id']]['trap'],layer)for w in train_tsp[family]],0);raw_means[(family,layer)]=raw
                gains=[]
                for w in picked:
                    cid=case_lookup[w['world_id']]['trap'];r=n.score(cases[cid],layer,.25*raw)
                    gains.append({'world_id':w['world_id'],'context':w['context_family_id'],'baseline_margin':probe(cid),'steered_margin':r['margin'],'gain':r['margin']-probe(cid)})
                row={'family':family,'layer':layer,'anchor':'prompt_end','mode':'prefill','natural_raw_fraction':.25,'gains':gains,'mean_gain':float(np.mean([g['gain']for g in gains])),'final_layer_negative_control':layer==len(n.blocks)-1}
                screen.append(row);append(out/'raw_layer_screen.jsonl',row);status('raw_all_layer_screen',model=key,family=family,layer=layer,layers=len(n.blocks))
        # At most twelve streamed official checkpoints per model. Site ordering
        # is based only on train raw causal gain; no FVU-based layer selection.
        desired=[]
        for family in eligible:
            top=sorted([s for s in screen if s['family']==family and not s['final_layer_negative_control']],key=lambda s:(-s['mean_gain'],s['layer']))[:2]
            for s in top:
                for k in(50,100):desired.append({'family':family,'layer':s['layer'],'K':k,'gain':s['mean_gain']})
        aggregate=collections.Counter()
        for site in desired:
            ident=f'{key}_k{site["K"]}_L{site["layer"]:02d}'
            aggregate[ident]+=max(site['gain'],0.)
        cpids=sorted(aggregate,key=lambda ident:(-aggregate[ident],ident))[:12];allowed=[]
        for site in desired:
            ident=f'{key}_k{site["K"]}_L{site["layer"]:02d}'
            if ident in cpids:allowed.append(dict(site,checkpoint_id=ident))
        dump(out/'SAE_shortlist.json',{'sites':allowed,'checkpoints':cpids,'omitted_due_to_cap':[s for s in desired if not any(a['family']==s['family']and a['layer']==s['layer']and a['K']==s['K']for a in allowed)],'uses_validation_or_holdout':False})
        dump(out/'probe_cache_fullcanonical.json',probe_cache)
        configs=[];vectors={};diagnostics=[]
        all_train_cases=sorted(cid for cid,r in base.items()if plan['world_splits'][r['world_id']]=='train')
        for ident in cpids:
            cp=frozen['checkpoints'][ident];status('SAE_download',model=key,checkpoint=ident)
            p=Path(hf_hub_download(cp['repo_id'],cp['filename'],revision=cp['revision'],local_dir=ROOT/'private_SAEs'/ident));assert p.stat().st_size==cp['bytes']and sha(p)==cp['checkpoint_sha256']
            saved=torch.load(p,map_location='cpu',mmap=True,weights_only=True);weights={name:saved[name].to('cuda:0')for name in('W_enc','b_enc','W_dec','b_dec')}
            assert all(t.dtype==torch.float32 and bool(torch.isfinite(t).all())for t in weights.values())
            raw=np.stack([states(cid)[cp['layer'],1]for cid in all_train_cases]);encoded=E.encode(raw,weights,cp['top_k'],batch_size=16,check_reference=True)
            np.savez_compressed(out/(ident+'_sparse_train.npz'),case_ids=np.asarray(all_train_cases),**encoded)
            dense=np.zeros((len(all_train_cases),cp['d_sae']),dtype='float32');ix=encoded['indices'];vv=encoded['values'];rr=np.broadcast_to(np.arange(len(dense))[:,None],ix.shape);ok=ix>=0;dense[rr[ok],ix[ok]]=vv[ok];zs={cid:dense[i]for i,cid in enumerate(all_train_cases)}
            hidden=(raw.astype('uint32')<<16).view('float32');variance=float(np.square(hidden.astype('float64')-hidden.mean(0),dtype='float64').sum());fvu=float(encoded['reconstruction_error_sq'].sum()/variance)if variance>0 else None
            decoder_norm=weights['W_dec'].norm(dim=0).cpu().numpy()
            def decoded(delta):
                ids=np.flatnonzero(delta)
                if not len(ids):return np.zeros(cp['d_model'],dtype='float32')
                cols=weights['W_dec'].index_select(1,torch.as_tensor(ids,device='cuda:0'));return(cols@torch.as_tensor(delta[ids],device='cuda:0')).cpu().numpy()
            for site in[s for s in allowed if s['checkpoint_id']==ident]:
                family=site['family'];train=train_tsp[family];mu=np.mean([zs[case_lookup[w['world_id']]['control']]-zs[case_lookup[w['world_id']]['trap']]for w in train],0)
                controls=non_tsp[family]['train'];nonmu=np.mean([zs[case_lookup[w['world_id']]['control']]-zs[case_lookup[w['world_id']]['trap']]for w in controls],0)if controls else np.zeros_like(mu)
                assoc=np.abs(mu-nonmu)*decoder_norm;rank=np.lexsort((np.arange(len(mu)),-assoc));rank=[int(j)for j in rank if mu[j]!=0 and assoc[j]>0][:16]
                decoded_mean=decoded(mu);raw_mean=raw_means[(family,cp['layer'])];norm=float(np.linalg.norm(decoded_mean));rawnorm=float(np.linalg.norm(raw_mean));cos=float(np.dot(decoded_mean,raw_mean)/(norm*rawnorm))if norm and rawnorm else 0.
                paired_quality=[]
                for w in train:
                    cc=case_lookup[w['world_id']]['control'];ct=case_lookup[w['world_id']]['trap'];zd=decoded(zs[cc]-zs[ct]);hd=h(cc,cp['layer'])-h(ct,cp['layer']);zn=float(np.linalg.norm(zd));hn=float(np.linalg.norm(hd))
                    paired_quality.append({'world_id':w['world_id'],'context':w['context_family_id'],'cosine':float(np.dot(zd,hd)/(zn*hn))if zn and hn else 0.,'normratio':zn/hn if hn else None})
                quality={'checkpoint_id':ident,'family':family,'train_states_encoded':len(all_train_cases),'FVU':fvu,'state_cosine_mean':float(encoded['cosine'].mean()),'paired_mean_contrast_cosine':cos,'paired_mean_contrast_normratio':norm/rawnorm if rawnorm else None,'per_pair_contrast_quality':paired_quality,'target_repo_matches':cp['target_repo_matches'],'trained_target':cp.get('sae_training_target_repo'),'finite':True,'candidate_features':[{'feature_id':j,'natural_C_minus_T':float(mu[j]),'matched_nonTSP_C_minus_T':float(nonmu[j]),'specific_magnitude':float(assoc[j])}for j in rank],'uses_validation_latents':False}
                append(out/'SAE_quality.jsonl',quality)
                if cos<=0 or not norm or not rank:continue
                if key=='9b'and not(fvu is not None and fvu<1 and quality['state_cosine_mean']>=.5 and cos>=.1):
                    append(out/'Base_SAE_transfer_gate.jsonl',{'checkpoint_id':ident,'family':family,'passed':False,'FVU':fvu,'state_cosine_mean':quality['state_cosine_mean'],'paired_mean_contrast_cosine':cos,'required':'FVU<1,statecosine>=.5,contrastcosine>=.1,then generatedC/CFpreservation'});continue
                # One train item gives oracle diagnostic of decoded contrast vs
                # SAE error remainder. These answers never enter policy selection.
                w=screen_worlds[family][0];cid=case_lookup[w['world_id']]['trap'];cc=case_lookup[w['world_id']]['control'];actual=h(cc,cp['layer'])-h(cid,cp['layer']);oracle=decoded(zs[cc]-zs[cid])
                for label,vector in(('oracle_raw',actual),('oracle_SAE',oracle),('oracle_error_only',actual-oracle),('identity',np.zeros_like(actual))):diagnostics.append({'checkpoint_id':ident,'family':family,'case_id':cid,'label':label,'layer':cp['layer'],'vector':vector})
                for size in sorted({min(s,len(rank))for s in(1,4,16)}):
                    chosen=rank[:size];sparse=np.zeros_like(mu);sparse[chosen]=mu[chosen];direction=decoded(sparse)
                    for dose in(.25,.5,1.):
                        for mode in('prefill','continuation'):
                            identcfg=f'{family}__{ident}__n{len(chosen)}__d{dose}__{mode}';vector=(dose*direction).astype('float32');gains=[]
                            for w in screen_worlds[family]:
                                cid=case_lookup[w['world_id']]['trap'];gains.append(n.score(cases[cid],cp['layer'],vector,mode)['margin']-probe(cid))
                            cfg={'id':identcfg,'family':family,'checkpoint_id':ident,'layer':cp['layer'],'anchor':1,'mode':mode,'dose':dose,'feature_ids':chosen,'natural_weights':[float(mu[j])for j in chosen],'probe_gain':float(np.mean(gains)),'probe_context_gains':gains,'quality':quality,'uses_holdout':False}
                            configs.append(cfg);vectors[identcfg]=vector
                status('SAE_site_complete',model=key,checkpoint=ident,family=family,configs=len(configs))
            del saved,dense,zs,encoded;weights=None;gc.collect();torch.cuda.empty_cache()
        dump(out/'candidate_configs.json',configs);np.savez_compressed(out/'candidate_vectors.npz',**vectors)
        # Cache complete full-answer generations by frozen config/case ID.
        def full(c,job,layer=None,delta=None,mode='prefill'):
            if job in generated:return generated[job]
            assert len(generated)<frozen['max_discovery_causal_generations']
            r,_=n.generate(c,layer=layer,delta=delta,mode=mode);r['job_id']=job;append(out/'generated.jsonl',r);generated[job]=r
            extension(c,r,job,layer=layer,delta=delta,mode=mode)
            return r
        for d in diagnostics:
            if len(generated)>=frozen['max_discovery_causal_generations']:
                append(out/'budget_skips.jsonl',{'phase':'oracle_diagnostic','checkpoint_id':d['checkpoint_id'],'family':d['family'],'label':d['label']});continue
            r=full(cases[d['case_id']],'diagnostic|'+d['checkpoint_id']+'|'+d['family']+'|'+d['label'],d['layer'],d['vector']);append(out/'oracle_diagnostics.jsonl',{k:v for k,v in d.items()if k!='vector'}|{'response':r,'used_for_selection':False})
            if d['label']=='identity':assert r['generated_ids']==base[d['case_id']]['generated_ids'],'Zero intervention changed deterministic generation'
        trials=[];selected=[]
        for family in eligible:
            best=sorted([c for c in configs if c['family']==family and c['probe_gain']>0],key=lambda c:(-c['probe_gain'],c['dose'],len(c['feature_ids']),c['layer'],c['id']))[:2]
            cohort=train_tsp[family]+val_tsp[family]+non_tsp[family]['train']+non_tsp[family]['validation'];cohort=list({w['world_id']:w for w in cohort}.values())
            for cfg in best:
                needed=set()
                for w in cohort:
                    for role,cid in case_lookup[w['world_id']].items():
                        if role=='counterfactual'and'CFbaseline|'+cid not in generated:needed.add('CFbaseline|'+cid)
                        if cfg['id']+'|'+cid not in generated:needed.add(cfg['id']+'|'+cid)
                if len(generated)+len(needed)>frozen['max_discovery_causal_generations']:
                    append(out/'budget_skips.jsonl',{'phase':'full_validation','config_id':cfg['id'],'remaining':frozen['max_discovery_causal_generations']-len(generated),'needed':len(needed),'entire_config_ineligible':True});continue
                stats={s:collections.Counter()for s in('train','validation')};vector=vectors[cfg['id']]
                for w in order(cohort,'validation1115'):
                    split=plan['world_splits'][w['world_id']];ss=stats[split];live=w in tsp
                    for role,cid in case_lookup[w['world_id']].items():
                        before=base[cid]if role!='counterfactual'else full(cases[cid],'CFbaseline|'+cid)
                        after=full(cases[cid],cfg['id']+'|'+cid,cfg['layer'],vector,cfg['mode']);ss['responses']+=1;ss['correct_net']+=int(correct(after))-int(correct(before))
                        if role=='trap'and live:ss['TSP_denominator']+=1;ss['TSP_corrected']+=correct(after)
                        if role in('control','counterfactual')and correct(before):ss[role+'_correct_baseline']+=1;ss[role+'_damaged']+=not correct(after)
                        if role=='trap'and not live and correct(before):ss['nonTSP_trap_damaged']+=not correct(after)
                v=stats['validation'];passes=v['TSP_corrected']>0 and v['control_damaged']==0 and v['counterfactual_damaged']==0 and v['correct_net']>=0 and v['counterfactual_correct_baseline']>=2
                trial=dict(cfg,stats={s:dict(vv)for s,vv in stats.items()},passes=bool(passes));trials.append(trial);append(out/'validation_trials.jsonl',trial);status('generated_validation',model=key,family=family,config=cfg['id'],passes=bool(passes))
            accepted=sorted([c for c in trials if c['family']==family and c['passes']],key=lambda c:(-c['stats']['validation']['correct_net'],-c['stats']['validation']['TSP_corrected'],c['dose'],len(c['feature_ids']),c['layer'],c['id']))
            if accepted:
                c=accepted[0];selected.append(c);np.save(out/(c['id']+'_frozen_vector.npy'),vectors[c['id']]);np.save(out/(c['id']+'_raw_mean.npy'),raw_means[(family,c['layer'])])
                c['frozen_vector_file']=c['id']+'_frozen_vector.npy';c['raw_mean_file']=c['id']+'_raw_mean.npy'
                c['frozen_vector_sha256']=sha(out/(c['id']+'_frozen_vector.npy'));c['raw_mean_sha256']=sha(out/(c['id']+'_raw_mean.npy'))
        # Selected-policy diagnostics use stored train residual arithmetic only.
        # They quantify BF16 rounding and SAE non-orthogonality without changing
        # any policy-selection criterion or reading validation/holdout activations.
        for cfg in selected:
            cp=frozen['checkpoints'][cfg['checkpoint_id']]
            p=Path(hf_hub_download(cp['repo_id'],cp['filename'],revision=cp['revision'],local_dir=ROOT/'private_SAEs'/cp['checkpoint_id']));assert sha(p)==cp['checkpoint_sha256']
            saved=torch.load(p,map_location='cpu',mmap=True,weights_only=True);we=saved['W_enc'].to('cuda:0');be=saved['b_enc'].to('cuda:0')
            # Seal random-SAE controls from the SAME checkpoint before holdout.
            # Fixed randomIDs receive the selected signed coefficient magnitudes;
            # final decoded directions match the primary requested residual norm.
            cfg['random_SAE_controls']=[];pool=np.setdiff1d(np.arange(cp['d_sae']),np.asarray(cfg['feature_ids']),assume_unique=True)
            coefficient=np.asarray(cfg['natural_weights'],dtype='float32')*cfg['dose'];targetnorm=float(np.linalg.norm(vectors[cfg['id']]))
            for seed in(1115,2115,3115):
                ids=np.random.default_rng(seed).choice(pool,size=len(coefficient),replace=False);control=saved['W_dec'][:,ids].float().numpy()@coefficient;norm=float(np.linalg.norm(control));assert norm>0 and np.isfinite(norm)
                scale=targetnorm/norm;control=(control*scale).astype('float32');filename=cfg['id']+f'_randomSAE_{seed}.npy';np.save(out/filename,control)
                cfg['random_SAE_controls'].append({'seed':seed,'checkpoint_id':cfg['checkpoint_id'],'feature_ids':[int(j)for j in ids],'selected_features_excluded':True,'initial_signed_coefficients':coefficient.tolist(),'norm_scaling_factor':scale,'final_decoder_coefficients':(coefficient*scale).tolist(),'vector_file':filename,'vector_sha256':sha(out/filename),'requested_vector_norm':float(np.linalg.norm(control)),'rule':'kdistinctnonselectedsamecheckpointIDs; selecteddose*signednaturalcoefficients; normmatchprimaryvector','uses_holdout':False})
            def code(hidden):
                vv,ii=E.stable_positive_topk(torch.relu(hidden[None]@we.T+be),cp['top_k']);z=torch.zeros(cp['d_sae'],device='cuda:0');ok=ii[0]>=0;z[ii[0][ok]]=vv[0][ok];return z
            for w in screen_worlds[cfg['family']]:
                cid=case_lookup[w['world_id']]['trap'];before=torch.as_tensor(h(cid,cfg['layer']),device='cuda:0');requested=torch.as_tensor(vectors[cfg['id']],device='cuda:0');after=(before+requested).to(torch.bfloat16).float();achieved=after-before
                zb=code(before);za=code(after);change=za-zb;targets=cfg['feature_ids'];targetmask=torch.zeros(cp['d_sae'],dtype=torch.bool,device='cuda:0');targetmask[targets]=True
                diagnostic={'config_id':cfg['id'],'checkpoint_id':cfg['checkpoint_id'],'case_id':cid,'world_id':w['world_id'],'context':w['context_family_id'],'source':'stored_train_hT_arithmetic_sameBF16formula_as_hook; notruntimeeditedtensorcapture','requested_vector_norm':float(requested.norm()),'achieved_BF16_delta_norm':float(achieved.norm()),'requested_fraction_of_hidden':float(requested.norm()/before.norm()),'achieved_fraction_of_hidden':float(achieved.norm()/before.norm()),'rounding_error_relative_to_requested':float((achieved-requested).norm()/requested.norm()),'target_features':[{'feature_id':j,'intended_decoder_coefficient':cfg['dose']*weight,'encoded_before':float(zb[j]),'encoded_after':float(za[j]),'achieved_encoded_delta':float(change[j])}for j,weight in zip(targets,cfg['natural_weights'])],'latent_L0_before':int((zb!=0).sum()),'latent_L0_after':int((za!=0).sum()),'changed_target_count':int((change[targetmask]!=0).sum()),'changed_off_target_count':int((change[~targetmask]!=0).sum()),'off_target_delta_L2':float(change[~targetmask].norm()),'total_latent_delta_L2':float(change.norm()),'not_used_for_selection':True}
                append(out/'selected_BF16_reencoding_diagnostics.jsonl',diagnostic)
            del saved;we=be=None;gc.collect();torch.cuda.empty_cache()
        policy={'model':key,'identity':not selected,'selected':selected,'eligible_types':eligible,'baseline_sha256':sha(baseline_dir/'baseline.jsonl'),'uses_holdout':False,'pilot_used':False,'causal_layers_tested':list(range(len(n.blocks))),'SAE_checkpoints_encoded':cpids,'observed_layers':len(n.blocks),'sequence_score_termination_receipt':read(out/'EOT_receipt.json'),'causal_worker_plan_sha256':sha(ROOT/'causal_worker_plan.json'),'generated_validation_count':len(generated),'CF_preservation_additional_gate':'At least2baselinecorrectvalidationCF outputs; avoidsvacuouszero-damagepass.'}
        dump(out/'frozen_policy.json',policy);policies[key]=policy;n.close();status('policy_frozen',model=key,identity=not selected)
    joint={'policies':policies,'model_policy_hashes':{k:sha(ROOT/'causal'/k/'frozen_policy.json')for k in policies},'strict_baseline_plan_sha256':sha(ROOT/'baseline_plan.json'),'uses_holdout':False,'holdout_generation_authorized':False,'all_selection_complete':True}
    dump(ROOT/'causal/joint_frozen_policy.json',joint);status('joint_policy_frozen',joint_sha256=sha(ROOT/'causal/joint_frozen_policy.json'),holdout_generation_authorized=False)
if __name__=='__main__':
    try:main()
    except Exception as e:dump(ROOT/'causal_error.json',{'error':type(e).__name__,'message':str(e),'traceback':traceback.format_exc()});raise
