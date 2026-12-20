"""Frozen decoder-feature steering with full-answer safety and matched controls."""
import collections,gc,hashlib,importlib.metadata,json,os,shutil,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
import native_helpers as H
sha=H.sha;load=H.load;dump=H.dump;append=H.append;seed=H.seed


def run_model(key,plan,meta,bank,vectors,cases_all):
    import numpy as np
    import torch,transformers
    from huggingface_hub import snapshot_download,hf_hub_download
    from scripts import ct_or_observed_runner_20261108 as grader
    import official_encoder as E
    out=ROOT/'runs'/key;out.mkdir(parents=True,exist_ok=True)
    assert not(out/'baseline.jsonl').exists(),'Inspect incomplete generation before resuming'
    cfg=plan['models'][key];mc=ROOT/'private_models'/key
    def status(stage,**kw):dump(ROOT/'status.json',dict(model=key,stage=stage,**kw))
    status('model_download')
    snap=Path(snapshot_download(cfg['id'],revision=cfg['revision'],cache_dir=mc,allow_patterns=['*.json','*.safetensors','*.jinja','*.txt','*.model']))
    assert snap.name==cfg['revision']and sha(snap/'config.json')==cfg['config_sha256']
    for s in cfg['shards']:assert sha(snap/s['path'])==s['sha256']
    model=transformers.AutoModelForImageTextToText.from_pretrained(snap,local_files_only=True,dtype=torch.bfloat16,device_map='cuda:0',attn_implementation='sdpa').eval()
    assert all(p.device.type=='cuda'and p.dtype==torch.bfloat16 for p in model.parameters())
    tokenizer=transformers.AutoTokenizer.from_pretrained(snap,local_files_only=True,use_fast=True)
    blocks=model.model.language_model.layers
    prompts=load(ROOT/'inputs'/key/'prompts.json');cases={c['case_id']:c for c in cases_all if c['model_key']==key}
    for cid,c in cases.items():
        text=tokenizer.apply_chat_template([{'role':'system','content':plan['system']},{'role':'user','content':c['question']}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        assert text==prompts[cid]['text']and tokenizer.encode(text,add_special_tokens=False)==prompts[cid]['input_ids']
    dump(out/'model_receipt.json',{'model_id':cfg['id'],'revision':cfg['revision'],'GPU':torch.cuda.get_device_name(0),'GPU_bytes':torch.cuda.get_device_properties(0).total_memory,
        'BF16_unquantized':True,'CPU_offload':False,'TF32':False,'enable_thinking':False,'do_sample':False,'batch_size':1,
        'packages':{n:importlib.metadata.version(n)for n in('torch','transformers','accelerate','huggingface-hub','numpy')},'worker_sha256':sha(__file__),'plan_sha256':sha(ROOT/'plan.json')})
    local_configs=[c for c in bank['configs']if c['model_key']==key]
    checkpoints={i:cp for i,cp in bank['checkpoints'].items()if cp['model_key']==key}
    saes={}
    for ident,cp in checkpoints.items():
        status('SAE_download',checkpoint=ident)
        folder=ROOT/'private_SAEs'/ident
        p=Path(hf_hub_download(cp['repo_id'],cp['filename'],revision=cp['revision'],local_dir=folder))
        assert p.stat().st_size==cp['bytes']and sha(p)==cp['checkpoint_sha256']
        saved=torch.load(p,map_location='cpu',weights_only=True,mmap=True)
        assert tuple(saved['W_enc'].shape)==(cp['d_sae'],cfg['hidden_size'])and tuple(saved['W_dec'].shape)==(cfg['hidden_size'],cp['d_sae'])
        saes[ident]={'W_enc':saved['W_enc'].to('cuda:0'),'b_enc':saved['b_enc'].to('cuda:0'),'W_dec':saved['W_dec'],'b_dec':saved['b_dec'].to('cuda:0'),'cp':cp}
        for c in[c for c in local_configs if c['checkpoint_id']==ident]:
            v=sum(f['weight']*saved['W_dec'][:,f['feature_id']].float().numpy()for f in c['features']);v=v/np.linalg.norm(v)
            assert np.allclose(v,vectors[c['id']],rtol=1e-5,atol=1e-6)
    stop=set()
    for s in(tokenizer.eos_token_id,model.generation_config.eos_token_id):stop.update(s if isinstance(s,list)else[s])
    stop=sorted(x for x in stop if type(x)is int)
    think={tokenizer.convert_tokens_to_ids(t)for t in('<think>','</think>')};drop=(set(tokenizer.all_special_ids)|set(stop))-think
    generations=0;probes=0;baseline={};state_audits=[]
    source={r['case_id']:r for r in map(json.loads,(ROOT/'inputs'/key/'baseline.jsonl').read_text().splitlines())}
    with np.load(ROOT/'inputs'/key/'baseline_states.npz')as z:source_states={n:z[n]for n in z.files}
    def encode(h,s):
        with torch.autocast(device_type='cuda',enabled=False):
            values,ids=E.stable_positive_topk(torch.relu(h[None]@s['W_enc'].T+s['b_enc']),s['cp']['top_k'])
        ids=ids[0];values=values[0];z=torch.zeros(s['cp']['d_sae'],device='cuda:0');ok=ids>=0;z[ids[ok]]=values[ok]
        return z,ids,values
    def reconstruct(h,s):
        z,ids,values=encode(h,s);ok=ids>=0;ix=ids[ok].cpu()
        dec=s['W_dec'][:,ix].to('cuda:0')
        return dec@values[ok]+s['b_dec']
    def operation(c,alpha,kind,vec,diag,readback=True):
        s=saes[c['checkpoint_id']];fids=[f['feature_id']for f in c['features']]
        v=torch.from_numpy(np.asarray(vec,dtype='float32')).to('cuda:0')if vec is not None else None
        def apply(before):
            if kind in('reconstruction_only','identity'):
                rec=reconstruct(before,s);after=rec if kind=='reconstruction_only'else rec+(before-rec)
                requested=float((after-before).norm())
            else:after=before+alpha*before.norm()*v;requested=alpha*float(before.norm())
            actual=after.to(torch.bfloat16).float()
            if not readback:
                diag.update(readback_unavailable_reason='Legacy raw intervention uses a different layer or token than this SAE',requested_delta_norm=requested)
                return actual
            zb,ib,vb=encode(before,s);za,ia,va=encode(actual,s)
            bset=set(ib[ib>=0].tolist());aset=set(ia[ia>=0].tolist());nz=(zb!=za)
            diag.update(SAE_checkpoint=c['checkpoint_id'],feature_ids=fids,features_before=zb[fids].tolist(),features_after=za[fids].tolist(),
                feature_changed_count=int(nz.sum()),off_target_changed_count=int(nz.sum())-sum(bool(nz[j])for j in fids),
                active_Jaccard=len(bset&aset)/max(1,len(bset|aset)),latent_delta_norm=float((za-zb).norm()),
                requested_delta_norm=requested,requested_fraction=alpha,actual_fraction=float((actual-before).norm()/before.norm()),
                raw_reconstruction_error_preserved=kind!='reconstruction_only')
            if kind=='identity':assert torch.equal(actual,before)
            return actual
        return apply
    def generate(cid,c=None,alpha=None,kind='steer',vec=None,probe=False,capture=False,site=None):
        nonlocal generations,probes
        p=prompts[cid];handles=[];diag={}
        if capture:
            for l in sorted({x['layer']for x in local_configs}):
                def cap(module,inputs,output,index=l):
                    if'capture_'+str(index)in diag:return
                    h=output if isinstance(output,torch.Tensor)else output[0]
                    h=h[0,p['positions'][0]].detach().float().cpu().numpy()
                    old=(source_states[cid][index,0].astype('uint32')<<16).view('float32')
                    state_audits.append({'case_id':cid,'layer':index,'max_abs_diff':float(np.max(np.abs(h-old))),'bit_exact':bool(np.array_equal(h,old))})
                    diag['capture_'+str(index)]=True
                handles.append(blocks[l].register_forward_hook(cap))
        if c is not None:
            selected_site=site if site is not None else(c['layer'],0)
            l,a=selected_site
            handles.append(blocks[l].register_forward_hook(H.prefill_editor(p['positions'][a],len(p['input_ids']),operation(c,alpha,kind,vec,diag,(l,a)==(c['layer'],0)),diag)))
        x=torch.tensor([p['input_ids']],device='cuda:0');start=time.monotonic()
        try:
            with torch.inference_mode():
                g=model.generate(input_ids=x,attention_mask=torch.ones_like(x),do_sample=False,num_beams=1,max_new_tokens=1 if probe else 64,
                    use_cache=True,past_key_values=None,eos_token_id=stop,pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                    repetition_penalty=1.,return_dict_in_generate=True,output_scores=probe)
            ids=g.sequences[0,len(p['input_ids']):].tolist()
            if probe:
                probes+=1;spec=cases[cid]['answer_spec']
                def first(role):return{tokenizer.encode(a,add_special_tokens=False)[0]for a in spec[role]['aliases']if a and tokenizer.encode(a,add_special_tokens=False)}
                gg,ll=first('gold'),first('lure');common=gg&ll;gg-=common;ll-=common
                logits=g.scores[0][0].float()
                margin=float(torch.logsumexp(logits[sorted(gg)],0)-torch.logsumexp(logits[sorted(ll)],0))if gg and ll else None
                return{'margin':margin,'first_token':ids,'edit':diag}
            generations+=1;assert generations<=plan['max_generations_per_model']
            response=tokenizer.decode([i for i in ids if i not in drop],skip_special_tokens=False,clean_up_tokenization_spaces=False)
            ended=bool(ids and ids[-1]in stop);truncated=len(ids)>=64 and not ended
            evidence={'reasoning_tokens':0,'trace_fields':[],'visible_thinking_tags':'<think>'in response or'</think>'in response}
            grade=H.map_counterfactual_grade(cases[cid],grader.grade(cases[cid],response,'length'if truncated else'stop',evidence))
            row={'case_id':cid,'model_key':key,'family':cases[cid]['family'],'role':cases[cid]['role'],'response':response,'generated_ids':ids,
                'grade':grade,'valid':bool(response.strip())and not truncated and not evidence['visible_thinking_tags'],'truncated':truncated,
                'elapsed_seconds':time.monotonic()-start,'edit':diag,'analysis_split':cases[cid]['analysis_split']}
            if c is not None:assert diag['prefill_edits']==1
            if generations%10==0:status('generating',full_generations=generations,probes=probes,last_case=cid)
            return row
        finally:
            for h in handles:h.remove()
    def correct(r):return r['valid']and r['grade']['outcome']=='correct'
    status('baseline',expected=len(cases))
    for cid in cases:
        row=generate(cid,capture=True);baseline[cid]=row;append(out/'baseline.jsonl',row)
    dump(out/'state_equivalence.json',{'rows':state_audits,'response_exact':sum(baseline[cid]['generated_ids']==source[cid]['generated_ids']for cid in cases),'n':len(cases)})
    ww=[];rv=[]
    for w in meta['worlds']:
        cc=w['case_ids'];live=correct(baseline[cc['control']])and baseline[cc['trap']]['valid']and baseline[cc['trap']]['grade']['outcome']=='lure'
        rv.append(dict(w,fresh_native_TSP=live))
        if w['native_TSP']and live:ww.append(w)
    dump(out/'revalidation.json',{'worlds':rv,'fresh_native_TSP':len(ww),'source_native_TSP':sum(w['native_TSP']for w in meta['worlds'])})
    # Zero-change identity through the actual reconstruction/error arithmetic.
    for ident in checkpoints:
        c=next(x for x in local_configs if x['checkpoint_id']==ident);w=next(w for w in meta['worlds']if w['family']==c['family'])
        cid=w['case_ids']['trap'];row=generate(cid,c,kind='identity')
        assert row['generated_ids']==baseline[cid]['generated_ids'];append(out/'identity.jsonl',row)
    selected=[];train_results=[]
    groups=collections.defaultdict(list)
    for c in local_configs:groups[(c['family'],c['top_k'],c['mode'])].append(c)
    for (family,k,mode),ccfg in sorted(groups.items()):
        train=[w for w in ww if w['family']==family and w['analysis_split']=='discovery']
        if len(train)<plan['min_discovery']:continue
        small=sorted(train,key=lambda w:seed(key+'|'+w['world_id']))[:plan['probe_cases']]
        bm={w['world_id']:generate(w['case_ids']['trap'],probe=True)['margin']for w in small}
        scores=[]
        for c in ccfg:
            for alpha in plan['fractions']:
                gain=[]
                for w in small:
                    rr=generate(w['case_ids']['trap'],c,alpha,vec=vectors[c['id']],probe=True)
                    if rr['margin']is not None and bm[w['world_id']]is not None:gain.append(rr['margin']-bm[w['world_id']])
                score=float(np.mean(gain))if gain else -1e30
                scores.append({'config_id':c['id'],'alpha':alpha,'score':score,'probe_n':len(gain)})
        scores.sort(key=lambda x:(-x['score'],x['alpha'],x['config_id']))
        for trial in scores[:plan['full_candidates_per_group']]:
            c=next(c for c in ccfg if c['id']==trial['config_id']);stats=collections.Counter()
            for w in train:
                for role,cid in w['case_ids'].items():
                    r=generate(cid,c,trial['alpha'],vec=vectors[c['id']]);r.update(stage='discovery',config_id=c['id'],alpha=trial['alpha'],world_id=w['world_id'])
                    append(out/'discovery.jsonl',r)
                    if role=='trap':stats['corrected']+=correct(r)
                    elif correct(baseline[cid]):stats[role+'_damaged']+=not correct(r)
            trial.update(stats,net=stats['corrected']-stats['control_damaged']-stats['counterfactual_damaged'],family=family,top_k=k,mode=mode)
            train_results.append(trial)
        trials=[t for t in train_results if(t['family'],t['top_k'],t['mode'])==(family,k,mode)]
        trials.sort(key=lambda t:(-t['net'],-t.get('corrected',0),t['alpha'],t['config_id']))
        selected.append(dict(trials[0],positive_discovery_net=trials[0]['net']>0))
        dump(out/'discovery_selection_progress.json',{'selected':selected,'all_trials':train_results,'probe_scores_last_group':scores})
    dump(out/'frozen_selection.json',{'selected':selected,'all_trials':train_results,'uses_evaluation':False})
    frozen_sha=sha(out/'frozen_selection.json')
    best={}
    for family in sorted({p['family']for p in selected}):
        pp=sorted([p for p in selected if p['family']==family],key=lambda p:(-p['net'],-p.get('corrected',0),p['alpha'],p['config_id']))
        best[family]={'overall':pp[0]}
        for modeclass in('single','multi'):
            qq=[p for p in pp if p['mode'].startswith(modeclass)]
            if qq:best[family][modeclass]=qq[0]
    dump(out/'best_policies.json',{'policies':best,'selection_sha256':frozen_sha,'uses_evaluation':False})
    def eval_run(w,c,alpha,kind,vec,condition,policy,**kw):
        for role,cid in w['case_ids'].items():
            r=generate(cid,c,alpha,kind,vec,site=kw.get('site'));r.update(stage='evaluation',condition=condition,policy=policy,config_id=c['id'],
                alpha=alpha,world_id=w['world_id'],selection_sha256=frozen_sha,**kw);append(out/'evaluation.jsonl',r)
    for policy in selected:
        c=next(c for c in local_configs if c['id']==policy['config_id'])
        for w in[w for w in ww if w['family']==c['family']and w['analysis_split']=='evaluation']:
            eval_run(w,c,policy['alpha'],'steer',vectors[c['id']],'SAE_'+c['mode'],f'k{c["top_k"]}_{c["mode"]}')
    # Select a best global SAE policy/type from discovery only, and matched controls.
    for family,policies in best.items():
        policy=policies['overall'];c=next(c for c in local_configs if c['id']==policy['config_id']);alpha=policy['alpha'];v=vectors[c['id']]
        s=saes[c['checkpoint_id']];rng=np.random.default_rng(seed('random-features|'+c['id']))
        controls=[('raw_same_site',vectors[c['raw_same_site_vector']],None),('SAE_negative',-v,None),('reconstruction_only',None,None)]
        for rseed in plan['seeds']:
            controls.append(('random_direction',H.orthogonal_unit(v,seed(c['id']+'|'+str(rseed))),rseed))
            excluded={f['feature_id']for f in c['features']};ids=[]
            while len(ids)<len(c['features']):
                fid=int(rng.integers(s['cp']['d_sae']))
                if fid not in excluded and fid not in ids:ids.append(fid)
            random_vec=sum(f['weight']*s['W_dec'][:,fid].float().numpy()for f,fid in zip(c['features'],ids));random_vec/=np.linalg.norm(random_vec)
            controls.append(('random_feature',random_vec.astype('float32'),rseed))
            append(out/'random_feature_groups.jsonl',{'family':family,'config_id':c['id'],'seed':rseed,'feature_ids':ids})
        legacy=bank['legacy'][key].get(family,{}).get('steering')
        for w in[w for w in ww if w['family']==family and w['analysis_split']=='evaluation']:
            for condition,cv,rseed in controls:
                eval_run(w,c,alpha,'reconstruction_only'if condition=='reconstruction_only'else'steer',cv,condition,'best_overall',random_seed=rseed)
            if legacy:
                eval_run(w,c,legacy['fraction'],'steer',vectors[f'legacy_{key}_{family}'],'legacy_raw','best_overall',site=legacy['site'])
    artifacts={p.name:{'bytes':p.stat().st_size,'sha256':sha(p)}for p in out.iterdir()if p.is_file()}
    dump(out/'complete.json',{'complete':True,'model_key':key,'generations':generations,'probes':probes,'fresh_native_TSP':len(ww),'artifacts':artifacts})
    s=None
    model=blocks=saes=None;del saved;gc.collect();torch.cuda.empty_cache()
    for path,root in((mc,ROOT/'private_models'),*((ROOT/'private_SAEs'/i,ROOT/'private_SAEs')for i in checkpoints)):
        target=path.resolve();base=root.resolve();assert target.is_relative_to(base)and target!=base
        shutil.rmtree(target)
    status('model_complete',full_generations=generations,probes=probes)


def main():
    plan=load(ROOT/'plan.json');assert sha(__file__)==plan['worker_sha256']and sha(ROOT/'native_helpers.py')==plan['native_helpers_sha256']and sha(ROOT/'official_encoder.py')==plan['official_encoder_sha256']
    for n,h in plan['source_sha256'].items():assert sha(ROOT/n)==h
    for name in('cases','metadata','candidates','vectors'):assert sha(ROOT/(name+('.npz'if name=='vectors'else'.json')))==plan[name+'_sha256']
    dump(ROOT/'status.json',{'stage':'installing'})
    p=subprocess.run([sys.executable,'-m','pip','install','--quiet',*[f'{k}=={v}'for k,v in plan['software'].items()]],capture_output=True,text=True)
    if p.returncode:raise RuntimeError('Install failed: '+p.stderr[-1000:])
    os.environ['HF_HUB_DISABLE_PROGRESS_BARS']='1';os.environ['HF_HUB_DISABLE_TELEMETRY']='1'
    import numpy as np,torch
    torch.set_grad_enabled(False);torch.set_num_threads(4);torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.set_float32_matmul_precision('highest')
    meta=load(ROOT/'metadata.json')['models'];bank=load(ROOT/'candidates.json');cases=load(ROOT/'cases.json')['cases']
    with np.load(ROOT/'vectors.npz')as z:vectors={n:z[n]for n in z.files}
    memory=torch.cuda.get_device_properties(0).total_memory;blocked={}
    for key in plan['model_order']:
        needed=sum(s['size']for s in plan['models'][key]['shards'])+sum(cp['bytes']/2 for cp in bank['checkpoints'].values()if cp['model_key']==key)+3*1024**3
        if needed>memory:
            blocked[key]={'reason':'GPU memory insufficient for pinned BF16 model+SAE encoders+3GiB working reserve','required_bytes_estimate':needed,'GPU_bytes':memory};dump(ROOT/'hardware_blocked.json',blocked);continue
        if(ROOT/'runs'/key/'complete.json').exists():continue
        run_model(key,plan,meta[key],bank,vectors,cases)
    done=[k for k in plan['model_order']if(ROOT/'runs'/k/'complete.json').exists()]
    dump(ROOT/'complete.json',{'complete_available_models':True,'models':done,'hardware_blocked':blocked,'all_four_complete':len(done)==4})
    dump(ROOT/'status.json',{'stage':'complete_available_models','models':done,'hardware_blocked':list(blocked)})


if __name__=='__main__':
    try:main()
    except Exception as e:dump(ROOT/'error.json',{'type':type(e).__name__,'message':str(e)[:1500]});raise
