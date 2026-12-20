"""27B SAE-code oracle diagnosis and discovery-selected natural-dose steering."""
import collections,gc,hashlib,importlib.metadata,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
import native_helpers as H
load=H.load;dump=H.dump;append=H.append;sha=H.sha

def main():
    plan=load(ROOT/'plan.json')
    assert sha(__file__)==plan['worker_sha256']
    assert sha(ROOT/'native_helpers.py')==plan['helper_sha256'] and sha(ROOT/'official_encoder.py')==plan['encoder_sha256']
    for n,h in{**plan['input_hashes'],**plan['sources']}.items():assert sha(ROOT/n)==h
    def status(stage,**kw):dump(ROOT/'status.json',dict(stage=stage,**kw))
    status('installing')
    p=subprocess.run([sys.executable,'-m','pip','install','--quiet',*[f'{k}=={v}'for k,v in plan['software'].items()]],capture_output=True,text=True)
    if p.returncode:raise RuntimeError(p.stderr[-1000:])
    os.environ['HF_HUB_DISABLE_PROGRESS_BARS']='1';os.environ['HF_HUB_DISABLE_TELEMETRY']='1'
    import numpy as np,torch,transformers
    from huggingface_hub import snapshot_download,hf_hub_download
    from scripts import ct_or_observed_runner_20261108 as grader
    import official_encoder as E
    torch.set_grad_enabled(False);torch.set_num_threads(4);torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.set_float32_matmul_precision('highest')
    cfg=plan['model'];memory=torch.cuda.get_device_properties(0).total_memory
    assert memory>70*1024**3,'Requires an >=80GB GPU; no silent quantization or offload'
    status('model_download')
    snap=Path(snapshot_download(cfg['id'],revision=cfg['revision'],cache_dir=ROOT/'private_model',allow_patterns=['*.json','*.safetensors','*.jinja','*.txt','*.model']))
    assert snap.name==cfg['revision']and sha(snap/'config.json')==cfg['config_sha256']
    for s in cfg['shards']:assert sha(snap/s['path'])==s['sha256']
    status('model_loading')
    model=transformers.AutoModelForImageTextToText.from_pretrained(snap,local_files_only=True,dtype=torch.bfloat16,device_map='cuda:0',attn_implementation='sdpa').eval()
    assert all(p.device.type=='cuda'and p.dtype==torch.bfloat16 for p in model.parameters())
    tokenizer=transformers.AutoTokenizer.from_pretrained(snap,local_files_only=True,use_fast=True)
    blocks=model.model.language_model.layers
    cases={c['case_id']:c for c in load(ROOT/'cases.json')['cases']};prompts=load(ROOT/'prompts.json')
    worlds=load(ROOT/'worlds.json');bank=load(ROOT/'sites.json');sites=bank['sites']
    for cid,c in cases.items():
        text=tokenizer.apply_chat_template([{'role':'system','content':plan['system']},{'role':'user','content':c['question']}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        assert text==prompts[cid]['text']and tokenizer.encode(text,add_special_tokens=False)==prompts[cid]['input_ids']
    stop=set()
    for s in(tokenizer.eos_token_id,model.generation_config.eos_token_id):stop.update(s if isinstance(s,list)else[s])
    stop=sorted(x for x in stop if type(x)is int)
    think={tokenizer.convert_tokens_to_ids(t)for t in('<think>','</think>')};drop=(set(tokenizer.all_special_ids)|set(stop))-think
    dump(ROOT/'model_receipt.json',{'model_id':cfg['id'],'revision':cfg['revision'],'GPU':torch.cuda.get_device_name(0),'GPU_bytes':memory,
        'BF16_unquantized':True,'CPU_offload':False,'enable_thinking':False,'do_sample':False,'TF32':False,
        'packages':{n:importlib.metadata.version(n)for n in('torch','transformers','accelerate','huggingface-hub','numpy')},'plan_sha256':sha(ROOT/'plan.json')})
    out=ROOT/'run';out.mkdir(exist_ok=True);assert not(out/'baseline.jsonl').exists()
    states={};baseline={};counts=collections.Counter();active=None;sae=None
    def encode(h,s):
        with torch.autocast(device_type='cuda',enabled=False):
            vv,ii=E.stable_positive_topk(torch.relu(h.float()[None]@s['W_enc'].T+s['b_enc']),s['cp']['top_k'])
        z=torch.zeros(s['cp']['d_sae'],device='cuda:0');ok=ii[0]>=0;z[ii[0][ok]]=vv[0][ok]
        return z
    def get_sae(ident):
        nonlocal active,sae
        if active==ident:return sae
        if sae is not None:
            del sae;sae=None;gc.collect();torch.cuda.empty_cache()
        cp=bank['checkpoints'][ident];status('SAE_download',checkpoint=ident,**counts)
        p=Path(hf_hub_download(cp['repo_id'],cp['filename'],revision=cp['revision'],local_dir=ROOT/'private_SAEs'/ident))
        assert p.stat().st_size==cp['bytes']and sha(p)==cp['checkpoint_sha256']
        saved=torch.load(p,map_location='cpu',mmap=True,weights_only=True)
        sae={'W_enc':saved['W_enc'].to('cuda:0'),'b_enc':saved['b_enc'].to('cuda:0'),'W_dec':saved['W_dec'],'b_dec':saved['b_dec'].to('cuda:0'),'cp':cp}
        active=ident;return sae
    def latent_delta(s,ids,weights):
        return s['W_dec'][:,np.asarray(ids,dtype='int64')].float().numpy()@np.asarray(weights,dtype='float32')
    def generate(cid,site=None,delta=None,probe=False,capture=False,fids=None):
        p=prompts[cid];diag={};handles=[];captured={}
        if capture:
            for layer,b in enumerate(blocks):
                def cap(module,inputs,output,l=layer):
                    if l in captured:return
                    h=output if isinstance(output,torch.Tensor)else output[0]
                    captured[l]=h[0,p['positions']].detach().to(torch.bfloat16).view(torch.uint16).cpu().numpy()
                handles.append(b.register_forward_hook(cap))
        if site is not None:
            v=torch.from_numpy(np.asarray(delta,dtype='float32')).to('cuda:0');s=get_sae(site['checkpoint_id'])
            def edit(before):
                actual=(before+v).to(torch.bfloat16).float()
                if not probe:
                    zb=encode(before,s);za=encode(actual,s);ids=fids or[]
                    diag.update(feature_ids=ids,features_before=zb[ids].tolist(),features_after=za[ids].tolist(),
                        latent_changed=int((zb!=za).sum()),off_target_changed=int((zb!=za).sum())-sum(bool(zb[i]!=za[i])for i in ids),
                        fraction=float((actual-before).norm()/before.norm()),original_error_retained_additively=True)
                return actual
            handles.append(blocks[site['layer']].register_forward_hook(H.prefill_editor(p['positions'][site['anchor']],len(p['input_ids']),edit,diag)))
        x=torch.tensor([p['input_ids']],device='cuda:0');start=time.monotonic()
        try:
            with torch.inference_mode():
                g=model.generate(input_ids=x,attention_mask=torch.ones_like(x),do_sample=False,num_beams=1,max_new_tokens=1 if probe else 64,
                    use_cache=True,past_key_values=None,eos_token_id=stop,pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                    repetition_penalty=1.,return_dict_in_generate=True,output_scores=probe)
            ids=g.sequences[0,len(p['input_ids']):].tolist()
            if site is not None:assert diag['prefill_edits']==1
            if probe:
                counts['probes']+=1;spec=cases[cid]['answer_spec']
                def first(role):return{tokenizer.encode(a,add_special_tokens=False)[0]for a in spec[role]['aliases']if a and tokenizer.encode(a,add_special_tokens=False)}
                gg,ll=first('gold'),first('lure');common=gg&ll;gg-=common;ll-=common
                logits=g.scores[0][0].float();margin=float(torch.logsumexp(logits[sorted(gg)],0)-torch.logsumexp(logits[sorted(ll)],0))if gg and ll else None
                return{'margin':margin,'generated_ids':ids,'edit':diag}
            counts['generations']+=1;assert counts['generations']<=plan['max_generations']
            response=tokenizer.decode([i for i in ids if i not in drop],skip_special_tokens=False,clean_up_tokenization_spaces=False)
            truncated=len(ids)>=64 and not(ids and ids[-1]in stop)
            evidence={'reasoning_tokens':0,'trace_fields':[],'visible_thinking_tags':'<think>'in response or'</think>'in response}
            grade=H.map_counterfactual_grade(cases[cid],grader.grade(cases[cid],response,'length'if truncated else'stop',evidence))
            row={'case_id':cid,'family':cases[cid]['family'],'role':cases[cid]['role'],'analysis_split':cases[cid]['analysis_split'],'response':response,
                'generated_ids':ids,'grade':grade,'valid':bool(response.strip())and not truncated and not evidence['visible_thinking_tags'],
                'truncated':truncated,'edit':diag,'elapsed_seconds':time.monotonic()-start}
            if capture:states[cid]=np.stack([captured[l]for l in range(len(blocks))])
            if counts['generations']%10==0:status('generating',**counts)
            return row
        finally:
            for h in handles:h.remove()
    def correct(r):return r['valid']and r['grade']['outcome']=='correct'
    status('baseline',expected=len(cases))
    for cid in cases:
        r=generate(cid,capture=True);baseline[cid]=r;append(out/'baseline.jsonl',r)
    np.savez_compressed(out/'baseline_states.npz',**states)
    def state(cid,site):return(states[cid][site['layer'],site['anchor']].astype('uint32')<<16).view('float32')
    fresh=[];revalidation=[]
    for w in worlds:
        cc=w['case_ids'];live=correct(baseline[cc['control']])and baseline[cc['trap']]['valid']and baseline[cc['trap']]['grade']['outcome']=='lure'
        revalidation.append(dict(w,fresh_TSP=live))
        if live:fresh.append(w)
    dump(out/'revalidation.json',revalidation)
    baseprobe={w['case_ids']['trap']:generate(w['case_ids']['trap'],probe=True)['margin']for w in fresh if w['analysis_split']=='discovery'}
    trial_vectors={};trials=[];allconfigs=[]
    # Per-site diagnostic and output-impact ranking; all selection is discovery-only.
    for site in sites:
        s=get_sae(site['checkpoint_id']);ww=[w for w in fresh if w['family']==site['family']]
        train=[w for w in ww if w['analysis_split']=='discovery'];assert len(train)>=3
        zs={cid:encode(torch.from_numpy(state(cid,site)).to('cuda:0'),s).cpu().numpy()for w in ww for cid in w['case_ids'].values()}
        deltas=np.stack([zs[w['case_ids']['control']]-zs[w['case_ids']['trap']]for w in train])
        mean=deltas.mean(0);support=np.flatnonzero(mean)
        norms=np.linalg.norm(s['W_dec'][:,support].float().numpy(),axis=0)
        shortlist=support[np.argsort(-np.abs(mean[support])*norms,kind='stable')[:plan['candidate_pool']]]
        status('oracle_diagnostic',site=site['id'],worlds=len(ww),**counts)
        for w in ww:
            cid=w['case_ids']['trap'];cc=w['case_ids']['control'];zd=zs[cc]-zs[cid];ids=np.flatnonzero(zd)
            raw=state(cc,site)-state(cid,site);full=latent_delta(s,ids,zd[ids]);ordered=ids[np.argsort(-np.abs(zd[ids])*np.linalg.norm(s['W_dec'][:,ids].float().numpy(),axis=0),kind='stable')]
            operations=[('oracle_raw',raw,[]),('oracle_SAE_full',full,ids.tolist()),('oracle_error_only',raw-full,[])]
            for size in plan['sparse_sizes']:
                chosen=ordered[:size];operations.append((f'oracle_SAE_top{size}',latent_delta(s,chosen,zd[chosen]),chosen.tolist()))
            operations.append(('identity',np.zeros_like(raw),[]))
            for kind,v,fids in operations:
                r=generate(cid,site,v,fids=fids);r.update(world_id=w['world_id'],condition=kind,site_id=site['id'],oracle=True)
                if kind=='identity':assert r['generated_ids']==baseline[cid]['generated_ids']
                append(out/'diagnostic.jsonl',r)
        impacts=[]
        for fid in shortlist:
            v=latent_delta(s,[fid],[.25*mean[fid]]);gain=[]
            for w in train:
                cid=w['case_ids']['trap'];r=generate(cid,site,v,probe=True)
                if r['margin']is not None and baseprobe[cid]is not None:gain.append(r['margin']-baseprobe[cid])
            impacts.append({'feature_id':int(fid),'natural_weight':float(mean[fid]),'probe_gain':float(np.mean(gain))if gain else -1e30,'n':len(gain)})
        impacts.sort(key=lambda r:(-r['probe_gain'],r['feature_id']))
        append(out/'feature_impacts.jsonl',{'site_id':site['id'],'uses_evaluation':False,'features':impacts})
        for size in plan['steering_sizes']:
            chosen=impacts[:size];fids=[f['feature_id']for f in chosen];weights=[f['natural_weight']for f in chosen]
            v=latent_delta(s,fids,weights)
            for fraction in plan['fractions']:
                ident=f'{site["id"]}_n{size}_f{fraction}';cv=fraction*v;gain=[]
                for w in train:
                    cid=w['case_ids']['trap'];r=generate(cid,site,cv,probe=True)
                    if r['margin']is not None and baseprobe[cid]is not None:gain.append(r['margin']-baseprobe[cid])
                config={'id':ident,'site_id':site['id'],'family':site['family'],'feature_ids':fids,'natural_weights':weights,'fraction':fraction,'size':len(fids),
                    'probe_gain':float(np.mean(gain))if gain else -1e30,'uses_evaluation':False}
                trial_vectors[ident]=cv.astype('float32');allconfigs.append(config)
        dump(out/'probe_progress.json',{'configs':allconfigs,'site_completed':site['id']})
    dump(out/'candidate_configs.json',allconfigs);np.savez_compressed(out/'candidate_vectors.npz',**trial_vectors)
    # Only the two best probe configurations/type get full C/T/CF discovery validation.
    for family in plan['families']:
        configs=sorted([c for c in allconfigs if c['family']==family],key=lambda c:(-c['probe_gain'],c['fraction'],c['size'],c['id']))[:2]
        for c in configs:
            site=next(s for s in sites if s['id']==c['site_id']);stats=collections.Counter()
            for w in[w for w in fresh if w['family']==family and w['analysis_split']=='discovery']:
                for role,cid in w['case_ids'].items():
                    r=generate(cid,site,trial_vectors[c['id']],fids=c['feature_ids']);r.update(world_id=w['world_id'],config_id=c['id'],oracle=False)
                    append(out/'discovery.jsonl',r)
                    if role=='trap':stats['corrected']+=correct(r)
                    elif correct(baseline[cid]):stats[role+'_damaged']+=not correct(r)
            trials.append(dict(c,**stats,net=stats['corrected']-stats['control_damaged']-stats['counterfactual_damaged']))
    selected=[]
    for family in plan['families']:
        pp=sorted([c for c in trials if c['family']==family],key=lambda c:(-c['net'],-c.get('corrected',0),c['fraction'],c['size'],c['id']))
        selected.append(dict(pp[0],positive_discovery_net=pp[0]['net']>0))
    dump(out/'frozen_selection.json',{'selected':selected,'trials':trials,'uses_evaluation':False});frozen=sha(out/'frozen_selection.json')
    for c in selected:
        site=next(s for s in sites if s['id']==c['site_id']);s=get_sae(site['checkpoint_id'])
        train=[w for w in fresh if w['family']==c['family']and w['analysis_split']=='discovery']
        raw=np.mean([state(w['case_ids']['control'],site)-state(w['case_ids']['trap'],site)for w in train],0)
        v=trial_vectors[c['id']];matched=raw*np.linalg.norm(v)/np.linalg.norm(raw)
        controls=[('SAE_natural',v),('raw_matched_norm',matched),('SAE_negative',-v)]
        for seed in(1114,2114,3114):controls.append((f'random_direction_{seed}',H.orthogonal_unit(v,seed)*np.linalg.norm(v)))
        for w in[w for w in fresh if w['family']==c['family']and w['analysis_split']=='evaluation']:
            for condition,cv in controls:
                for role,cid in w['case_ids'].items():
                    r=generate(cid,site,cv,fids=c['feature_ids']);r.update(world_id=w['world_id'],condition=condition,config_id=c['id'],selection_sha256=frozen,oracle=False)
                    append(out/'evaluation.jsonl',r)
    artifacts={p.name:{'bytes':p.stat().st_size,'sha256':sha(p)}for p in out.iterdir()if p.is_file()}
    dump(out/'complete.json',{'complete':True,'counts':dict(counts),'fresh_TSP':len(fresh),'artifacts':artifacts,'selection_sha256':frozen})
    status('complete',**counts)

if __name__=='__main__':
    try:main()
    except Exception as e:dump(ROOT/'error.json',{'type':type(e).__name__,'message':str(e)[:1800]});raise
