"""Separate semantic-token pilot; unchanged discovery-selected feature vectors."""
import collections,gc,hashlib,importlib.metadata,json,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
PARENT=Path('/content/ctor_sae_followup_20261114')
sys.path.insert(0,str(PARENT))
import native_helpers as H
load=H.load;dump=H.dump;append=H.append;sha=H.sha

def main():
    import numpy as np,torch,transformers
    from huggingface_hub import snapshot_download,hf_hub_download
    from scripts import ct_or_observed_runner_20261108 as grader
    import official_encoder as E
    spec=load(ROOT/'spec.json');assert sha(__file__)==spec['worker_sha256']and sha(ROOT/'annotations.json')==spec['annotations_sha256']
    assert load(PARENT/'run/complete.json')['complete']
    parent=load(PARENT/'plan.json');selection=load(PARENT/'run/frozen_selection.json');assert selection['uses_evaluation']is False
    plan=dict(spec,parent_plan_sha256=sha(PARENT/'plan.json'),parent_selection_sha256=sha(PARENT/'run/frozen_selection.json'),
        parent_complete_sha256=sha(PARENT/'run/complete.json'),uses_evaluation_for_selection=False)
    dump(ROOT/'plan.json',plan)
    def status(stage,**kw):dump(ROOT/'status.json',dict(stage=stage,**kw))
    torch.set_grad_enabled(False);torch.set_num_threads(4);torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.set_float32_matmul_precision('highest')
    os.environ['HF_HUB_DISABLE_PROGRESS_BARS']='1'
    cfg=parent['model'];status('model_loading_cached')
    snap=Path(snapshot_download(cfg['id'],revision=cfg['revision'],cache_dir=PARENT/'private_model',local_files_only=True,
        allow_patterns=['*.json','*.safetensors','*.jinja','*.txt','*.model']))
    model=transformers.AutoModelForImageTextToText.from_pretrained(snap,local_files_only=True,dtype=torch.bfloat16,device_map='cuda:0',attn_implementation='sdpa').eval()
    assert all(p.device.type=='cuda'and p.dtype==torch.bfloat16 for p in model.parameters())
    tokenizer=transformers.AutoTokenizer.from_pretrained(snap,local_files_only=True,use_fast=True);assert tokenizer.is_fast
    blocks=model.model.language_model.layers
    cases={c['case_id']:c for c in load(PARENT/'cases.json')['cases']};prompts=load(PARENT/'prompts.json');annotations=load(ROOT/'annotations.json')
    anchors=('rule_end','evidence_end');positions={};audit=[]
    for cid,c in cases.items():
        p=prompts[cid];text=p['text'];qstart=text.index(c['question']);enc=tokenizer(text,add_special_tokens=False,return_offsets_mapping=True)
        assert enc['input_ids']==p['input_ids'];positions[cid]=[]
        for anchor in anchors:
            ann=annotations[cid][anchor];end=qstart+ann['char_end']
            eligible=[i for i,(a,b)in enumerate(enc['offset_mapping'])if a<end<=b]
            assert len(eligible)==1,(cid,anchor,end,eligible)
            pos=eligible[0];a,b=enc['offset_mapping'][pos];positions[cid].append(pos)
            assert c['question'][ann['char_start']:ann['char_end']]==ann['text']
            audit.append({'case_id':cid,'anchor':anchor,'position':pos,'span':ann,'token_offset':[a,b],'token_text':text[a:b],
                'boundary_exact':b==end,'no_absolute_position_reuse':True})
    dump(ROOT/'token_alignment_audit.json',audit)
    out=ROOT/'run';out.mkdir(exist_ok=True);assert not(out/'baseline.jsonl').exists()
    stop=set()
    for x in(tokenizer.eos_token_id,model.generation_config.eos_token_id):stop.update(x if isinstance(x,list)else[x])
    stop=sorted(x for x in stop if type(x)is int)
    think={tokenizer.convert_tokens_to_ids(t)for t in('<think>','</think>')};drop=(set(tokenizer.all_special_ids)|set(stop))-think
    bank=load(PARENT/'sites.json');active=None;sae=None;counts=collections.Counter();states={}
    def get_sae(ident):
        nonlocal active,sae
        if active==ident:return sae
        if sae is not None:del sae;sae=None;gc.collect();torch.cuda.empty_cache()
        cp=bank['checkpoints'][ident]
        path=Path(hf_hub_download(cp['repo_id'],cp['filename'],revision=cp['revision'],local_dir=PARENT/'private_SAEs'/ident,local_files_only=True))
        assert sha(path)==cp['checkpoint_sha256'];saved=torch.load(path,map_location='cpu',mmap=True,weights_only=True)
        sae={'W_enc':saved['W_enc'].to('cuda:0'),'b_enc':saved['b_enc'].to('cuda:0'),'W_dec':saved['W_dec'],'cp':cp};active=ident;return sae
    def encode(h,s):
        vv,ii=E.stable_positive_topk(torch.relu(h.float()[None]@s['W_enc'].T+s['b_enc']),s['cp']['top_k'])
        z=torch.zeros(s['cp']['d_sae'],device='cuda:0');ok=ii[0]>=0;z[ii[0][ok]]=vv[0][ok];return z
    def generate(cid,site=None,delta=None,capture=False,fids=None):
        p=prompts[cid];handles=[];diag={};captured={}
        if capture:
            for l,b in enumerate(blocks):
                def cap(module,inputs,output,index=l):
                    if index in captured:return
                    h=output if isinstance(output,torch.Tensor)else output[0]
                    captured[index]=h[0,positions[cid]].detach().to(torch.bfloat16).view(torch.uint16).cpu().numpy()
                handles.append(b.register_forward_hook(cap))
        if site is not None:
            s=get_sae(site['checkpoint_id']);v=torch.from_numpy(np.asarray(delta,dtype='float32')).to('cuda:0')
            def edit(before):
                after=(before+v).to(torch.bfloat16).float();zb=encode(before,s);za=encode(after,s);ids=fids or[]
                diag.update(feature_ids=ids,features_before=zb[ids].tolist(),features_after=za[ids].tolist(),latent_changed=int((zb!=za).sum()),
                    fraction=float((after-before).norm()/before.norm()),anchor=anchors[site['anchor']],original_error_retained_additively=True)
                return after
            handles.append(blocks[site['layer']].register_forward_hook(H.prefill_editor(positions[cid][site['anchor']],len(p['input_ids']),edit,diag)))
        x=torch.tensor([p['input_ids']],device='cuda:0');start=time.monotonic()
        try:
            with torch.inference_mode():
                g=model.generate(input_ids=x,attention_mask=torch.ones_like(x),do_sample=False,num_beams=1,max_new_tokens=64,
                    use_cache=True,past_key_values=None,eos_token_id=stop,pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,repetition_penalty=1.)
            ids=g[0,len(p['input_ids']):].tolist();counts['generations']+=1;assert counts['generations']<=300
            response=tokenizer.decode([i for i in ids if i not in drop],skip_special_tokens=False,clean_up_tokenization_spaces=False)
            truncated=len(ids)>=64 and not(ids and ids[-1]in stop)
            evidence={'reasoning_tokens':0,'trace_fields':[],'visible_thinking_tags':'<think>'in response or'</think>'in response}
            grade=H.map_counterfactual_grade(cases[cid],grader.grade(cases[cid],response,'length'if truncated else'stop',evidence))
            if site is not None:assert diag['prefill_edits']==1
            if capture:states[cid]=np.stack([captured[l]for l in range(len(blocks))])
            if counts['generations']%10==0:status('generating',**counts)
            return{'case_id':cid,'family':cases[cid]['family'],'role':cases[cid]['role'],'analysis_split':cases[cid]['analysis_split'],
                'response':response,'generated_ids':ids,'grade':grade,'valid':bool(response.strip())and not truncated and not evidence['visible_thinking_tags'],
                'truncated':truncated,'edit':diag,'elapsed_seconds':time.monotonic()-start}
        finally:
            for h in handles:h.remove()
    baseline={};parentbaseline={r['case_id']:r for r in map(json.loads,(PARENT/'run/baseline.jsonl').read_text().splitlines())}
    for cid in cases:
        r=generate(cid,capture=True);baseline[cid]=r;append(out/'baseline.jsonl',r)
    dump(out/'baseline_equivalence.json',{'n':len(cases),'token_exact':sum(baseline[cid]['generated_ids']==parentbaseline[cid]['generated_ids']for cid in cases)})
    np.savez_compressed(out/'semantic_states.npz',**states)
    def correct(r):return r['valid']and r['grade']['outcome']=='correct'
    worlds=[];rv=[]
    for w in load(PARENT/'worlds.json'):
        cc=w['case_ids'];live=correct(baseline[cc['control']])and baseline[cc['trap']]['valid']and baseline[cc['trap']]['grade']['outcome']=='lure'
        rv.append(dict(w,fresh_TSP=live))
        if live:worlds.append(w)
    dump(out/'revalidation.json',rv)
    def state(cid,l,a):return(states[cid][l,a].astype('uint32')<<16).view('float32')
    for family,layer in(('belief_bias',63),('conditional_direction',62)):
        for k in(50,100):
            cp=f'27b_k{k}_L{layer:02d}';s=get_sae(cp)
            for a,anchor in enumerate(anchors):
                site={'checkpoint_id':cp,'layer':layer,'anchor':a}
                for w in[w for w in worlds if w['family']==family]:
                    cc=w['case_ids'];ht=state(cc['trap'],layer,a);hc=state(cc['control'],layer,a)
                    zt=encode(torch.from_numpy(ht).to('cuda:0'),s).cpu().numpy();zc=encode(torch.from_numpy(hc).to('cuda:0'),s).cpu().numpy()
                    zd=zc-zt;fids=np.flatnonzero(zd);v=s['W_dec'][:,fids].float().numpy()@zd[fids];raw=hc-ht
                    for cond,delta in(('oracle_raw',raw),('oracle_SAE_full',v),('oracle_error_only',raw-v)):
                        r=generate(cc['trap'],site,delta,fids=fids.tolist()if cond=='oracle_SAE_full'else[])
                        r.update(world_id=w['world_id'],condition=cond,top_k=k,layer=layer,anchor=anchor,oracle=True);append(out/'diagnostic.jsonl',r)
    with np.load(PARENT/'run/candidate_vectors.npz')as z:vectors={n:z[n]for n in z.files}
    for policy in selection['selected']:
        source=next(s for s in bank['sites']if s['id']==policy['site_id'])
        for a,anchor in enumerate(anchors):
            site=dict(source,anchor=a)
            for w in[w for w in worlds if w['family']==policy['family']]:
                for role,cid in w['case_ids'].items():
                    r=generate(cid,site,vectors[policy['id']],fids=policy['feature_ids'])
                    r.update(world_id=w['world_id'],condition='SAE_natural_transferred',config_id=policy['id'],top_k=site['top_k'],layer=site['layer'],anchor=anchor,
                        oracle=False,parent_selection_sha256=plan['parent_selection_sha256']);append(out/'steering.jsonl',r)
    artifacts={p.name:{'bytes':p.stat().st_size,'sha256':sha(p)}for p in out.iterdir()if p.is_file()}
    dump(out/'complete.json',{'complete':True,'counts':dict(counts),'fresh_TSP':len(worlds),'artifacts':artifacts});status('complete',**counts)

if __name__=='__main__':
    try:main()
    except Exception as e:dump(ROOT/'error.json',{'type':type(e).__name__,'message':str(e)[:1800]});raise
