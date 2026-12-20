"""Single/member and joint feature steering with a common perturbation budget and CF probes."""
from __future__ import annotations
import argparse
import concurrent.futures
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import sys
import time

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def load(p):return json.loads(Path(p).read_text())
def dump(p,x):
    t=p.with_suffix('.tmp');t.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n');t.replace(p)
def append(p,x):
    with p.open('a') as f:f.write(json.dumps(x,ensure_ascii=False)+'\n');f.flush();os.fsync(f.fileno())

def grade(case,row):
    from scripts import cognitive_traps_9b_rewrite_score_20261103 as g
    from scripts import review_cognitive_traps_four_model_transfer_20261103 as second
    x=g.grade(case,row['score_text'],row['generated_ids'],row['generation_stop_ids'])
    extra=second.review(case,dict(row,**x))
    if extra:x['outcome']=extra['outcome'];x['secondary_review']=extra
    return x

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--model',required=True);key=parser.parse_args().model
    source=Path(__file__).resolve().parent;root=source.parent;sys.path.insert(0,str(source))
    import numpy as np
    import torch
    import transformers
    import native_parent as parent
    import multi_math
    from huggingface_hub import hf_hub_download
    plan=load(source/'plan.json');assert sha(__file__)==plan['worker_sha256']
    for n,h in plan['source_files_sha256'].items():assert sha(source/n)==h,n
    for name,v in plan['software'].items():assert importlib.metadata.version(name)==v
    torch.set_grad_enabled(False);torch.set_num_threads(4);torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.set_float32_matmul_precision('highest')
    output=root/'runs'/key;output.mkdir(parents=True,exist_ok=True)
    assert not (output/'completion.json').exists()
    banks=[b for b in load(source/'banks.json')['banks'] if b['model_key']==key]
    features={f['feature_namespace']:f for b in banks for f in b['features']}
    catalog=load(source/'catalog.json')['repositories'];checkpoints={}
    for name,f in features.items():checkpoints.setdefault(f['checkpoint_id'],[]).append(name)
    def download(item):
        checkpoint,names=item;f=features[names[0]]
        repo=next(r for r in catalog if r['model_key']==key and r['top_k']==f['top_k'])
        entry=next(e for e in repo['entries'] if e['layer']==f['layer'])
        p=Path(hf_hub_download(repo['repo_id'],entry['filename'],revision=repo['revision']))
        assert sha(p)==entry['sha256'];return checkpoint,names,repo,entry,p
    extracted={};check_receipts=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        futures=[pool.submit(download,item) for item in checkpoints.items()]
        for future in concurrent.futures.as_completed(futures):
            checkpoint,names,repo,entry,path=future.result();saved=torch.load(path,map_location='cpu',mmap=True,weights_only=True)
            assert tuple(saved['W_dec'].shape)==(repo['d_model'],repo['d_sae']) and tuple(saved['W_enc'].shape)==(repo['d_sae'],repo['d_model'])
            for name in names:
                fid=features[name]['feature_id'];d=saved['W_dec'][:,fid].clone().float().numpy();e=saved['W_enc'][fid].clone().float().numpy();bias=float(saved['b_enc'][fid])
                assert np.isfinite(d).all() and np.isfinite(e).all() and np.isfinite(bias)
                extracted[name]={'decoder':d,'encoder':e,'bias':bias}
            check_receipts.append({'checkpoint_id':checkpoint,'official_SHA256':entry['sha256'],'bytes':entry['bytes'],'namespace_revision':repo['revision']})
            del saved;gc.collect()
            private=Path(os.environ['HF_HOME']).resolve();blob=path.resolve();assert blob.is_relative_to(private)
            if path.is_symlink():path.unlink()
            blob.unlink(missing_ok=True)
            dump(output/'status.json',{'stage':'extract_vectors','completed_checkpoints':len(check_receipts),'expected_checkpoints':len(checkpoints)})
    vector_arrays={};vector_index={}
    for j,(name,f) in enumerate(features.items()):
        x=extracted[name];prefix=f'f{j}';vector_index[name]={'prefix':prefix,'layer':f['layer'],'feature_id':f['feature_id']}
        for field in ('decoder','encoder'):vector_arrays[prefix+'_'+field]=x[field]
        vector_arrays[prefix+'_bias']=np.array(x['bias'],dtype='float32')
    np.savez_compressed(output/'feature_vectors.npz',**vector_arrays)
    dump(output/'feature_vectors_index.json',{'features':vector_index,'checkpoints':check_receipts})
    templates={};template_arrays={};template_index={}
    for bank in banks:
        for config in bank['configurations']:
            ident=bank['bank_id']+'/'+config['name']
            members=[dict(layer=bank['features'][j]['layer'],reference_coefficient=bank['features'][j]['reference_coefficient'],decoder=extracted[bank['features'][j]['feature_namespace']]['decoder']) for j in config['members']]
            unit=multi_math.joint_unit_template(members)
            directions={'feature':unit}
            if config['is_joint']:
                for j in range(3):
                    seed=int(hashlib.sha256((ident+f'/random{j}').encode()).hexdigest()[:16],16)
                    directions[f'random{j}']=multi_math.matched_orthogonal_null(unit,seed)
            for name,layers in directions.items():
                tid=ident+'/'+name;prefix=f't{len(template_index)}'
                template_index[tid]={'layers':{str(l):f'{prefix}_L{l}' for l in layers},'global_norm':multi_math.global_norm(layers)}
                assert abs(template_index[tid]['global_norm']-1)<1e-6
                for layer,vector in layers.items():template_arrays[f'{prefix}_L{layer}']=vector
                templates[tid]=layers
    np.savez_compressed(output/'direction_templates.npz',**template_arrays);dump(output/'direction_templates_index.json',template_index)
    del vector_arrays,template_arrays;gc.collect()
    proof=load(root/f'snapshot_{key}.json');snapshot=Path(proof['snapshot_path']);model_config=plan['models'][key]
    assert snapshot.name==model_config['revision']
    for n,h in proof['files_sha256'].items():assert sha(snapshot/n)==h
    tokenizer=transformers.AutoTokenizer.from_pretrained(snapshot,local_files_only=True,use_fast=True)
    model=transformers.AutoModelForImageTextToText.from_pretrained(snapshot,local_files_only=True,dtype=torch.bfloat16,device_map='cuda:0',attn_implementation='sdpa').eval()
    assert {str(p.dtype) for p in model.parameters()}=={'torch.bfloat16'} and {str(p.device) for p in model.parameters()}=={'cuda:0'}
    blocks=model.model.language_model.layers;assert len(blocks)==model_config['num_hidden_layers']
    stop=set()
    for s in (tokenizer.eos_token_id,model.generation_config.eos_token_id):stop.update(s if isinstance(s,list) else [s])
    stop=sorted(x for x in stop if isinstance(x,int));assert stop
    dump(output/'model_receipt.json',{'model_key':key,'model_id':model_config['id'],'revision':model_config['revision'],
        'GPU':torch.cuda.get_device_name(0),'gpu_memory_bytes':torch.cuda.get_device_properties(0).total_memory,
        'packages':{n:importlib.metadata.version(n) for n in (*plan['software'],'numpy')},'BF16_unquantized':True,'offload':False,
        'seed':42,'thinking':False,'snapshot_files_sha256':proof['files_sha256'],'worker_sha256':sha(__file__)})
    cohorts=load(source/'cohorts.json')['models'][key];cases={c['case_id']:dict(c,dataset=g['dataset']) for g in cohorts for c in g['cases']}
    old=load(source/'baseline_sources.json')['models'][key]
    prompts={cid:parent.make_prompt(tokenizer,[{'role':'system','content':plan['system']},{'role':'user','content':c['question']}]) for cid,c in cases.items()}
    for cid,p in prompts.items():assert p['input_ids']==old[cid]['prompt']['input_ids']
    layers=sorted({f['layer'] for f in features.values()})
    preserve={tokenizer.convert_tokens_to_ids(x) for x in ('<think>','</think>')};removable=(set(tokenizer.all_special_ids)|set(stop))-preserve
    def generate(cid):
        c=cases[cid];p=prompts[cid];x=torch.tensor([p['input_ids']],device='cuda:0');start=time.monotonic()
        with torch.inference_mode():
            ids=model.generate(input_ids=x,attention_mask=torch.ones_like(x),do_sample=False,num_beams=1,max_new_tokens=64,use_cache=True,past_key_values=None,eos_token_id=stop,
                pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id)[0].tolist()
        assert ids[:len(p['input_ids'])]==p['input_ids'];ids=ids[len(p['input_ids']):]
        row={'model':key,'case_id':cid,'scenario_id':c['scenario_id'],'family':c['family'],'dataset':c['dataset'],'role':c['intervention_role'],
            'generated_ids':ids,'generation_stop_ids':stop,'prompt_ids_sha256':p['ids_sha256'],'mode':'off','status':'ok','elapsed_seconds':time.monotonic()-start,
            'raw_completion':tokenizer.decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False),
            'score_text':tokenizer.decode([i for i in ids if i not in removable],skip_special_tokens=False,clean_up_tokenization_spaces=False)}
        row.update(grade(c,row));return row
    baseline={};states={};order=list(cases)
    for cid in order:
        captured={};handles=[]
        for layer in layers:
            def capture(module,inp,out,l=layer):
                if l not in captured:
                    h=out if isinstance(out,torch.Tensor) else out[0];assert h.shape[1]==len(prompts[cid]['input_ids'])
                    captured[l]=h[0,-1].detach().clone()
            handles.append(blocks[layer].register_forward_hook(capture))
        try:r=generate(cid)
        finally:
            for h in handles:h.remove()
        assert len(captured)==len(layers)
        r.update(prompt=prompts[cid],kind='baseline',old_response=old[cid]['score_text'],same_tokens_as_previous=r['generated_ids']==old[cid]['generated_ids'])
        baseline[cid]=r;append(output/'baseline.jsonl',r)
        for l,h in captured.items():states[f'{cid}__L{l}']=h.cpu().view(torch.uint16).numpy()
        dump(output/'status.json',{'stage':'baseline','completed':len(baseline),'expected':len(cases)})
    np.savez_compressed(output/'baseline_states.npz',**states)
    def intervention(cid,bank,config,template,sign,kind):
        reference_layer=bank['reference_layer'] if bank else layers[0]
        reference=torch.from_numpy(states[f'{cid}__L{reference_layer}'].copy()).view(torch.bfloat16).to('cuda:0')
        budget=plan['budget_fraction']*float(reference.float().norm()) if bank else 0.
        calls={l:0 for l in template};diagnostics={};handles=[]
        enc={}
        if bank:
            for l in template:
                selected=[f for f in bank['features'] if f['layer']==l]
                if selected:
                    enc[l]=(torch.tensor(np.stack([extracted[f['feature_namespace']]['encoder'] for f in selected]),device='cuda:0'),
                        torch.tensor([extracted[f['feature_namespace']]['bias'] for f in selected],device='cuda:0'),[f['feature_id'] for f in selected])
        for layer,unit in template.items():
            delta=torch.tensor(unit,device='cuda:0')*(sign*budget)
            def hook(module,inp,out,l=layer,d=delta):
                calls[l]+=1
                if calls[l]>1:return out
                h=out if isinstance(out,torch.Tensor) else out[0];assert h.shape[1]==len(prompts[cid]['input_ids'])
                before=h[0,-1].float();base=torch.from_numpy(states[f'{cid}__L{l}'].copy()).view(torch.bfloat16).to('cuda:0')
                if kind=='identity' or l==min(template):assert torch.equal(h[0,-1],base)
                edit=h.clone();edit[0,-1]=edit[0,-1]+d.to(h.dtype);after=edit[0,-1].float();actual=after-before
                detail={'intended_delta_norm':float(d.norm()),'effective_delta_norm':float(actual.norm()),'before_norm':float(before.norm()),
                    'propagation_from_lower_layers_norm':float((before-base.float()).norm())}
                if l in enc:
                    w,b,ids=enc[l];detail.update(feature_ids=ids,pre_raw_relu=torch.relu(w@before+b).tolist(),post_raw_relu=torch.relu(w@after+b).tolist())
                diagnostics[str(l)]=detail
                if isinstance(out,torch.Tensor):return edit
                if isinstance(out,tuple):return (edit,*out[1:])
                return [edit,*out[1:]]
            handles.append(blocks[layer].register_forward_hook(hook))
        try:r=generate(cid)
        finally:
            for h in handles:h.remove()
        assert set(map(int,diagnostics))==set(template)
        if kind=='identity':assert r['generated_ids']==baseline[cid]['generated_ids']
        r.update({'kind':kind,'bank_id':bank['bank_id'] if bank else None,'configuration':config['name'] if config else None,
            'sign':sign,'top_k':bank['top_k'] if bank else None,'is_joint':config['is_joint'] if config else False,
            'member_indices':config['members'] if config else [],'same_layer':config['same_layer'] if config else None,
            'reference_layer':reference_layer,'reference_hidden_norm':float(reference.float().norm()),'budget':budget,'layer_diagnostics':diagnostics,
            'effective_total_delta_norm':float(np.sqrt(sum(d['effective_delta_norm']**2 for d in diagnostics.values()))),
            'baseline_outcome':baseline[cid]['outcome'],'baseline_response':baseline[cid]['score_text']})
        return r
    written=0
    for cid in order:
        zero={l:np.zeros(model_config['hidden_size'],dtype='float32') for l in layers}
        row=intervention(cid,None,None,zero,0,'identity');row['row_id']=hashlib.sha256((cid+'|identity').encode()).hexdigest()
        append(output/'identities.jsonl',row)
    for bank in banks:
        for config in bank['configurations']:
            kinds=['feature']+([f'random{j}' for j in range(3)] if config['is_joint'] else [])
            for cid in order:
                if cases[cid]['family']!=bank['family']:continue
                for sign in (-1,1):
                    for kind in kinds:
                        tid=bank['bank_id']+'/'+config['name']+'/'+kind
                        row=intervention(cid,bank,config,templates[tid],sign,kind)
                        row['row_id']=hashlib.sha256((cid+'|'+tid+'|'+str(sign)).encode()).hexdigest()
                        append(output/'interventions.jsonl',row);written+=1
                        dump(output/'status.json',{'stage':'steering','completed':written,'expected':plan['planned'][key]['interventions'],
                            'bank':bank['bank_id'],'configuration':config['name'],'last_kind':kind,'sign':sign})
    assert written==plan['planned'][key]['interventions']
    files={p.name:{'sha256':sha(p),'bytes':p.stat().st_size} for p in output.iterdir() if p.is_file() and p.suffix!='.tmp'}
    dump(output/'completion.json',{'status':'complete','model':key,'baselines':len(cases),'identities':len(cases),'interventions':written,
        'banks':len(banks),'artifacts':files,'all_identity_checks_passed':True})
    print(json.dumps(load(output/'completion.json')),flush=True)

if __name__=='__main__':
    try:main()
    except Exception as e:
        print(json.dumps({'error_type':type(e).__name__,'message':re.sub(r'https?://\S+','[URL]',str(e))[:1000]}),flush=True)
        raise
