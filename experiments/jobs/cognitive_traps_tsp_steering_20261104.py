"""Frozen, single-feature prefill interventions on response-conditioned TSP cohorts."""
from __future__ import annotations
import argparse
import gc
import hashlib
import importlib.metadata
import json
import math
import os
import re
import sys
import time
from pathlib import Path


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def load(path):return json.loads(Path(path).read_text())
def dump(path,value):
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');temp.replace(path)
def append(path,value):
    with path.open('a') as stream:
        stream.write(json.dumps(value,ensure_ascii=False)+'\n');stream.flush();os.fsync(stream.fileno())


def grading(case,row):
    from scripts import cognitive_traps_9b_rewrite_score_20261103 as frozen
    from scripts import review_cognitive_traps_four_model_transfer_20261103 as secondary
    value=frozen.grade(case,row['score_text'],row['generated_ids'],row['generation_stop_ids'])
    reviewed=secondary.review(case,dict(row,**value))
    if reviewed:value['outcome']=reviewed['outcome'];value['secondary_review']=reviewed
    return value


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--model',required=True)
    args=parser.parse_args();source=Path(__file__).resolve().parent;root=source.parent
    sys.path.insert(0,str(source))
    import numpy as np
    import torch
    import transformers
    import native_parent as parent
    import sae_math
    from huggingface_hub import hf_hub_download
    plan=load(source/'plan.json');key=args.model;config=plan['models'][key]
    assert sha(__file__)==plan['worker_sha256']
    for name,expected in plan['source_files_sha256'].items():assert sha(source/name)==expected,name
    for name,version in plan['software'].items():assert importlib.metadata.version(name)==version,(name,importlib.metadata.version(name))
    assert torch.cuda.is_bf16_supported()
    torch.manual_seed(42);torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.set_float32_matmul_precision('highest')
    output=root/'runs'/key;output.mkdir(parents=True,exist_ok=True)
    proof=load(root/f'snapshot_{key}.json');snapshot=Path(proof['snapshot_path'])
    assert proof['revision']==config['revision'] and snapshot.name==config['revision']
    for name,expected in proof['files_sha256'].items():assert sha(snapshot/name)==expected
    tokenizer=transformers.AutoTokenizer.from_pretrained(snapshot,local_files_only=True,use_fast=True)
    model=transformers.AutoModelForImageTextToText.from_pretrained(snapshot,local_files_only=True,
        dtype=torch.bfloat16,device_map='cuda:0',attn_implementation='sdpa').eval()
    assert {str(p.dtype) for p in model.parameters()}=={'torch.bfloat16'}
    assert {str(p.device) for p in model.parameters()}=={'cuda:0'}
    blocks=model.model.language_model.layers
    assert len(blocks)==config['num_hidden_layers']
    stop=set()
    for v in (tokenizer.eos_token_id,model.generation_config.eos_token_id):stop.update(v if isinstance(v,list) else [v])
    stop=sorted(x for x in stop if isinstance(x,int))
    receipt={'model_key':key,'revision':config['revision'],'model_id':config['id'],
             'gpu':torch.cuda.get_device_name(0),'gpu_memory_bytes':torch.cuda.get_device_properties(0).total_memory,
             'packages':{n:importlib.metadata.version(n) for n in plan['software']},'BF16_unquantized':True,
             'offload':False,'seed':42,'batch_size':1,'thinking':False,'worker_sha256':sha(__file__),
             'snapshot_files_sha256':proof['files_sha256'],'source_plan_sha256':sha(source/'plan.json')}
    if (output/'model_receipt.json').exists():assert load(output/'model_receipt.json')==receipt
    else:dump(output/'model_receipt.json',receipt)
    cohorts=load(source/'cohorts.json')['models'][key]
    choices=[x for x in load(source/'features.json')['features'] if x['model_key']==key]
    previous=load(source/'baseline_sources.json')['models'][key]
    cases={}
    for group in cohorts:
        for case in group['cases']:
            cid=case['case_id'];assert cid not in cases
            cases[cid]=dict(case,cohort_dataset=group['dataset'])
    layers=sorted({f['layer'] for f in choices})
    prompts={cid:parent.make_prompt(tokenizer,[{'role':'system','content':plan['system']},{'role':'user','content':c['question']}]) for cid,c in cases.items()}
    for cid,p in prompts.items():assert p['input_ids']==previous[cid]['prompt']['input_ids']
    preserved={tokenizer.convert_tokens_to_ids(x) for x in ('<think>','</think>')}
    removable=(set(tokenizer.all_special_ids)|set(stop))-preserved

    def generate(case,prompt):
        tensor=torch.tensor([prompt['input_ids']],device='cuda:0');stamp=time.monotonic()
        with torch.inference_mode():
            sequence=model.generate(input_ids=tensor,attention_mask=torch.ones_like(tensor),do_sample=False,
                max_new_tokens=64,num_beams=1,use_cache=True,past_key_values=None,eos_token_id=stop,
                pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id)[0].tolist()
        assert sequence[:len(prompt['input_ids'])]==prompt['input_ids']
        ids=sequence[len(prompt['input_ids']):]
        row={'case_id':case['case_id'],'scenario_id':case['scenario_id'],'family':case['family'],
             'dataset':case['cohort_dataset'],'role':case['intervention_role'],'model_key':key,
             'mode':'off','status':'ok','max_new_tokens':64,'generated_ids':ids,'generation_stop_ids':stop,
             'prompt_ids_sha256':prompt['ids_sha256'],'elapsed_seconds':time.monotonic()-stamp,
             'raw_completion':tokenizer.decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False),
             'score_text':tokenizer.decode([i for i in ids if i not in removable],skip_special_tokens=False,clean_up_tokenization_spaces=False)}
        row.update(grading(case,row));return row

    baseline_file=output/'baseline.jsonl';states_file=output/'baseline_states.npz'
    if baseline_file.exists():
        baseline={r['case_id']:r for r in map(json.loads,baseline_file.read_text().splitlines())}
    else:baseline={}
    if states_file.exists():
        with np.load(states_file) as z:states={name:z[name] for name in z.files}
    else:states={}
    for cid,c in cases.items():
        if cid in baseline and all(f'{cid}__L{layer}' in states for layer in layers):continue
        captured={};handles=[]
        for layer in layers:
            def capture(module,inp,out,l=layer):
                if l not in captured:
                    h=out if isinstance(out,torch.Tensor) else out[0]
                    assert h.shape[1]==len(prompts[cid]['input_ids'])
                    captured[l]=h[0,-1].detach().clone()
            handles.append(blocks[layer].register_forward_hook(capture))
        try:r=generate(c,prompts[cid])
        finally:
            for handle in handles:handle.remove()
        assert len(captured)==len(layers)
        r.update(arm='baseline',prompt=prompts[cid],old_response=previous[cid]['score_text'],
            old_generated_ids=previous[cid]['generated_ids'],same_tokens_as_previous=r['generated_ids']==previous[cid]['generated_ids'])
        if cid in baseline:assert baseline[cid]['generated_ids']==r['generated_ids']
        else:append(baseline_file,r);baseline[cid]=r
        for layer,h in captured.items():states[f'{cid}__L{layer}']=h.cpu().view(torch.uint16).numpy()
        with states_file.with_suffix('.tmp').open('wb') as stream:np.savez_compressed(stream,**states)
        states_file.with_suffix('.tmp').replace(states_file)
        dump(output/'status.json',{'stage':'baseline','completed_baselines':len(baseline),'expected_baselines':len(cases)})
    assert set(baseline)==set(cases)
    rows_file=output/'interventions.jsonl'
    previous_rows=[json.loads(x) for x in rows_file.read_text().splitlines()] if rows_file.exists() else []
    done={r['row_id'] for r in previous_rows};assert len(done)==len(previous_rows)
    catalog=load(source/'catalog.json')['repositories']
    expected=sum(sum(c['family']==f['family'] for c in cases.values())*9 for f in choices)
    by_checkpoint={}
    for f in choices:by_checkpoint.setdefault(f['checkpoint_id'],[]).append(f)
    for checkpoint,features in by_checkpoint.items():
        f0=features[0];repo=next(r for r in catalog if r['model_key']==key and r['top_k']==f0['top_k'])
        entry=next(e for e in repo['entries'] if e['layer']==f0['layer'])
        checkpoint_path=Path(hf_hub_download(repo['repo_id'],entry['filename'],revision=repo['revision']))
        assert sha(checkpoint_path)==entry['sha256']
        loaded=torch.load(checkpoint_path,map_location='cpu',weights_only=True)
        if 'state_dict' in loaded:loaded=loaded['state_dict']
        weights={n:loaded[n].to(device='cuda:0',dtype=torch.float32) for n in ('W_enc','b_enc','W_dec','b_dec')}
        assert weights['W_enc'].shape==(repo['d_sae'],repo['d_model'])
        assert weights['W_dec'].shape==(repo['d_model'],repo['d_sae'])
        assert all(bool(torch.isfinite(x).all()) for x in weights.values())
        del loaded
        def encode(h):
            with torch.inference_mode():
                v,idx=sae_math.stable_positive_topk(torch.relu(h.float()[None]@weights['W_enc'].T+weights['b_enc']),f0['top_k'])
            return v[0],idx[0]
        for feature in features:
            fid=feature['feature_id'];namespace=feature['feature_namespace'];layer=feature['layer']
            direction=weights['W_dec'][:,fid];unit=direction/direction.norm()
            random=[]
            for seed_index in range(3):
                seed=int(hashlib.sha256((namespace+f'/null{seed_index}').encode()).hexdigest()[:15],16)
                gen=torch.Generator(device='cpu').manual_seed(seed)
                q=torch.randn(len(direction),generator=gen,dtype=torch.float32).to('cuda:0')
                q=q-(q@unit)*unit;q=q/q.norm();random.append(q)
            for cid,c in cases.items():
                if c['family']!=feature['family']:continue
                h=torch.from_numpy(states[f'{cid}__L{layer}'].copy()).view(torch.bfloat16).to('cuda:0')
                v,indices=encode(h);coefficient=float(v[indices==fid].sum())
                ref=feature['reference_positive_discovery_coefficient_median']
                deltas={'identity':torch.zeros_like(direction),'remove':-coefficient*direction,'add_reference':ref*direction}
                for name in ('remove','add_reference'):
                    norm=deltas[name].norm()
                    for j,q in enumerate(random):deltas[f'{name}_random{j}']=norm*q
                reconstruction=(v[:,None]*weights['W_dec'].T[indices.clamp_min(0)]).sum(0)+weights['b_dec']
                for arm,delta in deltas.items():
                    identity=hashlib.sha256((cid+'|'+namespace+'|'+arm).encode()).hexdigest()
                    if identity in done:continue
                    diagnostic={};calls=[0]
                    def steer(module,inp,out):
                        calls[0]+=1
                        if calls[0]>1:return out
                        raw=out if isinstance(out,torch.Tensor) else out[0]
                        assert raw.shape[1]==len(prompts[cid]['input_ids'])
                        assert torch.equal(raw[0,-1],h),'Baseline prefill state changed'
                        edited=raw.clone();edited[0,-1]=edited[0,-1]+delta.to(edited.dtype)
                        changed=edited[0,-1].float()-h.float();new_v,new_ids=encode(edited[0,-1])
                        diagnostic.update(pre_coefficient=coefficient,post_coefficient=float(new_v[new_ids==fid].sum()),
                            intended_delta_norm=float(delta.norm()),effective_delta_norm=float(changed.norm()),
                            relative_effective_delta_norm=float(changed.norm()/h.float().norm()),
                            decoder_column_norm=float(direction.norm()),reference_coefficient=ref,
                            old_state_energy=float(h.float().square().sum()),
                            old_SAE_reconstruction_error=float((h.float()-reconstruction).square().sum()),
                            old_SAE_reconstruction_cosine=float(torch.nn.functional.cosine_similarity(h.float(),reconstruction,dim=0)),
                            target_in_positive_TopK=coefficient>0,
                            effective_delta_target_cosine=float(torch.nn.functional.cosine_similarity(changed,direction,dim=0)) if float(changed.norm()) else 0.)
                        if isinstance(out,torch.Tensor):return edited
                        if isinstance(out,tuple):return (edited,*out[1:])
                        return [edited,*out[1:]]
                    handle=blocks[layer].register_forward_hook(steer)
                    try:r=generate(c,prompts[cid])
                    finally:handle.remove()
                    assert calls[0]>=1 and diagnostic
                    if arm=='identity' or float(delta.norm())==0:
                        assert r['generated_ids']==baseline[cid]['generated_ids'],'Identity intervention changed output'
                    r.update(row_id=identity,arm=arm,checkpoint_id=checkpoint,feature_namespace=namespace,feature_id=fid,
                        layer=layer,top_k=feature['top_k'],intervention_site='prefill_prompt_end_only',
                        diagnostics=diagnostic,baseline_outcome=baseline[cid]['outcome'],baseline_response=baseline[cid]['score_text'])
                    append(rows_file,r);done.add(identity)
                    dump(output/'status.json',{'stage':'steering','completed_rows':len(done),'expected_rows':expected,
                        'checkpoint':checkpoint,'feature':fid,'case_id':cid,'last_arm':arm})
        weights=None;gc.collect();torch.cuda.empty_cache()
        # Only the exact downloaded SAE blob in this private cache is removed.
        private=Path(os.environ['HF_HOME']).resolve();blob=checkpoint_path.resolve()
        assert blob.is_relative_to(private) and checkpoint_path.is_relative_to(private)
        if checkpoint_path.is_symlink():checkpoint_path.unlink()
        blob.unlink(missing_ok=True)
    assert len(done)==expected
    dump(output/'completion.json',{'status':'complete','model':key,'n_baseline_cases':len(cases),'n_intervention_rows':len(done),
        'n_features':len(choices),'baseline_sha256':sha(baseline_file),'interventions_sha256':sha(rows_file),
        'states_sha256':sha(states_file),'all_identity_checks_passed':True})
    print(json.dumps(load(output/'completion.json')),flush=True)


if __name__=='__main__':
    try:main()
    except Exception as exc:
        print(json.dumps({'error_type':type(exc).__name__,'message':re.sub(r'https?://\S+','[URL]',str(exc))[:1000]}),flush=True)
        raise
