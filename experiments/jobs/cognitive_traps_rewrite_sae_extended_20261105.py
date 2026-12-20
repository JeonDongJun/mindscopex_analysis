"""All 320 official SAEs on newly captured rewrite states; bounded pinned downloads."""
from __future__ import annotations
import concurrent.futures
import gc
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()


def dump(p,x):
    t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n');t.replace(p)


def main():
    source=Path(__file__).resolve().parent;root=source.parent;sys.path.insert(0,str(source))
    plan=json.loads((source/'sae_plan.json').read_text());assert sha(__file__)==plan['worker_sha256']
    assert sha(source/'official_encoder.py')==plan['official_encoder_sha256']
    assert sha(source/'catalog.json')==plan['catalog_sha256']
    import numpy as np
    import torch
    import official_encoder as encoder
    from huggingface_hub import hf_hub_download
    torch.set_grad_enabled(False);torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.set_float32_matmul_precision('highest')
    cache=root/'sae_cache';cache.mkdir(exist_ok=True)
    os.environ['HF_HUB_DISABLE_XET']='1';os.environ['HF_HUB_DOWNLOAD_TIMEOUT']='120'
    while not (root/'extra_capture_all_complete.json').exists():
        if (root/'driver_failure.json').exists() or (root/'extra_driver_failure.json').exists():raise RuntimeError('Capture failed; SAE not started')
        time.sleep(10)
    catalog=json.loads((source/'catalog.json').read_text())
    cohorts=json.loads((source/'cohorts.json').read_text())['models']
    jobs=[]
    for key in plan['model_order']:
        for layer in range(plan['models'][key]['num_hidden_layers']):
            for repository in sorted([r for r in catalog['repositories'] if r['model_key']==key],key=lambda r:r['top_k']):
                jobs.append((repository,next(e for e in repository['entries'] if e['layer']==layer)))
    assert len(jobs)==320
    finished_path=root/'sae_completed.json'
    completed=json.loads(finished_path.read_text())['checkpoints'] if finished_path.exists() else []
    received={r['checkpoint_id'] for r in completed}
    jobs=[j for j in jobs if f"{j[0]['model_key']}_k{j[0]['top_k']}_L{j[1]['layer']:02d}" not in received]
    metadata={k:json.loads((root/'runs'/k/'capture_metadata.json').read_text()) for k in plan['model_order']}
    dump(root/'sae_environment.json',{'gpu':torch.cuda.get_device_name(0),'packages':{n:importlib.metadata.version(n) for n in ('torch','numpy','huggingface-hub')},'TF32':False,'encoder_sha256':sha(source/'official_encoder.py'),'mathematics':'FP32 positive stable TopK ReLU, unchanged prior encoder encode()'})
    def download(item):
        repo,e=item;identity=f"{repo['model_key']}_k{repo['top_k']}_L{e['layer']:02d}"
        directory=cache/identity;directory.mkdir(exist_ok=True)
        p=Path(hf_hub_download(repo['repo_id'],e['filename'],revision=repo['revision'],local_dir=directory))
        assert p.stat().st_size==e['bytes'] and sha(p)==e['sha256'],identity
        return repo,e,identity,directory,p
    previous=None;state=None;start=time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        iterator=iter(jobs);futures={pool.submit(download,item) for item in list(jobs[:4])};next_index=min(4,len(jobs))
        while futures:
            ready,_=concurrent.futures.wait(futures,return_when=concurrent.futures.FIRST_COMPLETED)
            future=next(iter(ready));futures.remove(future)
            repo,e,identity,directory,p=future.result()
            if next_index<len(jobs):futures.add(pool.submit(download,jobs[next_index]));next_index+=1
            key=repo['model_key'];layer=e['layer'];k=repo['top_k'];hidden=repo['d_model'];width=repo['d_sae']
            dump(root/'sae_status.json',{'stage':'encoding','checkpoint':identity,'completed':len(completed),'expected':320,'elapsed_seconds':time.monotonic()-start})
            layer_record=next(r for r in metadata[key]['layers'] if r['layer']==layer)
            raw_path=root/'runs'/key/layer_record['path'];assert sha(raw_path)==layer_record['sha256']
            with np.load(raw_path) as z:state=z['anchors']
            assert state.shape==(700,2,hidden)
            extra_meta=json.loads((root/'runs'/key/'capture_extra_metadata.json').read_text())
            er=next(r for r in extra_meta['layers'] if r['layer']==layer);ep=root/'runs'/key/er['path'];assert sha(ep)==er['sha256']
            with np.load(ep) as z:extra_state=z['anchors']
            assert extra_state.shape==(262,2,hidden);state=np.concatenate((state,extra_state),axis=0);del extra_state
            saved=torch.load(p,map_location='cpu',weights_only=True,mmap=True)
            weights={}
            shapes={'W_enc':(width,hidden),'b_enc':(width,),'W_dec':(hidden,width),'b_dec':(hidden,)}
            for name,shape in shapes.items():
                tensor=saved[name];assert tensor.dtype==torch.float32 and tuple(tensor.shape)==shape
                assert bool(torch.isfinite(tensor).all());weights[name]=tensor.to('cuda:0')
            encoded=encoder.encode(state.reshape(-1,hidden),weights,k,plan['batch_size'],True)
            for name in ('indices','values','contribution_norm_over_hidden'):encoded[name]=encoded[name].reshape(962,2,k)
            for name in ('reconstruction_error_sq','hidden_energy_sq','cosine'):encoded[name]=encoded[name].reshape(962,2)
            world_lookup={w['scenario_id']:w for w in cohorts[key]}
            discovery=np.array([world_lookup[c['scenario_id']]['analysis_split']=='discovery' for c in metadata[key]['cases']])
            h=torch.from_numpy(np.array(state[:700][discovery,0],copy=True)).view(torch.bfloat16).double()
            centered=float(h.square().sum()-h.sum(0).square().sum()/len(h))
            error=float(encoded['reconstruction_error_sq'][:700][discovery,0].astype('float64').sum())
            fvu=error/centered if centered>0 else None;cosine=float(encoded['cosine'][:700][discovery,0].mean())
            receipt={'checkpoint_id':identity,'model_key':key,'repo_id':repo['repo_id'],'revision':repo['revision'],'layer':layer,'top_k':k,'d_model':hidden,'d_sae':width,'checkpoint_sha256':e['sha256'],'checkpoint_bytes':e['bytes'],'sae_training_target_repo':repo['sae_training_target_repo'],'target_repo_matches':repo['target_repo_matches'],'training_weight_revision_published':False,'n_cases':700,'anchors_per_case':2,'discovery_fit_n':int(discovery.sum()),'discovery_prompt_end_centered_FVU':fvu,'discovery_prompt_end_mean_cosine':cosine,'fit_qualified':fvu is not None and fvu<=1 and cosine>=.5,'reference_full_sort_checked':True,'encoder_sha256':sha(source/'official_encoder.py'),'raw_residual_sha256':layer_record['sha256']}
            target=root/'sae'/key/f'k{k}'/f'layer{layer:02d}';target.mkdir(parents=True,exist_ok=False)
            np.savez_compressed(target/'anchors.npz',**{n:v[:700] for n,v in encoded.items()})
            np.savez_compressed(target/'extra_anchors.npz',**{n:v[700:] for n,v in encoded.items()})
            receipt['extra_n_cases']=262;receipt['extra_raw_residual_sha256']=er['sha256'];dump(target/'receipt.json',receipt)
            artifacts={x.relative_to(root).as_posix():{'sha256':sha(x),'bytes':x.stat().st_size} for x in (target/'anchors.npz',target/'extra_anchors.npz',target/'receipt.json')}
            completed.append({'checkpoint_id':identity,'model_key':key,'layer':layer,'top_k':k,'artifacts':artifacts})
            dump(finished_path,{'expected':320,'checkpoints':completed})
            del encoded,weights,saved,state,h;gc.collect();torch.cuda.empty_cache()
            absolute=directory.resolve();assert absolute.is_relative_to(cache.resolve()) and absolute!=cache.resolve();shutil.rmtree(absolute)
            print(json.dumps({'completed':len(completed),'checkpoint':identity}),flush=True)
    dump(root/'sae_completion.json',{'status':'complete','checkpoints':len(completed),'manifest_sha256':sha(finished_path)})
    dump(root/'sae_status.json',{'stage':'complete','completed':len(completed),'expected':320,'elapsed_seconds':time.monotonic()-start})


if __name__=='__main__':
    try:main()
    except Exception as e:
        root=Path(__file__).resolve().parent.parent
        dump(root/'sae_failure.json',{'type':type(e).__name__,'message':re.sub(r'https?://\S+','[URL]',str(e))[:1000]})
        raise
