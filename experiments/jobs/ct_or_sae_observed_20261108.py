"""Stream all320 pinned SAEs on fixed previously captured native states."""
import concurrent.futures
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import time

ROOT=Path(__file__).resolve().parent


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb')as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()


def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))


def dump(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp')
    t.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');t.replace(p)


def cosine(x,y):
    import numpy as np
    n=float(np.linalg.norm(x)*np.linalg.norm(y))
    return float(np.dot(x,y)/n)if n>0 else None


def main():
    import numpy as np
    import torch
    from huggingface_hub import hf_hub_download
    import official_encoder as enc
    import feature_math as math
    plan=read(ROOT/'plan.json')
    assert sha(__file__)==plan['worker_sha256']and sha(ROOT/'official_encoder.py')==plan['encoder_sha256']
    assert sha(ROOT/'feature_math.py')==plan['feature_math_sha256']
    catalog=read(ROOT/'catalog.json');metadata=read(ROOT/'metadata.json')['models']
    assert sha(ROOT/'catalog.json')==plan['catalog_sha256']and sha(ROOT/'metadata.json')==plan['metadata_sha256']
    torch.set_grad_enabled(False);torch.set_num_threads(4);torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.set_float32_matmul_precision('highest')
    os.environ['HF_HUB_DISABLE_PROGRESS_BARS']='1';os.environ['HF_HUB_DISABLE_TELEMETRY']='1'
    os.environ['HF_HUB_DOWNLOAD_TIMEOUT']='120'
    dump(ROOT/'environment.json',{'GPU':torch.cuda.get_device_name(0),'GPU_bytes':torch.cuda.get_device_properties(0).total_memory,
        'packages':{n:importlib.metadata.version(n)for n in('torch','numpy','huggingface-hub')},'TF32':False,
        'encoder':'uncentered ReLU value TopK FP32; stable feature-ID ties; no decoder-bias subtraction',
        'new_LLM_generations':0,'SAE_checkpoints':320})
    data={}
    for key,meta in metadata.items():
        p=ROOT/'inputs'/key/'baseline_states.npz';assert sha(p)==meta['states_sha256']
        with np.load(p)as z:data[key]=np.stack([z[c['case_id']]for c in meta['cases']])
        assert data[key].shape==(len(meta['cases']),meta['layers'],2,meta['hidden_size'])
    jobs=[]
    # Inspect prior causal layers first for timely diagnostics, then all remaining layers.
    for key in plan['model_order']:
        n=metadata[key]['layers'];priority=[l for l in(n-1,n-2,n//2)if 0<=l<n]
        order=list(dict.fromkeys(priority+list(range(n))))
        for l in order:
            for repo in sorted([r for r in catalog['repositories']if r['model_key']==key],key=lambda r:r['top_k']):
                jobs.append((repo,next(e for e in repo['entries']if e['layer']==l)))
    assert len(jobs)==320
    completed=read(ROOT/'completed.json')['checkpoints']if(ROOT/'completed.json').exists()else[]
    done={c['checkpoint_id']for c in completed}
    jobs=[(r,e)for r,e in jobs if f"{r['model_key']}_k{r['top_k']}_L{e['layer']:02d}"not in done]
    def download(item):
        r,e=item;ident=f"{r['model_key']}_k{r['top_k']}_L{e['layer']:02d}";folder=ROOT/'private_SAE_cache'/ident
        folder.mkdir(parents=True,exist_ok=True)
        p=Path(hf_hub_download(r['repo_id'],e['filename'],revision=r['revision'],local_dir=folder))
        assert p.stat().st_size==e['bytes']and sha(p)==e['sha256']
        return r,e,ident,folder,p
    with concurrent.futures.ThreadPoolExecutor(max_workers=plan['download_concurrency'])as pool:
        pending={pool.submit(download,j):j for j in jobs[:plan['download_concurrency']]};next_index=len(pending)
        while pending:
            ready,_=concurrent.futures.wait(pending,return_when=concurrent.futures.FIRST_COMPLETED)
            future=next(iter(ready));pending.pop(future)
            r,e,ident,folder,p=future.result()
            if next_index<len(jobs):pending[pool.submit(download,jobs[next_index])]=jobs[next_index];next_index+=1
            dump(ROOT/'status.json',{'stage':'encoding','checkpoint':ident,'completed':len(completed),'expected':320})
            key=r['model_key'];layer=e['layer'];k=r['top_k'];meta=metadata[key];raw=np.array(data[key][:,layer],copy=True)
            hidden=torch.from_numpy(raw.copy()).view(torch.bfloat16).float().numpy()
            saved=torch.load(p,map_location='cpu',mmap=True,weights_only=True)
            shapes={'W_enc':(r['d_sae'],r['d_model']),'W_dec':(r['d_model'],r['d_sae']),'b_enc':(r['d_sae'],),'b_dec':(r['d_model'],)}
            assert not any(any(w in n.lower()for w in('norm','scale','mean'))for n in set(saved)-set(shapes))
            weights={}
            for name,shape in shapes.items():
                assert saved[name].dtype==torch.float32 and tuple(saved[name].shape)==shape
                weights[name]=saved[name].to('cuda:0');assert bool(torch.isfinite(weights[name]).all())
            encoded=enc.encode(raw.reshape(-1,r['d_model']),weights,k,plan['batch_size'],True)
            for name in('indices','values','contribution_norm_over_hidden'):encoded[name]=encoded[name].reshape(len(raw),2,k)
            for name in('reconstruction_error_sq','hidden_energy_sq','cosine'):encoded[name]=encoded[name].reshape(len(raw),2)
            # Reconstruct once from saved sparse coefficients to analyze mean contrasts.
            rec=[]
            ix=encoded['indices'].reshape(-1,k);vv=encoded['values'].reshape(-1,k)
            for start in range(0,len(ix),plan['batch_size']):
                fi=torch.from_numpy(ix[start:start+plan['batch_size']].astype('int64')).to('cuda:0')
                val=torch.from_numpy(vv[start:start+plan['batch_size']]).to('cuda:0')
                dec=weights['W_dec'].T[fi.clamp_min(0)]
                rec.append(((val[...,None]*dec).sum(1)+weights['b_dec']).cpu().numpy())
            reconstruction=np.concatenate(rec).reshape(hidden.shape)
            discovery=np.array([c['analysis_split']=='discovery'for c in meta['cases']])
            evaluation=np.array([c['analysis_split']=='evaluation'for c in meta['cases']])
            def fit(mask,anchor):
                x=hidden[mask,anchor].astype('float64');n=len(x)
                centered=float(((x-x.mean(0))**2).sum())if n else 0.
                err=float(encoded['reconstruction_error_sq'][mask,anchor].astype('float64').sum())
                fvu=err/centered if centered>0 else None
                cos=float(encoded['cosine'][mask,anchor].mean())if n else None
                return{'n':n,'FVU':fvu,'cosine':cos,'qualified':fvu is not None and fvu<=1 and cos>=.5}
            discfit=fit(discovery,0);evalfit=fit(evaluation,0)
            receipt={'checkpoint_id':ident,'model_key':key,'repo_id':r['repo_id'],'revision':r['revision'],
                'layer':layer,'top_k':k,'d_sae':r['d_sae'],'checkpoint_sha256':e['sha256'],
                'sae_training_target_repo':r['sae_training_target_repo'],'target_repo_matches':r['target_repo_matches'],
                'training_weight_revision_published':False,'discovery_FVU':discfit['FVU'],'discovery_cosine':discfit['cosine'],
                'discovery_fit_qualified':discfit['qualified'],'evaluation_fit':evalfit,
                'discovery_user_end_fit':fit(discovery,1),'evaluation_user_end_fit':fit(evaluation,1),
                'n_cases':len(raw),'anchors':2,'raw_states_sha256':meta['states_sha256']}
            train=[w for w in meta['worlds']if w['analysis_split']=='discovery']
            candidates,support=math.mine(encoded['indices'],encoded['values'],train,receipt)
            vectors={};stats=[]
            for family in sorted({w['family']for w in train}):
                ww=[w for w in train if w['native_TSP']and w['family']==family]
                if not ww:continue
                ci=[w['indices']['control']for w in ww];ti=[w['indices']['trap']for w in ww]
                for anchor in(0,1):
                    delta=(hidden[ci,anchor]-hidden[ti,anchor]).mean(0)
                    approx=(reconstruction[ci,anchor]-reconstruction[ti,anchor]).mean(0)
                    norm=float(np.linalg.norm(delta))
                    stats.append({'family':family,'anchor':anchor,'n':len(ww),'raw_delta_norm':norm,
                        'SAE_reconstructed_delta_norm':float(np.linalg.norm(approx)),
                        'SAE_delta_cosine':cosine(delta,approx),'relative_delta_error':float(np.linalg.norm(delta-approx)/norm)if norm>0 else None})
            for c in candidates:
                fid=c['feature_id'];decoder=saved['W_dec'][:,fid].clone().float().numpy()
                vectors['f'+str(fid)]=decoder
                ww=[w for w in train if w['native_TSP']and w['family']==c['family']]
                delta=np.mean([hidden[w['indices']['control'],0]-hidden[w['indices']['trap'],0]for w in ww],axis=0)
                c['decoder_norm']=float(np.linalg.norm(decoder));c['decoder_cosine_to_raw_CminusT']=cosine(decoder,delta)
                c['signed_contribution_cosine_to_raw_CminusT']=cosine(decoder*c['discovery_mean_delta'],delta)
                c['feature_namespace']=f"{r['repo_id']}@{r['revision']}/layer{layer}/feature{fid}"
            target=ROOT/'sae'/key/f'k{k}'/f'layer{layer:02d}';target.mkdir(parents=True,exist_ok=False)
            np.savez_compressed(target/'anchors.npz',**encoded)
            np.savez_compressed(target/'candidate_decoders.npz',**vectors)
            dump(target/'receipt.json',receipt);dump(target/'discovery_candidates.json',{'candidates':candidates,'support':support})
            dump(target/'contrast_reconstruction.json',{'rows':stats})
            artifacts={f.relative_to(ROOT).as_posix():{'sha256':sha(f),'bytes':f.stat().st_size}for f in target.iterdir()if f.is_file()}
            completed.append({'checkpoint_id':ident,'model_key':key,'layer':layer,'top_k':k,'artifacts':artifacts})
            dump(ROOT/'completed.json',{'expected':320,'checkpoints':completed})
            del weights,saved,raw,hidden,reconstruction,encoded,rec,dec,fi,val;gc.collect();torch.cuda.empty_cache()
            absolute=folder.resolve();base=(ROOT/'private_SAE_cache').resolve()
            assert absolute.is_relative_to(base)and absolute!=base;shutil.rmtree(absolute)
            dump(ROOT/'status.json',{'stage':'completed_checkpoint','checkpoint':ident,'completed':len(completed),'expected':320})
    dump(ROOT/'complete.json',{'complete':True,'checkpoints':len(completed),'manifest_sha256':sha(ROOT/'completed.json'),'new_LLM_generations':0})
    dump(ROOT/'status.json',{'stage':'complete','completed':len(completed),'expected':320})


if __name__=='__main__':
    try:main()
    except Exception as e:
        dump(ROOT/'error.json',{'type':type(e).__name__,'message':str(e)[:1800]})
        raise
