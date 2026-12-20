"""Freeze decoder interventions using discovery-only latent data, never heldout fits."""
from pathlib import Path
import hashlib,json,zipfile
from collections import Counter
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/'results/ct_or_observed_sae_20261108'
OLD=ROOT/'results/ct_or_observed_causal_20261108'
OUT=ROOT/'results/ct_or_sae_steering_20261108'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x):Path(p).parent.mkdir(parents=True,exist_ok=True);Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def unit(v):
    v=np.asarray(v,dtype='float64');n=np.linalg.norm(v)
    if not n>1e-8:raise ValueError('Zero intervention vector')
    return(v/n).astype('float32')
def coefficients(ids,vals,worlds,fid,role):
    return np.array([float(vals[w['indices'][role],0][ids[w['indices'][role],0]==fid].sum())for w in worlds])


def main():
    OUT.mkdir(exist_ok=True);assert not(OUT/'plan.json').exists()
    prior=read(OLD/'plan_v2.json');meta=read(SRC/'metadata.json')['models'];cat=read(SRC/'catalog.json')
    assert sha(OLD/'cases.json')==prior['cases_sha256']
    cfgs=[];vectors={};checkpoints={};legacy={};families={}
    for key,mm in meta.items():
        with np.load(OLD/'recovered/runs'/key/'baseline_states.npz')as zz:
            states=np.stack([zz[c['case_id']]for c in mm['cases']]).view('uint16')
        # Convert BF16 bits exactly in NumPy without importing GPU libraries.
        states=(states.astype('uint32')<<16).view('float32')
        legacy[key]=read(OLD/'recovered/runs'/key/'frozen_selection.json')['families']
        for fam,l in legacy[key].items():
            if l.get('steering'):
                vectors[f'legacy_{key}_{fam}']=np.load(OLD/'recovered/runs'/key/l['direction_file'])
        train=[w for w in mm['worlds']if w['native_TSP']and w['analysis_split']=='discovery']
        families[key]=[]
        for fam in sorted({w['family']for w in train}):
            ww=[w for w in train if w['family']==fam]
            if len(ww)<3:continue
            families[key].append(fam)
            for repo in[r for r in cat['repositories']if r['model_key']==key]:
                k=repo['top_k'];qual=[]
                for layer in range(mm['layers']):
                    p=SRC/'recovered/sae'/key/f'k{k}'/f'layer{layer:02d}'
                    receipt=read(p/'receipt.json')
                    if not receipt['discovery_fit_qualified']:continue
                    cc=[c for c in read(p/'discovery_candidates.json')['candidates']if c['family']==fam and c['branch']=='paired_contrast']
                    if cc:qual.append((receipt['discovery_FVU'],layer,p,cc,receipt))
                for _,layer,p,cc,receipt in sorted(qual,key=lambda x:(x[0],-x[1]))[:2]:
                    cp=receipt['checkpoint_id'];entry=next(e for e in repo['entries']if e['layer']==layer)
                    checkpoints[cp]={k:receipt[k]for k in('checkpoint_id','model_key','repo_id','revision','layer','top_k','d_sae','checkpoint_sha256','discovery_FVU','discovery_cosine','target_repo_matches')}
                    checkpoints[cp].update(filename=entry['filename'],bytes=entry['bytes'],d_model=repo['d_model'])
                    with np.load(p/'anchors.npz')as z:ids=z['indices'];vals=z['values']
                    with np.load(p/'candidate_decoders.npz')as z:dec={n:z[n]for n in z.files}
                    chosen={}
                    for name,sign in(('control_high',1),('trap_high',-1)):
                        rr=sorted([c for c in cc if c['direction']==name],key=lambda c:(-c['discovery_mean_ratio'],-c['discovery_positive'],c['feature_id']))
                        chosen[name]=[]
                        for c in rr:
                            fid=c['feature_id'];delta=coefficients(ids,vals,ww,fid,'control')-coefficients(ids,vals,ww,fid,'trap')
                            weight=float(np.median(delta))
                            if weight*sign>0:chosen[name].append({'feature_id':fid,'weight':weight,'discovery_mean_ratio':c['discovery_mean_ratio']})
                    C=chosen['control_high'];T=chosen['trap_high']
                    modes={'single_C_up':C[:1],'single_T_down':T[:1],'multi_C_up':C[:2],'multi_signed':C[:2]+T[:2]}
                    raw=np.mean([states[w['indices']['control'],layer,0]-states[w['indices']['trap'],layer,0]for w in ww],axis=0)
                    rawid=f'raw_{key}_{fam}_{cp}';vectors[rawid]=unit(raw)
                    for mode,features in modes.items():
                        if not features or(mode.startswith('multi')and len(features)<2):continue
                        v=sum(f['weight']*dec['f'+str(f['feature_id'])]for f in features)
                        ident=f'{key}_{fam}_{cp}_{mode}';vectors[ident]=unit(v)
                        cfgs.append({'id':ident,'model_key':key,'family':fam,'checkpoint_id':cp,'layer':layer,'anchor':0,'top_k':k,'mode':mode,
                            'features':features,'raw_same_site_vector':rawid,'discovery_worlds':[w['world_id']for w in ww],
                            'unscaled_vector_norm':float(np.linalg.norm(v))})
    dump(OUT/'candidates.json',{'configs':cfgs,'checkpoints':checkpoints,'legacy':legacy,'families':families})
    np.savez_compressed(OUT/'vectors.npz',**vectors)
    (OUT/'cases.json').write_bytes((OLD/'cases.json').read_bytes());(OUT/'metadata.json').write_bytes((SRC/'metadata.json').read_bytes())
    worker=ROOT/'experiments/jobs/ct_or_sae_steering_20261108.py';encoder=SRC/'recovered/official_encoder.py'
    helper=OLD/'recovered/worker_cf_v2.py';assert sha(helper)==prior['worker_sha256']
    source=OLD/'recovered/scripts';source_files={str(p.relative_to(OLD/'recovered')).replace('\\','/'):sha(p)for p in source.glob('*.py')}
    plan={'experiment_id':OUT.name,'dataset_version':'1.1.0','dataset_sha256':prior['dataset_sha256'],'client_date':'2026-11-08',
        'model_order':['27b','9b','2b','35ba3b'],'models':prior['models'],'native':prior['native'],'system':prior['system'],
        'worker_sha256':sha(worker),'native_helpers_sha256':sha(helper),'official_encoder_sha256':sha(encoder),'source_sha256':source_files,
        'cases_sha256':sha(OUT/'cases.json'),'metadata_sha256':sha(OUT/'metadata.json'),'candidates_sha256':sha(OUT/'candidates.json'),'vectors_sha256':sha(OUT/'vectors.npz'),
        'fractions':[.03,.1,.3],'seeds':[1108,2108,3108],'min_discovery':3,'probe_cases':3,'full_candidates_per_group':2,'max_generations_per_model':2400,
        'scope':'All four pinned native BF16 models, subject to physically sufficient available GPU memory. Hardware-unavailable targets explicitly recorded; no silent quantization/offload.',
        'layers':'Two lowest discovery-FVU qualified layers per model/SAE/family, from previous all320-layer scan. Anchor0 prompt_end. No heldout fit or coefficient used for selection.',
        'features':'Paired-contrast discovery candidates, median C-T coefficients, sign-consistent;single C-up,single T-down,multi C-up,multi signed(top2C+top2T). Same-layer only.',
        'steering':'h_new=h+alpha*norm(h)*normalize(sum median_delta_j*D_j); original reconstruction error retained. BF16-rounded after state is reencoded with exact full SAE encoder TopK.',
        'probe':'Mean discovery trap first-token gold-versus-lure alias margin gain; max3hash-first worlds. Top2 configurations per family/K/mode receive full-answer discovery C/T/CF testing.',
        'selection':'Max discovery trap corrections minus previously-correct control damage minus previously-correct CF damage; ties loweralpha,layer,ID. Nonpositive selections explicitly flagged, not silently hidden.',
        'evaluation':'Freeze before querying intervention evaluation outputs. Every selected K/mode tested C/T/CF; best single and best multi per family additionally compared. Native TSP revalidated in this execution.',
        'controls':'Best discovery SAE policy/family: raw same layer+alpha, prior frozen best raw steering, negative SAE,3orthogonal random directions,3random same-SAE feature groups,reconstruction-only. Identity error-preserving reconstruction tested at each used checkpoint.',
        'limitations':['Previously observed evaluation cohort; exploratory intervention study, not novel confirmatory holdout.','Only27B SAE target repository matches; others Base transfer.','Only prompt_end prefill edited.','Small per-type sample; feature labels not semantically verified.'],
        'software':{'transformers':'5.21.0','accelerate':'1.15.0','huggingface_hub':'1.33.0','numpy':'2.4.6'},'TF32':False}
    dump(OUT/'plan.json',plan)
    with zipfile.ZipFile(OUT/'bundle.zip','x',compression=zipfile.ZIP_DEFLATED)as z:
        z.write(worker,'worker.py');z.write(helper,'native_helpers.py');z.write(encoder,'official_encoder.py')
        for n in('plan.json','cases.json','metadata.json','candidates.json','vectors.npz'):z.write(OUT/n,n)
        for name,h in source_files.items():z.write(OLD/'recovered'/name,name)
        for key in meta:
            for name in('baseline.jsonl','prompts.json','baseline_states.npz'):z.write(OLD/'recovered/runs'/key/name,f'inputs/{key}/{name}')
    dump(OUT/'bundle_manifest.json',{'bytes':(OUT/'bundle.zip').stat().st_size,'sha256':sha(OUT/'bundle.zip')})
    print(json.dumps({'configs':len(cfgs),'by_model':dict(Counter(c['model_key']for c in cfgs)),'checkpoints':len(checkpoints),'bundle_bytes':(OUT/'bundle.zip').stat().st_size}))


if __name__=='__main__':main()
