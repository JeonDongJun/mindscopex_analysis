"""Freeze a discovery-only, 27B SAE causal/calibrated follow-up bundle."""
from pathlib import Path
import hashlib,json,zipfile
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/'results/ct_or_observed_sae_20261108'
OLD=ROOT/'results/ct_or_observed_causal_20261108'
OUT=ROOT/'results/ct_or_sae_followup_20261114'
FAMILIES=('belief_bias','conditional_direction')
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x):Path(p).parent.mkdir(parents=True,exist_ok=True);Path(p).write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')

def main():
    OUT.mkdir(exist_ok=True)
    assert not(OUT/'plan.json').exists(),'Do not silently overwrite a frozen experiment'
    prior=read(OLD/'plan_v2.json');meta=read(SRC/'metadata.json')['models']['27b']
    worlds=[w for w in meta['worlds']if w['family']in FAMILIES and w['native_TSP']]
    cids={cid for w in worlds for cid in w['case_ids'].values()}
    cases=[c for c in read(OLD/'cases.json')['cases']if c['model_key']=='27b'and c['case_id']in cids]
    repos=[r for r in read(SRC/'catalog.json')['repositories']if r['model_key']=='27b']
    legacy=read(OLD/'recovered/runs/27b/frozen_selection.json')['families']
    screen=[];sites=[];checkpoints={}
    for repo in repos:
        k=repo['top_k']
        for layer in range(meta['layers']):
            folder=SRC/'recovered/sae/27b'/f'k{k}'/f'layer{layer:02d}'
            receipt=read(folder/'receipt.json')
            for r in read(folder/'contrast_reconstruction.json')['rows']:
                if r['family']not in FAMILIES:continue
                # All metrics in contrast_reconstruction are DISCOVERY only.
                fit=receipt['discovery_FVU']if r['anchor']==0 else receipt['discovery_user_end_fit']['FVU']
                cosine=receipt['discovery_cosine']if r['anchor']==0 else receipt['discovery_user_end_fit']['cosine']
                screen.append(dict(r,top_k=k,layer=layer,FVU=fit,cosine=cosine,qualified=fit<=1 and cosine>=.5,checkpoint_id=receipt['checkpoint_id']))
        for family in FAMILIES:
            qq=[r for r in screen if r['family']==family and r['top_k']==k and r['qualified']]
            qq.sort(key=lambda r:(-r['SAE_delta_cosine'],r['relative_delta_error'],-r['layer'],r['anchor']))
            best=qq[0]
            # One best-discovery contrast-preserving site plus the previously frozen
            # successful raw site. This deliberately differs from lowest-FVU selection.
            wanted=[(best['layer'],best['anchor'],'best_discovery_contrast'),(*legacy[family]['steering']['site'],'legacy_raw_site')]
            for layer,anchor,reason in wanted:
                if any(s['family']==family and s['top_k']==k and s['layer']==layer and s['anchor']==anchor for s in sites):continue
                receipt=read(SRC/'recovered/sae/27b'/f'k{k}'/f'layer{layer:02d}'/'receipt.json')
                cp=receipt['checkpoint_id'];entry=next(e for e in repo['entries']if e['layer']==layer)
                checkpoints[cp]={n:receipt[n]for n in('checkpoint_id','model_key','repo_id','revision','layer','top_k','d_sae','checkpoint_sha256','target_repo_matches')}
                checkpoints[cp].update(filename=entry['filename'],bytes=entry['bytes'])
                sites.append({'id':f'{family}_k{k}_L{layer}_a{anchor}','family':family,'checkpoint_id':cp,'top_k':k,'layer':layer,'anchor':anchor,'reason':reason})
    dump(OUT/'cases.json',{'cases':cases});dump(OUT/'worlds.json',worlds);dump(OUT/'sites.json',{'sites':sites,'checkpoints':checkpoints})
    dump(OUT/'all_layer_screen.json',{'uses_evaluation':False,'rows':screen})
    worker=ROOT/'experiments/jobs/ct_or_sae_followup_20261114.py'
    helper=OLD/'recovered/worker_cf_v2.py';encoder=SRC/'recovered/official_encoder.py'
    sources={p.relative_to(OLD/'recovered').as_posix():sha(p)for p in(OLD/'recovered/scripts').glob('*.py')}
    plan={'experiment_id':OUT.name,'client_date':'2026-11-14','model_key':'27b','model':prior['models']['27b'],'system':prior['system'],
        'source_dataset_sha256':prior['dataset_sha256'],'families':list(FAMILIES),'worker_sha256':sha(worker),'helper_sha256':sha(helper),'encoder_sha256':sha(encoder),'sources':sources,
        'input_hashes':{n:sha(OUT/n)for n in('cases.json','worlds.json','sites.json','all_layer_screen.json')},
        'sparse_sizes':[1,4,16,64],'candidate_pool':16,'fractions':[.25,.5,1.0],'steering_sizes':[1,4,16],'max_generations':1600,
        'software':{'transformers':'5.21.0','accelerate':'1.15.0','huggingface_hub':'1.33.0','numpy':'2.4.6'},
        'design':'All64layers x2anchors x2SAEs screened from prior DISCOVERY contrasts; per type/K keep best contrast-preserving site and prior frozen raw site. No heldout fit used.',
        'diagnostic':'Oracle full SAE-code C-T patch preserving original error; sparse top1/4/16/64 per-case coefficient contribution; full raw patch and error-only patch. Oracle conditions are diagnostics, never reported as deployable steering.',
        'candidate_selection':'Top16 absolute discovery mean code-delta candidates, ranked by actual small individual feature intervention first-token margin gain on all fresh discovery TSPs; final policies selected using complete discovery C/T/CF answers.',
        'steering':'h_new=h+fraction*sum(discovery_mean(z_C-z_T)_j*D_j), not residual-norm normalized; fractions .25,.5,1.0. Natural calibrated additive doses, not exact latent clamping.',
        'evaluation':'Freeze discovery-selected policy before intervention evaluation. Fixed additive vector never reads an evaluation control state. Existing exposed evaluation cohort: exploratory, not a new holdout.',
        'limitations':['Only two 27B types, small existing cohort.','All layers screened observationally, only shortlisted sites causally tested.','Same-token prefill intervention only; no decoding intervention in this stage.','First-token margin only screens candidates; full answer outcomes decide final discovery selection.','SAE coefficients reencoded after BF16 edits can spill over to other features.']}
    dump(OUT/'plan.json',plan)
    prompts=read(OLD/'recovered/runs/27b/prompts.json')
    dump(OUT/'prompts.json',{cid:prompts[cid]for cid in cids})
    with zipfile.ZipFile(OUT/'bundle.zip','x',compression=zipfile.ZIP_DEFLATED)as z:
        z.write(worker,'worker.py');z.write(helper,'native_helpers.py');z.write(encoder,'official_encoder.py')
        for n in('plan.json','cases.json','worlds.json','sites.json','all_layer_screen.json','prompts.json'):z.write(OUT/n,n)
        for n in sources:z.write(OLD/'recovered'/n,n)
    dump(OUT/'bundle_manifest.json',{'bytes':(OUT/'bundle.zip').stat().st_size,'sha256':sha(OUT/'bundle.zip')})
    print(json.dumps({'worlds':len(worlds),'cases':len(cases),'sites':len(sites),'checkpoints':len(checkpoints),'bundle_bytes':(OUT/'bundle.zip').stat().st_size}))
if __name__=='__main__':main()
