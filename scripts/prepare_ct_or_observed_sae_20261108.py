"""Freeze all-layer SAE discovery using existing native baseline activations."""
import collections
import concurrent.futures
import copy
import json
from pathlib import Path
import zipfile
import requests
from scripts import ct_or_observed_dataset_20261108 as d

ROOT=d.ROOT;SOURCE=ROOT/'results/ct_or_observed_causal_20261108'
OUT=ROOT/'results/ct_or_observed_sae_20261108'


def main():
    OUT.mkdir(exist_ok=True);assert not(OUT/'plan.json').exists()
    catalog=d.read(ROOT/'results/cognitive_traps_type_features_20261103/official_sae_catalog_all_models.json')
    assert catalog['n_checkpoints']==320
    work=ROOT/'_workspace/ct_or_observed_sae_20261108';work.mkdir(parents=True,exist_ok=True)
    def verify(r):
        base='https://huggingface.co/'+r['repo_id']+'/resolve/'+r['revision']
        response=requests.get(base+'/config.json',timeout=45);response.raise_for_status();cfg=response.json()
        assert cfg['d_model']==r['d_model']and cfg['d_sae']==r['d_sae']and cfg['k']==r['top_k']
        assert cfg['base_model']==r['sae_training_target_repo']
        response=requests.get('https://huggingface.co/api/models/'+r['repo_id']+'/revision/'+r['revision'],params={'blobs':'true'},timeout=45)
        response.raise_for_status();meta=response.json();assert meta['sha']==r['revision']
        files={x['rfilename']:x for x in meta['siblings']}
        for e in r['entries']:
            f=files[e['filename']];assert f['lfs']['sha256']==e['sha256']and f['lfs']['size']==e['bytes']
        d.dump(work/(r['model_key']+'_k'+str(r['top_k'])+'_verification.json'),{'repo_id':r['repo_id'],'revision':r['revision'],'config':cfg,'all_layer_blob_hashes_match':True,'metadata':meta})
        return {'repo_id':r['repo_id'],'revision':r['revision'],'layers':len(r['entries']),'target_repo_matches':r['target_repo_matches']}
    with concurrent.futures.ThreadPoolExecutor(max_workers=4)as pool:verified=list(pool.map(verify,catalog['repositories']))
    prior=d.read(SOURCE/'plan_v2.json');cohorts=d.read(SOURCE/'cohorts.json');allcases=d.read(SOURCE/'cases.json')['cases']
    metadata={'models':{}}
    for key in prior['model_order']:
        folder=SOURCE/'recovered/runs'/key;comp=d.read(folder/'complete.json')
        for name,h in comp['artifacts'].items():assert d.sha(folder/name)==h['sha256']
        cases=[c for c in allcases if c['model_key']==key]
        baseline={r['case_id']:r for r in d.jsonl(folder/'baseline.jsonl')}
        indices={c['case_id']:i for i,c in enumerate(cases)}
        reval={w['world_id']:w for w in d.read(folder/'revalidation.json')['worlds']}
        worlds=[]
        for w in cohorts[key]:
            worlds.append(dict(w,native_TSP=reval[w['world_id']]['native_TSP'],
                indices={role:indices[cid]for role,cid in w['case_ids'].items()},
                counterfactual_baseline_correct=('counterfactual'in w['case_ids']and baseline[w['case_ids']['counterfactual']]['valid']and baseline[w['case_ids']['counterfactual']]['grade']['outcome']=='correct')))
        metadata['models'][key]={'cases':[{k:c[k]for k in('case_id','scenario_id','family','role','analysis_split','question')}for c in cases],
            'worlds':worlds,'layers':prior['models'][key]['num_hidden_layers'],'hidden_size':prior['models'][key]['hidden_size'],
            'LLM_repo':prior['models'][key]['id'],'LLM_revision':prior['models'][key]['revision'],
            'states_sha256':d.sha(folder/'baseline_states.npz'),'source_model_receipt_sha256':d.sha(folder/'model_receipt.json')}
    worker=ROOT/'experiments/jobs/ct_or_sae_observed_20261108.py'
    encoder=ROOT/'_workspace/cognitive_traps_rewrite_tsp_features_20261105/sae_source_v2/official_encoder.py'
    feature_math=ROOT/'scripts/ct_or_sae_observed_math_20261108.py'
    d.dump(OUT/'catalog.json',catalog);d.dump(OUT/'metadata.json',metadata)
    plan={'experiment_id':OUT.name,'client_date':'2026-11-08','dataset_version':'1.1.0','dataset_sha256':prior['dataset_sha256'],
        'source_experiment':str(SOURCE.relative_to(ROOT)).replace('\\','/'),'source_plan_sha256':d.sha(SOURCE/'plan_v2.json'),
        'model_order':['27b','9b','2b','35ba3b'],'worker_sha256':d.sha(worker),'encoder_sha256':d.sha(encoder),
        'feature_math_sha256':d.sha(feature_math),'catalog_sha256':d.sha(OUT/'catalog.json'),'metadata_sha256':d.sha(OUT/'metadata.json'),
        'n_checkpoints':320,'total_checkpoint_bytes':catalog['total_checkpoint_bytes'],'verified_repositories':verified,
        'download_concurrency':3,'batch_size':16,'new_LLM_generations':0,'new_LLM_weights_needed':False,
        'scope':'All320official K50/K100 SAEs on every decoder layer of2B/9B/27B/35B-A3B; both saved prompt_end and user_end anchors.',
        'model_match':'27B SAE target repository matches post-trained Qwen3.5-27B.2B/9B/35B use Base-trained SAEs as explicitly exploratory transfer. SAE training weight revision unpublished even for27B.',
        'encoding':'Official pinned demo: TopK(ReLU(h@W_enc.T+b_enc)), FP32, no b_dec subtraction, stable feature-ID tie break, zero fillers inactive.',
        'data_scope':'Prior source-TSP model/world cohorts only, not all138worlds. Previously captured fixed BF16 states; native TSP eligibility and discovery/evaluation splits retained.',
        'primary_anchor':'prompt_end; user_end is a prespecified secondary readout on the same features, not a second independent sample.',
        'fit':'Pooled discovery all-role centered FVU<=1 and mean cosine>=0.5, prompt_end. Fit filter precedes global ranking. Report heldout and user_end fit separately.',
        'discovery':'Within each model/type, at least3nativeTSP discovery worlds. Positive TopK coefficients. Signed ratio(C-T)/(C+T), zeros tie0. Mean>=.2 and at least2/3positive. Both C-high and T-high branches.',
        'specificity':'paired_contrast branch: shared C/T difference only. type_enriched branch additionally exceeds other-type discovery TSP mean signed ratio by>=.1 with>=3background worlds. Neither proves semantic selectivity.',
        'selection':'For each model/type/K/direction/branch, up to2features from distinctlayers; rank only discovery ratio/enrichment, consistency, FVU, layer, ID. No evaluation replacement.',
        'heldout':'Same selected feature coordinate, require>=2evaluation nativeTSP worlds, at least2/3positive signed ratios and mean>=.2. Report exact sign p and Holm over all selected tests as supplementary; no power claim with smalln.',
        'feature_namespace':'repo@revision/layer/feature; IDs across models/layers/SAE repositories are not equivalent.',
        'interpretation':'Candidate contrast components, not verified reasoning features. Reconstruction quality is distinct from semantic and causal validity. No SAE-based steering success claimed by this encoding-only study.',
        'prior_direction_link':'Reconstruct discovery mean C-T from SAE coefficients and compare with raw same-layer difference. Per-feature decoder contribution cosine is descriptive, not a causal test.',
        'all_sources_frozen_before_any_new_SAE_encoding':True}
    d.dump(OUT/'plan.json',plan)
    with zipfile.ZipFile(OUT/'bundle.zip','x',compression=zipfile.ZIP_DEFLATED,compresslevel=1)as z:
        z.write(worker,'worker.py');z.write(encoder,'official_encoder.py');z.write(feature_math,'feature_math.py')
        for name in('plan.json','catalog.json','metadata.json'):z.write(OUT/name,name)
        for key in prior['model_order']:
            for name in('baseline_states.npz','model_receipt.json'):
                z.write(SOURCE/'recovered/runs'/key/name,'inputs/'+key+'/'+name)
    h=d.sha(OUT/'bundle.zip');d.dump(OUT/'bundle_manifest.json',{'sha256':h,'bytes':(OUT/'bundle.zip').stat().st_size})
    start="""from pathlib import Path
import zipfile,subprocess,sys,json,hashlib
p=Path('/content/ctor_sae_bundle.zip');assert hashlib.sha256(p.read_bytes()).hexdigest()==BUNDLE_SHA
r=Path('/content/ctor_sae_20261108');assert not r.exists();r.mkdir()
with zipfile.ZipFile(p)as z:
 assert all(not n.startswith('/')and '..'not in Path(n).parts for n in z.namelist())
 z.extractall(r)
f=(r/'worker.log').open('w')
p=subprocess.Popen([sys.executable,str(r/'worker.py')],cwd=r,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
print(json.dumps({'started':True,'pid':p.pid}))
""".replace('BUNDLE_SHA',repr(h))
    (OUT/'start.py').write_text(start,encoding='utf-8')
    (OUT/'status.py').write_text("from pathlib import Path\nimport json,collections\nr=Path('/content/ctor_sae_20261108')\nfor name in('status.json','error.json','complete.json'):\n p=r/name\n if p.exists():print(name,p.read_text())\np=r/'completed.json'\nif p.exists():print('by_model',dict(collections.Counter(x['model_key']for x in json.loads(p.read_text())['checkpoints'])))\n",encoding='utf-8')
    (OUT/'pack.py').write_text("from pathlib import Path\nimport zipfile,json,hashlib\nr=Path('/content/ctor_sae_20261108');assert (r/'complete.json').exists()or(r/'error.json').exists()\np=Path('/content/ctor_sae_results.zip')\nwith zipfile.ZipFile(p,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1)as z:\n for f in r.rglob('*'):\n  if f.is_file()and'private_SAE_cache'not in f.parts and'inputs'not in f.parts and'__pycache__'not in f.parts:z.write(f,f.relative_to(r).as_posix())\nprint(json.dumps({'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}))\n",encoding='utf-8')
    print(json.dumps({'prepared':True,'checkpoints':320,'SAE_weight_GB':catalog['total_checkpoint_bytes']/1e9,
        'new_LLM_generations':0,'input_bundle_bytes':(OUT/'bundle.zip').stat().st_size,'model_match_primary':'27b'}))


if __name__=='__main__':main()
