"""Freeze actual rewritten TSP cohorts before collecting all-layer states."""
from __future__ import annotations
import csv
import hashlib
import json
import shutil
import zipfile
from collections import Counter,defaultdict
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
ID='cognitive_traps_rewrite_tsp_features_20261105'
OUT=ROOT/'results'/ID;WORK=ROOT/'_workspace'/ID
ROLES=('source_control','matched_control','candidate','wrapper_replication')
MODELS=('2b','9b','27b','35ba3b')


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


def main():
    OUT.mkdir(exist_ok=True);WORK.mkdir(exist_ok=True);source=WORK/'source';source.mkdir(exist_ok=True)
    assert not (OUT/'capture_plan.json').exists()
    path=ROOT/'experiments/assets/cognitive_traps_four_model_transfer_20261103/all.json'
    cases=[c for c in load(path)['cases'] if c['rewrite_role'] in ROLES]
    assert len(cases)==700 and len({c['scenario_id'] for c in cases})==175
    with (ROOT/'results/cognitive_traps_tsp_steering_20261104/report/rewrite175_all_worlds.csv').open(encoding='utf-8-sig',newline='') as f:grades=list(csv.DictReader(f))
    cohorts={};summary=[]
    for model in MODELS:
        group=[r for r in grades if r['model']==model];assert len(group)==175
        worlds=[]
        # Split within each model/type strict TSP cohort, deterministically before activations.
        strict_by_type=defaultdict(list)
        for r in group:
            if r['is_strict_TSP']=='True':strict_by_type[r['family']].append(r['scenario_id'])
        assignment={}
        for family,ww in strict_by_type.items():
            ww.sort(key=lambda w:hashlib.sha256(('rewrite_TSP_split_v1|'+model+'|'+w).encode()).hexdigest())
            nd=min(max(round(.6*len(ww)),3),len(ww)-3) if len(ww)>=6 else len(ww)
            for i,w in enumerate(ww):assignment[w]='discovery' if i<nd else 'direction_check'
        for r in group:
            outcomes={role:r[role+'_outcome'] for role in ROLES}
            strict=all(outcomes[x]=='correct' for x in ROLES[:2]) and all(outcomes[x]=='lure' for x in ROLES[2:])
            both_correct=all(x=='correct' for x in outcomes.values())
            assert strict==(r['is_strict_TSP']=='True')
            split=assignment[r['scenario_id']] if strict else ('discovery' if int(hashlib.sha256(('background_split_v1|'+model+'|'+r['scenario_id']).encode()).hexdigest()[:8],16)%10<6 else 'direction_check')
            worlds.append({'scenario_id':r['scenario_id'],'family':r['family'],'strict_TSP':strict,'source_TSP':r['is_source_TSP']=='True','all_four_correct':both_correct,'analysis_split':split,'case_ids':{role:r[role+'_case_id'] for role in ROLES},'outcomes':outcomes})
        cohorts[model]=worlds
        summary.append({'model':model,'strict_TSP':sum(w['strict_TSP'] for w in worlds),'all_four_correct':sum(w['all_four_correct'] for w in worlds),'families':dict(Counter(w['family'] for w in worlds if w['strict_TSP']))})
        oldpath=ROOT/'results/cognitive_traps_four_model_transfer_20261103/runs'/model/'behavior.jsonl'
        old={r['case_id']:r for r in map(json.loads,oldpath.read_text(encoding='utf-8').splitlines())}
        picked={c['case_id']:{'prompt':old[c['case_id']]['prompt'],'generated_ids':old[c['case_id']]['generated_ids'],'score_text':old[c['case_id']]['score_text']} for c in cases}
        dump(source/f'old_{model}.json',{'source_sha256':sha(oldpath),'cases':picked})
    dump(source/'cases.json',{'cases':cases});dump(source/'cohorts.json',{'models':cohorts})
    shutil.copyfile(ROOT/'_workspace/cognitive_traps_multi_feature_20261104/source/native_parent.py',source/'native_parent.py')
    shutil.copyfile(ROOT/'experiments/jobs/cognitive_traps_rewrite_capture_20261105.py',source/'capture.py')
    shutil.copyfile(ROOT/'results/cognitive_traps_type_features_20261103/official_sae_catalog_all_models.json',source/'catalog.json')
    oldplan=load(ROOT/'results/cognitive_traps_multi_feature_20261104/frozen_plan.json')
    plan={'experiment_id':ID,'freeze':'before new rewrite activations','models':oldplan['models'],'model_order':list(MODELS),'system':oldplan['system'],'software':oldplan['software'],
          'input_scope':'All 175 rewritten source situations, four independent core-role prompts per model (700 each). Exclude original-trap and layout probes.',
          'TSP_scope':'Both controls correct and both trap expressions designated lure in historical adjudicated outputs. New full token reproduction required for all strict TSP roles.',
          'nonTSP_scope':'All four-role worlds included as discovery/direction-check backgrounds; historical outcome labels, newly verify first generated token only.',
          'capture':'All 160 decoder layers, prompt_end primary and user_end secondary, raw BF16 uint16 views; no generated-token anchor.',
          'generation':'OFF, BF16 unquantized, SDPA, greedy batch1 seed42. Strict TSP: full64max exact old token match; all other prompts: first token only.',
          'split':'Model/type-specific deterministic world split. TSP n>=6: roughly60% discovery with at least3 each half; n<6: all discovery, explicitly case-level exploratory. Background hash60/40. All roles in same world stay together.',
          'not_independent_benchmark':'Adaptive9B-generated rewrites; TSP selection uses historical behavior. Direction-check is new-activation heldout within this adaptive set, not new-template causal confirmation.',
          'no_steering':True,'worker_sha256':sha(source/'capture.py'),
          'source_sha256':{p.name:sha(p) for p in source.iterdir() if p.is_file() and p.name!='capture.py'}}
    dump(source/'capture_plan.json',plan);dump(OUT/'capture_plan.json',plan);dump(OUT/'cohorts.json',{'models':cohorts});dump(OUT/'cohort_summary.json',{'models':summary})
    driver='''import importlib.metadata,json,os,subprocess,sys,time,hashlib,re
from pathlib import Path
root=Path(__file__).resolve().parent.parent;source=root/'source'
os.environ['HF_HOME']=str(root/'hf_cache');os.environ['HF_HUB_DISABLE_XET']='1';os.environ['TOKENIZERS_PARALLELISM']='false';os.environ['HF_HUB_DOWNLOAD_TIMEOUT']='120'
def dump(p,x):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2)+'\\n');t.replace(p)
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
try:
 plan=json.loads((source/'capture_plan.json').read_text())
 if importlib.metadata.version('transformers')!=plan['software']['transformers']:subprocess.run([sys.executable,'-m','pip','install','--quiet','transformers=='+plan['software']['transformers']],check=True)
 from huggingface_hub import snapshot_download
 for key in plan['model_order']:
  if (root/'runs'/key/'capture_completion.json').exists():continue
  m=plan['models'][key];dump(root/'driver_status.json',{'stage':'model_download','model':key,'unix':time.time()})
  snapshot=Path(snapshot_download(m['id'],revision=m['revision'],max_workers=6,allow_patterns=['*.json','*.jinja','*.model','*.tiktoken','merges.txt','vocab.json','*.safetensors']))
  hashes={p.relative_to(snapshot).as_posix():sha(p) for p in snapshot.rglob('*') if p.is_file()}
  for e in m['shards']:assert hashes[e['path']]==e['sha256']
  assert hashes['config.json']==m['config_sha256']
  dump(root/f'snapshot_{key}.json',{'snapshot_path':str(snapshot),'model_id':m['id'],'revision':m['revision'],'files_sha256':hashes})
  dump(root/'driver_status.json',{'stage':'capture','model':key,'unix':time.time()})
  with (root/f'capture_{key}.log').open('a') as log:subprocess.run([sys.executable,str(source/'capture.py'),'--model',key],stdout=log,stderr=subprocess.STDOUT,cwd=root,check=True)
 dump(root/'capture_all_complete.json',{'status':'complete','models':plan['model_order']})
 dump(root/'driver_status.json',{'stage':'capture_all_complete','unix':time.time()})
except Exception as e:
 dump(root/'driver_failure.json',{'type':type(e).__name__,'message':re.sub(r'https?://\\S+','[URL]',str(e))[:1000]})
 raise
'''
    (source/'capture_driver.py').write_text(driver,encoding='utf-8')
    files={p.relative_to(source).as_posix():{'sha256':sha(p),'bytes':p.stat().st_size} for p in source.rglob('*') if p.is_file()}
    bundle=WORK/'capture_bundle.zip'
    with zipfile.ZipFile(bundle,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for n in files:z.write(source/n,n)
        z.writestr('MANIFEST.json',json.dumps(files))
    manifest={'sha256':sha(bundle),'bytes':bundle.stat().st_size,'files':files};dump(OUT/'capture_bundle_manifest.json',manifest)
    start=f'''import hashlib,json,subprocess,sys\nfrom pathlib import Path\nfrom zipfile import ZipFile\nroot=Path('/content/{ID}');bundle=root/'capture_bundle.zip';assert hashlib.sha256(bundle.read_bytes()).hexdigest()=={sha(bundle)!r}\nsource=root/'source';source.mkdir()\nwith ZipFile(bundle) as z:\n for n,r in json.loads(z.read('MANIFEST.json')).items():\n  raw=z.read(n);assert hashlib.sha256(raw).hexdigest()==r['sha256'];p=source/n;assert p.resolve().is_relative_to(source.resolve());p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(raw)\nwith (root/'capture_driver.log').open('x') as log:proc=subprocess.Popen([sys.executable,str(source/'capture_driver.py')],cwd=root,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)\n(root/'capture_launch.json').write_text(json.dumps({{'pid':proc.pid,'bundle_sha256':{sha(bundle)!r}}})+'\\n')\nprint(json.dumps({{'started':'capture','pid':proc.pid}}))\n'''
    (WORK/'start_capture.py').write_text(start,encoding='utf-8')
    print(json.dumps({'models':summary,'bundle_sha256':sha(bundle),'bytes':bundle.stat().st_size},ensure_ascii=False))


if __name__=='__main__':main()
