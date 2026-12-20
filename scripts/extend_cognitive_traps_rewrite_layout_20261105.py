"""Before SAE outputs: add all existing original/layout diagnostics, keep primary fixed."""
from pathlib import Path
import datetime as dt
import hashlib
import json
import shutil
import zipfile

ROOT=Path(__file__).resolve().parents[1];ID='cognitive_traps_rewrite_tsp_features_20261105';WORK=ROOT/'_workspace'/ID;OUT=ROOT/'results'/ID
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


def bundle(source,name,worker):
    files={p.relative_to(source).as_posix():{'sha256':sha(p),'bytes':p.stat().st_size} for p in source.rglob('*') if p.is_file() and '__pycache__' not in p.parts}
    archive=WORK/f'{name}_bundle.zip'
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for n in files:z.write(source/n,n)
        z.writestr('MANIFEST.json',json.dumps(files))
    dump(OUT/f'{name}_bundle_manifest.json',{'sha256':sha(archive),'bytes':archive.stat().st_size,'files':files})
    code=f'''import hashlib,json,subprocess,sys\nfrom pathlib import Path\nfrom zipfile import ZipFile\nroot=Path('/content/{ID}');b=root/'{name}_bundle.zip';assert hashlib.sha256(b.read_bytes()).hexdigest()=={sha(archive)!r}\ns=root/{source.name!r};s.mkdir()\nwith ZipFile(b) as z:\n for n,r in json.loads(z.read('MANIFEST.json')).items():\n  raw=z.read(n);assert hashlib.sha256(raw).hexdigest()==r['sha256'];p=s/n;assert p.resolve().is_relative_to(s.resolve());p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(raw)\nwith (root/'{name}_driver.log').open('x') as log:p=subprocess.Popen([sys.executable,str(s/{worker!r})],cwd=root,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)\n(root/'{name}_launch.json').write_text(json.dumps({{'pid':p.pid,'bundle_sha256':{sha(archive)!r}}})+'\\n')\nprint(json.dumps({{'started':{name!r},'pid':p.pid}}))\n'''
    (WORK/f'start_{name}.py').write_text(code,encoding='utf-8')


def main():
    source=WORK/'extra_source';source.mkdir(exist_ok=False)
    all_cases=read(ROOT/'experiments/assets/cognitive_traps_four_model_transfer_20261103/all.json')['cases']
    extra=[c for c in all_cases if c['rewrite_role'] not in ('source_control','matched_control','candidate','wrapper_replication')]
    assert len(extra)==262
    dump(source/'cases.json',{'cases':extra})
    for model in ('2b','9b','27b','35ba3b'):
        oldpath=ROOT/'results/cognitive_traps_four_model_transfer_20261103/runs'/model/'behavior.jsonl'
        old={r['case_id']:r for r in map(json.loads,oldpath.read_text(encoding='utf-8').splitlines())}
        dump(source/f'old_{model}.json',{'source_sha256':sha(oldpath),'cases':{c['case_id']:{k:old[c['case_id']][k] for k in ('prompt','generated_ids','score_text','outcome')} for c in extra}})
    for name in ('native_parent.py','cohorts.json'):shutil.copyfile(WORK/'source'/name,source/name)
    code=(ROOT/'experiments/jobs/cognitive_traps_rewrite_capture_20261105.py').read_text(encoding='utf-8')
    for old,new in [('700','262'),('capture_completion.json','capture_extra_completion.json'),('capture_metadata.json','capture_extra_metadata.json'),('behavior_reproduction.json','behavior_extra_reproduction.json'),('model_receipt.json','model_extra_receipt.json'),('status.json','extra_status.json'),("f'layer{layer:02d}.npz'","f'extra_layer{layer:02d}.npz'")]:
        assert old in code;code=code.replace(old,new)
    (source/'capture_extra.py').write_text(code,encoding='utf-8')
    plan=read(OUT/'capture_plan.json');plan.update(input_scope='Remaining262 existing rewritten-dataset inputs per model: original_trap175 and layout87. Diagnostic only; original700 primary cases unchanged.',worker_sha256=sha(source/'capture_extra.py'),source_sha256={p.name:sha(p) for p in source.iterdir() if p.is_file() and p.name!='capture_extra.py'})
    dump(source/'capture_plan.json',plan);dump(OUT/'extra_capture_plan.json',plan)
    driver=(WORK/'source/capture_driver.py').read_text(encoding='utf-8')
    driver=driver.replace("source=root/'source'","source=root/'extra_source'")
    for old,new in [('capture_completion.json','capture_extra_completion.json'),("str(source/'capture.py')","str(source/'capture_extra.py')"),('driver_status.json','extra_driver_status.json'),("f'capture_{key}.log'","f'extra_capture_{key}.log'"),('capture_all_complete.json','extra_capture_all_complete.json'),('driver_failure.json','extra_driver_failure.json')]:
        assert old in driver;driver=driver.replace(old,new)
    driver=driver.replace('try:\n    plan=',"while not (root/'capture_all_complete.json').exists():\n    if (root/'driver_failure.json').exists():raise RuntimeError('Primary capture failed')\n    time.sleep(5)\ntry:\n    plan=")
    (source/'extra_driver.py').write_text(driver,encoding='utf-8')
    bundle(source,'extra','extra_driver.py')
    # New execution worker extends inputs without changing primary encoding mathematics.
    s2=WORK/'sae_source_v2';s2.mkdir(exist_ok=False)
    for name in ('official_encoder.py','catalog.json','cohorts.json','contrast_math.py'):shutil.copyfile(WORK/'sae_source'/name,s2/name)
    worker=(ROOT/'experiments/jobs/cognitive_traps_rewrite_sae_20261105.py').read_text(encoding='utf-8')
    def replace(old,new):
        nonlocal worker
        assert old in worker,old;worker=worker.replace(old,new)
    replace("while not (root/'capture_all_complete.json').exists():","while not (root/'extra_capture_all_complete.json').exists():")
    replace("if (root/'driver_failure.json').exists():raise RuntimeError('Capture failed; SAE not started')","if (root/'driver_failure.json').exists() or (root/'extra_driver_failure.json').exists():raise RuntimeError('Capture failed; SAE not started')")
    replace("assert state.shape==(700,2,hidden)","assert state.shape==(700,2,hidden)\n            extra_meta=json.loads((root/'runs'/key/'capture_extra_metadata.json').read_text())\n            er=next(r for r in extra_meta['layers'] if r['layer']==layer);ep=root/'runs'/key/er['path'];assert sha(ep)==er['sha256']\n            with np.load(ep) as z:extra_state=z['anchors']\n            assert extra_state.shape==(262,2,hidden);state=np.concatenate((state,extra_state),axis=0);del extra_state")
    replace("reshape(700,2,k)","reshape(962,2,k)")
    replace("reshape(700,2)","reshape(962,2)")
    replace("state[discovery,0]","state[:700][discovery,0]")
    replace("encoded['reconstruction_error_sq'][discovery,0]","encoded['reconstruction_error_sq'][:700][discovery,0]")
    replace("encoded['cosine'][discovery,0]","encoded['cosine'][:700][discovery,0]")
    replace("np.savez_compressed(target/'anchors.npz',**encoded);dump(target/'receipt.json',receipt)","np.savez_compressed(target/'anchors.npz',**{n:v[:700] for n,v in encoded.items()})\n            np.savez_compressed(target/'extra_anchors.npz',**{n:v[700:] for n,v in encoded.items()})\n            receipt['extra_n_cases']=262;receipt['extra_raw_residual_sha256']=er['sha256'];dump(target/'receipt.json',receipt)")
    replace("(target/'anchors.npz',target/'receipt.json')","(target/'anchors.npz',target/'extra_anchors.npz',target/'receipt.json')")
    (s2/'sae_worker.py').write_text(worker,encoding='utf-8')
    shutil.copyfile(s2/'sae_worker.py',ROOT/'experiments/jobs/cognitive_traps_rewrite_sae_extended_20261105.py')
    plan2=read(OUT/'sae_plan.json');plan2.update(worker_sha256=sha(s2/'sae_worker.py'),extra_inputs=262,extra_capture_gate='extra_capture_all_complete.json',primary_selection_unchanged=True,extra_use='After selected-feature freeze only: original175 and 3 layout variants for29 existing worlds, eachmodel. No candidate ranking or primary fit uses these262 rows.')
    dump(s2/'sae_plan.json',plan2);dump(OUT/'sae_plan_v2.json',plan2)
    bundle(s2,'sae_v2','sae_worker.py')
    dump(OUT/'layout_scope_extension.json',{'utc':dt.datetime.now(dt.UTC).isoformat(),'timing':'before any rewritten SAE encoding/output; initial700 capture in progress','reason':'Actual strict TSP candidate/wrapper prompts mostly question-first; existing position probes cover28 of30 9B strict TSP worlds. Need diagnostic separation of question-order effects.','primary_cohorts_split_statistics_and_math_unchanged':True,'added_prompts_per_model':262,'extra_role_counts':{'original_trap':175,'paragraph_question_last':29,'bullets_question_first':29,'paragraph_question_last_wrapper':29},'added_SAE_checkpoints':0,'official_checkpoint_count_still':320,'primary_anchors_saved_separately_700':True,'extra_anchors_saved_separately_262':True,'original_waiting_SAE_process_replaced_before_outputs':20170,'other_processes_signalled':False,'extra_capture_bundle_sha256':sha(WORK/'extra_bundle.zip'),'sae_v2_bundle_sha256':sha(WORK/'sae_v2_bundle.zip')})
    print('EXTRA_SCOPE_FROZEN_BEFORE_SAE_OUTPUTS')


if __name__=='__main__':main()
