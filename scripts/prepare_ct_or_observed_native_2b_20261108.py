"""Create a credential-free pinned native2B source bundle and control files."""
import json
from pathlib import Path
import zipfile
from scripts import ct_or_observed_qwen_20261108 as q


def main():
    d=q.data;p=q.OUT/'native_2b';p.mkdir(exist_ok=True)
    assert not(p/'bundle.zip').exists()
    worker=q.ROOT/'experiments/jobs/ct_or_observed_native_2b_20261108.py'
    old=d.read(q.ROOT/'results/cognitive_traps_four_model_transfer_20261103/frozen_plan.json')['models']['2b']
    cases=q.OUT/'fixed_eval_cases.json'
    plan={'model_id':old['id'],'revision':old['revision'],'config_sha256':old['config_sha256'],
        'cases_sha256':d.sha(cases),'worker_sha256':d.sha(worker),'system':q.engine.SYSTEM,
        'protocol_id':'CT-OR-Observed-v1.1-native2B-OFF-v1','frozen_before_generation':True,
        'n_worlds':138,'n_inputs':276,'enable_thinking':False,'max_new_tokens':64,
        'dtype':'bfloat16','batch_size':1,'do_sample':False,'attn_implementation':'sdpa','seed':42,
        'transformers':'5.21.0','gpu_request':'L4','dataset_sha256':d.read(q.OUT/'run_plan.json')['dataset_pointer_snapshot']['dataset_sha256']}
    d.dump(p/'plan.json',plan)
    with zipfile.ZipFile(p/'bundle.zip','x',compression=zipfile.ZIP_DEFLATED)as z:
        z.write(worker,'worker.py');z.write(cases,'cases.json');z.write(p/'plan.json','plan.json')
    d.dump(p/'bundle_manifest.json',{'sha256':d.sha(p/'bundle.zip'),'bytes':(p/'bundle.zip').stat().st_size})
    # These files are sent as code cells; no shell interpolation of credentials.
    start="""from pathlib import Path
import zipfile,subprocess,sys,hashlib,json
archive=Path('/content/ctor_observed_2b_bundle.zip')
assert hashlib.sha256(archive.read_bytes()).hexdigest()==BUNDLE_SHA
root=Path('/content/ctor_observed_native_2b_20261108')
assert not root.exists()
root.mkdir()
with zipfile.ZipFile(archive) as z:
 assert set(z.namelist())=={'worker.py','cases.json','plan.json'}
 z.extractall(root)
log=(root/'worker.log').open('w')
process=subprocess.Popen([sys.executable,str(root/'worker.py')],cwd=root,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
print(json.dumps({'started':True,'pid':process.pid,'root':str(root)}))
""".replace('BUNDLE_SHA',repr(d.sha(p/'bundle.zip')))
    (p/'start.py').write_text(start,encoding='utf-8')
    (p/'status.py').write_text("from pathlib import Path\nroot=Path('/content/ctor_observed_native_2b_20261108')\nfor n in ('run/status.json','run/error.json','run/complete.json'):\n p=root/n\n if p.exists():print(n,p.read_text())\n",encoding='utf-8')
    (p/'pack.py').write_text("from pathlib import Path\nimport zipfile,json\nr=Path('/content/ctor_observed_native_2b_20261108')\nassert (r/'run/complete.json').exists() or (r/'run/error.json').exists()\nwith zipfile.ZipFile('/content/ctor_observed_2b_results.zip','w',compression=zipfile.ZIP_DEFLATED)as z:\n for p in r.rglob('*'):\n  if p.is_file():z.write(p,p.relative_to(r).as_posix())\nprint('packed')\n",encoding='utf-8')
    print(json.dumps({'bundle':str(p/'bundle.zip'),'sha256':d.sha(p/'bundle.zip')}))


if __name__=='__main__':main()
