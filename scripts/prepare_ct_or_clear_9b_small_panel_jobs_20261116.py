"""Prepare exact next-stage local proposals after prior actual-result policy freeze.

Does not access a runtime or execute a model. Locked-final data stays local here.
"""
from pathlib import Path
import argparse,hashlib,json,shutil,zipfile
ROOT=Path(__file__).resolve().parents[1]
O=ROOT/'results/ct_or_clear_9b_small_steering_20261116'
B=ROOT/'_workspace/ct_or_clear_9b_small_steering_20261116/bundle'
RUN=O/'verified_remote/run'
read=lambda p:json.loads(p.read_text(encoding='utf8'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):
    assert not p.exists(),f'Refuse to replace stage proposal {p}'
    p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
a=argparse.ArgumentParser();a.add_argument('stage',choices=['calibration','final']);args=a.parse_args();stage=args.stage
assert sha(O/'root_fresh_split.json')==sha(B/'root_fresh_split.json')
assert sha(O/'root_protocol.json')==sha(B/'root_protocol.json')
for name,p in read(B/'execution_manifest.json').items():assert sha(B/name)==p['sha256']
if stage=='calibration':
    assert (RUN/'development/complete.json').exists()
    freeze=O/'development_policy_freeze.json';source=O/'fresh_calibration_dataset.json'
    expected='671ae64c8638aa9f8f10f7d91e519389b472a642d2a2287490b108426eec9029'
else:
    assert (RUN/'calibration/complete.json').exists()
    freeze=O/'frozen_final_policy.json';source=O/'locked_fresh_final_dataset.json'
    expected='2b1b44e20502f082ebbf735bf557603065bb8d02139c635fbd8a71f5aee21ac2'
assert freeze.is_file() and sha(source)==expected
assert not any((RUN/'final').rglob('*.jsonl')) if (RUN/'final').exists() else True
policy=read(freeze);assert 1<=len(policy['policies'])<=2
assert policy['protocol_sha256']==sha(B/'baseline_plan.json')
dataset_file=stage+'_dataset.json';policy_file=freeze.name
shutil.copyfile(source,B/dataset_file);shutil.copyfile(freeze,B/policy_file)
assert len(read(B/dataset_file)['cases'])==120
control_count=7 if stage=='final' else 1
before=read(RUN/'ledger.json')
job={'stage':stage,'dataset_file':dataset_file,'dataset_sha256':sha(B/dataset_file),
     'protocol_sha256':sha(B/'baseline_plan.json'),'execution_manifest_sha256':sha(B/'execution_manifest.json'),
     'original_allocation_start_unix':read(B/'runtime_start.json')['unix'],
     'code_sha256':sha(B/'worker.py'),'frozen_policy_file':policy_file,
     'frozen_policy_sha256':sha(freeze),'policies':policy['policies'],
     'expected_ledger_before':before,'expected_ledger_after':{'generations':before['generations']+120+len(policy['policies'])*control_count*120,'TF_forwards':0},
     'scope_primary_generations':120+len(policy['policies'])*control_count*120,
     'controls':read(B/'baseline_plan.json')['controls'] if stage=='final' else ['SAE_fixed'],
     'source_root_protocol_sha256':sha(O/'root_protocol.json'),'source_fresh_split_sha256':sha(O/'root_fresh_split.json')}
if stage=='final':job['policy_frozen_before_final_input_release']=True
dump(O/('proposed_'+stage+'_job.json'),job);dump(B/(stage+'_job.json'),job)
go={'stage':stage,'root_release':False,'audit_release':False,'job_sha256':sha(B/(stage+'_job.json')),
    'code_sha256':sha(B/'worker.py'),'scope_primary_generations':job['scope_primary_generations']}
if stage=='final':go['policy_freeze_verified']=False
dump(O/('proposed_'+stage+'_GO.json'),go)
archive=ROOT/'_workspace/ct_or_clear_9b_small_steering_20261116'/(stage+'_bundle.zip')
assert not archive.exists()
with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED) as z:
    for name in (dataset_file,policy_file,stage+'_job.json'):z.write(B/name,name)
dump(O/(stage+'_job_freeze_receipt.json'),{'job_sha256':sha(B/(stage+'_job.json')),
    'bundle_sha256':sha(archive),'frozen_policy_sha256':sha(freeze),'dataset_sha256':expected,
    'scope_primary_generations':job['scope_primary_generations'],'local_only_not_uploaded':True,
    'bundle_files':[dataset_file,policy_file,stage+'_job.json'],'no_policy_selection_here':True})
print((O/(stage+'_job_freeze_receipt.json')).read_text())
