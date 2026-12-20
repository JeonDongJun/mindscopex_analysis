"""Freeze initial code/input/clock metadata before any new model response."""
from pathlib import Path
import hashlib,json,shutil,zipfile
ROOT=Path(__file__).resolve().parents[1]
O=ROOT/'results/ct_or_clear_9b_small_steering_20261116'
B=ROOT/'_workspace/ct_or_clear_9b_small_steering_20261116/bundle'
read=lambda p:json.loads(p.read_text(encoding='utf8'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
assert not (O/'verified_remote/run/ledger.json').exists(),'Do not refreeze code after responses'
for name in ('root_protocol.json','root_fresh_split.json'):
    shutil.copyfile(O/name,B/name)
start=read(O/'allocation_receipt.json')['conservative_allocation_start_unix']
dump(B/'runtime_start.json',{'unix':start,'conservative_since_original_allocation':True})
names=['worker.py','native_base.py','official_encoder.py','SAE_catalog.json','baseline_plan.json',
       'development_dataset.json','fixed_four_vector.npz','coefficient_contrasts.npz','fixed_raw_contrast.npz',
       'runtime_start.json','root_protocol.json','root_fresh_split.json']
manifest={name:{'sha256':sha(B/name),'bytes':(B/name).stat().st_size} for name in names}
dump(B/'execution_manifest.json',manifest);dump(O/'execution_manifest.json',manifest)
for stage in ('qa','development'):
    job={'stage':stage,'dataset_file':'development_dataset.json','dataset_sha256':sha(B/'development_dataset.json'),
         'protocol_sha256':sha(B/'baseline_plan.json'),'execution_manifest_sha256':sha(B/'execution_manifest.json'),
         'original_allocation_start_unix':start,'scope_primary_generations':4 if stage=='qa' else 210,
         'code_sha256':sha(B/'worker.py'),'source_root_protocol_sha256':sha(B/'root_protocol.json'),
         'source_fresh_split_sha256':sha(B/'root_fresh_split.json'),
         'previous_stage_required':None if stage=='qa' else 'qa complete, locally SHA verified and audit/root ACK'}
    dump(B/(stage+'_job.json'),job);dump(O/('proposed_'+stage+'_job.json'),job)
    dump(O/('proposed_'+stage+'_GO.json'),{'stage':stage,'root_release':False,'audit_release':False,
         'job_sha256':sha(B/(stage+'_job.json')),'code_sha256':sha(B/'worker.py'),
         'scope_primary_generations':job['scope_primary_generations']})
archive=ROOT/'_workspace/ct_or_clear_9b_small_steering_20261116/initial_bundle.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    for name in names+['execution_manifest.json','qa_job.json','development_job.json']:z.write(B/name,name)
dump(O/'initial_freeze_receipt.json',{'worker_sha256':sha(B/'worker.py'),
    'execution_manifest_sha256':sha(B/'execution_manifest.json'),'protocol_sha256':sha(B/'baseline_plan.json'),
    'qa_job_sha256':sha(B/'qa_job.json'),'development_job_sha256':sha(B/'development_job.json'),
    'bundle_sha256':sha(archive),'bundle_bytes':archive.stat().st_size,
    'data_inputs_in_bundle':16,'fresh_calibration_inputs_in_bundle':0,'fresh_final_inputs_in_bundle':0,
    'all_source_mutations_pre_response':True})
print((O/'initial_freeze_receipt.json').read_text())
