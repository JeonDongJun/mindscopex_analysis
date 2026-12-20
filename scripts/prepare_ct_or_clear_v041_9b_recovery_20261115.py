"""Allowlisted, no-state/no-weight reconstruction of completed run for fixed val."""
from pathlib import Path
import hashlib,json,zipfile
R=Path(__file__).resolve().parents[1];O=R/'results/ct_or_clear_v041_9b_causal_20261115';V=O/'verified_remote';W=R/'_workspace/ct_or_clear_v041_9b_causal_20261115';B=W/'bundle'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
read=lambda p:json.loads(p.read_text(encoding='utf8'))
assert read(V/'run/ledger.json')=={'generations':1413,'TF_forwards':4396}
assert len(read(V/'run/sae_fit/all_policy_candidates.json'))==160
assert sha(O/'prevalidation_policy_freeze.json')=='51c5200c300fba97d6ea3d9e06cf418ea2a01b3119178c4abcb24556bee1ec5c'
jobpath=O/'root_validation_release_v2.json';assert sha(jobpath)=='e351d1d3d8d803a92933dbefca2b8ef19becb1a09399dc494544d8ddb42fdf07'
assert sha(B/'sae_phase.py')=='7cf08125332ce63b5c6aaeadab8228166ad177086ad1af31bd17fe8b9d07516a'
files={name:B/name for name in ('dataset.json','baseline_plan.json','worker.py','worker_base.py','official_encoder.py','SAE_catalog.json','root_frozen_split.json','root_protocol.json','sae_phase.py')}
for p in (V/'run').rglob('*'):
    if p.is_file() and (p.suffix in ('.json','.jsonl') or (p.suffix=='.npz' and 'sae_fit' in p.parts)):
        files[p.relative_to(V).as_posix()]=p
files.update({'runtime_start.json':V/'runtime_start.json','run/recovery_prior_model_receipt.json':V/'model_receipt_9b.json','prevalidation_policy_freeze.json':O/'prevalidation_policy_freeze.json','sae_phase_job.json':jobpath,'recovery_validation_adapter.py':W/'recovery_validation_adapter.py'})
indexes=sorted((O/'transport/stream_index_history').glob('index_*.json'));index=indexes[-1];assert len(read(index)['batches'])==55
files['stream/index.json']=index
manifest={name:{'sha256':sha(p),'bytes':p.stat().st_size} for name,p in files.items()}
archive=W/'recovery_minimal_bundle.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    for name,p in files.items():z.write(p,name)
    z.writestr('recovery_restore_manifest.json',json.dumps(manifest,sort_keys=True,indent=2))
receipt={'archive_sha256':sha(archive),'archive_bytes':archive.stat().st_size,'files':len(files),'manifest':manifest,'original_runtime_start_unix':read(V/'runtime_start.json')['unix'],'carried_ledger':read(V/'run/ledger.json'),'BF16_state_files_preserved_locally':len(list((V/'run/baseline/states').glob('*.npz')))+len(list((V/'run/grammar/states').glob('*.npz'))),'hidden_states_uploaded':0,'LLM_or_SAE_weights_uploaded':0,'validation_outputs_at_restore':0,'adapter_sha256':sha(W/'recovery_validation_adapter.py'),'job_sha256':sha(jobpath)}
(O/'recovery_restore_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf8')
proposal={key:receipt[key] for key in ('adapter_sha256','job_sha256','original_runtime_start_unix','carried_ledger')};proposal.update(root_release=False,audit_release=False,code_sha256=sha(B/'sae_phase.py'),prevalidation_freeze_sha256=sha(O/'prevalidation_policy_freeze.json'),scope='SameL4/native9B BF16,2newruntimeQA generations4TF+existingfixedvalidation90; no source/fit/eval rerun')
(O/'proposed_recovery_adapter_GO.json').write_text(json.dumps(proposal,indent=2)+'\n',encoding='utf8')
print(json.dumps({key:receipt[key] for key in ('archive_sha256','archive_bytes','files','hidden_states_uploaded','adapter_sha256','job_sha256')}))
