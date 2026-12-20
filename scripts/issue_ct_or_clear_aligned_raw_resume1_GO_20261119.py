from pathlib import Path
import hashlib,json,time
r=Path(__file__).resolve().parents[1];o=r/'results/ct_or_clear_9b_aligned_sae_20261119';w=r/'_workspace/ct_or_clear_9b_aligned_sae_20261119'
read=lambda p:json.loads(p.read_text(encoding='utf8'));sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
authority=o/'root_standing_stage_execution_authorization.json';pre=o/'root_recovery1_preallocation_GO.json'
assert sha(authority)=='48d2a543f6826ab2ea44da5946df6718ec55ea9aa165d391cecc8337d488f98c'
assert sha(pre)=='a9837bd727394910c67c22e37905a67e8bf3e47048dc2f420096d1c284d6a36c'
jobp=o/'proposed_raw_resume1_job.json';job=read(jobp);auditp=r/'results/ct_or_aligned_steering_audit_20261119/v2/raw_resume1_launch_approval.json';audit=read(auditp)
assert audit['audit_release'] and audit['job_sha256']==sha(jobp)
assert job['adapter_sha256']==sha(w/'recovery1_adapter.py')
assert read(o/'verified_remote/run/ledger.json')==job['expected_ledger']=={'generations':970,'TF_forwards':8}
assert sha(o/'verified_remote/run/raw/results.jsonl')==job['raw_prefix_sha256']
assert job['maximum_new_generations']==18 and len(job['missing_probe_ids'])==18
assert time.time()-job['original_allocation_start_unix']<14400
for key,path in [('plan_sha256',w/'bundle/baseline_plan.json'),('source_manifest_sha256',w/'bundle/source_manifest.json'),('root_protocol_sha256',w/'bundle/root_protocol_v2.json')]:assert job[key]==sha(path)
issuer='/root/qwen9b_causal_sae_1115'
go={'root_release':True,'audit_release':True,'stage':'raw_resume1','job_sha256':sha(jobp),
    'adapter_sha256':job['adapter_sha256'],'plan_sha256':job['plan_sha256'],
    'source_manifest_sha256':job['source_manifest_sha256'],'root_protocol_sha256':job['root_protocol_sha256'],
    'original_allocation_start_unix':job['original_allocation_start_unix'],'expected_ledger':job['expected_ledger'],
    'maximum_new_generations':18,'maximum_new_TF_forwards':0,'audit_file':auditp.relative_to(r).as_posix(),
    'audit_sha256':sha(auditp),'actual_issuer':issuer,'root_recovery_authorization_sha256':sha(pre),
    'standing_authorization_sha256':sha(authority),'scope':'Mechanical exact missing18 resume only; no new scientific choices or clock reset.'}
p=o/'root_raw_resume1_GO.json';assert not p.exists();p.write_text(json.dumps(go,indent=2)+'\n',encoding='utf8')
sidecar={'actual_issuer':issuer,'GO_sha256':sha(p),'binding_script_sha256':sha(Path(__file__)),
    'standing_authorization_sha256':sha(authority),'root_recovery_authorization_sha256':sha(pre),
    'audit_sha256':sha(auditp),'scientific_scope_changed':False,'root_decisions_reissued':False}
(o/'derived_raw_resume1_authorization_receipt.json').write_text(json.dumps(sidecar,indent=2)+'\n',encoding='utf8')
print(json.dumps({'GO_sha256':sha(p),'job_sha256':sha(jobp),'actual_issuer':issuer}))
