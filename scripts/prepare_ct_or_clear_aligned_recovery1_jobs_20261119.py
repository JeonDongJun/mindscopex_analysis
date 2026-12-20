"""Freeze QA2+TF4 and exact missing18 resume metadata; no model access."""
from pathlib import Path
import hashlib,json
r=Path(__file__).resolve().parents[1];o=r/'results/ct_or_clear_9b_aligned_sae_20261119';w=r/'_workspace/ct_or_clear_9b_aligned_sae_20261119'
read=lambda p:json.loads(p.read_text(encoding='utf8'));sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
plan=read(w/'bundle/baseline_plan.json');restore=read(o/'recovery1_restore_receipt.json');prefix=o/'verified_remote/run/raw/results.jsonl'
assert sha(prefix)==restore['retained_raw_prefix_sha256'] and len(prefix.read_bytes().splitlines())==750
base={'plan_sha256':sha(w/'bundle/baseline_plan.json'),'source_manifest_sha256':plan['source_manifest_sha256'],
    'root_protocol_sha256':plan['root_protocol_sha256'],'adapter_sha256':sha(w/'recovery1_adapter.py'),
    'dataset_file':'discovery_dataset.json','dataset_sha256':plan['initial_dataset_sha256'],
    'original_allocation_start_unix':restore['original_allocation_start_unix'],
    'raw_prefix_sha256':sha(prefix),'raw_prefix_bytes':prefix.stat().st_size,
    'unrecovered_original_generation_reservation':18,'original_clock_reset':False,
    'preallocation_GO_sha256':sha(o/'root_recovery1_preallocation_GO.json'),
    'restore_manifest_file':'recovery1_restore_manifest.json','restore_manifest_sha256':restore['restore_manifest_sha256'],
    'supervised_launcher_sha256':sha(w/'launch_supervised_remote.py')}
qa={**base,'stage':'recovery1_qa','expected_ledger':{'generations':968,'TF_forwards':4},
    'maximum_new_generations':2,'maximum_new_TF_forwards':4,
    'expected_ledger_after':{'generations':970,'TF_forwards':8},
    'scope':'Native originalQA C/T IDs+all32x3 bits+readout logits exact; original/zero TF summed stopmass check; hold ACK until independentPASS.'}
resume={**base,'stage':'raw','expected_ledger':{'generations':970,'TF_forwards':8},
    'maximum_new_generations':18,'maximum_new_TF_forwards':0,
    'expected_ledger_after':{'generations':988,'TF_forwards':8},
    'discovery_baseline_sha256':sha(o/'verified_remote/run/discovery/baseline.jsonl'),
    'missing_probe_ids':restore['missing_raw_probe_ids'],
    'scope':'Original stage_one.raw only; keep750 prefix and original configs/raw unchanged; fill exactly18 keys once; no new selection rule.'}
for name,value in [('proposed_recovery1_qa_job.json',qa),('proposed_raw_resume1_job.json',resume)]:
    p=o/name;assert not p.exists();p.write_text(json.dumps(value,indent=2)+'\n',encoding='utf8')
print(json.dumps({'adapter_sha256':base['adapter_sha256'],'QA_job_sha256':sha(o/'proposed_recovery1_qa_job.json'),
    'resume_job_sha256':sha(o/'proposed_raw_resume1_job.json'),'launcher_sha256':base['supervised_launcher_sha256']}))
