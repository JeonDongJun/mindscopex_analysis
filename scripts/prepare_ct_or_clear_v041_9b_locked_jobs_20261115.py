"""Prepare both locked-panel proposals before opening either panel's responses."""
from pathlib import Path
import collections,hashlib,json
R=Path(__file__).resolve().parents[1];O=R/'results/ct_or_clear_v041_9b_causal_20261115';V=O/'verified_remote/run'
read=lambda p:json.loads(p.read_text(encoding='utf8'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
policy_path=O/'frozen_policy.json';policy=read(policy_path);policy_sha=sha(policy_path)
assert not any(p.stat().st_size for panel in ('evaluation','transfer') for p in (V/panel).glob('*.jsonl')),'Cannot prepare after locked outputs'
families={p['family'] for p in policy['policies']};summary={}
for panel,path,expected in [('evaluation',O/'locked_evaluation_dataset.json',84),('transfer',O/'locked_additional_transfer_dataset.json',232)]:
    data=read(path);cases=data['cases'];assert len(cases)==expected
    supported=sum(c['family'] in families for c in cases)
    job={'stage':panel,'root_release':False,'audit_release':False,'code_sha256':'7cf08125332ce63b5c6aaeadab8228166ad177086ad1af31bd17fe8b9d07516a','baseline_sha256':sha(V/'baseline/baseline.jsonl'),'frozen_policy_sha256':policy_sha,'dataset_sha256':sha(path),'expected_cases':expected,'expected_worlds':len({c['world_id'] for c in cases}),'primary_baseline_generations':expected,'primary_intervention_generations':supported*7,'total_primary_generations':expected+supported*7,'controls':['SAE_fixed','zero_identity','reverse_SAE','norm_matched_fixed_raw','random_SAE_features_seed17','random_SAE_features_seed29','random_SAE_features_seed43'],'policy_roles':{p['family']:p['policy_role'] for p in policy['policies']},'unsupported_families_identity':sorted({c['family'] for c in cases}-families),'no_parameter_retuning':True,'transfer_requires_completed_evaluation_same_policy':panel=='transfer','truncation_extensions_separate_global4000_cap':True,'original_runtime_start_unix':read(O/'verified_remote/runtime_start.json')['unix'],'no_locked_outcomes_at_joint_proposal_freeze':True}
    target=O/('proposed_'+panel+'_job.json');assert not target.exists(),'Locked proposals immutable';target.write_text(json.dumps(job,indent=2)+'\n',encoding='utf8');summary[panel]={'job_sha256':sha(target),'baseline_generations':expected,'intervention_generations':supported*7,'total_primary':expected+supported*7}
(O/'locked_panel_joint_proposal_freeze.json').write_text(json.dumps({'frozen_policy_sha256':policy_sha,'both_proposals_precede_any_locked_outputs':True,'panels':summary},indent=2)+'\n',encoding='utf8')
print(json.dumps({'frozen_policy_sha256':policy_sha,**summary}))
