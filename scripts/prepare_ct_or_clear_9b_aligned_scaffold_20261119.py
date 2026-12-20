"""Read/copy pinned runtime dependencies only. No runtime allocation or model calls."""
from pathlib import Path
import hashlib,json,shutil
ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT/'_workspace/ct_or_clear_9b_small_steering_20261116/bundle'
B=ROOT/'_workspace/ct_or_clear_9b_aligned_sae_20261119/bundle'
O=ROOT/'results/ct_or_clear_9b_aligned_sae_20261119'
B.mkdir(parents=True,exist_ok=True);O.mkdir(exist_ok=True)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
for name in ('native_base.py','official_encoder.py','SAE_catalog.json'):
    shutil.copyfile(OLD/name,B/name)
old=json.loads((OLD/'baseline_plan.json').read_text(encoding='utf8'))
proposal={
 'status':'SCAFFOLD_NOT_AN_EXECUTION_RELEASE','study':'CT-OR aligned-position 9B SAE follow-up','date':'2026-11-19',
 'models':old['models'],'model_order':['9b'],'system':old['system'],'max_new_tokens':64,
 'software':old['software'],'thinking':False,'sampling':False,'dtype':'bfloat16','CPU_offload':False,'TF32':False,
 'locations':['workforce_fact_end','prompt_end','first_content'],
 'capture':'Actual32 post-block BF16 states, per-location availability mask; no final-norm proxy.',
 'oracle':'One direct BF16 donor replacement at one matched location; no repeated prompt delta during answer.',
 'first_content':'Each C/T owns its naturally generated exact FINAL: +ASCIIspace boundary; no forced prefix/gold input.',
 'missing_native_boundary':'Preserve unavailable/zero-delivery case; no fabricated activation or correction.',
 'L31_first_content':'Readout positive control only; excluded from primary site selection.',
 'physical_stages':['QA<=8','discovery192','raw/fit/train_freeze','calibration96+frozen_policies','final_freeze','final96+controls'],
 'baseline_worlds':{'discovery':48,'calibration':24,'final':24},'roles_per_world':4,
 'raw_grid':{'max_fresh_TSP':8,'layers':32,'locations':3,'max_primary_generations':768},
 'selected_sites':{'maximum':2,'prefill_maximum':1,'first_content_maximum':1,'first_content_layers':list(range(31)),
                   'minimum_corrected_worlds':2,'minimum_corrected_groups':2,
                   'rank':['corrected_worlds_desc','corrected_groups_desc','earlier_layer','site_lexical']},
 'SAEs':{'K':[50,100],'maximum_checkpoints':4,'compute':'FP32 encoder/decoder; publicBase SAE mismatch reported'},
 'feature_scoring':{'maximum_pool_per_SAE':16,'individual_dose':.5,'maximum_TSP':8,
                    'maximum_secondary_LLR_forwards':1024,'canonical_native_prefix_required':True,
                    'maximum_selected_improving_features':4,'no_forced_nonempty_bundle':True},
 'steering':{'doses':[.5,1.],'max_policies':8,'maximum_train_panel_worlds':12,'maximum_train_policy_generations':384,
             'one_shot_same_site':True,'actual_BF16_norm_cap_ratio':.1,
             'uncapped_diagnostics':['full_C_oracle','full_SAE_contrast','residual_error_only','reconstruction_only']},
 'limits':{'physical_generations':4000,'secondary_TF_forwards':12000,'concurrent_owned_GPU':1,'wall_clock_seconds':14400,
           'planned_primary_upper_bound':3240,'optional_old_reference_upper_bound':3632},
 'no_GPU_allocation_or_model_forward_until_root_and_audit_release':True,
 'prior_files_immutable':True,
 'required_before_execution':['root_protocol.json','frozen_dataset_and_split_hashes','exact_worker_and_manifest_SHA','exact_stage_job_and_root_audit_GO'],
}
(O/'proposed_runtime_contract.json').write_text(json.dumps(proposal,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
receipt={'copied_pinned_files':{name:{'sha256':sha(B/name),'bytes':(B/name).stat().st_size} for name in ('native_base.py','official_encoder.py','SAE_catalog.json')},
         'proposal_sha256':sha(O/'proposed_runtime_contract.json'),'new_model_forwards':0,'new_GPU_allocations':0,
         'auth_readiness':'Authenticated colab sessions read succeeded, no active assignments; capacity not requested/tested.'}
(O/'scaffold_readiness.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf8')
print(json.dumps(receipt))
