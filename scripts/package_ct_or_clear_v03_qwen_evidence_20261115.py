from pathlib import Path
import hashlib,json,zipfile
R=Path(__file__).resolve().parents[1];O=R/'results/ct_or_clear_v03_qwen_sae_20261115/strict';Q=O/'recovered'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb')as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def main():
    verification=json.loads((O/'final_recovery_verification.json').read_text());assert verification['both_models_complete']is True
    summary=json.loads((O/'native_summary.json').read_text());assert set(summary['heldout'])=={'27b','9b'}
    files={}
    def add(p,name):
        assert p.is_file(),str(p);files[name]=p
    add(R/'docs/ct_or_clear_v03_qwen_sae_20261115.md','report/ct_or_clear_v03_qwen_sae_20261115.md')
    for name in('native_summary.json','posthoc_config_summary.csv','final_recovery_verification.json','final_holdout_state_manifest.json','runtime_cleanup_receipt.json','official_encoder_reference_receipt.json','official_QwenScope_app_8f9f60b7.py','baseline_plan.json','causal_worker_plan.json','causal_design.json','causal_design_amendment1.json','causal_design_amendment2_strict.json','causal_design_amendment3_random_SAE.json','exploratory_scarce_TSP_plan.json','holdout_plan.json','holdout_release.json','root_holdout_release.json','combined_frozen_policy.json'):add(O/name if(O/name).exists()else Q/name,'evidence/'+name)
    for p in(O/'figures').iterdir():add(p,'figures/'+p.name)
    for key in('27b','9b'):
        for sub in('run','holdout'):
            for name in('baseline.jsonl','baseline_complete.json'if sub=='run'else'complete.json'):
                p=Q/sub/key/name;add(p,str(Path('raw')/sub/key/name).replace('\\','/'))
        add(Q/'holdout'/key/'SAE_policy.jsonl','raw/holdout/'+key+'/identity_policy_outputs.jsonl')
        add(Q/f'model_receipt_{key}.json','evidence/model_receipt_'+key+'.json')
        for name in('eligibility.json','frozen_policy.json'):add(Q/'causal'/key/name,'evidence/causal/'+key+'/'+name)
    add(Q/'causal/joint_frozen_policy.json','evidence/causal/joint_frozen_policy.json')
    for name in('all_configs_no_winner_promotion.json','generated.jsonl','effects.jsonl','controls.jsonl','oracle_diagnostics.jsonl','BF16_reencoding.jsonl','SAE_quality.jsonl','all64_raw_screen.jsonl','complete.json'):add(Q/'exploratory_scarce_TSP_27b'/name,'raw/exploratory/'+name)
    add(O/'recovery_attempt2/interrupted_attempt1_receipt.json','evidence/interrupted_attempt1_receipt.json')
    add(R/'experiments/assets/ct_or_clear_v03_20261115/dataset.json','dataset/dataset.json')
    for name in('ct_or_clear_v03_qwen_native_20261115.py','ct_or_clear_v03_qwen_causal_20261115.py','ct_or_clear_v03_qwen_exploratory_20261115.py','ct_or_clear_v03_qwen_holdout_20261115.py'):add(R/'experiments/jobs'/name,'code/'+name)
    add(Q/'official_encoder.py','code/official_encoder.py')
    for name in('recovery_controller_initial.py','recovery_controller.py','run_recovery_controller.py','stream_recovery.py'):add(R/'_workspace/ct_or_clear_v03_qwen_sae_20261115'/name,'code/recovery/'+name)
    manifest={name:{'bytes':p.stat().st_size,'sha256':sha(p)}for name,p in files.items()};archive=O/'ct_or_clear_v03_qwen_20261115_evidence.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED)as z:
        for name,p in files.items():z.write(p,name)
        z.writestr('manifest.json',json.dumps(manifest,ensure_ascii=False,indent=2))
        z.writestr('LARGE_STATE_ARTIFACTS.txt','All3360all-layerBF16NPZfilesareSHAverifiedandretainedlocallyunderstrict/recovered/runandholdout. LargeNPZfilesandpublicmodel/SAEweightsareexcludedfromthissmallreportbundle. Datasetandexperimentpins/responseevidenceareincluded. Interruptedcomputeattemptsarenotfinaldatacounts.\n')
    assert archive.stat().st_size<20*1024**2
    receipt={'file':str(archive),'bytes':archive.stat().st_size,'sha256':sha(archive),'files':len(files),'all_main_baseline_states_locally_preserved':3360,'large_states_included':False,'weights_included':False,'interrupted_attempt_compute':'Unknown,atleast380; not silentlycountedasfinalresults'}
    (O/'evidence_package_receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(receipt))
if __name__=='__main__':main()
