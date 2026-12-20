"""Prepare a new, immutable-lineage 9B-only steering study. No model/API calls."""
from pathlib import Path
import hashlib
import json
import shutil

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT/'results/ct_or_clear_v041_9b_causal_20261115'
OLD_WORK = ROOT/'_workspace/ct_or_clear_v041_9b_causal_20261115'
OUT = ROOT/'results/ct_or_clear_9b_small_steering_20261116'
BUNDLE = ROOT/'_workspace/ct_or_clear_9b_small_steering_20261116/bundle'
OUT.mkdir(exist_ok=True); BUNDLE.mkdir(parents=True, exist_ok=True)
read = lambda p: json.loads(p.read_text(encoding='utf8'))
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p, x): p.write_text(json.dumps(x, ensure_ascii=False, indent=2)+'\n', encoding='utf8')

assert sha(OLD/'verified_remote/run/baseline/baseline.jsonl') == '688a4a3ba751aa6c08310404cff9f2dfbb628b520a562683f2e2742e05483157'
plan_old = read(OLD/'baseline_plan.json')
source = read(OLD_WORK/'bundle/dataset.json')
worlds = ['ctclear03_work_rate_g3_02', 'ctclear03_work_rate_g4_06',
          'ctclear03_work_rate_g4_10', 'ctclear03_work_rate_g6_01']
cases = [dict(c, prior_analysis_split=c['analysis_split'], analysis_split='development')
         for c in source['cases'] if c['world_id'] in worlds]
assert len(cases) == 16 and {c['role'] for c in cases} == {'control','trap','counterfactual','paraphrase'}
data = {'study':'Qwen9B fixed four-feature small steering', 'cases':cases,
        'worlds':worlds, 'source_sha256':sha(OLD_WORK/'bundle/dataset.json'),
        'all_old_219_are_development':True, 'source_CF_P_are_not_matched_syntax':True}
dump(BUNDLE/'development_dataset.json', data)
for src, dst in ((OLD_WORK/'bundle/worker_base.py', BUNDLE/'native_base.py'),
                 (OLD_WORK/'bundle/official_encoder.py', BUNDLE/'official_encoder.py'),
                 (OLD_WORK/'bundle/SAE_catalog.json', BUNDLE/'SAE_catalog.json')):
    shutil.copyfile(src,dst)
fit = OLD/'verified_remote/run/sae_fit/work_rate_9b_k50_L31_prompt_end_continuation'
for name, target in (('causal_ranked_4.npz','fixed_four_vector.npz'),
                     ('coefficient_contrasts.npz','coefficient_contrasts.npz'),
                     ('fixed_raw_contrast.npz','fixed_raw_contrast.npz')):
    shutil.copyfile(fit/name, BUNDLE/target)
policies = [{'policy_id':f'd{dose:g}_{window}', 'dose':dose,'window':window,
             'norm_cap_ratio':0.1, 'layer':31, 'feature_ids':[19213,21617,21666,34793]}
            for dose in (0.25,0.5,1.0)
            for window in ('original_all','content_first1','content_first4','content_all')]
assert len(policies) == 12
protocol = {
    'study':'CT-OR work-rate fixed four-feature steering, 2026-11-16',
    'models':{'9b':plan_old['models']['9b']}, 'system':plan_old['system'],
    'model_order':['9b'], 'thinking':False, 'sampling':False, 'dtype':'bfloat16',
    'CPU_offload':False, 'TF32':False, 'max_new_tokens':64,
    'secondary_extensions':'none; no generation beyond primary64',
    'software':{'torch':'2.14.1+cu130','transformers':'5.21.0','accelerate':'1.15.0',
                'huggingface_hub':'1.33.0','numpy':'2.4.6'},
    'source_SAE_checkpoint':read(BUNDLE/'SAE_catalog.json')['checkpoints']['9b_k50_L31'],
    'SAE_model_mismatch':'Public SAE was trained on Qwen3.5-9B-Base; target is Qwen3.5-9B.',
    'feature_ids':[19213,21617,21666,34793], 'new_coefficient_fitting':False,
    'fixed_vector_source':str((fit/'causal_ranked_4.npz').relative_to(ROOT)),
    'fixed_vector_sha256':sha(BUNDLE/'fixed_four_vector.npz'),
    'coefficient_contrasts_sha256':sha(BUNDLE/'coefficient_contrasts.npz'),
    'raw_contrast_sha256':sha(BUNDLE/'fixed_raw_contrast.npz'),
    'development_dataset_sha256':sha(BUNDLE/'development_dataset.json'),
    'old_training_TSP_worlds':worlds,
    'legacy_uncapped_replication_T_worlds':['ctclear03_work_rate_g3_02','ctclear03_work_rate_g4_06'],
    'legacy_uncapped_configuration':{'dose':1.,'window':'original_all','norm_cap_ratio':None},
    'policies':policies,
    'predefined_diagnostic_policy_id':'d1_original_all',
    'content_gate':{
        'forced_prefix':False, 'canonical_generated_prefix':'FINAL: ',
        'must_observe_trailing_ASCII_space':True,
        'mechanism':'Top-model forward-pre-hook observes actual cached input token IDs; layer31 hook predicts next token.',
        'first_step':'The cached input completing FINAL: +space predicts the first answer-side token.',
        'missed_boundary_or_no_prefix':'No content edits, explicit inactive gate record; no gold-dependent fallback.',
        'EOS':'Prediction steps within the window can include EOS; never inspect future token or force EOS.',
        'all_window':'All remaining answer-side cached forward steps until natural termination/64 limit.'},
    'norm_cap':{'requested':'dose*fixed_vector, clipped to .1*current pre-edit residual L2 per token',
                'actual':'Check BF16 rounded actual delta; multiply requested scale by .99 at most8 times if overshoot, then fallback zero.',
                'record':['requested_ratio','actual_ratio','roundoff','scale','backoff_count','before_norm'],
                'control_matching':'Fixed directions matched to original SAE direction norm before dose/cap; actual norms logged separately.'},
    'selection':{
        'development_eligibility':'At least1 native TSP corrected; zero loss of baseline-correct C/CF/P; all16 answers valid and naturally EOS-terminated.',
        'rank':['actual_TSP_corrections_desc','dose_asc','window_order','policy_id_lexical'],
        'window_order':['content_first1','content_first4','content_all','original_all'],
        'maximum_shortlist':2,
        'calibration_eligibility':'At least1 native TSP corrected; zero loss of baseline-correct ALL roles C/T/CF/P; all120 valid EOS.',
        'no_development_eligible':'Main identity; diagnostic only on fresh calibration and final; never promote from diagnostic calibration.',
        'no_calibration_eligible':'Main identity; predefined diagnostic retained.',
        'final':'At most2 unique configurations: selected main ifeligible and predefined diagnostic; collapse exact duplicates with roles explicit.',
        'no_locked_retuning':True},
    'fresh_panels':{'expected_worlds':60,'calibration_worlds':30,'locked_worlds':30,
                    'context_disjoint_split':'Root manifest required before execution; no fresh file inferred here.',
                    'four_roles':['control','trap','counterfactual','paraphrase'],
                    'CF_definition':'Fresh matched trap syntax with changed workload so prior lure becomes gold; distinguish from original CF.'},
    'controls':['SAE_fixed','zero_identity','reverse_SAE','norm_matched_fixed_raw',
                'random_SAE_features_seed17','random_SAE_features_seed29','random_SAE_features_seed43'],
    'random_controls':'Uniform4 dictionary IDs from all65536 excluding selected4, without replacement, seeds17/29/43; assign selected4 signed old coefficients in fixed order, then decoder and normmatch before dose/cap. No contrast-conditioned sampling.',
    'monitor':'All actual BF16 edits; SAE reencode first4 edited steps plus edited prompt state; record selected/nonselected latent spillover.',
    'resources':{'max_generations':3000,'max_TF_forwards':12000,'planned_TF_forwards':0,
                 'max_owned_GPU':1,'max_elapsed_seconds':14400,'allocation_clock':'allocation_receipt.json original conservative start',
                 'checkpoint_primary_maximum':25,'fresh_baseline_inputs':240,
                 'worst_generation_count':2374,
                 'budget_terms':{'QA':4,'development_baseline':16,'legacy_uncapped_T':2,'development_grid':192,
                                 'fresh_baselines':240,'calibration_2policies':240,'final_2policies_7controls':1680}},
    'QA':'4 actual generations max: unmodified/zero-original/zero-content/nonzero-capped-content; original IDs equality and exact BF16 caps/gate checked locally before ACK.',
    'previous_immutable_artifacts_untouched':True,
    'baseline_plan_filename_for_native_loader':'baseline_plan.json',
}
dump(BUNDLE/'baseline_plan.json', protocol)
dump(OUT/'proposed_protocol.json', protocol)
dump(OUT/'preparation_receipt.json',{'files':{str(p.relative_to(ROOT)):sha(p) for p in BUNDLE.iterdir() if p.is_file()},
                                      'model_forwards_executed':0,'prior_run_unchanged':True})
print(json.dumps({'bundle':str(BUNDLE.relative_to(ROOT)), 'protocol_sha256':sha(OUT/'proposed_protocol.json'),
                  'development_inputs':16,'policies':12,'maximum_primary_generations':2374}))
