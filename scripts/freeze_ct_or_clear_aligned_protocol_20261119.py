"""Freeze root scientific scope for the authorized 2026-11-19 follow-up.

No model, network call, allocation or generation is performed by this script.
"""
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/ct_or_clear_9b_aligned_sae_20261119'
DATA = ROOT / 'experiments/assets/ct_or_clear_workrate_balanced_20261119'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    dataset = json.loads((DATA / 'dataset.json').read_text(encoding='utf-8'))
    split = json.loads((DATA / 'pre_response_split.json').read_text(encoding='utf-8'))
    assert sha(DATA / 'dataset.json') == '8348422aee37fd72e308253cf517036c240e8844c2731919eab528c74d048ba9'
    assert sha(DATA / 'pre_response_split.json') == '1324d1961dd3b43da33ab6472035e5134d2e7a0a115aac280e39a0b13257c99c'
    assert len(dataset['worlds']) == 96 and len(dataset['cases']) == 384
    assert dataset['model_calls_at_creation'] == 0
    scope = {
        'study': 'Qwen9B location-aligned oracle patching and SAE steering',
        'date': '2026-11-19',
        'root_approved_scope': True,
        'user_authorization': 'User explicitly requested continuation of the proposed patch-location -> aligned SAE rediscovery -> steering experiment.',
        'model': 'Qwen/Qwen3.5-9B',
        'model_revision': 'c202236235762e1c871ad0ccb60c8ee5ba337b9a',
        'thinking': False,
        'sampling': False,
        'dtype': 'native BF16; all LLM weights CUDA; no quantization or CPU LLM offload',
        'weights_frozen': True,
        'primary_output_tokens': 64,
        'secondary_extensions': False,
        'dataset_sha256': sha(DATA / 'dataset.json'),
        'pre_response_split_sha256': sha(DATA / 'pre_response_split.json'),
        'panel_sha256': {name: sha(DATA / name) for name in ['discovery_dataset.json', 'calibration_dataset.json', 'locked_final_dataset.json']},
        'data': {
            'worlds': 96, 'contexts': 8, 'roles': ['control', 'trap', 'counterfactual', 'paraphrase'],
            'discovery_worlds': 48, 'calibration_worlds': 24, 'locked_final_worlds': 24,
            'group_splits': split['group_splits'],
            'factorial': 'Every context fully crosses N{2,3,4} and gold{2,3,5,7}; small rates counterbalanced. Numeric triples and labels can overlap previous banks; not unseen-number evaluation.',
            'CF': 'Same T syntax; change workload J to N*J, preserving N and individual rate; original lure becomes CF gold.',
            'previous_data': 'All previous219 and1116fresh60 are exposed development references, never fresh evaluation.',
            'formal_dataset': 'Separate Qwen intervention probe, not an addition to frontier-qualified219.'
        },
        'physical_stage_order': ['freeze_code_and_data', 'allocate_one_GPU_and_runtime_QA', 'discovery192', 'patch_localize', 'aligned_SAE_fit_and_train_actual', 'freeze_train_shortlist_and_diagnostic', 'release_calibration96_and_actual_policies', 'freeze_final_policy', 'release_final96_and_control_panel', 'SHA_recovery_and_owned_allocation_inactivity_check'],
        'runtime_QA': {
            'maximum_generations': 8,
            'requirements': ['all32 actual postblock captures', 'zero/self replacements preserve generated token IDs', 'natural answer-prefix boundary donor and target', 'nonzero hook bit-level evidence', 'L31 earlier-token negative and first-content readout positive checks'],
            'lossless_bits': 'Store complete BF16 before/after bits for at least the first3 nontrivial edited states; numeric BF16/cap checks for every edit.'
        },
        'patching': {
            'maximum_fresh_TSP_worlds': 8,
            'selection': 'Deterministic hash order, round-robin whole discovery context groups; no calibration/final responses.',
            'layers': list(range(32)),
            'locations': ['workforce_fact_end', 'prompt_end', 'first_answer_content_prediction'],
            'operation': 'One-shot direct BF16 C-state replacement at same named donor/target location; uncapped oracle diagnostic.',
            'answer_boundary': 'Each donor and target independently naturally generates canonical FINAL: plus trailing ASCII space. Never force prefix or use future gold/lure tokens to choose an edit.',
            'missing_boundary': 'Explicit no-edit with case retained in every denominator.',
            'prefix_scope': 'Save actual token/offset/alias and completed, partial and future facts for each donor/target semantic anchor.',
            'readout_only': 'L31 first-answer-content patch is a readout positive control, excluded from primary site selection and reasoning-repair claims.',
            'primary_sites': 'At most2: best prefill among workforce_fact_end/prompt_end and best first_answer_content atL0..30; skip category with no eligible site.',
            'site_eligibility': 'At least2 actual corrected fresh discovery TSP worlds across at least2 contexts.',
            'site_ranking': ['more_actual_corrected_TSP', 'more_corrected_contexts', 'earlier_layer', 'lexical_site'],
            'optional_old_fallback': 'Only if fresh localization is inadequate: at most4 original1115 work-rate training TSP worlds, at most8 C/T capture calls and384 raw-grid calls. Reference-only, never substitute old corrections for fresh eligibility.'
        },
        'SAE': {
            'K': [50, 100], 'maximum_checkpoints': 4,
            'location_and_mode': 'Fit and edit at exact selected layer/location, once; no prompt vector silently repeated over answer decoding.',
            'decomposition': ['self_T_identity', 'raw_C_oracle', 'full_SAE_C_minus_T_oracle', 'reconstruction_error_difference_only', 'T_reconstruction_only', 'wrong_world_C_same_gold_different_N', 'wrong_world_C_different_gold_same_N'],
            'decomposition_donor_scope': 'Oracle diagnostics use only discovery states; uncapped. Wrong donors deterministically selected at chosen sites only.',
            'sparse_mechanism_gate': 'Raw and full-SAE oracle must each actually correct at least2 fresh discovery worlds across at least2 contexts. FVU alone is descriptive, not automatic rejection; raw-only or error-only recovery is not sparse-SAE recovery.',
            'nuisance_gate': 'At least4 C/T-both-correct discovery worlds across at least2 contexts.',
            'nuisance_estimator': 'Per TSP, mean both-correct C-T with same(N,gold) when available; otherwise equal-weight mean of available(N,gold)cell means. Log estimator/matchcount perworld. Below nuisance_gate subtract nothing and label syntax confounding.',
            'feature_pool_maximum': 16,
            'feature_stability': 'At least75% nonzero residualized C-T signs agree; raw C-or-T support on at least50%all fitTSP and at least2 groups. Negative coefficients also require rawT support. Do not invent support via nuisance subtraction.',
            'feature_proposal_ranking': 'Individual frozen-natural-coefficient dose0.5 interventions, summed full gold-vs-lure answer logprob gain on fixed up8 discovery TSP; actual natural-prefix alignment required. Secondary only, never direct promotion.',
            'feature_bundle': 'At most4 positive-output-effect stable features, at least1; do not fabricate a feature if no candidate qualifies. Feature IDs and coefficients remain dictionary-specific.',
            'doses': [0.5, 1.0], 'maximum_actual_policies': 8,
            'actual_train_panel': 'Fixed up8 fresh discovery TSP plus up4 additional discovery worlds; extras prefer C/T bothcorrect and CFcorrect, then C/CFcorrect; hash/context balanced. At most12worlds48inputs.',
            'sparse_norm_cap': 'Each fixed SAE/reverse/raw/random vector edit actual BF16 displacement <=10%current before-edit residual norm; bounded shrink or explicitzero fallback with telemetry.',
            'latent_monitoring': 'Reencode actual before/after of the one edited state; save individual selected and nonselected changes, L0, actual requested/capped/BF16 norms. Decoder-direction addition is not exact latent clamping.'
        },
        'delivery_gate': {
            'm': 'For selectedfeaturei and actualcasew: sign(frozen_coefficient_i)*(z_after-z_before)_i.',
            'tolerance_i': '1e-6*(1+mean(abs(z_before_i))) across all actual-panel TSP.',
            'requirements': ['At least1 selectedfeature has mean m_i > tolerance_i and positive delivery on at least50%allactual-panelTSP', 'Bundle signed sum delivery is positive on at least50%allactual-panelTSP'],
            'missing_gates': 'Count as0delivery and keep in allTSP denominator; edited-only summaries additional.',
            'interpretation': 'Publish actually delivered featureIDs/count. Behavioral success without delivery is decoded-direction effect only, not feature mechanism.'
        },
        'training_and_calibration_primary_eligibility': {
            'actual_TSP_corrections': 'At least2 across at least2 respective contextgroups.',
            'loss_of_native_correct_any_C_T_CF_P': 0,
            'minimum_native_correct_CF': 'At least2 separately in actualtrainingpanel and calibration, not pooled and not baseline-wrong CF.',
            'response_quality': 'All cohort outputs valid EOS before64token cap, parseable, nonempty, no thinking tags; invalid/truncated stay denominator.',
            'additional': 'Frozen sparse_mechanism_gate and actual delivery_gate PASS required for primary SAE-feature policy.',
            'maximum_calibration_policies': 2,
            'ranking': ['more_actual_TSP_corrections', 'more_corrected_contexts', 'smaller_dose', 'earlier_layer', 'lexical_policy_id'],
            'no_eligible': 'Main identity; do not retune after calibration.'
        },
        'predeclared_diagnostic': 'Before calibration, freeze best actualtrainingpolicy independently of primary eligibility by moreTSPcorrect, feweroldcorrectlosses, smallerdose, earlierlayer, lexicalID. Label diagnostic-only when ineligible. If no feasible featurepolicy exists, none; never fabricate intervention.',
        'final': {
            'maximum_unique_policies': 2,
            'controls': ['SAE_fixed', 'zero_identity', 'reverse_SAE', 'norm_matched_fixed_raw', 'random_SAE_seed17', 'random_SAE_seed29', 'random_SAE_seed43'],
            'random_control': 'Same checkpoint; sample distinct dictionary IDs excluding selected, assign selected signedcoefficients inselectedorder, normmatch decoded vector beforedose/cap; fixedseed17/29/43.',
            'identity': 'Main identity is unchanged native reference; not an extra generated cohort. Identical main/diagnostic generatedonce withbothlabels.',
            'selection': 'No final-response feature/dose/site/policy tuning; zeroTSP denominator isN/A.',
            'report': 'TSP correction, otherwrong-to-gold, oldcorrectlosses byC/T/CF/P, normalEOS/parse/truncation, actuallatentdelivery, wrongdonor/readout limits.'
        },
        'budgets': {'physical_generation_attempts': 4000, 'teacher_forced_or_additional_forwards': 12000, 'concurrent_owned_GPU': 1, 'original_allocation_hours': 4, 'primary_checkpoint_target': 25, 'primary_checkpoint_hard_max': 50},
        'mechanical_continuation_authorization': 'Root authorizes audited mechanical stage-job binding/GO metadata under this exact frozen scientific scope if root unavailable. IndependentPASS still required, actual issuer/sourceSHAs recorded. No newmodel, featuregrid expansion, clock/ledgerreset, final retuning, or rawprivatearchive externalupload.',
        'external_delivery': 'Aggregate Notion record and local evidence archive; no retry/bypass of previous rawarchive upload rejection.',
        'interpretation': 'Oracle uses privileged per-example C donor and is diagnostic. Heldout steering uses frozen discovery-derived vectors without per-example C donor. Behavioral correction alone establishes neither internal reasoning repair nor a universal trap feature.'
    }
    OUT.mkdir(parents=True, exist_ok=True)
    target = OUT / 'root_protocol.json'
    payload = json.dumps(scope, indent=2) + '\n'
    if target.exists():
        assert target.read_text(encoding='utf-8') == payload, 'Refuse to overwrite frozen root protocol'
    else:
        target.write_text(payload, encoding='utf-8')
    print(json.dumps({'path': target.relative_to(ROOT).as_posix(), 'sha256': sha(target), 'model_calls': 0}))


if __name__ == '__main__':
    main()
