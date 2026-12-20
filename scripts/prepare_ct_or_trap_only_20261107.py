"""Amend the development protocol to trap-only screening, preserving prior packs."""
import copy
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'experiments/assets/cognitive_traps_frontier_structure_dev_20261107'
OUT = ROOT / 'experiments/assets/cognitive_traps_frontier_trap_only_dev_20261107'


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    assert not OUT.exists(), 'Preserve every prepared/frozen plan version'
    old = read(SOURCE / 'plan.json'); src = read(SOURCE / 'all_candidates.json')['cases']
    reg = read(ROOT / 'experiments/datasets/ct_or_current.json')
    canonical = ROOT / reg['primary_view_path']; assert sha(canonical) == reg['primary_view_sha256']
    baseline = [c for c in read(canonical)['cases'] if c['role'] == 'control_base']
    baseline_by_world = {c['scenario_id']: c for c in baseline}
    pilot = {w for f in old['family_rows'] for w in f['pilot_worlds']}
    controls = {c['scenario_id']: c for c in src if c['role'] == 'control_base'}
    traps = []
    for source in src:
        if source['role'] != 'trap':
            continue
        c = copy.deepcopy(source)
        c.update(dataset_id='CT-OR-v3-frontier-trap-only-dev',
                 source_prepared_case_id=source['case_id'],
                 baseline_control_case_id=baseline_by_world[c['parent_scenario_id']]['case_id'],
                 matched_confirmation_control_case_id=controls[c['scenario_id']]['case_id'],
                 search_status='not_run')
        assert c['answer_spec'] == baseline_by_world[c['parent_scenario_id']]['answer_spec']
        traps.append(c)
    assert len(traps) == 1050 and len(baseline) == 175
    pilot_traps = [c for c in traps if c['parent_scenario_id'] in pilot]
    pilot_base = [c for c in baseline if c['scenario_id'] in pilot]
    assert len(pilot_traps) == 210 and len(pilot_base) == 35
    catalog = ROOT / '_workspace/cognitive_traps_frontier_models_20261107/openrouter_catalog.json'
    metadata = {m['id']: m for m in read(catalog)['data']}
    active = ['openai/gpt-6.1-terra', 'openai/gpt-6-luna']
    for model in active:
        assert not metadata[model]['reasoning']['mandatory'] and 'none' in metadata[model]['reasoning']['supported_efforts']
    plan = {
        'client_date': '2026-11-07', 'status': 'prepared_dataset_screening_not_run',
        'protocol_id': 'CT-OR-frontier-trap-only-v1',
        'supersedes_protocol_only': 'experiments/assets/cognitive_traps_frontier_structure_dev_20261107/plan.json',
        'source_plan_sha256': sha(SOURCE / 'plan.json'), 'canonical_primary_sha256': sha(canonical),
        'model_catalog_sha256': sha(catalog),
        'requested_targets': ['gpt-6.1-terra', 'gpt-6-luna', 'deepseek-4.1-pro'],
        'active_exact_model_ids': active,
        'pending_exact_model': {'requested': 'deepseek-4.1-pro', 'status': 'not_found_in_public_catalog_or_official_model_list',
                                'no_silent_substitution': True, 'clarification_requested': True,
                                'available_Pro_option': 'deepseek/deepseek-v4-pro-0813',
                                'available_Pro_option_OFF_supported': True},
        'previous_models': 'Historical GPT6Sol/Opus results are preserved; they are not the active requested targets.',
        'mode': 'reasoning_OFF_only',
        'openrouter_request': {'reasoning': {'enabled': False, 'effort': 'none'}, 'max_tokens': 64,
                               'provider': {'require_parameters': True, 'allow_fallbacks': False}},
        'off_evidence': 'Check returned reasoning token count and trace fields, ordinary-content thinking tags, truncation. Missing telemetry is unverified, not zero. Preserve raw response before parsing.',
        'stages': {
            'baseline': 'One original clear control per175worlds permodel once. Reuse only an exact model/prompt/system/request match with recorded generation and hash; historical response is labelled historical. Model-specific control-correct eligibility, no assuming the167Sol successes transfer.',
            'screen': 'Only trap candidates. Original facts/query/answer/target lure fixed. Original baseline correct plus designated lure is a screening hit. No repeated four-expression sweep.',
            'iterate': 'Up to3discovery rounds, at most2leading structures pertype, one change at a time. Keep failures and reject semantic ambiguity. Report each model separately and intersections; all3participating models are search targets, not unseen-model holdouts.',
            'confirm': 'For frozen winners only, run matched clear control plus selected trap in3fresh independent pairs. Same complete facts/query/additions in each pair. Require3/3control-correct and3/3designated-lure for stable pairedTSP. Do not conditionally replace failed repetitions.',
            'diagnose_optional': 'Question position, neutral wrapper, length, and second trap expression only for selected successes or later mechanism/SAE analysis.',
            'generalize': 'Preserve existing prospective parent-world partitions. Freeze winners before checking other situations. Re-tuned validation becomes development. Original175worlds were exposed historically; new material and new sentence templates are needed for external generalization.'},
        'metric_names': {'screening_hit': 'Original baseline control correct, candidate designated lure; not yet freshly confirmed.',
                         'paired_TSP': 'A matched control-correct/trap-designated-lure pair in a fresh confirmation.',
                         'stable_paired_TSP': '3/3fresh pairedTSP repetitions after candidate freeze.',
                         'legacy_strict_four_expression_TSP': 'Two controls correct AND two traps designated lure; optional secondary metric only. Never silently compare new paired counts to old strict4form counts.'},
        'when_controls_must_be_rechecked': ['final candidate confirmation', 'new fact or derived salient summary', 'query/answer scope changed (reject if not equivalent)', 'different model or request settings', 'uncertain baseline grade'],
        'counts_per_model': {'all_source_worlds': 175, 'all_trap_candidates': 1050,
                             'pilot_source_worlds': 35, 'pilot_baseline_once': 35,
                             'pilot_trap_screens': 210, 'pilot_inputs_before_confirmation': 245,
                             'previous_four_form_pilot_inputs': 840},
        'counts_if_all3_requested_models_available': {'pilot_inputs_before_confirmation': 735,
                                                      'previous_four_form_pilot_inputs': 2520},
        'API_dataset_calls_made': 0,
        'off_preflight_results': 'results/cognitive_traps_frontier_OFF_preflight_20261107/summary.json',
        'candidate_wording_review': 'Programmatic invariant checks passed; each promoted wording still needs equivalence/ambiguity review. Preliminary candidates are not successful attacks.',
        'family_rows': old['family_rows'],
        'references': ['https://developers.openai.com/api/docs/models/gpt-6.1-terra',
                       'https://developers.openai.com/api/docs/models/gpt-6-luna',
                       'https://api-docs.deepseek.com/api/list-models/',
                       'https://api-docs.deepseek.com/guides/thinking_mode/']}
    OUT.mkdir(parents=True)
    files = {'plan.json': plan, 'baseline_controls.json': {'cases': baseline},
             'trap_candidates.json': {'cases': traps},
             'pilot_baseline_controls.json': {'cases': pilot_base},
             'pilot_trap_candidates.json': {'cases': pilot_traps},
             'matched_confirmation_controls.json': {'status': 'Evaluate selected candidates only; not all these controls every round', 'cases': list(controls.values())},
             'world_partitions.json': read(SOURCE / 'world_partitions.json')}
    for name, value in files.items():
        (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    manifest = {p.name: {'sha256': sha(p), 'bytes': p.stat().st_size} for p in OUT.iterdir()}
    (OUT / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps({'status': plan['status'], 'active_models': active, 'DeepSeek': 'pending exact-name clarification',
                      'pilot_inputs_per_model': 245, 'dataset_API_calls': 0}, ensure_ascii=False))


if __name__ == '__main__':
    main()
