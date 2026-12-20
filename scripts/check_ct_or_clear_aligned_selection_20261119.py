"""Small synthetic CPU guards for selection failures; not experimental evidence."""
import copy
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / '_workspace/ct_or_clear_9b_aligned_sae_20261119/bundle/aligned_selection.py'
spec = importlib.util.spec_from_file_location('aligned_selection_fixture', SOURCE)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def fixtures(tsp_count=4, extras=2):
    worlds, cases, rows = [], [], []
    for index in range(tsp_count + extras):
        wid, group = f'fixture_w{index}', f'fixture_g{index % 2}'
        worlds.append({'world_id': wid, 'context_family_id': group, 'template_group_id': group,
                       'answer_spec': {'gold': str(2 + index % 3)}, 'oracle': {'workers': 2 + index % 3}})
        for role in m.ROLES:
            outcome = 'lure' if role == 'trap' and index < tsp_count else 'correct'
            # TSP CF correctness is intentionally unrelated to TSP status.
            case_id = wid + '__' + role
            cases.append({'case_id': case_id, 'world_id': wid, 'role': role})
            rows.append({'case_id': case_id, 'world_id': wid, 'context_family_id': group,
                         'family': 'work_rate', 'role': role, 'grade': {'outcome': outcome},
                         'valid': True, 'eos_terminated': True, 'truncated': False,
                         'visible_thinking_tags': False, 'actual_edits': []})
    return worlds, cases, rows


POLICY = {'policy_id': 'fixture_p', 'checkpoint_id': 'fixture_dictionary',
          'layer': 12, 'location': 'prompt_end', 'dose': .5,
          'feature_ids': [10, 20], 'coefficients': [1., -1.], 'vector_sha256': 'fixture_sha'}


def event(before=(0., 1.), after=(1., 0.)):
    return {'latent_reencoded': True, 'monitor_feature_ids': [10, 20],
            'selected_before': list(before), 'selected_after': list(after)}


def run():
    passed = []
    worlds, cases, baseline = fixtures(tsp_count=10, extras=2)
    plan = m.build_discovery_plan(worlds, cases, baseline)
    assert len(plan['seed_worlds']) == 8 and len(plan['extra_worlds']) == 2
    assert set(plan['extra_worlds']).isdisjoint(plan['native_TSP_worlds'])
    assert len(plan['train_worlds']) == 10 and len(plan['seed_groups']) == 2
    passed.append('unused_TSP_cannot_become_preservation_extras')

    # A single observed positive event out of four must not pass a50% delivery
    # gate after silently dropping unavailable cases or inventing raw zeros.
    _, _, baseline4 = fixtures(tsp_count=4, extras=0)
    traps = [copy.deepcopy(row) for row in baseline4 if row['role'] == 'trap']
    traps[0]['actual_edits'] = [event(before=(0., 0.), after=(1., 0.))]
    dm = m.delivery_metrics(traps, [10, 20], [1., -1.])
    assert not dm['pass'] and dm['all_TSP_count'] == 4 and dm['observed_count'] == 1
    assert dm['cases'][1]['before'] is None and dm['missing_count'] == 3
    traps[1]['actual_edits'] = [event(before=(0., 0.), after=(1., 0.))]
    dm = m.delivery_metrics(traps, [10, 20], [1., -1.])
    assert dm['pass'] and dm['delivered_feature_ids'] == [10]
    passed.append('missing_delivery_retains_denominator_and_raw_unavailable')

    worlds, cases, baseline = fixtures()
    actual = copy.deepcopy(baseline)
    # Correct T in two groups; baseline-correct CF loss must still disqualify,
    # even though an equal number of baseline-wrong CFs become correct.
    for row in baseline:
        if row['role'] == 'counterfactual' and row['world_id'] == 'fixture_w0':
            row['grade']['outcome'] = 'lure'
    for row in actual:
        if row['role'] == 'trap' and row['world_id'] in {'fixture_w0', 'fixture_w1'}:
            row['grade']['outcome'] = 'correct'
        if row['role'] == 'trap' and row['world_id'] in {f'fixture_w{i}' for i in range(4)}:
            row['actual_edits'] = [event()]
        if row['role'] == 'counterfactual' and row['world_id'] == 'fixture_w5':
            row['grade']['outcome'] = 'lure'
    metrics = m.policy_metrics(actual, baseline, POLICY, worlds, mechanism_gate=True)
    assert metrics['corrected_TSP_count'] == 2 and metrics['corrected_group_count'] == 2
    assert metrics['actual_correct_by_role']['counterfactual'] == metrics['native_correct_by_role']['counterfactual']
    assert not metrics['primary_eligible'] and metrics['loss_count_by_role']['counterfactual'] == 1
    assert metrics['joint_CF_previously_wrong_newly_correct_worlds'] == ['fixture_w0']
    try:
        m.policy_metrics(actual[:-4], baseline, POLICY, worlds, True)
        raise AssertionError('Missing whole world must not be silently excluded')
    except AssertionError as exc:
        assert str(exc) == 'Incomplete or altered actual policy cohort'
    passed.append('CF_gains_cannot_hide_CF_loss_and_missing_world_cannot_disappear')

    seeds = ['fixture_w0', 'fixture_w1']
    raw = []
    for wid in seeds:
        for layer in range(32):
            for location in ('workforce_fact_end', 'prompt_end', m.FIRST_CONTENT):
                correct = location == m.FIRST_CONTENT and layer in (30, 31)
                raw.append({'world_id': wid, 'layer': layer, 'location': location,
                            'valid': True, 'grade': {'outcome': 'correct' if correct else 'lure'}})
    selected = m.choose_sites(raw, worlds, seeds)
    assert len(selected) == 1 and selected[0]['layer'] == 30
    assert selected[0]['location'] == m.FIRST_CONTENT
    passed.append('L31_answer_copy_is_not_primary_localization')

    # The diagnostic exists independently of main eligibility and cannot be
    # promoted from a failed calibration; identical main/diagnostic runs merge.
    failed = {**metrics, 'policy_id': POLICY['policy_id'], 'primary_eligible': False}
    train = m.freeze_train([failed], [POLICY])
    final = m.freeze_final([], train)
    assert final['main_policy'] == {'kind': 'identity'}
    assert len(final['policies']) == 1 and final['policies'][0]['evaluation_roles'] == ['predefined_diagnostic_only']
    good = {**metrics, 'primary_eligible': True}
    train_good = m.freeze_train([good], [POLICY])
    final_good = m.freeze_final([good], train_good)
    assert len(final_good['policies']) == 1
    assert final_good['policies'][0]['evaluation_roles'] == ['selected_main', 'predefined_diagnostic']
    passed.append('identity_fallback_and_no_duplicate_main_diagnostic_generation')
    print(json.dumps({'status': 'PASS', 'synthetic_fixtures_only': True, 'checks': passed,
                      'model_calls': 0, 'source': SOURCE.relative_to(ROOT).as_posix()}))


if __name__ == '__main__':
    run()
