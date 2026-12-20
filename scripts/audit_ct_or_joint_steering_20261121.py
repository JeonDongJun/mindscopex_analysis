"""Verify recovered response counts, fixed-vector arithmetic and paired outcomes."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / '_workspace/ct_or_joint_steering_20261121'
OUT = ROOT / 'results/ct_or_joint_steering_20261121'
sys.path.insert(0, str(WORK))
from native_base import grade


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def bfloat_to_float(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32)


def float_to_bfloat(values):
    bits = values.astype(np.float32, copy=False).view(np.uint32)
    return ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16).astype(np.uint16)


def audit_phase(archive, phase):
    import io
    checks = Counter()

    def data(split):
        path = WORK / 'data' / f'{split}.json'
        return {c['case_id']: c for c in json.loads(path.read_bytes())['cases']}

    def raw_rows(split, condition):
        raw = archive.read(f'run/{split}/{condition}.jsonl')
        rows = [json.loads(line) for line in raw.splitlines()]
        assert len(rows) == len({r['case_id'] for r in rows})
        return {r['case_id']: r for r in rows}

    def load_vector(label):
        return np.load(io.BytesIO(archive.read(f'run/vectors/{label}.npy')), allow_pickle=False)

    def grade_rows(rows, cases, vector=None, layer=None):
        assert rows.keys() == cases.keys()
        repeat = {}
        for key, row in rows.items():
            expected = grade(cases[key]['answer_spec'], row['response'], row['truncated'])
            assert expected == row['grade']
            assert row['valid'] == (row['eos_terminated'] and not row['visible_thinking_tags']
                                    and expected['outcome'] in ('correct', 'lure', 'other_incorrect'))
            if not row['valid']:
                expected['outcome'] = 'invalid'
            repeat[key] = expected['outcome']
            checks['responses_regraded'] += 1
            for edit in row['actual_edits']:
                assert vector is not None and edit['layer'] == layer
                assert edit['location'] == 'first_answer_content_prediction'
                assert edit['observed_prefix_ids'] == row['native_boundary']['boundary_prefix_ids']
                assert edit['scale_after_cap_rounding'] == 1 and edit['backoff_count'] == 0
                saved = archive.read(edit['state_file'])
                assert digest(saved) == edit['state_sha256']
                with np.load(io.BytesIO(saved), allow_pickle=False) as state:
                    a, b = state['before_bits'], state['after_bits']
                    assert np.array_equal(float_to_bfloat(bfloat_to_float(a) + vector), b)
                    assert np.allclose(edit['actual_delta_norm'], np.linalg.norm(bfloat_to_float(b) - bfloat_to_float(a)), atol=1e-6)
                checks['exact_fixed_BF16_additions'] += 1
        return repeat

    def compare(cases, native, edited):
        grouped = defaultdict(dict)
        for key, row in cases.items():
            grouped[row['world_id']][row['role']] = key
        tsp = [g for g in grouped.values() if native[g['control']] == 'correct' and native[g['trap']] == 'lure']
        corrected = [g for g in tsp if edited[g['trap']] == 'correct']
        harm = [key for key in cases if native[key] == 'correct' and edited[key] != 'correct']
        gain = [key for key in cases if native[key] != 'correct' and edited[key] == 'correct']
        cfx = [g for g in grouped.values() if native[g['counterfactual']] == 'correct']
        jointly_correct = [g for g in corrected if edited[g['control']] == edited[g['counterfactual']] == 'correct']
        strict_cfx = [g for g in corrected if g in cfx and edited[g['counterfactual']] == 'correct']
        return {'native_TSP': len(tsp), 'TSP_corrections': len(corrected),
                'corrected_worlds': [cases[g['trap']]['world_id'] for g in corrected],
                'corrected_contexts': sorted({cases[g['trap']]['context_family_id'] for g in corrected}),
                'corrected_gold_labels': sorted({cases[g['trap']]['answer_spec']['gold'] for g in corrected}, key=int),
                'correct': sum(value == 'correct' for value in edited.values()),
                'correct_by_role': dict(Counter(cases[key]['role'] for key in cases if edited[key] == 'correct')),
                'outcomes_by_role': {role: dict(Counter(edited[key] for key in cases if cases[key]['role'] == role))
                                     for role in ('control','trap','counterfactual','paraphrase')},
                'invalid': sum(value == 'invalid' for value in edited.values()),
                'lost': len(harm), 'lost_by_role': dict(Counter(cases[key]['role'] for key in harm)),
                'gained': len(gain), 'net': len(gain) - len(harm),
                'lost_cases': harm, 'gained_cases': gain,
                'TSP_corrected_with_matching_C_and_CF_correct': len(jointly_correct),
                'TSP_corrected_with_native_correct_CF_preserved': len(strict_cfx),
                'native_correct_CF_among_TSP': sum(g in cfx for g in tsp)}

    def verify_summary(actual, remote):
        for key in ('native_TSP', 'TSP_corrections', 'correct', 'lost', 'gained'):
            assert actual[key] == remote[key], (key, actual[key], remote[key])
        assert set(actual['corrected_worlds']) == set(remote['corrected_worlds'])
        assert set(actual['lost_cases']) == set(remote['lost_cases'])
        assert set(actual['gained_cases']) == set(remote['gained_cases'])

    def latent_delivery(rows, baseline, panel, selected):
        ids = selected['feature_ids']
        signs = np.sign(np.asarray(selected['coefficients']))
        target_cases = [c for c in panel.values() if c['role'] == 'trap' and baseline[c['case_id']] == 'lure'
                        and baseline[c['world_id'] + '__control'] == 'correct']
        signed = np.zeros((len(target_cases), len(ids)))
        raw_changes = signed.copy()
        observed = 0
        for i, case in enumerate(target_cases):
            edits = rows[case['case_id']]['actual_edits']
            if not edits:
                continue
            observed += 1
            with np.load(io.BytesIO(archive.read(edits[0]['state_file'])), allow_pickle=False) as state:
                before = dict(zip(state['z_before_ids'], state['z_before_values']))
                after = dict(zip(state['z_after_ids'], state['z_after_values']))
                difference = [float(after.get(feature, 0) - before.get(feature, 0)) for feature in ids]
            raw_changes[i] = difference
            signed[i] = signs * difference
        positive = (signed > 1e-6).sum(axis=0)
        return {'expected_TSP': len(target_cases), 'observed_TSP': observed,
                'features_changing_at_least_once': int((np.abs(raw_changes) > 1e-6).any(axis=0).sum()),
                'features_positive_in_at_least_half_TSP': [feature for i, feature in enumerate(ids)
                    if len(target_cases) > 0 and positive[i] >= .5 * len(target_cases) and signed[:, i].mean() > 1e-6],
                'positive_count_per_feature': {str(feature): int(positive[i]) for i, feature in enumerate(ids)}}

    frozen_input = archive.read('run/freeze.json')
    frozen = json.loads(frozen_input)
    assert digest(archive.read('run/vectors/frozen.npy')) == frozen['vector_sha256']
    layer = frozen['selected']['layer']
    selected_vector = load_vector('frozen')
    train, cal = data('train'), data('calibration')
    res = {'freeze_sha256': digest(frozen_input), 'selected': frozen['selected']['name'], 'layer': layer,
           'calibration_pass': frozen['selected']['calibration_pass'], 'main_policy': frozen['main_policy']}
    if phase == 'develop':
        completed = json.loads(archive.read('run/develop_complete.json'))
        assert completed['freeze_sha256'] == res['freeze_sha256']
        train_base = grade_rows(raw_rows('train', 'native'), train)
        cal_base = grade_rows(raw_rows('calibration', 'native'), cal)
        res.update(train=compare(train, train_base, train_base), calibration=compare(cal, cal_base, cal_base), candidates={})
        for candidate in frozen['candidates']:
            candidate_layer = candidate['layer']
            candidate_vector = load_vector(f'learned_L{candidate_layer}') * candidate['dose']
            candidate_ids = raw_rows('calibration', candidate['name'])
            sc = compare(cal, cal_base, grade_rows(candidate_ids, cal, candidate_vector, candidate_layer))
            verify_summary(sc, candidate['score'])
            res['candidates'][candidate['name']] = sc
        verify_summary(res['train'], completed['train'])
        verify_summary(res['calibration'], completed['calibration'])
        caa = load_vector(f'caa_L{layer}')
        caa = (caa / np.linalg.norm(caa) * np.linalg.norm(selected_vector)).astype(np.float32)
        match = grade_rows(raw_rows('calibration', 'matched_caa'), cal, caa, layer)
        res['candidates']['matched_caa'] = compare(cal, cal_base, match)
        verify_summary(res['candidates']['matched_caa'], frozen['calibration_matched_caa'])
        qa = raw_rows('qa', 'zero')
        qa_base = raw_rows('calibration', 'native')
        assert len(qa) == 4 and all(row['generated_ids'] == qa_base[key]['generated_ids'] for key, row in qa.items())
        grade_rows(qa, {key: cal[key] for key in qa}, np.zeros_like(selected_vector), 19)
    elif phase == 'final':
        completed = json.loads(archive.read('run/final_complete.json'))
        assert completed['freeze_sha256'] == res['freeze_sha256']
        assert completed['final_data_sha256'] == digest((WORK / 'data/final.json').read_bytes())
        release = json.loads((OUT / 'final_release.json').read_bytes())
        assert release['freeze_sha256'] == res['freeze_sha256']
        assert release['final_sha256'] == completed['final_data_sha256']
        assert release['criteria_sha256'] == digest((OUT / 'final_acceptance.json').read_bytes())
        final = data('final')
        baseline_rows = raw_rows('final', 'native')
        baseline = grade_rows(baseline_rows, final)
        res['scores'] = {'native': compare(final, baseline, baseline)}
        for condition in ('joint', 'zero', 'reverse', 'matched_caa', 'random_17', 'random_29', 'random_43'):
            rows = raw_rows('final', condition)
            vector = load_vector(f'final_{condition}')
            if condition == 'zero':
                assert not vector.any()
                assert all(row['generated_ids'] == baseline_rows[key]['generated_ids'] for key, row in rows.items())
            elif condition == 'joint':
                assert np.array_equal(vector, selected_vector)
            elif condition == 'reverse':
                assert np.array_equal(vector, -selected_vector)
            else:
                assert np.isclose(np.linalg.norm(vector), np.linalg.norm(selected_vector), rtol=1e-6)
            res['scores'][condition] = compare(final, baseline, grade_rows(rows, final, vector, layer))
            verify_summary(res['scores'][condition], completed['scores'][condition])
        s = res['scores']['joint']
        t = json.loads((OUT / 'final_acceptance.json').read_bytes())['behavioral_signal']
        tested_controls = [name for name in res['scores'] if name == 'reverse' or name.startswith('random_')]
        res['acceptance_checks'] = {
            'minimum_TSP_corrections': s['TSP_corrections'] >= t['minimum_TSP_corrections'],
            'diverse_contexts': len(s['corrected_contexts']) >= t['minimum_corrected_contexts'],
            'diverse_gold_labels': len(s['corrected_gold_labels']) >= t['minimum_distinct_corrected_gold_labels'],
            'more_TSP_corrections_than_reverse_and_random': all(
                s['TSP_corrections'] > res['scores'][name]['TSP_corrections'] for name in tested_controls),
            'positive_net_and_total_loss_within_budget': s['net'] >= t['minimum_net_accuracy_gain']
                and s['lost'] <= t['maximum_total_native_correct_losses'],
            'zero_C_losses': s['lost_by_role'].get('control', 0) == t['maximum_control_native_correct_losses'],
            'zero_CF_losses': s['lost_by_role'].get('counterfactual', 0) == t['maximum_counterfactual_native_correct_losses'],
            'all_valid': not s['invalid'],
            'zero_identity_exact': True,
        }
        res['direction_specific_criteria_met'] = all(res['acceptance_checks'].values())
    elif phase in ('sae_develop', 'sae_final'):
        sae_bytes = archive.read('run/sae_freeze.json')
        sae = json.loads(sae_bytes)
        assert sae['dense_freeze_sha256'] == res['freeze_sha256'] and not sae['final_inputs_accessed']
        res['sae_freeze_sha256'] = digest(sae_bytes)
        res['sae_selected'] = sae['selected']['name']
        res['sae_calibration_pass'] = sae['selected']['calibration_pass']
        if phase == 'sae_develop':
            completed = {'usage': json.loads(archive.read('run/sae_develop_usage.json'))}
            cal_base = grade_rows(raw_rows('calibration', 'native'), cal)
            res['candidates'] = {}
            for candidate in sae['candidates']:
                vector_name = f'{candidate["name"]}_matched'
                v = load_vector(vector_name)
                assert digest(archive.read(f'run/vectors/{vector_name}.npy')) == candidate['vector_sha256']
                assert np.isclose(np.linalg.norm(v), np.linalg.norm(selected_vector), rtol=1e-6)
                rows = raw_rows('sae_calibration', candidate['name'])
                report = compare(cal, cal_base, grade_rows(rows, cal, v, layer))
                verify_summary(report, candidate['score'])
                report['latent_delivery'] = latent_delivery(rows, cal_base, cal, candidate)
                res['candidates'][candidate['name']] = report
        else:
            completed = json.loads(archive.read('run/sae_complete.json'))
            assert completed['freeze_sha256'] == res['sae_freeze_sha256'] and sae['selected']['calibration_pass']
            final = data('final')
            native = grade_rows(raw_rows('final', 'native'), final)
            res['scores'] = {}
            chosen = sae['selected']
            v = load_vector(f'{chosen["name"]}_matched')
            for condition, vector in (('selected', v), ('reverse', -v)):
                rows = raw_rows('sae_final', condition)
                report = compare(final, native, grade_rows(rows, final, vector, layer))
                verify_summary(report, completed['scores'][condition])
                report['latent_delivery'] = latent_delivery(rows, native, final, chosen)
                res['scores'][condition] = report
    else:
        raise ValueError(phase)
    res.update(usage=completed['usage'], audit_checks=dict(checks), phase=phase)
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=('develop', 'final', 'sae_develop', 'sae_final'))
    phase = parser.parse_args().phase
    target = OUT / f'{phase}_results.zip'
    with zipfile.ZipFile(target) as archive:
        assert archive.testzip() is None
        result = audit_phase(archive, phase)
    result['evidence_zip_sha256'] = digest(target.read_bytes())
    (OUT / f'{phase}_audit.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf8')
    summarize = {k: result[k] for k in ('phase', 'selected', 'layer', 'calibration_pass', 'main_policy', 'usage',
                                       'audit_checks', 'sae_selected', 'sae_calibration_pass') if k in result}
    for field in ('train', 'calibration', 'candidates', 'scores'):
        if field not in result:
            continue
        keys = ('native_TSP', 'TSP_corrections', 'correct', 'lost', 'gained', 'lost_by_role', 'corrected_contexts')
        values = result[field]
        summarize[field] = {k: values[k] for k in keys} if field in ('train','calibration') else {
            name: {k: row[k] for k in keys} for name, row in values.items()}
    print(json.dumps(summarize))


if __name__ == '__main__':
    main()
