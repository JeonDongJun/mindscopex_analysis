import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results/ct_or_multimode_20261122'
MODELS = ('2b', '27b', '35b')


def read_model(root, key):
    folder = root / key
    audited = json.loads((folder / 'audit.json').read_bytes())
    with ZipFile(folder / 'snapshot.zip') as archive:
        status = json.loads(archive.read('status.json'))
        assert status == audited['status']
        files = set(archive.namelist())
        on_rows = [json.loads(line) for line in archive.read('on.jsonl').splitlines()] if 'on.jsonl' in files else []
        on = {row['world_id']: row for row in on_rows}
        patch = [json.loads(line) for line in archive.read('patch.jsonl').splitlines()] if 'patch.jsonl' in files else []
        off = [json.loads(line) for line in archive.read('off.jsonl').splitlines()]
        summary = json.loads(archive.read('summary.json'))
    assert status['on'] == len(on) and status['patch'] == len(patch) and status['off'] == len(off)
    correct_controls = {row['key'].rsplit('/', 1)[0] for row in off if row['role'] == 'control' and row['outcome'] == 'correct'}
    return audited, on, patch, summary, correct_controls


def qualified(row):
    return row['outcome'] == 'correct' and row['final_only'] and row['edit']['anchor_seen']


def final_outcome(row):
    if row['close_origin'] == 'budget_forced':
        return row['secondary_outcome']
    return row['outcome']


def patch_breakdown(rows):
    groups = defaultdict(lambda: defaultdict(lambda: {'tested': set(), 'correct': set(), 'rows': 0,
                                                        'nonzero_edit_rows': 0, 'exact_donor_rows': 0}))
    for row in rows:
        g = groups[row['site']][row['condition']]
        g['tested'].add(row['world_id'])
        if qualified(row):
            g['correct'].add(row['world_id'])
        g['rows'] += 1
        g['nonzero_edit_rows'] += row['edit']['actual_norm'] > 0
        g['exact_donor_rows'] += row['edit'].get('exact_donor_state', False)
    return {site: {condition: {'worlds_tested': len(g['tested']), 'worlds_corrected': len(g['correct']),
                               'corrected_ids': sorted(g['correct']), 'rows': g['rows'],
                               'nonzero_edit_rows': g['nonzero_edit_rows'], 'exact_donor_rows': g['exact_donor_rows']}
                   for condition, g in conditions.items()} for site, conditions in groups.items()}


def answer_patch(root, key, audit, on):
    import hashlib
    import io

    import numpy as np
    from audit_ct_or_multimode_20261122 import bf32, grade, round_bf16, WORK

    path = root / (key + '_answer') / 'snapshot.zip'
    if not path.exists():
        return None
    plan = json.loads((WORK / 'panel.json').read_bytes())
    panel = {world['world_id']: world for world in plan['worlds']}
    with ZipFile(root / key / 'snapshot.zip') as native:
        off = {row['key']: row for row in map(json.loads, native.read('off.jsonl').splitlines())}
    with ZipFile(path) as archive:
        assert archive.testzip() is None
        status = json.loads(archive.read('status.json'))
        summary = json.loads(archive.read('summary.json'))
        assert summary['native_archive_sha256'] == audit['archive_sha256']
        rows = [json.loads(line) for line in archive.read('patch.jsonl').splitlines()] if status['patch'] else []
        assert len(rows) == len({r['key'] for r in rows}) == status['patch']
        extra_rows = [json.loads(line) for line in archive.read('shared_on.jsonl').splitlines()] if status.get('shared_on') else []
        assert len(extra_rows) == status.get('shared_on', 0)
        extra = {}
        for row in extra_rows:
            wid = row['world_id']
            assert wid in summary['shared_on_planned_ids'] and wid not in on and wid not in extra
            assert wid in audit['off_TSP_ids'] and row['case_id'] == panel[wid]['cases']['trap']['case_id']
            spec = panel[wid]['cases']['trap']['answer_spec']
            assert grade(spec, row['response'], row['grade']['outcome'] == 'truncated')['outcome'] == row['grade']['outcome']
            if row['close_origin'] == 'budget_forced':
                assert row['reasoning_generated_tokens'] == plan['on_cap'] and row['injected_ids']
            extra[wid] = {k: row[k] for k in ('close_origin', 'outcome', 'secondary_outcome') if k in row}
        if status['stage'] == 'complete':
            assert set(extra) == set(summary.get('shared_on_planned_ids', ()))
        for row in rows:
            wid = row['world_id']
            donor = on[wid]
            origin = row['close_origin']
            assert origin == donor['close_origin']
            assert (donor['outcome'] if origin == 'natural' else donor['secondary_outcome']) == 'correct'
            assert wid in summary['selection']['patch_panel'][origin] and wid in audit['off_TSP_ids']
            spec = panel[wid]['cases']['trap']['answer_spec']
            assert grade(spec, row['response'], row['grade']['outcome'] == 'truncated')['outcome'] == row['grade']['outcome']
            edit = row['edit']
            assert row['same_anchor_token'] == (edit['receiver_anchor_id'] == row['donor_anchor_id'])
            if edit['anchor_seen']:
                payload = archive.read('states/' + edit['state_file'])
                assert hashlib.sha256(payload).hexdigest() == edit['state_sha256']
                with np.load(io.BytesIO(payload), allow_pickle=False) as state:
                    expected = round_bf16(bf32(state['before']) + state['requested'])
                    assert np.array_equal(expected, state['after'])
            if row['condition'] == 'zero':
                assert edit['actual_norm'] == 0 and row['final_ids'] == off[wid + '/trap']['final_ids']
    by_origin = {origin: [row for row in rows if row['close_origin'] == origin] for origin in ('natural', 'budget_forced')}
    by_layer = {origin: dict(Counter(f'{r["layer"]}/{r["condition"]}' for r in selected if qualified(r)))
                for origin, selected in by_origin.items()}
    return {'stage': status['stage'], 'selection': summary['selection'],
            'patch': {origin: patch_breakdown(selected) for origin, selected in by_origin.items()},
            'qualified_corrections_by_layer': by_layer,
            'same_anchor_token_worlds': {origin: len({r['world_id'] for r in selected if r['same_anchor_token']})
                                         for origin, selected in by_origin.items()},
            'failure': summary['failure'], 'verified_rows': len(rows), 'shared_on': extra}


def main():
    common = argparse.ArgumentParser()
    common.add_argument('models', nargs='*')
    common.add_argument('--allow-incomplete', action='store_true')
    args = common.parse_args()
    models = args.models or MODELS
    if set(models) - set(MODELS) or len(set(models)) != len(models):
        common.error('Pass distinct model sizes from 2b, 27b, and 35b.')
    audits, on_by_model, patch_by_model, experiments, correct_controls = {}, {}, {}, {}, {}
    for key in models:
        audit, on, patch, summary, correct_controls[key] = read_model(RESULTS, key)
        if not args.allow_incomplete:
            assert audit['status']['stage'] == 'complete' and audit['status']['off'] == 438, key
        audits[key] = audit
        followup = answer_patch(RESULTS, key, audit, on)
        on_by_model[key] = {**on, **(followup['shared_on'] if followup else {})}
        patch_by_model[key] = patch_breakdown(patch)
        experiments[key] = {
            'stage': audit['status']['stage'], 'off_rows': audit['status']['off'],
            'off_outcomes': audit['native_off'], 'off_TSP': audit['off_TSP'],
            'off_TSP_by_family': audit['off_TSP_by_family'], 'on_tested': len(on),
            'on_natural_correct': audit['on'].get('correct', 0),
            'on_native_outcomes': audit['on'], 'on_forced_outcomes': audit['forced_close_outcomes'],
            'on_reasoning_tokens': summary['on_reasoning_tokens'], 'patch': patch_by_model[key],
            'eligible_patch_worlds': len(audit['patch_world_ids']),
            'missing_answer_boundary': len(audit['patch_anchors_missing']),
            'unreproduced_capture': summary['selection']['unreproduced_capture'],
            'answer_boundary_patch': followup,
        }
    tsp = {key: set(row['off_TSP_ids']) for key, row in audits.items()}
    comparisons = {}
    for left, right in combinations(models, 2):
        shared_tsp = tsp[left] & tsp[right]
        shared_on = shared_tsp & on_by_model[left].keys() & on_by_model[right].keys()
        pairs = Counter((on_by_model[left][w]['outcome'], on_by_model[right][w]['outcome']) for w in shared_on)
        final_pairs = Counter((final_outcome(on_by_model[left][w]), final_outcome(on_by_model[right][w])) for w in shared_on)
        shared_control = correct_controls[left] & correct_controls[right]
        comparisons[f'{left}/{right}'] = {'shared_tsp_count': len(shared_tsp), 'shared_tsp_ids': sorted(shared_tsp),
                                           'shared_correct_control_count': len(shared_control),
                                           'tsp_within_shared_correct_controls': {model: len(tsp[model] & shared_control) for model in (left, right)},
                                           'shared_on_count': len(shared_on), 'shared_on_ids': sorted(shared_on),
                                           'on_outcomes': {f'{a}/{b}': count for (a, b), count in sorted(pairs.items())},
                                           'on_outcomes_including_forced': {f'{a}/{b}': count for (a, b), count in sorted(final_pairs.items())}}
    shared = set.intersection(*tsp.values())
    shared_on = shared.intersection(*(set(rows) for rows in on_by_model.values()))
    shared_controls = set.intersection(*correct_controls.values())
    payload = {'models': experiments, 'pairwise_overlap': comparisons,
               'all_correct_control_count': len(shared_controls),
               'tsp_within_all_correct_controls': {model: len(worlds & shared_controls) for model, worlds in tsp.items()},
               'all_off_TSP_count': len(shared), 'all_off_TSP_ids': sorted(shared),
               'all_modes_tested_in_every_model': {wid: {model: {'native': rows[wid]['outcome'],
                                                               'with_forced': final_outcome(rows[wid])}
                                                        for model, rows in on_by_model.items()}
                                                   for wid in sorted(shared_on)},
               'any_off_TSP_count': len(set.union(*tsp.values()))}
    suffix = '_partial' if args.allow_incomplete else ''
    (RESULTS / f'cross_model_summary{suffix}.json').write_text(json.dumps(payload, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(payload, ensure_ascii=False))


if __name__ == '__main__':
    main()
