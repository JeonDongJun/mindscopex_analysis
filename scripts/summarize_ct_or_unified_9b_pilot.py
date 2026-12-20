"""Summarize the collected 8-situation Unified pilot without rerunning the model."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/ct_or_unified_9b_pilot_20261128'
WORK = ROOT / '_workspace/ct_or_unified_9b_pilot_20261128'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', type=Path, default=OUT / 'snapshot.zip')
    snapshot = parser.parse_args().snapshot
    with ZipFile(WORK / 'source.zip') as z:
        plan = json.loads(z.read('plan.json'))
    with ZipFile(snapshot) as z:
        assert z.testzip() is None
        run_files = set(z.namelist())

        def rows(name):
            path = f'run/{name}.jsonl'
            if path not in run_files:
                return {}
            values = [json.loads(line) for line in z.read(path).splitlines()]
            mapped = {r['key']: r for r in values}
            assert len(mapped) == len(values)
            return mapped

        status = json.loads(z.read('run/status.json'))
        off, on, patch, selection = (rows(name) for name in ('off', 'on', 'patch', 'selection'))
        runtime = json.loads(z.read('run/runtime.json')) if 'run/runtime.json' in run_files else None
    assert status['model'] == '9b' and status['dataset_sha256'] == plan['dataset_sha256']
    assert all(status[count] == len(values) for count, values in [('off_rows', off), ('on_rows', on), ('patch_rows', patch)])
    assert len(off) <= 24 and len(on) <= 8
    experiments = []
    for view in ('all', 'clear', 'aligned_pilot'):
        worlds = [w for w in plan['worlds'] if view in ('all', w['view'])]
        off_counts = {role: Counter(off[k]['outcome'] for w in worlds if (k := w['unit']+'/'+role) in off)
                      for role in ('control', 'trap', 'counterfactual')}
        on_counts = Counter(on[k]['outcome'] for w in worlds if (k := w['unit']+'/trap') in on)
        tsp = [w['unit'] for w in worlds if off.get(w['unit']+'/control', {}).get('outcome') == 'correct'
               and off.get(w['unit']+'/trap', {}).get('outcome') == 'lure']
        recovered = [u for u in tsp if on.get(u+'/trap', {}).get('outcome') == 'correct']
        experiments.append({'view': view, 'planned_situations': len(worlds), 'off': off_counts, 'trap_on': on_counts,
                            'tsp': len(tsp), 'tsp_ids': tsp, 'tsp_on_natural_recovery': len(recovered),
                            'tsp_on_recovery_ids': recovered})
    effects = []
    for donor in ('control_off', 'trap_on'):
        for method in ('residual', 'sae'):
            grouped = {role: {arm: {r['unit']: r for r in patch.values() if (r['donor'], r['method'], r['role'], r['arm']) == (donor, method, role, arm)}
                              for arm in ('target', 'random', 'zero')} for role in ('trap', 'counterfactual')}
            t, cf = grouped['trap'], grouped['counterfactual']
            complete = set.intersection(*(set(rows) for rows in t.values()))
            same = {u for u in complete if t['target'][u]['same_anchor_token']}
            cf_complete = set.intersection(*(set(rows) for rows in cf.values())) & complete
            effects.append({'donor': donor, 'method': method, 'paired_tsp': len(complete),
                            'target_correction': sum(t['target'][u]['outcome'] == 'correct' for u in complete),
                            'random_correction': sum(t['random'][u]['outcome'] == 'correct' for u in complete),
                            'zero_correction': sum(t['zero'][u]['outcome'] == 'correct' for u in complete),
                            'same_anchor': len(same), 'same_anchor_target_correction': sum(t['target'][u]['outcome'] == 'correct' for u in same),
                            'paired_with_initially_correct_cf': len(cf_complete),
                            'cf_correct_retained': sum(cf['target'][u]['outcome'] == 'correct' for u in cf_complete),
                            't_correct_and_cf_retained': sum(t['target'][u]['outcome'] == cf['target'][u]['outcome'] == 'correct' for u in cf_complete)})
    article_audit = []
    for world in plan['worlds']:
        unit = world['unit']
        for role, case in world['cases'].items():
            spec = case['answer_spec']
            if spec['kind'] != 'entity':
                continue
            for mode, values in (('off', off), ('on', on if role == 'trap' else {})):
                row = values.get(unit+'/'+role)
                if not row or row['outcome'] != 'other_incorrect':
                    continue
                answer = row['grade'].get('normalized')
                expected = {spec[label].strip().casefold().removeprefix('the '): outcome
                            for label, outcome in (('gold', 'correct'), ('lure', 'lure'))}
                if answer in expected and len(expected) == 2:
                    article_audit.append({'unit': unit, 'mode': mode, 'role': role,
                                          'answer': answer, 'outcome_if_article_optional': expected[answer]})
    report = {'status': status['stage'], 'sae': status['sae'], 'snapshot_file': snapshot.name,
              'snapshot_sha256': hashlib.sha256(snapshot.read_bytes()).hexdigest(),
              'runtime': runtime, 'behavior': experiments, 'patch': effects, 'capture': status['patch_capture'],
              'mean_seconds': status['mean_seconds'], 'baseline_generations': len(off)+len(on),
              'patch_generations': len(patch), 'forced_on_secondary': Counter(r.get('secondary_outcome') for r in on.values() if r.get('close_origin') == 'budget_forced'),
              'selection_rows': len(selection), 'posthoc_article_audit': article_audit}
    path = OUT / 'summary.json'
    path.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
