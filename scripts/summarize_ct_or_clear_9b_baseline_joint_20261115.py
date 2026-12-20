"""Read completed native baselines and preserve the C/T joint denominators."""
import argparse
import collections
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'results/ct_or_clear_v041_9b_causal_20261115'


def status(row):
    if not row['valid']:
        return 'invalid'
    outcome = row['grade']['outcome']
    return outcome if outcome in ('correct', 'lure') else 'other'


def summarize(path):
    worlds = {}
    for line in path.read_text(encoding='utf-8').splitlines():
        row = json.loads(line)
        pair = worlds.setdefault(row['world_id'], {})
        assert row['role'] not in pair, 'No duplicate baseline roles'
        pair[row['role']] = row
    assert all(set(pair) == {'control', 'trap', 'counterfactual', 'paraphrase'} for pair in worlds.values())
    joint = collections.Counter()
    roles = collections.defaultdict(collections.Counter)
    families = collections.defaultdict(collections.Counter)
    splits = collections.defaultdict(collections.Counter)
    for wid, pair in worlds.items():
        key = 'C_' + status(pair['control']) + '__T_' + status(pair['trap'])
        joint[key] += 1
        families[pair['trap']['family']][key] += 1
        splits[pair['trap']['analysis_split']][key] += 1
        for role, row in pair.items():
            roles[role][status(row)] += 1
    return {'worlds': len(worlds), 'primary_responses': 4 * len(worlds),
            'TSP_worlds': joint['C_correct__T_lure'], 'joint_C_T': dict(joint),
            'roles': {k: dict(v) for k, v in roles.items()},
            'families': {k: dict(v) for k, v in families.items()},
            'splits': {k: dict(v) for k, v in splits.items()}}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--include-completed-locked', action='store_true')
    a = p.parse_args()
    run = BASE / 'verified_remote/run'
    summaries = {'development': summarize(run / 'baseline/baseline.jsonl')}
    if a.include_completed_locked:
        for panel, expected in [('evaluation', 84), ('transfer', 232)]:
            folder = run / panel
            complete = json.loads((folder / 'complete.json').read_text())
            release = json.loads((folder / 'release.json').read_text())
            assert release['root_release'] and release['audit_release']
            assert complete['frozen_policy_sha256'] == release['frozen_policy_sha256']
            assert complete['baseline_cases'] == expected
            summaries[panel] = summarize(folder / 'baseline.jsonl')
            assert summaries[panel]['primary_responses'] == expected
    result = {'scope': 'Completed primary baselines only; extensions and supplementary grammar probes excluded',
              'panels': summaries,
              'aggregate_worlds': sum(x['worlds'] for x in summaries.values()),
              'aggregate_TSP': sum(x['TSP_worlds'] for x in summaries.values())}
    destination = BASE / ('root_joint_final.json' if a.include_completed_locked else 'root_joint_development.json')
    destination.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
