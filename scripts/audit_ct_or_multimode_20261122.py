"""Recompute the dataset invariants and the completed model metrics from raw records."""
import argparse
from collections import Counter, defaultdict
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile

import numpy as np

from audit_ct_or_clear_v03_20261115 import evaluate, normalize as value_normalize

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/ct_or_multimode_20261122'
WORK = ROOT / '_workspace/ct_or_multimode_20261122'
sys.path.insert(0, str(ROOT / 'experiments/jobs'))
from ct_or_clear_v03_qwen_native_20261115 import grade


def save(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=True, indent=2) + '\n', encoding='utf-8')


def dataset_audit():
    p = ROOT / 'experiments/assets/ct_or_clear_v042_20261115/dataset.json'
    source = json.loads(p.read_bytes())
    worlds = {w['world_id']: w['source_world'] for w in source['worlds']}
    repeated = defaultdict(list)
    numeric_role = Counter()
    r3_types = Counter()
    for w in source['worlds']:
        original = worlds[w['world_id']]
        main = original['answer_spec']
        for solver, spec, target in [('oracle', main, 'gold'), ('shortcut_oracle', main, 'lure'),
                                     ('cf_oracle', original['cf_answer_spec'], 'gold')]:
            label = value_normalize(evaluate(original[solver]), spec['kind'])
            assert label == value_normalize(spec[target], spec['kind']), (w['world_id'], solver, label)
        assert value_normalize(main['lure'], main['kind']) == value_normalize(original['cf_answer_spec']['gold'], main['kind'])
        repeated[(tuple(original['facts']), original['query'])].append(w['world_id'])
        if main['kind'] == 'number':
            from fractions import Fraction
            numeric_role['lure_larger' if Fraction(main['lure']) > Fraction(main['gold']) else 'lure_smaller'] += 1
        if 'campaign3' in w['cohort']:
            r3_types[w['family']] += 1
    receipt = {'worlds_with_recomputed_source_gold_lure_and_cf': len(worlds),
               'source_cf_has_old_lure_as_gold': len(worlds), 'numeric_role': dict(numeric_role),
               'r3_query_relocation_family_counts': dict(r3_types),
               'duplicate_underlying_fact_query_groups': [v for v in repeated.values() if len(v) > 1],
               'scope': 'Structured source recomputation; rendered adaptive T and C semantics, and adapted CF template matching, need separate review.'}
    save(OUT / 'source_oracle_audit.json', receipt)
    print(json.dumps(receipt))


def bf32(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32)


def round_bf16(value):
    bits = value.astype(np.float32, copy=False).view(np.uint32)
    return ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16).astype(np.uint16)


def model_audit(key):
    folder = OUT / key
    path = folder / 'snapshot.zip'
    plan = json.loads((WORK / 'panel.json').read_bytes())
    panel = {w['world_id']: w for w in plan['worlds']}
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        status = json.loads(z.read('status.json'))
        summary = json.loads(z.read('summary.json'))
        if 'runtime.json' in z.namelist():
            runtime = json.loads(z.read('runtime.json'))
        else:
            runtime = None

        def rows(name):
            if name + '.jsonl' not in z.namelist():
                return {}
            data = [json.loads(line) for line in z.read(name+'.jsonl').splitlines()]
            assert len(data) == len({r['key'] for r in data}) == status[name]
            return {row['key']: row for row in data}

        def regrade(case, row):
            expected = grade(case['answer_spec'], row['response'], row['outcome'] == 'truncated' or row.get('grade', {}).get('outcome') == 'truncated')
            assert expected['outcome'] == row['grade']['outcome']

        off, on, patch = (rows(k) for k in ('off', 'on', 'patch'))
        off_by_role = defaultdict(Counter)
        for k, row in off.items():
            wid, role = k.rsplit('/', 1)
            regrade(panel[wid]['cases'][role], row)
            off_by_role[role][row['outcome']] += 1
        tsp = sorted(wid for wid in panel if off.get(wid + '/control', {}).get('outcome') == 'correct'
                     and off.get(wid + '/trap', {}).get('outcome') == 'lure')
        assert len(tsp) == summary['TSP'] and off_by_role == summary['off_outcomes']
        on_outcomes = Counter()
        forced = Counter()
        on_families = defaultdict(Counter)
        for k, row in on.items():
            wid = row['world_id']
            assert wid in tsp
            regrade(panel[wid]['cases']['trap'], row)
            on_outcomes[row['outcome']] += 1
            on_families[row['family']][row['outcome']] += 1
            if row['close_origin'] == 'budget_forced':
                assert row['reasoning_generated_tokens'] == plan['on_cap'] and row['injected_ids']
                forced[row['secondary_outcome']] += 1
        assert on_outcomes == summary['on_outcomes'] and forced == summary['on_forced_secondary']
        outcomes, changes, sites = defaultdict(Counter), Counter(), defaultdict(lambda: defaultdict(set))
        zero = 0
        for k,row in patch.items():
            wid, site, layer, condition = k.rsplit('/', 3)
            assert on[wid + '/trap']['outcome'] == 'correct' and on[wid + '/trap']['close_origin'] == 'natural'
            regrade(panel[wid]['cases']['trap'], row)
            trace = row['edit']
            base = (site, int(layer), condition)
            outcomes[base][row['outcome']] += 1
            if 'state_file' in trace:
                payload = z.read('states/' + trace['state_file'])
                assert hashlib.sha256(payload).hexdigest() == trace['state_sha256']
                with np.load(io.BytesIO(payload), allow_pickle=False) as x:
                    assert np.array_equal(round_bf16(bf32(x['before']) + x['requested']), x['after'])
                    changes[condition] += 1
            if condition == 'zero':
                assert row['final_ids'] == off[wid+'/trap']['final_ids'] and trace['actual_norm'] == 0
                zero += 1
            if row['outcome'] == 'correct' and row['final_only'] and trace['anchor_seen']:
                sites[(site, int(layer))][condition].add(wid)
            if site == 'final_prefix_end':
                assert row['recip_header'][-1] == row['donor_header'][-1] == trace['receiver_anchor_id']
        out = {'model': key, 'runtime':runtime, 'status':status, 'archive_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
               'native_off': dict(off_by_role), 'off_TSP':len(tsp), 'off_TSP_ids':tsp, 'off_TSP_by_family':summary['TSP_by_family'],
               'on':dict(on_outcomes), 'on_selection_by_family':dict(on_families), 'forced_close_outcomes':dict(forced),
               'on_worlds_tested':len(on),'on_TSP_recovered_natural': [r['world_id'] for r in on.values() if r['outcome']=='correct'],
               'patch_world_ids':summary['selection'].get('patch_panel', []), 'patch_anchors_missing':summary['selection']['missing_matched_late_anchor'],
               'patch_cases_by_site_and_layer':{f'{s}/{l}/{c}':dict(v) for (s,l,c),v in outcomes.items()},
               'patch_complete_answer_only_corrections':{f'{s}/{l}':{c:sorted(v) for c,v in d.items()} for (s,l),d in sites.items()},
               'raw_rows':len(patch),'zero_exact_ID_match':zero,'verified_BF16_changes_by_condition':dict(changes)}
        save(folder / 'audit.json', out)
        print(json.dumps({k:v for k,v in out.items() if k not in ('runtime','off_TSP_ids','patch_cases_by_site_and_layer','on_TSP_recovered_natural')}))


if __name__ == '__main__':
    a = argparse.ArgumentParser()
    a.add_argument('target', choices=('dataset','2b','27b','35b'))
    target = a.parse_args().target
    if target == 'dataset':
        dataset_audit()
    else:
        model_audit(target)
