"""Independently score fixed-layer donor transfer checkpoints."""
import argparse
from collections import Counter, defaultdict
import hashlib
import io
import json
from zipfile import ZipFile

import numpy as np

from audit_ct_or_multimode_20261122 import bf32, grade, round_bf16
from build_ct_or_donor_transfer_20261127 import OUT, ROOT


def read_rows(z, name):
    path = name + '.jsonl'
    if path not in z.namelist():
        return {}
    rows = [json.loads(raw) for raw in z.read(path).splitlines()]
    by_id = {row['key']: row for row in rows}
    assert len(rows) == len(by_id)
    return by_id


def regrade(spec, row):
    local = grade(spec, row['response'], row['grade']['outcome'] == 'truncated')
    assert local == row['grade']
    return local['normalized'] if row['complete'] and row['final_only'] else None


def local_2b(folder, protocol=None):
    protocol = protocol or OUT / 'protocol.json'
    panel = {w['world_id']: w for w in json.loads(protocol.read_bytes())['worlds']}
    groups = defaultdict(Counter)
    prefix_counts = defaultdict(Counter)
    detail = {}
    with ZipFile(folder / 'snapshot.zip') as z:
        assert z.testzip() is None
        status, selection = (json.loads(z.read(s + '.json')) for s in ('status', 'selection'))
        assert selection['protocol_sha256'] == hashlib.sha256(protocol.read_bytes()).hexdigest()
        off, on, patches = (read_rows(z, name) for name in ('off', 'on', 'patch'))
        assert [len(off), len(on), len(patches)] == [status[k] for k in ('off', 'on', 'patch')]
        for name, rows in (('off', off), ('on', on)):
            for key, row in rows.items():
                wid, role = key.split('/')
                regrade(panel[wid]['cases'][role]['answer_spec'], row)
                groups[name, panel[wid]['frame'], role][row['outcome']] += 1
                if row['close_origin'] == 'budget_forced':
                    groups['forced_answer', panel[wid]['frame'], role][row['secondary_outcome']] += 1
        for key, row in patches.items():
            wid, role, condition = key.split('/')
            spec = panel[wid]['cases'][role]['answer_spec']
            donor = panel[row['donor_id']]['cases']['control']['answer_spec']['gold']
            expected_group = 'tsp' if off[wid + '/trap']['outcome'] == 'lure' else 'correct'
            assert row['group'] == expected_group and off[wid + '/control']['outcome'] == 'correct'
            value = regrade(spec, row)
            edit = row['edit']
            payload = z.read('states/' + edit['state_file'])
            assert hashlib.sha256(payload).hexdigest() == edit['state_sha256']
            with np.load(io.BytesIO(payload), allow_pickle=False) as s:
                assert np.array_equal(round_bf16(bf32(s['before']) + s['requested']), s['after'])
            if condition == 'zero':
                assert edit['actual_norm'] == 0 and row['final_ids'] == off[wid + '/' + role]['final_ids']
            elif condition in ('other_control', 'random'):
                assert row['donor_id'] != wid and donor not in (spec['gold'], spec['lure'])
            metric = ('recipient_gold' if value == spec['gold'] else 'recipient_lure' if value == spec['lure']
                      else 'donor_gold' if value is not None and value == donor else 'other')
            groups['patch', row['group'], role, condition][metric] += 1
            detail[key] = {'outcome': metric, 'answer': value, 'donor_gold': donor}
            if ('fixed FINAL' in selection['probe'] and condition in ('other_control', 'random')
                    and donor[0] not in (spec['gold'][0], spec['lure'][0])):
                first = prefix_counts[role, condition]
                donor_row = off[row['donor_id'] + '/control']
                assert donor_row['outcome'] == 'correct' and donor_row['final_ids']
                first['eligible'] += 1
                first['first_token_matches_donor'] += row['final_ids'][:1] == donor_row['final_ids'][:1]
                first['full_donor_match'] += value == donor
    tsp = [wid for wid in panel if off.get(wid + '/control', {}).get('outcome') == 'correct'
           and off.get(wid + '/trap', {}).get('outcome') == 'lure']
    if 'tsp' in selection:
        assert set(tsp) == set(selection['tsp'])
    paired = defaultdict(Counter)
    for wid in tsp:
        for condition in ('zero', 'same_control', 'other_control', 'random'):
            trap = detail.get(f'{wid}/trap/{condition}')
            cf = detail.get(f'{wid}/counterfactual/{condition}')
            if trap is None or cf is None:
                continue
            paired[condition][f'{trap["outcome"]}/{cf["outcome"]}'] += 1
            if trap['answer'] and trap['answer'] == cf['answer']:
                paired[condition]['same_numeric_answer'] += 1
    counts = {'status': status, 'tsp': len(tsp), 'tsp_by_frame': dict(Counter(panel[w]['frame'] for w in tsp)),
              'selection': selection, 'groups': {'/'.join(k): dict(v) for k, v in groups.items()},
              'paired_tsp_and_correct_cf': {k: dict(v) for k, v in paired.items()},
              'first_token_analysis_scope': ('fixed before holdout inference' if 'donor_constraint' in selection else
                                             'exploratory, defined after observing the main sample'),
              'distinct_donor_first_token': {'/'.join(k): dict(v) for k, v in prefix_counts.items()}}
    (folder / 'audit.json').write_text(json.dumps({**counts, 'rows': detail}, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(counts, indent=2))


def local_on():
    folder = OUT / 'local_2b_on'
    native = OUT / 'local_2b' / 'snapshot.zip'
    panel = {w['world_id']: w for w in json.loads((OUT / 'protocol.json').read_bytes())['worlds']}
    with ZipFile(native) as z:
        assert z.testzip() is None
        off, on = (read_rows(z, role) for role in ('off', 'on'))
    counts = defaultdict(Counter)
    by_world = defaultdict(set)
    with ZipFile(folder / 'snapshot.zip') as z:
        assert z.testzip() is None
        status, selection = (json.loads(z.read(f'{name}.json')) for name in ('status', 'selection'))
        assert selection['native_sha256'] == hashlib.sha256(native.read_bytes()).hexdigest()
        assert selection['protocol_sha256'] == hashlib.sha256((OUT / 'protocol.json').read_bytes()).hexdigest()
        patches = read_rows(z, 'patch')
        assert len(patches) == status['patch']
        for row in patches.values():
            wid = row['world_id']
            assert row['layer'] == 20 and wid in selection['donors']
            origin = on[wid + '/trap']['close_origin']
            assert on[wid + '/trap']['outcome'] == 'correct' or on[wid + '/trap'].get('secondary_outcome') == 'correct'
            value = regrade(panel[wid]['cases']['trap']['answer_spec'], row)
            edit = row['edit']
            raw = z.read('states/' + edit['state_file'])
            assert hashlib.sha256(raw).hexdigest() == edit['state_sha256']
            with np.load(io.BytesIO(raw), allow_pickle=False) as s:
                assert np.array_equal(round_bf16(bf32(s['before']) + s['requested']), s['after'])
            condition = row['condition']
            if condition == 'zero':
                assert edit['actual_norm'] == 0 and row['final_ids'] == off[wid + '/trap']['final_ids']
            counts[origin, condition]['attempts'] += 1
            counts[origin, condition]['correct'] += value == panel[wid]['cases']['trap']['answer_spec']['gold']
            if row['same_anchor_token']:
                by_world[origin].add(wid)
    result = {'status': status, 'selection': selection, 'groups': {'/'.join(k): dict(v) for k, v in counts.items()},
              'same_anchor_token_ids': {k: sorted(v) for k, v in by_world.items()}}
    (folder / 'audit.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2))


def order_followup():
    from ct_or_donor_order_20261127 import reorder

    folder = OUT / 'local_2b_order'
    protocol = OUT / 'protocol.json'
    native = OUT / 'local_2b' / 'snapshot.zip'
    worlds = {w['world_id']: w for w in json.loads(protocol.read_bytes())['worlds']}
    with ZipFile(native) as z:
        assert z.testzip() is None
        off = read_rows(z, 'off')
    outcomes = defaultdict(Counter)
    unchanged = defaultdict(Counter)
    with ZipFile(folder / 'snapshot.zip') as z:
        assert z.testzip() is None
        status, summary, rendered = (json.loads(z.read(name + '.json'))
                                     for name in ('status', 'summary', 'reordered_questions'))
        assert summary['source_protocol_sha256'] == hashlib.sha256(protocol.read_bytes()).hexdigest()
        assert summary['source_snapshot_sha256'] == hashlib.sha256(native.read_bytes()).hexdigest()
        rows = read_rows(z, 'order')
        assert len(rows) == status['reordered']
        render_panel = {world['world_id']: world for world in rendered}
        for key, row in rows.items():
            wid, role = key.rsplit('/', 1)
            w = worlds[wid]
            q = w['cases'][role]
            new = render_panel[wid]['cases'][role]
            assert q['answer_spec'] == new['answer_spec'] and new['question'] == reorder(q['question'], w['frame'])
            value = regrade(q['answer_spec'], row)
            previous = regrade(q['answer_spec'], off[key])
            group = f'{w["frame"]}/{role}'
            outcomes[group][off[key]['outcome'] + '/' + row['outcome']] += 1
            unchanged[group]['same_numeric_answer' if value is not None and value == previous else 'other'] += 1
    assert dict(outcomes) == summary['pairwise_outcomes']
    result = {'status': status, **summary, 'unchanged_answer': {k: dict(v) for k, v in unchanged.items()}}
    (folder / 'audit.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2))


def main(nf4=False):
    work = ROOT / '_workspace/ct_or_donor_transfer_20261127'
    folder = OUT / '27b_nf4' if nf4 else OUT
    plan_path = OUT / 'protocol.json'
    plan = json.loads(plan_path.read_bytes())
    old = json.loads((work / ('legacy_nf4.json' if nf4 else 'legacy.json')).read_bytes())
    fresh = {w['world_id']: w for w in plan['worlds']}
    legacy = {w['world_id']: w for w in old['worlds']}
    old_hash = hashlib.sha256((ROOT / 'results/ct_or_multimode_20261122/27b/snapshot.zip').read_bytes()).hexdigest()
    assert old['source_sha256'] == old_hash
    buckets = defaultdict(Counter)
    first_token = defaultdict(Counter)
    detail = {}
    with ZipFile(folder / 'snapshot.zip') as z:
        assert z.testzip() is None
        status = json.loads(z.read('status.json'))
        selection = json.loads(z.read('selection.json'))
        assert selection['protocol_sha256'] == hashlib.sha256(plan_path.read_bytes()).hexdigest()
        assert selection['legacy_source'] == old_hash
        off, on, patches = (read_rows(z, name) for name in ('off', 'on', 'patch'))
        assert [len(off), len(on), len(patches)] == [status[k] for k in ('off', 'on', 'patch')]
        for name, rows in (('off', off), ('on', on)):
            for key, row in rows.items():
                wid, role = key.rsplit('/', 1)
                w = fresh[wid]
                regrade(w['cases'][role]['answer_spec'], row)
                buckets[name, w['frame'], role][row['outcome']] += 1
                if row['close_origin'] == 'budget_forced':
                    assert row['reasoning_generated_tokens'] == plan['on_cap']
                    buckets['forced_answer', w['frame'], role][row['secondary_outcome']] += 1
        for key, row in patches.items():
            cohort, wid, role, condition = key.split('/')
            panel = fresh if cohort == 'fresh' else legacy
            spec = panel[wid]['cases'][role]['answer_spec']
            value = regrade(spec, row)
            assert row['layer'] == plan['layer'] and row['edit']['receiver_anchor_id'] == row['recipient_header'][-1]
            edit = row['edit']
            packet = z.read('states/' + edit['state_file'])
            assert hashlib.sha256(packet).hexdigest() == edit['state_sha256']
            with np.load(io.BytesIO(packet), allow_pickle=False) as state:
                assert np.array_equal(round_bf16(bf32(state['before']) + state['requested']), state['after'])
            if condition == 'zero':
                source = off if cohort == 'fresh' else old['off']
                assert row['final_ids'] == source[wid + '/' + role]['final_ids'] and edit['actual_norm'] == 0
            else:
                assert row['recipient_header'][-1] == row['donor_header'][-1]
            donor = row['donor_gold']
            if condition in ('other_on', 'other_control', 'random_other_on'):
                donor_spec = panel[row['donor_id']]['cases']['trap']['answer_spec']
                assert donor == donor_spec['gold'] and donor not in (spec['gold'], spec['lure'])
                assert row['donor_id'] != wid
                if donor[0] not in (spec['gold'][0], spec['lure'][0]):
                    by_source = (off if cohort == 'fresh' else old['off']) if condition == 'other_control' else (
                        on if cohort == 'fresh' else old['on'])
                    donor_role = 'control' if condition == 'other_control' else 'trap'
                    donor_row = by_source[row['donor_id'] + '/' + donor_role]
                    old_pos, new_pos = len(row['donor_header']), len(row['recipient_header'])
                    match = row['final_ids'][new_pos:new_pos + 1] == donor_row['final_ids'][old_pos:old_pos + 1]
                    first = first_token[cohort, row['origin'], role, condition]
                    first['eligible'] += 1
                    first['first_token_matches_donor'] += match
                    first['full_donor_match'] += value == donor
            if value == spec['gold']:
                metric = 'recipient_gold'
            elif value == spec['lure']:
                metric = 'recipient_lure'
            elif value is not None and value == donor:
                metric = 'donor_gold'
            else:
                metric = 'other'
            buckets[cohort, row['origin'], role, condition][metric] += 1
            detail[key] = {'metric': metric, 'output': value, 'donor_gold': donor, 'donor_id': row['donor_id'],
                           'donor_origin': row['donor_origin'], 'context': row['context'], 'frame': row['frame']}
    tsp = sorted(wid for wid in fresh if off.get(wid + '/control', {}).get('outcome') == 'correct'
                and off.get(wid + '/trap', {}).get('outcome') == 'lure')
    if 'fresh_tsp' in selection:
        assert sorted(selection['fresh_tsp']) == tsp
    primary = sorted({key.split('/')[1] for key, row in detail.items()
                      if key.startswith('fresh/') and key.endswith('/trap/other_on') and row['donor_origin'] == 'natural'
                      and on[key.split('/')[1] + '/trap']['close_origin'] == 'natural'})
    paired = Counter((detail[f'fresh/{wid}/trap/other_on']['metric'], detail[f'fresh/{wid}/trap/random_other_on']['metric'])
                     for wid in primary)
    pair_cf = defaultdict(Counter)
    for key, row in detail.items():
        cohort, wid, role, condition = key.split('/')
        counterpart = detail.get(f'{cohort}/{wid}/counterfactual/{condition}')
        if role == 'trap' and counterpart is not None:
            origin = on[wid + '/trap']['close_origin']
            pair_cf[origin, condition][row['metric'] + '/' + counterpart['metric']] += 1
            if row['output'] and row['output'] == counterpart['output']:
                pair_cf[origin, condition]['same_numeric_answer'] += 1
    result = {'status': status, 'tsp': len(tsp), 'tsp_by_context': dict(Counter(fresh[wid]['context'] for wid in tsp)),
              'tsp_by_frame': dict(Counter(fresh[wid]['frame'] for wid in tsp)), 'selection': selection,
              'groups': {'/'.join(k): dict(v) for k, v in buckets.items()}, 'primary_ids': primary,
              'paired_tsp_and_correct_cf': {'/'.join(k): dict(v) for k, v in pair_cf.items()},
              'distinct_donor_first_token': {'/'.join(k): dict(v) for k, v in first_token.items()},
              'primary_pairs_other_on_vs_random': {'/'.join(k): v for k, v in paired.items()}, 'patch_answers': detail}
    (folder / 'audit.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in result.items() if k != 'patch_answers'}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--local-2b', action='store_true')
    parser.add_argument('--local-prefill', action='store_true')
    parser.add_argument('--local-on', action='store_true')
    parser.add_argument('--first-token-holdout', action='store_true')
    parser.add_argument('--order', action='store_true')
    parser.add_argument('--nf4', action='store_true')
    args = parser.parse_args()
    if args.local_2b or args.local_prefill:
        local_2b(OUT / ('local_2b_prefill' if args.local_prefill else 'local_2b'))
    elif args.local_on:
        local_on()
    elif args.first_token_holdout:
        local_2b(OUT / 'local_2b_first_token_holdout', OUT / 'first_token_holdout_protocol.json')
    elif args.order:
        order_followup()
    else:
        main(args.nf4)
