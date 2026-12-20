"""Test fixed-layer answer-state transfer with different-answer donor controls."""
import argparse
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import itertools
from pathlib import Path
import time

from ct_or_multimode_20261122 import Journal, Model, archive, digest, dump, read, reproducible_seed


@dataclass
class Anchor:
    prefix: list
    header: list
    hidden: object
    row: dict


def capture(model, question, row):
    header = row['header']
    if not header or not row['complete'] or not row['final_only']:
        return None
    prefix = model.prompt(question, row['mode'])
    if row['mode'] == 'on':
        prefix += row['reasoning_generated_ids'] + row['injected_ids']
    replay, states, _ = model.forward_anchor(question, prefix, header, layers=model.layers)
    if len(states) != 1 or replay['final_ids'] != row['final_ids'][:len(replay['final_ids'])]:
        return None
    return Anchor(prefix, header, states[model.layers[0]], row)


def choose(worlds, limit):
    groups = defaultdict(list)
    for w in sorted(worlds, key=lambda w: hashlib.sha256(w['world_id'].encode()).hexdigest()):
        groups[w['context'], w.get('frame', '')].append(w)
    columns = [group for _, group in sorted(groups.items())]
    return list(itertools.islice((w for batch in itertools.zip_longest(*columns) for w in batch if w), limit))


def get_donor(recipient, donor_pool, source_anchors, origin):
    wid = recipient['world_id']
    spec = recipient['cases']['trap']['answer_spec']
    incompatible = {spec['gold'], spec['lure']}
    header = source_anchors[wid].header
    usable = [d for d in donor_pool if d['world_id'] != wid and
              d['cases']['trap']['answer_spec']['gold'] not in incompatible and
              source_anchors[d['world_id']].header[-1] == header[-1]]
    if not usable:
        return None
    return min(usable, key=lambda d: (
        source_anchors[d['world_id']].row['close_origin'] != origin,
        d['frame'] != recipient['frame'], d['context'] != recipient['context'],
        hashlib.sha256((wid + '/' + d['world_id']).encode()).hexdigest()))


def run_patch(model, cohort, worlds, off, on, patch, out, progress, arithmetic):
    import numpy as np

    layer = model.layers[0]
    anchors, sources, pool = {}, {}, []
    for w in worlds:
        wid = w['world_id']
        row = on.get(wid + '/trap')
        if not row or not (row['outcome'] == 'correct' or row.get('secondary_outcome') == 'correct'):
            continue
        t_case = w['cases']['trap']
        off_key = wid + '/trap'
        sources[wid] = capture(model, t_case, row)
        anchors[off_key] = capture(model, t_case, off[off_key])
        if sources[wid] and anchors[off_key] and sources[wid].header[-1] == anchors[off_key].header[-1]:
            pool.append(w)

    def off_anchor(w, role):
        key = w['world_id'] + '/' + role
        if key not in anchors:
            row = arithmetic.rows.get(key) if role == 'arithmetic' else off.get(key)
            anchors[key] = capture(model, w['cases'][role], row) if row and row['outcome'] == 'correct' else None
        return anchors[key]

    for w in pool:
        wid = w['world_id']
        source = sources[wid]
        origin = source.row['close_origin']
        donor = get_donor(w, pool, sources, origin)
        if donor and cohort == 'fresh' and origin == 'natural':
            # Freeze the principal contrast on natural ON sources on both ends.
            natural = [d for d in pool if sources[d['world_id']].row['close_origin'] == 'natural']
            donor = get_donor(w, natural, sources, origin)
        did = donor['world_id'] if donor else None
        same_c = off_anchor(w, 'control')
        other_c = off_anchor(donor, 'control') if donor else None
        if 'arithmetic' in w['cases']:
            a_case = w['cases']['arithmetic']
            arithmetic.run(wid + '/arithmetic', lambda: model.answer(a_case, 'off'))
        other_rule = off_anchor(w, 'arithmetic') if 'arithmetic' in w['cases'] else None
        # The exact donor's state is used for all recipient roles in this world.
        edits = [('same_on', source, w), ('same_control', same_c, w),
                 ('other_on', sources.get(did), donor), ('other_control', other_c, donor),
                 ('same_answer_arithmetic', other_rule, w)]
        for role in ('trap', 'control', 'counterfactual'):
            if role not in w['cases']:
                continue
            receive = off_anchor(w, role)
            if receive is None:
                continue
            target = w['cases'][role]
            variants = [('zero', model.t.zeros_like(receive.hidden), None, None)]
            for name, donor_anchor, donor_world in edits:
                if donor_anchor is None or donor_anchor.header[-1] != receive.header[-1]:
                    continue
                delta = donor_anchor.hidden - receive.hidden
                variants.append((name, delta, donor_anchor, donor_world))
                if name in ('same_on', 'other_on'):
                    gen = model.t.Generator(device='cpu').manual_seed(reproducible_seed(model.plan['random_seed'], cohort, wid, role, name))
                    noise = model.t.randn(delta.shape, generator=gen)
                    variants.append(('random_' + name, noise * (delta.norm() / noise.norm()), donor_anchor, donor_world))
            for condition, delta, donor_anchor, donor_world in variants:
                key = f'{cohort}/{wid}/{role}/{condition}'

                def run():
                    npz = out / 'states' / (hashlib.sha256(key.encode()).hexdigest() + '.npz')
                    result, _, trace = model.forward_anchor(target, receive.prefix, receive.header, layer=layer,
                                                            direction=delta, state_file=npz)
                    assert trace['anchor_seen'] and trace['receiver_anchor_id'] == receive.header[-1]
                    if condition == 'zero':
                        assert result['final_ids'] == receive.row['final_ids'] and trace['actual_norm'] == 0
                    if donor_anchor and not condition.startswith('random_'):
                        with np.load(npz, allow_pickle=False) as bits:
                            after = model.t.from_numpy(bits['after'].copy()).view(model.t.bfloat16).float()
                            assert model.t.equal(after, donor_anchor.hidden)
                    donor_gold = donor_world['cases']['trap']['answer_spec']['gold'] if donor_world else None
                    return {**result, 'cohort': cohort, 'world_id': wid, 'context': w['context'], 'frame': w['frame'],
                            'role': role, 'condition': condition, 'layer': layer, 'edit': trace, 'origin': origin,
                            'donor_id': donor_world['world_id'] if donor_world else None, 'donor_gold': donor_gold,
                            'donor_origin': donor_anchor.row['close_origin'] if donor_anchor else None,
                            'recipient_header': receive.header, 'donor_header': donor_anchor.header if donor_anchor else None}

                patch.run(key, run)
        progress('patch_' + cohort)
    return [w['world_id'] for w in pool]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    a = p.parse_args()
    root = a.root
    out = root / 'run'
    (out / 'states').mkdir(parents=True, exist_ok=True)
    for name, sha in read(root / 'manifest.json').items():
        assert digest(root / name) == sha
    plan = read(root / 'protocol.json')
    old = read(root / 'legacy.json')
    assets = read(root / '27b_preparation.json')
    off, on, arithmetic, patch = (Journal(out / f'{name}.jsonl') for name in ('off', 'on', 'arithmetic', 'patch'))
    summary = {'protocol_sha256': digest(root / 'protocol.json'), 'legacy_source': old['source_sha256']}

    def progress(stage):
        dump(out / 'status.json', {'stage': stage, 'off': len(off.rows), 'on': len(on.rows),
                                   'patch': len(patch.rows), 'unix': time.time()})
        dump(out / 'selection.json', summary)
        archive(out)

    progress('loading')
    try:
        model_type = Model
        if assets.get('weights_format') == 'nf4':
            from ct_or_donor_nf4_20261127 import NF4Model
            model_type = NF4Model
            plan['max_on_worlds'] = 12
            summary['pilot'] = 'NF4 weights, fixed BF16 residual, no archived trajectory reuse'
        model = model_type(plan, assets, out)
        assert model.layers == [plan['layer']]
        model.plan = {**plan, 'system': old['system']}
        summary['legacy_eligible'] = run_patch(model, 'legacy', old['worlds'], old['off'], old['on'], patch, out, progress, arithmetic)
        model.plan = plan
        for i, w in enumerate(plan['worlds'], start=1):
            for role in ('control', 'trap', 'counterfactual'):
                q = w['cases'][role]
                off.run(q['case_id'], lambda: model.answer(q, 'off'))
            if i % 12 == 0:
                progress('off')
        tsp = [w for w in plan['worlds'] if off.rows[w['world_id'] + '/control']['outcome'] == 'correct'
               and off.rows[w['world_id'] + '/trap']['outcome'] == 'lure']
        selected = choose(tsp, plan['max_on_worlds'])
        summary['fresh_tsp'] = [w['world_id'] for w in tsp]
        summary['fresh_on_panel'] = [w['world_id'] for w in selected]
        progress('off_complete')
        for w in selected:
            q = w['cases']['trap']
            on.run(q['case_id'], lambda: model.answer(q, 'on'))
            progress('on')
        summary['fresh_eligible'] = run_patch(model, 'fresh', selected, off.rows, on.rows, patch, out, progress, arithmetic)
        progress('complete')
    except Exception as error:
        dump(out / 'failure.json', {'type': type(error).__name__, 'message': str(error)})
        progress('error')
        raise


if __name__ == '__main__':
    main()
