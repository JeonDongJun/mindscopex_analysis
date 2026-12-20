"""Secondary ON-to-OFF transfer at the functional first-answer boundary."""
import argparse
from collections import Counter
import hashlib
from pathlib import Path
import re
import time

from ct_or_multimode_20261122 import Journal, Model, archive, digest, dump, read, reproducible_seed, stratified


SITE = 'first_answer_token'


def answer_prefix(model, row):
    if not row['complete'] or not row['final_only']:
        raise ValueError('Final answer boundary is not uniquely identified')
    explicit = row['grade']['final_extraction'] == 'explicit_FINAL'
    pattern = r'\s*FINAL:\s*' if explicit else r'\s*'
    headers = [row['final_ids'][:i] for i in range(len(row['final_ids']) - 1)
               if re.fullmatch(pattern, model.decode(row['final_ids'][:i]), flags=re.IGNORECASE)]
    if not headers:
        raise ValueError('Tokenizer has no boundary between header and answer')
    return headers[-1] or None


def capture(model, case, prefix, answer_row):
    try:
        header = answer_prefix(model, answer_row)
    except ValueError:
        return None
    result, states, _ = model.forward_anchor(case, prefix, header, layers=model.layers)
    if result['final_ids'] != answer_row['final_ids'][:len(result['final_ids'])] or set(states) != set(model.layers):
        return None
    return header, states, (header or prefix)[-1]


def patch_first_answer(model, world, off, on, patch, selection, out):
    wid = world['world_id']
    t_case = world['cases']['trap']
    c_case = world['cases']['control']
    native, thinking, control = (off.rows[wid + '/trap'], on.rows[wid + '/trap'], off.rows[wid + '/control'])
    recipient = model.prompt(t_case, 'off')
    donor = model.prompt(t_case, 'on') + thinking['reasoning_generated_ids'] + thinking['injected_ids']
    control_prefix = model.prompt(c_case, 'off')
    r, d, c = (capture(model, case, prefix, row) for case, prefix, row in (
        (t_case, recipient, native), (t_case, donor, thinking), (c_case, control_prefix, control)))
    if r is None or d is None:
        selection['unreproduced_capture'].append([wid, 'recipient' if r is None else 'donor'])
        return
    header, receiver_states, receiver_anchor_id = r
    donor_header, donor_states, donor_anchor_id = d
    for layer in model.layers:
        delta = donor_states[layer] - receiver_states[layer]
        random_generator = model.t.Generator(device='cpu').manual_seed(reproducible_seed(model.plan['random_seed'], wid, SITE, layer))
        random = model.t.randn(delta.shape, generator=random_generator)
        random = random * (delta.norm() / random.norm())
        conditions = [('zero', model.t.zeros_like(delta)), ('on_donor', delta), ('random', random)]
        if c is not None:
            conditions.append(('control_donor', c[1][layer] - receiver_states[layer]))
        for condition, change in conditions:
            key = f'{wid}/{SITE}/{layer}/{condition}'

            def run():
                import numpy as np

                path = out / 'states' / (hashlib.sha256(key.encode()).hexdigest() + '.npz')
                result, _, trace = model.forward_anchor(t_case, recipient, header, layer=layer, direction=change, state_file=path)
                assert trace['anchor_seen'] and trace['receiver_anchor_id'] == receiver_anchor_id
                if condition == 'zero':
                    assert result['final_ids'] == native['final_ids'] and trace['actual_norm'] == 0
                if condition == 'on_donor':
                    with np.load(path, allow_pickle=False) as bits:
                        actual = model.t.from_numpy(bits['after'].copy()).view(model.t.bfloat16).float()
                        trace['exact_donor_state'] = bool(model.t.equal(actual, donor_states[layer]))
                return {'world_id': wid, 'family': world['family'], 'context': world['context'],
                        'site': SITE, 'layer': layer, 'condition': condition, 'close_origin': thinking['close_origin'],
                        'recipient_header': header, 'donor_header': donor_header, 'donor_anchor_id': donor_anchor_id,
                        'same_anchor_token': receiver_anchor_id == donor_anchor_id, 'edit': trace, **result}

            patch.run(key, run)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('model', choices=('2b', '27b', '35b'))
    parser.add_argument('--shared-plan', type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    native = root / args.model
    out = root / (args.model + '_answer')
    (out / 'states').mkdir(parents=True, exist_ok=True)
    for file, sha in read(root / 'source_manifest.json').items():
        assert digest(root / file) == sha
    assert read(native / 'status.json')['stage'] == 'complete'
    plan = read(root / 'panel.json')
    assets = read(root / (args.model + '_preparation.json'))
    off, on = (Journal(native / f'{stage}.jsonl') for stage in ('off', 'on'))
    patch = Journal(out / 'patch.jsonl')
    shared_on = Journal(out / 'shared_on.jsonl')
    shared_ids = read(args.shared_plan)['extra_world_ids'] if args.shared_plan else []
    panel = {world['world_id']: world for world in plan['worlds']}
    assert len(set(shared_ids)) == len(shared_ids)
    for wid in shared_ids:
        assert wid in panel and wid + '/trap' not in on.rows
        assert off.rows[wid + '/control']['outcome'] == 'correct' and off.rows[wid + '/trap']['outcome'] == 'lure'
    candidates = {'natural': [], 'budget_forced': []}
    for world in plan['worlds']:
        wid = world['world_id']
        row = on.rows.get(wid + '/trap')
        if row is None or not row['final_only'] or not row['complete']:
            continue
        origin = row['close_origin']
        if origin == 'natural' and row['outcome'] != 'correct':
            continue
        if origin == 'budget_forced' and row['secondary_outcome'] == 'correct':
            assert row['reasoning_generated_tokens'] == plan['on_cap'] and row['injected_ids']
        elif origin != 'natural':
            continue
        assert off.rows[wid + '/control']['outcome'] == 'correct' and off.rows[wid + '/trap']['outcome'] == 'lure'
        candidates[origin].append(world)
    donors = {origin: list(stratified(worlds))[:4] for origin, worlds in candidates.items()}
    selection = {'candidates': {origin: [w['world_id'] for w in rows] for origin, rows in candidates.items()},
                 'patch_panel': {origin: [w['world_id'] for w in rows] for origin, rows in donors.items()},
                 'unreproduced_capture': []}
    failures = None

    def progress(stage):
        dump(out / 'status.json', {'stage': stage, 'off': len(off.rows), 'on': len(on.rows), 'shared_on': len(shared_on.rows),
                                   'patch': len(patch.rows), 'unix': time.time()})
        counts = Counter(f'{r["close_origin"]}/{r["layer"]}/{r["condition"]}/{r["outcome"]}' for r in patch.rows.values())
        summary = {'protocol': SITE, 'selection': selection, 'native_archive_sha256': digest(native / 'snapshot.zip'),
                   'outcomes': dict(counts), 'failure': failures, 'shared_on_planned_ids': shared_ids}
        dump(out / 'summary.json', summary)
        archive(out)

    progress('loading_model')
    try:
        if any(donors.values()) or shared_ids:
            runner = Model(plan, assets, out)
            for rows in donors.values():
                for world in rows:
                    patch_first_answer(runner, world, off, on, patch, selection, out)
                    progress('patch')
            for wid in shared_ids:
                world = panel[wid]
                shared_on.run(wid + '/trap', lambda: {**runner.answer(world['cases']['trap'], 'on'),
                              'world_id': wid, 'family': world['family']})
                progress('shared_on')
    except BaseException as error:
        failures = {'type': type(error).__name__, 'message': str(error)}
        progress('error')
        raise
    progress('complete')


if __name__ == '__main__':
    main()
