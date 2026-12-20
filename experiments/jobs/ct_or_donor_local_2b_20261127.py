"""Local BF16 check of answer transfer on the new source-attribution panel."""
import argparse
from collections import Counter
import hashlib
from pathlib import Path

from ct_or_multimode_20261122 import Journal, Model, archive, digest, dump, read, reproducible_seed
from ct_or_multimode_answer_patching_20261122 import capture
from ct_or_donor_transfer_20261127 import choose


REVISION = '15852e8c16360a2fea060d615a32b45270f8a8fc'


def prepare(cache, out):
    from huggingface_hub import HfApi, snapshot_download

    repo = 'Qwen/Qwen3.5-2B'
    receipt = out / 'preparation.json'
    if receipt.exists():
        prepared = read(receipt)
        assert prepared['revision'] == REVISION and prepared['model'] == repo
        return prepared
    info = HfApi().model_info(repo, revision=REVISION, files_metadata=True)
    assert info.sha == REVISION
    weights = [{'file': x.rfilename, 'bytes': x.size, 'sha256': x.lfs.sha256}
               for x in info.siblings if x.rfilename.endswith('.safetensors') and x.lfs]
    assert weights
    snapshot = Path(snapshot_download(repo, revision=REVISION, cache_dir=cache,
                                    allow_patterns=['*.json', '*.jinja', '*.safetensors', '*.txt', '*.model']))
    prepared = {'model': repo, 'revision': REVISION, 'snapshot_path': str(snapshot), 'stage': 'prepared', 'weights': weights}
    dump(receipt, prepared)
    return prepared


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--reuse-preparation', type=Path)
    parser.add_argument('--prefill-final', action='store_true')
    parser.add_argument('--distinct-donor-digit', action='store_true')
    args = parser.parse_args()
    out = args.out
    (out / 'states').mkdir(parents=True, exist_ok=True)
    plan = read(args.protocol)
    plan['layer_fractions'] = [20 / 23]
    off, on, patch = (Journal(out / f'{role}.jsonl') for role in ('off', 'on', 'patch'))
    summary = {'protocol_sha256': digest(args.protocol), 'layer': 20, 'probe': 'local 2B BF16, functional first answer boundary',
               'selection': 'up to 24 TSP plus 24 baseline-correct controls, SHA round robin by context/frame; up to 6 TSP ON'}
    if args.prefill_final:
        summary.update(probe='local 2B BF16, fixed FINAL: suffix in the prefill',
                       selection='up to 24 TSP plus 24 baseline-correct controls under fixed suffix; SHA round robin by context/frame')
    if args.distinct_donor_digit:
        summary['donor_constraint'] = 'Different first digit from both recipient candidate answers'

    def report(stage):
        status = {'stage': stage, 'off': len(off.rows), 'on': len(on.rows), 'patch': len(patch.rows)}
        dump(out / 'status.json', status)
        dump(out / 'selection.json', summary)
        archive(out)
        print(status, flush=True)

    report('preparing')
    try:
        prepared = read(args.reuse_preparation) if args.reuse_preparation else prepare(args.cache, out)
        model = Model(plan, prepared, out)
        assert model.layers == [20]
        final_prefix = model.tok.encode('FINAL: ', add_special_tokens=False) if args.prefill_final else []
        assert not final_prefix or model.decode(final_prefix) == 'FINAL: '

        def prompt(q):
            return model.prompt(q, 'off') + final_prefix

        def baseline_answer(q):
            if not args.prefill_final:
                return model.answer(q, 'off')
            tokens = model.decode_ids(prompt(q), plan['final_cap'], None)
            return {'close_origin': 'off', 'mode': 'off', 'case_id': q['case_id'], **model.result(q, tokens)}

        for i, w in enumerate(plan['worlds'], start=1):
            for role in ('control', 'trap', 'counterfactual'):
                q = w['cases'][role]
                off.run(q['case_id'], lambda: baseline_answer(q))
            if i % 12 == 0:
                report('off')

        def baseline(w, role):
            return off.rows[w['cases'][role]['case_id']]

        correct_control = [w for w in plan['worlds'] if baseline(w, 'control')['outcome'] == 'correct']
        tsp = [w for w in correct_control if baseline(w, 'trap')['outcome'] == 'lure']
        clean = [w for w in correct_control if baseline(w, 'trap')['outcome'] == 'correct']
        targets = [('tsp', w) for w in choose(tsp, 24)] + [('correct', w) for w in choose(clean, 24)]
        summary.update(tsp=[w['world_id'] for w in tsp], challenge_targets=[(key, w['world_id']) for key, w in targets],
                       off_correct=dict(Counter(key.rsplit('/', 1)[1] for key, r in off.rows.items() if r['outcome'] == 'correct')),
                       off_lure=dict(Counter(key.rsplit('/', 1)[1] for key, r in off.rows.items() if r['outcome'] == 'lure')))
        report('off_complete')
        captures = {}

        def captured(w, role):
            q = w['cases'][role]
            key = q['case_id']
            if key not in captures:
                prefix = prompt(q)
                row = baseline(w, role)
                if args.prefill_final and model.decode(row['final_ids'][:1]).strip().isdigit():
                    replay, states, _ = model.forward_anchor(q, prefix, None, layers=model.layers)
                    record = (None, states, prefix[-1]) if replay['final_ids'] == row['final_ids'][:1] and states else None
                else:
                    record = capture(model, q, prefix, row) if not args.prefill_final else None
                captures[key] = (prefix, record) if record else None
            return captures[key]

        for group, w in targets:
            spec = w['cases']['trap']['answer_spec']
            forbidden = (spec['gold'], spec['lure'])
            donors = [d for d in correct_control if d['cases']['control']['answer_spec']['gold'] not in forbidden]
            if args.distinct_donor_digit:
                digits = {label[0] for label in forbidden}
                donors = [d for d in donors if d['cases']['control']['answer_spec']['gold'][0] not in digits]
            donors.sort(key=lambda d: (d['context'] != w['context'], d['frame'] != w['frame'],
                                       hashlib.sha256((w['world_id'] + '/' + d['world_id']).encode()).hexdigest()))
            if not donors:
                continue
            donor = donors[0]
            same = captured(w, 'control')
            other = captured(donor, 'control')
            for role in ('trap', 'counterfactual'):
                if role == 'counterfactual' and baseline(w, role)['outcome'] != 'correct':
                    continue
                recipient = captured(w, role)
                if recipient is None or same is None or other is None:
                    continue
                prefix, (header, states, token) = recipient
                if same[1][-1] != token or other[1][-1] != token:
                    continue
                ref = states[20]
                same_delta = same[1][1][20] - ref
                other_delta = other[1][1][20] - ref
                gen = model.t.Generator(device='cpu').manual_seed(reproducible_seed(plan['random_seed'], w['world_id'], role))
                noise = model.t.randn(ref.shape, generator=gen)
                for cond, d in [('zero', model.t.zeros_like(ref)), ('same_control', same_delta),
                                ('other_control', other_delta), ('random', noise * (other_delta.norm() / noise.norm()))]:
                    key = f'{w["world_id"]}/{role}/{cond}'

                    def run():
                        p = out / 'states' / (hashlib.sha256(key.encode()).hexdigest() + '.npz')
                        result, _, trace = model.forward_anchor(w['cases'][role], prefix, header, layer=20, direction=d, state_file=p)
                        assert trace['anchor_seen'] and trace['receiver_anchor_id'] == token
                        if cond == 'zero':
                            assert result['final_ids'] == baseline(w, role)['final_ids'] and trace['actual_norm'] == 0
                        return {'group': group, 'role': role, 'condition': cond, 'world_id': w['world_id'],
                                'donor_id': donor['world_id'] if cond in ('other_control', 'random') else w['world_id'],
                                'edit': trace, **result}

                    patch.run(key, run)
            report('patch')
        if not args.prefill_final:
            for w in choose(tsp, 6):
                q = w['cases']['trap']
                on.run(q['case_id'], lambda: model.answer(q, 'on'))
                report('on')
        report('complete')
    except Exception as error:
        dump(out / 'failure.json', {'type': type(error).__name__, 'message': str(error)})
        report('error')
        raise


if __name__ == '__main__':
    main()
