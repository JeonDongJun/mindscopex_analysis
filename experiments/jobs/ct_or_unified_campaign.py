"""Resumable Qwen screening and matched per-input residual/SAE patches."""
from collections import Counter, defaultdict
import argparse
from pathlib import Path
import time

from ct_or_multimode_20261122 import Journal, Model, digest, dump, read, reproducible_seed, stratified
from ct_or_multimode_answer_patching_20261122 import capture
from sae_math import stable_positive_topk

ROOT = Path(__file__).resolve().parent


def check_run(output, model, manifest_sha256):
    """Bind all resumable journals to one model and the exact code and plan."""
    path = output / 'run_identity.json'
    expected = {'model': model, 'manifest_sha256': manifest_sha256}
    if path.exists():
        if read(path) != expected:
            raise ValueError('Different model or bundle in --out. Use a new directory.')
        return
    if any((output / name).exists() for name in (
        'off.jsonl', 'on.jsonl', 'patch.jsonl', 'selection.jsonl',
        'preparation.json', 'status.json', 'runtime.json',
    )):
        raise ValueError('Cannot verify existing results. Use a new --out directory.')
    dump(path, expected)


def prepare_model(config, output, key):
    from huggingface_hub import HfApi, snapshot_download

    receipt = output / 'preparation.json'
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('CT-OR native inference requires a CUDA GPU and CUDA-enabled PyTorch.')
    repo, revision = config['repo'], config['revision']
    if receipt.exists():
        cached = read(receipt)
        if (cached['model'], cached['revision'], cached['model_key']) != (repo, revision, key):
            raise ValueError('Cached model does not match the requested revision.')
        root = Path(cached['snapshot_path'])
        if cached['weights'] and all((root / w['file']).is_file() and
                                     (root / w['file']).stat().st_size == w['bytes']
                                     for w in cached['weights']):
            return cached
    info = HfApi().model_info(repo, revision=revision, files_metadata=True)
    assert info.sha == revision
    weights = [{'file': s.rfilename, 'bytes': s.size, 'sha256': s.lfs.sha256}
               for s in info.siblings if s.rfilename.endswith('.safetensors') and s.lfs]
    assert weights
    available = torch.cuda.get_device_properties(0).total_memory
    assert sum(w['bytes'] for w in weights) + (3 << 30) <= available, 'Insufficient GPU memory for native BF16'
    snapshot = snapshot_download(repo, revision=revision,
        allow_patterns=['*.json', '*.jinja', '*.model', '*.txt', '*.safetensors'])
    asset = {'model': repo, 'model_key': key, 'revision': revision, 'stage': 'prepared',
             'weights': weights, 'snapshot_path': snapshot}
    dump(receipt, asset)
    return asset


class SAE:
    def __init__(self, torch, cfg):
        from huggingface_hub import hf_hub_download

        self.torch = torch
        self.k = cfg['top_k']
        path = Path(hf_hub_download(cfg['repo_id'], cfg['filename'], revision=cfg['revision']))
        assert digest(path) == cfg['sha256'], 'SAE did not match the frozen blob'
        weights = torch.load(path, map_location='cpu', weights_only=True)
        weights = weights.get('state_dict', weights)
        self.enc, self.bias, self.dec = (weights[k].float() for k in ('W_enc', 'b_enc', 'W_dec'))
        assert self.enc.shape == (cfg['d_sae'], cfg['d_model'])
        assert self.dec.shape == (cfg['d_model'], cfg['d_sae'])

    def encode(self, state):
        vals, ids = stable_positive_topk((state[None] @ self.enc.T + self.bias).relu(), self.k)
        vector = self.torch.zeros_like(self.bias)
        keep = ids[0] >= 0
        vector[ids[0][keep]] = vals[0][keep]
        return vector

    def delta(self, receiver, donor):
        coeff = self.encode(donor) - self.encode(receiver)
        ids = coeff.nonzero().flatten()
        vector = self.dec[:, ids] @ coeff[ids]
        after = (receiver + vector).to(self.torch.bfloat16).float()
        actual = (self.encode(after) - self.encode(receiver))[ids]
        target = coeff[ids]
        delivery = float(actual.dot(target) / target.square().sum()) if len(ids) else None
        return vector, {'n_features': len(ids), 'feature_ids': ids.tolist(), 'target_coefficient_delivery': delivery}


def patch_unit(model, item, mode, off, on, patch, skipped, sae):
    unit, cases = item['unit'], item['cases']
    tr = off.rows[unit + '/trap']
    ori = off.rows[unit + '/control'] if mode == 'control_off' else on.rows[unit + '/trap']
    layer = model.layers[0]
    methods = ('residual', 'sae') if sae is not None else ('residual',)
    expect = [f'{unit}/{mode}/{method}/trap/{arm}' for method in methods for arm in ('target', 'random', 'zero')]
    if all(k in patch.rows for k in expect) and unit+'/'+mode in skipped.rows:
        return
    if skipped.rows.get(unit+'/'+mode, {}).get('status') == 'no_anchor':
        return

    trap_prefix = model.prompt(cases['trap'], 'off')
    donor_case = cases['control'] if mode == 'control_off' else cases['trap']
    donor_prefix = model.prompt(donor_case, 'off' if mode == 'control_off' else 'on')
    if mode == 'trap_on':
        donor_prefix += ori['reasoning_generated_ids'] + ori['injected_ids']
    receiver = capture(model, cases['trap'], trap_prefix, tr)
    donor = capture(model, donor_case, donor_prefix, ori)
    if receiver is None or donor is None:
        skipped.run(unit+'/'+mode, lambda: {'unit': unit, 'donor': mode, 'status': 'no_anchor',
                                            'receiver_anchor': receiver is not None, 'donor_anchor': donor is not None})
        return
    base, source = receiver[1][layer], donor[1][layer]
    directions = {'residual': (source - base, {})}
    if sae is not None:
        directions['sae'] = sae.delta(base, source)
    targets = {'trap': (cases['trap'], trap_prefix, receiver, tr)}
    cf = off.rows[unit + '/counterfactual']
    if cf['outcome'] == 'correct':
        prefix = model.prompt(cases['counterfactual'], 'off')
        state = capture(model, cases['counterfactual'], prefix, cf)
        if state is not None:
            targets['counterfactual'] = (cases['counterfactual'], prefix, state, cf)
    for method, (delta, detail) in directions.items():
        rng = model.t.Generator(device='cpu').manual_seed(reproducible_seed(1128, unit, mode, method, layer))
        random = model.t.randn(delta.shape, generator=rng)
        random *= delta.norm() / random.norm()
        for role, (case, prefix, state, baseline) in targets.items():
            for arm, change in (('zero', model.t.zeros_like(delta)), ('target', delta), ('random', random)):
                key = f'{unit}/{mode}/{method}/{role}/{arm}'

                def run():
                    value, _, trace = model.forward_anchor(case, prefix, state[0], layer=layer, direction=change)
                    assert trace['anchor_seen'] and trace['receiver_anchor_id'] == state[2]
                    if arm == 'zero':
                        assert value['final_ids'] == baseline['final_ids'] and trace['actual_norm'] == 0
                    return {'unit': unit, 'view': item['view'], 'family': item['family'], 'donor': mode,
                            'method': method, 'layer': layer, 'role': role, 'arm': arm,
                            'same_anchor_token': donor[2] == state[2], 'baseline_outcome': baseline['outcome'],
                            'edit': trace, **detail, **value}

                patch.run(key, run)
    skipped.run(unit+'/'+mode, lambda: {'unit': unit, 'donor': mode, 'status': 'evaluated', 'cf_evaluated': 'counterfactual' in targets})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seconds', type=int, default=13200)
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    for name, expected in read(ROOT / 'manifest.json').items():
        if digest(ROOT / name) != expected:
            raise ValueError(f'Bundle failed integrity check: {name}')
    plan = read(ROOT / 'plan.json')
    if args.model not in plan['models']:
        parser.error(f"Available models: {', '.join(plan['models'])}")
    config = plan['models'][args.model]
    check_run(out, args.model, digest(ROOT / 'manifest.json'))
    plan['layer_fractions'] = [config['layer'] / (config['layers'] - 1)]
    worlds = plan['worlds']
    off, on, patch, selection = (Journal(out / f'{stage}.jsonl') for stage in ('off', 'on', 'patch', 'selection'))
    start = time.monotonic()
    tsp = []
    sae_status = 'pending'

    def status(stage):
        behavior = defaultdict(Counter)
        times = defaultdict(list)
        for row in (*off.rows.values(), *on.rows.values()):
            name = f'{row["role"]}_{row["mode"]}'
            behavior['all/' + name][row['outcome']] += 1
            behavior[row['view'] + '/' + name][row['outcome']] += 1
            times[name].append(row['elapsed_seconds'])
        patch_scores = defaultdict(Counter)
        for row in patch.rows.values():
            key = '/'.join(row[k] for k in ('donor', 'method', 'role', 'arm'))
            patch_scores[key][row['outcome']] += 1
            if row['same_anchor_token']:
                patch_scores[key + '/same_anchor'][row['outcome']] += 1
        tsp_ids = [w['unit'] for w in tsp]
        tsp_on = Counter(on.rows[k+'/trap']['outcome'] for k in tsp_ids if k+'/trap' in on.rows)
        result = {'stage': stage, 'model': args.model, 'dataset_sha256': plan['dataset_sha256'],
                  'off_rows': len(off.rows), 'on_rows': len(on.rows), 'patch_rows': len(patch.rows),
                  'tsp': len(tsp), 'tsp_ids': tsp_ids, 'tsp_on_outcomes': tsp_on, 'behavior': behavior,
                  'patch_outcomes': patch_scores, 'patch_capture': Counter((r['donor'] + '/' + r['status']) for r in selection.rows.values()),
                  'sae': sae_status, 'mean_seconds': {k: sum(v)/len(v) for k,v in times.items()}, 'unix': time.time()}
        dump(out / 'status.json', result)
        print({k: result[k] for k in ('stage', 'model', 'off_rows', 'on_rows', 'patch_rows', 'tsp')}, flush=True)

    def remaining():
        return time.monotonic() - start < args.seconds

    status('loading')
    try:
        model = Model(plan, prepare_model(config, out, args.model), out)
        assert model.layers == [config['layer']]
        for w in worlds:
            for role, case in w['cases'].items():
                if not remaining():
                    status('checkpoint_off')
                    return
                off.run(w['unit'] + '/' + role, lambda: {**model.answer(case, 'off'), 'role': role, 'view': w['view']})
                if len(off.rows) % 32 == 0:
                    status('off')
        tsp = [w for w in worlds if 'control' in w['cases'] and
               off.rows[w['unit']+'/control']['outcome'] == 'correct' and off.rows[w['unit']+'/trap']['outcome'] == 'lure']
        status('off_complete')
        for w in stratified(tsp):
            if not remaining():
                status('checkpoint_tsp_on')
                return
            on.run(w['unit']+'/trap', lambda: {**model.answer(w['cases']['trap'], 'on'), 'role': 'trap', 'view': w['view']})
            status('tsp_on')
        try:
            sae = SAE(model.t, config['sae']) if tsp else None
            sae_status = 'ready' if tsp else 'no_tsp'
        except Exception as error:
            sae = None
            sae_status = 'unavailable:' + type(error).__name__
        for w in stratified(tsp):
            for donor in ('control_off', 'trap_on'):
                if donor == 'trap_on' and on.rows[w['unit']+'/trap']['outcome'] != 'correct':
                    continue
                if not remaining():
                    status('checkpoint_patch')
                    return
                patch_unit(model, w, donor, off, on, patch, selection, sae)
            status('patch')
        for w in stratified(worlds):
            if not remaining():
                status('checkpoint_remaining_on')
                return
            on.run(w['unit']+'/trap', lambda: {**model.answer(w['cases']['trap'], 'on'), 'role': 'trap', 'view': w['view']})
            status('remaining_on')
    except Exception as error:
        dump(out / 'failure.json', {'type': type(error).__name__, 'message': str(error)[:1000]})
        status('error')
        raise
    status('complete' if sae_status in ('ready', 'no_tsp') else 'behavior_and_residual_complete')


if __name__ == '__main__':
    main()
