"""Fit a single additive vector through frozen Qwen and evaluate free generation."""
from collections import Counter, defaultdict
import argparse
import json
import random
import shutil
from pathlib import Path
import time

from aligned_native import FIRST_CONTENT, Native, digest, dump
import native_base
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'run'
ROLES = ('control', 'trap', 'counterfactual', 'paraphrase')
LAYERS = (19, 23)
SEEDS = (17, 29, 43)
DTYPE = torch.float32


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def status(stage, **fields):
    dump(ROOT / 'status.json', {'stage': stage, 'time': time.time(), **fields})


class Usage:
    def __init__(self, phase):
        self.phase = phase
        self.path = OUT / f'{phase}_usage.json'
        self.values = Counter({'generation': 0, 'score_forward': 0, 'backward': 0})
        if self.path.exists():
            self.values.update(read(self.path))

    def __call__(self, kind):
        self.values[kind] += 1
        dump(self.path, dict(self.values))


def cases(split):
    return read(ROOT / 'data' / f'{split}.json')['cases']


def read_rows(path):
    if not path.exists():
        return {}
    rows = [json.loads(line) for line in path.read_text(encoding='utf8').splitlines() if line.strip()]
    assert len({r['case_id'] for r in rows}) == len(rows)
    return {r['case_id']: r for r in rows}


def result(row):
    return row['grade']['outcome'] if row['valid'] else 'invalid'


def native_tsp(rows):
    groups = defaultdict(dict)
    for row in rows.values():
        groups[row['world_id']][row['role']] = result(row)
    return {w for w, roles in groups.items() if roles.get('control') == 'correct' and roles.get('trap') == 'lure'}


def summary(rows, baseline):
    assert rows.keys() == baseline.keys()
    targets = native_tsp(baseline)
    outcomes = {role: dict(Counter(result(r) for r in rows.values() if r['role'] == role)) for role in ROLES}
    corrected = [r for r in rows.values() if r['world_id'] in targets and r['role'] == 'trap' and result(r) == 'correct']
    lost = [r for key, r in rows.items() if result(baseline[key]) == 'correct' and result(r) != 'correct']
    gained = [r for key, r in rows.items() if result(baseline[key]) != 'correct' and result(r) == 'correct']
    return {'inputs': len(rows), 'native_TSP': len(targets), 'TSP_corrections': len(corrected),
            'corrected_worlds': [r['world_id'] for r in corrected],
            'corrected_contexts': sorted({r['context_family_id'] for r in corrected}),
            'correct': sum(result(r) == 'correct' for r in rows.values()), 'lost': len(lost), 'gained': len(gained),
            'lost_by_role': {role: sum(r['role'] == role for r in lost) for role in ROLES},
            'lost_cases': [r['case_id'] for r in lost],
            'gained_cases': [r['case_id'] for r in gained],
            'valid': sum(r['valid'] for r in rows.values()),
            'edits': sum(bool(r['actual_edits']) for r in rows.values()),
            'max_actual_ratio': max((e['actual_ratio'] for r in rows.values() for e in r['actual_edits']), default=0),
            'outcomes': outcomes}


def evaluate(native, panel, phase, name, layer=None, vector=None, capture=False):
    path = OUT / phase / f'{name}.jsonl'
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = read_rows(path)
    for case in panel:
        key = case['case_id']
        if key in rows:
            continue
        edit = None if vector is None else {'kind': 'add', 'layer': layer, 'location': FIRST_CONTENT, 'vector': vector}
        row, states = native.generate_one(case, capture=capture, edit=edit, record_tag=f'{phase}/{name}/{key}')
        if capture and states['available'][2]:
            state_file = path.parent / 'states' / f'{key}.npy'
            state_file.parent.mkdir(exist_ok=True)
            np.save(state_file, states['states'][list(LAYERS), 2])
            row['selected_capture_sha256'] = digest(state_file)
        native_base.append(path, row)
        rows[key] = row
        if len(rows) % 16 == 0:
            status(phase, condition=name, responses=len(rows), expected=len(panel))
    assert len(rows) == len(panel)
    status(phase, condition=name, responses=len(rows), expected=len(panel), condition_complete=True)
    return rows


def answer_logp(native, case, role, layer, delta, prefix):
    """Conditional logP of the complete content and an accepted end token."""
    prompt = native.prompt(case)['input_ids']
    full = native.tok.encode('FINAL: ' + case['answer_spec'][role], add_special_tokens=False)
    assert full[:len(prefix)] == prefix
    answer = full[len(prefix):]
    assert answer
    anchor = len(prompt) + len(prefix) - 1
    edited = []

    def hook(module, args, output):
        h = output if isinstance(output, torch.Tensor) else output[0]
        replacement = (h[:, anchor, :].float() + delta).to(h.dtype)
        out = h.clone()
        out[:, anchor, :] = replacement
        edited.append(True)
        return out if isinstance(output, torch.Tensor) else (out, *output[1:])

    handle = native.blocks[layer].register_forward_hook(hook) if delta is not None else None
    try:
        ids = torch.tensor([prompt + full], dtype=torch.long, device='cuda')
        native.charge('score_forward')
        out = native.model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False,
                           logits_to_keep=len(answer) + 1)
        assert len(edited) == int(delta is not None)
        logp = F.log_softmax(out.logits[0].float(), dim=-1)
        assert logp.shape[0] == len(answer) + 1
        target = torch.tensor(answer, device='cuda')
        return logp[:-1].gather(1, target[:, None]).sum() + torch.logsumexp(logp[-1, native.stop], dim=0)
    finally:
        if handle:
            handle.remove()


def fit(native, layer, new_errors, preserved, prefix, norm_budget, name, basis=None):
    path = OUT / 'vectors' / f'{name}.npy'
    path.parent.mkdir(exist_ok=True)
    if path.exists():
        assert path.with_suffix('.json').exists()
        return np.load(path)
    assert new_errors and all(preserved.values()) and norm_budget > 0
    rng = random.Random(2219)
    width = 4096 if basis is None else basis.shape[1]
    zero = torch.zeros(width, device='cuda', dtype=DTYPE)
    history = []
    guard_ref = {}
    max_errors_per_epoch = 32
    epochs = 3
    edit = torch.nn.Parameter(zero.clone())
    opt = torch.optim.Adam([edit], lr=norm_budget / width ** .5 * .40)
    all_errors = list(new_errors)
    rng.shuffle(all_errors)
    for epoch in range(epochs):
        rotation = (epoch * max_errors_per_epoch) % len(all_errors)
        order = (all_errors[rotation:] + all_errors[:rotation])[:max_errors_per_epoch]
        for start in range(0, len(order), 4):
            opt.zero_grad(set_to_none=True)
            batch = order[start:start + 4]
            loss_sum = 0.
            with torch.enable_grad():
                for case in batch:
                    vector = edit if basis is None else basis @ edit
                    gold = answer_logp(native, case, 'gold', layer, vector, prefix)
                    lure = answer_logp(native, case, 'lure', layer, vector, prefix)
                    loss = (-gold + F.softplus(lure - gold)) / len(batch)
                    loss.backward()
                    native.charge('backward')
                    loss_sum += float(loss.detach())
                for role in ROLES:
                    case = rng.choice(preserved[role])
                    key = case['case_id']
                    if key not in guard_ref:
                        with torch.no_grad():
                            guard_ref[key] = float(answer_logp(native, case, 'gold', layer, None, prefix))
                    vector = edit if basis is None else basis @ edit
                    current = answer_logp(native, case, 'gold', layer, vector, prefix)
                    loss = F.relu(guard_ref[key] - current - .05) * .75
                    loss.backward()
                    native.charge('backward')
                    loss_sum += float(loss.detach())
                assert bool(torch.isfinite(edit.grad).all())
                grad_norm = float(edit.grad.norm())
                opt.step()
            with torch.no_grad():
                radius = float(edit.norm())
                if radius > norm_budget:
                    edit.mul_(norm_budget / radius)
            history.append({'epoch': epoch, 'train_cases': len(batch), 'loss': loss_sum, 'gradient_norm': grad_norm})
            status('fit', candidate=name, epoch=epoch + 1, step=len(history), loss=loss_sum, gradient_norm=grad_norm)
    assert history[0]['gradient_norm'] > 0
    vector = edit.detach() if basis is None else basis @ edit.detach()
    v = vector.cpu().numpy()
    assert np.isfinite(v).all() and 0 < np.linalg.norm(v) <= norm_budget * 1.00001
    np.save(path, v)
    dump(path.with_suffix('.json'), {'layer': layer, 'epochs': epochs, 'norm_budget': norm_budget,
                                   'vector_norm': float(np.linalg.norm(v)), 'sha256': digest(path),
                                   'train_TSP_with_gate': len(all_errors), 'guard_references': guard_ref,
                                   'subspace_width': width, 'steps': history})
    return v


def norm_matched(vector, reference):
    norm = np.linalg.norm(vector)
    assert norm > 0
    return (vector / norm * np.linalg.norm(reference)).astype(np.float32)


def cal_pass(score):
    return (score['TSP_corrections'] >= 2 and len(score['corrected_contexts']) >= 2
            and score['valid'] == score['inputs'] and score['gained'] > score['lost']
            and score['lost'] <= 1 and score['lost_by_role']['control'] == 0
            and score['lost_by_role']['counterfactual'] == 0)


def rank(item):
    return (not item['calibration_pass'], -item['score']['TSP_corrections'], item['score']['lost'],
            -item['score']['correct'], item['norm'], item['layer'], item['name'])


def state_at(case_id, layer):
    state = np.load(OUT / 'train/states' / f'{case_id}.npy')[LAYERS.index(layer)]
    return torch.from_numpy(state.copy()).view(torch.bfloat16).float().numpy()


def promote(native, train, cal, train_rows, cal_rows):
    prefix = native.tok.encode('FINAL: ', add_special_tokens=False)

    def gate(row):
        return row['native_boundary'].get('boundary_prefix_ids') == prefix

    tsp = native_tsp(train_rows)
    trap_cases = [c for c in train if c['role'] == 'trap' and c['world_id'] in tsp and gate(train_rows[c['case_id']])]
    keep = {role: [c for c in train if c['role'] == role and result(train_rows[c['case_id']]) == 'correct'
                   and gate(train_rows[c['case_id']])] for role in ROLES}
    assert len(trap_cases) >= 4, 'Insufficient train TSPs with the natural answer boundary'
    qa = evaluate(native, cal[:4], 'qa', 'zero', LAYERS[0], np.zeros(4096, dtype=np.float32))
    assert all(row['generated_ids'] == cal_rows[key]['generated_ids'] for key, row in qa.items())
    candidates = []
    for layer in LAYERS:
        target_states = [state_at(case['case_id'], layer) for case in trap_cases]
        budget = .06 * float(np.median([np.linalg.norm(v) for v in target_states]))
        learned = fit(native, layer, trap_cases, keep, prefix, budget, f'learned_L{layer}')
        c_minus_t = [state_at(c['world_id'] + '__control', layer) - state_at(c['case_id'], layer)
                     for c in trap_cases if gate(train_rows[c['world_id'] + '__control'])]
        caa = np.stack(c_minus_t).mean(axis=0)
        np.save(OUT / 'vectors' / f'caa_L{layer}.npy', caa)
        for scale in (.5, 1.):
            name = f'L{layer}_dose{scale:g}'
            vector = (scale * learned).astype(np.float32)
            rows = evaluate(native, cal, 'calibration', name, layer, vector)
            score = summary(rows, cal_rows)
            candidates.append({'name': name, 'layer': layer, 'dose': scale, 'norm': float(np.linalg.norm(vector)),
                               'score': score, 'calibration_pass': cal_pass(score)})
    winner = min(candidates, key=rank)
    vector = np.load(OUT / 'vectors' / f'learned_L{winner["layer"]}.npy') * winner['dose']
    np.save(OUT / 'vectors/frozen.npy', vector)
    chosen_caa = norm_matched(np.load(OUT / 'vectors' / f'caa_L{winner["layer"]}.npy'), vector)
    caa_rows = evaluate(native, cal, 'calibration', 'matched_caa', winner['layer'], chosen_caa)
    return {'selected': winner, 'candidates': candidates, 'calibration_matched_caa': summary(caa_rows, cal_rows),
            'vector_sha256': digest(OUT / 'vectors/frozen.npy'), 'main_policy': 'joint' if winner['calibration_pass'] else 'identity',
            'train_TSP_with_boundary': len(trap_cases), 'train_TSP': len(tsp),
            'train_guard_cases_by_role': {key: len(value) for key, value in keep.items()},
            'control_random_seeds': list(SEEDS), 'final_inputs_accessed': False}


def control_vectors(vector, layer):
    yield 'joint', vector
    yield 'zero', np.zeros_like(vector)
    yield 'reverse', -vector
    caa = np.load(OUT / 'vectors' / f'caa_L{layer}.npy')
    yield 'matched_caa', norm_matched(caa, vector)
    for seed in SEEDS:
        random_vector = np.random.default_rng(seed).standard_normal(len(vector), dtype=np.float32)
        yield f'random_{seed}', norm_matched(random_vector, vector)


def archive(phase):
    target = str(ROOT / f'{phase}_results')
    shutil.make_archive(target, 'zip', root_dir=ROOT, base_dir='run')
    print(json.dumps({'phase': phase, 'archive_sha256': digest(Path(target + '.zip'))}), flush=True)


def main():
    options = argparse.ArgumentParser()
    options.add_argument('phase', choices=('develop', 'final'))
    phase = options.parse_args().phase
    OUT.mkdir(exist_ok=True)
    if (OUT / f'{phase}_complete.json').exists():
        archive(phase)
        return
    plan = read(ROOT / 'baseline_plan.json')
    expected = read(ROOT / 'source_hashes.json')
    for path, recorded_hash in expected.items():
        assert digest(ROOT / path) == recorded_hash, path
    native = Native(plan, Usage(phase), status, OUT)
    if phase == 'develop':
        assert not (ROOT / 'data/final.json').exists()
        train, cal = cases('train'), cases('calibration')
        train_rows = evaluate(native, train, 'train', 'native', capture=True)
        cal_rows = evaluate(native, cal, 'calibration', 'native')
        freeze = promote(native, train, cal, train_rows, cal_rows)
        dump(OUT / 'freeze.json', freeze)
        dump(OUT / 'develop_complete.json', {'train': summary(train_rows, train_rows),
                                             'calibration': summary(cal_rows, cal_rows),
                                             'freeze_sha256': digest(OUT / 'freeze.json'),
                                             'usage': dict(native.charge.values)})
    else:
        frozen = read(OUT / 'freeze.json')
        release = read(ROOT / 'final_release.json')
        assert release['freeze_sha256'] == digest(OUT / 'freeze.json')
        assert release['final_sha256'] == digest(ROOT / 'data/final.json')
        assert frozen['vector_sha256'] == digest(OUT / 'vectors/frozen.npy')
        panel = cases('final')
        baseline = evaluate(native, panel, 'final', 'native')
        vector = np.load(OUT / 'vectors/frozen.npy')
        layer = frozen['selected']['layer']
        scores = {'native': summary(baseline, baseline)}
        for name, test_vector in control_vectors(vector, layer):
            np.save(OUT / 'vectors' / f'final_{name}.npy', test_vector)
            rows = evaluate(native, panel, 'final', name, layer, test_vector)
            if name == 'zero':
                assert all(row['generated_ids'] == baseline[key]['generated_ids'] for key, row in rows.items())
            scores[name] = summary(rows, baseline)
        dump(OUT / 'final_complete.json', {'scores': scores, 'freeze_sha256': release['freeze_sha256'],
                                           'final_data_sha256': release['final_sha256'], 'layer': layer,
                                           'usage': dict(native.charge.values)})
    status('complete', phase=phase)
    archive(phase)


if __name__ == '__main__':
    main()
