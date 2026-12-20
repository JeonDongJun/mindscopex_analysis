"""Optimize the same objective in nested spaces spanned by SAE decoder columns."""
import argparse
from pathlib import Path

import numpy as np
import torch

import joint_worker as joint
from sae_tools import SAE


def decoder_support(decoder, target, width=64):
    """Select decoder columns against the dense direction by matching pursuit."""
    decoder = decoder.cpu()
    target = torch.from_numpy(target).float()
    norm = decoder.norm(dim=0).clamp_min(1e-12)
    selected = []
    residual = target.clone()
    for _ in range(width):
        scores = ((decoder.T @ residual) / norm).abs()
        scores[selected] = -1
        feature = int(scores.argmax())
        assert scores[feature] > 0
        selected.append(feature)
        columns = decoder[:, selected].contiguous()
        q, r = torch.linalg.qr(columns)
        assert r.diag().abs().min() > 1e-7
        residual = target - q @ (q.T @ target)
    return selected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=('develop', 'final'))
    phase = parser.parse_args().phase
    root, out = joint.ROOT, joint.OUT
    frozen = joint.read(out / 'freeze.json')
    assert frozen['main_policy'] == 'joint'
    layer = frozen['selected']['layer']
    plan = joint.read(root / 'baseline_plan.json')
    joint.torch.set_num_threads(4)
    model = joint.Native(plan, joint.Usage('sae_' + phase), joint.status, out)
    checker = joint.read(root / 'SAE_catalog.json')['checkpoints'][f'9b_k100_L{layer:02}']
    dictionary = SAE(model, checker, out)
    receipt_path = out / 'sae_freeze.json'
    if phase == 'develop':
        assert not (root / 'data/final.json').exists()
        dense = np.load(out / 'vectors/frozen.npy')
        feature_ids = decoder_support(dictionary.dec, dense)
        train, cal = joint.cases('train'), joint.cases('calibration')
        train_rows = joint.read_rows(out / 'train/native.jsonl')
        table = joint.read_rows(out / 'calibration/native.jsonl')
        tsp = joint.native_tsp(train_rows)
        prefix = model.tok.encode('FINAL: ', add_special_tokens=False)

        def available(c):
            return train_rows[c['case_id']]['native_boundary'].get('boundary_prefix_ids') == prefix

        train_errors = [c for c in train if c['role'] == 'trap' and c['world_id'] in tsp and available(c)]
        keep = {role: [c for c in train if c['role'] == role and
                      joint.result(train_rows[c['case_id']]) == 'correct' and available(c)] for role in joint.ROLES}
        candidates = []
        for width in (16, 64):
            active_ids = feature_ids[:width]
            columns = dictionary.dec[:, active_ids].contiguous().cuda()
            q, r = torch.linalg.qr(columns)
            name = f'sae_{width}'
            fitted = joint.fit(model, layer, train_errors, keep, prefix, float(np.linalg.norm(dense)), name, q)
            fitted_cuda = torch.from_numpy(fitted).cuda()
            weights = torch.linalg.solve_triangular(r, (q.T @ fitted_cuda)[:, None], upper=True).ravel()
            assert torch.allclose(columns @ weights, fitted_cuda, atol=5e-5, rtol=5e-5)
            if np.linalg.norm(fitted) > 0:
                applied = joint.norm_matched(fitted, dense)
                weights = weights * float(np.linalg.norm(applied) / np.linalg.norm(fitted))
            else:
                applied = fitted
            np.save(out / 'vectors' / f'{name}_matched.npy', applied)
            rows = joint.evaluate(model, cal, 'sae_calibration', name, layer, applied)
            score = joint.summary(rows, table)
            candidates.append({'name': name, 'layer': layer, 'norm': float(np.linalg.norm(applied)),
                               'feature_ids': active_ids, 'coefficients': weights.cpu().tolist(),
                               'score': score, 'calibration_pass': joint.cal_pass(score),
                               'vector_sha256': joint.digest(out / 'vectors' / f'{name}_matched.npy')})
        joint.dump(receipt_path, {'dense_freeze_sha256': joint.digest(out / 'freeze.json'),
                                  'checkpoint': checker, 'candidates': candidates,
                                  'selected': min(candidates, key=joint.rank), 'final_inputs_accessed': False})
    else:
        freeze = joint.read(receipt_path)
        chosen = freeze['selected']
        assert chosen['calibration_pass']
        release = joint.read(root / 'final_release.json')
        assert release['sae_freeze_sha256'] == joint.digest(receipt_path)
        assert release['final_sha256'] == joint.digest(root / 'data/final.json')
        baseline = joint.read_rows(out / 'final/native.jsonl')
        chosen_vector = out / 'vectors' / f'{chosen["name"]}_matched.npy'
        assert chosen['vector_sha256'] == joint.digest(chosen_vector)
        final_panel = joint.cases('final')
        vector = np.load(chosen_vector)
        rows = joint.evaluate(model, final_panel, 'sae_final', 'selected', layer, vector)
        reverse = joint.evaluate(model, final_panel, 'sae_final', 'reverse', layer, -vector)
        joint.dump(out / 'sae_complete.json', {'scores': {'selected': joint.summary(rows, baseline),
                    'reverse': joint.summary(reverse, baseline)}, 'freeze_sha256': joint.digest(receipt_path),
                    'usage': dict(model.charge.values)})
    joint.archive('sae_' + phase)


if __name__ == '__main__':
    main()
