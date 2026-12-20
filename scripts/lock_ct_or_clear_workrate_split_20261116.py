"""Freeze entire fresh context groups before new Qwen responses."""
import copy
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'experiments/assets/ct_or_clear_workrate_transfer_20261116/dataset.json'
OUT = ROOT / 'results/ct_or_clear_9b_small_steering_20261116'
SOURCE_SHA = '02050b100ef8c5f4471fb326ea67c13d4919ea728ac118919f4bba16d73bf457'
SEED = 'ct_or_workrate_4feat_fresh_20261116'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path, data):
    assert not path.exists(), 'Refuse to overwrite a frozen split or panel'
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def main():
    assert sha(SOURCE) == SOURCE_SHA
    data = json.loads(SOURCE.read_text(encoding='utf-8'))
    assert len(data['worlds']) == 60 and len(data['cases']) == 240
    groups = sorted({w['template_group_id'] for w in data['worlds']},
                    key=lambda group: hashlib.sha256((SEED + '|' + group).encode()).hexdigest())
    assert len(groups) == 6
    group_split = {g: 'calibration' if i < 3 else 'locked_final' for i, g in enumerate(groups)}
    world_split = {w['world_id']: group_split[w['template_group_id']] for w in data['worlds']}
    assert sum(s == 'calibration' for s in world_split.values()) == 30
    old = json.loads((ROOT / 'experiments/assets/ct_or_clear_v03_20261115/dataset.json').read_text(encoding='utf-8'))
    assert not set(world_split) & {w['world_id'] for w in old['worlds']}
    OUT.mkdir(parents=True, exist_ok=True)
    receipt = {'source_sha256': SOURCE_SHA, 'split_seed': SEED,
               'hash_rule': 'Sort sha256(seed|template_group_id) ascending; first3 groups calibration, last3 locked_final.',
               'group_splits': group_split, 'world_splits': world_split,
               'new_model_responses_at_freeze': 0, 'no_response_used_to_split': True,
               'interpretation': 'Fresh Qwen transfer probe within work_rate and the fixed trap operator, not new frontier-qualified data.',
               'panels': {}}
    for split, filename in [('calibration', 'fresh_calibration_dataset.json'),
                            ('locked_final', 'locked_fresh_final_dataset.json')]:
        worlds, cases = [], []
        for original in data['worlds']:
            if world_split[original['world_id']] != split:
                continue
            w = copy.deepcopy(original)
            w.update(partition=split, analysis_split=split)
            worlds.append(w)
        for original in data['cases']:
            if world_split[original['world_id']] != split:
                continue
            c = copy.deepcopy(original)
            c.update(partition=split, analysis_split=split)
            cases.append(c)
        assert len(worlds) == 30 and len(cases) == 120
        panel = {'name': 'Fresh work-rate fixed-four-feature ' + split,
                 'source_sha256': SOURCE_SHA, 'split_seed': SEED,
                 'worlds': worlds, 'cases': cases,
                 'release_gate': {'root_release': False, 'audit_release': False,
                                  'training_shortlist_sha256': None if split == 'calibration' else 'not_applicable',
                                  'frozen_policy_sha256': None}}
        path = OUT / filename
        dump(path, panel)
        receipt['panels'][split] = {'file': path.relative_to(ROOT).as_posix(), 'sha256': sha(path),
                                   'worlds': 30, 'cases': 120,
                                   'context_groups': sorted(g for g, s in group_split.items() if s == split)}
    dump(OUT / 'root_fresh_split.json', receipt)
    print(json.dumps(receipt))


if __name__ == '__main__':
    main()
