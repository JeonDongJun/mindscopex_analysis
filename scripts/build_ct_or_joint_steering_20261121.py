"""Freeze new work-rate splits and the experiment inputs before model calls."""
import itertools
import json
from pathlib import Path
import shutil

from build_ct_or_clear_workrate_balanced_v2_20261119 import make_cases, parse_one

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / '_workspace/ct_or_joint_steering_20261121'
PRIOR = ROOT / 'experiments/assets/ct_or_runtime'
OUTPUT = ROOT / 'results/ct_or_joint_steering_20261121'
SPLITS = {
    'train': ((12, 24, 36, 86), ('paper cutter', 'milk separator', 'ceramic lathe', 'herb dryer')),
    'calibration': ((14, 22, 38, 88), ('resin dispenser', 'grain sifter')),
    'final': ((10, 20, 40, 94), ('water filter', 'honey extractor', 'textile washer',
                                 'marble grinder', 'syrup evaporator', 'wax melter')),
}
# All targets are divisible continuous quantities produced or processed in parallel.
FRAMES = {
    'paper cutter': ('paper in a shared batch', 'cuts', 'metres of paper', 'cut all the paper'),
    'milk separator': ('a batch of milk', 'processes', 'litres of milk', 'process all the milk'),
    'ceramic lathe': ('a batch of ceramic material', 'shapes', 'centimetres of ceramic material', 'shape the full batch'),
    'herb dryer': ('a batch of fresh herbs', 'dries', 'kilograms of herbs', 'dry the whole batch'),
    'resin dispenser': ('the resin required for a project', 'dispenses', 'litres of resin', 'dispense the required resin'),
    'grain sifter': ('a batch of grain', 'sifts', 'kilograms of grain', 'sift all the grain'),
    'water filter': ('a volume of water', 'filters', 'litres of water', 'filter all the water'),
    'honey extractor': ('a batch of honeycomb', 'extracts', 'kilograms of honey', 'extract the required honey'),
    'textile washer': ('a batch of fabric', 'washes', 'metres of fabric', 'wash all the fabric'),
    'marble grinder': ('an assigned marble surface', 'grinds', 'square metres of marble', 'grind the full surface'),
    'syrup evaporator': ('a batch of syrup', 'concentrates', 'litres of syrup', 'concentrate all the syrup'),
    'wax melter': ('a batch of wax', 'melts', 'kilograms of wax', 'melt all the wax'),
}


def make_world(split, device, index, n, gold, rate):
    subject, verb, unit, action = FRAMES[device]
    count = f'Exactly {n} {device}s are used.'
    one = f'One {device}'
    throughput = f'{one} {verb} exactly {rate} {unit} per hour.'
    parallel = f'All {device}s run at that constant rate, start together, and share the job equally, with no delays or shared bottlenecks.'
    work = n * rate * gold
    facts = lambda amount: [count, throughput, f'The total required work for {subject} is exactly {amount} {unit}.', parallel]
    context = device.replace(' ', '_')
    return {
        'world_id': f'joint21_{context}_{index:02d}', 'family': 'work_rate',
        'context_family_id': context, 'template_group_id': context, 'syntax_template_id': context,
        'partition': split, 'analysis_split': split,
        'facts': facts(work), 'cf_facts': facts(n * work),
        'fact_roles': ['worker_count', 'per_worker_rate', 'workload', 'parallelism_assumptions'],
        'query': f'How many hours does it take to {action}? Give only an exact integer or an exact fraction a/b; do not round.',
        'answer_spec': {'kind': 'number', 'gold': str(gold), 'lure': str(n * gold)},
        'cf_answer_spec': {'kind': 'number', 'gold': str(n * gold), 'lure': str(n * n * gold)},
        'answer_unit': 'hour', 'render_cue_subject': one,
    }


def dump(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=True, indent=2) + '\n', encoding='utf8', newline='\r\n')


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    study_data = STUDY / 'data'
    study_data.mkdir(parents=True, exist_ok=True)
    old = json.loads((ROOT / 'experiments/assets/ct_or_clear_workrate_balanced_v2_20261119/dataset.json').read_text(encoding='utf8'))
    old_triples = {(parse_one(c['source_facts'][0]), parse_one(c['source_facts'][1]), parse_one(c['source_facts'][2])) for c in old['cases']}
    split_proofs = {}
    for split, (answers, contexts) in SPLITS.items():
        cases = []
        for i, device in enumerate(contexts):
            for cell, (n, gold) in enumerate(itertools.product((2, 3, 4), answers)):
                rate = 5 + (i + cell) % 6
                cases.extend(make_cases(make_world(split, device, cell + 1, n, gold, rate)))
        calculations = set()
        outcomes = set()
        worlds = {}
        for case in cases:
            n, r, j = map(parse_one, case['source_facts'][:3])
            spec = case['answer_spec']
            gold, lure = int(spec['gold']), int(spec['lure'])
            assert j == gold * n * r and j == lure * r and gold != lure
            assert gold % 2 == 0 and lure % 2 == 0 and (n, r, j) not in old_triples
            for proof in case['semantic_anchors']['fact_proof']:
                assert 0 <= proof['last_fragment_end'] <= len(case['question'])
            calculations.add((n, r, j))
            outcomes.update((gold, lure))
            worlds.setdefault(case['world_id'], {})[case['role']] = case
        for panel in worlds.values():
            assert len(panel) == 4
            c, t, cf, p = (panel[k] for k in ('control', 'trap', 'counterfactual', 'paraphrase'))
            assert c['answer_spec'] == t['answer_spec'] == p['answer_spec']
            assert c['source_facts'] == t['source_facts'] == p['source_facts']
            assert t['question'].replace(t['source_facts'][2][0].lower() + t['source_facts'][2][1:-1],
                                         cf['source_facts'][2][0].lower() + cf['source_facts'][2][1:-1]) == cf['question']
            assert t['answer_spec']['lure'] == cf['answer_spec']['gold']
        assert len({c['question'] for c in cases}) == len(cases)
        dump(study_data / f'{split}.json', {'cases': cases})
        split_proofs[split] = {'worlds': len(worlds), 'inputs': len(cases), 'contexts': list(contexts),
                               'all_labels': sorted(outcomes), 'calculations': sorted(calculations)}
    for left, right in itertools.combinations(split_proofs.values(), 2):
        assert not set(left['all_labels']) & set(right['all_labels'])
        assert not set(left['calculations']) & set(right['calculations'])
        assert not set(left['contexts']) & set(right['contexts'])
    dump(OUTPUT / 'data_audit.json', split_proofs)
    native_plan = json.loads((PRIOR / 'baseline_plan.json').read_text(encoding='utf8'))
    dump(STUDY / 'baseline_plan.json', {k: native_plan[k] for k in ('models', 'system', 'max_new_tokens', 'software')})
    for name in ('native_base.py', 'aligned_native.py', 'joint_worker.py', 'sae_followup.py', 'final_checkpoint_worker.py',
                 'sae_tools.py', 'official_encoder.py', 'SAE_catalog.json'):
        shutil.copyfile(PRIOR / name, STUDY / name)
    print(json.dumps({k: {field: v[field] for field in ('worlds', 'inputs')} for k, v in split_proofs.items()}))


if __name__ == '__main__':
    main()
