"""Freeze the common C/T screening panel and inventory its limitations."""
import collections
import hashlib
import json
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
JOBS = ROOT / 'experiments/jobs'
sys.path.insert(0, str(JOBS))
from ct_or_clear_v03_qwen_native_20261115 import canonical, normalize

WORK = ROOT / '_workspace/ct_or_multimode_20261122'
OUT = ROOT / 'results/ct_or_multimode_20261122'
SOURCE = ROOT / 'experiments/assets/ct_or_clear_v042_20261115/dataset.json'
MODEL_KEYS = ('2b', '27b', '35b')
SYSTEM = 'Answer using the supplied records and rules. Return only FINAL: followed by the requested number, name, or comma-separated labels. Do not include an explanation.'


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=True) + '\n', encoding='utf-8')


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    original = SOURCE.read_bytes()
    dataset = json.loads(original)
    units = {w['world_id']: w for w in dataset['worlds']}
    assert len(units) == dataset['world_count'] == 219
    pairs = collections.defaultdict(dict)
    questions = collections.Counter()
    for row in dataset['cases']:
        assert row['role'] not in pairs[row['world_id']]
        spec = row['answer_spec']
        g, l = (normalize(canonical(spec, field), spec['kind']) for field in ('gold', 'lure'))
        assert g not in (None, '') and l not in (None, '') and g != l
        pairs[row['world_id']][row['role']] = {k: row[k] for k in ('case_id', 'question', 'answer_spec')}
        questions[row['question']] += 1
    family_counts, kind_counts, numerical_order = (collections.Counter() for _ in range(3))
    label_swaps = collections.defaultdict(lambda: {'gold': set(), 'lure': set()})
    panel = []
    contexts = collections.defaultdict(set)
    donor_ambiguity = []
    for wid in sorted(units):
        world, cases = units[wid], pairs[wid]
        assert set(cases) == {'control', 'trap'}
        c, t = cases['control'], cases['trap']
        assert c['question'] != t['question'] and c['answer_spec'] == t['answer_spec']
        assert c['case_id'] != t['case_id']
        family = world['family']
        spec = t['answer_spec']
        source_world = world['source_world']
        ctx = source_world['context_family_id']
        family_counts[family] += 1
        contexts[family].add(ctx)
        kind_counts[spec['kind']] += 1
        for role in ('gold', 'lure'):
            label_swaps[spec['kind']][role].add(str(canonical(spec, role)).strip().casefold())
        if spec['kind'] == 'number':
            g, l = (normalize(canonical(spec, f), 'number') for f in ('gold', 'lure'))
            numerical_order[family, 'lure_larger' if l > g else 'lure_smaller'] += 1
        if source_world.get('cf_answer_spec') and source_world.get('cf_facts'):
            cf = source_world['cf_answer_spec']
            if spec['kind'] == cf['kind'] and normalize(canonical(spec, 'lure'), spec['kind']) == normalize(canonical(cf, 'gold'), cf['kind']):
                donor_ambiguity.append(wid)
        panel.append({'world_id': wid, 'family': family, 'context': ctx,
                      'syntax': source_world.get('syntax_template_id'), 'cases': cases,
                      'edited_control': bool(world.get('control_edited'))})
    assert family_counts == dataset['family_counts']
    dump(WORK / 'panel.json', {'system': SYSTEM, 'source_sha256': sha(original), 'worlds': panel,
                              'on_cap': 2048, 'final_cap': 64, 'max_on_worlds': 32,
                              'max_patch_worlds': 8, 'layer_fractions': [.35, .60, .75, .88],
                              'round_robin_key': 'family, context; SHA256 of world ID within context',
                              'positive_patch_donor': 'T/ON native closed correct, same world',
                              'patch_endpoints': ['prompt_end', 'final_prefix_end', 'after_thinking_close_early_off'],
                              'random_seed': 1122})
    audit = {'dataset': dataset['name'], 'source_version': dataset['version'], 'source_sha256': sha(original),
             'worlds': len(panel), 'inputs': len(dataset['cases']), 'families': dict(family_counts),
             'contexts_by_family': {k: len(v) for k, v in contexts.items()}, 'answer_kinds_worlds': dict(kind_counts),
             'same_spec_in_all_control_trap_pairs': True, 'distinct_question_strings': len(questions),
             'exact_cross_case_duplicate_question_rows': sum(v - 1 for v in questions.values()),
             'edited_controls': sum(w['edited_control'] for w in panel),
             'numeric_lure_relation_by_family': {'/'.join(k): v for k, v in numerical_order.items()},
             'lexical_gold_lure_overlap_by_kind': {k: len(v['gold'] & v['lure']) for k, v in label_swaps.items()},
             'legacy_source_cf_gold_equals_adaptive_T_lure': donor_ambiguity,
             'canonical_panel_roles': ['control', 'trap'],
             'source_limitations': dataset['limitations'],
             'exposure': 'Adaptive frontier-positive development data; do not estimate unbiased model prevalence or fresh holdout transfer.'}
    dump(OUT / 'data_audit.json', audit)
    print(json.dumps({k: v for k, v in audit.items() if k not in ('source_limitations', 'legacy_source_cf_gold_equals_adaptive_T_lure')}))


def package():
    names = ['ct_or_multimode_20261122.py', 'cognitive_traps_budget_close_20261103.py', 'ct_or_clear_v03_qwen_native_20261115.py']
    files = {name: (JOBS / name).read_bytes() for name in names}
    files['panel.json'] = (WORK / 'panel.json').read_bytes()
    hashes = {name: sha(raw) for name, raw in files.items()}
    files['source_manifest.json'] = json.dumps(hashes, indent=2).encode('utf-8')
    target = WORK / 'payload.zip'
    with zipfile.ZipFile(target, 'w', zipfile.ZIP_DEFLATED) as archive:
        for name, raw in files.items():
            archive.writestr(name, raw)
    dump(OUT / 'package_manifest.json', {'archive_sha256': sha(target.read_bytes()), 'files': hashes})
    print(sha(target.read_bytes()))


if __name__ == '__main__':
    main()
    if '--package' in sys.argv:
        package()
