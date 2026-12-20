"""Freeze a minimal Colab input bundle for the CT-OR Unified rerun."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / '_workspace/ct_or_unified_campaign_20261128'
SOURCE = ROOT / 'experiments/assets/ct_or_clear_unified_v050_20261128/dataset.json'
JOBS = ROOT / 'experiments/jobs'
MODELS = {
    '2b': ('Qwen/Qwen3.5-2B', '15852e8c16360a2fea060d615a32b45270f8a8fc', 20, 24),
    '9b': ('Qwen/Qwen3.5-9B', 'c202236235762e1c871ad0ccb60c8ee5ba337b9a', 23, 32),
    '27b': ('Qwen/Qwen3.5-27B', 'fc05daec18b0a78c049392ed2e771dde82bdf654', 55, 64),
    '35b': ('Qwen/Qwen3.5-35B-A3B', '2508b2437e382c605eb0fc52b83f5545960f6b4a', 34, 40),
}


def run(pilot=False):
    data = json.loads(SOURCE.read_bytes())
    source_sha = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    if source_sha != json.loads(SOURCE.with_name('audit.json').read_bytes())['dataset_sha256']:
        raise ValueError('CT-OR dataset SHA256 does not match audit.json')
    source_cases = {c['case_id']: c for c in data['cases']}
    panel = []
    for world in data['worlds']:
        if 'host_reveal_policy_review' in world.get('review_flags', []):
            continue
        for view, roles in world['views'].items():
            row = {'world_id': world['world_id'], 'family': world['family'], 'context': world['group_id'],
                   'unit': f'{view}/{world["world_id"]}', 'view': view, 'cases': {}}
            for role in ('control', 'trap', 'counterfactual'):
                if role in roles:
                    c = source_cases[roles[role]]
                    row['cases'][role] = {key: c[key] for key in ('case_id', 'question', 'answer_spec')}
            assert 'trap' in row['cases'] and 'counterfactual' in row['cases']
            if 'control' in row['cases']:
                assert row['cases']['control']['answer_spec'] == row['cases']['trap']['answer_spec']
            panel.append(row)
    assert len(panel) == 759 and sum('control' in w['cases'] for w in panel) == 515
    assert sum(len(w['cases']) for w in panel) == 2033
    source = ROOT / 'experiments/assets/ct_or_runtime'
    catalog = json.loads((source / 'catalog.json').read_bytes())
    models = {}
    for key, (repo, revision, layer, layers) in MODELS.items():
        sae = next(r for r in catalog['repositories'] if r['model_key'] == ('35ba3b' if key == '35b' else key) and r['top_k'] == 100)
        models[key] = {'repo': repo, 'revision': revision, 'layer': layer, 'layers': layers,
                       'sae': {k: sae[k] for k in ('repo_id', 'revision', 'top_k', 'd_model', 'd_sae')}
                       | next(e for e in sae['entries'] if e['layer'] == layer)}
    work = WORK
    system = 'Answer using the supplied records and rules. Return only FINAL: followed by the requested number, name, or comma-separated labels. Do not include an explanation.'
    if pilot:
        work = WORK.with_name('ct_or_unified_9b_pilot_20261128')
        wanted = {
            'clear/clear:ctclear03_work_rate_g2_03', 'clear/clear:ctclear03_sum_difference_g6_07',
            'clear/clear:ctclear03_reported_claim_g3_03', 'clear/clear:ctclear03_category_binding_g2_01',
            'aligned_pilot/kanghun:window_01', 'aligned_pilot/kanghun:camera_01',
            'aligned_pilot/kanghun:contents_popcorn', 'aligned_pilot/kanghun:contents_pencils',
        }
        panel = [row for row in panel if row['unit'] in wanted]
        assert {row['unit'] for row in panel} == wanted
        assert all(set(row['cases']) == {'control', 'trap', 'counterfactual'} for row in panel)
        models = {'9b': models['9b']}
    plan = {'dataset_sha256': source_sha, 'system': system,
            'on_cap': 2048, 'final_cap': 64, 'random_seed': 1128, 'models': models, 'worlds': panel}
    work.mkdir(parents=True, exist_ok=True)
    files = {name: (JOBS / name).read_bytes() for name in ('ct_or_unified_campaign.py', 'ct_or_multimode_20261122.py',
             'ct_or_multimode_answer_patching_20261122.py', 'ct_or_clear_v03_qwen_native_20261115.py', 'cognitive_traps_budget_close_20261103.py')}
    files['sae_math.py'] = (source / 'official_encoder.py').read_bytes()
    files['plan.json'] = json.dumps(plan, indent=2).encode()
    manifest = {name: hashlib.sha256(b).hexdigest() for name, b in files.items()}
    bundle = work / 'source.zip'
    with zipfile.ZipFile(bundle, 'w', zipfile.ZIP_DEFLATED) as z:
        for name, blob in (files | {'manifest.json': json.dumps(manifest).encode()}).items():
            z.writestr(zipfile.ZipInfo(name), blob, compress_type=zipfile.ZIP_DEFLATED)
    receipt = {'archive_sha256': hashlib.sha256(bundle.read_bytes()).hexdigest(), 'bytes': bundle.stat().st_size,
               'members': manifest, 'source_sha256': source_sha, 'world_views': len(panel),
               'off_control': sum('control' in w['cases'] for w in panel),
               'off_trap': len(panel), 'off_counterfactual': len(panel), 'on_trap': len(panel),
               'models': list(models), 'selected_units': [w['unit'] for w in panel] if pilot else None}
    (work / 'manifest.json').write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(receipt))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot', action='store_true')
    run(parser.parse_args().pilot)
