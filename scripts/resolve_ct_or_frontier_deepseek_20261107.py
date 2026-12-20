"""Record the user's explicit V4 Pro0813 choice without hiding the prior name."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'experiments/assets/cognitive_traps_frontier_trap_only_dev_20261107'


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    path = OUT / 'plan.json'; original = path.read_bytes()
    plan = json.loads(original); assert plan['API_dataset_calls_made'] == 0
    assert plan['pending_exact_model']['status'] == 'not_found_in_public_catalog_or_official_model_list'
    model = 'deepseek/deepseek-v4-pro-0813'
    catalog_path = ROOT / '_workspace/cognitive_traps_frontier_models_20261107/openrouter_catalog.json'
    catalog = json.loads(catalog_path.read_text(encoding='utf-8'))
    metadata = next(m for m in catalog['data'] if m['id'] == model)
    assert metadata['reasoning']['mandatory'] is False and 'none' in metadata['reasoning']['supported_efforts']
    backup = OUT / 'plan_before_deepseek_resolution.json'
    with backup.open('xb') as f:
        f.write(original)
    plan['active_exact_model_ids'].append(model)
    plan['deepseek_resolution'] = {'original_requested_name': 'deepseek-4.1-pro',
        'selected_exact_id': model, 'source': 'explicit user reply: V4 Pro 0813 사용',
        'client_date': '2026-11-07', 'catalog_sha256': sha(catalog_path),
        'prior_plan_sha256': sha(backup), 'OFF_supported_in_catalog': True}
    del plan['pending_exact_model']
    plan['source_model_resolution_script_sha256'] = sha(Path(__file__))
    path.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    manifest = {p.name: {'sha256': sha(p), 'bytes': p.stat().st_size} for p in OUT.iterdir() if p.is_file() and p.name != 'manifest.json'}
    (OUT / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps({'active_models': plan['active_exact_model_ids'], 'dataset_API_calls': 0}, ensure_ascii=False))


if __name__ == '__main__':
    main()
