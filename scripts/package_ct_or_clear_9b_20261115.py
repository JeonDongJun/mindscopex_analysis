"""Create local evidence archives after both frozen locked panels complete."""
import hashlib
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'results/ct_or_clear_v041_9b_causal_20261115'
RUN = BASE / 'verified_remote/run'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def secret_keys(value, trail=''):
    denied = {'access_token', 'refresh_token', 'authorization', 'api_key',
              'upload_headers', 'upload_url', 'proxy_token', 'kernel_token'}
    if isinstance(value, dict):
        for key, item in value.items():
            assert not (key.lower() in denied and item), ('Private transport field', trail + '/' + key)
            secret_keys(item, trail + '/' + key)
    elif isinstance(value, list):
        for item in value:
            secret_keys(item, trail)


def main():
    policies = []
    for panel, count in [('evaluation', 84), ('transfer', 232)]:
        complete, release = read(RUN / panel / 'complete.json'), read(RUN / panel / 'release.json')
        assert complete['baseline_cases'] == count and release['root_release'] and release['audit_release']
        assert complete['frozen_policy_sha256'] == release['frozen_policy_sha256']
        policies.append(complete['frozen_policy_sha256'])
    assert len(set(policies)) == 1
    paths = set()
    for p in RUN.rglob('*'):
        if p.is_file() and p.suffix in {'.json', '.jsonl', '.npz'}:
            paths.add(p)
    patterns = ['root_*.json', 'proposed_*.json', 'baseline_plan*.json',
                'preparation_receipt.json', 'pre_response_amendment.json',
                'initial_code_freeze_receipt.json', 'prevalidation_policy_freeze.json',
                'raw_site_*.json', 'raw_job_freeze.json', 'frozen_policy*.json',
                '*evaluation*release*.json', '*transfer*release*.json',
                'additional_transfer_lock_receipt.json', 'locked_*dataset.json',
                'recovery_restore_receipt.json']
    for pattern in patterns:
        paths.update(p for p in BASE.glob(pattern) if p.is_file())
    paths.update(p for p in (BASE / 'prevalidation_vector_bytes').rglob('*') if p.is_file())
    for p in (BASE / 'offline_summary').rglob('*'):
        if p.is_file() and 'validation_fixtures' not in p.parts and p.suffix in {'.json', '.jsonl', '.md', '.png', '.csv'}:
            paths.add(p)
    audit = ROOT / 'results/ct_or_clear_combined_audit_20261115'
    paths.update(audit.glob('qwen_*.json'))
    paths.update(p for p in audit.glob('*.py') if 'qwen' in p.name)
    paths.update(p for p in (audit / 'qwen_named_QA').rglob('*') if p.is_file())
    paths.update(p for p in (audit / 'policy_freezer_second_review').rglob('*')
                 if p.is_file() and p.suffix in {'.py', '.json', '.md'})
    code = ROOT / '_workspace/ct_or_clear_v041_9b_causal_20261115'
    for filename in ['worker_base.py', 'worker.py', 'sae_phase.py', 'official_encoder.py',
                     'SAE_catalog.json', 'baseline_plan.json', 'dataset.json',
                     'root_protocol.json', 'root_frozen_split.json']:
        paths.add(code / 'bundle' / filename)
    for filename in ['sae_phase_decode_frozen_e128.py', 'sae_phase_grammar_frozen_0345.py',
                     'recovery_validation_adapter.py']:
        paths.add(code / filename)
    for p in (ROOT / 'scripts').glob('*20261115.py'):
        if any(term in p.name for term in ['ct_or_clear_v041_9b', 'ct_or_clear_9b', 'lock_ct_or_clear_v042_transfer']):
            paths.add(p)
    paths.add(ROOT / 'scripts/build_ct_or_clear_adaptive_candidates_20261115.py')
    paths.add(ROOT / 'docs/ct_or_clear_v042_9b_interventions_20261115.md')
    paths.add(ROOT / 'docs/ct_or_clear_combined_audit_20261115.md')
    for version in ['v03', 'v041', 'v042']:
        paths.add(ROOT / f'experiments/assets/ct_or_clear_{version}_20261115/dataset.json')
    assert all(p.is_file() and p.resolve().is_relative_to(ROOT.resolve()) for p in paths)
    activations = sorted(p for p in paths if p.suffix == '.npz' and 'states' in p.parts)
    assert len(activations) == 452, ('Expected280dev+14grammar+42evaluation+116transfer states', len(activations))
    evidence = sorted(paths - set(activations))
    for path in evidence:
        if path.suffix == '.json':
            secret_keys(read(path), path.relative_to(ROOT).as_posix())
        elif path.suffix == '.jsonl':
            for line in path.read_text(encoding='utf-8').splitlines():
                secret_keys(json.loads(line), path.relative_to(ROOT).as_posix())
    receipt = {'frozen_policy_sha256': policies[0], 'local_only': True, 'archives': []}
    for label, selected in [('evidence', evidence), ('activations', activations)]:
        destination = ROOT / f'results/ct_or_clear_v042_9b_20261115_{label}.zip'
        assert not destination.exists(), 'Never overwrite a frozen archive'
        entries = [{'path': p.relative_to(ROOT).as_posix(), 'bytes': p.stat().st_size, 'sha256': sha(p)} for p in selected]
        manifest = {'scope': label, 'frozen_policy_sha256': policies[0], 'files': entries}
        with zipfile.ZipFile(destination, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
            for path in selected:
                archive.write(path, path.relative_to(ROOT).as_posix())
            archive.writestr('manifest.json', json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
        with zipfile.ZipFile(destination) as archive:
            assert archive.testzip() is None
        receipt['archives'].append({'file': destination.relative_to(ROOT).as_posix(), 'bytes': destination.stat().st_size,
                                    'sha256': sha(destination), 'source_files': len(selected)})
    (BASE / 'local_evidence_delivery_receipt.json').write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(receipt))


if __name__ == '__main__':
    main()
