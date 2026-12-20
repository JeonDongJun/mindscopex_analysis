"""Package completed local experiment evidence, excluding private transport."""
import hashlib
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/ct_or_clear_9b_small_steering_20261116'
AUDIT = ROOT / 'results/ct_or_clear_small_steering_audit_20261116'
WORK = ROOT / '_workspace/ct_or_clear_9b_small_steering_20261116/bundle'
RUN = OUT / 'verified_remote/run'
OLD = ROOT / 'results/ct_or_clear_v041_9b_causal_20261115/verified_remote'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_private(value, path):
    denied = {'access_token', 'refresh_token', 'authorization', 'api_key', 'upload_headers',
              'upload_url', 'proxy_token', 'kernel_token', 'cookie', 'cookies'}
    if isinstance(value, dict):
        for key, item in value.items():
            assert not (key.casefold() in denied and item), ('Private field in evidence', path, key)
            check_private(item, path)
    elif isinstance(value, list):
        for item in value:
            check_private(item, path)


def main():
    complete = read(RUN / 'final/complete.json')
    job, go = read(RUN / 'configs/final/job.json'), read(RUN / 'configs/final/GO.json')
    assert go['root_release'] and go['audit_release'] and go['policy_freeze_verified']
    assert complete['frozen_policy_sha256'] == job['frozen_policy_sha256']
    assert complete['ledger']['generations'] == 1534 and complete['ledger']['TF_forwards'] == 0
    cleanup = read(OUT / 'owned_runtime_cleanup.json')
    assert cleanup['owned_assignment_release_verified']
    paths = set(p for p in RUN.rglob('*') if p.is_file() and p.suffix in {'.json', '.jsonl', '.npz'})
    paths.update(OUT / 'verified_remote' / name for name in ['model_receipt_9b.json', 'runtime_start.json'])
    prefixes = ('root_', 'proposed_', 'development_policy_', 'frozen_final_', 'gate_synthetic_',
                'initial_freeze_', 'preparation_', 'execution_manifest', 'calibration_job_freeze_',
                'final_job_freeze_', 'qa_local_', 'runtime_QA_local_', 'fresh_calibration_',
                'locked_fresh_', 'owned_runtime_cleanup', 'allocation_receipt', 'executed_source',
                'final_execution_receipt', 'owned_assignment_absence_probe_')
    paths.update(p for p in OUT.glob('*.json') if p.name.startswith(prefixes))
    paths.add(OUT / 'postflight_readonly_probe_source.py')
    paths.add(OUT / 'notion_delivery_receipt.json')
    paths.update(WORK.parent / name for name in ['record_assignment_absence.py', 'owned_runtime_cleanup.py'])
    paths.update(p for p in (OUT / 'offline_summary').rglob('*') if p.is_file()
                 and not any('cache' in part or 'fixture' in part for part in p.relative_to(OUT).parts)
                 and p.suffix in {'.json', '.jsonl', '.md', '.csv', '.png'})
    # Include only the three reviewed execution bundles and their actual members.
    # Transport helpers and connection/session credentials are outside this allowlist.
    for name in ['initial_bundle.zip', 'calibration_bundle.zip', 'final_bundle.zip']:
        archive_path = WORK.parent / name
        paths.add(archive_path)
        with zipfile.ZipFile(archive_path) as archive:
            assert archive.testzip() is None
            for member in archive.namelist():
                assert not member.startswith(('/', '\\')) and '..' not in Path(member).parts
                member_path = WORK / member
                assert archive.read(member) == member_path.read_bytes()
                paths.add(member_path)
    transport = OUT / 'transport'
    safe_transport = read(AUDIT / 'safe_transport_dependency_manifest.json')
    assert safe_transport['snapshots'] == safe_transport['ACKs'] == 73
    for proof in safe_transport['files']:
        path = ROOT / proof['path']
        assert path.resolve().is_relative_to(transport.resolve())
        assert path.suffix in {'.json', '.jsonl'}
        assert path.stat().st_size == proof['bytes'] and sha(path) == proof['sha256']
        paths.add(path)
    paths.update(p for p in (ROOT / 'scripts').glob('*20261116.py')
                 if any(word in p.name for word in ['small', 'workrate']))
    paths.update(p for p in (ROOT / 'experiments/assets/ct_or_clear_workrate_transfer_20261116').rglob('*')
                 if p.is_file() and p.suffix in {'.json', '.md'})
    paths.update(p for p in AUDIT.glob('*.json') if 'archive' not in p.name and 'package' not in p.name)
    snapshot = AUDIT / 'frozen_snapshot'
    assert snapshot.exists(), 'Freeze audit source and receipts before packaging'
    paths.update(p for p in snapshot.rglob('*') if p.is_file() and p.suffix in {'.py', '.json', '.md'})
    for filename in ['ct_or_clear_9b_small_steering_20261116.md',
                     'ct_or_clear_small_steering_audit_20261116.md',
                     'ct_or_clear_workrate_transfer_20261116.md']:
        paths.add(ROOT / 'docs' / filename)
    # Small immutable prior dependencies make offline template/replica/bit checks self-contained.
    paths.update(OLD / 'run/baseline' / name for name in ['baseline.jsonl', 'prompts.json'])
    prior = OLD / 'run/sae_fit/work_rate_9b_k50_L31_prompt_end_continuation'
    paths.update(prior / name for name in ['causal_ranked_natural_actual_diagnostics.jsonl',
                                         'causal_ranked_4.npz', 'coefficient_contrasts.npz', 'fixed_raw_contrast.npz'])
    baseline_rows = [json.loads(line) for line in (OLD / 'run/baseline/baseline.jsonl').read_text().splitlines()]
    oldqa = next(row for row in baseline_rows if row['world_id'] == 'ctclear03_work_rate_g4_06' and row['role'] == 'control')
    paths.add(OLD / oldqa['state_file'])
    paths.add(ROOT / 'experiments/assets/ct_or_clear_v03_20261115/dataset.json')
    for version in ['v04', 'v041', 'v042']:
        paths.add(ROOT / f'experiments/assets/ct_or_clear_{version}_20261115/dataset.json')
    prior_bundle = ROOT / '_workspace/ct_or_clear_v041_9b_causal_20261115/bundle'
    paths.update(prior_bundle / name for name in ['SAE_catalog.json', 'dataset.json'])
    paths.add(OLD.parent / 'baseline_plan.json')
    paths.add(ROOT / 'scripts/build_ct_or_clear_adaptive_candidates_20261115.py')
    paths.add(ROOT / 'scripts/prepare_ct_or_clear_v041_9b_20261115.py')
    for path in paths:
        assert path.is_file() and path.resolve().is_relative_to(ROOT.resolve()), str(path)
        if path.suffix == '.json':
            check_private(read(path), str(path.relative_to(ROOT)))
        elif path.suffix == '.jsonl':
            for line in path.read_text(encoding='utf-8').splitlines():
                check_private(json.loads(line), str(path.relative_to(ROOT)))
    entries = [{'path': p.relative_to(ROOT).as_posix(), 'bytes': p.stat().st_size, 'sha256': sha(p)} for p in sorted(paths)]
    manifest = {'study': 'work-rate fixed-four-feature 20261116', 'final_policy_sha256': job['frozen_policy_sha256'],
                'private_transport_and_model_weights_excluded': True, 'files': entries}
    target = ROOT / 'results/ct_or_clear_9b_small_steering_20261116_evidence.zip'
    assert not target.exists(), 'Refuse to overwrite frozen delivery'
    with zipfile.ZipFile(target, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(paths):
            archive.write(path, path.relative_to(ROOT).as_posix())
        archive.writestr('manifest.json', json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
        archive.writestr('README_REPLAY.md', '''# Local evidence, 2026-11-16--17

Extract into an empty directory, preserving paths. No model weights, credentials,
connection URLs, or raw transport readbacks are included. This archive was not
uploaded to an external service. JSON/JSONL files preserve actual English items
and model responses. manifest.json binds all payload bytes by SHA256.

Use Python with numpy for offline evidence checks. See
results/ct_or_clear_small_steering_audit_20261116/frozen_snapshot/ for frozen
audit source, exact hashes and replay instructions. The script under scripts/
resolves the extracted root correctly. It accepts --output-dir to keep new audit
outputs separate from the frozen receipts. No replay command calls a model.

The initial, calibration and final launch bundles and all 73 safe checkpoint
snapshots/ACKs are included for chronology and payload verification. Old source
items, baseline responses, one QA state and fixed-vector prerequisites are also
included. Full historical evidence ZIPs are intentionally not duplicated.
The immutable action additionally requires previously delivered historical
ZIPs at their original paths; exact SHA256 expectations are in the audit source
OLD_HASHES and protected_artifacts_audit.json. The resources action supports
--skip-upstream-protected to recompute the current study without those ZIPs,
explicitly skipping the historical-archive nonmodification claim. The current
study's response/selection/source checks are self-contained.

The fresh60-world probe is NOT an addition to CT-OR Clear v0.4.2-dev219.
Main policy is identity; the final nonzero policy is diagnostic only.
''')
    with zipfile.ZipFile(target) as archive:
        assert archive.testzip() is None
    receipt = {'file': target.relative_to(ROOT).as_posix(), 'bytes': target.stat().st_size,
               'sha256': sha(target), 'payload_files': len(paths), 'local_only': True,
               'frozen_policy_sha256': job['frozen_policy_sha256']}
    (OUT / 'evidence_delivery_receipt.json').write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(receipt))


if __name__ == '__main__':
    main()
