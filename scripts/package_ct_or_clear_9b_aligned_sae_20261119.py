"""Package completed local V2 evidence; never upload or include private transport.

Run only after final completion, owned-assignment cleanup, reporter freeze and
independent audit snapshot. An independent archive audit is written afterwards
outside the ZIP to avoid circular hashes.
"""
from pathlib import Path
import hashlib
import json
import zipfile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/ct_or_clear_9b_aligned_sae_20261119'
WORK = ROOT / '_workspace/ct_or_clear_9b_aligned_sae_20261119'
RUN = OUT / 'verified_remote/run'
AUDIT = ROOT / 'results/ct_or_aligned_steering_audit_20261119/v2'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_private(obj, path):
    denied = {'access_token', 'refresh_token', 'authorization', 'api_key', 'upload_url',
              'upload_headers', 'proxy_token', 'kernel_token', 'cookie', 'cookies'}
    if isinstance(obj, dict):
        for key, value in obj.items():
            assert not (key.casefold() in denied and value), ('Nonempty private field', str(path), key)
            check_private(value, path)
    elif isinstance(obj, list):
        for value in obj:
            check_private(value, path)


def add_manifest(paths, filename):
    value = read(filename)
    if 'files' in value:
        files = value['files']
    else:
        allowlist = value['explicit_safe_allowlist']
        assert isinstance(allowlist, dict) and len(allowlist) == value['entries']
        files = [{'path': name, **metadata} for name, metadata in allowlist.items()]
    assert isinstance(files, list)
    for item in files:
        path = (ROOT / item['path'].replace('\\', '/')).resolve()
        assert path.is_relative_to(ROOT.resolve()), item['path']
        assert path.is_file() and path.stat().st_size == item['bytes'] and sha(path) == item['sha256']
        paths.add(path)
    paths.add(filename)


def main():
    assert read(OUT / 'root_protocol_v2.json')['dataset_sha256'] == '1458d2f59b1ff9be0da7461d7c6bf4e84399a82fa3f6660b5b1d0c319c3d3785'
    for stage in ['qa', 'discovery', 'raw', 'fit_train', 'calibration', 'final']:
        assert (RUN / stage / 'complete.json').is_file(), ('Incomplete phase', stage)
    ledger = read(RUN / 'ledger.json')
    assert ledger == read(RUN / 'final/complete.json')['ledger']
    assert ledger['generations'] <= 4000 and ledger['TF_forwards'] <= 12000
    observed = 0
    for path in RUN.rglob('*.jsonl'):
        for line in path.read_text(encoding='utf-8').splitlines():
            if line.strip() and 'generated_ids' in json.loads(line):
                observed += 1
    reservation_file = RUN / 'recovery/epoch1_loss_reservation.json'
    reserved = read(reservation_file)['unrecovered_original_generation_ceiling_reserved'] if reservation_file.exists() else 0
    assert observed + reserved == ledger['generations'], 'Do not mislabel reserved/unobserved calls as recovered responses'
    resource = read(AUDIT / 'final_resource_and_transport_audit.json')
    assert resource['status'].startswith('PASS')
    cleanup = read(OUT / 'owned_runtime_cleanup.json')
    assert cleanup['owned_assignment_release_verified'] and not cleanup['after_owned_assignment_active']
    summary = read(OUT / 'offline_summary/summary.json')
    assert summary['status'] == 'complete'
    snapshot = AUDIT / 'frozen_snapshot'
    assert (snapshot / 'manifest.json').is_file(), 'Audit source/receipts must be frozen'
    paths = {p for p in RUN.rglob('*') if p.is_file() and p.suffix in {'.json', '.jsonl', '.npz'}}
    paths.update(p for p in (OUT / 'verified_remote').glob('*.json') if p.name in
                 ['model_receipt_9b.json', 'runtime_start.json', 'hardware_setup_receipt.json'])
    prefixes = ('root_', 'initial_source_', 'allocation_receipt', 'selection_helper_QA',
                'native_pure_QA', 'derived_', 'owned_runtime_cleanup', 'owned_assignment_absence_probe_',
                'final_execution_', 'execution_receipt', 'notion_delivery_', 'recovery1_', 'runtime_loss_event')
    paths.update(p for p in OUT.glob('*.json') if p.name.startswith(prefixes)
                 and p.name != 'root_handoff_state.json')
    paths.update(OUT.glob('proposed_*_job.json'))
    paths.update(p for p in (OUT / 'offline_summary').rglob('*') if p.is_file()
                 and p.suffix in {'.json', '.jsonl', '.md', '.csv', '.png', '.svg'}
                 and not any('cache' in part or 'fixture' in part for part in p.relative_to(OUT).parts))
    bundle = WORK / 'bundle'
    source_members = read(bundle / 'source_manifest.json')
    paths.update(bundle / name for name in source_members)
    paths.update(bundle / name for name in ['source_manifest.json', 'baseline_plan.json'])
    paths.add(WORK / 'initial_source_bundle.zip')
    if (WORK / 'notion_completed_report_payload.json').exists():
        paths.add(WORK / 'notion_completed_report_payload.json')
    # Preserve the exact separately audited restore packet, including the
    # explicit18-call uncertainty reservation and old metadata originals.
    if (WORK / 'recovery1_restore_bundle.zip').exists():
        paths.add(WORK / 'recovery1_restore_bundle.zip')
    # Exact safe allowlists come from the runtime operator and independent auditor.
    # Never infer safety from a broad transport/workspace directory traversal.
    add_manifest(paths, OUT / 'safe_auxiliary_source_manifest.json')
    add_manifest(paths, AUDIT / 'safe_transport_dependency_manifest.json')
    for bank in ['ct_or_clear_workrate_balanced_20261119', 'ct_or_clear_workrate_balanced_v2_20261119']:
        paths.update(p for p in (ROOT / 'experiments/assets' / bank).rglob('*')
                     if p.is_file() and p.suffix in {'.json', '.md'})
    paths.update(p for p in snapshot.rglob('*') if p.is_file() and p.suffix in {'.json', '.py', '.md', '.txt'})
    paths.update(p for p in AUDIT.glob('*.json') if 'archive' not in p.name and 'package' not in p.name)
    paths.update(p for p in (ROOT / 'scripts').glob('*20261119.py')
                 if ('aligned' in p.name or 'workrate_balanced' in p.name) and 'archive' not in p.name)
    for name in ['ct_or_clear_9b_aligned_sae_20261119.md', 'ct_or_clear_aligned_sae_plan_20261119.md',
                 'ct_or_clear_workrate_balanced_20261119.md', 'ct_or_clear_workrate_balanced_v2_20261119.md']:
        paths.add(ROOT / 'docs' / name)
    # Small historical source dependencies only, not the historical weight/state ZIPs.
    for name in ['build_ct_or_clear_adaptive_candidates_20261115.py', 'prepare_ct_or_clear_v041_9b_20261115.py']:
        paths.add(ROOT / 'scripts' / name)
    for name in ['ct_or_clear_v03_20261115', 'ct_or_clear_v042_20261115', 'ct_or_clear_workrate_transfer_20261116']:
        paths.add(ROOT / 'experiments/assets' / name / 'dataset.json')
    paths.add(ROOT / '_workspace/ct_or_clear_9b_small_steering_20261116/bundle/baseline_plan.json')
    normalized = {path.resolve() for path in paths}
    for path in normalized:
        assert path.is_file() and path.is_relative_to(ROOT.resolve()), str(path)
        rel = path.relative_to(ROOT)
        assert not any(part.startswith('private_') or part in ('private_model', 'sae_cache') for part in rel.parts)
        assert path.suffix not in {'.pt', '.safetensors', '.stdout', '.stderr', '.log'}
        assert all(not any(char in part for char in '<>:"\\|?*') for part in rel.parts), ('Nonportable path', str(rel))
        if path.suffix == '.json':
            check_private(read(path), rel)
        elif path.suffix == '.jsonl':
            for line in path.read_text(encoding='utf-8').splitlines():
                if line.strip():
                    check_private(json.loads(line), rel)
    entries = [{'path': path.relative_to(ROOT).as_posix(), 'bytes': path.stat().st_size,
                'sha256': sha(path)} for path in sorted(normalized)]
    manifest = {'study': 'Qwen9B aligned-position SAE V2 20261119', 'root_protocol_sha256': sha(OUT / 'root_protocol_v2.json'),
                'conservative_usage_ledger': ledger, 'observed_model_responses': observed,
                'unobserved_original_generation_reservation': reserved,
                'payload_files': len(entries), 'private_transport_and_weights_excluded': True,
                'local_only': True, 'files': entries}
    target = ROOT / 'results/ct_or_clear_9b_aligned_sae_20261119_evidence.zip'
    assert not target.exists(), 'Refuse to overwrite frozen delivery'
    with zipfile.ZipFile(target, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(normalized):
            archive.write(path, path.relative_to(ROOT).as_posix())
        archive.writestr('manifest.json', json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
        archive.writestr('README_REPLAY.md', '''# Location-aligned SAE evidence, 2026-11-19--20

This is local research evidence, not an external upload. Preserve relative
paths when extracting. On Windows use a short root such as D:/dev/colab/_r19
to avoid MAX_PATH with nested checkpoint evidence. No authentication material,
raw CLI transport output, model weights, or SAE weight caches are included.

manifest.json binds every payload by byte count and SHA256. Actual English
questions/responses and BF16 state bits are preserved. Main and predefined
diagnostic policies have separate labels. Raw C donors are privileged oracle
diagnostics; heldout steering vectors use only frozen discovery-derived data.

See results/ct_or_aligned_steering_audit_20261119/v2/frozen_snapshot/ for exact
CPU replay entrypoints, pinned audit hashes and commands. They run no LLM or SAE.
Use a separate replay output directory so frozen receipts remain unchanged.
Historical pre-exposure launch proofs are not new execution permissions.

Only V2 is the executed96-world bank. V1 was superseded before any model call
to remove the prime/composite output-class confound; its files are provenance,
not another96 tested worlds. The formal frontier-qualified219-world dataset
is unchanged. Final contexts are new but numeric calculations overlap training.

Full historical evidence ZIPs are intentionally not duplicated. If an optional
upstream-protected hash check needs those ZIPs, follow the audit README's explicit
skip mode or provide the previously delivered files. Skipping is not a PASS of
the omitted historical-archive check. Current-study evidence is included.
''')
    with zipfile.ZipFile(target) as archive:
        assert archive.testzip() is None
    receipt = {'file': target.relative_to(ROOT).as_posix(), 'bytes': target.stat().st_size,
               'sha256': sha(target), 'payload_files': len(entries), 'local_only': True,
               'conservative_usage_ledger': ledger, 'observed_model_responses': observed,
               'unobserved_original_generation_reservation': reserved}
    (OUT / 'evidence_delivery_receipt.json').write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(receipt))


if __name__ == '__main__':
    main()
