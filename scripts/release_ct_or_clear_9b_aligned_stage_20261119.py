"""Bind a root-authorized stage GO to independently audited immutable bytes."""
from pathlib import Path
import argparse
import hashlib
import json
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/ct_or_clear_9b_aligned_sae_20261119'
BUNDLE = ROOT / '_workspace/ct_or_clear_9b_aligned_sae_20261119/bundle'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['qa', 'discovery', 'raw', 'fit_train', 'calibration', 'final'])
    parser.add_argument('--audit', required=True)
    parser.add_argument('--issuer', default='root')
    args = parser.parse_args()
    audit_path = (ROOT / args.audit).resolve()
    assert audit_path.is_relative_to(ROOT.resolve())
    audit = read(audit_path)
    job_path = OUT / f'proposed_{args.stage}_job.json'
    job = read(job_path)
    assert job['stage'] == args.stage and audit['audit_release'] is True
    assert audit['stage'] in (args.stage, args.stage + '_only')
    assert sha(job_path) == audit['job_sha256']
    receipt = read(OUT / 'initial_source_freeze_receipt.json')
    for key, path in [('plan_sha256', BUNDLE / 'baseline_plan.json'),
                      ('source_manifest_sha256', BUNDLE / 'source_manifest.json'),
                      ('root_protocol_sha256', BUNDLE / 'root_protocol_v2.json')]:
        assert sha(path) == receipt[key] == job[key] == audit[key]
    assert sha(BUNDLE / 'worker.py') == receipt['worker_sha256'] == job['code_sha256']
    for name, proof in read(BUNDLE / 'source_manifest.json').items():
        path = BUNDLE / name
        assert sha(path) == proof['sha256'] and path.stat().st_size == proof['bytes']
    allocation = read(OUT / 'allocation_receipt.json')
    epoch = allocation['conservative_allocation_start_unix']
    assert job['original_allocation_start_unix'] == epoch
    assert 0 <= time.time() - epoch < 14400
    assert job['expected_ledger']['generations'] + job['maximum_new_generations'] <= 4000
    if args.stage == 'qa':
        assert job['expected_ledger'] == {'generations': 0, 'TF_forwards': 0}
        assert job['maximum_new_generations'] == 8 and job['maximum_new_TF_forwards'] == 4
    else:
        assert read(OUT / 'verified_remote/run/ledger.json') == job['expected_ledger']
    payload = {'root_release': True, 'audit_release': True, 'stage': args.stage,
               'job_sha256': sha(job_path), 'plan_sha256': job['plan_sha256'],
               'source_manifest_sha256': job['source_manifest_sha256'],
               'root_protocol_sha256': job['root_protocol_sha256'],
               'audit_release_file': audit_path.relative_to(ROOT).as_posix(),
               'audit_release_sha256': sha(audit_path),
               'source_freeze_receipt_sha256': sha(OUT / 'initial_source_freeze_receipt.json'),
               'original_allocation_start_unix': epoch, 'expected_ledger': job['expected_ledger'],
               'maximum_new_generations': job['maximum_new_generations'],
               'issuer': args.issuer,
               'root_authorization': 'Explicit user-requested1119study and rootV2frozen scope; this is an internal stage metadata release.',
               'new_user_permission_requested': False,
               'scope': 'Only this exact stage/job; no clock reset, extra model/grid, final retuning or external rawarchive publication.'}
    target = OUT / f'root_{args.stage}_GO.json'
    text = json.dumps(payload, indent=2) + '\n'
    if target.exists():
        assert target.read_text(encoding='utf-8') == text
    else:
        target.write_text(text, encoding='utf-8')
    print(json.dumps({'path': target.relative_to(ROOT).as_posix(), 'sha256': sha(target),
                      'stage': args.stage, 'model_calls_by_this_script': 0}))


if __name__ == '__main__':
    main()
