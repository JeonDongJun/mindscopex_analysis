"""Lossless epoch2 restore packet with an explicit conservative ledger reserve.

The canonical local epoch1 evidence is never mutated. Only virtual ZIP entries
replace ledger/commit metadata; original bytes and the rationale are retained.
"""
from pathlib import Path
import hashlib
import json
import zipfile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/ct_or_clear_9b_aligned_sae_20261119'
WORK = ROOT / '_workspace/ct_or_clear_9b_aligned_sae_20261119'
REMOTE = OUT / 'verified_remote'
RUN = REMOTE / 'run'
AUDIT = ROOT / 'results/ct_or_aligned_steering_audit_20261119/v2'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def encoded(obj):
    return (json.dumps(obj, indent=2, allow_nan=False) + '\n').encode('utf-8')


def main():
    loss_path = AUDIT / 'raw_partial_loss_evidence_audit.json'
    loss = read(loss_path)
    assert loss['status'] == 'PASS_recovered_partial_raw_after_runtime_loss'
    assert loss['observed_rows'] == 750 and len(loss['missing_grid_probe_ids']) == 18
    assert digest((RUN / 'raw/results.jsonl').read_bytes()) == loss['received_prefix_sha256']
    assert read(RUN / 'ledger.json') == {'generations': 950, 'TF_forwards': 4}
    assert len((RUN / 'raw/results.jsonl').read_text(encoding='utf-8').splitlines()) == 750
    assert not (RUN / 'raw/complete.json').exists()
    assert not (RUN / 'localization/selected_sites.json').exists()
    assert not any((RUN / name).exists() for name in ('fit_train', 'calibration', 'final'))
    # Read only the immutable loss snapshot; the live latest index was empty.
    old_index = OUT / 'epoch1_loss_snapshot/transport/stream_index_history/index_0041.json'
    index = read(old_index)
    assert len(index['batches']) == 41 and index['batches'][-1]['batch_id'] == '0040_raw_complete'
    entries = {}
    for path in RUN.rglob('*'):
        if path.is_file() and path.suffix in {'.json', '.jsonl', '.npz'}:
            name = path.relative_to(REMOTE).as_posix()
            assert all(not any(char in part for char in '<>:"\\|?*') for part in Path(name).parts)
            entries[name] = path.read_bytes()
    assert 'run/ledger.json' in entries
    old_ledger = entries['run/ledger.json']
    old_committed = entries.get('run/committed_npz.json', encoded({}))
    conservative = {'generations': 968, 'TF_forwards': 4}
    # Every restored tensor is locally CRC/SHA verified, including the last25
    # whose historical ACK response was lost. This is a NEW restore commitment.
    committed = {name: {'sha256': digest(data), 'bytes': len(data)}
                 for name, data in entries.items() if name.endswith('.npz')}
    details = {
        'event': 'epoch1_loss_and_epoch2_local_restore',
        'original_allocation_start_unix': 1795100019.354435,
        'observed_ledger': {'generations': 950, 'TF_forwards': 4},
        'unrecovered_original_generation_ceiling_reserved': 18,
        'conservative_restored_ledger': conservative,
        'unrecovered_outputs_used_in_science': 0,
        'retained_raw_rows': 750, 'retained_raw_prefix_sha256': loss['received_prefix_sha256'],
        'missing_raw_probe_ids': loss['missing_grid_probe_ids'],
        'last_confirmed_epoch1_ACK': '0038_raw.ack.json',
        'last_received_epoch1_archive': '0039_raw',
        'last_received_epoch1_archive_sha256': loss['last_received_archive_sha256'],
        '0039_historical_ACK_receipt': 'unknown; not fabricated by this restore',
        'lost_epoch1_checkpoint': '0040_raw_complete; metadata only, outputs unavailable',
        'epoch2_stream': 'New empty stream namespace; old index below is provenance only.',
        'restored_NPZ_commit': 'All locally verified restored NPZs are committed on NEW backend; this is not a historical epoch1ACK.',
        'original_index_sha256': digest(old_index.read_bytes()),
        'partial_loss_audit_sha256': digest(loss_path.read_bytes()),
        'root_recovery_preallocation_GO_sha256': digest((OUT / 'root_recovery1_preallocation_GO.json').read_bytes()),
        'data_and_source_or_policy_changed': False,
        'new_model_calls_by_restore_builder': 0,
    }
    entries['run/recovery/epoch1_observed_ledger.json'] = old_ledger
    entries['run/recovery/epoch1_observed_committed_npz.json'] = old_committed
    entries['run/recovery/epoch1_stream_index_provenance_only.json'] = old_index.read_bytes()
    entries['run/recovery/epoch1_loss_reservation.json'] = encoded(details)
    entries['run/ledger.json'] = encoded(conservative)
    entries['run/committed_npz.json'] = encoded(committed)
    manifest = {name: {'sha256': digest(data), 'bytes': len(data)} for name, data in sorted(entries.items())}
    target = WORK / 'recovery1_restore_bundle.zip'
    assert not target.exists(), 'Never overwrite a recovery packet'
    with zipfile.ZipFile(target, 'w', zipfile.ZIP_DEFLATED, compresslevel=3) as archive:
        for name, data in sorted(entries.items()):
            archive.writestr(name, data)
        archive.writestr('recovery1_restore_manifest.json', encoded(manifest))
    with zipfile.ZipFile(target) as archive:
        assert archive.testzip() is None
        assert all(digest(archive.read(name)) == proof['sha256'] for name, proof in manifest.items())
    manifest_path = OUT / 'recovery1_restore_manifest.json'
    assert not manifest_path.exists()
    manifest_path.write_bytes(encoded(manifest))
    receipt = {**details, 'restore_packet_file': target.relative_to(ROOT).as_posix(),
               'restore_packet_sha256': digest(target.read_bytes()), 'restore_packet_bytes': target.stat().st_size,
               'restore_manifest_sha256': digest(encoded(manifest)), 'payload_files': len(entries),
               'original_canonical_ledger_still_950_4': read(RUN / 'ledger.json') == {'generations': 950, 'TF_forwards': 4},
               'calibration_and_final_inputs_in_packet': 0}
    receipt_path = OUT / 'recovery1_restore_receipt.json'
    assert not receipt_path.exists()
    receipt_path.write_bytes(encoded(receipt))
    print(json.dumps({key: receipt[key] for key in ['restore_packet_file', 'restore_packet_sha256',
                     'restore_packet_bytes', 'restore_manifest_sha256', 'payload_files',
                     'original_canonical_ledger_still_950_4', 'calibration_and_final_inputs_in_packet']}))


if __name__ == '__main__':
    main()
