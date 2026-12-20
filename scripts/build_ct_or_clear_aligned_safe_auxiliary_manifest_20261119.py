"""Explicit allowlist for safe, replayable execution helpers; no broad file globs."""
from pathlib import Path
import hashlib,json
R=Path(__file__).resolve().parents[1];O=R/'results/ct_or_clear_9b_aligned_sae_20261119';W=R/'_workspace/ct_or_clear_9b_aligned_sae_20261119'
def main():
    cleanup=json.loads((O/'owned_runtime_cleanup.json').read_text(encoding='utf8'))
    assert cleanup['owned_assignment_release_verified'] and not cleanup['after_owned_assignment_active']
    assert (O/'verified_remote/run/final/complete.json').exists() and (O/'transport/epoch2/final_stream_index.json').exists()
    aux=['allocate_cli.py','allocate_recovery1_cli.py','bootstrap_remote.py','collect_remote_v1.py','collect_remote_v2.py','collect_remote_v3.py','collect_remote.py',
        'extract_recovery1_remote.py','finalize_recovery1_allocation.py','recovery1_adapter.py','launch_supervised_remote.py',
        'upload_recovery1_metadata.py','readback_epoch2.py','preserve_epoch1_loss.py','record_runtime_loss.py',
        'fresh_same_kernel_supervise.py','fresh_same_kernel_supervise_refreshed.py','diagnose_contents_epoch2.py',
        'probe_current_proxy.py','refresh_current_proxy_credentials.py','record_calibration_transport_recovery.py',
        'mark_all_stages_complete.py','readback_final_epoch2.py','write_final_execution_receipt.py',
        'finalize_allocation_receipt.py','inspect_setup_remote.py','launch_stage_remote.py',
        'owned_cleanup_probe.py','poll_stage_remote.py','prefetch_selected_sae_remote.py','prepare_remote.py','probe_assignment.py',
        'readback_files.py','record_transport_amendment.py','safe_cli.py','stop_owned_cli.py','upload_stage_metadata.py']
    sources=[W/name for name in aux]
    sources += [R/'scripts'/name for name in ['prepare_ct_or_clear_aligned_stage_job_20261119.py',
        'issue_ct_or_clear_aligned_derived_GO_20261119.py','release_ct_or_clear_9b_aligned_stage_20261119.py',
        'prepare_ct_or_clear_aligned_recovery1_jobs_20261119.py',
        'issue_ct_or_clear_aligned_raw_resume1_GO_20261119.py',
        'check_ct_or_clear_aligned_native_20261119.py','build_ct_or_clear_aligned_safe_auxiliary_manifest_20261119.py']]
    names=['allocation_receipt.json','collector_transport_amendment.json','native_pure_QA.json',
        'owned_runtime_cleanup.json','owned_stop_command_receipt.json','qa_local_GO.json',
        'root_preallocation_GO.json','root_standing_stage_execution_authorization.json','initial_source_freeze_receipt.json']
    names.extend(['recovery1_allocation_receipt.json','root_recovery1_preallocation_GO.json','recovery1_restore_receipt.json',
        'proposed_recovery1_qa_job.json','root_recovery1_qa_GO.json','proposed_raw_resume1_job.json','root_raw_resume1_GO.json',
        'recovery1_qa_local_GO.json','uploaded_recovery1_setup.json','uploaded_recovery1_qa_go.json','uploaded_recovery1_resume_go.json',
        'runtime_loss_event.json','runtime_loss_probe_1.json'])
    names.extend(['derived_raw_resume1_authorization_receipt.json','calibration_transport_recovery_receipt.json',
        'current_proxy_probe.json','proxy_credential_refresh_receipt.json','all_stages_complete.json',
        'final_metadata_readback_receipt.json','final_execution_receipt.json'])
    for stage in ('qa','discovery','raw','fit_train','calibration','final'):
        names.extend([f'proposed_{stage}_job.json',f'root_{stage}_GO.json',f'derived_{stage}_authorization_receipt.json',f'uploaded_{stage}_metadata_receipt.json'])
    receipts=[O/name for name in names if (O/name).exists()]
    receipts.extend([p for p in [O/'readbacks/hardware_setup_receipt.json',O/'readbacks/runtime_start.json',
        O/'readbacks/epoch2/hardware_setup_receipt.json',O/'readbacks/epoch2/runtime_start.json',O/'readbacks/epoch2/status.json'] if p.exists()])
    receipts.extend([O/'readbacks/epoch2/final'/name for name in ('status.json','stream/index.json','run/ledger.json',
        'run/committed_npz.json','owned_stage_process.json')])
    members={}
    for p in sources+receipts:
        assert p.is_file() and 'private_' not in p.name and p.suffix in ('.py','.json')
        if p.suffix=='.json':json.loads(p.read_text(encoding='utf8'))
        members[p.relative_to(R).as_posix()]={'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'bytes':p.stat().st_size}
    historical=[{'historical_executed_path':(W/'collect_remote.py').relative_to(R).as_posix(),
        'executed_source_sha256':hashlib.sha256((W/name).read_bytes()).hexdigest(),
        'archived_source_path':(W/name).relative_to(R).as_posix()}
        for name in ('collect_remote_v1.py','collect_remote_v2.py','collect_remote_v3.py','collect_remote.py')]
    result={'explicit_safe_allowlist':members,'entries':len(members),'historical_transport_source_versions':historical,
        'exclusions':'All private_* outputs, logs, raw assignment/session/proxy/kernel credentials, .env, model and SAE caches/weights.',
        'scientific_frozen_bundle':'Use original initial_source_bundle.zip/source_manifest separately; never mutate frozen source.',
        'full_results':'Use verified_remote/run and safe transport manifests/ACK/index under independent final audit.',
        'owned_assignment_inactive_before_packaging':True}
    p=O/'safe_auxiliary_source_manifest.json';assert not p.exists()
    p.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8');print(json.dumps({'entries':len(members),'manifest_sha256':hashlib.sha256(p.read_bytes()).hexdigest()}))
if __name__=='__main__':main()
