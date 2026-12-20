"""Prepare V2 discovery-only plan; freeze source bundle only with --freeze.

Allocation-time job/GO/runtime-start metadata are a later separately audited
packet. The immutable source manifest excludes itself and baseline_plan.json
to avoid circular hashes. Every executable job binds the complete plan SHA.
"""
from pathlib import Path
import argparse
import copy
import hashlib
import json
import shutil
import zipfile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/ct_or_clear_9b_aligned_sae_20261119'
WORK = ROOT / '_workspace/ct_or_clear_9b_aligned_sae_20261119'
BUNDLE = WORK / 'bundle'
DATA = ROOT / 'experiments/assets/ct_or_clear_workrate_balanced_v2_20261119'
SOURCE_NAMES = ['native_base.py', 'aligned_native.py', 'official_encoder.py', 'aligned_selection.py',
                'sae_tools.py', 'common.py', 'stage_one.py', 'stage_two.py', 'panel_stages.py',
                'worker.py', 'SAE_catalog.json', 'root_protocol_v2.json', 'discovery_dataset.json']


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path, value):
    payload = json.dumps(value, indent=2, allow_nan=False) + '\n'
    if path.exists():
        assert path.read_text(encoding='utf-8') == payload, ('Refuse to overwrite', str(path))
    else:
        path.write_text(payload, encoding='utf-8')


def prepare(freeze=False):
    OUT.mkdir(parents=True, exist_ok=True)
    BUNDLE.mkdir(parents=True, exist_ok=True)
    proto = OUT / 'root_protocol_v2.json'
    assert sha(proto) == '4c61a7ee93c4e005e46fc7d949356e34a5ced86bb1b3dd6eb7109763fd104112'
    protocol = read(proto)
    assert sha(DATA / 'dataset.json') == protocol['dataset_sha256']
    discovery = DATA / 'discovery_dataset.json'
    assert sha(discovery) == protocol['panel_sha256']['discovery_dataset.json']
    assert len(read(discovery)['cases']) == 192
    for src in [proto, discovery]:
        dst = BUNDLE / src.name
        if dst.exists():
            assert dst.read_bytes() == src.read_bytes(), ('Source copy already differs', dst.name)
        else:
            shutil.copyfile(src, dst)
    assert not any((BUNDLE / name).exists() for name in ['dataset.json', 'calibration_dataset.json',
                                                       'locked_final_dataset.json', 'final_dataset.json'])
    old = read(ROOT / '_workspace/ct_or_clear_9b_small_steering_20261116/bundle/baseline_plan.json')
    keys = ['models', 'system', 'model_order', 'thinking', 'sampling', 'dtype',
            'CPU_offload', 'TF32', 'max_new_tokens', 'software']
    plan = {key: copy.deepcopy(old[key]) for key in keys}
    plan.update(study='Qwen9B aligned-position SAE experiment, V2 class-balanced 2026-11-19',
                date='2026-11-19', schema_version='aligned_v2_1',
                root_protocol_file='root_protocol_v2.json', root_protocol_sha256=sha(proto),
                source_manifest_file='source_manifest.json', source_manifest_sha256=None,
                initial_dataset_file='discovery_dataset.json', initial_dataset_sha256=sha(discovery),
                dataset_master_sha256=protocol['dataset_sha256'],
                panel_sha256=protocol['panel_sha256'], pre_response_split_sha256=protocol['pre_response_split_sha256'],
                reasoning_OFF='enable_thinking=False; no internal-reasoning-token telemetry assumed',
                weights_frozen=True, secondary_extensions=False,
                source_SAE_catalog_sha256=sha(BUNDLE / 'SAE_catalog.json'),
                SAE_model_mismatch='All official9B SAEs target Qwen3.5-9B-Base; analyzed model is Qwen3.5-9B.',
                locations=['workforce_fact_end', 'prompt_end', 'first_answer_content_prediction'],
                capture='All32 actual postblock BF16 states and per-location availability; no fabricated missing states.',
                stage_names=['qa', 'discovery', 'raw', 'fit_train', 'calibration', 'final'],
                root_budget=protocol['budgets'],
                planned_primary_upper_bound=3304,
                permitted_optional_old_reference_upper_bound=3696,
                final_controls=protocol['final']['controls'],
                initial_feature_pool_ranking=protocol['SAE']['initial_pool_ranking'],
                source_manifest_excludes_self_and_plan=True,
                complete_plan_SHA_mandatory_in_every_job_and_GO=True,
                portable_trace_names='SHA256(original record_tag).npz; original tag in event metadata')
    write(OUT / 'proposed_baseline_plan.json', plan)
    if not freeze:
        print(json.dumps({'status': 'PLAN_DRAFT_ONLY', 'new_GPU_allocations': 0, 'model_calls': 0,
                          'source_manifest_pending': True, 'V2_only': True}))
        return
    assert not (OUT / 'initial_source_freeze_receipt.json').exists(), 'Source bundle already frozen'
    assert not (OUT / 'allocation_receipt.json').exists(), 'Freeze sources before allocation'
    manifest = {}
    for name in SOURCE_NAMES:
        path = BUNDLE / name
        assert path.is_file(), name
        assert not any(char in name for char in '<>:"/\\|?*')
        if path.suffix == '.py':
            compile(path.read_text(encoding='utf-8'), name, 'exec')
        manifest[name] = {'sha256': sha(path), 'bytes': path.stat().st_size}
    assert manifest['aligned_selection.py']['sha256'] == 'a7994f92bcc2b2f1e30a30b9efd284fc18554ad5469b83ee633531e6ae1bd1db'
    write(BUNDLE / 'source_manifest.json', manifest)
    plan['source_manifest_sha256'] = sha(BUNDLE / 'source_manifest.json')
    write(BUNDLE / 'baseline_plan.json', plan)
    target = WORK / 'initial_source_bundle.zip'
    assert not target.exists(), 'Do not overwrite source bundle'
    members = SOURCE_NAMES + ['source_manifest.json', 'baseline_plan.json']
    with zipfile.ZipFile(target, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name in members:
            archive.write(BUNDLE / name, name)
    with zipfile.ZipFile(target) as archive:
        assert archive.testzip() is None and set(archive.namelist()) == set(members)
        assert all(archive.read(name) == (BUNDLE / name).read_bytes() for name in members)
    receipt = {'status': 'SOURCE_FROZEN_NOT_EXECUTION_RELEASE', 'root_protocol_sha256': sha(proto),
               'source_manifest_sha256': sha(BUNDLE / 'source_manifest.json'),
               'plan_sha256': sha(BUNDLE / 'baseline_plan.json'),
               'worker_sha256': sha(BUNDLE / 'worker.py'), 'bundle_sha256': sha(target),
               'bundle_bytes': target.stat().st_size, 'source_manifest': manifest,
               'bundle_members': members, 'discovery_inputs': 192, 'calibration_inputs': 0,
               'final_inputs': 0, 'new_GPU_allocations': 0, 'model_calls': 0,
               'allocation_time_job_packet': 'Separate SHA-bound metadata only after audited preallocation release.'}
    write(OUT / 'initial_source_freeze_receipt.json', receipt)
    print(json.dumps({key: value for key, value in receipt.items() if key not in ['source_manifest', 'bundle_members']}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--freeze', action='store_true')
    prepare(parser.parse_args().freeze)
