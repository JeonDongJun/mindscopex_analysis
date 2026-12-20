import copy
import json
import math
import tomllib
import zipfile

import pytest

from experiments.runners.config import validate_provenance_assets
from scripts.append_greedy_cat_norm_diagnostic_20261006 import (
    ASSET_PREFIX,
    REFERENCE,
    ROLE,
    TOLERANCE,
    audit_run,
    json_bytes,
    make_jobs,
    prepare,
    render_toml,
    save_fixed,
    sha256,
    verified_source,
)

CAT = 'known_dead_cat__trap'
IDS = [74064, 80014, 638, 24971, 32872, 67640, 25264, 24433] + list(range(100, 116))
NORMS = {'cat24': 71.737548828125, REFERENCE: 63.69748306274414,
         'cat24__leave_out_74064': 66.03997802734375,
         'cat24__leave_out_638': 69.22592163085938,
         'cat24__leave_out_24971': 67.51760864257812}


def collect(run, payloads):
    """Tiny valid archive/receipt, without any Colab or model calls."""
    artifacts = run / 'artifacts'
    artifacts.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, data in payloads.items():
        content = json_bytes(data)
        (artifacts / name).write_bytes(content)
        files[name] = {'size': len(content), 'sha256': sha256(content)}
    archive = run / 'artifacts.zip'
    with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED) as out:
        for name in payloads:
            out.write(artifacts / name, name)
    digest = sha256(archive.read_bytes())
    (run / 'collection_receipt.json').write_bytes(json_bytes({
        'scope': 'full', 'archive_sha256': digest, 'archive_bytes': archive.stat().st_size,
        'json_files': files, 'baseline_rows': len(payloads['baselines.json']),
        'intervention_rows': len(payloads['responses.json']),
    }))
    (run / 'collection_status.json').write_bytes(json_bytes({
        'status': 'collected', 'compute_status': 'validated_complete',
    }))
    (run / 'exec_status.json').write_bytes(json_bytes({
        'returncode': 0, 'failure_codes': [], 'done_marker_seen': True,
        'archive_sha256': digest,
    }))


@pytest.fixture
def source(tmp_path):
    root = tmp_path
    run = root / 'results/runs/source_decompose'
    config = {
        'run': {'name': 'source_decompose', 'job': 'sae_type_intervention'},
        'model': {'id': 'Qwen/Qwen3.5-27B', 'layer': 55},
        'sae': {'feature_bank_path': 'experiments/assets/source_bank.json',
                'repo_id': 'test-sae', 'fractions': [0.5, 1.0],
                'random_seeds': [19101, 19102, 19103]},
        'generation': {'seeds': [42], 'do_sample': False, 'num_beams': 1,
                       'system_prompt': 'Legacy exact number prompt.', 'max_new_tokens': 64},
        'probe': {'case_selection_path': 'experiments/assets/selection.json',
                  'include_numeric_controls': True, 'include_transfer_probes': True},
        'colab': {'gpu': 'G4'}, 'remote': {'source': 'archive'},
    }
    selections = {}
    for name in NORMS:
        members = IDS if name == 'cat24' else [
            fid for fid in IDS if fid != int(name.rsplit('_', 1)[1])
        ]
        selections[name] = {'source_type': name, 'parent_type': 'premise',
                            'members': [{'feature_id': fid} for fid in members]}
    bank = {'model_id': 'Qwen/Qwen3.5-27B', 'layer': 55, 'selections': selections}
    bank_path = root / config['sae']['feature_bank_path']
    bank_path.parent.mkdir(parents=True)
    bank_path.write_bytes(json_bytes(bank))
    case_ids = [CAT, 'known_dead_cat__clean'] + ['control_' + str(i) for i in range(9)]
    baselines = []
    for case_id in case_ids:
        answer = '50' if case_id == CAT else '0'
        baselines.append({'case_id': case_id, 'condition': 'trap' if case_id == CAT else 'clean',
                          'semantic_group': 'already_dead_cat', 'answer': answer,
                          'correct_answer': '0', 'evaluation_label': 'lure' if answer == '50'
                          else 'correct', 'prompt': 'Question ' + case_id,
                          'raw_text': answer + '<|im_end|>', 'seed': 42,
                          'enable_thinking': False, 'valid_complete_answer': True,
                          'input_tokens': 2, 'reasoning_tokens': 0})
    rows, groups = [], []
    for name, norm in NORMS.items():
        row = copy.deepcopy(baselines[0])
        row.update(source_type=name, arm='suppress', fraction=1.0, edit_l2=norm,
                   active_feature_count=24 if name == 'cat24' else 23,
                   answer='50' if name == REFERENCE else '0',
                   evaluation_label='lure' if name == REFERENCE else 'correct')
        rows.append(row)
        groups.append({k: row[k] for k in ['case_id', 'source_type', 'arm', 'fraction',
                                        'edit_l2', 'active_feature_count']})
        groups[-1].update(n=1, correct=int(row['evaluation_label'] == 'correct'))
    selection = {'case_ids': case_ids}
    snapshot = copy.deepcopy(config)
    snapshot.update(effective_generation_policy={'do_sample': False, 'num_beams': 1},
                    sae_operation='suppress')
    payloads = {
        'baselines.json': baselines, 'responses.json': rows,
        'group_summary.json': {'per_case': groups}, 'summary.json': {},
        'config_snapshot.json': snapshot,
        'feature_bank_source.json': {'path': config['sae']['feature_bank_path'], 'bank': bank},
        'selected_features.json': selections, 'original_cohort.json': {'pairs': []},
        'case_selection.json': {'selection': selection, 'selected_case_ids': case_ids},
        'prompt_token_ids.json': {case_id: [1, 2] for case_id in case_ids},
    }
    collect(run, payloads)
    (run / 'config.toml').write_bytes(render_toml(config))
    return root, run, payloads


def test_exact_ratios_order_counts_and_four_configs(source):
    root, run, _ = source
    data = verified_source(root, run)
    assert [d['source_type'] for d in data['diagnostics']] == [
        'cat24', 'cat24__leave_out_74064', 'cat24__leave_out_638', 'cat24__leave_out_24971',
    ]
    jobs = make_jobs(root, run)
    assert len(jobs) == 4
    for entry, expected in zip(jobs, data['diagnostics'], strict=True):
        cfg = tomllib.loads((root / entry['config']).read_text())
        source_cfg = tomllib.loads((run / 'config.toml').read_text())
        assert cfg['generation'] == source_cfg['generation']
        assert cfg['sae']['fractions'] == [NORMS[REFERENCE] / NORMS[expected['source_type']]]
        assert 0 < cfg['sae']['fractions'][0] <= 1
        assert cfg['sae']['fractions'] not in [[0.5], [1.0]]
        assert cfg['probe']['evaluation_role'] == ROLE
        assert entry['independent_target_cases'] == 1
        assert entry['independent_generalization'] is False
        assert entry['expected_total_cases'] == 11
        assert entry['analysis'][0]['argv'][-2:] == ['--audit-run', '{run_dir}']
        assert cfg['norm_diagnostic']['count_matched'] is (expected['source_type'] != 'cat24')
        receipts = validate_provenance_assets(cfg, root)
        assert set(receipts) == {'cohort', 'feature_bank', 'case_selection'}
        bank = json.loads((root / cfg['sae']['feature_bank_path']).read_bytes())
        assert list(bank['selections']) == [expected['source_type']]
    assert make_jobs(root, run) == jobs
    audit = json.loads((root / (ASSET_PREFIX + '_source_audit.json')).read_bytes())
    assert audit['new_target_response_conditions'] == 4
    assert audit['independent_target_cases'] == 1
    assert audit['post_edit_relative_norm_tolerance'] == TOLERANCE


@pytest.mark.parametrize('problem', ['missing_receipt', 'zip_changed', 'json_changed',
                                    'incomplete', 'bank_changed', 'config_changed'])
def test_unverified_or_changed_source_rejected(source, problem):
    root, run, _ = source
    if problem == 'missing_receipt':
        (run / 'collection_receipt.json').unlink()
    elif problem == 'zip_changed':
        with (run / 'artifacts.zip').open('ab') as stream:
            stream.write(b'changed')
    elif problem == 'json_changed':
        (run / 'artifacts/responses.json').write_bytes(b'[]')
    elif problem == 'incomplete':
        (run / 'collection_status.json').write_bytes(json_bytes({'status': 'pending'}))
    elif problem == 'bank_changed':
        (root / 'experiments/assets/source_bank.json').write_bytes(b'{}')
    else:
        cfg = tomllib.loads((run / 'config.toml').read_text())
        cfg['generation']['system_prompt'] = 'changed'
        (run / 'config.toml').write_bytes(render_toml(cfg))
    with pytest.raises((ValueError, FileNotFoundError)):
        make_jobs(root, run)
    assert not (root / (ASSET_PREFIX + '_source_audit.json')).exists()


@pytest.mark.parametrize('problem', ['group_disagrees', 'count_disagrees', 'unbounded',
                                    'nonfinite', 'duplicate_main', 'membership_changed'])
def test_verified_but_incomparable_source_rejected(source, problem):
    root, run, payloads = source
    if problem == 'group_disagrees':
        payloads['group_summary.json']['per_case'][0]['edit_l2'] += 1
    elif problem == 'count_disagrees':
        payloads['responses.json'][2]['active_feature_count'] = 22
        payloads['group_summary.json']['per_case'][2]['active_feature_count'] = 22
    elif problem == 'unbounded':
        payloads['responses.json'][2]['edit_l2'] = 50.0
        payloads['group_summary.json']['per_case'][2]['edit_l2'] = 50.0
    elif problem == 'nonfinite':
        payloads['responses.json'][0]['edit_l2'] = math.nan
    elif problem == 'duplicate_main':
        payloads['responses.json'].append(copy.deepcopy(payloads['responses.json'][0]))
    else:
        bank = payloads['feature_bank_source.json']['bank']
        bank['selections'][REFERENCE]['members'][0]['feature_id'] = 987654
        (root / 'experiments/assets/source_bank.json').write_bytes(json_bytes(bank))
    collect(run, payloads)
    with pytest.raises(ValueError):
        make_jobs(root, run)


def queue(source):
    root, run, _ = source
    path = root / 'queue.json'
    plan = {'deadline': '2026-10-06T23:00:00+09:00', 'session_prefix': 'diag',
            'sessions': ['diag-a'], 'jobs': [
                {'id': 'source_decompose',
                 'config': (run / 'config.toml').relative_to(root).as_posix(),
                 'timeout_seconds': 1800, 'max_attempts': 1, 'analysis': []},
            ]}
    path.write_bytes(json_bytes(plan))
    return path, plan


def test_prepare_no_queue_write_without_apply_then_idempotent_append(source):
    root, run, _ = source
    path, original_plan = queue(source)
    original_bytes = path.read_bytes()
    result = prepare(path, root=root, source_run=run)
    assert result['resulting_jobs'] == 5
    assert path.read_bytes() == original_bytes
    prepare(path, root=root, source_run=run, apply=True)
    updated = json.loads(path.read_bytes())
    assert updated['jobs'][:1] == original_plan['jobs']
    assert len(updated['jobs']) == 5
    applied_bytes = path.read_bytes()
    prepare(path, root=root, source_run=run, apply=True)
    assert path.read_bytes() == applied_bytes


def test_never_overwrites_changed_frozen_asset(source):
    root, run, _ = source
    make_jobs(root, run)
    frozen = root / (ASSET_PREFIX + '_source_audit.json')
    frozen.write_bytes(b'changed')
    with pytest.raises(ValueError, match='overwrite'):
        make_jobs(root, run)
    assert frozen.read_bytes() == b'changed'
    other = root / 'simple-fixed'
    save_fixed(other, b'original')
    with pytest.raises(ValueError):
        save_fixed(other, b'changed')


def diagnostic_run(source, *, gap=0, problem=None):
    root, source_run, source_payloads = source
    entries = make_jobs(root, source_run)
    config = tomllib.loads((root / entries[1]['config']).read_text())
    row = copy.deepcopy(source_payloads['responses.json'][2])
    row['fraction'] = config['sae']['fractions'][0]
    row['edit_l2'] = NORMS[REFERENCE] * (1 + gap)
    row['raw_text'] = '0<|im_end|>'
    bank = json.loads((root / config['sae']['feature_bank_path']).read_bytes())
    members = bank['selections'][row['source_type']]['members']
    row.update(active_features=copy.deepcopy(members), layer=55, sae_operation='suppress')
    payloads = {'config_snapshot.json': config,
                'baselines.json': copy.deepcopy(source_payloads['baselines.json']),
                'responses.json': [row],
                'prompt_token_ids.json': copy.deepcopy(source_payloads['prompt_token_ids.json']),
                'feature_bank_source.json': {'path': config['sae']['feature_bank_path'],
                                             'bank': bank},
                'identity_audit.json': {'n': 11, 'mismatches': 0,
                                        'all_cases_all_seeds': True}}
    if problem == 'prompt':
        payloads['baselines.json'][0]['prompt'] += 'changed'
    elif problem == 'token_ids':
        payloads['prompt_token_ids.json'][CAT] = [2, 1]
    elif problem == 'baseline_raw':
        payloads['baselines.json'][0]['raw_text'] = '0<|im_end|>'
    elif problem == 'generation':
        config['generation']['system_prompt'] = 'changed'
    elif problem == 'dose':
        config['norm_diagnostic']['fraction'] = 0.9
    elif problem == 'count':
        row['active_feature_count'] = 22
    elif problem == 'truncated':
        row['valid_complete_answer'] = False
        row['hit_max_tokens'] = True
    elif problem == 'reasoning':
        row['reasoning_tokens'] = 1
    elif problem == 'model':
        config['model']['id'] = 'Qwen/Qwen3.5-9B'
    elif problem == 'layer':
        config['model']['layer'] = 47
    elif problem == 'sae_repo':
        config['sae']['repo_id'] = 'wrong-sae'
    elif problem == 'operation':
        config['sae']['operation'] = 'amplify'
    elif problem == 'row_operation':
        row['sae_operation'] = 'amplify'
    elif problem == 'row_layer':
        row['layer'] = 47
    elif problem == 'bank_composition':
        bank['selections'][row['source_type']]['members'][0]['feature_id'] = 987654
    elif problem == 'active_ids':
        row['active_features'][0]['feature_id'] = 987654
    elif problem == 'duplicate_active_ids':
        row['active_features'][0] = row['active_features'][1]
    elif problem == 'identity_mismatch':
        payloads['identity_audit.json']['mismatches'] = 1
    elif problem == 'identity_incomplete':
        payloads['identity_audit.json']['n'] = 10
    run = root / 'results/runs/diagnostic_complete'
    collect(run, payloads)
    return run


def test_post_run_norm_gate_accepts_verified_actual_norm_and_identity(source):
    root, _, _ = source
    run = diagnostic_run(source, gap=0.005)
    result = audit_run(run, root)
    assert result['norm_gate_passed'] is True
    assert result['completion_gate_passed'] is True
    assert result['effect_interpretation_allowed'] is True
    assert result['count_matched_to_reference'] is True
    assert result['answer'] == '0'
    assert result['relative_norm_gap'] == pytest.approx(0.005)


@pytest.mark.parametrize('problem', ['prompt', 'token_ids', 'baseline_raw', 'generation', 'dose',
                                    'model', 'layer', 'sae_repo', 'operation', 'row_operation',
                                    'row_layer', 'bank_composition', 'active_ids',
                                    'duplicate_active_ids', 'identity_mismatch',
                                    'identity_incomplete'])
def test_post_run_identity_or_spec_change_rejects_even_verified_files(source, problem):
    root, _, _ = source
    run = diagnostic_run(source, problem=problem)
    with pytest.raises(ValueError):
        audit_run(run, root)


@pytest.mark.parametrize('gap,problem', [(0.011, None), (0, 'count'),
                                        (0, 'truncated'), (0, 'reasoning')])
def test_failed_gate_hides_outcome_and_blocks_effect_interpretation(source, gap, problem):
    root, _, _ = source
    result = audit_run(diagnostic_run(source, gap=gap, problem=problem), root)
    assert result['effect_interpretation_allowed'] is False
    assert result['answer'] is None


def set_scope(run, value):
    path = run / 'collection_receipt.json'
    receipt = json.loads(path.read_bytes())
    receipt['scope'] = value
    path.write_bytes(json_bytes(receipt))


def test_post_run_allows_complete_verified_critical_json_scope(source):
    root, _, _ = source
    run = diagnostic_run(source)
    set_scope(run, 'critical_json')
    assert audit_run(run, root)['effect_interpretation_allowed'] is True


def test_archived_source_still_requires_full_scope(source):
    root, run, _ = source
    set_scope(run, 'critical_json')
    with pytest.raises(ValueError, match='scope'):
        verified_source(root, run)


@pytest.mark.parametrize('scope', ['critical', 'unknown', '', None])
def test_post_run_rejects_unrecognized_collection_scopes(source, scope):
    root, _, _ = source
    run = diagnostic_run(source)
    set_scope(run, scope)
    with pytest.raises(ValueError, match='scope'):
        audit_run(run, root)


@pytest.mark.parametrize('missing', ['config_snapshot.json', 'baselines.json', 'responses.json',
                                    'prompt_token_ids.json', 'feature_bank_source.json',
                                    'identity_audit.json'])
def test_critical_json_scope_still_requires_every_gate_file(source, missing):
    root, _, _ = source
    run = diagnostic_run(source)
    set_scope(run, 'critical_json')
    (run / 'artifacts' / missing).unlink()
    with pytest.raises((ValueError, FileNotFoundError)):
        audit_run(run, root)
