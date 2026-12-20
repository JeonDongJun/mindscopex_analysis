"""Freeze a before-model numeric-class amendment; preserve V1 byte-for-byte."""
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/ct_or_clear_9b_aligned_sae_20261119'
DATA = ROOT / 'experiments/assets/ct_or_clear_workrate_balanced_v2_20261119'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def composite(value):
    return value > 1 and any(value % factor == 0 for factor in range(2, int(value ** .5) + 1))


def main():
    assert not (OUT / 'allocation_receipt.json').exists(), 'Amend only before GPU allocation'
    assert not (OUT / 'verified_remote/run/ledger.json').exists(), 'No previous model responses allowed'
    prior = OUT / 'root_protocol.json'
    assert sha(prior) == '41832dd5e3913a162941f61b38e0924a27e4a737d2496c8449c8461d3e343b21'
    dataset = json.loads((DATA / 'dataset.json').read_text(encoding='utf-8'))
    split = json.loads((DATA / 'pre_response_split.json').read_text(encoding='utf-8'))
    assert sha(DATA / 'dataset.json') == '1458d2f59b1ff9be0da7461d7c6bf4e84399a82fa3f6660b5b1d0c319c3d3785'
    assert sha(DATA / 'pre_response_split.json') == '8381f2939d82b458d4b0695d9a649bcb3cbe5ef1bc166b2f3979c1aeaf116d62'
    assert len(dataset['worlds']) == 96 and len(dataset['cases']) == 384
    assert dataset['model_calls_at_creation'] == 0
    for world in dataset['worlds']:
        for role in ('gold', 'lure'):
            value = int(world['answer_spec'][role])
            assert 10 <= value <= 99 and value % 2 == 0 and composite(value)
    scope = json.loads(prior.read_text(encoding='utf-8'))
    scope['protocol_version'] = '2-pre-model-class-balanced'
    scope['dataset_sha256'] = sha(DATA / 'dataset.json')
    scope['pre_response_split_sha256'] = sha(DATA / 'pre_response_split.json')
    scope['panel_sha256'] = {name: sha(DATA / name) for name in
                           ['discovery_dataset.json', 'calibration_dataset.json', 'locked_final_dataset.json']}
    scope['data']['group_splits'] = split['group_splits']
    scope['data']['factorial'] = 'Every context fully crosses N{2,3,4} and gold{12,14,22,24}; small rates counterbalanced. All primary C/T gold and lure values are two-digit even composite numbers. Labels/calculations can overlap across partitions; not unseen-number evaluation.'
    scope['data']['answer_class_control'] = 'Primary gold/lure share digit length, parity and composite status. CF gold equals primary lure; CF lure is two-digit in32worlds and three-digit in64. Magnitude/order remains intrinsic to omission-of-N and is stress-tested with same-syntax CF.'
    scope['data']['numeric_unique_counts'] = {'all': 48, 'discovery': 36, 'calibration': 12, 'locked_final': 24,
                                             'discovery_calibration_intersection': 0,
                                             'discovery_final_intersection': 24, 'old_numeric_overlap_worlds': 2}
    scope['SAE']['minimum_available_fit_TSP'] = 4
    scope['SAE']['initial_pool_ranking'] = ['abs_mean_residualized_coefficient_times_decoder_column_norm_desc',
                                           'sign_stability_desc', 'feature_ID_asc']
    scope['SAE']['negative_feature_support'] = 'Raw T>0 on at least50% ALL fitTSP and at least2groups; unavailable raw states contribute no observed support.'
    scope['delivery_gate']['missing_before_normalization'] = 'Tolerance uses sum of observed abs(z_before)/N_all_TSP; missing terms contribute0 only to normalization. Raw unavailable latent remains None, never an observed0. No available states means FAIL.'
    scope['final']['monitoring_basis'] = 'All7controls monitor original primary target featureIDs/order. Perturbation/control-basis IDs are separate metadata; delivery means primary-target-feature delivery under eachcontrol. Full sparse actual latents retained.'
    scope['training_and_calibration_primary_eligibility']['extra_world_priority'] = 'Extras exclude ALL nativeTSP; use only C+CF-correct nonTSP. Balance contexts globally, prefer also-T-correct within eachcontext. Do not pad with arbitrary wrong controls.'
    scope['superseded_unqueried_draft'] = {
        'root_protocol_file': prior.relative_to(ROOT).as_posix(), 'root_protocol_sha256': sha(prior),
        'dataset_sha256': '8348422aee37fd72e308253cf517036c240e8844c2731919eab528c74d048ba9',
        'preserved_unchanged': True, 'GPU_allocations_at_revision': 0, 'model_calls_at_revision': 0,
        'reason': 'All original gold{2,3,5,7} were prime while every N*gold lure was composite. Replace draft gold values before any response, not in reaction to model performance.',
        'executed_bank': 'V2 only; never count V1 as another96testedworlds.'
    }
    payload = json.dumps(scope, indent=2) + '\n'
    target = OUT / 'root_protocol_v2.json'
    if target.exists():
        assert target.read_text(encoding='utf-8') == payload, 'Refuse to overwrite frozen V2'
    else:
        target.write_text(payload, encoding='utf-8')
    print(json.dumps({'path': target.relative_to(ROOT).as_posix(), 'sha256': sha(target), 'model_calls': 0}))


if __name__ == '__main__':
    main()
