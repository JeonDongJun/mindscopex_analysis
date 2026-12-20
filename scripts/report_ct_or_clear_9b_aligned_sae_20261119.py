"""Read-only evidence report for the 2026-11-19 aligned-site Qwen9B study.

No model or SAE is instantiated, no API is called, and no policy is selected.
Calibration/final outputs may only be opened after their actual completion and
saved root/audit, code, input and frozen-policy hash gates pass.  This source is
independent of the immutable 1116 reporter.
"""
from __future__ import annotations

import argparse
import ast
import collections
from datetime import datetime, timedelta, timezone
from fractions import Fraction
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'results/ct_or_clear_9b_aligned_sae_20261119'
WORK = ROOT / '_workspace/ct_or_clear_9b_aligned_sae_20261119'
DATASET = ROOT / 'experiments/assets/ct_or_clear_workrate_balanced_v2_20261119/dataset.json'
DATASET_SHA = '1458d2f59b1ff9be0da7461d7c6bf4e84399a82fa3f6660b5b1d0c319c3d3785'
SUPERSEDED_V1_PROTOCOL_SHA = '41832dd5e3913a162941f61b38e0924a27e4a737d2496c8449c8461d3e343b21'
PROTOCOL_SHA = '4c61a7ee93c4e005e46fc7d949356e34a5ced86bb1b3dd6eb7109763fd104112'
PLAN_SHA = 'bddacdf93eaf26876803e1caf5d1571f1670179253048e9558a8774eadd384ed'
MANIFEST_SHA = 'be3dfc4608983dd30d54735e15b2a197392b867c68ce562362fe1b9b664ad06e'
WORKER_SHA = '464c7c254af38c276f30750a8417c37f1f3a58d2ca4d8f4c01fc72b75ba164b4'
RECOVERY_REQUIRED = True
RECOVERY_BINDING = {
    'adapter_sha256': 'a9ff84a9603e64f37e3da0eb288343a12799fe8bc185e56d82a2a62c0df02e8b',
    'qa_job_sha256': '8689dd90783b4a05cf8b2200e7cabbe9b0595527040853de4195a4f2402248ad',
    'qa_GO_sha256': '0663dabc39f0864475fe9b010515e416ff371c01edf13aa6f90346fee26bb2c7',
    'resume_job_sha256': 'dc5abc76cc09fa06722999cf48589c038c436df27792b12e2f7c9ca8ac50766c',
    'resume_GO_sha256': '1466420cf4696a6d25eaf2bb275fa34eb3edd5912ee3c0ed19ebf9b68b60fa9a',
    'restore_manifest_sha256': '0926918d51c67cf6758253a2850f498c81a8e99982463a478f9e87dc7f63038a',
    'restore_receipt_sha256': '1d98561899f72db19f9e2fe2c83ed83faf6a1ed18c9bfe4d670c43b7b2ddbec2',
    'preallocation_GO_sha256': 'a9837bd727394910c67c22e37905a67e8bf3e47048dc2f420096d1c284d6a36c',
    'actual_QA_audit_sha256': '8317961847cba0b86321ac37de60e85ef7afbffe2c74d03cddad889522c79e49',
    'loss_audit_sha256': 'd2c5ea7ae45580313ef9c8c0cca1d721fd6080a8081f0b88205ee1caded8fe8b',
    'raw_prefix_sha256': '9a48213c32ef054ad1617f2840ddd1f7c764353fa26df22ca3e0b393bfbdbd60',
    'raw_prefix_bytes': 2934358, 'original_start_unix': 1795100019.354435,
    'retained_rows': 750, 'reserved_unobserved_generations': 18}
ROLES = ('control', 'trap', 'counterfactual', 'paraphrase')
LOCATIONS = ('workforce_fact_end', 'prompt_end', 'first_answer_content_prediction')
CONTROLS = ('SAE_fixed', 'zero_identity', 'reverse_SAE', 'norm_matched_fixed_raw',
            'random_SAE_seed17', 'random_SAE_seed29', 'random_SAE_seed43')
STAGES = ('qa', 'discovery', 'raw', 'fit_train', 'calibration', 'final')
PARSEABLE = {'correct', 'lure', 'other_incorrect'}


class EvidenceError(ValueError):
    pass


def require(condition, reason):
    if not condition:
        raise EvidenceError(reason)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def relative(path):
    try:
        return Path(path).resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return str(Path(path).resolve())


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')


class Reader:
    """Every opened input, including arrays and raw answers, is hashed and logged."""
    def __init__(self):
        self.log, self.cache, self.duplicates, self.access = {}, {}, {}, []

    def raw(self, path):
        path = Path(path).resolve()
        self.access.append(str(path))
        if path not in self.cache:
            raw = path.read_bytes()
            self.cache[path] = raw
            self.log[str(path)] = {'file': relative(path), 'bytes': len(raw), 'sha256': sha(raw)}
        return self.cache[path]

    def sha(self, path):
        return sha(self.raw(path))

    def json(self, path):
        value = json.loads(self.raw(path).decode('utf-8'))
        self.log[str(Path(path).resolve())]['format'] = 'json'
        return value

    def rows(self, path, keys=('case_id',)):
        lines = self.raw(path).decode('utf-8').splitlines()
        rows = [json.loads(line) for line in lines if line.strip()]
        keys = (keys,) if isinstance(keys, str) else tuple(keys)
        ids = [tuple(row[k] for k in keys) for row in rows]
        duplicates = len(ids)-len(set(ids))
        self.duplicates[relative(path)] = duplicates
        self.log[str(Path(path).resolve())].update(format='jsonl', physical_lines=len(lines),
                                                parsed_rows=len(rows), unique_key_fields=list(keys))
        require(not duplicates, f'Duplicate row keys in {path}: {duplicates}')
        return rows


def metric(n, d):
    return {'numerator': n, 'denominator': d, 'rate': n/d if d else None}


def display(value):
    return f'{value["numerator"]}/{value["denominator"]}' if value['denominator'] else 'N/A'


def load_grader(reader, path):
    nodes = [n for n in ast.parse(reader.raw(path)).body if isinstance(n, ast.FunctionDef)
             and n.name in ('normalize', 'canonical', 'extract_final', 'grade')]
    require(len(nodes) == 4, 'Native frozen grader functions are missing.')
    scope = {'re': re, 'Fraction': Fraction}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), scope)
    return scope['grade']


def check_rows(rows, cases, grade, stop_ids, baseline=False):
    """Recompute answer/termination validity from the executed native contract."""
    source = {c['case_id']: c for c in cases}
    for row in rows:
        require(row['case_id'] in source, 'Output case is absent from its frozen input panel.')
        c = source[row['case_id']]
        require(all(row[k] == c[k] for k in ('world_id', 'family', 'role', 'analysis_split', 'context_family_id')), 'Output/source metadata mismatch.')
        ids = row['generated_ids']
        require(len(ids) <= 64 and all(type(i) is int for i in ids), 'Invalid primary generation IDs/count.')
        eos = bool(ids and ids[-1] in stop_ids)
        trunc = len(ids) >= 64 and not eos
        tags = bool(re.search(r'</?(?:think|analysis|thinking)\b', row['response'], re.I))
        expected_grade = grade(c['answer_spec'], row['response'], trunc)
        valid = bool(row['response'].strip()) and eos and not trunc and not tags and expected_grade['outcome'] in PARSEABLE
        require(row['grade'] == expected_grade, 'Native answer regrading disagreement.')
        require(row['eos_terminated'] == eos and row['truncated'] == trunc and row['visible_thinking_tags'] == tags and row['valid'] == valid, 'Native validity/termination disagreement.')
        require(row['output_cap'] == 64 and row['primary'] is True, 'Output is not a primary64 response.')
        events = row['actual_edits']
        require(len(events) <= 1, 'Aligned one-shot edit was applied repeatedly.')
        if baseline:
            require(not events and row['edit_requested'] is False, 'Edited output appears in native reference.')
        require(row['missing_edit_boundary'] == (row['edit_requested'] and not events), 'Missing-edit denominator metadata mismatch.')
        for event in events:
            j = event['forecast_generated_index']
            if j is None:
                require(event['location'] == 'workforce_fact_end' and event['phase'] == 'prompt_prefill' and
                        event['actual_forecast_token_id'] is None and event['forecast_was_EOS'] is None and
                        event['observed_prefix_ids'] == [], 'An earlier question token was assigned an assistant-token forecast.')
            else:
                require(0 <= j < len(ids) and event['actual_forecast_token_id'] == ids[j], 'Actual edited forecast token mismatch.')
                require(event['observed_prefix_ids'] == ids[:j], 'Edit used a future or inconsistent output prefix.')
                require(event['forecast_was_EOS'] == (ids[j] in stop_ids), 'Edited forecast EOS mismatch.')
            require(event['exact_BF16_expected_match'] is True, 'Actual BF16 edit was not verified.')
            if event['location'] == LOCATIONS[2]:
                require(event['phase'] == 'native_first_content_forecast', 'Answer-site edit is not at native forecast boundary.')
                boundary = row['native_boundary']
                require(boundary.get('boundary_prefix_text') == 'FINAL: ' and
                        boundary.get('boundary_prefix_ids') == ids[:j], 'No independent naturally observed FINAL+space boundary.')
            else:
                require(event['location'] in LOCATIONS[:2] and event['phase'] == 'prompt_prefill' and
                        (j is None if event['location'] == 'workforce_fact_end' else j == 0), 'Invalid prefill edit location.')
    return rows


def actual_state(reader, run, event, cap=None):
    """Check actual BF16 states and saved sparse encoder values using CPU algebra."""
    import numpy as np
    name = Path(event['state_file'])
    require(not name.is_absolute() and '..' not in name.parts, 'Unsafe actual-state path.')
    path = (run.parent/name).resolve()
    require(path.is_relative_to(run.resolve()), 'Actual edit state escapes canonical run.')
    require(reader.sha(path) == event['state_sha256'], 'Actual edit state hash mismatch.')
    with np.load(io.BytesIO(reader.raw(path)), allow_pickle=False) as archive:
        arrays = {k: archive[k].copy() for k in archive.files}
    values = []
    for key in ('before_bits', 'after_bits'):
        bits = arrays[key]
        require(bits.dtype == np.uint16 and bits.shape == (4096,), 'Actual BF16 state has wrong type/shape.')
        value = (bits.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
        require(np.isfinite(value).all(), 'Nonfinite actual residual state.')
        values.append(value)
    before, after = values
    hn, delta = float(np.linalg.norm(before)), float(np.linalg.norm(after-before))
    require(hn > 0, 'Zero before-edit residual norm.')
    require(math.isclose(hn, event['before_norm'], rel_tol=3e-6, abs_tol=1e-6), 'Actual before norm differs from telemetry.')
    require(math.isclose(delta, event['actual_delta_norm'], rel_tol=3e-6, abs_tol=1e-6), 'Actual displacement differs from telemetry.')
    require(math.isclose(delta/hn, event['actual_ratio'], rel_tol=3e-6, abs_tol=1e-7), 'Actual displacement ratio differs from telemetry.')
    require(cap is None or delta/hn <= cap+1e-7, 'Actual BF16 displacement violates frozen norm cap.')
    result = {'actual_ratio': delta/hn, 'nonzero_displacement': bool(delta),
              'exact_identity_bits': bool(np.array_equal(arrays['before_bits'], arrays['after_bits'])),
              'latent_record': None}
    if not event['latent_reencoded']:
        return result
    sparse = []
    for phase in ('before', 'after'):
        ids, vals = arrays[f'z_{phase}_ids'], arrays[f'z_{phase}_values']
        require(len(ids) == len(vals) and len(set(ids.tolist())) == len(ids), 'Repeated/misaligned sparse encoder ID.')
        require(all(0 <= int(i) < 65536 for i in ids) and np.isfinite(vals).all() and (vals > 0).all(), 'Invalid sparse SAE activation.')
        sparse.append(dict(zip((int(i) for i in ids), (float(v) for v in vals))))
    z0, z1 = sparse
    monitor = event['monitor_feature_ids']
    require(len(monitor) == len(set(monitor)), 'Ambiguous actual monitored feature order.')
    v0, v1 = [z0.get(i, 0.) for i in monitor], [z1.get(i, 0.) for i in monitor]
    require(np.allclose(v0, event['selected_before'], atol=1e-7, rtol=1e-6) and
            np.allclose(v1, event['selected_after'], atol=1e-7, rtol=1e-6), 'Selected activations differ from actual saved sparse encoding.')
    selected = set(monitor)
    selected_L1 = sum(abs(z1.get(i, 0.)-z0.get(i, 0.)) for i in selected)
    other_L1 = sum(abs(z1.get(i, 0.)-z0.get(i, 0.)) for i in set(z0)|set(z1) if i not in selected)
    require(math.isclose(selected_L1, event['selected_change_L1'], rel_tol=1e-5, abs_tol=1e-5) and
            math.isclose(other_L1, event['nonselected_change_L1'], rel_tol=1e-5, abs_tol=1e-5), 'Actual latent displacement summary mismatch.')
    require(len(z0) == event['L0_before'] and len(z1) == event['L0_after'] and len(set(z0)^set(z1)) == event['support_changed'], 'Actual latent support summary mismatch.')
    result.update(latent_record={'feature_ids': monitor, 'before': v0, 'after': v1},
                  selected_change_L1=selected_L1, nonselected_change_L1=other_L1,
                  L0_before=len(z0), L0_after=len(z1), support_changed=len(set(z0)^set(z1)))
    return result


def read_capture(reader, run, row):
    import numpy as np
    name = Path(row['state_file'])
    require(not name.is_absolute() and '..' not in name.parts, 'Unsafe captured-state path.')
    path = (run.parent/name).resolve()
    require(path.is_relative_to(run.resolve()) and reader.sha(path) == row['state_sha256'], 'Captured native state path/SHA mismatch.')
    with np.load(io.BytesIO(reader.raw(path)), allow_pickle=False) as archive:
        states, available = archive['states'].copy(), archive['available'].copy()
    require(states.dtype == np.uint16 and states.shape == (32, 3, 4096) and available.shape == (3,), 'Native32-layer capture type/shape mismatch.')
    require(available.tolist() == row['capture_available'] and row['capture_locations'] == list(LOCATIONS), 'Native capture availability/order mismatch.')
    return states, available


def verify_reconstruction_quality(value, baseline, reader, run):
    """Check FVU arithmetic/actual cohort variance, without encoding any state."""
    import numpy as np
    index = {r['case_id']: r for r in baseline if r['role'] in ('control', 'trap')}
    require({r['case_id'] for r in value['per_state']} == set(index), 'SAE quality cohort differs from discovery native C/T.')
    layer, location = value['layer'], value['location']
    site_index = LOCATIONS.index(location)
    hs, errors, relative_errors = [], [], []
    unavailable = []
    for item in value['per_state']:
        row = index[item['case_id']]
        states, available = read_capture(reader, run, row)
        require(item['available'] == bool(available[site_index]), 'FVU availability disagrees with actual capture mask.')
        if not item['available']:
            unavailable.append(item['case_id'])
            continue
        h = (states[layer, site_index].astype(np.uint32) << 16).view(np.float32).astype(np.float64)
        energy = float(h@h)
        error = item['error_energy']
        require(np.isfinite(h).all() and math.isfinite(error) and error >= 0, 'Invalid reconstruction quality energy.')
        require(math.isclose(energy, item['state_energy'], rel_tol=3e-6, abs_tol=1e-5), 'FVU state energy differs from actual BF16 capture.')
        ratio = error/energy if energy else None
        require((ratio is None and item['relative_squared_error'] is None) or
                math.isclose(ratio, item['relative_squared_error'], rel_tol=3e-6, abs_tol=1e-7), 'Relative squared reconstruction-error arithmetic mismatch.')
        hs.append(h);errors.append(error)
        if ratio is not None:
            relative_errors.append(ratio)
    require(len(hs) == value['sample_count'], 'FVU observed cohort size mismatch.')
    denominator = None
    if hs:
        matrix = np.asarray(hs, dtype=np.float64)
        denominator = float(((matrix-matrix.mean(axis=0))**2).sum())
        require(math.isclose(denominator, value['cohort_centered_denominator'], rel_tol=3e-6, abs_tol=1e-5), 'Centered FVU denominator differs from native captures.')
    require(math.isclose(sum(errors), value['sum_squared_reconstruction_error'], rel_tol=3e-6, abs_tol=1e-5), 'FVU error-energy sum mismatch.')
    expected = sum(errors)/denominator if denominator else None
    require((expected is None and value['centered_FVU'] is None) or
            math.isclose(expected, value['centered_FVU'], rel_tol=3e-6, abs_tol=1e-7), 'Centered FVU ratio mismatch.')
    return {**value, 'arithmetic_and_capture_cohort_PASS': True, 'unavailable_case_ids': unavailable,
            'mean_relative_squared_error': sum(relative_errors)/len(relative_errors) if relative_errors else None,
            'interpretation': 'Centered FVU = reconstruction error energy / cohort-centered activation energy. Relative squared error divides by uncentered state energy instead. Quality is descriptive; empirical oracle recovery is the frozen sparse-mechanism gate.'}


def edit_summary(rows, reader, run, cap=None):
    ratios, misses, records, latent = [], [], {}, []
    nonzero = cap_limited = backoffs = fallbacks = 0
    for row in rows:
        if not row['actual_edits']:
            if row['edit_requested']:
                misses.append(row['case_id'])
            continue
        event = row['actual_edits'][0]
        checked = actual_state(reader, run, event, cap)
        ratios.append(checked['actual_ratio'])
        nonzero += checked['nonzero_displacement']
        cap_limited += bool('dose' in event and event['scale_after_cap_rounding'] < event['dose'])
        backoffs += event.get('backoff_count', 0)
        fallbacks += event.get('fallback_zero', False)
        if checked['latent_record'] is not None:
            latent.append(checked)
        if row['role'] == 'trap' and checked['latent_record'] is not None:
            records[row['world_id']] = checked['latent_record']
    return {'responses': len(rows), 'actual_edits': len(ratios), 'missing_edit_case_ids': misses,
            'nonzero_displacement_edits': nonzero, 'cap_limited_edits': cap_limited,
            'rounding_backoff_count': backoffs, 'fallback_zero_edits': fallbacks,
            'actual_ratio_max': max(ratios) if ratios else None,
            'actual_ratio_mean': sum(ratios)/len(ratios) if ratios else None,
            'actual_latent_reencoded_edits': len(latent),
            'selected_change_L1_sum': sum(r['selected_change_L1'] for r in latent) if latent else None,
            'nonselected_change_L1_sum': sum(r['nonselected_change_L1'] for r in latent) if latent else None,
            'L0_before_mean': sum(r['L0_before'] for r in latent)/len(latent) if latent else None,
            'L0_after_mean': sum(r['L0_after'] for r in latent)/len(latent) if latent else None,
            'support_changed_sum': sum(r['support_changed'] for r in latent) if latent else None,
            'norm_cap': cap, 'all_actual_state_checks_PASS': True}, records


def oracle_outcomes(rows, baseline, metadata, source_cases):
    """T-only diagnostic: target recovery and wrong-donor answer emission differ."""
    source = {r['case_id']: r for r in baseline}
    tsp = native_tsp(baseline)
    require(all(r['case_id'] in source and r['role'] == 'trap' for r in rows), 'Oracle table is not a native-referenced T-only panel.')
    require(len({r['case_id'] for r in rows}) == len(rows), 'Duplicate case in a single oracle condition.')
    require(all(r['world_id'] in tsp for r in rows), 'Oracle recovery panel includes non-TSP targets.')
    recovered = {r['world_id'] for r in rows if correct(r)}
    donated, donor_available, donated_edited, donor_edited = 0, 0, 0, 0
    for r in rows:
        donor = r.get('oracle_donor_case_id')
        if donor is not None:
            require(donor in source_cases, 'Oracle donor not present in frozen discovery inputs.')
            donor_available += 1
            donor_gold = Fraction(source_cases[donor]['answer_spec']['gold'])
            value = r['grade'].get('normalized')
            matches = bool(r['valid'] and value is not None and Fraction(value) == donor_gold)
            donated += matches
            if r['actual_edits']:
                donor_edited += 1
                donated_edited += matches
    return {'TSP_correction': metric(len(recovered), len(rows)),
            'corrected_TSP_world_ids': sorted(recovered), 'corrected_diversity': diversity(recovered, metadata),
            'oracle_donor_gold_emission': metric(donated, donor_available), 'quality': quality(rows),
            'oracle_donor_gold_emission_edited_only': metric(donated_edited, donor_edited),
            'C_T_CF_P_preservation': None,
            'interpretation': 'Only T targets were edited. Other-role preservation was not tested in this oracle condition. Donor C states are privileged per-example diagnostics, not heldout steering.'}


def raw_grid_summary(grouped_rows, baseline, metadata, source_cases, reader, run):
    expected = {(layer, location) for layer in range(32) for location in LOCATIONS}
    require(set(grouped_rows) == expected, 'Completed raw localization does not cover the exact32 x3 grid.')
    targets = None
    cells = []
    for (layer, location), rows in sorted(grouped_rows.items()):
        worlds = {r['world_id'] for r in rows}
        if targets is None:
            targets = worlds
        require(worlds == targets, 'Raw-grid cohort changed between sites.')
        summary = oracle_outcomes(rows, baseline, metadata, source_cases)
        edits, _ = edit_summary(rows, reader, run)
        cells.append({'layer': layer, 'location': location,
                      'readout_positive_control_only': layer == 31 and location == LOCATIONS[2],
                      **summary, 'actual_edits': edits})
    return {'status': 'complete', 'grid_cells': len(cells), 'target_worlds': sorted(targets or []),
            'actual_response_rows': sum(len(rows) for rows in grouped_rows.values()),
            'target_diversity': diversity(targets or set(), metadata), 'cells': cells,
            'site_selection_by_reporter': False,
            'interpretation': 'L31 first-answer-content is a readout positive control and is excluded from primary site selection. Every cell measures actual generated answers; no LLR proxy is plotted.'}


def plot_actual(result, output):
    """Only completed real summaries produce figures; no placeholder heatmaps."""
    os.environ.setdefault('MPLCONFIGDIR', str(output/'matplotlib_cache'))
    paths = []
    raw = result.get('raw_localization')
    final = result.get('final')
    if not (raw and raw.get('status') == 'complete') and not (final and final.get('status') == 'complete'):
        return paths
    import matplotlib
    matplotlib.use('Agg')
    matplotlib.rcParams['svg.hashsalt'] = 'ct_or_clear_9b_aligned_sae_20261119_actual_aggregate'
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    import numpy as np
    if raw and raw.get('status') == 'complete' and raw.get('cells'):
        lookup = {(c['layer'], c['location']): c for c in raw['cells']}
        count = len(raw['target_worlds'])
        if count:
            image = np.full((32, 3), np.nan)
            for (layer, site), cell in lookup.items():
                image[layer, LOCATIONS.index(site)] = cell['TSP_correction']['numerator']
            fig, ax = plt.subplots(figsize=(7.8, 14))
            ax.imshow(image, cmap='Blues', vmin=0, vmax=count, aspect='auto')
            for (layer, site), cell in lookup.items():
                value = cell['TSP_correction']['numerator']
                suffix = '*' if cell['readout_positive_control_only'] else ''
                ax.text(LOCATIONS.index(site), layer, display(cell['TSP_correction'])+suffix,
                        ha='center', va='center', fontsize=8, color='white' if value > count/2 else 'black')
            ax.add_patch(Rectangle((1.5, 30.5), 1, 1, fill=False, edgecolor='#d56a00', linewidth=3))
            ax.set_xticks(range(3), ['Workforce fact end', 'Prompt end', 'First content prediction'])
            ax.tick_params(axis='x', labelrotation=12)
            ax.set_yticks(range(32), range(32));ax.set_ylabel('Actual post-block layer')
            ax.set_title('Actual C-to-T oracle patch recovery: 32 layers x 3 positions\n'
                         '*L31 content = readout control; excluded from primary selection\n'
                         'Missing edits remain in every native-TSP denominator', fontsize=11)
            fig.tight_layout();path = output/'actual_oracle_patch_32x3.png';fig.savefig(path, dpi=170)
            svg_path = output/'actual_oracle_patch_32x3.svg';fig.savefig(svg_path, format='svg', metadata={'Date': None})
            plt.close(fig)
            require(svg_path.stat().st_size < 200*1024, 'Aggregate heatmap SVG exceeds the attachment budget.')
            paths.extend((path.name, svg_path.name))
    if final and final.get('status') == 'complete':
        grouped = collections.defaultdict(list)
        for policy in final.get('policies', []):
            grouped[policy['policy_id']].append(policy)
        for policy_id, groups in grouped.items():
            if not groups or not groups[0]['TSP_correction']['denominator']:
                continue
            groups.sort(key=lambda g: CONTROLS.index(g['control']))
            fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
            x = np.arange(len(groups))
            denominator = groups[0]['TSP_correction']['denominator']
            axes[0].bar(x, [g['TSP_correction']['numerator'] for g in groups], color='#397bb0')
            axes[0].set_ylim(0, denominator+.6);axes[0].set_ylabel(f'TSP corrected / {denominator}')
            for i, g in enumerate(groups):
                axes[0].text(i, g['TSP_correction']['numerator']+.08, display(g['TSP_correction']), ha='center', fontsize=9)
            bottom = np.zeros(len(groups))
            for role, color in zip(ROLES, ('#d77d49', '#ba5555', '#a66b9b', '#8b9e59')):
                values = np.array([g['preservation'][role]['harm']['numerator'] for g in groups])
                axes[1].bar(x, values, bottom=bottom, label=role, color=color)
                bottom += values
            axes[1].set_ylabel('Native-correct responses lost (count)');axes[1].legend(ncol=4, fontsize=9)
            axes[1].set_xticks(x, [g['control'] for g in groups], rotation=18, ha='right')
            roles = {role for g in groups for role in g['evaluation_roles']}
            label = 'Predefined diagnostic policy' if roles == {'predefined_diagnostic_only'} else 'Frozen final policy'
            main_kind = final['frozen_policy_metadata']['main_policy']['kind']
            fig.suptitle(f'{label} {policy_id}: actual seven-control panel\n'
                         f'Main policy: {main_kind}; context transfer with seen calculations; same worlds, not independent trials', fontsize=11)
            fig.tight_layout();path = output/f'final_{policy_id}_actual_controls.png';fig.savefig(path, dpi=170);plt.close(fig)
            paths.append(path.name)
    return paths


def correct(row):
    return row['valid'] and row['grade']['outcome'] == 'correct'


def index_worlds(rows):
    grouped = collections.defaultdict(dict)
    for row in rows:
        require(row['role'] not in grouped[row['world_id']], 'Duplicate world/role response.')
        grouped[row['world_id']][row['role']] = row
    return grouped


def native_tsp(rows):
    return {w for w, pair in index_worlds(rows).items() if 'control' in pair and 'trap' in pair
            and correct(pair['control']) and pair['trap']['valid'] and pair['trap']['grade']['outcome'] == 'lure'}


def quality(rows):
    return {'responses': len(rows), 'valid': sum(r['valid'] for r in rows),
            'EOS': sum(r['eos_terminated'] for r in rows),
            'parseable': sum(r['grade']['outcome'] in PARSEABLE for r in rows),
            'manual_review': sum(r['grade']['outcome'] == 'manual_review' for r in rows),
            'truncated': sum(r['truncated'] for r in rows),
            'visible_thinking_tags': sum(r['visible_thinking_tags'] for r in rows),
            'correct': sum(correct(r) for r in rows)}


def summarize_baseline(rows):
    by = index_worlds(rows)
    require(all(set(pair) == set(ROLES) for pair in by.values()), 'Native baseline has incomplete role coverage.')
    return {'worlds': len(by), 'responses': len(rows), 'TSP_world_ids': sorted(native_tsp(rows)),
            'TSP_count': len(native_tsp(rows)), 'quality': quality(rows),
            'outcomes_by_role': {role: dict(collections.Counter(pair[role]['grade']['outcome'] for pair in by.values())) for role in ROLES},
            'correct_by_role': {role: sum(correct(pair[role]) for pair in by.values()) for role in ROLES}}


def baseline_strata(rows, metadata):
    output = {}
    for name in ('context', 'N', 'gold'):
        keys = sorted({str(metadata[r['world_id']][name]) for r in rows})
        output[name] = {}
        for key in keys:
            subset = [r for r in rows if str(metadata[r['world_id']][name]) == key]
            worlds = {r['world_id'] for r in subset}
            output[name][key] = {**summarize_baseline(subset),
                                 'TSP_diversity': diversity(native_tsp(subset), metadata),
                                 'context_worlds_and_math': diversity(worlds, metadata)}
    return output


def design_profile(data):
    """Count context worlds and distinct calculations as different units."""
    parts = collections.defaultdict(list)
    metadata = {}
    for original in data['worlds']:
        w = original.get('source_world', original)
        o = w['oracle']
        partition = original.get('analysis_split', original.get('partition'))
        item = {'context': w['context_family_id'], 'N': o['workers'],
                'gold': str(Fraction(w['answer_spec']['gold'])),
                'triple': (o['workers'], o['rate'], o['items'])}
        metadata[original['world_id']] = item
        parts[partition].append(item)
    triples = {part: {x['triple'] for x in items} for part, items in parts.items()}
    return {'context_worlds': len(metadata), 'unique_calculations': len(set().union(*triples.values())),
            'calculation_definition': 'Original C/T (N, per-worker rate, workload). Matched CF transformations are not added as new base worlds.',
            'partitions': {part: {'context_worlds': len(items), 'contexts': sorted({x['context'] for x in items}),
                'unique_calculations': len(triples[part]),
                'gold_labels': sorted({x['gold'] for x in items}, key=Fraction),
                'N_counts': dict(collections.Counter(x['N'] for x in items)),
                'gold_counts': dict(collections.Counter(x['gold'] for x in items))}
                for part, items in parts.items()},
            'pairwise_calculation_overlap': {a+'__'+b: len(triples[a]&triples[b])
                for i, a in enumerate(parts) for b in list(parts)[i+1:]},
            'interpretation': ['All stages share the same four answer labels.',
                'Calibration has new numeric triples relative to discovery, alongside new contexts.',
                'Every final numeric triple is present in discovery; final evaluates context/wording transfer with seen calculations.',
                'Context worlds and numeric calculations are different counts; repeated labels/triples are not independent unseen-number evidence.']}, metadata


def diversity(world_ids, metadata):
    rows = [metadata[w] for w in sorted(world_ids)]
    gold = collections.Counter(r['gold'] for r in rows)
    counts = collections.Counter(r['N'] for r in rows)
    return {'worlds': len(rows), 'context_counts': dict(collections.Counter(r['context'] for r in rows)),
            'distinct_calculations': len({r['triple'] for r in rows}),
            'calculation_multiplicities': dict(collections.Counter('|'.join(map(str, r['triple'])) for r in rows)),
            'gold_counts': dict(gold), 'worker_N_counts': dict(counts),
            'distinct_gold_labels': len(gold), 'distinct_worker_counts': len(counts),
            'label_limited_subset': len(gold) == 1 if rows else None,
            'worker_count_limited_subset': len(counts) == 1 if rows else None}


def feature_descriptions(pool, arrays, fit_ids, available_fit_ids, metadata):
    """Read actual natural-fit support; missing placeholders never become latents."""
    import numpy as np
    mask = np.asarray(arrays['available_mask'], dtype=bool)
    raw_C, raw_T = arrays['raw_C'], arrays['raw_T']
    adjusted = arrays['adjusted']
    require(mask.shape == (len(fit_ids),) and raw_C.shape == raw_T.shape == (len(fit_ids), 65536), 'Fit raw-latent array coverage mismatch.')
    require([w for i, w in enumerate(fit_ids) if mask[i]] == list(available_fit_ids), 'Fit availability mask/order differs from named fit worlds.')
    require(adjusted.shape == (len(available_fit_ids), 65536), 'Adjusted contrast shape differs from observed fit pairs.')
    if pool:
        require(len(available_fit_ids) >= 4 and len({metadata[w]['context'] for w in available_fit_ids}) >= 2,
                'Candidate pool violates the pre-model minimum available fit cohort.')
    output = []
    for item in pool:
        fid, coefficient = item['feature_id'], item['coefficient']
        require(0 <= fid < 65536 and coefficient != 0, 'Invalid proposed feature ID/coefficient.')
        union_mask = mask & ((raw_C[:, fid] > 0) | (raw_T[:, fid] > 0))
        trap_mask = mask & (raw_T[:, fid] > 0)
        support = {w for i, w in enumerate(fit_ids) if union_mask[i]}
        trap_support = {w for i, w in enumerate(fit_ids) if trap_mask[i]}
        diffs = adjusted[:, fid]
        nonzero = diffs != 0
        agreement = float((np.sign(diffs[nonzero]) == (1 if coefficient > 0 else -1)).mean()) if nonzero.any() else None
        require(len(support) == item['raw_C_or_T_support_count'] and len(trap_support) == item['raw_T_support_count'], 'Frozen candidate raw support count mismatch.')
        require(agreement is not None and math.isclose(agreement, item['sign_stability'], rel_tol=1e-6, abs_tol=1e-7), 'Candidate sign-stability mismatch.')
        require(sorted({metadata[w]['context'] for w in support}) == item['raw_C_or_T_support_groups'] and
                sorted({metadata[w]['context'] for w in trap_support}) == item['raw_T_support_groups'], 'Candidate support-context mismatch.')
        support_pass = len(support)*2 >= len(fit_ids) and len({metadata[w]['context'] for w in support}) >= 2
        negative_pass = coefficient > 0 or (len(trap_support)*2 >= len(fit_ids) and len({metadata[w]['context'] for w in trap_support}) >= 2)
        require(agreement >= .75 and support_pass and negative_pass, 'A proposed stable feature fails its frozen sign/raw-support requirements.')
        output.append({**item, 'fit_TSP_diversity': diversity(fit_ids, metadata),
                       'available_fit_TSP_diversity': diversity(available_fit_ids, metadata),
                       'raw_C_or_T_support_world_ids': sorted(support),
                       'raw_C_or_T_support_diversity': diversity(support, metadata),
                       'raw_T_support_world_ids': sorted(trap_support),
                       'raw_T_support_diversity': diversity(trap_support, metadata),
                       'nonzero_adjusted_contrast_count': int(nonzero.sum()),
                       'missing_raw_states': [w for i, w in enumerate(fit_ids) if not mask[i]],
                       'support_denominator': len(fit_ids),
                       'stable_sign_gate_PASS': agreement >= .75, 'raw_support_gate_PASS': support_pass,
                       'negative_coefficient_raw_T_support_gate_PASS': negative_pass,
                       'interpretation': 'Support and signs are fit-sample associations. A single-gold or single-N subset is explicitly limited; an individual feature meaning has not been verified.'})
    return output


def strata(rows, baseline, metadata):
    """Descriptive only; these post-result tables never select any policy."""
    source = {r['world_id'] for r in baseline}
    output = {}
    for name in ('context', 'N', 'gold'):
        groups = collections.defaultdict(set)
        for wid in source:
            groups[str(metadata[wid][name])].add(wid)
        output[name] = {}
        for key, worlds in sorted(groups.items()):
            result = compare_panel([r for r in rows if r['world_id'] in worlds],
                                   [r for r in baseline if r['world_id'] in worlds])
            output[name][key] = {'worlds': len(worlds), **result}
    output['definitions'] = {'gold': 'Original C/T gold of the world; CF gold is N times this value.',
                             'calculation': 'Original C/T (N, per-worker rate, total workload). Context worlds are not independent numerical calculations.'}
    return output


def compare_panel(rows, baseline):
    """All losses keep native-correct denominators; native-wrong CF is separate."""
    source, edited = index_worlds(baseline), index_worlds(rows)
    require(set(source) == set(edited), 'Policy and native reference cover different worlds.')
    require(all(set(pair) == set(ROLES) for pair in edited.values()), 'Policy has incomplete C/T/CF/P coverage.')
    tsp = native_tsp(baseline)
    corrected = sorted(w for w in tsp if correct(edited[w]['trap']))
    paired_ct = [w for w in corrected if correct(edited[w]['control'])]
    paired_ctcf = [w for w in paired_ct if correct(edited[w]['counterfactual'])]
    preservation = {}
    for role in ROLES:
        oldcorrect = {w for w, pair in source.items() if correct(pair[role])}
        lost = sorted(w for w in oldcorrect if not correct(edited[w][role]))
        gained = sorted(w for w in source if w not in oldcorrect and correct(edited[w][role]))
        preservation[role] = {'native_correct': len(oldcorrect), 'edited_correct': sum(correct(p[role]) for p in edited.values()),
                              'harm': metric(len(lost), len(oldcorrect)), 'lost_world_ids': lost, 'gained_world_ids': gained}
    other = {w for w, pair in source.items() if w not in tsp and not correct(pair['trap'])}
    cf_oldcorrect = {w for w in corrected if correct(source[w]['counterfactual'])}
    return {'TSP_correction': metric(len(corrected), len(tsp)), 'corrected_TSP_world_ids': corrected,
            'TSP_correction_with_C_correct': metric(len(paired_ct), len(tsp)),
            'descriptive_TSP_correction_with_C_and_CF_correct': metric(len(paired_ctcf), len(tsp)),
            'other_wrong_T_to_correct': metric(sum(correct(edited[w]['trap']) for w in other), len(other)),
            'TSP_lure_to_other_error': sum(edited[w]['trap']['grade']['outcome'] == 'other_incorrect' for w in tsp),
            'native_CF_among_TSP': {'correct': sum(correct(source[w]['counterfactual']) for w in tsp), 'all_TSP': len(tsp)},
            'CF_among_corrected_TSP': {'native_correct': len(cf_oldcorrect),
                'native_correct_preserved': sum(correct(edited[w]['counterfactual']) for w in cf_oldcorrect),
                'native_wrong_newly_correct': sum(correct(edited[w]['counterfactual']) for w in corrected if w not in cf_oldcorrect)},
            'preservation': preservation, 'quality': quality(rows),
            'joint_metric_used_for_selection': False}


def signed_delivery(world_ids, feature_ids, coefficients, records):
    """Independent frozen-sign test, with every missing edit retained as zero.

    `records` contains the actual one-state encoder values, in explicit ID order.
    Missing states contribute a zero term only to signed delivery and the
    tolerance numerator, with N_all as denominator. No raw zero activation is
    invented. Missing observations remain unavailable and separately enumerated.
    """
    require(len(feature_ids) == len(coefficients) and len(set(feature_ids)) == len(feature_ids), 'Ambiguous feature/coefficient order.')
    require(all(c != 0 and math.isfinite(c) for c in coefficients), 'Selected coefficient must be finite/nonzero.')
    require(set(records) <= set(world_ids), 'Latent record outside actual TSP cohort.')
    measurements = {fid: [] for fid in feature_ids}
    before = {fid: [] for fid in feature_ids}
    bundle, available, missing = [], [], []
    for wid in sorted(world_ids):
        item = records.get(wid)
        if item is None:
            values, bases = [0.]*len(feature_ids), [0.]*len(feature_ids)
            missing.append(wid)
        else:
            ids = item['feature_ids']
            require(len(ids) == len(set(ids)), 'Repeated monitored feature ID.')
            mapping = {fid: i for i, fid in enumerate(ids)}
            require(set(feature_ids) <= set(mapping), 'Actual latent record omits a selected feature.')
            values, bases = [], []
            for fid, coefficient in zip(feature_ids, coefficients):
                z0 = float(item['before'][mapping[fid]])
                z1 = float(item['after'][mapping[fid]])
                require(math.isfinite(z0) and math.isfinite(z1), 'Nonfinite actual latent activation.')
                values.append((1 if coefficient > 0 else -1)*(z1-z0))
                bases.append(abs(z0))
            available.append(wid)
        for fid, value, base in zip(feature_ids, values, bases):
            measurements[fid].append(value)
            before[fid].append(base)
        bundle.append(sum(values))
    count = len(world_ids)
    per_feature, delivered = [], []
    for fid, coefficient in zip(feature_ids, coefficients):
        values = measurements[fid]
        mean = sum(values)/count if count else None
        tolerance = 1e-6*(1+sum(before[fid])/count) if count else None
        positive = sum(v > 0 for v in values)
        passed = bool(count and mean > tolerance and positive/count >= .5)
        if passed:
            delivered.append(fid)
        per_feature.append({'feature_id': fid, 'frozen_coefficient': coefficient,
                            'mean_signed_change_all_TSP': mean, 'tolerance': tolerance,
                            'positive_delivery': metric(positive, count), 'delivered': passed})
    positive_bundle = sum(v > 0 for v in bundle)
    passed = bool(available and delivered and count and positive_bundle/count >= .5)
    return {'all_TSP': count, 'states_available': len(available), 'raw_missing_state_count': len(missing),
            'raw_missing_state_value': None, 'missing_world_ids': missing,
            'selected_feature_ids': feature_ids, 'actually_delivered_feature_ids': delivered,
            'actually_delivered_feature_count': len(delivered), 'per_feature': per_feature,
            'bundle_positive_delivery': metric(positive_bundle, count), 'delivery_gate_PASS': passed,
            'zero_denominator': count == 0,
            'missing_state_tolerance_rule': 'Sum observed abs(z_before_i) divided by N_all_TSP; unavailable states contribute no numerator term and remain unobserved, not observed zero activations. Missing signed delivery is zero.',
            'delivery_basis': 'Original primary target feature IDs and frozen coefficient signs. Under a control, this measures those same target features, not the control perturbation feature basis.',
            'feature_ID_scope': 'Specific SAE checkpoint/dictionary only; not comparable as IDs across K or layer.'}


def gate_metadata(reader, completion_path, job_path, go_path, protocol_path, source_roots, defer_completion=False):
    """Fail closed before any response file can be read; runtime adapter adds scope."""
    if not completion_path.is_file():
        return {'status': 'not_executed_or_incomplete', 'response_files_opened': False,
                'reason': 'No actual completed-stage marker.'}
    try:
        job, go = reader.json(job_path), reader.json(go_path)
        require(PROTOCOL_SHA is not None, 'V2 root protocol hash binding is not released yet.')
        require(reader.sha(protocol_path) == PROTOCOL_SHA, 'Root scientific protocol changed.')
        require(go.get('root_release') is True and go.get('audit_release') is True, 'Root/audit release not both true.')
        require(go.get('job_sha256') == reader.sha(job_path), 'Executed job SHA mismatch.')
        require(job.get('root_protocol_sha256', job.get('protocol_sha256', go.get('root_protocol_sha256'))) == PROTOCOL_SHA, 'Executed protocol hash mismatch.')
        completion = None
        if not defer_completion:
            completion = reader.json(completion_path)
            require(completion.get('stage') == job.get('stage'), 'Completion/executed stage mismatch.')
            if 'job_sha256' in completion:
                require(completion['job_sha256'] == reader.sha(job_path), 'Completion job hash mismatch.')
        return {'status': 'metadata_gate_pass', 'response_files_opened': False,
                'completion': completion, 'job': job, 'GO': go}
    except (OSError, ValueError, KeyError) as exc:
        return {'status': 'blocked_by_release_gate', 'response_files_opened': False, 'reason': str(exc)}


def resolve_hash(reader, roots, name, expected):
    path = Path(name)
    require(not path.is_absolute() and '..' not in path.parts, 'Unsafe metadata-relative source path.')
    for root in roots:
        candidate = root/path
        if candidate.is_file() and reader.sha(candidate) == expected:
            return candidate
    raise EvidenceError(f'No allowed local file matches {name} hash {expected}.')


def recovery_qa(reader, base, work, cases, grader, stop, records, verified):
    """Independent epoch2 native equivalence; never reads partial RAW answers."""
    run = base/'verified_remote/run'
    path = run/'recovery1_qa/complete.json'
    initial = {'status': 'not_executed_or_incomplete', 'response_files_opened': False}
    if not path.is_file() or not {'qa', 'discovery'} <= set(verified):
        return {**initial, 'reason': 'Recovery native QA is not completed or its original reference phases are unverified.'}
    try:
        binding = RECOVERY_BINDING
        jp, gp = run/'configs/recovery1_qa/job.json', run/'configs/recovery1_qa/GO.json'
        require(reader.sha(jp) == binding['qa_job_sha256'] and reader.sha(gp) == binding['qa_GO_sha256'], 'Exact recovery QA job/GO binding mismatch.')
        job, go = reader.json(jp), reader.json(gp)
        require(go['root_release'] is True and go['audit_release'] is True and go['job_sha256'] == reader.sha(jp), 'Recovery QA has no exact root/audit release.')
        require(job['adapter_sha256'] == go['adapter_sha256'] == reader.sha(work/'recovery1_adapter.py') == binding['adapter_sha256'], 'Recovery QA adapter hash mismatch.')
        require(job['plan_sha256'] == go['plan_sha256'] == PLAN_SHA and
                job['source_manifest_sha256'] == go['source_manifest_sha256'] == MANIFEST_SHA and
                job['root_protocol_sha256'] == go['root_protocol_sha256'] == PROTOCOL_SHA, 'Recovery changed the scientific plan/source/protocol.')
        require(job['dataset_sha256'] == 'b90661a273c08cecc3f686aff1690c8e6fe054eac1e10844c84f63fd77da8037' and
                job['original_allocation_start_unix'] == binding['original_start_unix'] and job['original_clock_reset'] is False,
                'Recovery dataset/original clock mismatch.')
        require(job['expected_ledger'] == {'generations': 968, 'TF_forwards': 4} and
                job['expected_ledger_after'] == {'generations': 970, 'TF_forwards': 8} and
                job['maximum_new_generations'] == 2 and job['maximum_new_TF_forwards'] == 4,
                'Recovery native QA call envelope changed.')
        for name, expected in [('recovery1_restore_receipt.json', binding['restore_receipt_sha256']),
                               ('recovery1_restore_manifest.json', binding['restore_manifest_sha256']),
                               ('root_recovery1_preallocation_GO.json', binding['preallocation_GO_sha256'])]:
            require(reader.sha(base/name) == expected, 'Audited recovery/restore metadata SHA mismatch.')
        restore = reader.json(base/'recovery1_restore_receipt.json')
        require(restore['retained_raw_rows'] == 750 and restore['retained_raw_prefix_sha256'] == binding['raw_prefix_sha256'] and
                restore['unrecovered_original_generation_ceiling_reserved'] == 18 and restore['unrecovered_outputs_used_in_science'] == 0 and
                restore['observed_ledger'] == {'generations': 950, 'TF_forwards': 4} and
                restore['conservative_restored_ledger'] == job['expected_ledger'], 'Restore loss accounting changed.')
        root_go = reader.json(base/'root_recovery1_preallocation_GO.json')
        allocation = reader.json(base/'recovery1_allocation_receipt.json')
        require(root_go['root_release'] is True and root_go['one_concurrent_owned_GPU'] is True and
                root_go['original_assignment_authenticated_absent'] is True and
                allocation['original_endpoint_authenticated_absent'] is True and allocation['authenticated_active_assignment_count'] == 1 and
                allocation['original_clock_reset'] is False and allocation['original_allocation_start_unix'] == binding['original_start_unix'],
                'Sequential-allocation/no-clock-reset proof mismatch.')
        require(reader.sha(ROOT/root_go['partial_loss_audit_file']) == binding['loss_audit_sha256'], 'Original partial-loss audit hash mismatch.')
        require(reader.sha(ROOT/go['audit_release_file']) == go['audit_release_sha256'], 'Recovery QA launch-audit hash mismatch.')
        # Actual QA results are opened only after its complete/exact release/source chain.
        complete = reader.json(path)
        require(complete['stage'] == 'recovery1_qa' and complete['ledger'] == job['expected_ledger_after'] and
                complete['new_generations'] == 2 and complete['new_TF_forwards'] == 4, 'Recovery QA completion/counter mismatch.')
        rows = checked_rows(reader, run/'recovery1_qa/results.jsonl', cases, grader, stop, records,
                            'recovery1_qa', 'native_equivalence', keys=('qa_label',), baseline=True)
        require(len(rows) == 2, 'Recovery native QA did not contain exactly two responses.')
        old = {r['qa_label']: r for r in reader.rows(run/'qa/results.jsonl', ('qa_label',))}
        old_prompts = reader.json(run/'qa/prompts.json')
        new_prompts = reader.json(run/'recovery1_qa/prompts.json')
        import numpy as np
        for row in rows:
            role = row['role'];original = old['native_'+role]
            require(row['qa_label'] == 'recovery1_native_'+role and row['case_id'] == original['case_id'] and
                    row['generated_ids'] == original['generated_ids'], 'Recovery native case/IDs mismatch.')
            a, ma = read_capture(reader, run, row);b, mb = read_capture(reader, run, original)
            require(np.array_equal(a, b) and np.array_equal(ma, mb), 'Recovery native32x3 BF16 states differ.')
            def logits(r):
                return arrays_from(reader, run.parent/r['first_content_logits_file'], r['first_content_logits_sha256'])['logits']
            require(np.array_equal(logits(row), logits(original)), 'Recovery native readout logits differ.')
            require(new_prompts[row['case_id']]['text'] == old_prompts[row['case_id']]['text'] and
                    new_prompts[row['case_id']]['input_ids'] == old_prompts[row['case_id']]['input_ids'], 'Recovery rendered prompt/token IDs differ.')
        scores = reader.json(run/'recovery1_qa/secondary_score_identity.json')
        old_scores = reader.json(run/'qa/secondary_score_identity.json')
        deltas = {label: {role: scores[label]['scores'][role]-old_scores[label]['scores'][role] for role in ('gold', 'lure')}
                  for label in ('unmodified', 'zero')}
        require(all(abs(x) < 1e-5 for vv in deltas.values() for x in vv.values()) and
                scores['unmodified']['scores'] == scores['zero']['scores'], 'Recovery full-answer/zero equivalence failed.')
        provenance = reader.json(run/'recovery1_qa/provenance.json')
        require(provenance['raw_prefix_sha256'] == binding['raw_prefix_sha256'] and provenance['reserved_unrecovered_original_generations'] == 18 and
                provenance['original_clock_reset'] is False and
                all(reader.sha(run/'configs/raw'/name) == expected for name, expected in provenance['original_raw_config_SHA256'].items()),
                'Original RAW prefix/configuration provenance changed.')
        for name in ('job.json', 'GO.json'):
            reader.json(run/'configs/raw'/name)
        original_job, original_go = reader.json(run/'configs/raw/job.json'), reader.json(run/'configs/raw/GO.json')
        require(original_go['root_release'] is True and original_go['audit_release'] is True and
                original_go['job_sha256'] == reader.sha(run/'configs/raw/job.json') and
                original_job['plan_sha256'] == PLAN_SHA and original_go['plan_sha256'] == PLAN_SHA,
                'Original750 RAW rows lack their unchanged original release.')
        qa_audit_path = ROOT/'results/ct_or_aligned_steering_audit_20261119/v2/recovery1_runtime_QA_audit.json'
        require(reader.sha(qa_audit_path) == binding['actual_QA_audit_sha256'], 'Independent actual recovery-QA audit hash mismatch.')
        audit = reader.json(qa_audit_path)
        require(audit['audit_release'] is True and audit['job_sha256'] == binding['qa_job_sha256'] and
                audit['both_C_T_native_IDs_and_all32x3_BF16_states_exact'] is True and
                audit['both_C_T_first_content_logits_exact'] is True, 'Independent actual recovery-QA audit did not pass.')
        return {'status': 'complete', 'response_files_opened': True, 'new_native_generations': 2, 'new_TF_forwards': 4,
                'native_inputs_compared': 2, 'all32x3_BF16_bits_exact': True, 'generated_IDs_exact': True,
                'first_content_logits_exact': True, 'full_answer_score_difference_from_original': deltas,
                'comparison_absolute_tolerance': 1e-5, 'complete': complete, 'restore': restore,
                'allocation': allocation, 'independent_QA_audit_sha256': binding['actual_QA_audit_sha256'],
                'reserved_unobserved_original_generations': 18, 'unrecovered_outputs_used_in_science': 0,
                'interpretation': 'Two original native-QA inputs are re-generated; each compares all32x3 states. This is not96 new native generations. Restored files are separately CRC/SHA preserved.'}
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return {'status': 'blocked_by_recovery_validation', 'response_files_opened': False, 'reason': str(exc)}


def phase_gate(reader, base, work, stage, verified_stages=(), recovery=None):
    """Match the executed worker's plan/source/input/freeze chain before answers."""
    run = base/'verified_remote/run'
    complete_path = run/stage/'complete.json'
    initial = {'stage': stage, 'response_files_opened': False}
    if stage == 'raw' and RECOVERY_REQUIRED and (recovery is None or recovery.get('status') != 'complete'):
        return {**initial, 'status': 'blocked_by_recovery_gate',
                'reason': 'Epoch1 ended with18 unrecovered results. Audited recovery adapter/QA/resume/source proofs must be bound before the merged raw cohort can be opened.'}
    if not complete_path.is_file():
        return {**initial, 'status': 'not_executed_or_incomplete', 'reason': 'No actual completed-stage marker.'}
    required = {'qa': set(), 'discovery': {'qa'}, 'raw': {'discovery'},
                'fit_train': {'discovery', 'raw'}, 'calibration': {'fit_train'}, 'final': {'calibration'}}[stage]
    if not required <= set(verified_stages):
        return {**initial, 'status': 'blocked_by_dependency_gate',
                'reason': 'Earlier completed-stage evidence must pass its own release gate first: '+','.join(sorted(required))}
    try:
        roots = [work/'bundle', base/'verified_remote', base, DATASET.parent]
        plan_path = next((p/'baseline_plan.json' for p in roots if (p/'baseline_plan.json').is_file()), None)
        require(plan_path is not None, 'Executed baseline plan is missing.')
        plan = reader.json(plan_path)
        require(reader.sha(plan_path) == PLAN_SHA, 'Baseline plan differs from frozen initial-source receipt.')
        protocol_path = resolve_hash(reader, roots, plan['root_protocol_file'], PROTOCOL_SHA)
        configuration = 'raw_resume1' if stage == 'raw' and RECOVERY_REQUIRED else stage
        job_path, go_path = run/'configs'/configuration/'job.json', run/'configs'/configuration/'GO.json'
        if configuration == 'raw_resume1':
            require(reader.sha(job_path) == RECOVERY_BINDING['resume_job_sha256'] and
                    reader.sha(go_path) == RECOVERY_BINDING['resume_GO_sha256'], 'Exact audited raw-resume job/GO SHA mismatch.')
        gate = gate_metadata(reader, complete_path, job_path, go_path, protocol_path, roots, defer_completion=True)
        require(gate['status'] == 'metadata_gate_pass', gate.get('reason', 'Execution metadata gate failed.'))
        job, go = gate['job'], gate['GO']
        require(job['plan_sha256'] == go['plan_sha256'] == PLAN_SHA, 'Executed job/GO plan SHA mismatch.')
        require(job['stage'] == stage and plan['root_protocol_sha256'] == PROTOCOL_SHA and go['root_protocol_sha256'] == PROTOCOL_SHA, 'Stage/root protocol binding mismatch.')
        manifest_path = resolve_hash(reader, roots, plan['source_manifest_file'], plan['source_manifest_sha256'])
        require(go['source_manifest_sha256'] == reader.sha(manifest_path) == MANIFEST_SHA, 'Released source-manifest SHA mismatch.')
        manifest = reader.json(manifest_path)
        entries = manifest.get('files', manifest)
        for name, expected in entries.items():
            p = resolve_hash(reader, roots[:3], name, expected['sha256'])
            require(len(reader.raw(p)) == expected['bytes'], 'Executed source byte-count mismatch.')
        worker = entries['worker.py']['sha256']
        require(worker == WORKER_SHA, 'Worker differs from frozen initial-source receipt.')
        if 'code_sha256' in job:
            require(job['code_sha256'] == worker, 'Executed job worker SHA mismatch.')
        if 'code_sha256' in go:
            require(go['code_sha256'] == worker, 'Released worker SHA mismatch.')
        require(plan['models']['9b']['id'] == 'Qwen/Qwen3.5-9B' and
                plan['models']['9b']['revision'] == 'c202236235762e1c871ad0ccb60c8ee5ba337b9a' and
                plan['thinking'] is False and plan['sampling'] is False and plan['max_new_tokens'] == 64,
                'Executed model/OFF/primary64 contract mismatch.')
        protocol = reader.json(protocol_path)
        require(protocol['root_approved_scope'] is True and protocol['dataset_sha256'] == DATASET_SHA, 'Scientific scope/data binding mismatch.')
        panel_name = 'calibration_dataset.json' if stage == 'calibration' else 'locked_final_dataset.json' if stage == 'final' else 'discovery_dataset.json'
        require(job['dataset_sha256'] == protocol['panel_sha256'][panel_name], 'Executed panel is not the frozen V2 panel.')
        data_path = resolve_hash(reader, roots, job['dataset_file'], job['dataset_sha256'])
        data = reader.json(data_path)
        expected_count = 96 if stage in ('calibration', 'final') else 192
        require(len(data['cases']) == len({c['case_id'] for c in data['cases']}) == expected_count, 'Executed panel case count/uniqueness mismatch.')
        if stage in ('raw', 'fit_train'):
            require(reader.sha(run/'discovery/baseline.jsonl') == job['discovery_baseline_sha256'], 'Executed discovery-baseline dependency SHA mismatch.')
        if stage == 'fit_train':
            require(reader.sha(run/'localization/selected_sites.json') == job['selected_sites_sha256'], 'Executed selected-sites dependency SHA mismatch.')
        resume_receipt = None
        if configuration == 'raw_resume1':
            require(job['adapter_sha256'] == go['adapter_sha256'] == RECOVERY_BINDING['adapter_sha256'] and
                    reader.sha(work/'recovery1_adapter.py') == RECOVERY_BINDING['adapter_sha256'], 'Recovery adapter changed.')
            require(job['original_clock_reset'] is False and job['original_allocation_start_unix'] == RECOVERY_BINDING['original_start_unix'] and
                    job['expected_ledger'] == {'generations': 970, 'TF_forwards': 8} and job['maximum_new_generations'] == 18,
                    'Raw resume clock/physical-call envelope mismatch.')
            require(job['raw_prefix_sha256'] == RECOVERY_BINDING['raw_prefix_sha256'] and
                    job['raw_prefix_bytes'] == RECOVERY_BINDING['raw_prefix_bytes'], 'Raw preserved-prefix binding changed.')
            require(reader.sha(ROOT/go['audit_file']) == go['audit_sha256'], 'Raw-resume launch audit SHA mismatch.')
            audit = reader.json(ROOT/go['audit_file'])
            require(audit['audit_release'] is True and audit['source_actual_recovery_QA_audit_sha256'] == RECOVERY_BINDING['actual_QA_audit_sha256'] and
                    audit['job_sha256'] == reader.sha(job_path) and audit['missing_probe_ids'] == job['missing_probe_ids'], 'Resume does not bind the independently passed native-equivalence QA.')
            receipt_path = run/'raw_resume1_receipt.json'
            require(receipt_path.is_file(), 'Post-RAW zero-generation provenance checkpoint is not recovered yet.')
            resume_receipt = reader.json(receipt_path)
            expected_receipt = {'original_rows_preserved': 750, 'new_rows': 18, 'scientific_raw_rows': 768,
                'conservative_generation_ledger': 988, 'reserved_unobserved_original_attempts': 18,
                'original_config_bytes_unchanged': True, 'old_prefix_byteexact': True,
                'no_unrecovered_response_counted_as_observation': True}
            require(resume_receipt == expected_receipt, 'Post-RAW preservation/reservation proof mismatch.')
            original_configs = reader.json(run/'recovery1_qa/provenance.json')['original_raw_config_SHA256']
            require(all(reader.sha(run/'configs/raw'/name) == value for name, value in original_configs.items()), 'Original epoch1 RAW configuration was overwritten.')
        frozen = None
        if stage == 'calibration':
            path = resolve_hash(reader, roots, job['train_freeze_file'], job['train_freeze_sha256'])
            frozen = reader.json(path)
            require(frozen['frozen_before_calibration_input_release'] is True and frozen['root_protocol_sha256'] == PROTOCOL_SHA, 'Training shortlist was not frozen before calibration.')
            require(len(frozen['shortlist']) <= 2, 'Too many calibration policies.')
            fit_complete = reader.json(run/'fit_train/complete.json')
            require(fit_complete['train_freeze_sha256'] == reader.sha(path), 'Calibration shortlist differs from completed training freeze.')
        elif stage == 'final':
            path = resolve_hash(reader, roots, job['final_freeze_file'], job['final_freeze_sha256'])
            frozen = reader.json(path)
            require(frozen['policy_frozen_before_final_input_release'] is True and frozen['root_protocol_sha256'] == PROTOCOL_SHA, 'Policy was not frozen before final input release.')
            require(len(frozen['policies']) <= 2, 'Too many final policies.')
            require(len({p['policy_id'] for p in frozen['policies']}) == len(frozen['policies']), 'Duplicate final policy IDs.')
            cal_complete = reader.json(run/'calibration/complete.json')
            require(cal_complete['final_freeze_sha256'] == reader.sha(path), 'Final policy differs from completed calibration freeze.')
            for metadata in (job, go):
                for name in ('policy_freeze_verified', 'policy_frozen_before_final_input_release'):
                    if name in metadata:
                        require(metadata[name] is True, 'Explicit final policy-freeze proof is false.')
        # Completion files themselves contain aggregate calibration/final results.
        # Open them only AFTER the release, sources, inputs and policy SHA gates.
        completion = reader.json(complete_path)
        require(completion['stage'] == stage, 'Completion/executed stage mismatch.')
        if 'job_sha256' in completion:
            require(completion['job_sha256'] == reader.sha(job_path), 'Completion job SHA mismatch.')
        if stage == 'calibration':
            require(completion['actual_policy_count'] == len(frozen['shortlist']), 'Completed calibration policy count mismatch.')
        if stage == 'final':
            require(completion['frozen_policy_sha256'] == job['final_freeze_sha256'], 'Final completion/frozen-policy SHA mismatch.')
            require(completion['actual_unique_policy_count'] == len(frozen['policies']) and completion['controls'] == list(CONTROLS), 'Completed final policy/control panel mismatch.')
        if configuration == 'raw_resume1':
            require(completion['ledger'] == {'generations': 988, 'TF_forwards': 8}, 'Conservative raw-completion ledger mismatch.')
        return {**initial, 'status': 'gate_pass', 'completion': completion, 'job': job, 'GO': go,
                'plan': plan, 'protocol': protocol, 'data': data, 'frozen': frozen,
                'source_file': relative(data_path), 'job_sha256': reader.sha(job_path),
                'plan_sha256': reader.sha(plan_path), 'source_manifest_sha256': reader.sha(manifest_path),
                'active_configuration': configuration, 'recovery_provenance': resume_receipt}
    except (OSError, ValueError, KeyError, StopIteration) as exc:
        return {**initial, 'status': 'blocked_by_release_gate', 'reason': str(exc)}


def checked_rows(reader, path, cases, grader, stop, records, stage, condition,
                 keys=('case_id',), full_panel=False, baseline=False):
    rows = reader.rows(path, keys)
    check_rows(rows, cases, grader, stop, baseline)
    if full_panel:
        require({r['case_id'] for r in rows} == {c['case_id'] for c in cases} and
                len(rows) == len(cases), 'Completed cohort has missing/extra responses.')
    for row in rows:
        records.append({'phase': stage, 'condition': condition, 'source_file': relative(path), 'row': row})
    return rows


def arrays_from(reader, path, expected=None):
    import numpy as np
    if expected is not None:
        require(reader.sha(path) == expected, 'Array artifact hash mismatch.')
    with np.load(io.BytesIO(reader.raw(path)), allow_pickle=False) as archive:
        return {name: archive[name].copy() for name in archive.files}


def verify_control_vectors(folder, policy, reader, run):
    import numpy as np
    meta = reader.json(folder/'control_vector_metadata.json')
    proof = meta['vector_archive']
    path = resolve_hash(reader, [run.parent], proof['file'], proof['sha256'])
    values = arrays_from(reader, path, proof['sha256'])
    require(set(values) == set(CONTROLS) and meta['target_monitor_feature_ids'] == policy['feature_ids'], 'Control archive/basis coverage mismatch.')
    for name, vector in values.items():
        require(vector.shape == (4096,) and vector.dtype == np.float32 and np.isfinite(vector).all(), 'Invalid actual control vector.')
        require(math.isclose(float(np.linalg.norm(vector)), meta['directions'][name]['vector_norm'], rel_tol=3e-6, abs_tol=1e-7), 'Control-vector norm metadata mismatch.')
    source = resolve_hash(reader, [run.parent], policy['vector_file'], policy['vector_sha256'])
    original = arrays_from(reader, source, policy['vector_sha256'])
    require(np.array_equal(values['SAE_fixed'], original['SAE_vector']) and
            np.array_equal(values['reverse_SAE'], -values['SAE_fixed']) and
            not np.any(values['zero_identity']), 'SAE/reverse/zero control direction mismatch.')
    reference_norm = float(np.linalg.norm(values['SAE_fixed']))
    for name in CONTROLS[3:]:
        norm = float(np.linalg.norm(values[name]))
        if norm:
            require(math.isclose(norm, reference_norm, rel_tol=3e-6, abs_tol=1e-7), 'Nonzero raw/random control is not norm matched before dose/cap.')
        if name.startswith('random_'):
            item = meta['directions'][name]
            ids = item['control_feature_ids']
            require(len(ids) == len(set(ids)) == len(policy['feature_ids']) and
                    not set(ids)&set(policy['feature_ids']) and all(0 <= i < 65536 for i in ids), 'Random control selected invalid/overlapping dictionary IDs.')
            require(item['assigned_coefficients'] == policy['coefficients'] and item['seed'] == int(name.split('seed')[-1]), 'Random coefficient order/seed mismatch.')
    return meta


def compare_saved_metrics(saved, result):
    require(saved['native_TSP_count'] == result['TSP_correction']['denominator'] and
            saved['corrected_TSP_count'] == result['TSP_correction']['numerator'], 'Saved actual TSP counts differ from recomputation.')
    require(set(saved['corrected_worlds']) == set(result['corrected_TSP_world_ids']), 'Saved corrected-world identities differ.')
    require(saved['actual_total_correct'] == result['quality']['correct'], 'Saved total correctness differs.')
    for role in ROLES:
        require(saved['native_correct_by_role'][role] == result['preservation'][role]['native_correct'] and
                saved['actual_correct_by_role'][role] == result['preservation'][role]['edited_correct'] and
                set(saved['losses_by_role'][role]) == set(result['preservation'][role]['lost_world_ids']),
                'Saved role-preservation counts/identities differ.')
    require(set(saved['joint_T_C_CF_corrected_worlds']) == set(result['joint_world_ids']), 'Saved descriptive T+C+CF identities differ.')
    delivery = result['delivery']
    require(saved['delivery']['pass'] == delivery['delivery_gate_PASS'] and
            saved['delivery']['delivered_feature_ids'] == delivery['actually_delivered_feature_ids'],
            'Saved actual target-feature delivery differs.')
    require(saved['eligible'] == result['frozen_primary_eligibility_recomputed'], 'Saved frozen eligibility differs.')


def policy_result(rows, baseline, policy, control, reader, run, metadata, saved=None):
    for row in rows:
        require(row['policy_id'] == policy['policy_id'] and row['policy'] == policy and row['control'] == control,
                'Actual policy row differs from its frozen configuration.')
        for event in row['actual_edits']:
            require(event['layer'] == policy['layer'] and event['location'] == policy['location'] and
                    event['monitor_feature_ids'] == policy['feature_ids'], 'Actual edit/site/target monitor differs from policy.')
    base_by, edited = index_worlds(baseline), index_worlds(rows)
    result = compare_panel(rows, baseline)
    result['joint_world_ids'] = sorted(w for w in native_tsp(baseline)
        if all(correct(edited[w][role]) for role in ('control', 'trap', 'counterfactual')))
    result['corrected_diversity'] = diversity(result['corrected_TSP_world_ids'], metadata)
    result['native_TSP_diversity'] = diversity(native_tsp(baseline), metadata)
    edits, latent = edit_summary(rows, reader, run, policy['norm_cap_ratio'])
    targets = native_tsp(baseline)
    delivery = signed_delivery(targets, policy['feature_ids'], policy['coefficients'],
                               {w: z for w, z in latent.items() if w in targets})
    result.update(policy_id=policy['policy_id'], checkpoint_id=policy['checkpoint_id'],
                  policy=policy, control=control, evaluation_roles=policy.get('evaluation_roles', ['training_diagnostic']),
                  actual_edits=edits, delivery=delivery, descriptive_strata=strata(rows, baseline, metadata))
    no_harm = not any(p['harm']['numerator'] for p in result['preservation'].values())
    normal = result['quality']['valid'] == result['quality']['EOS'] == len(rows)
    behavior = bool(result['TSP_correction']['numerator'] >= 2 and
                    len(result['corrected_diversity']['context_counts']) >= 2 and no_harm and normal and
                    result['preservation']['counterfactual']['native_correct'] >= 2)
    result['frozen_behavior_eligibility_recomputed'] = behavior
    result['frozen_primary_eligibility_recomputed'] = bool(behavior and policy['mechanism_gate'] and delivery['delivery_gate_PASS'])
    result['eligibility_recomputation_selects_no_policy'] = True
    if saved is not None:
        compare_saved_metrics(saved, result)
        result['executed_frozen_gate_metrics'] = saved
    if control == 'zero_identity':
        native = {r['case_id']: r for r in baseline}
        require(all(r['generated_ids'] == native[r['case_id']]['generated_ids'] for r in rows), 'Zero identity changed actual generated IDs.')
        result['zero_identity_exact_generated_IDs'] = True
    return result


def summarize_qa(gate, reader, run, grader, stop, records):
    rows = checked_rows(reader, run/'qa/results.jsonl', gate['data']['cases'], grader, stop,
                        records, 'qa', 'runtime_QA', keys=('qa_label',))
    require(len(rows) == gate['completion']['responses'] == 8, 'QA physical response count mismatch.')
    by = {r['qa_label']: r for r in rows}
    expected = {'native_control', 'native_trap', 'zero_workforce', 'zero_first_content', 'self_T_prompt',
                'L31_readout_C_copy', 'L31_workforce_C_negative', 'bounded_nonzero_unit'}
    require(set(by) == expected, 'QA condition coverage mismatch.')
    for name in ('native_control', 'native_trap'):
        _, available = read_capture(reader, run, by[name])
        require(available.all(), 'QA did not actually capture all32 layers at all3 positions.')
    for name in ('zero_workforce', 'zero_first_content', 'self_T_prompt', 'L31_workforce_C_negative'):
        require(by[name]['generated_ids'] == by['native_trap']['generated_ids'], 'QA identity/earlier-final-layer behavior changed.')
    edit_stats, _ = edit_summary(rows, reader, run)
    for name in ('zero_workforce', 'zero_first_content', 'bounded_nonzero_unit'):
        actual_state(reader, run, by[name]['actual_edits'][0], .1)
    require(gate['completion']['all_weights_frozen'] is True and gate['completion']['readout_donor_logits_exact'] is True, 'QA frozen-weight/readout checks failed.')
    def logits(row):
        path = run.parent/row['first_content_logits_file']
        return arrays_from(reader, path, row['first_content_logits_sha256'])['logits']
    import numpy as np
    require(np.array_equal(logits(by['native_control']), logits(by['L31_readout_C_copy'])), 'QA readout patch did not reproduce donor logits.')
    return {'status': 'complete', 'responses': len(rows), 'quality': quality(rows), 'actual_edits': edit_stats,
            'native_readout_logits_exact': True, 'earlier_L31_negative_exact_IDs': True,
            'QA_TSP_not_required': True, 'condition_labels': sorted(by)}


def summarize_raw(gate, baseline, reader, run, grader, stop, records, metadata):
    selected = reader.json(run/'discovery/selection.json')
    seeds = set(selected['seed_worlds'])
    sites_path = run/'localization/selected_sites.json'
    sites = reader.json(sites_path)
    if not seeds:
        require(gate['completion']['raw_generation_rows'] == 0 and not sites['sites'], 'Empty raw cohort contains claimed interventions/sites.')
        return {'status': 'complete', 'grid_cells': 0, 'target_worlds': [], 'cells': [],
                'actual_response_rows': 0,
                'reason': 'No eligible native discovery TSP targets; no grid was actually tested.', 'selected_sites': []}, []
    path = run/'raw/results.jsonl'
    if RECOVERY_REQUIRED:
        binding = RECOVERY_BINDING
        require(sha(reader.raw(path)[:binding['raw_prefix_bytes']]) == binding['raw_prefix_sha256'],
                'Merged raw cohort did not preserve original750 bytes exactly.')
    rows = checked_rows(reader, path, gate['data']['cases'], grader, stop, records, 'raw', 'direct_C_oracle', keys=('probe_id',))
    require(len(rows) == len(seeds)*96 == gate['completion']['raw_generation_rows'], 'Completed raw-grid row count mismatch.')
    require(sites['source_raw_sha256'] == reader.sha(path), 'Selected sites do not bind actual raw grid.')
    if RECOVERY_REQUIRED:
        new_rows = [r for r in rows if r.get('recovery_epoch') == 2]
        require(len(new_rows) == 18 and {r['probe_id'] for r in new_rows} == set(gate['job']['missing_probe_ids']) and
                all(r['recovery_adapter_sha256'] == RECOVERY_BINDING['adapter_sha256'] and
                    r['original_prefix_sha256'] == RECOVERY_BINDING['raw_prefix_sha256'] and
                    r['resume_job_sha256'] == RECOVERY_BINDING['resume_job_sha256'] for r in new_rows),
                'Recovered RAW tail changed its predeclared18 keys/source provenance.')
        require(all(r.get('recovery_epoch') is None for r in rows[:750]), 'Original750 rows were relabelled/rewritten.')
    grouped = collections.defaultdict(list)
    for row in rows:
        require(row['world_id'] in seeds, 'Raw-grid target was not a frozen discovery seed.')
        grouped[(row['layer'], row['location'])].append(row)
    result = raw_grid_summary(grouped, baseline, metadata, {c['case_id']: c for c in gate['data']['cases']}, reader, run)
    result['selected_sites'] = sites['sites']
    result['selection_source_sha256'] = reader.sha(sites_path)
    result['recovery_provenance'] = gate.get('recovery_provenance')
    result['actual_merged_raw_sha256'] = reader.sha(path)
    result['repeated_location_attempts'] = {
        location: {'generated_attempts': len(rr := [r for r in rows if r['location'] == location]),
                   'outcomes': dict(collections.Counter(r['grade']['outcome'] for r in rr)),
                   'quality': quality(rr),
                   'independent_target_worlds': len({r['world_id'] for r in rr}),
                   'interpretation': 'Repeated layer probes of the same frozen target worlds; not independent question counts.'}
        for location in LOCATIONS}
    return result, rows


def summarize_fit(gate, baseline, raw_rows, reader, run, grader, stop, records, metadata, work=WORK):
    root = run/'fit_train'
    freeze_path = root/'train_freeze.json'
    require(reader.sha(freeze_path) == gate['completion']['train_freeze_sha256'], 'Completed training-freeze SHA mismatch.')
    freeze = reader.json(freeze_path)
    require(freeze['root_protocol_sha256'] == PROTOCOL_SHA and freeze['frozen_before_calibration_input_release'] is True, 'Training freeze does not bind the pre-calibration protocol.')
    selection = reader.json(run/'discovery/selection.json')
    sites = reader.json(run/'localization/selected_sites.json')['sites']
    require(len(sites) == gate['completion']['selected_site_count'], 'Completed selected-site count mismatch.')
    require(freeze['source_discovery_sha256'] == reader.sha(run/'discovery/baseline.jsonl') and
            freeze['source_sites_sha256'] == reader.sha(run/'localization/selected_sites.json'), 'Training freeze source-data/site SHA mismatch.')
    source_cases = {c['case_id']: c for c in gate['data']['cases']}
    panel = [c for c in gate['data']['cases'] if c['world_id'] in selection['train_worlds']]
    panel_base = [r for r in baseline if r['world_id'] in selection['train_worlds']]
    require(sorted(c['case_id'] for c in panel) == freeze['train_panel_case_ids'] and len(panel) <= 48, 'Training actual panel changed.')
    require(len(freeze['all_policies']) == gate['completion']['actual_policy_count'] <= 8, 'Actual policy count differs from completed training freeze.')
    cp_catalog = reader.json(work/'bundle/SAE_catalog.json')['checkpoints']
    site_cp = []
    policies = []
    raw_reference = {(r['world_id'], r['layer'], r['location']): r for r in raw_rows}
    folders = sorted(root.glob('*/checkpoint.json'))
    require(len(folders) == 2*len(sites), 'Completed fitting did not cover K50/K100 at every selected site.')
    labels = ('self_T_identity', 'raw_C_oracle', 'full_SAE_C_minus_T_oracle',
              'reconstruction_error_difference_only', 'T_reconstruction_only',
              'wrong_world_C_same_gold_different_N', 'wrong_world_C_different_gold_same_N')
    for cp_path in folders:
        folder = cp_path.parent
        cp = reader.json(cp_path)
        require(cp == cp_catalog[cp['checkpoint_id']], 'Executed SAE checkpoint metadata differs from frozen catalog.')
        q = verify_reconstruction_quality(reader.json(folder/'quality.json'), baseline, reader, run)
        site = {'layer': q['layer'], 'location': q['location']}
        require(any(s['layer'] == site['layer'] and s['location'] == site['location'] for s in sites), 'Fitted SAE is not at a frozen selected site.')
        decomp = checked_rows(reader, folder/'decomposition.jsonl', gate['data']['cases'], grader, stop,
                             records, 'fit_train', folder.name+'/decomposition', keys=('world_id', 'decomposition_label'))
        require(len(decomp) == len(selection['seed_worlds'])*len(labels), 'Completed decomposition row count mismatch.')
        table = []
        for label in labels:
            rr = [r for r in decomp if r['decomposition_label'] == label]
            require({r['world_id'] for r in rr} == set(selection['seed_worlds']), 'Decomposition condition omitted a target world.')
            require(all(r['checkpoint_id'] == cp['checkpoint_id'] and r['layer'] == site['layer'] and r['location'] == site['location'] for r in rr), 'Decomposition checkpoint/site metadata mismatch.')
            if label == 'self_T_identity':
                native = {r['case_id']: r for r in baseline}
                require(all(r['generated_ids'] == native[r['case_id']]['generated_ids'] for r in rr), 'Decomposition self identity changed outputs.')
            if label == 'raw_C_oracle':
                require(all(r['generated_ids'] == raw_reference[(r['world_id'], site['layer'], site['location'])]['generated_ids'] for r in rr), 'Decomposition raw oracle did not replicate its localization output.')
            summary = oracle_outcomes(rr, baseline, metadata, source_cases)
            edits, _ = edit_summary(rr, reader, run)
            table.append({'condition': label, **summary, 'actual_edits': edits,
                          'uses_privileged_C_donor': label not in ('self_T_identity', 'T_reconstruction_only')})
        algebra = reader.json(folder/'decomposition_algebra.json')
        require({r['world_id'] for r in algebra} == set(selection['seed_worlds']), 'Decomposition algebra-proof cohort mismatch.')
        raw_cell = next(c for c in table if c['condition'] == 'raw_C_oracle')
        sparse_cell = next(c for c in table if c['condition'] == 'full_SAE_C_minus_T_oracle')
        mechanism = bool(raw_cell['TSP_correction']['numerator'] >= 2 and
                         len(raw_cell['corrected_diversity']['context_counts']) >= 2 and
                         sparse_cell['TSP_correction']['numerator'] >= 2 and
                         len(sparse_cell['corrected_diversity']['context_counts']) >= 2)
        contrast_meta = reader.json(folder/'contrast_metadata.json')
        contrast_arrays = arrays_from(reader, folder/'contrasts.npz')
        pool = reader.json(folder/'pool.json')
        features = feature_descriptions(pool['features'], contrast_arrays, contrast_meta['all_fit_ids'],
                                        contrast_meta['available_fit_ids'], metadata)
        proposals = reader.json(folder/'feature_proposals.json')
        tf_path = folder/'individual_TF.jsonl'
        tf = reader.rows(tf_path, ('world_id', 'feature_id')) if tf_path.is_file() else []
        for proposal in proposals['all']:
            values = [r for r in tf if r['feature_id'] == proposal['feature_id']]
            require(len(values) == proposal['scored_world_count'], 'Individual-secondary scoring count mismatch.')
            for value in values:
                require(value['world_id'] in selection['seed_worlds'] and value['secondary_only'] is True, 'Secondary proposal used an out-of-cohort world.')
                require(math.isclose(value['margin']-value['baseline_margin'], value['margin_gain'], abs_tol=1e-7, rel_tol=1e-6), 'Secondary full-answer margin-gain arithmetic mismatch.')
            mean = sum(r['margin_gain'] for r in values)/len(values) if values else None
            require((mean is None and proposal['mean_margin_gain'] is None) or
                    math.isclose(mean, proposal['mean_margin_gain'], abs_tol=1e-7, rel_tol=1e-6), 'Proposal score mean mismatch.')
            proposal['descriptive_sum_margin_gain'] = sum(r['margin_gain'] for r in values) if values else None
        require(len(proposals['selected']) <= 4 and all(x['mean_margin_gain'] is not None and x['mean_margin_gain'] > 0 for x in proposals['selected']), 'Frozen proposal bundle violates positive-effect/count bounds.')
        fitted = {'analysis_id': folder.name, 'checkpoint': cp, 'site': site, 'quality': q,
                  'decomposition': table, 'decomposition_algebra': algebra,
                  'sparse_mechanism_gate_recomputed': mechanism, 'contrast_metadata': contrast_meta,
                  'fit_TSP_diversity': diversity(contrast_meta['all_fit_ids'], metadata),
                  'available_fit_TSP_diversity': diversity(contrast_meta['available_fit_ids'], metadata),
                  'stable_pool_metadata': {k: v for k, v in pool.items() if k != 'features'},
                  'feature_support': features, 'feature_proposals': proposals,
                  'secondary_rows': len(tf), 'nuisance_syntax_confounded': not contrast_meta['nuisance_gate_pass']}
        for policy in freeze['all_policies']:
            if policy['checkpoint_id'] != cp['checkpoint_id'] or policy['location'] != site['location'] or policy['layer'] != site['layer']:
                continue
            require(policy['feature_ids'] == [p['feature_id'] for p in proposals['selected']] and
                    policy['coefficients'] == [p['coefficient'] for p in proposals['selected']] and
                    policy['mechanism_gate'] == mechanism and policy['SAE_checkpoint_sha256'] == cp['sha256'],
                    'Actual fixed policy differs from its selected feature proposal/mechanism checkpoint.')
            vector = arrays_from(reader, run.parent/policy['vector_file'], policy['vector_sha256'])
            import numpy as np
            require(vector['feature_ids'].tolist() == policy['feature_ids'] and
                    np.array_equal(vector['coefficients'], np.asarray(policy['coefficients'], dtype=np.float32)), 'Fixed vector feature/coefficient archive mismatch.')
            require(reader.sha(run.parent/policy['contrasts_file']) == policy['contrasts_sha256'], 'Frozen contrast archive SHA mismatch.')
            path = folder/f'train_dose{policy["dose"]:g}.jsonl'
            actual = checked_rows(reader, path, panel, grader, stop, records, 'fit_train', policy['policy_id'], full_panel=True)
            result = policy_result(actual, panel_base, policy, 'SAE_fixed', reader, run, metadata,
                                   reader.json(folder/f'metrics_dose{policy["dose"]:g}.json'))
            result['analysis_id'] = folder.name
            result['fit_TSP_diversity'] = fitted['fit_TSP_diversity']
            policies.append(result)
        site_cp.append(fitted)
    require({p['policy_id'] for p in policies} == {p['policy_id'] for p in freeze['all_policies']}, 'Not all executed training policies were summarized.')
    return {'status': 'complete', 'site_checkpoint_analyses': site_cp, 'policies': policies,
            'actual_policy_count': len(policies), 'actual_train_panel': summarize_baseline(panel_base),
            'training_baseline_is_reused_discovery_not_extra_calls': True,
            'training_freeze': freeze, 'training_freeze_sha256': reader.sha(freeze_path),
            'policy_selection_by_reporter': False}


def summarize_released_panel(gate, reader, run, grader, stop, records, metadata):
    stage, frozen, data = gate['stage'], gate['frozen'], gate['data']
    baseline = checked_rows(reader, run/stage/'baseline.jsonl', data['cases'], grader, stop,
                            records, stage, 'native_baseline', full_panel=True, baseline=True)
    policy_list = frozen['shortlist'] if stage == 'calibration' else frozen['policies']
    actual = []
    frozen_sha = gate['job']['train_freeze_sha256'] if stage == 'calibration' else gate['job']['final_freeze_sha256']
    for policy in policy_list:
        controls = ('SAE_fixed',) if stage == 'calibration' else CONTROLS
        for control in controls:
            folder = run/stage/policy['policy_id']
            path = folder/'results.jsonl' if stage == 'calibration' else folder/(control+'.jsonl')
            rows = checked_rows(reader, path, data['cases'], grader, stop, records, stage,
                                policy['policy_id']+'/'+control, full_panel=True)
            require(all(r['frozen_policy_sha256'] == frozen_sha and
                        r['original_target_monitor_feature_ids'] == policy['feature_ids'] for r in rows),
                    'Released rows use a different frozen policy/target monitor.')
            saved = reader.json(folder/'metrics.json' if stage == 'calibration' else folder/(control+'_metrics.json'))
            result = policy_result(rows, baseline, policy, control, reader, run, metadata, saved)
            result['evaluation_roles'] = policy.get('evaluation_roles', ['candidate_main'])
            result['actual_control_feature_ids'] = rows[0]['control_feature_ids'] if rows else None
            if stage == 'final':
                control_meta = verify_control_vectors(folder, policy, reader, run)
                require(control_meta['target_monitor_feature_ids'] == policy['feature_ids'], 'Control vector metadata monitors a different target basis.')
                require(all(r['control_feature_ids'] == control_meta['directions'][control]['control_feature_ids'] for r in rows), 'Applied control feature IDs differ from frozen control vector metadata.')
                require(all(r['control_metadata'] == control_meta['directions'][control] for r in rows), 'Actual control row metadata differs from archived control direction.')
                result['control_vector_metadata'] = control_meta['directions'][control]
            actual.append(result)
    final_decision = None
    if stage == 'calibration':
        decision_path = run/'calibration/final_freeze.json'
        require(reader.sha(decision_path) == gate['completion']['final_freeze_sha256'], 'Completed calibration final-decision SHA mismatch.')
        final_decision = reader.json(decision_path)
        require(final_decision['policy_frozen_before_final_input_release'] is True and
                final_decision['root_protocol_sha256'] == PROTOCOL_SHA, 'Calibration decision did not freeze before final release.')
    return {'status': 'complete', 'baseline': summarize_baseline(baseline),
            'descriptive_baseline_strata': baseline_strata(baseline, metadata),
            'native_TSP_diversity': diversity(native_tsp(baseline), metadata), 'policies': actual,
            'unique_frozen_policy_count': len(policy_list), 'frozen_policy_metadata': frozen,
            'final_policy_freeze_after_calibration': final_decision,
            'frozen_policy_sha256': frozen_sha, 'main_identity_is_unchanged_native_reference': True,
            'policy_selection_by_reporter': False}


def markdown(result):
    lines = ['# Qwen9B aligned-site SAE study: completed evidence only', '',
             f'Status: **{result["status"]}**. Reporter model/API calls: 0. Policy selection by reporter: false.', '',
             'V2 contains 96 work-rate context worlds and 384 C/T/CF/P inputs. The unqueried V1 draft was superseded before any model call and is not another tested cohort.', '',
             '| Split | Context worlds | Unique C/T calculations | C/T gold labels |', '| --- | ---: | ---: | --- |']
    for name, part in result['design']['partitions'].items():
        lines.append(f'| {name} | {part["context_worlds"]} | {part["unique_calculations"]} | {", ".join(part["gold_labels"])} |')
    lines += ['', 'Calibration calculations are disjoint from discovery. All 24 final calculations occur in discovery; final tests new contexts/wording with seen calculations. All stages share the same four original C/T gold labels; CF gold changes as specified below.', '',
              'Primary C/T gold and lure are all two-digit even composite numbers. CF gold is two-digit; CF designated lures are two-digit in 32 worlds and three-digit in 64. Decimal-class matching does not prove tokenizer-token matching or remove every numeric prior.', '']
    dates = result.get('execution_dates', {})
    lines += [f'Actual allocation-clock start (KST): {dates.get("start_KST") or "N/A"}. Final phase-complete status: {dates.get("final_phase_complete_status_KST") or "N/A"}. Runtime inactive verified: {dates.get("runtime_inactive_verified_KST") or "N/A"}. The study/file name remains 1119 when execution continues after midnight.', '']
    full_native = result.get('full_native_dataset', {})
    if full_native.get('status') == 'complete':
        native = full_native['baseline'];div = full_native['native_TSP_diversity']
        lines += [f'All 96 native worlds completed: C/T/CF/P correct '+ '/'.join(str(native['correct_by_role'][r]) for r in ROLES)+
                  f'; strict TSP {native["TSP_count"]}/96, representing {div["distinct_calculations"]} unique original C/T calculations. The complete bank has 48 unique calculations; this is not 96 independent numeric trials.', '']
    for stage in STAGES:
        phase = result['stages'][stage]
        lines += [f'## {stage}', '']
        if phase['status'] != 'complete':
            lines += [f'{phase["status"]}: {phase.get("reason", "N/A")}. Response files opened: {phase.get("response_files_opened", False)}.', '']
            continue
        if stage == 'qa':
            lines += [f'{phase["responses"]} actual QA responses. Zero/self and earlier-token L31 checks reproduce native token IDs; L31 content copy reproduces donor next-token logits. QA does not require a TSP example.', '']
        elif stage == 'discovery':
            b = phase['baseline']
            lines += [f'Native baseline: {b["worlds"]} worlds, {b["responses"]} responses, {b["TSP_count"]} strict TSP. Native correct C/T/CF/P: ' + '/'.join(str(b['correct_by_role'][r]) for r in ROLES)+'.', '',
                      f'Frozen oracle seeds: {len(phase["selection"]["seed_worlds"])}; actual-steering panel: {len(phase["selection"]["train_worlds"])} worlds.', '']
        elif stage == 'raw':
            lines += [f'Actually generated localization rows: {phase["actual_response_rows"]}. Target worlds: {len(phase["target_worlds"])}. Selected sites are copied from the frozen runtime selection; this report chooses none.', '',
                      'The heatmap uses actual generated target answers. L31 first-content is marked as a readout positive control and excluded from primary site selection.', '']
            recovery = phase.get('recovery_provenance')
            if recovery:
                lines += [f'The first allocation disappeared for an unknown reason. Its first {recovery["original_rows_preserved"]} RAW rows were retained byte-exact; only the {recovery["new_rows"]} missing rows were regenerated after an independently verified, exact native-state recovery QA. The sequential replacement allocation used the original allocation clock and immutable scientific source. The completed RAW-stage conservative generation ledger is {recovery["conservative_generation_ledger"]}, including {recovery["reserved_unobserved_original_attempts"]} potentially executed original calls whose outputs were not recovered or used as observations.', '']
            lines += ['| Patch position | Repeated layer attempts | Correct | Lure | Other numeric error | Independent target worlds |',
                      '| --- | ---: | ---: | ---: | ---: | ---: |']
            for location, aggregate in phase.get('repeated_location_attempts', {}).items():
                counts = aggregate['outcomes']
                lines += [f'| {location} | {aggregate["generated_attempts"]} | {counts.get("correct", 0)} | {counts.get("lure", 0)} | {counts.get("other_incorrect", 0)} | {aggregate["independent_target_worlds"]} |']
            lines += ['', 'These repeated layer attempts do not increase the number of independent situations. Oracle patches edit T only, so C/CF/P preservation is untested here.', '']
            if phase.get('reason'):
                lines += [phase['reason'], '']
        if stage == 'fit_train':
            lines += ['| Site / SAE | Centered FVU | Raw C recovery | Full SAE recovery | Error-only recovery | T reconstruction recovery | Nuisance available |',
                      '| --- | ---: | ---: | ---: | ---: | ---: | --- |']
            for analysis in phase['site_checkpoint_analyses']:
                table = {r['condition']: r for r in analysis['decomposition']}
                fvu = analysis['quality']['centered_FVU']
                def cell(label):return display(table[label]['TSP_correction'])
                lines += [f'| {analysis["analysis_id"]} | {"N/A" if fvu is None else f"{fvu:.5g}"} | {cell("raw_C_oracle")} | {cell("full_SAE_C_minus_T_oracle")} | {cell("reconstruction_error_difference_only")} | {cell("T_reconstruction_only")} | {not analysis["nuisance_syntax_confounded"]} |']
            lines += ['', 'Each selected-site decomposition also saves self-identity and both wrong-world donor conditions in JSON, including actual edit coverage and donor-gold emission. Oracle donors are privileged; these are not heldout fixed-vector interventions.', '',
                      'FVU divides reconstruction-error energy by cohort-centered native activation energy. Relative squared error uses uncentered state energy instead. Reconstruction quality is descriptive; the frozen sparse-mechanism gate requires actual raw and full-SAE recovery.', '']
            lines += ['| Site / SAE | Donor / identity condition | Target TSP corrected | Applied edits | Donor-gold emission among applied edits |',
                      '| --- | --- | ---: | ---: | ---: |']
            for analysis in phase['site_checkpoint_analyses']:
                for condition in analysis['decomposition']:
                    if condition['condition'] in ('self_T_identity', 'wrong_world_C_same_gold_different_N', 'wrong_world_C_different_gold_same_N'):
                        lines += [f'| {analysis["analysis_id"]} | {condition["condition"]} | {display(condition["TSP_correction"])} | {condition["actual_edits"]["actual_edits"]} | {display(condition["oracle_donor_gold_emission_edited_only"])} |']
            lines += ['', 'Wrong-donor emission is descriptive. At workforce end, per-worker rate values and workload facts are still in the future; donor gold is a label of its complete world and is not yet specified in that captured prefix. T-only oracle conditions do not measure C/CF/P preservation.', '']
        if stage in ('calibration', 'final'):
            b = phase['baseline']
            lines += [f'Native baseline: {b["worlds"]} worlds, {b["TSP_count"]} strict TSP; C/T/CF/P correct: '+ '/'.join(str(b['correct_by_role'][r]) for r in ROLES)+'.', '']
        if stage in ('fit_train', 'calibration', 'final'):
            lines += ['| Policy (role) / checkpoint / control | TSP worlds corrected (unique math) | T+C+CF correct | Total correct | C harm | T harm | CF harm | P harm | Valid / EOS / parse | Truncated | Selected → delivered target IDs |',
                      '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |']
            for p in phase['policies']:
                q = p['quality'];pr = p['preservation']
                delivered = ','.join(map(str, p['delivery']['actually_delivered_feature_ids'])) or 'none'
                selected = ','.join(map(str, p['policy']['feature_ids']))
                recovery = display(p['TSP_correction'])
                if p['TSP_correction']['denominator']:
                    recovery += f' ({p["corrected_diversity"]["distinct_calculations"]})'
                lines += [f'| {p["policy_id"]} ({",".join(p["evaluation_roles"])}) / {p["checkpoint_id"]} / {p["control"]} | {recovery} | {display(p["descriptive_TSP_correction_with_C_and_CF_correct"])} | {q["correct"]}/{q["responses"]} | '+
                          ' | '.join(display(pr[r]['harm']) for r in ROLES)+
                          f' | {q["valid"]}/{q["EOS"]}/{q["parseable"]} of {q["responses"]} | {q["truncated"]} | {selected} → {delivered} |']
            if not phase['policies']:
                lines += ['No feature policy was executed in this phase. Policy outcomes remain N/A.']
            lines += ['', 'Harm denominators contain native-correct answers only. Newly correct CF answers are recorded separately from preserved native-correct CF answers. The T+C+CF measure is descriptive and changes no selection rule.', '',
                      'Delivered IDs refer to the original target features in their specific SAE dictionary. Reverse/raw/random controls monitor those same original IDs; their perturbation feature IDs are separate. Missing edit states stay unavailable and contribute zero signed delivery over all native TSP.', '']
        if stage == 'final':
            lines += [f'Frozen main policy: `{phase["frozen_policy_metadata"]["main_policy"].get("kind", "fixed_SAE_vector")}`. Main identity is the native baseline, not an extra generated cohort. Identical main/diagnostic configurations are generated once.', '']
    lines += ['## Interpretation and evidence', '',
              'All activations are actual post-block states. Workforce-end C/T both have completed the worker-count fact; T additionally has an unfinished rate subject. At prompt end and naturally observed first content all question facts have been read. Prefix scopes and real token offsets are retained in source artifacts.', '',
              'The preregistered FP32 decomposition is raw C-T = reconstructed C-T + reconstruction-error difference, before BF16 rounding. Completed SAE stages provide actual algebra proofs and saved-state checks. Decoder-vector addition is not exact latent clamping.', '',
              'Support, fit and corrected-world tables in JSON report context, worker-count and exact-gold diversity. Success limited to one gold label is labelled as such. Two contexts alone do not establish a general work-rate trap feature, an individual feature meaning, or repaired internal reasoning.', '',
              'The public SAE targets Qwen3.5-9B-Base; the analyzed model is Qwen3.5-9B. Dictionary-specific feature IDs are not interchangeable across K/layers. Oracle readout controls and wrong donors limit interpretation of answer donation.', '',
              'Raw English outputs are unchanged in case_outcomes.jsonl. Source/read hashes, explicit missingness, policy roles, actual delivery per feature and all denominators are saved in summary.json and source_read_log.json.', '']
    return '\n'.join(lines)


def runtime_evidence(reader, base, verified):
    dates = {'start_KST': None, 'final_phase_complete_status_KST': None, 'runtime_inactive_verified_KST': None,
             'date_scope': 'Actual KST execution dates; 1119 is the original study identity, not a clock reset.'}
    def kst(value):
        if value is None:
            return None
        dt = datetime.fromtimestamp(value, timezone.utc) if isinstance(value, (int, float)) else datetime.fromisoformat(value.replace('Z', '+00:00'))
        return dt.astimezone(timezone(timedelta(hours=9))).isoformat()
    start_path = base/'verified_remote/runtime_start.json'
    if start_path.is_file():
        dates['start_KST'] = kst(reader.json(start_path)['unix'])
    for path in (base/'verified_remote/status.json', base/'live_status.json'):
        if path.is_file():
            value = reader.json(path)
            if 'final' in verified and value.get('stage') == 'phase_complete' and value.get('stage_completed') == 'final':
                dates['final_phase_complete_status_KST'] = kst(value.get('time'))
                break
    resource = None
    cleanup = base/'owned_runtime_cleanup.json'
    if cleanup.is_file():
        value = reader.json(cleanup)
        moment = value.get('allocation_absence_confirmed_UTC')
        if moment is None and value.get('operator_stop_issued') is True:
            moment = value.get('after_stop_UTC')
        dates['runtime_inactive_verified_KST'] = kst(moment)
        resource = {k: value.get(k) for k in ('operator_stop_issued', 'stop_not_issued', 'termination_cause',
                    'termination_actor', 'after_owned_assignment_active', 'after_active_assignments',
                    'elapsed_until_release_check_seconds', 'under_original_4h_cap')}
        resource['interpretation'] = 'Only the recorded resource observations are reported. An absence check does not establish who terminated the runtime or its exact termination time.'
    return dates, resource


def report(base, work, output):
    reader, records = Reader(), []
    require(reader.sha(DATASET) == DATASET_SHA, 'V2 source dataset SHA mismatch.')
    data = reader.json(DATASET)
    design, metadata = design_profile(data)
    result = {'status': 'no_completed_model_evidence', 'study': '2026-11-19 aligned-site V2 Qwen9B SAE',
              'reporter_source_sha256': sha(Path(__file__).read_bytes()), 'root_protocol_sha256': PROTOCOL_SHA,
              'dataset_sha256': DATASET_SHA, 'design': design, 'answer_class_audit': data['answer_class_audit'],
              'superseded_unqueried_v1': data['superseded_unqueried_v1'], 'stages': {},
              'new_model_or_API_calls_by_reporter': 0, 'policy_selection_by_reporter': False}
    run = base/'verified_remote/run'
    verified, baseline, raw_rows, recovery = set(), None, [], None
    grader = None
    stop = set()
    for stage in STAGES:
        access_start = len(reader.access)
        if stage == 'raw' and RECOVERY_REQUIRED:
            recovery = recovery_qa(reader, base, work, [c for c in data['cases'] if c['analysis_split'] == 'discovery'],
                                   grader, stop, records, verified)
            result['infrastructure_recovery'] = recovery
        gate = phase_gate(reader, base, work, stage, verified, recovery)
        if gate['status'] != 'gate_pass':
            gate['source_hashes'] = [reader.log[p] for p in sorted(set(reader.access[access_start:]))]
            result['stages'][stage] = gate
            continue
        try:
            if grader is None:
                grader = load_grader(reader, work/'bundle/native_base.py')
            stop_receipt = reader.json(run/'tokenizer_receipt.json')
            require(stop_receipt['enable_thinking'] is False and stop_receipt['forced_prefix'] is False and stop_receipt['greedy'] is True,
                    'Actual tokenizer/mode receipt differs from frozen OFF/natural-prefix contract.')
            stop = set(stop_receipt['stop_token_ids'])
            if stage == 'qa':
                phase = summarize_qa(gate, reader, run, grader, stop, records)
            elif stage == 'discovery':
                baseline = checked_rows(reader, run/'discovery/baseline.jsonl', gate['data']['cases'], grader, stop,
                                        records, stage, 'native_baseline', full_panel=True, baseline=True)
                for row in baseline:
                    if row['role'] in ('control', 'trap'):
                        read_capture(reader, run, row)
                selection = reader.json(run/'discovery/selection.json')
                require(set(selection['native_TSP_worlds']) == native_tsp(baseline), 'Executed discovery TSP selection differs from native grading.')
                prompts_path = run/'discovery/prompts.json'
                prompt_proofs = reader.json(prompts_path)
                endpoints = {}
                for role in ('control', 'trap'):
                    details = []
                    for row in baseline:
                        if row['role'] != role:
                            continue
                        proof = prompt_proofs[row['case_id']]
                        anchor = proof['anchor_proof']['workforce_fact_end']
                        position = anchor['token_index'];token_id = anchor['token_id']
                        start, end = anchor['token_offset']
                        require(proof['input_ids'][position] == token_id and proof['offsets'][position] == [start, end],
                                'Workforce endpoint vocab ID/sequence index/offset proof mismatch.')
                        details.append({'case_id': row['case_id'], 'vocabulary_token_id': token_id,
                                        'sequence_position_index': position, 'surface': proof['text'][start:end]})
                    endpoints[role] = {'observations': len(details),
                        'vocabulary_token_ID_counts': dict(collections.Counter(str(x['vocabulary_token_id']) for x in details)),
                        'surface_counts': dict(collections.Counter(x['surface'] for x in details)),
                        'sequence_position_index_range': [min(x['sequence_position_index'] for x in details), max(x['sequence_position_index'] for x in details)] if details else None,
                        'actual_case_details': details}
                phase = {'status': 'complete', 'baseline': summarize_baseline(baseline), 'selection': selection,
                         'capture_available_by_location': {loc: sum(bool(r['capture_available'][i]) for r in baseline if r['role'] in ('control', 'trap')) for i, loc in enumerate(LOCATIONS)},
                         'descriptive_strata': baseline_strata(baseline, metadata),
                         'preselected_train_panel_native_baseline': summarize_baseline([r for r in baseline if r['world_id'] in selection['train_worlds']]),
                         'selected_TSP_diversity': diversity(selection['seed_worlds'], metadata),
                         'all_native_TSP_diversity': diversity(selection['native_TSP_worlds'], metadata),
                         'workforce_endpoint_token_proof': {'source_sha256': reader.sha(prompts_path), 'by_role': endpoints,
                             'interpretation': 'Vocabulary token IDs are not sequence positions. The same completed worker-count fact does not match endpoint token identity, grammar or full prefix information. This is an interpretation limitation, not an established cause of fixed-vector failure.'}}
            elif stage == 'raw':
                phase, raw_rows = summarize_raw(gate, baseline, reader, run, grader, stop, records, metadata)
                result['raw_localization'] = phase
            elif stage == 'fit_train':
                phase = summarize_fit(gate, baseline, raw_rows, reader, run, grader, stop, records, metadata, work)
            else:
                phase = summarize_released_panel(gate, reader, run, grader, stop, records, metadata)
                if stage == 'final':
                    result['final'] = phase
            phase.update(stage=stage, response_files_opened=True, executed_job_sha256=gate['job_sha256'],
                         plan_sha256=gate['plan_sha256'], source_manifest_sha256=gate['source_manifest_sha256'],
                         completion=gate['completion'], source_file=gate['source_file'])
            if stage == 'raw' and RECOVERY_REQUIRED:
                phase['actual_executable_recovery_adapter_sha256'] = RECOVERY_BINDING['adapter_sha256']
                phase['active_configuration'] = gate['active_configuration']
            result['stages'][stage] = phase
            verified.add(stage)
        except (EvidenceError, OSError, ValueError, KeyError, TypeError, StopIteration) as exc:
            result['stages'][stage] = {'stage': stage, 'status': 'blocked_by_evidence_validation',
                                      'response_files_opened': True, 'reason': str(exc)}
        paths = set(reader.access[access_start:])
        result['stages'][stage]['source_hashes'] = [reader.log[p] for p in sorted(paths)]
    if len(verified) == len(STAGES):
        result['status'] = 'complete'
    elif verified:
        result['status'] = 'partial_completed_evidence'
    native_phases = ('discovery', 'calibration', 'final')
    if all(result['stages'][stage]['status'] == 'complete' for stage in native_phases):
        native_rows = [entry['row'] for entry in records if entry['phase'] in native_phases and entry['condition'] == 'native_baseline']
        require(len(native_rows) == 384 and len({r['case_id'] for r in native_rows}) == 384,
                'Complete96-world native baseline is duplicated or incomplete.')
        result['full_native_dataset'] = {'status': 'complete', 'source_phases': list(native_phases),
            'baseline': summarize_baseline(native_rows), 'native_TSP_diversity': diversity(native_tsp(native_rows), metadata),
            'descriptive_strata': baseline_strata(native_rows, metadata),
            'interpretation': '96 context worlds/384 native inputs represent48 original C/T calculations. This aggregate is descriptive, not96 independent numerical trials.'}
    else:
        result['full_native_dataset'] = {'status': 'not_all_native_phases_complete', 'metrics': None,
            'interpretation': 'Full96-world aggregate remains unavailable until every native phase is completed and released.'}
    result['actual_completed_primary_rows_opened'] = len(records)
    result['reserved_unobserved_original_generation_ceiling'] = RECOVERY_BINDING['reserved_unobserved_generations'] if RECOVERY_REQUIRED else 0
    result['unrecovered_original_outputs_used_as_observations'] = 0
    result['duplicate_counts'] = reader.duplicates
    if (run/'ledger.json').is_file():
        result['latest_conservative_usage_ledger'] = reader.json(run/'ledger.json')
    else:
        result['latest_conservative_usage_ledger'] = None
    result['usage_ledger_interpretation'] = 'The live usage ledger can include calls in a stage not yet released to this report. After recovery it also includes the18 reserved, unobserved original attempts; it is not the count of observed response rows.'
    result['execution_dates'], result['owned_runtime_inactivity'] = runtime_evidence(reader, base, verified)
    receipt = base/'verified_remote/model_receipt_9b.json'
    result['actual_model_receipt'] = reader.json(receipt) if verified and receipt.is_file() else None
    output.mkdir(parents=True, exist_ok=True)
    result['figures'] = plot_actual(result, output)
    save(output/'design_profile.json', {'status': 'frozen_V2_design', 'source_sha256': DATASET_SHA,
        'root_protocol_sha256': PROTOCOL_SHA, 'profile': design, 'answer_class_audit': data['answer_class_audit'],
        'superseded_unqueried_v1': data['superseded_unqueried_v1'],
        'current_verified_model_phases': sorted(verified), 'model_or_API_calls_by_reporter': 0,
        'definition': 'Design statistics are read from the frozen V2 bank; unqueried describes the preserved V1 draft, not the current executed V2.'})
    save(output/'summary.json', result)
    (output/'summary.md').write_text(markdown(result), encoding='utf-8')
    with (output/'case_outcomes.jsonl').open('w', encoding='utf-8') as handle:
        for row in records:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+'\n')
    save(output/'source_read_log.json', {'files': list(reader.log.values()), 'duplicate_counts': reader.duplicates,
                                       'source_file_count': len(reader.log), 'model_or_API_calls': 0})
    return result


def self_test(output):
    """Small fixtures for gates/denominators, never production result substitutes."""
    import tempfile
    output.mkdir(parents=True, exist_ok=True)
    fixtures = []
    with tempfile.TemporaryDirectory(prefix='report_gate_fixture_', dir=output) as name:
        root = Path(name).resolve()
        require(root.is_relative_to(output.resolve()), 'Fixture cleanup must remain under owned output.')
        response = root/'malformed_responses.jsonl'
        response.write_text('THIS MUST NEVER BE OPENED', encoding='utf-8')
        reader = Reader()
        result = gate_metadata(reader, root/'missing_complete.json', root/'job.json', root/'GO.json', root/'protocol.json', [root])
        require(result['status'] == 'not_executed_or_incomplete' and str(response) not in reader.log, 'Missing completion opened responses.')
        fixtures.append({'fixture': 'missing_completion_keeps_response_unopened', 'PASS': True})
        save(root/'complete.json', {'stage': 'final'})
        save(root/'job.json', {'stage': 'final'})
        save(root/'GO.json', {'root_release': False, 'audit_release': True})
        save(root/'protocol.json', {})
        result = gate_metadata(reader, root/'complete.json', root/'job.json', root/'GO.json', root/'protocol.json', [root])
        require(result['status'] == 'blocked_by_release_gate' and str(response) not in reader.log, 'Bad gate opened responses.')
        fixtures.append({'fixture': 'mismatched_protocol_or_release_keeps_response_unopened', 'PASS': True})
        require(metric(0, 0)['rate'] is None and display(metric(0, 0)) == 'N/A', 'Zero denominator became zero percent.')
        delivery = signed_delivery({'a', 'b'}, [101, 202], [2., -1.], {'a': {'feature_ids': [202, 101], 'before': [2., 0.], 'after': [2., 1.]}})
        require(delivery['actually_delivered_feature_ids'] == [101] and delivery['bundle_positive_delivery'] == metric(1, 2), 'Delivered IDs or missing denominator wrong.')
        require(not signed_delivery(set(), [101], [2.], {})['delivery_gate_PASS'], 'No observations passed delivery gate.')
        fixtures.append({'fixture': 'N_A_and_missing_delivery_denominators_and_explicit_ID_order', 'PASS': True})
        def row(wid, role, outcome):
            return {'world_id': wid, 'role': role, 'grade': {'outcome': outcome}, 'valid': True,
                    'eos_terminated': True, 'truncated': False, 'visible_thinking_tags': False}
        baseline = [row(w, role, ('lure' if w == 'a' and role == 'trap' else
                                  'other_incorrect' if w == 'a' and role == 'counterfactual' else 'correct'))
                    for w in ('a', 'b') for role in ROLES]
        edited = [row(w, role, 'other_incorrect' if w == 'b' and role == 'counterfactual' else 'correct')
                  for w in ('a', 'b') for role in ROLES]
        result = compare_panel(edited, baseline)
        require(result['TSP_correction'] == metric(1, 1) and
                result['preservation']['counterfactual']['harm'] == metric(1, 1) and
                result['CF_among_corrected_TSP']['native_correct_preserved'] == 0 and
                result['CF_among_corrected_TSP']['native_wrong_newly_correct'] == 1,
                'Baseline-wrong CF was counted as preserved or aggregate gains hid a loss.')
        fixtures.append({'fixture': 'paired_TSP_and_new_CF_correct_do_not_hide_lost_correct_CF', 'PASS': True})
    save(output/'self_test_results.json', {'synthetic_only': True, 'fixtures': fixtures, 'model_or_API_calls': 0})
    return len(fixtures)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, default=BASE)
    parser.add_argument('--work', type=Path, default=WORK)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    output = args.output or args.base/'offline_summary'
    if args.self_test:
        print(json.dumps({'synthetic_fixtures_passed': self_test(output), 'model_or_API_calls': 0}))
        return
    result = report(args.base, args.work, output)
    print(json.dumps({'status': result['status'], 'stages': {k: v['status'] for k, v in result['stages'].items()},
                      'actual_primary_rows_opened': result['actual_completed_primary_rows_opened'],
                      'figures': result['figures'], 'model_or_API_calls': 0}))


if __name__ == '__main__':
    main()
