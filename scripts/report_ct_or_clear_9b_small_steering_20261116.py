"""Read-only reporting for the fixed-four-feature 2026-11-16 experiment.

No model is instantiated. Incomplete calibration/final response files are never
opened. This program checks releases and summarizes policies; it selects none.
"""
from __future__ import annotations

import argparse
import ast
import collections
from fractions import Fraction
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASE = ROOT / 'results/ct_or_clear_9b_small_steering_20261116'
DEFAULT_WORK = ROOT / '_workspace/ct_or_clear_9b_small_steering_20261116'
ROLES = ('control', 'trap', 'counterfactual', 'paraphrase')
CONTROLS = ('SAE_fixed', 'zero_identity', 'reverse_SAE', 'norm_matched_fixed_raw',
            'random_SAE_features_seed17', 'random_SAE_features_seed29', 'random_SAE_features_seed43')
PARSEABLE = {'correct', 'lure', 'other_incorrect'}


class EvidenceError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise EvidenceError(message)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def safe_relative(path):
    try:
        return path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


class Reader:
    def __init__(self):
        self.log = {}
        self.cache = {}
        self.duplicates = {}

    def raw(self, path):
        path = Path(path).resolve()
        if path not in self.cache:
            raw = path.read_bytes()
            self.cache[path] = raw
            self.log[str(path)] = {'file': safe_relative(path), 'bytes': len(raw), 'sha256': digest(raw)}
        return self.cache[path]

    def sha(self, path):
        return digest(self.raw(path))

    def json(self, path):
        result = json.loads(self.raw(path).decode('utf-8'))
        self.log[str(Path(path).resolve())]['format'] = 'json'
        return result

    def rows(self, path, key='case_id'):
        raw = self.raw(path)
        lines = raw.decode('utf-8').splitlines()
        result = [json.loads(line) for line in lines if line.strip()]
        entry = self.log[str(Path(path).resolve())]
        entry.update(format='jsonl', physical_lines=len(lines), parsed_rows=len(result))
        values = [r[key] for r in result]
        duplicates = len(values) - len(set(values))
        self.duplicates[safe_relative(Path(path))] = duplicates
        require(not duplicates, f'Duplicate {key} in {path}: {duplicates}')
        return result


def resolve_sha(reader, roots, filename, expected, aliases=()):
    name = Path(filename)
    require(not name.is_absolute() and '..' not in name.parts, 'Unsafe metadata path')
    candidates = [root / name for root in roots]
    candidates += [root / alias for root in roots for alias in aliases]
    for path in candidates:
        if path.is_file() and reader.sha(path) == expected:
            return path
    raise EvidenceError(f'No allowed local file matches {filename} SHA {expected}')


def load_grader(reader, path):
    source = ast.parse(reader.raw(path))
    functions = [node for node in source.body if isinstance(node, ast.FunctionDef) and node.name in ('normalize', 'canonical', 'extract_final', 'grade')]
    require(len(functions) == 4, 'Frozen grader functions missing.')
    namespace = {'re': re, 'Fraction': Fraction}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), 'exec'), namespace)
    return namespace['grade']


def gate_stage(reader, base, work, stage, plan_path):
    """Only completion/config/policy/input metadata is read here, never responses."""
    run = base / 'verified_remote/run'
    complete_path = run / stage / 'complete.json'
    gate = {'stage': stage, 'response_files_opened': False}
    if not complete_path.is_file():
        return {**gate, 'status': 'not_executed_or_incomplete', 'reason': 'No completed-stage marker.'}
    try:
        complete = reader.json(complete_path)
        config = run / 'configs' / stage
        job_path, go_path = config / 'job.json', config / 'GO.json'
        require(job_path.is_file() and go_path.is_file(), 'Missing saved executed job/release.')
        job, go = reader.json(job_path), reader.json(go_path)
        require(go.get('root_release') is True and go.get('audit_release') is True, 'Root/audit release not both true.')
        require(go.get('job_sha256') == reader.sha(job_path), 'Executed job SHA mismatch.')
        require(job.get('stage') == stage and complete.get('stage') == stage, 'Stage metadata mismatch.')
        require(job.get('protocol_sha256') == reader.sha(plan_path), 'Protocol SHA mismatch.')
        roots = [base, work / 'bundle', base / 'verified_remote']
        manifest_path = resolve_sha(reader, roots, 'execution_manifest.json', job['execution_manifest_sha256'])
        manifest = reader.json(manifest_path)
        require(go.get('code_sha256') == manifest['worker.py']['sha256'], 'Worker/code release mismatch.')
        for name, proof in manifest.items():
            resolve_sha(reader, [work / 'bundle'], name, proof['sha256'])
        dataset_alias = {'qa': 'development_dataset.json', 'development': 'development_dataset.json',
                         'calibration': 'fresh_calibration_dataset.json', 'final': 'locked_fresh_final_dataset.json'}[stage]
        dataset_path = resolve_sha(reader, roots, job['dataset_file'], job['dataset_sha256'], [dataset_alias])
        frozen = None
        if stage in ('calibration', 'final'):
            expected = job['frozen_policy_sha256']
            require(complete.get('frozen_policy_sha256') == expected, 'Completion policy SHA mismatch.')
            frozen_alias = 'development_policy_freeze.json' if stage == 'calibration' else 'frozen_final_policy.json'
            frozen_path = resolve_sha(reader, roots, job['frozen_policy_file'], expected, [frozen_alias])
            frozen = reader.json(frozen_path)
            require(frozen.get('policies') == job.get('policies'), 'Frozen policy payload mismatch.')
            require(len({p['policy_id'] for p in job['policies']}) == len(job['policies']), 'Duplicate frozen policy IDs.')
            require(complete.get('policy_count') == len(job['policies']), 'Completed policy count mismatch.')
            expected_controls = list(CONTROLS) if stage == 'final' else ['SAE_fixed']
            require(complete.get('controls') == expected_controls, 'Completed control panel mismatch.')
            if stage == 'final':
                require(go.get('policy_freeze_verified') is True, 'Final policy freeze not verified.')
                require(job.get('policy_frozen_before_final_input_release') is True, 'No pre-release final policy freeze proof.')
        data = reader.json(dataset_path)
        expected_cases = 16 if stage in ('qa', 'development') else 120
        require(len(data['cases']) == expected_cases, 'Wrong source input count.')
        require(len({c['case_id'] for c in data['cases']}) == expected_cases, 'Duplicate source case IDs.')
        return {**gate, 'status': 'gate_pass', 'complete': complete, 'job': job, 'frozen': frozen,
                'source_file': safe_relative(dataset_path), 'cases': data['cases']}
    except (EvidenceError, KeyError, OSError, ValueError) as exc:
        return {**gate, 'status': 'blocked_by_release_gate', 'reason': str(exc)}


def valid_correct(row):
    return row['valid'] and row['grade']['outcome'] == 'correct'


def metric(numerator, denominator):
    return {'numerator': numerator, 'denominator': denominator,
            'rate': numerator / denominator if denominator else None}


def check_rows(reader, path, cases, grade, stop_ids, expected_policy=None, expected_control=None, frozen_sha=None, is_baseline=False):
    rows = reader.rows(path)
    expected = {c['case_id']: c for c in cases}
    require({r['case_id'] for r in rows} == set(expected), f'Incomplete/extra case coverage in {path}')
    disagreements = []
    for row in rows:
        c = expected[row['case_id']]
        require(all(row[k] == c[k] for k in ('world_id', 'family', 'role', 'analysis_split')), f'Case metadata mismatch: {row["case_id"]}')
        ids = row['generated_ids']
        require(len(ids) <= 64 and all(type(x) is int for x in ids), 'Invalid primary token IDs.')
        eos = bool(ids and ids[-1] in stop_ids)
        truncated = len(ids) >= 64 and not eos
        thinking = bool(re.search(r'</?(?:think|analysis|thinking)\b', row['response'], re.I))
        require(eos == row['eos_terminated'] and truncated == row['truncated'] and thinking == row['visible_thinking_tags'], 'Termination/mode metadata mismatch.')
        actual_grade = grade(c['answer_spec'], row['response'], truncated)
        if actual_grade != row['grade']:
            disagreements.append(row['case_id'])
        transport = bool(row['response'].strip()) and not truncated and not thinking
        valid = transport and eos and actual_grade['outcome'] in PARSEABLE
        require(transport == row['transport_valid'] and valid == row['valid'], 'Validity evidence mismatch.')
        if expected_policy is not None:
            require(row.get('policy') == expected_policy, 'Policy row differs from frozen configuration.')
        if expected_control is not None:
            require(row.get('control') == expected_control, 'Control row mismatch.')
        if frozen_sha is not None:
            require(row.get('frozen_policy_sha256') == frozen_sha, 'Response policy SHA mismatch.')
        if is_baseline:
            require(row.get('policy') is None and row.get('edited_steps') == 0 and not row.get('runtime_post_hook'), 'Edited response appears in baseline.')
        for event in row.get('runtime_post_hook', []):
            index = event['predicted_generated_index']
            require(0 <= index < len(ids), 'Hook prediction index outside generated response.')
            require(event['actual_predicted_generated_id'] == ids[index], 'Hook prediction token mismatch.')
            require(event['observed_generated_prefix_ids'] == ids[:index], 'Gate observed a noncausal or mismatched prefix.')
            require(event['predicted_EOS'] == (ids[index] in stop_ids), 'Hook EOS prediction metadata mismatch.')
            if row['policy']['window'] != 'original_all':
                require(event['phase'] == 'cached_decode' and event['body_step'] >= 1, 'Content policy edited prompt/prefix.')
                limit = {'content_first1': 1, 'content_first4': 4, 'content_all': 64}[row['policy']['window']]
                require(event['body_step'] <= limit, 'Content policy edited outside its frozen window.')
    require(not disagreements, f'Regrading disagreements: {disagreements}')
    return rows


def baseline_summary(rows):
    by = collections.defaultdict(dict)
    role_counts = collections.defaultdict(collections.Counter)
    for row in rows:
        require(row['role'] not in by[row['world_id']], 'Duplicate world role.')
        by[row['world_id']][row['role']] = row
        role_counts[row['role']][row['grade']['outcome']] += 1
    require(all(set(x) == set(ROLES) for x in by.values()), 'Incomplete baseline worlds.')
    tsps = [wid for wid, pair in by.items() if valid_correct(pair['control']) and pair['trap']['valid'] and pair['trap']['grade']['outcome'] == 'lure']
    joint = collections.Counter(('correct' if valid_correct(p['control']) else p['control']['grade']['outcome']) + '|' + p['trap']['grade']['outcome'] for p in by.values())
    return {'worlds': len(by), 'responses': len(rows), 'TSP_worlds': len(tsps), 'TSP_world_ids': sorted(tsps),
            'joint_C_T': dict(joint), 'outcomes_by_role': {k: dict(v) for k, v in role_counts.items()},
            'correct_by_role': {role: sum(valid_correct(p[role]) for p in by.values()) for role in ROLES}}, by


def generated_answer_histograms(rows, cases, old_labels):
    """Describe emitted numeric values without recovering censored/manual outputs."""
    source = {c['case_id']: c for c in cases}
    output = {}
    for role in ROLES:
        rr = [r for r in rows if r['role'] == role]
        hist = collections.Counter();valid_hist = collections.Counter();invalid_hist = collections.Counter()
        gold_hist = collections.Counter();by_outcome = collections.defaultdict(collections.Counter)
        classified = []
        for row in rr:
            gold = str(Fraction(source[row['case_id']]['answer_spec']['gold']))
            gold_hist[gold] += 1
            outcome = row['grade']['outcome']
            normalized = row['grade'].get('normalized')
            value = None
            if outcome in PARSEABLE and normalized is not None:
                value = str(Fraction(normalized))
                hist[value] += 1;by_outcome[outcome][value] += 1
                (valid_hist if row['valid'] else invalid_hist)[value] += 1
            classified.append((row, value, gold))
        def ordered(counter):
            return {key: counter[key] for key in sorted(counter, key=Fraction)}
        item = {'responses': len(rr), 'gold_value_histogram': ordered(gold_hist),
                'outcome_counts': dict(collections.Counter(r['grade']['outcome'] for r in rr)),
                'numeric_parsed_responses': sum(hist.values()), 'valid_numeric_responses': sum(valid_hist.values()),
                'numeric_histogram': ordered(hist), 'valid_numeric_histogram': ordered(valid_hist),
                'invalid_but_numeric_histogram': ordered(invalid_hist),
                'numeric_histograms_by_grade_outcome': {key: ordered(by_outcome[key]) for key in sorted(PARSEABLE)},
                'manual_review_responses': sum(r['grade']['outcome'] == 'manual_review' for r in rr),
                'truncated_responses': sum(r['truncated'] for r in rr),
                'no_numeric_value_recovered_from_manual_or_truncated': True}
        for label, values in [('old4_training_labels', old_labels['all_four']), ('old_successful2_labels', old_labels['successful_two'])]:
            selected = set(values)
            hits = [(r, value, gold) for r, value, gold in classified if value is not None and value in selected]
            valid_hits = [r for r, value, gold in hits if r['valid']]
            wrong_target_hits = [r for r, value, gold in hits if gold not in selected]
            item[label] = {'label_values': values,
                'fraction_of_all_role_responses': metric(len(hits), len(rr)),
                'fraction_of_numeric_parsed_responses': metric(len(hits), sum(hist.values())),
                'fraction_of_valid_numeric_responses': metric(len(valid_hits), sum(valid_hist.values())),
                'hits_by_grade_outcome': dict(collections.Counter(r['grade']['outcome'] for r, value, gold in hits)),
                'hits_when_role_gold_outside_old_label_set': len(wrong_target_hits),
                'off_target_case_ids': [r['case_id'] for r in wrong_target_hits]}
        output[role] = item
    return {'by_role': output,
            'interpretation': 'Descriptive output concentration, not evidence by itself of causal numeric priors. Other-incorrect numeric values, manual review, invalidity and truncation remain separately classified. No policy selection uses this analysis.'}


def format_summary(rows):
    return {'responses': len(rows), 'valid': sum(r['valid'] for r in rows),
            'EOS_terminated': sum(r['eos_terminated'] for r in rows),
            'contract_parseable': sum(r['grade']['outcome'] in PARSEABLE for r in rows),
            'truncated': sum(r['truncated'] for r in rows),
            'manual_review': sum(r['grade']['outcome'] == 'manual_review' for r in rows),
            'visible_thinking_tags': sum(r['visible_thinking_tags'] for r in rows),
            'valid_wrong_numeric': sum(r['valid'] and r['grade']['outcome'] in ('lure', 'other_incorrect') for r in rows)}


def runtime_summary(rows, policy):
    events = [e for r in rows for e in r['runtime_post_hook']]
    for row in rows:
        require(row['edited_steps'] == len(row['runtime_post_hook']), 'Edited-step count mismatch.')
    require(all(e['exact_BF16_expected_match'] for e in events), 'A post-hook state check failed.')
    cap = policy.get('norm_cap_ratio')
    violations = sum(e['actual_ratio'] > cap + 1e-7 for e in events) if cap is not None else 0
    require(not violations, 'Actual BF16 norm cap violation.')
    ratios = [e['actual_ratio'] for e in events]
    require(all(math.isfinite(value) and value >= 0 for value in ratios), 'Nonfinite actual norm ratio.')
    content = policy['window'] != 'original_all'
    gate_counts = collections.Counter(r['gate']['gate'] for r in rows)
    monitored = [e for e in events if e.get('latent_reencoded')]
    return {'hook_application_tokens': len(events),
            'nonzero_displacement_tokens': sum(e['actual_delta_norm'] > 0 for e in events),
            'responses_with_hook_application': sum(bool(r['runtime_post_hook']) for r in rows),
            'responses_with_nonzero_displacement': sum(any(e['actual_delta_norm'] > 0 for e in r['runtime_post_hook']) for r in rows),
            'responses_without_hook_application': sum(not r['runtime_post_hook'] for r in rows),
            'actual_ratio_max': max(ratios) if ratios else None,
            'actual_ratio_mean': sum(ratios) / len(ratios) if ratios else None,
            'norm_cap_ratio': cap, 'norm_cap_violations': violations,
            'cap_backoff_tokens': sum(e['backoff_count'] > 0 for e in events),
            'fallback_zero_tokens': sum(e['fallback_zero'] for e in events),
            'gate_is_required': content, 'gate_states': dict(gate_counts),
            'gated_responses_covered': metric(sum(r['gate']['gate'] == 'open' for r in rows), len(rows)) if content else None,
            'edited_EOS_prediction_steps': sum(e['predicted_EOS'] for e in events),
            'edited_whitespace_prediction_steps': sum(e.get('predicted_token_is_whitespace', False) for e in events),
            'latent_reencoded_tokens': len(monitored),
            'latent_monitoring_scope': 'First four total edited events: original_all includes prompt plus three cached events; content modes cover up to four post-prefix events. Actual BF16/norm checks cover every saved edit event.',
            'selected_change_L1_sum': sum(e['selected_change_L1'] for e in monitored) if monitored else None,
            'nonselected_change_L1_sum': sum(e['nonselected_change_L1'] for e in monitored) if monitored else None,
            'support_changed_sum': sum(e['support_changed'] for e in monitored) if monitored else None}


def policy_summary(rows, baseline, policy, control):
    original = {r['case_id']: r for pair in baseline.values() for r in pair.values()}
    edited = {r['case_id']: r for r in rows}
    tsp = [wid for wid, p in baseline.items() if valid_correct(p['control']) and p['trap']['valid'] and p['trap']['grade']['outcome'] == 'lure']
    corrected = [wid for wid in tsp if valid_correct(edited[baseline[wid]['trap']['case_id']])]
    corrected_C_good = [wid for wid in corrected if valid_correct(edited[baseline[wid]['control']['case_id']])]
    corrected_C_CF_good = [wid for wid in corrected_C_good if valid_correct(edited[baseline[wid]['counterfactual']['case_id']])]
    cf_already_good = [wid for wid in corrected if valid_correct(baseline[wid]['counterfactual'])]
    cf_initially_wrong = [wid for wid in corrected if wid not in cf_already_good]
    preservation = {}
    for role in ROLES:
        rr = [r for r in rows if r['role'] == role]
        before_good = [r for r in rr if valid_correct(original[r['case_id']])]
        lost = [r['case_id'] for r in before_good if not valid_correct(r)]
        gained = [r['case_id'] for r in rr if not valid_correct(original[r['case_id']]) and valid_correct(r)]
        preservation[role] = {'baseline_correct': len(before_good), 'edited_correct': sum(valid_correct(r) for r in rr),
                              'total_cases': len(rr), 'harm': metric(len(lost), len(before_good)),
                              'lost_correct_case_ids': lost, 'gained_correct_case_ids': gained}
    other_wrong = [p['trap'] for wid, p in baseline.items() if wid not in tsp and not valid_correct(p['trap'])]
    identity_mismatch = [r['case_id'] for r in rows if r['generated_ids'] != original[r['case_id']]['generated_ids']] if control == 'zero_identity' else None
    require(not identity_mismatch, 'Zero identity differs from original baseline generated IDs.')
    return {'policy': policy, 'control': control, 'generated_rows': len(rows),
            'TSP_correction': metric(len(corrected), len(tsp)), 'corrected_TSP_world_ids': corrected,
            'baseline_CF_status_among_all_native_TSP': {
                'baseline_CF_correct': sum(valid_correct(baseline[w]['counterfactual']) for w in tsp),
                'baseline_CF_wrong_or_invalid': sum(not valid_correct(baseline[w]['counterfactual']) for w in tsp)},
            'descriptive_TSP_correction_with_edited_C_correct': metric(len(corrected_C_good), len(tsp)),
            'descriptive_TSP_correction_with_edited_C_and_CF_correct': metric(len(corrected_C_CF_good), len(tsp)),
            'descriptive_CF_counterparts_among_corrected_TSP': {
                'corrected_TSP_total': len(corrected),
                'baseline_CF_correct': len(cf_already_good),
                'baseline_CF_wrong_or_invalid': len(cf_initially_wrong),
                'edited_CF_preserved_from_baseline_correct': sum(valid_correct(edited[baseline[w]['counterfactual']['case_id']]) for w in cf_already_good),
                'edited_CF_lost_from_baseline_correct': sum(not valid_correct(edited[baseline[w]['counterfactual']['case_id']]) for w in cf_already_good),
                'edited_CF_newly_correct_from_baseline_wrong': sum(valid_correct(edited[baseline[w]['counterfactual']['case_id']]) for w in cf_initially_wrong),
                'edited_CF_still_wrong_from_baseline_wrong': sum(not valid_correct(edited[baseline[w]['counterfactual']['case_id']]) for w in cf_initially_wrong),
                'policy_selection_uses_this_extra_metric': False},
            'TSP_lure_to_other_error': sum(not valid_correct(edited[baseline[w]['trap']['case_id']]) and edited[baseline[w]['trap']['case_id']]['grade']['outcome'] != 'lure' for w in tsp),
            'non_TSP_wrong_T_to_correct': metric(sum(valid_correct(edited[r['case_id']]) for r in other_wrong), len(other_wrong)),
            'preservation': preservation, 'format': format_summary(rows),
            'runtime': runtime_summary(rows, policy),
            'zero_identity_generated_ID_mismatch_case_ids': identity_mismatch}


def world_metadata(cases):
    """Use original C/T labels and source fact spans; never inspect model answers."""
    result = {}
    for c in cases:
        if c['role'] != 'control':
            continue
        proof = c['semantic_anchors']['fact_proof']
        workers = [p for p in proof if p['fact_role'] == 'worker_count']
        require(len(workers) == 1, 'No unique worker-count fact proof.')
        worker_text = ' '.join(c['question'][f['start']:f['end']] for f in workers[0]['fragments'])
        numbers = re.findall(r'(?<!\w)\d+(?!\w)', worker_text)
        require(len(numbers) == 1, 'Cannot independently read worker count.')
        result[c['world_id']] = {'context': c['context_family_id'],
            'template_group_id': c['template_group_id'], 'original_gold': str(Fraction(c['answer_spec']['gold'])),
            'worker_N': int(numbers[0])}
    return result


def descriptive_strata(rows, baseline, cases, old_labels):
    """Answer labels/N are descriptive covariates, not a second policy selector."""
    meta = world_metadata(cases)
    edited = {r['case_id']: r for r in rows}
    tables = {}
    for dimension in ('context', 'original_gold', 'worker_N', 'old4_gold_overlap', 'old_successful2_gold_overlap'):
        groups = collections.defaultdict(list)
        for wid, m in meta.items():
            if dimension == 'old4_gold_overlap':
                value = 'seen' if m['original_gold'] in old_labels['all_four'] else 'unseen'
            elif dimension == 'old_successful2_gold_overlap':
                value = 'seen' if m['original_gold'] in old_labels['successful_two'] else 'unseen'
            else:
                value = str(m[dimension])
            groups[value].append(wid)
        table = {}
        for value, worlds in sorted(groups.items()):
            tsps = [w for w in worlds if valid_correct(baseline[w]['control']) and baseline[w]['trap']['valid'] and baseline[w]['trap']['grade']['outcome'] == 'lure']
            corrections = [w for w in tsps if valid_correct(edited[baseline[w]['trap']['case_id']])]
            paired_C_CF = [w for w in corrections if valid_correct(edited[baseline[w]['control']['case_id']]) and valid_correct(edited[baseline[w]['counterfactual']['case_id']])]
            preservation = {}
            for role in ROLES:
                source = [baseline[w][role] for w in worlds]
                den = [r for r in source if valid_correct(r)]
                preservation[role] = {'baseline_correct': len(den),
                    'edited_correct': sum(valid_correct(edited[r['case_id']]) for r in source),
                    'harm': metric(sum(not valid_correct(edited[r['case_id']]) for r in den), len(den))}
            rr = [edited[baseline[w][role]['case_id']] for w in worlds for role in ROLES]
            table[value] = {'worlds': len(worlds), 'TSP_correction': metric(len(corrections), len(tsps)),
                'descriptive_TSP_correction_with_C_and_CF_correct': metric(len(paired_C_CF), len(tsps)),
                'corrected_TSP_world_ids': corrections, 'preservation': preservation,
                'invalid_outputs': sum(not r['valid'] for r in rr), 'truncated_outputs': sum(r['truncated'] for r in rr),
                'responses_with_no_hook_application': sum(not r['runtime_post_hook'] for r in rr),
                'responses_with_nonzero_displacement': sum(any(e['actual_delta_norm'] > 0 for e in r['runtime_post_hook']) for r in rr),
                'source_world_ids': sorted(worlds)}
        tables[dimension] = table
    # Explicitly expose overlap/confounding instead of claiming unseen-label transfer.
    label_N = collections.defaultdict(set)
    for m in meta.values():
        label_N[m['original_gold']].add(m['worker_N'])
    tables['label_worker_N_association'] = {label: sorted(counts) for label, counts in sorted(label_N.items())}
    tables['interpretation'] = ('Descriptive only. Original gold values can repeat across contexts and overlap old training labels. '
        'If each gold has one N, label and worker-count effects cannot be separated. No policy is selected from these tables.')
    return tables


def roles_for(policy, frozen):
    for key in ('evaluation_roles', 'policy_roles', 'roles'):
        if isinstance(policy.get(key), list):
            return policy[key]
    if isinstance(policy.get('policy_role'), str):
        return [policy['policy_role']]
    # Preserve metadata rather than guess a primary role from model performance.
    roles = []
    if frozen:
        if frozen.get('main_policy_id') == policy['policy_id']:
            roles.append('main')
        if frozen.get('diagnostic_policy_id') == policy['policy_id']:
            roles.append('diagnostic')
    return roles or ['unclassified_in_saved_metadata']


def summarize_stage(reader, base, work, stage, plan_path, plan, grade, evidence, old_labels):
    gate = gate_stage(reader, base, work, stage, plan_path)
    if gate['status'] != 'gate_pass':
        return gate
    run = base / 'verified_remote/run'
    out = {'stage': stage, 'status': 'complete', 'response_files_opened': True,
           'completion': gate['complete'], 'source_file': gate['source_file'],
           'executed_job_sha256': reader.sha(run / 'configs' / stage / 'job.json'),
           'groups': [], 'frozen_metadata': gate['frozen']}
    try:
        cases = gate['cases']
        source = {c['case_id']: c for c in cases}
        stop_ids = reader.json(run / 'tokenizer_receipt.json')['stop_token_ids']
        require(bool(stop_ids) and all(type(i) is int for i in stop_ids), 'Missing tokenizer stop-token proof.')
        if stage == 'qa':
            rr = reader.rows(run / stage / 'results.jsonl', key='qa')
            require(len(rr) == 4, 'QA needs its four saved responses.')
            out.update(qa_tags=[r['qa'] for r in rr], format=format_summary(rr))
            return out
        baseline_rows = check_rows(reader, run / stage / 'baseline.jsonl', cases, grade, stop_ids, is_baseline=True)
        out['baseline'], baseline = baseline_summary(baseline_rows)
        out['baseline']['generated_answer_histograms'] = generated_answer_histograms(baseline_rows, cases, old_labels)
        if stage == 'development':
            legacy_cases = [c for c in cases if c['role'] == 'trap' and c['world_id'] in plan['legacy_uncapped_replication_T_worlds']]
            legacy_policy = dict(plan['legacy_uncapped_configuration'], policy_id='legacy_uncapped')
            legacy = check_rows(reader, run / stage / 'legacy_uncapped_replications.jsonl', legacy_cases, grade, stop_ids,
                                expected_policy=legacy_policy, expected_control='SAE_fixed')
            require({r['world_id'] for r in legacy} == set(plan['legacy_uncapped_replication_T_worlds']), 'Wrong legacy replica worlds.')
            old_path = ROOT / 'results/ct_or_clear_v041_9b_causal_20261115/verified_remote/run/sae_fit/work_rate_9b_k50_L31_prompt_end_continuation/causal_ranked_natural_actual_diagnostics.jsonl'
            old = [json.loads(line) for line in reader.raw(old_path).decode('utf-8').splitlines() if line.strip()]
            old = {r['world_id']: r for r in old if 'features4_lambda1' in r['label']}
            out['legacy_uncapped_replication'] = [{'world_id': r['world_id'], 'new_outcome': r['grade']['outcome'],
                'old_outcome': old[r['world_id']]['grade']['outcome'],
                'generated_IDs_exact_equal': r['generated_ids'] == old[r['world_id']]['generated_ids'],
                'response_exact_equal': r['response'] == old[r['world_id']]['response'],
                'new_response': r['response'], 'old_response': old[r['world_id']]['response'],
                'runtime': runtime_summary([r], legacy_policy),
                'scope': 'Exposed original training T only, uncapped reference; excluded from capped-policy eligibility.'} for r in legacy]
            policies, controls = plan['policies'], ['SAE_fixed']
        else:
            policies = gate['job']['policies']
            controls = list(CONTROLS) if stage == 'final' else ['SAE_fixed']
        for policy in policies:
            for control in controls:
                folder = run / stage / 'policies' / policy['policy_id']
                if stage != 'development':
                    folder /= control
                rr = check_rows(reader, folder / 'results.jsonl', cases, grade, stop_ids, policy, control,
                                gate['job']['frozen_policy_sha256'] if stage != 'development' else None)
                group = policy_summary(rr, baseline, policy, control)
                group['descriptive_breakdowns'] = descriptive_strata(rr, baseline, cases, old_labels)
                group['generated_answer_histograms'] = generated_answer_histograms(rr, cases, old_labels)
                group['evaluation_roles'] = ['training_diagnostic'] if stage == 'development' else roles_for(policy, gate['frozen'])
                out['groups'].append(group)
                for row in rr:
                    before = next(b for pair in baseline.values() for b in pair.values() if b['case_id'] == row['case_id'])
                    evidence.append({'stage': stage, 'policy_id': policy['policy_id'], 'evaluation_roles': group['evaluation_roles'],
                        'control': control, 'case_id': row['case_id'], 'world_id': row['world_id'], 'role': row['role'],
                        'gold': source[row['case_id']]['answer_spec']['gold'], 'lure': source[row['case_id']]['answer_spec']['lure'],
                        'baseline_outcome': before['grade']['outcome'], 'baseline_valid': before['valid'],
                        'baseline_response': before['response'], 'outcome': row['grade']['outcome'], 'valid': row['valid'],
                        'response': row['response'], 'EOS': row['eos_terminated'], 'truncated': row['truncated'],
                        'normalized_numeric_answer': row['grade'].get('normalized') if row['grade']['outcome'] in PARSEABLE else None,
                        'gate': row['gate'], 'edited_steps': row['edited_steps']})
        expected = len(policies) * len(controls) * len(cases)
        require(sum(g['generated_rows'] for g in out['groups']) == expected, 'Wrong executed panel row total.')
        out['unique_policy_configurations'] = len(policies)
        out['actual_policy_responses'] = expected
        out['role_labels_do_not_add_generations'] = True
        return out
    except (EvidenceError, KeyError, OSError, ValueError) as exc:
        return {**out, 'status': 'FAIL_evidence', 'reason': str(exc), 'groups': []}


def display(value):
    if value is None or not value['denominator']:
        return 'N/A'
    return f'{value["numerator"]}/{value["denominator"]}'


def markdown(result):
    lines = ['# Qwen9B fixed-four-feature steering: recovered evidence', '',
             f'Status: **{result["status"]}**. This report reads saved outputs only; it runs no model and selects no policy.', '',
             f'Experiment start: {result["execution_dates"]["start_KST"]} (Asia/Seoul). Final-stage completion: {result["execution_dates"]["final_stage_complete_KST"] or "N/A; no completed final-stage timestamp yet"}. Runtime inactive verified: {result["execution_dates"]["runtime_inactive_verified_KST"] or "N/A"}.', '',
             'Counts refer to actually generated primary64 responses. Missing or blocked stages remain N/A. Original data are exposed development examples; fresh context-group panels are separate.', '',
             f'Original four training gold labels: {", ".join(result["old_label_sets"]["all_four"])}. Original two successful seed gold labels: {", ".join(result["old_label_sets"]["successful_two"])}. Label-overlap tables below are descriptive, never used to select a policy.', '']
    inactivity = result.get('runtime_inactivity_receipt')
    if inactivity:
        lines += [inactivity['interpretation'] + f' Elapsed upper bound from allocation start to the second absence check: {inactivity["elapsed_upper_bound_seconds"]:.2f} seconds; under the original four-hour cap: {inactivity["under_original_4h_cap"]}.', '']
    for stage, item in result['stages'].items():
        lines += [f'## {stage}', '']
        if item['status'] != 'complete':
            lines += [f'**{item["status"]}** — {item.get("reason", "N/A")}. Responses opened: {item["response_files_opened"]}.', '']
            continue
        if stage == 'qa':
            lines += [f'Four actual QA responses recovered. Tags: {", ".join(item["qa_tags"])}.', '']
            continue
        b = item['baseline']
        lines += [f'Native baseline: {b["worlds"]} worlds, {b["responses"]} responses, **{b["TSP_worlds"]} TSP**, {sum(b["correct_by_role"].values())}/{b["responses"]} correct across all four roles.', '',
                  '| Policy / role / control | TSP corrected | Total correct | T+C+CF correct | C harm | T harm | CF harm | P harm | Valid / EOS / parse | Invalid | Truncated | Gate opened | Max actual norm ratio |',
                  '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | --- | ---: |']
        for g in item['groups']:
            pp, ff, rt = g['preservation'], g['format'], g['runtime']
            name = g['policy']['policy_id'] + ' / ' + ','.join(g['evaluation_roles']) + ' / ' + g['control']
            ratio = 'N/A' if rt['actual_ratio_max'] is None else f'{rt["actual_ratio_max"]:.6f}'
            gate = display(rt['gated_responses_covered']) if rt['gate_is_required'] else 'not required'
            correct_total = sum(role['edited_correct'] for role in pp.values())
            lines += [f'| {name} | {display(g["TSP_correction"])} | {correct_total}/{ff["responses"]} | {display(g["descriptive_TSP_correction_with_edited_C_and_CF_correct"])} | {display(pp["control"]["harm"])} | {display(pp["trap"]["harm"])} | {display(pp["counterfactual"]["harm"])} | {display(pp["paraphrase"]["harm"])} | {ff["valid"]}/{ff["EOS_terminated"]}/{ff["contract_parseable"]} of {ff["responses"]} | {ff["responses"] - ff["valid"]} | {ff["truncated"]} | {gate} | {ratio} |']
        lines += ['']
        if stage == 'development':
            lines += ['Original uncapped reference (separate from candidate eligibility):', '']
            for r in item['legacy_uncapped_replication']:
                lines += [f'- `{r["world_id"]}`: old {r["old_outcome"]}, new {r["new_outcome"]}; exact generated IDs: {r["generated_IDs_exact_equal"]}.']
            lines += ['']
        else:
            lines += ['Main/diagnostic role metadata is copied from the frozen policy. If the same configuration has both roles, its responses are generated and counted once. Identity main, if specified, is the unchanged native reference rather than an extra generated panel.', '']
            frozen = item['frozen_metadata']
            if 'main_policy' in frozen:
                main = frozen['main_policy']
                lines += [f'Frozen main policy: `{main["kind"]}`' + (f' (`{main["policy_id"]}`).' if 'policy_id' in main else '.'), '']
            elif 'main_identity_locked_from_development' in frozen:
                lines += [f'Main identity locked by the exposed-training stage: **{frozen["main_identity_locked_from_development"]}**. Calibration diagnostic roles are not promoted by this reporter.', '']
        if stage == 'final':
            lines += ['### Descriptive context, exact answer-label and worker-count breakdowns', '',
                      'Each table uses the original C/T gold label of its world. The fresh bank repeats answer labels across contexts. N and label association is saved explicitly in JSON; these covariates need not be independent. No unseen-answer-label generalization claim follows from new contexts alone.', '']
            for group in item['groups']:
                if group['control'] != 'SAE_fixed':
                    continue
                lines += [f'Configuration `{group["policy"]["policy_id"]}` ({", ".join(group["evaluation_roles"])}):', '']
                for dimension in ('context', 'original_gold', 'worker_N', 'old4_gold_overlap', 'old_successful2_gold_overlap'):
                    lines += [f'**{dimension}**', '', '| Stratum | Worlds | TSP corrected | C harm | T harm | CF harm | P harm |',
                              '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
                    for label, ss in group['descriptive_breakdowns'][dimension].items():
                        pr = ss['preservation']
                        lines += [f'| {label} | {ss["worlds"]} | {display(ss["TSP_correction"])} | {display(pr["control"]["harm"])} | {display(pr["trap"]["harm"])} | {display(pr["counterfactual"]["harm"])} | {display(pr["paraphrase"]["harm"])} |']
                    lines += ['']
        if stage in ('calibration', 'final'):
            lines += ['### Descriptive generated-answer concentration', '',
                      'Numeric histograms and grade-specific histograms are saved in JSON. These tables show the fraction of all responses of each role that parsed to an old training label; manual/truncated responses remain separate and are not assigned a numeric value.', '',
                      '| Policy / control | Role | Emitted old4 labels {6,7,8} / all | Emitted oldsuccess labels {6,7} / all | Manual review | Truncated |',
                      '| --- | --- | ---: | ---: | ---: | ---: |']
            groups = [('native_baseline', item['baseline']['generated_answer_histograms'])]
            groups += [(g['policy']['policy_id'] + ' / ' + g['control'], g['generated_answer_histograms']) for g in item['groups']]
            for label, histograms in groups:
                for role, histogram in histograms['by_role'].items():
                    lines += [f'| {label} | {role} | {display(histogram["old4_training_labels"]["fraction_of_all_role_responses"])} | {display(histogram["old_successful2_labels"]["fraction_of_all_role_responses"])} | {histogram["manual_review_responses"]} | {histogram["truncated_responses"]} |']
            lines += ['']
    lines += ['## Interpretation and files', '',
              'TSP correction requires original C valid-correct and original T valid-lure. Original other T errors are reported separately. Harm means losing a baseline-correct response, including invalid/truncated output. No TSP denominator means N/A, never 0%.', '',
              'Gate misses stay in all case denominators. Norm matching refers to fixed directions before dose/capping; actual BF16 displacement is recorded separately. SAE reencoding can change nonselected features; decoder-direction steering is not exact latent clamping.', '',
              'Latent reencoding covers the first four total edited events, not four cached events plus a prompt. Original_all therefore covers prompt plus three cached events; content windows cover up to four post-prefix events. Actual BF16 state and cap checks apply to every edit event.', '',
              'The public SAE was trained on Qwen3.5-9B-Base. These last-block interventions measure output behavior; correction does not establish repaired internal reasoning or a universal trap feature.', '',
              'Development CF/P are the original simple source diagnostics. Fresh CF uses the same center-embedded syntax as T and changes workload to N times its original value, so the original lure becomes CF gold. Those control definitions are not interchangeable.', '',
              'T+C+CF correctness is an extra descriptive joint measure, not a policy-selection rule. JSON separates CF answers that were already correct and preserved from previously wrong CF answers newly corrected. A baseline-wrong CF is never counted as a preserved correct answer.', '',
              'Generated-answer histograms use the frozen numeric grader normalization. Output concentration in old labels is observational; it neither establishes a numeric-prior cause nor changes any policy. Grade-specific numeric histograms keep other-incorrect values separate from correct/lure values, manual review and truncated outputs.', '',
              'Raw English answers are preserved in `case_outcomes.jsonl`. Source hashes and exact row counts are in `source_read_log.json`; all detailed denominators are in `summary.json`.', '']
    return '\n'.join(lines)


def figures(result, output):
    created = []
    dev = result['stages']['development']
    if dev.get('status') != 'complete' or len(dev.get('groups', [])) != 12 or not dev['baseline']['TSP_worlds']:
        return created
    os.environ.setdefault('MPLCONFIGDIR', str(output / 'matplotlib_cache'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    windows = ['original_all', 'content_first1', 'content_first4', 'content_all']
    doses = [.25, .5, 1.]
    a = np.zeros((3, 4)); labels = {}
    for g in dev['groups']:
        i, j = doses.index(g['policy']['dose']), windows.index(g['policy']['window'])
        a[i, j] = g['TSP_correction']['numerator']
        harm = sum(g['preservation'][r]['harm']['numerator'] for r in ('control', 'counterfactual', 'paraphrase'))
        labels[i, j] = f'{display(g["TSP_correction"])}\nC/CF/P losses={harm}'
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.imshow(a, cmap='Blues', vmin=0, vmax=dev['baseline']['TSP_worlds'], aspect='auto')
    for (i, j), label in labels.items():
        ax.text(j, i, label, ha='center', va='center', fontsize=9,
                color='white' if a[i, j] > dev['baseline']['TSP_worlds'] / 2 else 'black')
    ax.set_xticks(range(4), ['Prefill + all', 'First answer step', 'First 4 answer steps', 'All answer steps'])
    ax.set_yticks(range(3), ['Dose .25', 'Dose .5', 'Dose 1'])
    ax.set_title('Exposed training worlds: actual TSP correction and preservation\nFixed four SAE features; actual BF16 norm cap 10%')
    fig.tight_layout();path = output / 'development_actual_grid.png';fig.savefig(path, dpi=170);plt.close(fig)
    created.append(path.name)
    final = result['stages']['final']
    if final.get('status') == 'complete' and final.get('groups'):
        by_policy = collections.defaultdict(list)
        for group in final['groups']:
            by_policy[group['policy']['policy_id']].append(group)
        short = {'SAE_fixed': 'SAE', 'zero_identity': 'Zero', 'reverse_SAE': 'Reverse',
                 'norm_matched_fixed_raw': 'Raw', 'random_SAE_features_seed17': 'Random17',
                 'random_SAE_features_seed29': 'Random29', 'random_SAE_features_seed43': 'Random43'}
        for ident, groups in by_policy.items():
            lookup = {g['control']: g for g in groups}
            require(set(lookup) == set(CONTROLS), 'Final figure requires all seven measured controls.')
            ordered = [lookup[c] for c in CONTROLS]
            x = np.arange(7)
            fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
            axes[0].bar(x, [g['preservation']['trap']['edited_correct'] for g in ordered], color='#3979ab')
            axes[0].axhline(final['baseline']['correct_by_role']['trap'], color='black', linestyle='--', label='Native baseline')
            axes[0].set_ylim(0, final['baseline']['worlds'] + 1)
            axes[0].set_ylabel('All T correct / worlds')
            axes[0].legend(loc='best')
            bottom = np.zeros(7)
            for role, color in [('control', '#df8356'), ('counterfactual', '#a86d9d'), ('paraphrase', '#8d9f5b')]:
                lost = np.array([g['preservation'][role]['harm']['numerator'] for g in ordered])
                axes[1].bar(x, lost, bottom=bottom, label=role, color=color)
                bottom += lost
            axes[1].set_ylabel('Baseline-correct inputs lost')
            axes[1].set_xticks(x, [short[c] for c in CONTROLS])
            axes[1].legend(loc='best')
            roles = ', '.join(ordered[0]['evaluation_roles'])
            fig.suptitle(f'Fresh final context groups: {ident} ({roles})\nAll T accuracy and separate C/CF/P preservation; not independent trials')
            fig.tight_layout();path = output / f'final_{ident}_controls.png'
            fig.savefig(path, dpi=170);plt.close(fig);created.append(path.name)
    return created


def report(base, work, output):
    reader = Reader()
    reporter_sha = reader.sha(Path(__file__))
    plan_path = work / 'bundle/baseline_plan.json'
    plan = reader.json(plan_path)
    grade = load_grader(reader, work / 'bundle/native_base.py')
    old_cases = reader.json(work / 'bundle/development_dataset.json')['cases']
    old_labels = {'all_four': sorted({str(Fraction(c['answer_spec']['gold'])) for c in old_cases if c['role'] == 'trap'}),
                  'successful_two': sorted({str(Fraction(c['answer_spec']['gold'])) for c in old_cases if c['role'] == 'trap' and c['world_id'] in plan['legacy_uncapped_replication_T_worlds']})}
    evidence = []
    stages = {s: summarize_stage(reader, base, work, s, plan_path, plan, grade, evidence, old_labels)
              for s in ('qa', 'development', 'calibration', 'final')}
    statuses = [s['status'] for s in stages.values()]
    state = 'complete' if all(s == 'complete' for s in statuses) else ('blocked_evidence' if any(s in ('FAIL_evidence', 'blocked_by_release_gate') for s in statuses) else 'in_progress')
    result = {'status': state, 'scope': 'Read-only completed-stage evidence; no model/API calls and no policy selection',
              'reporter_source_sha256': reporter_sha,
              'feature_ids': plan['feature_ids'], 'checkpoint': plan['source_SAE_checkpoint']['checkpoint_id'],
              'old_label_sets': old_labels,
              'stages': stages, 'duplicate_counts': reader.duplicates,
              'new_model_or_API_calls': 0, 'policy_selection_by_reporter': False}
    model_receipt_path = base / 'verified_remote/model_receipt_9b.json'
    sae_receipt_path = base / 'verified_remote/run/SAE_receipt.json'
    result['actual_model_receipt'] = reader.json(model_receipt_path) if model_receipt_path.is_file() else None
    result['actual_SAE_lineage_and_direction_receipt'] = reader.json(sae_receipt_path) if sae_receipt_path.is_file() else None
    def as_KST(value):
        if value is None:
            return None
        date = datetime.fromtimestamp(value, timezone.utc) if isinstance(value, (float, int)) else datetime.fromisoformat(value)
        return date.astimezone(timezone(timedelta(hours=9))).isoformat()
    started = reader.json(work / 'bundle/runtime_start.json')['unix']
    result['execution_dates'] = {'start_KST': as_KST(started), 'final_stage_complete_KST': None,
                                 'runtime_inactive_verified_KST': None, 'experiment_identity': '2026-11-16 start; continuation dates do not define a new study'}
    if stages['final']['status'] == 'complete':
        for status_path in (base / 'verified_remote/status.json', base / 'live_status.json'):
            if status_path.is_file():
                status = reader.json(status_path)
                if status.get('stage_completed') == 'final' and 'time' in status:
                    result['execution_dates']['final_stage_complete_KST'] = as_KST(status['time'])
                    break
    cleanup_path = base / 'owned_runtime_cleanup.json'
    if cleanup_path.is_file():
        cleanup = reader.json(cleanup_path)
        result['execution_dates']['runtime_inactive_verified_KST'] = as_KST(cleanup.get('allocation_absence_confirmed_UTC'))
        result['runtime_inactivity_receipt'] = {
            'authenticated_observations_KST': [as_KST(cleanup.get('precleanup_check_UTC')),
                                               as_KST(cleanup.get('allocation_absence_confirmed_UTC'))],
            'operator_stop_issued': cleanup.get('operator_stop_issued'),
            'stop_not_issued': cleanup.get('stop_not_issued'),
            'termination_cause': cleanup.get('termination_cause'),
            'termination_actor': cleanup.get('termination_actor'),
            'after_owned_assignment_active': cleanup.get('after_owned_assignment_active'),
            'after_active_assignments': cleanup.get('after_active_assignments'),
            'elapsed_upper_bound_seconds': cleanup.get('elapsed_until_release_check_seconds'),
            'under_original_4h_cap': cleanup.get('under_original_4h_cap'),
            'interpretation': 'Assignment was already absent at both authenticated checks. No operator stop was issued; actual termination time, actor and cause are unknown.',
        }
    ledger = base / 'verified_remote/run/ledger.json'
    result['latest_physical_ledger'] = reader.json(ledger) if ledger.is_file() else None
    output.mkdir(parents=True, exist_ok=True)
    try:
        result['figures'] = figures(result, output)
        result['figure_status'] = 'created_from_completed_evidence' if result['figures'] else 'not_created_no_completed_eligible_data'
    except ImportError as exc:
        result['figures'] = []
        result['figure_status'] = f'optional_plot_dependency_unavailable: {exc}'
    save(output / 'summary.json', result)
    save(output / 'source_read_log.json', {'files': list(reader.log.values()), 'unique_files_opened': len(reader.log),
                                         'response_files_opened_before_release_and_completion_gates_passed': False})
    (output / 'summary.md').write_text(markdown(result), encoding='utf-8')
    with (output / 'case_outcomes.jsonl').open('w', encoding='utf-8') as f:
        for row in evidence:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
    print(json.dumps({'status': state, 'stages': {k: v['status'] for k, v in stages.items()},
                      'source_files_opened': len(reader.log), 'output': safe_relative(output)}))
    return result


def self_test(output):
    """Synthetic gate tests; never touch canonical response files or an LLM."""
    import tempfile
    findings = []
    with tempfile.TemporaryDirectory(prefix='reporter_gate_', dir=output) as temp:
        root = Path(temp)
        assert root.resolve().is_relative_to(output.resolve()), 'Fixture cleanup must remain under the owned output directory'
        base = root / 'results';work = root / 'work';run = base / 'verified_remote/run'
        (run / 'final').mkdir(parents=True);(work / 'bundle').mkdir(parents=True)
        plan = work / 'bundle/baseline_plan.json';save(plan, {'synthetic_fixture_only': True})
        response = run / 'final/baseline.jsonl';response.write_text('DO NOT OPEN: not JSON', encoding='utf-8')
        r = Reader();g = gate_stage(r, base, work, 'final', plan)
        assert g['status'] == 'not_executed_or_incomplete' and str(response.resolve()) not in r.log
        findings.append({'fixture': 'missing_completion_does_not_open_responses', 'PASS': True})
        config = run / 'configs/final';config.mkdir(parents=True)
        job = {'stage': 'final'};save(config / 'job.json', job)
        save(config / 'GO.json', {'root_release': False, 'audit_release': True})
        save(run / 'final/complete.json', {'stage': 'final'})
        r = Reader();g = gate_stage(r, base, work, 'final', plan)
        assert g['status'] == 'blocked_by_release_gate' and str(response.resolve()) not in r.log
        findings.append({'fixture': 'false_root_release_does_not_open_responses', 'PASS': True})
        data = base / 'final_dataset.json';save(data, {'cases': [{'case_id': str(i)} for i in range(120)]})
        frozen = base / 'frozen_policy.json';save(frozen, {'policies': []})
        worker_file = work / 'bundle/worker.py';worker_file.write_text('# Synthetic metadata gate fixture only\n', encoding='utf-8')
        code_sha = digest(worker_file.read_bytes())
        manifest = base / 'execution_manifest.json';save(manifest, {'worker.py': {'sha256': code_sha}})
        job.update(protocol_sha256=digest(plan.read_bytes()), execution_manifest_sha256=digest(manifest.read_bytes()),
                   dataset_file=data.name, dataset_sha256=digest(data.read_bytes()),
                   frozen_policy_file=frozen.name, frozen_policy_sha256=digest(frozen.read_bytes()), policies=[],
                   policy_frozen_before_final_input_release=True)
        save(config / 'job.json', job)
        save(config / 'GO.json', {'root_release': True, 'audit_release': True, 'job_sha256': digest((config / 'job.json').read_bytes()),
                                 'code_sha256': code_sha, 'policy_freeze_verified': True})
        save(run / 'final/complete.json', {'stage': 'final', 'frozen_policy_sha256': 'wrong', 'controls': list(CONTROLS), 'policy_count': 0})
        r = Reader();g = gate_stage(r, base, work, 'final', plan)
        assert g['status'] == 'blocked_by_release_gate' and str(response.resolve()) not in r.log
        findings.append({'fixture': 'policy_SHA_mismatch_does_not_open_responses', 'PASS': True})
        save(run / 'final/complete.json', {'stage': 'final', 'frozen_policy_sha256': digest(frozen.read_bytes()), 'controls': list(CONTROLS), 'policy_count': 0})
        r = Reader();g = gate_stage(r, base, work, 'final', plan)
        assert g['status'] == 'gate_pass' and not g['response_files_opened']
        dup = base / 'duplicate.jsonl';dup.write_text('{"case_id":"x"}\n{"case_id":"x"}\n', encoding='utf-8')
        try:
            r.rows(dup)
            raise AssertionError('Duplicate was accepted')
        except EvidenceError:
            pass
        assert metric(0, 0)['rate'] is None and display(metric(0, 0)) == 'N/A'
        original = {}
        for role in ROLES:
            original[role] = {'case_id': role, 'world_id': 'synthetic_world', 'role': role,
                'grade': {'outcome': 'lure' if role == 'trap' else 'correct'}, 'valid': True,
                'generated_ids': [1], 'eos_terminated': True, 'truncated': False,
                'visible_thinking_tags': False, 'runtime_post_hook': [], 'edited_steps': 0,
                'gate': {'gate': 'not_open'}}
        edited = [dict(row, grade={'outcome': 'correct' if role == 'trap' else 'other_incorrect' if role == 'counterfactual' else 'correct'})
                  for role, row in original.items()]
        measured = policy_summary(edited, {'synthetic_world': original},
            {'policy_id': 'synthetic', 'window': 'content_first1', 'dose': 1, 'norm_cap_ratio': .1}, 'SAE_fixed')
        assert measured['TSP_correction'] == metric(1, 1)
        assert measured['preservation']['control']['harm'] == metric(0, 1)
        assert measured['preservation']['counterfactual']['harm'] == metric(1, 1)
        assert measured['descriptive_TSP_correction_with_edited_C_and_CF_correct'] == metric(0, 1)
        assert measured['descriptive_CF_counterparts_among_corrected_TSP']['edited_CF_lost_from_baseline_correct'] == 1
        assert measured['runtime']['actual_ratio_max'] is None and measured['runtime']['responses_without_hook_application'] == 4
        original['counterfactual'] = dict(original['counterfactual'], grade={'outcome': 'other_incorrect'})
        edited = [dict(row, grade={'outcome': 'correct'}) for row in original.values()]
        repaired = policy_summary(edited, {'synthetic_world': original},
            {'policy_id': 'synthetic', 'window': 'content_first1', 'dose': 1, 'norm_cap_ratio': .1}, 'SAE_fixed')
        assert repaired['descriptive_TSP_correction_with_edited_C_and_CF_correct'] == metric(1, 1)
        cf = repaired['descriptive_CF_counterparts_among_corrected_TSP']
        assert cf['edited_CF_preserved_from_baseline_correct'] == 0 and cf['edited_CF_newly_correct_from_baseline_wrong'] == 1
        histogram_cases = [{'case_id': role, 'answer_spec': {'gold': gold}} for role, gold in zip(ROLES, ('7', '12', '21', '12'))]
        histogram_rows = [dict(original[role], grade={'outcome': outcome, 'normalized': value},
                              valid=outcome in PARSEABLE, truncated=outcome == 'truncated')
                          for role, outcome, value in zip(ROLES, ('correct', 'other_incorrect', 'manual_review', 'truncated'), ('7', '7', None, None))]
        hist = generated_answer_histograms(histogram_rows, histogram_cases,
                    {'all_four': ['6', '7', '8'], 'successful_two': ['6', '7']})['by_role']
        assert hist['trap']['numeric_histograms_by_grade_outcome']['other_incorrect'] == {'7': 1}
        assert hist['trap']['old4_training_labels']['hits_when_role_gold_outside_old_label_set'] == 1
        assert hist['counterfactual']['numeric_parsed_responses'] == 0 and hist['counterfactual']['old4_training_labels']['fraction_of_numeric_parsed_responses']['rate'] is None
        assert hist['paraphrase']['numeric_histogram'] == {} and hist['paraphrase']['truncated_responses'] == 1
        findings.append({'fixture': 'matching_gate_duplicates_zero_denominator_and_independent_metric_counts', 'PASS': True})
    save(output / 'self_test_results.json', {'synthetic_only': True, 'fixtures': findings, 'model_or_API_calls': 0})
    print(json.dumps({'synthetic_fixtures_passed': len(findings), 'model_or_API_calls': 0}))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--base', type=Path, default=DEFAULT_BASE)
    p.add_argument('--work', type=Path, default=DEFAULT_WORK)
    p.add_argument('--output', type=Path)
    p.add_argument('--self-test', action='store_true')
    a = p.parse_args();output = a.output or a.base / 'offline_summary'
    output.mkdir(parents=True, exist_ok=True)
    if a.self_test:
        self_test(output)
    else:
        report(a.base, a.work, output)


if __name__ == '__main__':
    main()
