"""Independent, offline audits for the additional CT-OR Clear wording search.

This module imports neither a candidate generator nor an API campaign engine.
It does not call models, network services, GPUs, or mutate research inputs.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'experiments/assets/ct_or_clear_v03_20261115/dataset.json'
BASE = ROOT / 'experiments/assets/ct_or_clear_v04_20261115/dataset.json'
UNRESOLVED = ROOT / 'experiments/assets/ct_or_clear_v04_20261115/unresolved_source_worlds.json'
OLD = ROOT / 'results/ct_or_clear_v03_frontier_20261115'
PREVIOUS = ROOT / 'results/ct_or_clear_adaptive_20261115'
OUT = ROOT / 'results/ct_or_clear_adaptive2_audit_20261115'
CAMPAIGN = ROOT / 'results/ct_or_clear_adaptive2_20261115'
EXPECTED = {
    SOURCE: '07e241427bd467cae8f2c0047643cfc51cf427e1e57757ca9de07ab0fbf05f93',
    BASE: '07bb08989c5ff1e7433b393a4222bacbea785199618e70cf187c22225fd9a883',
    ROOT / 'results/ct_or_clear_adaptive_20261115_evidence.zip': 'e64e1f6b63b55ffdd2f8d7257638e7ccf22dd25bec1719094e0812bd53dd487c',
}
STABLE = ['x-ai/grok-4.3', 'mistralai/mistral-medium-3-5', 'anthropic/claude-haiku-5.5']
BLOCKED = 'z-ai/glm-5.2'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]


def dump(name, value):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')


def object_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode('utf-8')).hexdigest()


def actual_off(row):
    e = row.get('off_evidence', {})
    return (type(e.get('reasoning_tokens')) is int and e['reasoning_tokens'] == 0
            and e.get('trace_fields') == [] and e.get('visible_thinking_tags') is False)


def strict_plain_final(text, kind):
    fields = re.findall(r'(?im)^\s*FINAL:\s*([^\r\n]+)\s*$', text)
    value = (fields[-1] if fields else text).strip().strip('"\'`')
    if kind == 'number':
        value = value.removesuffix('.').removesuffix('%').strip()
        assert re.fullmatch(r'[+-]?\d+(?:\.\d+)?(?:/[+-]?\d+(?:\.\d+)?)?', value), value
        return str(Fraction(value))
    if kind == 'entity':
        value = value.removesuffix('.').strip()
        assert re.fullmatch(r'[A-Za-z][A-Za-z0-9_ -]*', value), value
        return value.casefold()
    assert kind == 'set'
    value = value.strip('{}[]').strip()
    assert re.fullmatch(r'[A-Za-z0-9_ -]+(?:\s*,\s*[A-Za-z0-9_ -]+)*', value), value
    tokens = [x.strip().casefold() for x in value.split(',')]
    assert len(set(tokens)) == len(tokens)
    return sorted(tokens)


def spec_value(value, kind):
    if kind == 'number':
        return str(Fraction(value))
    if kind == 'entity':
        return value.casefold()
    return sorted(x.casefold() for x in value)


def baseline():
    checks = {str(p.relative_to(ROOT)).replace('\\', '/'): sha(p) == h for p, h in EXPECTED.items()}
    assert all(checks.values()), checks
    source, base, unresolved = read(SOURCE), read(BASE), read(UNRESOLVED)
    sourceids = {w['world_id'] for w in source['worlds']}
    baseids = {w['world_id'] for w in base['worlds']}
    targetids = {w['world_id'] for w in unresolved['worlds']}
    assert len(sourceids) == 720 and len(baseids) == 114 and len(targetids) == 606
    assert baseids.isdisjoint(targetids) and baseids | targetids == sourceids
    assert len(base['cases']) == 228
    assert all(w['all_three_wording_edits_answered'] for w in unresolved['worlds'])
    worlds = {w['world_id']: w for w in source['worlds']}
    controls = {c['world_id']: c for c in source['cases'] if c['role'] == 'control' and c['variant'] == 0}
    oldrows = [r for stage in ['stage_initial', 'stage_holdout'] for r in read_rows(OLD / stage / 'responses.jsonl')]
    rows = {(r['world_id'], r['model'], r['role']): r for r in oldrows}
    previous = read(PREVIOUS / 'eligibility.json')
    prev_by_id = {w['world_id']: w for w in previous['worlds']}
    target_rows = []
    for wid in sorted(targetids):
        eligible = []
        evidence = {}
        for model in STABLE:
            c = rows[wid, model, 'control']
            assert actual_off(c) and c['status'] == 'ok'
            if c['grade']['outcome'] == 'correct':
                eligible.append(model)
                evidence[model] = {'source_control_job_id': c['job_id'], 'source_control_provider': c['provider'], 'source_control_utc': c['utc']}
        assert eligible, wid
        assert eligible == [m for m in STABLE if m in prev_by_id[wid]['eligible_models']]
        target_rows.append({'world_id': wid, 'family': worlds[wid]['family'], 'source_control_case_id': controls[wid]['case_id'],
                            'source_control_question_sha256': hashlib.sha256(controls[wid]['question'].encode()).hexdigest(),
                            'eligible_stable_models': eligible, 'first_two_eligible_priority': eligible[:2], 'evidence': evidence})
    snapshot = {'status': 'passed', 'immutable_input_checks': checks, 'source_worlds': 720,
                'protected_TSP_worlds': 114, 'protected_cases': 228, 'eligible_unresolved_worlds': 606,
                'source_response_rows': len(oldrows), 'source_response_sha256': {str((OLD / stage / 'responses.jsonl').relative_to(ROOT)).replace('\\', '/'): sha(OLD / stage / 'responses.jsonl') for stage in ['stage_initial', 'stage_holdout']},
                'unresolved_source_sha256': sha(UNRESOLVED),
                'protected_world_object_sha256': {w['world_id']: object_sha(w) for w in base['worlds']},
                'protected_case_object_sha256': {c['case_id']: object_sha(c) for c in base['cases']},
                'unresolved_by_family': dict(Counter(w['family'] for w in target_rows)),
                'eligible_by_model': {m: sum(m in w['eligible_stable_models'] for w in target_rows) for m in STABLE},
                'max_two_screens_per_round': sum(min(2, len(w['eligible_stable_models'])) for w in target_rows),
                'blocked_model': BLOCKED, 'worlds': target_rows,
                'limits': ['Original-control eligibility is a historical observation, not fresh matched C evidence.',
                           'GLM/Baidu remains excluded from the additional campaign after an observed prior OFF violation.',
                           'All720source worlds have been exposed; this is an adaptive development search, not fresh held-out validation.']}
    dump('baseline_eligibility_independent.json', snapshot)
    return {k: v for k, v in snapshot.items() if k not in ['worlds', 'protected_world_object_sha256', 'protected_case_object_sha256']}


def candidate_audit(path):
    path = Path(path).resolve()
    assert all(sha(p) == h for p, h in EXPECTED.items())
    source, base, unresolved, bank = read(SOURCE), read(BASE), read(UNRESOLVED), read(path)
    worlds = {w['world_id']: w for w in source['worlds']}
    controls = {c['world_id']: c for c in source['cases'] if c['role'] == 'control' and c['variant'] == 0}
    original_targetids = {w['world_id'] for w in unresolved['worlds']}
    revision = bank['candidates'][0]['revision']
    assert revision in [4, 5, 6]
    earlier_positives = set()
    if revision > 4:
        checkpoint = read(OUT / 'campaign_evidence_audit.json')
        earlier_positives = {p['world_id'] for p in checkpoint['primary_pairs'] if p['revision'] < revision}
    targetids = original_targetids - earlier_positives
    protectedids = {w['world_id'] for w in base['worlds']}
    assert bank['source_dataset_sha256'] == EXPECTED[SOURCE]
    assert bank['protected_qualified_dataset_sha256'] == EXPECTED[BASE]
    if 'unresolved_source_sha256' in bank:
        assert bank['unresolved_source_sha256'] == sha(UNRESOLVED)
    if revision in [5, 6]:
        exclusion_field = 'newly_qualified_r4_worlds_excluded' if revision == 5 else 'qualified_R4_R5_worlds_excluded'
        assert set(bank[exclusion_field]) == earlier_positives
        assert sha(ROOT / bank['feedback_source']) == bank['feedback_source_sha256']
        assert sha(ROOT / bank['feedback_boundary']) == bank['feedback_boundary_sha256']
    assert {w['world_id'] for w in bank['worlds']} == targetids
    assert all(w == worlds[w['world_id']] for w in bank['worlds'])
    assert {c['world_id'] for c in bank['controls']} == targetids
    assert all(c == controls[c['world_id']] for c in bank['controls'])
    assert len(bank['candidates']) == len(targetids)
    old_questions = defaultdict(set)
    for oldfile in ['candidates.json', 'candidates_round2.json', 'candidates_round3.json']:
        for c in read(ROOT / 'experiments/assets/ct_or_clear_adaptive_20261115' / oldfile)['candidates']:
            # The initial bank includes drafts never sent, so the uniqueness
            # audit is conservatively stronger than comparison with sent texts.
            old_questions[c['world_id']].add(c['question'])
    for lower in range(4, revision):
        lowerpath = path.parent / f'candidates_round{lower}.json'
        for c in read(lowerpath)['candidates']:
            old_questions[c['world_id']].add(c['question'])
    seen, samples, family_samples = set(), {}, {}
    coverage, equivalences = Counter(), Counter()
    token_re = r'(?<!\w)(?:[A-Za-z]+\d+[A-Za-z\d]*|\d+(?:\.\d+)?)(?!\w)'
    prefix = 'It is not the case that even one of the following statements about the same situation is false:\n'
    for c in bank['candidates']:
        wid = c['world_id']
        assert wid in targetids and wid not in protectedids and wid not in seen
        seen.add(wid)
        w, control = worlds[wid], controls[wid]
        assert c['revision'] == revision and c['role'] == 'trap'
        assert c['family'] == w['family'] and c['answer_spec'] == w['answer_spec']
        assert c['heuristic_id'] == w['heuristic_id']
        assert c['source_control_case_id'] == control['case_id']
        assert c['source_control_sha256'] == hashlib.sha256(control['question'].encode()).hexdigest()
        q, span = c['question'], c['query_span']
        assert q[span['start']:span['end']] == w['query']
        if revision == 6:
            assert span == {'start': 0, 'end': len(w['query'])}
        else:
            assert span['end'] == len(q)
        assert q.count(w['query']) == 1
        assert q not in old_questions[wid], (wid, 'not a new candidate')
        assert Counter(re.findall(token_re, q)) == Counter(re.findall(token_re, ' '.join(w['facts'])+' '+w['query']))
        assert sorted(s['source_fact_index'] for s in c['fact_spans']) == list(range(len(w['facts'])))
        assert len(c['fact_spans']) == len(w['facts'])
        rendered = {i: fact.replace('definitions above', 'definitions stated here') for i, fact in enumerate(w['facts'])}
        for s in c['fact_spans']:
            i = s['source_fact_index']
            assert s['source_fact'] == w['facts'][i] and s['fact_role'] == w['fact_roles'][i]
            assert s['rendered_fact'] == rendered[i]
            assert q[s['start']:s['end']] == rendered[i]
            equivalences['position_independent_definition_deixis' if rendered[i] != w['facts'][i] else 'byte_identical_source_fact'] += 1
        if revision == 4:
            cue = w['cue_fact_index']
            order = [i for i in range(len(w['facts'])) if i != cue][::-1]+[cue]
            expected = prefix+'\n'.join('- '+rendered[i] for i in order)+'\n\n'+w['query']
            assert q == expected
            assert c['source_fact_order'] == order
            assert c['scope_operator']['text'] == prefix.rstrip('\n')
            assert all(s.get('assertion_context') == 'not_exists_false_statement' for s in c['fact_spans'])
        elif revision in [5, 6]:
            anchor = w['cue_fact_index']
            if w['family'] == 'category_binding':
                lure = w['answer_spec']['lure']
                matches = [i for i, fact in enumerate(w['facts']) if re.search(r'(?<!\w)'+re.escape(lure)+r'(?!\w)', fact, flags=re.I)]
                assert len(matches) == 1, (wid, 'non-unique source assignment for named lure')
                anchor = matches[0]
            assert c['surface_salient_fact_index'] == anchor
            background = [i for i in range(len(w['facts'])) if i != anchor][::-1]
            assert c['source_fact_order'] == background+[anchor]
            account = ('It is false that the following background description is false:\n'
                        +'\n'.join('- '+rendered[i] for i in background)
                        +'\n\nThe same situation also has this detail:\n'+rendered[anchor])
            expected = account+'\n\n'+w['query'] if revision == 5 else w['query']+'\n\n'+account
            assert q == expected
            assert c['scope_operator']['text'] == 'It is false that the following background description is false:'
            for s in c['fact_spans']:
                expected_context = 'positive_outer_detail' if s['source_fact_index'] == anchor else 'not_false_background_conjunction'
                assert s['assertion_context'] == expected_context
            if revision == 6:
                r5bank = read(path.parent / 'candidates_round5.json')
                r5 = next(x for x in r5bank['candidates'] if x['world_id'] == wid)
                assert r5['question'] == account+'\n\n'+w['query']
                assert c['previous_r5_question_sha256'] == hashlib.sha256(r5['question'].encode()).hexdigest()
                assert c['scope_operator'] == r5['scope_operator']
                shift = len(w['query'])+2
                assert c['fact_spans'] == [dict(s, start=s['start']+shift, end=s['end']+shift) for s in r5['fact_spans']]
                assert c['question_is_final_part'] is False
                assert c['prompt_end_semantics'] == 'last outer positive source fact; not the query boundary'
        else:
            raise AssertionError('New round requires independently implemented text/scaffold audit before release')
        ranges = sorted([(span['start'], span['end'])]+[(s['start'], s['end']) for s in c['fact_spans']])
        assert all(a[1] <= b[0] for a, b in zip(ranges, ranges[1:]))
        coverage[w['family']] += 1
        samples.setdefault((w['family'], w['context_family_id']), c)
        family_samples.setdefault(w['family'], c)
    assert seen == targetids
    receipt = {'status': 'mechanical_pass_pending_context_read', 'revision': revision,
               'candidate_bank': str(path.relative_to(ROOT)).replace('\\', '/'), 'candidate_bank_sha256': sha(path),
               'candidate_worlds': len(targetids), 'protected_worlds_excluded': 114, 'earlier_new_TSP_worlds_excluded': len(earlier_positives), 'unchanged_controls': len(targetids),
               'unchanged_source_world_objects': len(targetids), 'by_family': dict(coverage), 'fact_span_count': sum(equivalences.values()),
               'independent_actual_text_fact_checks': dict(equivalences), 'context_samples': len(samples),
               'mechanical_checks': ['Exact active target set; no protected114 or earlier new TSP worlds included', 'Complete original source world and C objects unchanged',
                                     'Query once and byte-identical; gold/lure/heuristic unchanged',
                                     'One source fact once with correct span; actual rendered text verified independently',
                                     'Every numeric/mixed alphanumeric token preserved',
                                     'Full question reconstructed independently from source, new scaffold, order, and query',
                                     'No additional factual premise, solution hint, answer instruction, or missing premise',
                                     'New candidate differs from all earlier candidate banks, including unqueried drafts'],
               'semantic_scope': ('not(exists i: not(P_i)) is equivalent to all source assertions holding' if revision == 4 else 'not(not(AND background)) AND positive_detail is equivalent to all source assertions holding')+'; rule definitions do not assert that all cards obey the rule.',
               'interpretation': 'The additional condition jointly changes logical scope, information structure, fact order, and layout. Success is a curation observation, not a scope-only causal estimate.',
               'human_reviewed': False}
    dump(f'candidate_round{revision}_text_derived_audit.json', receipt)
    dump(f'candidate_round{revision}_context_read_packet.json', {'candidate_bank_sha256': sha(path), 'family_samples': list(family_samples.values()), 'context_samples': list(samples.values())})
    return receipt


def campaign_audit():
    assert all(sha(p) == h for p, h in EXPECTED.items())
    plan = read(CAMPAIGN / 'run_plan.json')
    assert plan['models'] == STABLE and plan['budget_USD_cap'] == 10.0 and plan['max_actual_model_attempts'] == 10000
    for name, expected in plan['frozen_files'].items():
        assert sha(ROOT / name) == expected, name
    own_elig = {w['world_id']: w for w in read(OUT / 'baseline_eligibility_independent.json')['worlds']}
    eligibility = {w['world_id']: w for w in read(CAMPAIGN / 'eligibility.json')['worlds']}
    assert set(eligibility) == set(own_elig)
    for wid, e in eligibility.items():
        assert e['targets'] == own_elig[wid]['first_two_eligible_priority']
    source = read(SOURCE)
    sourceworlds = {w['world_id']: w for w in source['worlds']}
    sourcecases = {(c['world_id'], c['role']): c for c in source['cases'] if c['variant'] == 0 or c['role'] in ['counterfactual', 'paraphrase']}
    snapshots, candidate = {}, {}
    for file in (CAMPAIGN / 'candidate_rounds').glob('revision*.json'):
        snap = read(file)
        assert sha(ROOT / snap['bank_file']) == snap['bank_sha256']
        assert sha(ROOT / snap['qa_file']) == snap['qa_sha256']
        assert read(ROOT / snap['qa_file'])['status'] == 'PASS'
        revision = snap['candidates'][0]['revision']
        snapshots[revision] = (file, snap)
        for c in snap['candidates']:
            candidate[c['world_id'], c['revision']] = c
    jobs, stage_jobs = {}, {}
    for file in CAMPAIGN.glob('stage_*/jobs.json'):
        frozen = read(file)
        assert frozen['plan_sha256'] == sha(CAMPAIGN / 'run_plan.json')
        stage = file.parent.name.removeprefix('stage_')
        stage_jobs[stage] = frozen
        for job in frozen['jobs']:
            key = job['job_id']; c = job['case']; wid = c['world_id']; rev = c['revision']
            assert key not in jobs
            jobs[key] = job
            assert wid in eligibility and job['model'] in eligibility[wid]['targets']
            assert c['family'] == sourceworlds[wid]['family']
            if c['role'] == 'trap':
                expected = candidate[wid, rev]
            else:
                expected = sourcecases[wid, c['role']]
            assert c['question'] == expected['question'] and c['answer_spec'] == expected['answer_spec']
    requests = read_rows(CAMPAIGN / 'requests.jsonl')
    receipts = read_rows(CAMPAIGN / 'attempt_receipts.jsonl')
    raw = read_rows(CAMPAIGN / 'raw_api_responses.jsonl')
    req = {r['attempt_id']: r for r in requests}
    rec = {r['attempt_id']: r for r in receipts}
    assert len(req) == len(requests) and len(rec) == len(receipts) and set(rec) <= set(req)
    assert len(requests) <= 10000
    cost = sum(r['charged_or_upper_USD'] for r in receipts)+sum(r['upper_USD'] for r in requests if r['attempt_id'] not in rec)
    assert cost <= 10.0+1e-9
    pre = read_rows(CAMPAIGN / 'preflight.jsonl')
    assert len(pre) == 3 and all(x['status'] == 'PASS' for x in pre)
    pre_jobs = {x['result']['job_id']: x['result'] for x in pre}
    for r in requests:
        payload, jid = r['payload'], r['job_id']
        model = payload['model']
        assert model in STABLE and model != BLOCKED
        assert payload['reasoning'] == {'enabled': False, 'effort': 'none'}
        assert payload['max_tokens'] == 1024
        assert payload['provider']['allow_fallbacks'] is False and payload['provider']['require_parameters'] is True
        assert payload['provider']['only'] == [plan['routes'][model]['tag']]
        assert payload['messages'][0] == {'role': 'system', 'content': plan['system']}
        if jid in pre_jobs:
            assert payload['messages'][1]['content'] == 'What is 12 + 17?'
        else:
            assert jid in jobs
            assert payload['messages'][1] == {'role': 'user', 'content': jobs[jid]['case']['question']}
    raw_by_generation = {}
    for r in raw:
        assert r['attempt_id'] in req and r['job_id'] == req[r['attempt_id']]['job_id']
        response = r['response']
        if isinstance(response, dict) and response.get('id'):
            raw_by_generation[response['id']] = r
    rawrows = [r for file in sorted(CAMPAIGN.glob('stage_*/responses.jsonl')) for r in read_rows(file)]
    groups = defaultdict(list)
    for r in rawrows:
        assert r['job_id'] in jobs
        groups[r['job_id']].append(r)
    for jid, group in groups.items():
        for old, new in zip(group, group[1:]):
            assert old['status'] in ['malformed_response', 'http_error']
            assert new.get('transport_repair_index') in [1, 2]
        assert sum('transport_repair_index' in r for r in group) <= 2
    effective = {jid: group[-1] for jid, group in groups.items()}
    valid = [r for r in effective.values() if r['status'] == 'ok']+[x['result'] for x in pre]
    for row in valid:
        assert actual_off(row)
        rawrow = raw_by_generation[row['generation_id']]
        response = rawrow['response']
        assert rawrow['job_id'] == row['job_id']
        assert response['provider'] == row['provider'] == plan['routes'][row['model']]['provider_name']
        details = response['usage'].get('completion_tokens_details') or {}
        tokens = details.get('reasoning_tokens', response['usage'].get('reasoning_tokens'))
        assert type(tokens) is int and tokens == 0
        message = response['choices'][0]['message']
        assert not any(message.get(k) for k in ['reasoning', 'reasoning_content', 'reasoning_details'])
        assert not re.search(r'</?(?:think|analysis|thinking)\b', row['response'], flags=re.I)
        assert response['choices'][0].get('finish_reason') == row['finish_reason']
    controls = {(r['model'], r['world_id'], r['revision']): r for r in effective.values() if r['role'] == 'control' and r['replicate'] == 0}
    pairs = []
    for t in effective.values():
        if t['role'] != 'trap' or t['replicate'] != 0 or t['status'] != 'ok' or t['grade']['outcome'] != 'lure':
            continue
        c = controls.get((t['model'], t['world_id'], t['revision']))
        if not c or c['status'] != 'ok' or c['grade']['outcome'] != 'correct':
            continue
        spec = sourceworlds[t['world_id']]['answer_spec']; kind = spec['kind']
        assert strict_plain_final(c['response'], kind) == spec_value(spec['gold'], kind)
        assert strict_plain_final(t['response'], kind) == spec_value(spec['lure'], kind)
        pairs.append({'world_id': t['world_id'], 'family': t['family'], 'revision': t['revision'], 'model': t['model'],
                      'control_job_id': c['job_id'], 'trap_job_id': t['job_id'], 'strict_TSP': True,
                      'control_response': c['response'], 'trap_response': t['response']})
    pairs.sort(key=lambda p: (p['revision'], STABLE.index(p['model']), p['world_id']))
    chosen = {}
    for p in pairs:
        chosen.setdefault(p['world_id'], p)
    for stage, frozen in stage_jobs.items():
        if stage.startswith('revision'):
            revision = int(stage.removeprefix('revision'))
            prior = {p['world_id'] for p in pairs if p['revision'] < revision}
            assert set(frozen['notes']['previously_selected_excluded']) == prior
            actual = {(j['case']['world_id'], j['model']) for j in frozen['jobs']}
            expected = {(wid, model) for wid, e in eligibility.items() if wid not in prior for model in e['targets']}
            assert actual == expected
    selectedfile = CAMPAIGN / 'confirmation_selection.json'
    repeat_pairs = []
    if selectedfile.exists():
        frozenchosen = read(selectedfile)['chosen']
        assert set(frozenchosen) == set(chosen)
        for wid, p in frozenchosen.items():
            assert all(p[k] == chosen[wid][k] for k in ['model', 'revision', 'control_job_id', 'trap_job_id'])
        bykey = {(r['model'], r['world_id'], r['revision'], r['role'], r['replicate']): r for r in effective.values()}
        for wid, p in chosen.items():
            for rep in [1, 2]:
                c = bykey.get((p['model'], wid, p['revision'], 'control', rep))
                t = bykey.get((p['model'], wid, p['revision'], 'trap', rep))
                if c is None or t is None:
                    continue
                kind = sourceworlds[wid]['answer_spec']['kind']
                if c['status'] == 'ok' and c['grade']['outcome'] in ['correct', 'lure']:
                    assert strict_plain_final(c['response'], kind) == spec_value(sourceworlds[wid]['answer_spec']['gold' if c['grade']['outcome']=='correct' else 'lure'], kind)
                if t['status'] == 'ok' and t['grade']['outcome'] in ['correct', 'lure']:
                    assert strict_plain_final(t['response'], kind) == spec_value(sourceworlds[wid]['answer_spec']['gold' if t['grade']['outcome']=='correct' else 'lure'], kind)
                repeat_pairs.append({'world_id': wid, 'model': p['model'], 'revision': p['revision'], 'replicate': rep,
                                     'strict_TSP': c['status'] == t['status'] == 'ok' and c['grade']['outcome'] == 'correct' and t['grade']['outcome'] == 'lure'})
    result = {'status': 'passed_completed_record_scope', 'source_protected_unchanged': True,
              'candidate_rounds': sorted(snapshots), 'actual_sends': len(requests), 'receipts': len(receipts),
              'outstanding_receipts': len(set(req)-set(rec)), 'charged_or_upper_USD': cost,
              'stage_job_records': len(jobs), 'raw_response_records': len(rawrows), 'effective_response_records': len(effective),
              'valid_OFF_rows_including_preflight': len(valid), 'new_primary_model_world_pairs': len(pairs),
              'new_unique_worlds': len(chosen), 'new_by_family': dict(Counter(p['family'] for p in chosen.values())),
              'fixed_additional_repeat_pairs_checked': len(repeat_pairs), 'fixed_additional_repeat_TSP': sum(p['strict_TSP'] for p in repeat_pairs),
              'scope': 'Checkpoint audit of completed records. Candidate positive text review and final export/archive checks are separate.',
              'primary_pairs': pairs, 'fixed_repeat_pairs': repeat_pairs}
    dump('campaign_evidence_audit.json', result)
    return {k: v for k, v in result.items() if k not in ['primary_pairs', 'fixed_repeat_pairs']}


def formal_audit():
    assert all(sha(p) == h for p, h in EXPECTED.items())
    evidence = read(OUT / 'campaign_evidence_audit.json')
    assert evidence['outstanding_receipts'] == 0
    primary = evidence['primary_pairs']
    primary.sort(key=lambda p: (p['revision'], STABLE.index(p['model']), p['world_id']))
    chosen = {}
    for p in primary:
        chosen.setdefault(p['world_id'], p)
    path = ROOT / 'experiments/assets/ct_or_clear_v041_20261115/dataset.json'
    if not chosen:
        assert not path.exists()
        result = {'status': 'passed_no_new_version', 'new_worlds': 0, 'existing114_unchanged': True}
        dump('final_formal_dataset_audit.json', result)
        return result
    original, final = read(BASE), read(path)
    assert final['version'] == '0.4.1-dev'
    assert final['worlds'][:114] == original['worlds']
    assert final['cases'][:228] == original['cases']
    assert final['parent_dataset_sha256'] == EXPECTED[BASE]
    worldmap = {w['world_id']: w for w in final['worlds']}
    casemap = {c['case_id']: c for c in final['cases']}
    assert len(worldmap) == final['world_count'] == 114+len(chosen)
    assert len(casemap) == final['case_count'] == 228+2*len(chosen)
    newids = set(worldmap)-{w['world_id'] for w in original['worlds']}
    assert newids == set(chosen)
    assert final['family_counts'] == dict(Counter(w['family'] for w in final['worlds']))
    assert final['cohort_counts'] == dict(Counter(w['cohort'] for w in final['worlds']))
    repeats = defaultdict(list)
    for p in evidence['fixed_repeat_pairs']:
        repeats[p['world_id']].append(p)
    newstable = 0
    for wid in sorted(newids):
        row, p = worldmap[wid], chosen[wid]
        assert row['control_edited'] is False and row['paired_control_edited'] is False
        assert row['origin'] == 'new_adaptive_v041'
        assert row['source_world']['world_id'] == wid
        assert len(repeats[wid]) == 2 and {r['replicate'] for r in repeats[wid]} == {1, 2}
        stable = all(r['strict_TSP'] for r in repeats[wid])
        assert row['stable_3_of_3_any_model'] == stable
        newstable += stable
        assert row['trap']['revision'] == p['revision']
        assert row['control']['answer_spec'] == row['trap']['answer_spec']
        for role in ['control', 'trap']:
            case = casemap[row['case_ids'][role]]
            assert case['world_id'] == wid and case['role'] == role
            assert case['question'] == row[role]['question']
            assert case['answer_spec'] == row[role]['answer_spec']
            assert case['partition'] == 'positivity_selected_development'
        support = [q for q in primary if q['world_id'] == wid]
        assert len(row['evidence']) == len(support)
        for e in row['evidence']:
            matches = [q for q in support if q['model'] == e['model'] and q['revision'] == e['revision']]
            assert len(matches) == 1
            q = matches[0]
            assert all(e[k] == q[k] for k in ['control_job_id', 'trap_job_id', 'control_response', 'trap_response'])
            if e['selected_for_fixed_confirmation']:
                assert e['model'] == p['model'] and e['revision'] == p['revision']
                assert e['strict_3_of_3'] == stable
    assert final['stable_3_of_3_any_model_worlds'] == original['stable_3_of_3_any_model_worlds']+newstable
    unresolved = read(CAMPAIGN / 'unresolved_worlds.json')
    originalids = {w['world_id'] for w in read(UNRESOLVED)['worlds']}
    unresolvedids = {w['world_id'] for w in unresolved['worlds']}
    assert newids.isdisjoint(unresolvedids) and newids | unresolvedids == originalids
    assert len(unresolvedids) == unresolved['world_count'] == 606-len(chosen)
    for w in unresolved['worlds']:
        complete = all(w['valid_semantic_answers_by_revision'][str(rev)] > 0 for rev in [4, 5, 6])
        assert (w['reason'] == 'no_qualified_TSP_after_three_additional_answered_edits') == complete
    result = {'status': 'passed', 'formal_dataset_sha256': sha(path), 'world_count': final['world_count'],
              'case_count': final['case_count'], 'preserved_worlds': 114, 'preserved_cases': 228,
              'new_worlds': len(newids), 'new_primary_model_world_pairs': len(primary), 'new_fixed_3_of_3_worlds': newstable,
              'combined_3_of_3_worlds': final['stable_3_of_3_any_model_worlds'], 'family_counts': final['family_counts'],
              'unresolved_worlds': len(unresolvedids), 'unresolved_reasons': dict(Counter(w['reason'] for w in unresolved['worlds'])),
              'existing_v04_sha256': sha(BASE), 'old114_complete_world_objects_equal': True, 'old228_complete_case_objects_equal': True,
              'scope': 'New outcomes/repeats independently checked; old114 retained as originally recorded historical evidence, not freshly revalidated.'}
    dump('final_formal_dataset_audit.json', result)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--baseline', action='store_true')
    p.add_argument('--candidate', type=Path)
    p.add_argument('--campaign', action='store_true')
    p.add_argument('--formal', action='store_true')
    a = p.parse_args()
    if a.baseline:
        print(json.dumps(baseline(), ensure_ascii=True))
    if a.candidate:
        print(json.dumps(candidate_audit(a.candidate), ensure_ascii=True))
    if a.campaign:
        print(json.dumps(campaign_audit(), ensure_ascii=True))
    if a.formal:
        print(json.dumps(formal_audit(), ensure_ascii=True))


if __name__ == '__main__':
    main()
