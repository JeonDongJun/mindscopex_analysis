"""Last wording edit: move the unchanged query before the entire R5 account.

No API calls. The R4/R5 banks are read-only, and all already observed TSP worlds
are excluded after the completed R5 fresh-control boundary.
"""
from __future__ import annotations

import collections
import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import build_ct_or_clear_adaptive2_candidates_20261115 as D

OUT = D.OUT
RUN = ROOT / 'results/ct_or_clear_adaptive2_20261115'
R5_BANK = OUT / 'candidates_round5.json'
R5_SHA = '86d203a79e5ac3c78f20f8554d91f567a073a5721cae6717c079988a1e49381e'


def read_json(path):
    return json.loads(path.read_bytes())


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def boundary():
    saved = OUT / 'round5_boundary_for_round6.json'
    if saved.exists():
        return read_json(saved)
    evidence = {}
    for stage in ['revision5', 'matched5']:
        folder = RUN / ('stage_' + stage)
        jobs = read_json(folder / 'jobs.json')['jobs']
        actual = rows(folder / 'responses.jsonl')
        assert {j['job_id'] for j in jobs} == {r['job_id'] for r in actual}, f'{stage} not complete'
        evidence[stage] = {'jobs': len(jobs), 'response_records': len(actual),
                           'jobs_sha256': D.sha((folder / 'jobs.json').read_bytes()),
                           'responses_sha256': D.sha((folder / 'responses.jsonl').read_bytes())}
    selected = read_json(RUN / 'selected_new_evidence.json')
    assert all(p['revision'] in [4, 5] and p['strict_TSP'] for p in selected)
    feedback = read_json(RUN / 'search_feedback.json')
    frozen_feedback = OUT / 'round5_feedback_for_round6.json'
    D.frozen_write(frozen_feedback, feedback)
    value = {'previous_round': 5, 'source_stages': evidence, 'selected_pairs': selected,
             'selected_world_ids': sorted(p['world_id'] for p in selected),
             'feedback_source': frozen_feedback.relative_to(ROOT).as_posix(),
             'feedback_source_sha256': D.sha(frozen_feedback.read_bytes()),
             'response_to_feedback': 'Actual R4 and R5 outputs show some predesignated base-rate/category lures but mostly correct answers, and correct source/finite-set retrieval with the query last. R6 keeps the exact R5 fact account and changes only the query position to before that entire account. This is a final information-position stress test, not a new mathematical task or a claim of a particular internal process.'}
    D.frozen_write(saved, value)
    return value


def render(w, previous):
    old = previous['question']
    qspan = previous['query_span']
    assert old[qspan['start']:qspan['end']] == w['query']
    assert qspan['end'] == len(old)
    fact_account = old[:qspan['start']].rstrip()
    shift = len(w['query']) + 2
    text = w['query'] + '\n\n' + fact_account
    spans = copy.deepcopy(previous['fact_spans'])
    for s in spans:
        s['start'] += shift
        s['end'] += shift
        assert text[s['start']:s['end']] == s['rendered_fact']
    assert text[shift:] == fact_account
    return text, spans, {'start': 0, 'end': len(w['query'])}


def main():
    assert D.sha(D.SOURCE.read_bytes()) == D.SOURCE_SHA
    assert D.sha(D.QUALIFIED.read_bytes()) == D.QUALIFIED_SHA
    assert D.sha(R5_BANK.read_bytes()) == R5_SHA
    prior = boundary()
    source = read_json(D.SOURCE)
    original_ids = {w['world_id'] for w in read_json(D.UNRESOLVED)['worlds']}
    already_qualified = set(prior['selected_world_ids'])
    assert already_qualified <= original_ids
    remaining = original_ids - already_qualified
    assert remaining, 'All originally unresolved worlds now qualified; no R6 is required'
    worlds = [w for w in source['worlds'] if w['world_id'] in remaining]
    old = {c['world_id']: c for c in read_json(R5_BANK)['candidates']}
    assert remaining <= set(old)
    controls = {c['world_id']: c for c in source['cases'] if c['variant'] == 0 and c['role'] == 'control' and c['world_id'] in remaining}
    candidates = []
    for w in worlds:
        previous = old[w['world_id']]
        text, spans, qspan = render(w, previous)
        assert text.count(w['query']) == 1
        assert sorted(s['source_fact_index'] for s in spans) == list(range(len(w['facts'])))
        assert D.atoms(text) == D.atoms(' '.join(w['facts']) + ' ' + w['query'])
        for s in spans:
            assert D.atoms(s['source_fact']) == D.atoms(s['rendered_fact'])
        c = copy.deepcopy(previous)
        candidate_id = w['world_id'] + '__adaptive_r6_trap'
        c.update(candidate_id=candidate_id, case_id=candidate_id, revision=6,
                 question=text, fact_spans=spans, query_span=qspan,
                 surface_transformation='query_first_before_identical_R5_fact_account',
                 analysis_class='query_position_over_R5_logical_scope_account',
                 question_is_final_part=False,
                 prompt_end_semantics='last outer positive source fact; not the query boundary',
                 previous_r5_question_sha256=D.sha(previous['question'].encode('utf-8')),
                 draft_status='ready_for_independent_semantic_review')
        c['semantic_audit'].update(status='mechanical_checks_passed_pending_independent_semantic_review',
                                   query_position_changed=True,
                                   r5_fact_account_byte_identical=True)
        assert c['answer_spec'] == w['answer_spec'] == controls[w['world_id']]['answer_spec']
        assert c['question'] != previous['question']
        candidates.append(c)
    bank = {'name': 'CT-OR Clear final additional wording edit after R5 feedback',
            'date': '2026-11-15', 'status': 'round6_candidates_not_observed_evidence',
            'source_dataset_sha256': D.SOURCE_SHA, 'protected_qualified_dataset_sha256': D.QUALIFIED_SHA,
            'previous_round5_bank_sha256': R5_SHA,
            'feedback_boundary': (OUT / 'round5_boundary_for_round6.json').relative_to(ROOT).as_posix(),
            'feedback_boundary_sha256': D.sha((OUT / 'round5_boundary_for_round6.json').read_bytes()),
            'feedback_source': prior['feedback_source'], 'feedback_source_sha256': prior['feedback_source_sha256'],
            'response_to_feedback': prior['response_to_feedback'],
            'qualified_R4_R5_worlds_excluded': sorted(already_qualified),
            'previous114_excluded': True, 'families': source['families'],
            'worlds': copy.deepcopy(worlds), 'controls': copy.deepcopy(list(controls.values())),
            'counts': {'worlds': len(worlds), 'candidates': len(candidates), 'revision': 6,
                       'newly_qualified_before_R6_excluded': len(already_qualified)},
            'candidates': candidates}
    D.frozen_write(OUT / 'candidates_round6.json', bank)
    representatives = []
    seen = set()
    for w, c in zip(worlds, candidates):
        key = (w['family'], w['context_family_id'])
        if key not in seen:
            seen.add(key)
            representatives.append({'world': w, 'control': controls[w['world_id']], 'candidate': c})
    D.frozen_write(OUT / 'semantic_review_round6.json', representatives)
    audit = {'checks': 'PASS', 'candidate_bank': (OUT / 'candidates_round6.json').relative_to(ROOT).as_posix(),
             'candidate_bank_sha256': D.sha((OUT / 'candidates_round6.json').read_bytes()),
             'world_count': len(worlds), 'candidate_count': len(candidates),
             'by_family': dict(collections.Counter(w['family'] for w in worlds)),
             'fact_span_checks': sum(len(c['fact_spans']) for c in candidates),
             'context_samples': len(representatives), 'previous_new_TSP_worlds_excluded': len(already_qualified),
             'source_sha256_after': D.sha(D.SOURCE.read_bytes()),
             'qualified_sha256_after': D.sha(D.QUALIFIED.read_bytes()),
             'r5_bank_sha256_after': D.sha(R5_BANK.read_bytes())}
    assert audit['source_sha256_after'] == D.SOURCE_SHA
    assert audit['qualified_sha256_after'] == D.QUALIFIED_SHA
    assert audit['r5_bank_sha256_after'] == R5_SHA
    D.frozen_write(OUT / 'generation_audit_round6.json', audit)
    print(json.dumps(audit, ensure_ascii=True))


if __name__ == '__main__':
    main()
