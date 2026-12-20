"""Prepare R5 only after complete R4 screening and fresh-control feedback.

This separate entrypoint leaves the queried R4 generator and bank unchanged.
It never calls any API. Independent QA is still required before model use.
"""
from __future__ import annotations

import collections
import copy
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import build_ct_or_clear_adaptive2_candidates_20261115 as D

OUT = D.OUT
RUN = ROOT / 'results/ct_or_clear_adaptive2_20261115'
R4_BANK = OUT / 'candidates_round4.json'
R4_SHA = 'ba1da67895c19d38ce67dfe6ab3412567b1f8613dae1f3d98099e13a09527827'
PREFIX = 'It is false that the following background description is false:\n'
ANCHOR = '\nThe same situation also has this detail:\n'


def read_json(path):
    return json.loads(path.read_bytes())


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def salient_index(w):
    # Background the explicit gold assignment and make the familiar lure-name
    # assignment the outer positive detail. The source facts themselves and the
    # query are unchanged; this is a predesignated stimulus construction rule.
    if w['family'] == 'category_binding':
        lure = w['answer_spec']['lure']
        assert isinstance(lure, str)
        pattern = re.compile(r'(?<!\w)' + re.escape(lure) + r'(?!\w)', re.I)
        matches = [i for i, (role, fact) in enumerate(zip(w['fact_roles'], w['facts']))
                   if role.startswith('explicit_') and pattern.search(fact)]
        assert len(matches) == 1, (w['world_id'], matches)
        return matches[0]
    return w['cue_fact_index']


def render(w):
    anchor = salient_index(w)
    background = list(reversed([i for i in range(len(w['facts'])) if i != anchor]))
    assert background
    text = PREFIX
    spans = []
    for i in background + [anchor]:
        text += ANCHOR if i == anchor else '- '
        fact, method, proof = D.position_independent_fact(w['facts'][i])
        start = len(text)
        text += fact
        spans.append({'source_fact_index': i, 'fact_role': w['fact_roles'][i],
                      'start': start, 'end': len(text), 'source_fact': w['facts'][i],
                      'rendered_fact': fact, 'transformation': method,
                      'equivalence_argument': proof,
                      'assertion_context': 'positive_outer_detail' if i == anchor else 'not_false_background_conjunction'})
        text += '\n'
    text += '\n'
    qstart = len(text)
    text += w['query']
    return text, spans, {'start': qstart, 'end': len(text)}, background, anchor


def boundary():
    saved = OUT / 'round4_boundary_for_round5.json'
    if saved.exists():
        return read_json(saved)
    stages = {}
    for stage in ['revision4', 'matched4']:
        directory = RUN / ('stage_' + stage)
        jobs = read_json(directory / 'jobs.json')['jobs']
        observed = rows(directory / 'responses.jsonl')
        assert {j['job_id'] for j in jobs} == {r['job_id'] for r in observed}, f'{stage} not complete'
        stages[stage] = {'jobs': len(jobs), 'response_records': len(observed),
                         'jobs_sha256': D.sha((directory / 'jobs.json').read_bytes()),
                         'responses_sha256': D.sha((directory / 'responses.jsonl').read_bytes())}
    selected = read_json(RUN / 'selected_new_evidence.json')
    assert all(p['revision'] == 4 and p['strict_TSP'] for p in selected)
    feedback = (RUN / 'search_feedback.json').read_bytes()
    frozen_feedback = OUT / 'round4_feedback_for_round5.json'
    D.frozen_write(frozen_feedback, json.loads(feedback))
    value = {'previous_round': 4, 'source_stages': stages, 'selected_pairs': selected,
             'selected_world_ids': sorted(p['world_id'] for p in selected),
             'feedback_source': frozen_feedback.relative_to(ROOT).as_posix(),
             'feedback_source_sha256': D.sha(frozen_feedback.read_bytes()),
             'response_to_feedback': 'R4 actual outputs include designated base-rate denominator substitutions and category assignments after apparent misreading of the none-false operator. R5 changes which assertions are inside a double-negative background and which detail is positively asserted outside it. Source truth/query/gold/lure remain unchanged; this is a new information-structure intervention, not a claim about faithful internal reasoning.'}
    D.frozen_write(saved, value)
    return value


def main():
    assert D.sha(D.SOURCE.read_bytes()) == D.SOURCE_SHA
    assert D.sha(D.QUALIFIED.read_bytes()) == D.QUALIFIED_SHA
    assert D.sha(R4_BANK.read_bytes()) == R4_SHA
    prior = boundary()
    source = read_json(D.SOURCE)
    original_unresolved = {w['world_id'] for w in read_json(D.UNRESOLVED)['worlds']}
    qualified_r4 = set(prior['selected_world_ids'])
    assert qualified_r4 <= original_unresolved
    remaining = original_unresolved - qualified_r4
    assert remaining, 'No unresolved world remains; no R5 search is required'
    worlds = [w for w in source['worlds'] if w['world_id'] in remaining]
    controls = {c['world_id']: c for c in source['cases'] if c['variant'] == 0 and c['role'] == 'control' and c['world_id'] in remaining}
    old = {c['world_id']: c for c in read_json(R4_BANK)['candidates']}
    candidates = []
    for w in worlds:
        text, spans, qspan, background, anchor = render(w)
        assert text[qspan['start']:qspan['end']] == w['query']
        assert text.count(w['query']) == 1 and text.endswith(w['query'])
        assert sorted(s['source_fact_index'] for s in spans) == list(range(len(w['facts'])))
        for s in spans:
            assert text[s['start']:s['end']] == s['rendered_fact']
            assert D.atoms(s['source_fact']) == D.atoms(s['rendered_fact'])
        assert D.atoms(text) == D.atoms(' '.join(w['facts']) + ' ' + w['query'])
        c = copy.deepcopy(old[w['world_id']])
        candidate_id = w['world_id'] + '__adaptive_r5_trap'
        c.update(candidate_id=candidate_id, case_id=candidate_id, revision=5,
                 question=text, fact_spans=spans, query_span=qspan,
                 source_fact_order=background + [anchor],
                 surface_salient_fact_index=anchor,
                 surface_transformation='double_negative_background_and_positive_outer_detail',
                 analysis_class='logical_scope_and_information_structure_stress',
                 scope_operator={'text': PREFIX.rstrip(), 'formula': 'not(not(AND background)) AND positive_detail',
                                 'equivalence_argument': 'The background description is false only if some background assertion fails; asserting that its falsity is false asserts their conjunction. The outer detail is positively asserted about the same situation. All original assertions hold once.'},
                 draft_status='ready_for_independent_semantic_review')
        c['semantic_audit']['status'] = 'mechanical_checks_passed_pending_independent_semantic_review'
        assert c['answer_spec'] == w['answer_spec'] == controls[w['world_id']]['answer_spec']
        assert c['question'] != old[w['world_id']]['question']
        candidates.append(c)
    bank = {'name': 'CT-OR Clear extra wording search after observed R4 feedback',
            'date': '2026-11-15', 'status': 'round5_candidates_not_observed_evidence',
            'source_dataset_sha256': D.SOURCE_SHA, 'protected_qualified_dataset_sha256': D.QUALIFIED_SHA,
            'previous_round4_bank_sha256': R4_SHA,
            'feedback_boundary': (OUT / 'round4_boundary_for_round5.json').relative_to(ROOT).as_posix(),
            'feedback_boundary_sha256': D.sha((OUT / 'round4_boundary_for_round5.json').read_bytes()),
            'feedback_source': prior['feedback_source'], 'feedback_source_sha256': prior['feedback_source_sha256'],
            'response_to_feedback': prior['response_to_feedback'],
            'newly_qualified_r4_worlds_excluded': sorted(qualified_r4),
            'previous114_excluded': True, 'families': source['families'],
            'worlds': copy.deepcopy(worlds), 'controls': copy.deepcopy(list(controls.values())),
            'counts': {'worlds': len(worlds), 'candidates': len(candidates), 'revision': 5,
                       'newly_qualified_r4_excluded': len(qualified_r4)},
            'candidates': candidates}
    D.frozen_write(OUT / 'candidates_round5.json', bank)
    representatives = []
    seen = set()
    for w, c in zip(worlds, candidates):
        key = (w['family'], w['context_family_id'])
        if key not in seen:
            seen.add(key)
            representatives.append({'world': w, 'control': controls[w['world_id']], 'candidate': c})
    D.frozen_write(OUT / 'semantic_review_round5.json', representatives)
    audit = {'checks': 'PASS', 'candidate_bank': (OUT / 'candidates_round5.json').relative_to(ROOT).as_posix(),
             'candidate_bank_sha256': D.sha((OUT / 'candidates_round5.json').read_bytes()),
             'world_count': len(worlds), 'candidate_count': len(candidates),
             'by_family': dict(collections.Counter(w['family'] for w in worlds)),
             'fact_span_checks': sum(len(c['fact_spans']) for c in candidates),
             'context_samples': len(representatives), 'r4_qualified_worlds_excluded': len(qualified_r4),
             'source_sha256_after': D.sha(D.SOURCE.read_bytes()),
             'qualified_sha256_after': D.sha(D.QUALIFIED.read_bytes()),
             'r4_bank_sha256_after': D.sha(R4_BANK.read_bytes())}
    assert audit['source_sha256_after'] == D.SOURCE_SHA
    assert audit['qualified_sha256_after'] == D.QUALIFIED_SHA
    assert audit['r4_bank_sha256_after'] == R4_SHA
    D.frozen_write(OUT / 'generation_audit_round5.json', audit)
    print(json.dumps(audit, ensure_ascii=True))


if __name__ == '__main__':
    main()
