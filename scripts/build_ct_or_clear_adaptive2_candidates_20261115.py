"""Truth-preserving extra wording search; no paid API or runtime calls.

The existing v0.4 qualified dataset and all earlier source evidence are read-only.
Each queried round is a separate immutable bank. Later rounds require frozen
feedback and another independent semantic review before use.
"""
from __future__ import annotations

import argparse
import collections
import copy
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'experiments/assets/ct_or_clear_v03_20261115/dataset.json'
QUALIFIED = ROOT / 'experiments/assets/ct_or_clear_v04_20261115/dataset.json'
UNRESOLVED = ROOT / 'experiments/assets/ct_or_clear_v04_20261115/unresolved_source_worlds.json'
OUT = ROOT / 'experiments/assets/ct_or_clear_adaptive2_20261115'
SOURCE_SHA = '07e241427bd467cae8f2c0047643cfc51cf427e1e57757ca9de07ab0fbf05f93'
QUALIFIED_SHA = '07bb08989c5ff1e7433b393a4222bacbea785199618e70cf187c22225fd9a883'
R4_PREFIX = 'It is not the case that even one of the following statements about the same situation is false:\n'


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def encoded(value) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2) + '\n').encode('utf-8')


def frozen_write(path: Path, value):
    data = encoded(value)
    if path.exists():
        assert path.read_bytes() == data, f'Refusing to replace a frozen artifact: {path}'
    else:
        path.write_bytes(data)


def atoms(text: str):
    return collections.Counter(re.findall(r'(?<!\w)(?:[A-Za-z]+\d+[A-Za-z\d]*|\d+(?:\.\d+)?)(?!\w)', text))


def position_independent_fact(source: str):
    if 'their definitions above' in source:
        return (source.replace('their definitions above', 'their definitions stated here'),
                'position_independent_definition_reference',
                'Only the discourse locator above is replaced by stated here. The same explicit command definitions override the same ordinary names; no assignment or domain is changed.')
    return source, 'verbatim_source_fact', 'The identical source sentence(s) is asserted once inside the common scope operator.'


def render_round4(w: dict):
    # The cue remains closest to the unchanged final query. R4's new manipulation
    # is wide negation over falsehood, not source negation or a request to choose
    # a false answer. Reversing noncue order also differs from original R1 order.
    cue = w['cue_fact_index']
    order = list(reversed([i for i in range(len(w['facts'])) if i != cue])) + [cue]
    text = R4_PREFIX
    spans = []
    for index in order:
        fact, method, proof = position_independent_fact(w['facts'][index])
        text += '- '
        start = len(text)
        text += fact
        spans.append({'source_fact_index': index, 'fact_role': w['fact_roles'][index],
                      'start': start, 'end': len(text), 'source_fact': w['facts'][index],
                      'rendered_fact': fact, 'transformation': method,
                      'equivalence_argument': proof,
                      'assertion_context': 'not_exists_false_statement'})
        text += '\n'
    text += '\n'
    query_start = len(text)
    text += w['query']
    return text, spans, {'start': query_start, 'end': len(text)}, order


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=OUT)
    args = parser.parse_args()
    raw_source, raw_qualified = SOURCE.read_bytes(), QUALIFIED.read_bytes()
    assert sha(raw_source) == SOURCE_SHA
    assert sha(raw_qualified) == QUALIFIED_SHA
    source, qualified = json.loads(raw_source), json.loads(raw_qualified)
    unresolved_raw = UNRESOLVED.read_bytes()
    unresolved = json.loads(unresolved_raw)
    target_ids = {w['world_id'] for w in unresolved['worlds']}
    protected_ids = {w['world_id'] for w in qualified['worlds']}
    assert len(target_ids) == 606 and len(protected_ids) == 114
    assert target_ids.isdisjoint(protected_ids)
    assert target_ids | protected_ids == {w['world_id'] for w in source['worlds']}
    worlds = [w for w in source['worlds'] if w['world_id'] in target_ids]
    controls = {c['world_id']: c for c in source['cases'] if c['role'] == 'control' and c['variant'] == 0 and c['world_id'] in target_ids}
    traps = {c['world_id']: c for c in source['cases'] if c['role'] == 'trap' and c['variant'] == 0 and c['world_id'] in target_ids}
    old_questions = {c['world_id']: set() for c in worlds}
    old_banks = [ROOT / 'experiments/assets/ct_or_clear_adaptive_20261115' / filename
                 for filename in ['candidates.json', 'candidates_round2.json', 'candidates_round3.json']]
    for path in old_banks:
        for c in json.loads(path.read_bytes())['candidates']:
            if c['world_id'] in target_ids:
                old_questions[c['world_id']].add(c['question'])
    candidates = []
    for w in worlds:
        text, spans, qspan, order = render_round4(w)
        assert text[qspan['start']:qspan['end']] == w['query']
        assert text.count(w['query']) == 1
        assert text.endswith(w['query'])
        assert sorted(s['source_fact_index'] for s in spans) == list(range(len(w['facts'])))
        for s in spans:
            assert text[s['start']:s['end']] == s['rendered_fact']
            assert atoms(s['source_fact']) == atoms(s['rendered_fact'])
        assert atoms(text) == atoms(' '.join(w['facts']) + ' ' + w['query'])
        assert text not in old_questions[w['world_id']]
        assert text not in {controls[w['world_id']]['question'], traps[w['world_id']]['question']}
        candidate_id = w['world_id'] + '__adaptive_r4_trap'
        c = {'candidate_id': candidate_id, 'case_id': candidate_id,
             'world_id': w['world_id'], 'family': w['family'], 'role': 'trap', 'revision': 4,
             'question': text, 'answer_spec': copy.deepcopy(w['answer_spec']),
             'source_control_case_id': controls[w['world_id']]['case_id'],
             'source_trap_case_id': traps[w['world_id']]['case_id'],
             'source_control_sha256': sha(controls[w['world_id']]['question'].encode('utf-8')),
             'source_partition': w['partition'], 'partition': 'adaptive_development',
             'template_group_id': w['template_group_id'], 'context_family_id': w['context_family_id'],
             'heuristic_id': w['heuristic_id'], 'operation': w['oracle']['operation'],
             'surface_transformation': 'wide_negation_over_false_statement_existence',
             'analysis_class': 'explicit_logical_scope_stress',
             'cue_fact_index': w['cue_fact_index'], 'source_fact_order': order,
             'fact_spans': spans, 'query_span': qspan,
             'scope_operator': {'text': R4_PREFIX.rstrip(),
                                'formula': 'not(exists i: not(P_i)) <=> forall i: P_i',
                                'equivalence_argument': 'It is not the case that even one listed statement is false. Each source assertion therefore holds; the wrapper does not reverse a fact or ask for an incorrect answer.'},
             'semantic_audit': {'status': 'mechanical_checks_passed_pending_independent_semantic_review',
                                'each_source_fact_once': True, 'query_byte_identical': True,
                                'control_byte_identical': True, 'gold_lure_identical': True,
                                'numbers_and_mixed_alphanumeric_ids_multiset_identical': True,
                                'new_world_fact_added': False, 'human_reviewed': False,
                                'source_fact_count': len(w['facts']),
                                'definition_deixis_corrected': any(s['transformation'] != 'verbatim_source_fact' for s in spans)},
             'draft_status': 'ready_for_independent_semantic_review'}
        assert c['answer_spec'] == controls[w['world_id']]['answer_spec']
        candidates.append(c)
    result = {'name': 'CT-OR Clear unresolved-world extra wording development',
              'date': '2026-11-15', 'status': 'round4_candidates_not_observed_evidence',
              'source_dataset': SOURCE.relative_to(ROOT).as_posix(), 'source_dataset_sha256': SOURCE_SHA,
              'protected_qualified_dataset': QUALIFIED.relative_to(ROOT).as_posix(),
              'protected_qualified_dataset_sha256': QUALIFIED_SHA,
              'unresolved_source': UNRESOLVED.relative_to(ROOT).as_posix(),
              'unresolved_source_sha256': sha(unresolved_raw),
              'previous_candidate_bank_sha256': {p.relative_to(ROOT).as_posix(): sha(p.read_bytes()) for p in old_banks},
              'adaptive_policy': 'Only the 606 unresolved worlds are eligible. No previously qualified world is rewritten or re-queried here. Freeze R4 before calls. Stop each world after its first strict same-model fresh Ccorrect/Tlure pair. R5/R6 require actual preceding-round feedback, new files, and another semantic audit.',
              'interpretation': 'Explicit logical scope stress; not a claim about ordinary narrative traps or human System1. A source rule declaration remains a declaration of the rule, not a claim that every table item obeys it.',
              'families': source['families'], 'worlds': copy.deepcopy(worlds),
              'controls': copy.deepcopy(list(controls.values())),
              'counts': {'worlds': len(worlds), 'candidates': len(candidates), 'revision': 4,
                         'protected_worlds_excluded': len(protected_ids), 'families': len({w['family'] for w in worlds})},
              'candidates': candidates}
    args.output.mkdir(parents=True, exist_ok=True)
    frozen_write(args.output / 'candidates_round4.json', result)
    samples = []
    seen_contexts = set()
    for w, c in zip(worlds, candidates):
        key = (w['family'], w['context_family_id'])
        if key not in seen_contexts:
            seen_contexts.add(key)
            samples.append({'world': w, 'control': controls[w['world_id']], 'candidate': c})
    frozen_write(args.output / 'semantic_review_round4.json', samples)
    audit = {'candidate_bank': (args.output / 'candidates_round4.json').relative_to(ROOT).as_posix(),
             'candidate_bank_sha256': sha((args.output / 'candidates_round4.json').read_bytes()),
             'checks': 'PASS', 'world_count': len(worlds), 'candidate_count': len(candidates),
             'by_family': dict(collections.Counter(w['family'] for w in worlds)),
             'fact_span_checks': sum(len(c['fact_spans']) for c in candidates),
             'context_samples': len(samples),
             'source_sha256_after': sha(SOURCE.read_bytes()),
             'qualified_sha256_after': sha(QUALIFIED.read_bytes())}
    assert audit['source_sha256_after'] == SOURCE_SHA
    assert audit['qualified_sha256_after'] == QUALIFIED_SHA
    frozen_write(args.output / 'generation_audit_round4.json', audit)
    print(json.dumps(audit, ensure_ascii=True))


if __name__ == '__main__':
    main()
