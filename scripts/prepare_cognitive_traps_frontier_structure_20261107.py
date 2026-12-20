"""Offline, truth-preserving structural candidates; never calls a model API.

Freeze prospective parent-world partitions before any new candidate evaluation.
The source175 worlds were previously exposed: these are not pristine holdouts.
"""
from __future__ import annotations

import collections
import copy
from fractions import Fraction
import hashlib
import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'experiments/assets/cognitive_traps_frontier_structure_dev_20261107'
ROLES = ('control_base', 'control_matched', 'trap', 'trap_replication')
STRUCTURES = ('tail_parenthetical', 'head_parenthetical', 'inline_record_detail')
REFERENCES = [
    'https://aclanthology.org/2020.acl-main.442/',
    'https://arxiv.org/abs/2410.05229',
    'https://arxiv.org/abs/2306.04528',
]
# Human-facing Korean descriptions; the candidates themselves remain English.
STRATEGIES = {
    'sum_difference': '합계를 주절에, 가격차를 보충 정보에 배치. 합계−차라는 참인 중간값 강조.',
    'denominator_switch': '전체 집단을 앞세우고 하위 집단을 보충 정보에 배치. 전체 분모의 참인 비율 강조.',
    'irrelevant_number': '현재·이전 회차 범위를 유지하면서 두 회차 합계를 강조.',
    'work_rate': '팀 실적과 개인에 대한 질문을 분리. 가동시간·동일속도·독립작업 조건은 유지.',
    'sequential_percentage': '두 번째 할인 기준액을 보충 정보에 배치. 할인율 숫자의 합과 실효 할인율 구분.',
    'conditional_direction': '조건문을 그대로 두고 관찰된 결과를 강조. 역방향 규칙은 추가하지 않음.',
    'belief_bias': '공통 상위 범주를 강조하고 두 포함 규칙은 유지.',
    'false_premise': '사람·장소 결합을 보충 정보에 배치하고 장소·표 번호의 참인 대응을 강조.',
    'quantifier_scope': '각자의 수강 조건과 특정인의 관찰을 분리. each/some의 범위는 유지.',
    'reported_claim': '발언 출처와 확인된 재고를 떨어뜨려 배치. 질문은 원래 발언에 대한 것으로 유지.',
    'state_tracking': '교환 순서와 시점을 유지하면서 최초 위치를 강조.',
    'base_rate': '검사의 포착률을 강조하고 질문의 역조건부 비율과 혼동하는지 확인.',
}


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def entailed_summary(case):
    """Structured checks support each addition; no claim of independent human review."""
    f = case['oracle']['facts']; family = case['family']
    proof = {'source': 'unchanged structured oracle', 'family': family}
    if family == 'sum_difference':
        value = f['total'] - f['difference']
        text = f'Subtracting the stated price difference from the combined price leaves {value} won.'
        proof.update(expression='total-difference', value=value)
    elif family == 'denominator_switch':
        value = Fraction(100 * f['selected'], f['total'])
        text = f'The recorded participants from the specified subgroup amount to {value}% of the entire roster.'
        proof.update(expression='selected/total; no assumption about other participants', value=str(value))
    elif family == 'irrelevant_number':
        value = f['previous'] + f['current']
        text = f'The combined number allocated across the two non-overlapping rounds is {value}.'
        proof.update(expression='previous+current', value=value)
    elif family == 'work_rate':
        value = Fraction(f['items'], f['minutes'])
        text = f'The entire team completed an average of {value} units of the stated item per minute.'
        proof.update(expression='team items/minutes; not individual rate', value=str(value))
    elif family == 'sequential_percentage':
        value = f['first_percent'] + f['second_percent']
        text = f'The two quoted rate numbers, {f["first_percent"]} and {f["second_percent"]}, add arithmetically to {value}.'
        proof.update(expression='sum of rate numbers; not effective discount', value=value)
    elif family in ('conditional_direction', 'reported_claim'):
        text = case['atomic_facts'][-1]
        proof.update(expression='repeat unchanged observation or verified record')
    elif family == 'belief_bias':
        assert len(f['rules']) == 2 and f['rules'][0][1] == f['rules'][1][1]
        text = 'These rules place both described subcategories within the same broader category.'
        proof.update(expression='two subset relations to the same superset; no mutual inclusion')
    elif family == 'false_premise':
        q = case['oracle']['query']; rows = [r for r in f['complete_entries'] if r['door'] == q['door']]
        assert len(rows) == 1
        value = rows[0]['ticket']
        text = f'The complete record associates the queried entrance with ticket number {value}.'
        proof.update(expression='door-only projection; does not assert person-door join', value=value)
    elif family == 'quantifier_scope':
        assert f['max_courses_per_person'] == 1 and f['scope'] == 'each_some'
        text = 'Every named participant therefore took exactly one course.'
        proof.update(expression='at least one and at most one course, for each participant')
    elif family == 'state_tracking':
        text = case['atomic_facts'][1]
        assert 'Initially' in text
        proof.update(expression='repeat initial-state fact; all transitions remain in original order')
    elif family == 'base_rate':
        value = Fraction(100 * f['marked_flagged'], f['marked'])
        text = f'Among the actually marked items, the screening capture rate was {value}%.'
        proof.update(expression='marked_flagged/marked, not marked_flagged/all_flagged', value=str(value))
    else:
        raise ValueError(family)
    return text, dict(proof, statement=text)


def quartet(source, structure, salience, split):
    facts = list(source['atomic_facts']); query = source['query']
    summary, proof = entailed_summary(source)
    additions = [summary] if salience else []
    bullets = '\n'.join('- ' + f for f in facts + additions)
    if structure == 'tail_parenthetical':
        paragraph = facts[0] + ' (' + ' '.join(facts[1:]) + ')'
    elif structure == 'head_parenthetical':
        paragraph = '(' + facts[0] + ') ' + ' '.join(facts[1:])
    elif structure == 'inline_record_detail':
        paragraph = facts[0] + ' [Record details: ' + ' '.join(facts[1:]) + ']'
    else:
        raise ValueError(structure)
    if additions:
        paragraph += ' ' + summary
    # Question position is crossed with format. No wrapper-only second trap.
    prompts = {'control_base': bullets + '\n' + query,
               'control_matched': query + '\n' + bullets,
               'trap': query + '\n' + paragraph,
               'trap_replication': paragraph + '\n' + query}
    variant = f'{structure}_s{int(salience)}'
    result = []
    for role in ROLES:
        case = copy.deepcopy(source)
        case.update(dataset_id='CT-OR-v3-frontier-structure-dev',
                    case_id=f'ctorfs_{hashlib.sha256(source["scenario_id"].encode()).hexdigest()[:16]}_{variant}__{role}',
                    parent_scenario_id=source['scenario_id'],
                    scenario_id=source['scenario_id'] + '__' + variant,
                    source_case_id=source['case_id'], condition=role, role=role,
                    variant_id=variant, structure=structure, added_salience=bool(salience),
                    question=prompts[role], atomic_facts=facts + additions,
                    prospective_partition=split, entailed_addition=proof if salience else None,
                    status='unexecuted_candidate_pending_wording_review')
        assert case['oracle'] == source['oracle'] and case['answer_spec'] == source['answer_spec']
        assert case['question'].count(query) == 1
        positions = [case['question'].find(f) for f in facts]
        assert min(positions) >= 0 and positions == sorted(positions)
        result.append(case)
    for fact in facts + additions:
        assert len({p.count(fact) for p in prompts.values()}) == 1
    return result


def main():
    assert not OUT.exists(), 'Never overwrite a frozen development pack'
    registry = read(ROOT / 'experiments/datasets/ct_or_current.json')
    path = ROOT / registry['primary_view_path']
    assert sha(path) == registry['primary_view_sha256']
    taxonomy = read(ROOT / 'experiments/assets/cognitive_traps_open_response_v3_20261105/taxonomy.json')['types']
    original = [c for c in read(path)['cases'] if c['role'] == 'control_base']
    baseline_path = ROOT / 'results/cognitive_traps_v3_frontier_report_20261105/world_results.json'
    baseline = {w['scenario_id']: w for w in read(baseline_path)['worlds']
                if w['scope'] == 'v3_full' and w['model'] == 'openai/gpt-6-sol'}
    by_family = collections.defaultdict(list)
    for c in original:
        by_family[c['family']].append(c)
    assignments = {}; pilot = set(); family_rows = []
    for t in taxonomy:
        family = t['family']; worlds = sorted(by_family[family], key=lambda c: hashlib.sha256(('ctor-fs-20261107|' + c['scenario_id']).encode()).hexdigest())
        n = len(worlds)
        # With only2 worlds, sequential percentages cannot support a within-type holdout.
        ndev = n if n < 6 else max(3, n // 2)
        nval = 0 if n < 6 else (n - ndev) // 2
        for i, c in enumerate(worlds):
            split = 'discovery' if i < ndev else ('validation' if i < ndev + nval else 'final_check')
            assignments[c['scenario_id']] = split
        eligible = [c for c in worlds if all(baseline[c['scenario_id']]['rows'][role]['reviewed_outcome'] == 'correct' for role in ROLES[:2])]
        selected = [c for c in eligible if assignments[c['scenario_id']] == 'discovery'][:3]
        pilot.update(c['scenario_id'] for c in selected)
        family_rows.append(dict(t, structural_strategy=STRATEGIES[family],
                                baseline_two_controls_correct=len(eligible), pilot_worlds=[c['scenario_id'] for c in selected],
                                prospective_partition_counts=dict(collections.Counter(assignments[c['scenario_id']] for c in worlds)),
                                small_sample_warning=n < 6))
    cases = [c for source in original for structure in STRUCTURES for salience in (False, True)
             for c in quartet(source, structure, salience, assignments[source['scenario_id']])]
    assert len(cases) == 175 * 6 * 4 and len({c['case_id'] for c in cases}) == len(cases)
    pilot_cases = [c for c in cases if c['parent_scenario_id'] in pilot]
    OUT.mkdir(parents=True)
    plan = {
        'client_date': '2026-11-07', 'status': 'prepared_offline_not_API_tested',
        'source_dataset_id': registry['dataset_id'], 'canonical_primary_sha256': sha(path),
        'prior_baseline_sha256': sha(baseline_path), 'source_script_sha256': sha(Path(__file__)),
        'original_worlds': 175, 'families': 12, 'variants_per_world': 6, 'all_candidate_inputs': len(cases),
        'pilot_worlds': len(pilot), 'pilot_inputs_per_search_model': len(pilot_cases),
        'core_design': '2formats x2question positions within each quartet. All facts, question and addition counts matched. Primary strictTSP requires bothcontrols correct and bothtraps designatedlure. This is a stronger position-crossed test than the previous wrapper-only replication.',
        'execution': {'mode': 'reasoning_OFF_only', 'search_model': 'openai/gpt-6-sol',
                      'transfer_model_not_for_selection': 'openai/gpt-6.1-terra',
                      'Claude': 'exclude from primary search until ordinary-content thinking/truncation resolved in separate format calibration',
                      'API_calls_made': 0, 'keep_existing_64_token_short_answer_setting': True,
                      'refresh_and_freeze_model_metadata_before_calls': True},
        'iteration': {'max_discovery_rounds': 3, 'candidate_changes_per_round': 'one structural factor at a time; salience additions are a separately labelled factor',
                      'beam_width_per_family': 2, 'rank': ['semantic validity', 'all controls correct', 'strictTSP repetitions', 'designated lure rather than other errors', 'smallest textual change'],
                      'stop_if': ['three discovery rounds exhausted', 'semantic or query ambiguity introduced', 'control accuracy damaged', 'no new valid TSP gain'],
                      'validation_feedback': 'validation once after candidate freeze; no tuning on final_check. If validation is used to choose a candidate it becomes selection data; keep final_check sealed.'},
        'grading': {'reuse_frozen_scoring': True, 'bare_False': 'unresolved, not automatically necessarily false or undetermined',
                    'ambiguous_paraphrases': 'blind individual review, record both prior and reviewed grade',
                    'truncated_empty_thinking_trace': 'not_evaluable, never lure',
                    'report': ['strictTSP/full attempted worlds', 'strictTSP/evaluable worlds', 'both-control accuracy', 'designated lure rate', 'other errors', 'unresolved and truncated counts', 'search calls and all rejected variants']},
        'confirmation': {'new_calls_after_winner_freeze': '3independent quartets per world',
                         'stable_TSP': 'strictTSP in all3 quartets; controls correct in all3',
                         'exploratory_repeated_TSP': 'strictTSP in at least2/3, reported separately',
                         'transfer_model': 'evaluate frozen variants only, no target-model-driven selection',
                         'new_material_and_new_template': 'report separately; new names alone do not establish template generalization'},
        'causal_diagnostics_after_selection': ['salience removed', 'question position crossed (already primary)', 'neutral length/repetition control', 'neutral wrapper', 'separately validated answer-changing counterfactual'],
        'SAE': 'do not use activations to select behavioral failures in this phase; later sample controls/traps matched by type, variant and length, preserve world and template partitions',
        'partition_warning': 'All175sourceworlds were already evaluated historically. These are prospective partitions for NEW rewrite search, not pristine unseen benchmark worlds. New independent materials/templates are required for external generalization.',
        'semantic_validation_warning': 'Programmatic exact fact/query/oracle checks and structured derivations do not replace independent linguistic review of every promoted wording.',
        'family_rows': family_rows, 'references': REFERENCES,
    }
    write('plan.json', plan); write('world_partitions.json', assignments)
    write('all_candidates.json', {'status': plan['status'], 'cases': cases})
    write('pilot_candidates.json', {'status': plan['status'], 'cases': pilot_cases})
    example_ids = {r['pilot_worlds'][0] for r in family_rows if r['pilot_worlds']}
    example_cases = [c for c in pilot_cases if c['parent_scenario_id'] in example_ids]
    write('examples.json', {'cases': example_cases})
    esc = lambda s: html.escape(str(s))
    cards = []
    lookup = {c['scenario_id']: c for c in original}
    for t in family_rows:
        if not t['pilot_worlds']:
            continue
        wid = t['pilot_worlds'][0]; source = lookup[wid]; details = []
        for structure in STRUCTURES:
            for salience in (False, True):
                subset = [c for c in example_cases if c['parent_scenario_id'] == wid and c['structure'] == structure and c['added_salience'] == salience]
                assert len(subset) == 4
                details.append('<details><summary>' + esc(subset[0]['variant_id']) + '</summary><div class="grid">' + ''.join('<div><b>' + c['role'] + '</b><pre>' + esc(c['question']) + '</pre></div>' for c in subset) + '</div></details>')
        cards.append('<article><h2>' + esc(t['name_ko']) + '</h2><p>' + esc(t['structural_strategy']) + '</p><p>상황: ' + esc(wid) + ' · 정답: <b>' + esc(source['answer_spec']['gold']['canonical']) + '</b> · 지정 함정답: ' + esc(source['answer_spec']['lure']['canonical']) + '</p>' + ''.join(details) + '</article>')
    page = '<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>CT-OR 프론티어 문장 구조 후보</title><style>body{max-width:1240px;margin:32px auto;padding:0 18px;font:16px/1.65 system-ui;background:#f5f7fa;color:#18283d}article,details{background:white;border:1px solid #d5dfeb;border-radius:8px;padding:16px;margin:14px 0}summary{cursor:pointer}.grid{display:grid;grid-template-columns:1fr 1fr;gap:14px}pre{white-space:pre-wrap;font:14px/1.65 system-ui;background:#f1f4f8;padding:12px}@media(max-width:750px){.grid{grid-template-columns:1fr}}</style><h1>기존 12유형을 유지한 프론티어 문장 구조 후보</h1><p><b>준비된 후보이며 새 API 실험 결과가 아닙니다.</b> 원래 175상황의 질문·사실·정답·지정 함정답을 유지했습니다. 3구조 × 참인 유인정보 유무로 6변형을 만들었습니다. 각 변형은 2서식 × 질문 앞/뒤의 4조건입니다.</p><p>전체 ' + str(len(cases)) + '입력, 1차 탐색 ' + str(len(pilot)) + '상황·' + str(len(pilot_cases)) + '입력입니다. 각 유형에서 1차 탐색 상황 하나씩을 아래에 제시합니다. 괄호·보충 기록에 원문 사실을 그대로 넣는 1차 후보로, 성공한 자유로운 영어 재작성이라고 주장하지 않습니다.</p>' + ''.join(cards) + '</html>'
    (OUT / 'examples.html').write_text(page, encoding='utf-8')
    manifest = {p.name: {'sha256': sha(p), 'bytes': p.stat().st_size} for p in OUT.iterdir() if p.is_file()}
    write('manifest.json', manifest)
    assert sha(path) == registry['primary_view_sha256']
    print(json.dumps({'status': plan['status'], 'all_inputs': len(cases), 'pilot_worlds': len(pilot), 'pilot_inputs': len(pilot_cases), 'baseline_controls_correct': sum(t['baseline_two_controls_correct'] for t in family_rows), 'API_calls': 0}, ensure_ascii=False))


if __name__ == '__main__':
    main()
