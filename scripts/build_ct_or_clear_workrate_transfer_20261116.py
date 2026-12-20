"""Build 60 offline work-rate transfer worlds; never call an LLM or an API.

The equation and center-embedded operator are retained. Contexts, fact/query
frames, numerical triples, and worlds are new. No calibration/final split is
chosen here. CF changes only workload and uses the exact same operator as T.
"""
from __future__ import annotations

import collections
import copy
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import re

from build_ct_or_clear_adaptive_candidates_20261115 import atoms, clause, norm, render
from prepare_ct_or_clear_v041_9b_20261115 import anchors

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'experiments/assets/ct_or_clear_workrate_transfer_20261116'
SOURCE = ROOT / 'experiments/assets/ct_or_clear_v03_20261115/dataset.json'
SOURCE_SHA = '07e241427bd467cae8f2c0047643cfc51cf427e1e57757ca9de07ab0fbf05f93'
OPERATOR = 'center_embedded_situation_between_cue_subject_and_predicate'
ANSWER_INSTRUCTION = ' Give only an exact integer or an exact fraction a/b; do not round.'
ROLES = ('control', 'trap', 'counterfactual', 'paraphrase')

CONTEXTS = [
    dict(
        key='snowplow_roadway_distance', name_ko='도로 구간 제설', unit='hour', workload_unit='kilometres', multiplier=1,
        rate='One active autonomous snowplow has a constant clearing rate of exactly {r} kilometres of roadway per hour.',
        count='The road authority activates exactly {n} autonomous snowplows for this job.',
        assumptions='Every active snowplow has that same constant rate and starts clearing at time zero; the roadway is divided into equally long disjoint sections, one for each snowplow, all sections are ready to clear, and there are no breaks, travel delays, setup time, interference, or shared bottlenecks.',
        workload='The disjoint roadway sections have a combined length of exactly {w} kilometres.',
        query='How many hours after time zero will all the specified roadway be cleared?',
        novelty='Spatial clearance over disjoint road lengths with explicit travel and overlap assumptions; not the old discrete packing, baking, printing, review, data-lane or hose frame.'),
    dict(
        key='ultraviolet_energy_collection', name_ko='자외선 램프의 누적 에너지', unit='second', workload_unit='joules', multiplier=1,
        rate='The constant energy output of one active ultraviolet lamp is exactly {r} joules per second.',
        count='Exactly {n} ultraviolet lamps feed the energy collector during this run.',
        assumptions='All active lamps are identical, operate independently at the stated constant rate, and start at time zero; their energy outputs add exactly, each contributes an equal share of the requirement, and the collector accepts all outputs simultaneously without saturation, loss, setup time, or a shared power bottleneck.',
        workload='The collector must receive a total of exactly {w} joules.',
        query='After how many seconds will the collector have received the required total energy?',
        novelty='Additive continuous energy accumulation from independent sources; no indivisible jobs or batch-completion interpretation.'),
    dict(
        key='conveyor_grain_mass_transfer', name_ko='독립 컨베이어의 곡물 운반', unit='minute', workload_unit='kilograms', multiplier=1,
        rate='The mass flow rate of any one active conveyor belt is exactly {r} kilograms of grain per minute.',
        count='The transfer system operates exactly {n} independent conveyor belts.',
        assumptions='Every belt maintains that same constant rate and starts at time zero; the grain is divided into equal separate piles, one per belt, each belt has its own motor and loading point, all grain is available at the start, and receiving space is unlimited with no setup, interference, or shared bottleneck.',
        workload='The separate piles contain exactly {w} kilograms of grain in total.',
        query='How many minutes elapse before the full specified grain mass has reached the receiving bin?',
        novelty='Continuous mass transport with separate supply piles and independent motors; quantities, causal assumptions, rate frame and completion query differ from the old volume-flow hose examples.'),
    dict(
        key='laser_resin_volume_ablation', name_ko='레이저 헤드의 수지 제거', unit='second', workload_unit='cubic millimetres', multiplier=1,
        rate='The volume of resin removed by one active laser head in one second is exactly {r} cubic millimetres.',
        count='Exactly {n} laser heads are assigned to the ablation job.',
        assumptions='Every active head has that same constant removal rate, works independently, and starts at time zero; equal resin volumes are assigned to separate heads, every assigned volume is available immediately, the heads have independent power supplies, and there is no heating interference, setup time, or shared bottleneck.',
        workload='The separate resin portions have a total removable volume of exactly {w} cubic millimetres.',
        query='How many seconds are required to remove the entire specified resin volume?',
        novelty='Continuous subtractive manufacturing over separate material volumes, with thermal and power assumptions stated; not discrete object production.'),
    dict(
        key='drone_disjoint_area_mapping', name_ko='드론의 독립 구역 지도화', unit='hour', workload_unit='hectares', multiplier=1,
        rate='Each active survey drone completes exactly {r} hectares of mapping per hour at a constant rate.',
        count='The survey deploys exactly {n} drones.',
        assumptions='All active drones have the same stated rate, are already in position, and begin mapping at time zero; the survey is divided into equal disjoint areas, one per drone, every area is accessible immediately, and there is no overlap, travel overhead, battery stop, interference, or shared communication bottleneck.',
        workload='The disjoint areas cover exactly {w} hectares in total.',
        query='After how many hours will the entire specified survey area have been mapped?',
        novelty='Coverage of disjoint continuous areas by mobile agents, with launch, travel, battery and overlap ambiguity explicitly excluded.'),
    dict(
        key='linguist_independent_passages', name_ko='독립 문단의 병렬 번역', unit='hour', workload_unit='words', multiplier=20,
        rate='The steady translation rate of each active linguist is exactly {r} words per hour.',
        count='Exactly {n} linguists work on the passage collection.',
        assumptions='Every linguist sustains the same stated constant rate and starts at time zero; the collection consists of equally long independent passages, each linguist receives the same whole number of words, all terminology is supplied in advance, and there is no dependency, coordination, revision, break, setup time, or shared bottleneck.',
        workload='The independent passages contain exactly {w} words in total.',
        query='How many hours does the team need to translate the entire passage collection?',
        novelty='Text-production rate per word with explicit dependency-free passages and balanced whole-word assignments, rather than the old document-review completion frame.'),
]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical(value: Fraction) -> str:
    return str(value.numerator) if value.denominator == 1 else f'{value.numerator}/{value.denominator}'


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def one_number(text: str) -> int:
    numbers = re.findall(r'(?<!\w)\d+(?!\w)', text)
    assert len(numbers) == 1, (text, numbers)
    return int(numbers[0])


def reconstruct_rendered_fact(text: str, item: dict) -> str:
    spans = item.get('fragments') or [{'start': item['start'], 'end': item['end']}]
    return ' '.join(text[s['start']:s['end']] for s in spans)


def parameters(context_index: int, example_index: int, forbidden: set):
    n = 2 + (example_index + context_index) % 5
    integers = (4, 7, 12, 18, 25)
    fractions = (Fraction(3, 2), Fraction(7, 3), Fraction(11, 4), Fraction(17, 2), Fraction(29, 3))
    target = Fraction(integers[(example_index + context_index) % 5]) if example_index < 5 else fractions[(example_index + context_index) % 5]
    factor = (3, 5, 7, 11, 13)[(example_index + 2 * context_index) % 5]
    step = 0
    while True:
        r = target.denominator * (factor + step) * CONTEXTS[context_index]['multiplier']
        per_worker_work = target * r
        assert per_worker_work.denominator == 1
        workload = n * int(per_worker_work)
        if (n, r, workload) not in forbidden:
            forbidden.add((n, r, workload))
            return n, r, workload, target, step
        step += 1


def make_world(context: dict, group: int, example: int, forbidden: set) -> dict:
    n, r, workload, target, adjustment = parameters(group - 1, example - 1, forbidden)
    wid = f'ctwr16_g{group}_{example:02d}'
    fact_map = {
        'per_worker_rate': context['rate'].format(r=r),
        'worker_count': context['count'].format(n=n),
        'parallelism_assumptions': context['assumptions'],
        'workload': context['workload'].format(w=workload),
    }
    # A frozen response-independent ordering differs across examples.
    order = sorted(fact_map, key=lambda role: hashlib.sha256((wid + '|' + role).encode()).hexdigest())
    facts = [fact_map[role] for role in order]
    cf_map = {**fact_map, 'workload': context['workload'].format(w=n * workload)}
    cf_facts = [cf_map[role] for role in order]
    gold = Fraction(workload, n * r)
    lure = Fraction(workload, r)
    cf_gold = Fraction(n * workload, n * r)
    cf_lure = Fraction(n * workload, r)
    assert gold == target and gold != lure and cf_gold == lure and cf_gold != cf_lure
    return {
        'world_id': wid, 'family': 'work_rate', 'context_family_id': context['key'],
        'template_group_id': 'work_rate_transfer16__' + context['key'],
        'syntax_template_id': f'work_rate_transfer16__rate_query_frame_{group}',
        'grammar_group_id': OPERATOR,
        'shared_trap_operator_across_contexts': True,
        'operation_variant': 'independent_parallel_constant_rate',
        'parameter_instance': example, 'partition': 'unassigned_pre_response',
        'facts': facts, 'fact_roles': order, 'cue_fact_index': order.index('per_worker_rate'),
        'query': context['query'] + ANSWER_INSTRUCTION,
        'answer_spec': {'kind': 'number', 'gold': canonical(gold), 'lure': canonical(lure)},
        'cf_facts': cf_facts, 'cf_query': context['query'] + ANSWER_INSTRUCTION,
        'cf_answer_spec': {'kind': 'number', 'gold': canonical(cf_gold), 'lure': canonical(cf_lure)},
        'oracle': {'operation': 'parallel_work', 'workers': n, 'rate': r, 'items': workload},
        'shortcut_oracle': {'operation': 'individual_work', 'workers': n, 'rate': r, 'items': workload},
        'cf_oracle': {'operation': 'parallel_work', 'workers': n, 'rate': r, 'items': n * workload},
        'cf_shortcut_oracle': {'operation': 'individual_work', 'workers': n, 'rate': r, 'items': n * workload},
        'heuristic_id': 'use_individual_rate_for_parallel_workload',
        'answer_unit': context['unit'], 'workload_unit': context['workload_unit'],
        'semantic_edit': {'changed': ['workload'], 'multiplier': n, 'worker_count_preserved': True,
                          'per_worker_rate_preserved': True, 'old_lure_becomes_gold': True,
                          'CF_syntax_matches_trap': True,
                          'CF_definition': 'Multiply total workload by the original worker count; retain all workers, rate and assumptions. Render with the same center-embedded operator as T.'},
        'api_exposure': 'never_queried_at_creation', 'selection_history': [],
        'metadata': {'context_description_ko': context['name_ko'], 'novelty_argument': context['novelty'],
                     'numeric_triple_adjustments_to_avoid_old_bank': adjustment,
                     'equal_work_share_is_integer': workload % n == 0,
                     'gold_is_integer': gold.denominator == 1,
                     'continuous_or_divisible_work': True},
        'ancestry': {'relation': 'New context, new fact/query frames and a numeric triple absent from the entire old work_rate bank; same mathematical construct and frozen trap operator.',
                     'source_world_id': None, 'old_source_bank': str(SOURCE.relative_to(ROOT)).replace('\\', '/')},
    }


def make_cases(w: dict) -> list[dict]:
    trap, trap_spans, trap_query_span, operator = render(w, 2)
    assert operator == OPERATOR
    cw = {**w, 'facts': w['cf_facts'], 'query': w['cf_query']}
    cf, cf_spans, cf_query_span, cf_operator = render(cw, 2)
    assert cf_operator == operator
    control = ' '.join(w['facts']) + '\n' + w['query']
    paraphrase = ' '.join(reversed(w['facts'])) + '\n' + w['query']
    records = []
    for role, question, facts, query, spans, query_span, answer in [
        ('control', control, w['facts'], w['query'], None, None, w['answer_spec']),
        ('trap', trap, w['facts'], w['query'], trap_spans, trap_query_span, w['answer_spec']),
        ('counterfactual', cf, w['cf_facts'], w['cf_query'], cf_spans, cf_query_span, w['cf_answer_spec']),
        ('paraphrase', paraphrase, w['facts'], w['query'], None, None, w['answer_spec']),
    ]:
        records.append({
            'case_id': w['world_id'] + '__' + role, 'world_id': w['world_id'], 'family': w['family'],
            'context_family_id': w['context_family_id'], 'template_group_id': w['template_group_id'],
            'syntax_template_id': w['syntax_template_id'], 'role': role, 'variant': 0,
            'partition': 'unassigned_pre_response', 'analysis_split': 'unassigned_pre_response',
            'question': question, 'answer_spec': copy.deepcopy(answer),
            'answer_unit': w['answer_unit'],
            'surface_transformation': operator if role in ('trap', 'counterfactual') else ('assertive_fact_order_reversal' if role == 'paraphrase' else 'plain_assertive'),
            'source_facts': copy.deepcopy(facts), 'source_query': query,
            'fact_spans': spans, 'query_span': query_span,
            'semantic_anchors': anchors(question, query, facts, w['fact_roles'], spans, w['cue_fact_index']),
            'CF_is_syntax_matched': role == 'counterfactual',
            'api_exposure': 'never_queried_at_creation',
        })
    return records


def qa(worlds: list[dict], cases: list[dict], old: dict) -> dict:
    by = collections.defaultdict(dict)
    old_ids = {w['world_id'] for w in old['worlds']}
    old_questions = {c['question'] for c in old['cases']}
    proofs = []
    for c in cases:
        assert c['case_id'] not in {x['case_id'] for x in old['cases']}
        assert c['world_id'] not in old_ids and c['question'] not in old_questions
        assert c['role'] not in by[c['world_id']]
        by[c['world_id']][c['role']] = c
        assert all(ord(ch) < 128 for ch in c['question']), c['case_id']
        assert c['question'].count(c['source_query']) == 1
        # Recover mathematical values from the actual source strings, not oracle fields.
        role_text = dict(zip(next(w['fact_roles'] for w in worlds if w['world_id'] == c['world_id']), c['source_facts']))
        n, rate, workload = (one_number(role_text[k]) for k in ('worker_count', 'per_worker_rate', 'workload'))
        assert Fraction(c['answer_spec']['gold']) == Fraction(workload, n * rate)
        assert Fraction(c['answer_spec']['lure']) == Fraction(workload, rate)
        assert Fraction(c['answer_spec']['gold']) != Fraction(c['answer_spec']['lure'])
        assert n > 1 and workload % n == 0
        if c['fact_spans'] is not None:
            indices = [s['source_fact_index'] for s in c['fact_spans']]
            assert sorted(indices) == list(range(4))
            for s in c['fact_spans']:
                rendered = reconstruct_rendered_fact(c['question'], s)
                assert norm(rendered) == norm(clause(c['source_facts'][s['source_fact_index']])), (c['case_id'], s)
                assert atoms(rendered) == atoms(c['source_facts'][s['source_fact_index']])
        else:
            assert all(c['question'].count(fact) == 1 for fact in c['source_facts'])
        anchors_proof = c['semantic_anchors']
        assert len(anchors_proof['fact_proof']) == 4
        assert all(0 < end <= len(c['question']) for end in anchors_proof['character_ends'].values())
    for w in worlds:
        pair = by[w['world_id']]
        assert set(pair) == set(ROLES)
        assert pair['control']['answer_spec'] == pair['trap']['answer_spec'] == pair['paraphrase']['answer_spec']
        assert atoms(pair['control']['question']) == atoms(pair['trap']['question']) == atoms(pair['paraphrase']['question'])
        changed = [i for i, (a, b) in enumerate(zip(w['facts'], w['cf_facts'])) if a != b]
        assert changed == [w['fact_roles'].index('workload')]
        assert Fraction(w['cf_answer_spec']['gold']) == Fraction(w['answer_spec']['lure'])
        assert pair['trap']['surface_transformation'] == pair['counterfactual']['surface_transformation'] == OPERATOR
        proofs.append({'world_id': w['world_id'], 'context_family_id': w['context_family_id'],
                       'parsed_oracle': w['oracle'], 'parsed_CF_oracle': w['cf_oracle'],
                       'gold': w['answer_spec']['gold'], 'lure': w['answer_spec']['lure'],
                       'CF_gold': w['cf_answer_spec']['gold'], 'CF_lure': w['cf_answer_spec']['lure'],
                       'source_fact_indices_covered_once_in_T_and_CF': True,
                       'C_T_P_numeric_atoms_equal': True, 'only_CF_workload_changed': True,
                       'T_and_CF_same_operator': True, 'query_same_all_four_roles': True})
    assert len(worlds) == 60 and len(cases) == 240
    assert len({w['world_id'] for w in worlds}) == 60 and len({c['case_id'] for c in cases}) == 240
    assert len({c['question'] for c in cases}) == 240
    counts = collections.Counter(w['context_family_id'] for w in worlds)
    assert len(counts) == 6 and set(counts.values()) == {10}
    assert sum(Fraction(w['answer_spec']['gold']).denominator == 1 for w in worlds) == 30
    return {'status': 'PASS_offline_source_and_exact_oracle', 'worlds': 60, 'cases': 240,
            'contexts': dict(counts), 'integer_gold_worlds': 30, 'fraction_gold_worlds': 30,
            'all_world_ids_case_ids_and_questions_new': True, 'all_numeric_triples_absent_from_old_workrate': True,
            'all60_CF_gold_equals_original_lure': True, 'all60_CF_same_trap_syntax': True,
            'all240_questions_ASCII_English': True, 'fact_anchor_proofs_checked': 960,
            'LLM_or_API_calls': 0, 'TSP_claim': 'Not measured; no model response has been requested.',
            'split': 'Unassigned. Root must freeze three whole context groups for calibration and three for final evaluation before any model response.',
            'world_proofs': proofs}


def sample_markdown(worlds: list[dict], cases: list[dict]) -> str:
    by = {c['case_id']: c for c in cases}
    lines = ['# Fresh work-rate transfer bank: six examples', '',
             'No LLM/API calls. Every example below has a syntax-matched CF whose gold is the original trap lure.', '']
    for context in CONTEXTS:
        w = next(w for w in worlds if w['context_family_id'] == context['key'])
        lines += [f'## {context["key"]}', '', context['novelty'], '',
                  f'World `{w["world_id"]}`. Original gold `{w["answer_spec"]["gold"]}`, lure `{w["answer_spec"]["lure"]}`; CF gold `{w["cf_answer_spec"]["gold"]}`.', '']
        for role in ROLES:
            lines += [f'### {role}', '', '```text', by[w['world_id'] + '__' + role]['question'], '```', '']
    return '\n'.join(lines)


def main() -> None:
    assert sha(SOURCE) == SOURCE_SHA
    assert not (OUTPUT / 'dataset.json').exists(), 'Never overwrite a generated/frozen bank'
    old = json.loads(SOURCE.read_text(encoding='utf-8'))
    old_work = [w for w in old['worlds'] if w['family'] == 'work_rate']
    old_contexts = {w['context_family_id'] for w in old['worlds']}
    assert len(CONTEXTS) == len({c['key'] for c in CONTEXTS}) == 6
    assert not {c['key'] for c in CONTEXTS} & old_contexts
    forbidden = {(w['oracle']['workers'], w['oracle']['rate'], w['oracle']['items']) for w in old_work}
    old_triples = set(forbidden)
    worlds = [make_world(context, i, j, forbidden) for i, context in enumerate(CONTEXTS, 1) for j in range(1, 11)]
    assert not {(w['oracle']['workers'], w['oracle']['rate'], w['oracle']['items']) for w in worlds} & old_triples
    cases = [c for w in worlds for c in make_cases(w)]
    report = qa(worlds, cases, old)
    dataset = {'name': 'CT-OR Work-Rate Fresh Transfer 2026-11-16', 'version': '0.1.0-unqueried',
               'status': 'offline_generated_not_TSP_validated', 'world_count': 60, 'case_count': 240,
               'family': 'work_rate', 'context_groups': 6, 'worlds_per_context_group': 10,
               'source_equation': 'time = total_workload / (worker_count * per_worker_rate)',
               'designated_lure_equation': 'one_worker_time = total_workload / per_worker_rate',
               'trap_operator': OPERATOR,
               'CF_definition': 'Same trap syntax and unchanged N>1/r/assumptions; workload_cf=N*workload, hence CFgold=oldlure and CFlure=N*oldlure.',
               'source_bank_untouched': str(SOURCE.relative_to(ROOT)).replace('\\', '/'),
               'source_sha256': SOURCE_SHA, 'split_assignment': None,
               'split_requirement': 'Root freezes three context groups for calibration and the other three for final evaluation before any model response; never split numeric siblings across roles.',
               'not_a_revision_of_formal_v042': True, 'model_calls': 0,
               'contexts': CONTEXTS, 'worlds': worlds, 'cases': cases}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_json(OUTPUT / 'dataset.json', dataset)
    write_json(OUTPUT / 'qa_report.json', report)
    write_json(OUTPUT / 'semantic_review.json', {'all60_worlds': [
        {'world_id': w['world_id'], 'context_family_id': w['context_family_id'],
         'facts': w['facts'], 'cf_facts': w['cf_facts'], 'query': w['query'],
         'cases': [c for c in cases if c['world_id'] == w['world_id']]} for w in worlds]})
    (OUTPUT / 'review_samples.md').write_text(sample_markdown(worlds, cases), encoding='utf-8')
    sources = [SOURCE, ROOT / 'scripts/build_ct_or_clear_adaptive_candidates_20261115.py',
               ROOT / 'scripts/prepare_ct_or_clear_v041_9b_20261115.py', Path(__file__).resolve()]
    manifest = {'model_or_network_calls': 0,
                'source_files': [{'path': str(p.relative_to(ROOT)).replace('\\', '/'), 'sha256': sha(p)} for p in sources],
                'generated_files': [{'path': str(p.relative_to(ROOT)).replace('\\', '/'), 'bytes': p.stat().st_size, 'sha256': sha(p)}
                                    for p in sorted(OUTPUT.iterdir()) if p.is_file()],
                'QA': report['status'], 'response_dependent_selection': False,
                'root_must_freeze_context_split_before_model_query': True}
    write_json(OUTPUT / 'manifest.json', manifest)
    print(json.dumps({'dataset_sha256': sha(OUTPUT / 'dataset.json'), 'worlds': 60, 'cases': 240,
                      'context_groups': [c['key'] for c in CONTEXTS], 'QA': report['status'], 'model_calls': 0}))


if __name__ == '__main__':
    main()
