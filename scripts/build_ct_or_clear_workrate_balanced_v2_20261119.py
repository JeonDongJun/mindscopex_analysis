"""Create the response-independent 1119 work-rate bank; no model/network calls.

All numerical cells cross worker count with answer label in each context.  The
bank is context/wording transfer, not a claim of unseen numerical generalization.
Never overwrite its output, and never modify any earlier frozen bank.
"""
from __future__ import annotations

import collections
import copy
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import re

from build_ct_or_clear_adaptive_candidates_20261115 import atoms, clause, norm
from prepare_ct_or_clear_v041_9b_20261115 import anchors

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'experiments/assets/ct_or_clear_workrate_balanced_v2_20261119'
DOC = ROOT / 'docs/ct_or_clear_workrate_balanced_v2_20261119.md'
SEED = 'ct_or_workrate_balanced1119_v1'
ROLES = ('control', 'trap', 'counterfactual', 'paraphrase')
FACT_ROLES = ('worker_count', 'per_worker_rate', 'workload', 'parallelism_assumptions')
COUNTS, GOLDS, RATES = (2, 3, 4), (12, 14, 22, 24), (1, 2, 3, 4)
OPERATOR = 'center_embedded_situation_between_cue_subject_and_predicate'
FORMAT = ' Give only an exact integer or an exact fraction a/b; do not round.'
SINGULAR_UNITS = {'metres': 'metre', 'grams': 'gram', 'litres': 'litre',
                  'kilograms': 'kilogram', 'centimetres': 'centimetre'}
SOURCES = [
    ROOT / 'experiments/assets/ct_or_clear_v03_20261115/dataset.json',
    ROOT / 'experiments/assets/ct_or_clear_v042_20261115/dataset.json',
    ROOT / 'experiments/assets/ct_or_clear_workrate_transfer_20261116/dataset.json',
]
V1 = ROOT / 'experiments/assets/ct_or_clear_workrate_balanced_20261119/dataset.json'
V1_BUILDER = ROOT / 'scripts/build_ct_or_clear_workrate_balanced_20261119.py'
V1_SHA = '8348422aee37fd72e308253cf517036c240e8844c2731919eab528c74d048ba9'
V1_BUILDER_SHA = '2aff8983d453fc2929df05214ba4077fe8abffe4289bb4e148a21a92af2978eb'

# These are new task/lexical frames, not eight new reasoning mechanisms.  The
# workload in every frame is continuous and can be split into equal shares.
CONTEXTS = [
    dict(key='copper_wire_winding', ko='구리선 감기', workers='winders',
         count='Exactly {n} winders work on the wire.', subject='One winder',
         predicate='coils exactly {r} metres of wire per minute.',
         workload='The total wire length to coil is exactly {j} metres.',
         query='How many minutes does it take to coil all the wire?', unit='minute', work_unit='metres of wire',
         description='Continuous wire is coiled into independent spools; equal wire lengths are assigned.'),
    dict(key='copper_electroplating_cells', ko='독립 전해조의 구리 도금', workers='plating cells',
         count='Exactly {n} plating cells are used.', subject='One plating cell',
         predicate='deposits exactly {r} grams of copper per hour.',
         workload='The required copper deposit totals exactly {j} grams.',
         query='How many hours does it take to deposit all the required copper?', unit='hour', work_unit='grams of copper',
         description='Copper deposition in independent cells is an additive continuous mass target.'),
    dict(key='compressed_air_production', ko='독립 압축기의 압축 공기 생산', workers='compressors',
         count='Exactly {n} compressors produce the air.', subject='One compressor',
         predicate='produces exactly {r} litres of compressed air per minute.',
         workload='The required compressed air totals exactly {j} litres.',
         query='How many minutes does it take to produce all the required air?', unit='minute', work_unit='litres of compressed air',
         description='Each compressor contributes to an additive output-volume target at its stated constant rate.'),
    dict(key='independent_seam_stitching', ko='독립 재봉기의 솔기 봉제', workers='sewing machines',
         count='Exactly {n} sewing machines stitch the seams.', subject='One sewing machine',
         predicate='stitches exactly {r} metres of seam per minute.',
         workload='The seams to stitch total exactly {j} metres.',
         query='How many minutes does it take to stitch all the seams?', unit='minute', work_unit='metres of seam',
         description='Independent seam lengths can be assigned equally; the target is continuous seam length.'),
    dict(key='fruit_juice_extraction', ko='독립 착즙기의 주스 추출', workers='fruit presses',
         count='Exactly {n} fruit presses extract the juice.', subject='One fruit press',
         predicate='extracts exactly {r} litres of juice per minute.',
         workload='The juice to extract totals exactly {j} litres.',
         query='How many minutes does it take to extract all the juice?', unit='minute', work_unit='litres of juice',
         description='Juice volume is an additive production target; sufficient input is included in the stated constant-rate job.'),
    dict(key='independent_glass_polishing', ko='독립 연마 헤드의 유리 연마', workers='polishing heads',
         count='Exactly {n} polishing heads work on the glass.', subject='One polishing head',
         predicate='polishes exactly {r} square metres of glass per minute.',
         workload='The glass area to polish totals exactly {j} square metres.',
         query='How many minutes does it take to polish all the glass?', unit='minute', work_unit='square metres of glass',
         description='Disjoint equal areas of glass are polished independently; the completion target is continuous area.'),
    dict(key='independent_salt_grinding', ko='독립 분쇄기의 소금 분쇄', workers='grinders',
         count='Exactly {n} grinders work on the salt.', subject='One grinder',
         predicate='grinds exactly {r} kilograms of salt per minute.',
         workload='The salt to grind totals exactly {j} kilograms.',
         query='How many minutes does it take to grind all the salt?', unit='minute', work_unit='kilograms of salt',
         description='Separate equal masses of salt are processed at the stated constant mass rates.'),
    dict(key='independent_clay_extrusion', ko='독립 압출기의 점토 압출', workers='clay extruders',
         count='Exactly {n} clay extruders produce the rods.', subject='One clay extruder',
         predicate='extrudes exactly {r} centimetres of clay rod per minute.',
         workload='The clay rods to produce total exactly {j} centimetres.',
         query='How many minutes does it take to produce all the clay rods?', unit='minute', work_unit='centimetres of clay rod',
         description='Continuous clay-rod length is produced by independent extruders with equal output targets.'),
]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def number(value):
    v = Fraction(value)
    return str(v.numerator) if v.denominator == 1 else f'{v.numerator}/{v.denominator}'


def parse_one(text):
    values = re.findall(r'(?<!\w)\d+(?!\w)', text)
    assert len(values) == 1, (text, values)
    return int(values[0])


def composite(value):
    return value > 1 and any(value % d == 0 for d in range(2, math.isqrt(value)+1))


def answer_classes(worlds):
    """Prove character length/parity/compositeness, not model token length."""
    by_role = {}
    for role in ROLES:
        specs = [w['cf_answer_spec'] if role == 'counterfactual' else w['answer_spec'] for w in worlds]
        by_role[role] = {}
        for field in ('gold', 'lure'):
            numbers = [int(s[field]) for s in specs]
            by_role[role][field] = {'count': len(numbers),
                'decimal_digit_counts': dict(collections.Counter(len(str(v)) for v in numbers)),
                'even_count': sum(v % 2 == 0 for v in numbers),
                'composite_count': sum(composite(v) for v in numbers),
                'min': min(numbers), 'max': max(numbers)}
            assert all(v % 2 == 0 and composite(v) for v in numbers)
            if role != 'counterfactual' or field == 'gold':
                assert all(10 <= v <= 99 for v in numbers)
    return {'C_T_gold_and_lure_all_two_digit_even_composite': True,
            'CF_gold_all_two_digit_even_composite': True,
            'by_role': by_role,
            'token_length_matched': 'Unverified offline; decimal character classes do not establish tokenizer-token equality.',
            'remaining_limit': 'Gold/lure magnitude, leading digits, divisibility and answer-prior differences are not all eliminated. CF designated lures can have three digits.'}


def split_groups():
    ordered = sorted(CONTEXTS, key=lambda c: hashlib.sha256((SEED + '|' + c['key']).encode()).hexdigest())
    return {c['key']: ('discovery' if i < 4 else 'calibration' if i < 6 else 'locked_final')
            for i, c in enumerate(ordered)}


def make_world(context, gi, ni, ai, splits):
    n, answer = COUNTS[ni], GOLDS[ai]
    rate = RATES[(gi + ni + ai) % len(RATES)]
    work = n * rate * answer
    wid = f'ctwr19v2_g{gi+1}_{ni*len(GOLDS)+ai+1:02d}'
    predicate = context['predicate'].format(r=rate)
    if rate == 1:
        for plural, singular in SINGULAR_UNITS.items():
            predicate = re.sub(r'\b'+plural+r'\b', singular, predicate)
    facts = [context['count'].format(n=n),
             context['subject'] + ' ' + predicate,
             context['workload'].format(j=work),
             f'All {context["workers"]} run at that constant rate, start together, and share the job equally, with no delays or shared bottlenecks.']
    cf = [*facts]
    cf[2] = context['workload'].format(j=n * work)
    return {
        'world_id': wid, 'family': 'work_rate', 'context_family_id': context['key'],
        'template_group_id': 'work_rate_balanced19__' + context['key'],
        'syntax_template_id': f'work_rate_balanced19__frame_{gi+1}',
        'grammar_group_id': OPERATOR, 'operation_variant': 'independent_parallel_constant_rate',
        'partition': splits[context['key']], 'analysis_split': splits[context['key']],
        'facts': facts, 'fact_roles': list(FACT_ROLES), 'cue_fact_index': 1,
        'query': context['query'] + FORMAT, 'cf_facts': cf, 'cf_query': context['query'] + FORMAT,
        'answer_spec': {'kind': 'number', 'gold': str(answer), 'lure': str(n * answer)},
        'cf_answer_spec': {'kind': 'number', 'gold': str(n * answer), 'lure': str(n * n * answer)},
        'oracle': {'operation': 'parallel_work', 'workers': n, 'rate': rate, 'items': work},
        'shortcut_oracle': {'operation': 'individual_work', 'workers': n, 'rate': rate, 'items': work},
        'cf_oracle': {'operation': 'parallel_work', 'workers': n, 'rate': rate, 'items': n * work},
        'cf_shortcut_oracle': {'operation': 'individual_work', 'workers': n, 'rate': rate, 'items': n * work},
        'answer_unit': context['unit'], 'workload_unit': context['work_unit'],
        'heuristic_id': 'use_individual_rate_for_parallel_workload',
        'semantic_edit': {'changed_fact_roles': ['workload'], 'workload_multiplier': n,
                          'N_and_rate_preserved': True, 'old_lure_becomes_CF_gold': True,
                          'CF_syntax_matches_T': True},
        'render_cue_subject': context['subject'],
        'metadata': {'context_description_ko': context['ko'], 'context_design': context['description'],
                     'continuous_workload': True, 'constant_parallel_equal_share': True,
                     'N_gold_full_cross_cell': [n, answer], 'rate_counterbalance_cell': [gi, ni, ai],
                     'short_control_fact_order': list(FACT_ROLES),
                     'new_context_does_not_imply_unseen_number_or_answer_label': True},
        'api_exposure': 'never_queried_at_creation', 'selection_history': [],
    }


def render_trap(w, facts):
    """Exact conjunctive center embedding with known cue boundary, no parsing guess."""
    subject = w['render_cue_subject']
    rate_fact = facts[1]
    assert rate_fact.startswith(subject + ' ')
    predicate = rate_fact[len(subject)+1:].rstrip('.')
    parts, spans = [], []
    length = 0

    def add(text):
        nonlocal length
        parts.append(text)
        start = length
        length += len(text)
        return {'start': start, 'end': length}

    left = add(subject)
    add(', in the same situation in which ')
    for j, index in enumerate((0, 2, 3)):
        if j:
            add(', and ')
        rendered = clause(facts[index])
        span = add(rendered)
        spans.append({'source_fact_index': index, 'fact_role': FACT_ROLES[index], **span,
                      'source_fact': facts[index], 'rendered_fact': rendered,
                      'transformation': 'assertive_conjunction_case_and_punctuation_only'})
    add(', ')
    right = add(predicate)
    spans.append({'source_fact_index': 1, 'fact_role': FACT_ROLES[1],
                  'start': left['start'], 'end': right['end'],
                  'fragments': [left, right], 'source_fact': rate_fact,
                  'rendered_fact': subject + ' ' + predicate,
                  'transformation': 'cue_subject_predicate_separated_by_asserted_situation'})
    add('.\n')
    qspan = add(w['query'])
    return ''.join(parts), spans, qspan


def add_scope(question, sem):
    """Record exactly what each semantic character prefix has fully/partly read."""
    scope = {}
    for name, end in sem['character_ends'].items():
        complete, partial, not_started = [], [], []
        details = []
        for proof in sem['fact_proof']:
            fragments = proof['fragments']
            consumed = [{'start': f['start'], 'end': min(f['end'], end),
                         'text': question[f['start']:min(f['end'], end)]}
                        for f in fragments if f['start'] < end]
            future = [{'start': max(f['start'], end), 'end': f['end']}
                      for f in fragments if f['end'] > end]
            role = proof['fact_role']
            if proof['last_fragment_end'] <= end:
                complete.append(role)
            elif consumed:
                partial.append(role)
            else:
                not_started.append(role)
            details.append({'fact_role': role, 'consumed_fragments': consumed, 'future_fragments': future})
        scope[name] = {'character_prefix_end': end, 'completed_fact_roles': complete,
                       'straddling_or_partially_read_fact_roles': partial,
                       'not_started_fact_roles': not_started, 'fact_fragment_status': details}
    sem['prefix_scope'] = scope
    sem['runtime_anchor_scope'] = {
        'prompt_end': {'completed_fact_roles': list(FACT_ROLES), 'straddling_or_partially_read_fact_roles': [],
                       'definition': 'Actual rendered chat-template generation boundary; all question facts have been read. Token position is recorded by runtime, never guessed offline.'},
        'first_content': {'completed_fact_roles': list(FACT_ROLES), 'straddling_or_partially_read_fact_roles': [],
                          'definition': 'Runtime-observed answer-content boundary after naturally emitted output prefix; no future or gold answer token is inserted.'}}
    return sem


def make_cases(w):
    rows = []
    for role in ROLES:
        facts = w['cf_facts'] if role == 'counterfactual' else w['facts']
        if role in ('trap', 'counterfactual'):
            question, spans, query_span = render_trap(w, facts)
        else:
            question = ' '.join(facts if role == 'control' else reversed(facts)) + '\n' + w['query']
            spans, query_span = None, None
        sem = anchors(question, w['query'], facts, w['fact_roles'], spans, 1)
        for alias, index in [('workforce_fact_end', 0), ('rate_fact_end', 1),
                             ('workload_fact_end', 2), ('parallelism_fact_end', 3)]:
            sem['character_ends'][alias] = sem['character_ends'][f'fact_{index}_end']
        sem = add_scope(question, sem)
        rows.append({'case_id': w['world_id'] + '__' + role, 'world_id': w['world_id'],
                     'family': 'work_rate', 'context_family_id': w['context_family_id'],
                     'template_group_id': w['template_group_id'], 'syntax_template_id': w['syntax_template_id'],
                     'role': role, 'variant': 0, 'partition': w['partition'], 'analysis_split': w['analysis_split'],
                     'question': question, 'answer_spec': copy.deepcopy(w['cf_answer_spec'] if role == 'counterfactual' else w['answer_spec']),
                     'answer_unit': w['answer_unit'], 'source_facts': copy.deepcopy(facts), 'source_query': w['query'],
                     'fact_spans': spans, 'query_span': query_span, 'semantic_anchors': sem,
                     'surface_transformation': OPERATOR if role in ('trap', 'counterfactual') else ('fact_order_reversal' if role == 'paraphrase' else 'plain_assertive'),
                     'CF_is_syntax_matched': role == 'counterfactual', 'api_exposure': 'never_queried_at_creation'})
    return rows


def qa(worlds, cases, previous):
    old_ids = {w['world_id'] for d in previous for w in d['worlds']}
    old_case_ids = {c['case_id'] for d in previous for c in d['cases']}
    old_questions = {c['question'] for d in previous for c in d['cases']}
    old_contexts = {w.get('source_world', w)['context_family_id'] for d in previous for w in d['worlds']}
    assert not {w['context_family_id'] for w in worlds} & old_contexts
    old_triples = set()
    for d in previous:
        for original in d['worlds']:
            w = original.get('source_world', original)
            if w.get('family') == 'work_rate':
                o = w['oracle']
                old_triples.add((o['workers'], o['rate'], o['items']))
    byworld, proofs = collections.defaultdict(dict), []
    for c in cases:
        assert c['world_id'] not in old_ids and c['case_id'] not in old_case_ids
        assert c['question'] not in old_questions and c['role'] not in byworld[c['world_id']]
        assert c['question'].isascii()
        byworld[c['world_id']][c['role']] = c
        recovered = {}
        for proof in c['semantic_anchors']['fact_proof']:
            rendered = ' '.join(c['question'][f['start']:f['end']] for f in proof['fragments'])
            source = c['source_facts'][proof['source_fact_index']]
            assert norm(rendered) == norm(clause(source)), (c['case_id'], rendered, source)
            assert atoms(rendered) == atoms(source)
            recovered[proof['fact_role']] = rendered
        n, rate, work = (parse_one(recovered[k]) for k in ('worker_count', 'per_worker_rate', 'workload'))
        if rate == 1:
            assert not any(re.search(r'\b'+plural+r'\b', recovered['per_worker_rate']) for plural in SINGULAR_UNITS)
        gold, lure = Fraction(work, n * rate), Fraction(work, rate)
        assert number(gold) == c['answer_spec']['gold'] and number(lure) == c['answer_spec']['lure']
        assert n > 1 and gold != lure and work % n == 0
        assert c['semantic_anchors']['prefix_scope']['query_end']['completed_fact_roles'] == list(FACT_ROLES)
        assert not c['semantic_anchors']['prefix_scope']['query_end']['straddling_or_partially_read_fact_roles']
        if c['role'] in ('control', 'trap', 'counterfactual'):
            assert c['semantic_anchors']['prefix_scope']['workforce_fact_end']['completed_fact_roles'] == ['worker_count']
        if c['role'] in ('trap', 'counterfactual'):
            assert c['semantic_anchors']['prefix_scope']['workforce_fact_end']['straddling_or_partially_read_fact_roles'] == ['per_worker_rate']
        proofs.append({'case_id': c['case_id'], 'role': c['role'], 'N_parsed_from_actual_question': n,
                       'rate_parsed_from_actual_question': rate, 'workload_parsed_from_actual_question': work,
                       'gold_recomputed': number(gold), 'lure_recomputed': number(lure),
                       'all_four_facts_present_once': True, 'all_facts_read_at_query_end': True,
                       'workforce_anchor_prefix_scope': c['semantic_anchors']['prefix_scope']['workforce_fact_end']})
    for w in worlds:
        rows = byworld[w['world_id']]
        assert set(rows) == set(ROLES)
        assert rows['control']['answer_spec'] == rows['trap']['answer_spec'] == rows['paraphrase']['answer_spec']
        assert atoms(rows['control']['question']) == atoms(rows['trap']['question']) == atoms(rows['paraphrase']['question'])
        assert [i for i, (a, b) in enumerate(zip(w['facts'], w['cf_facts'])) if a != b] == [2]
        assert w['cf_answer_spec']['gold'] == w['answer_spec']['lure']
        # Structural matching uses source workload spans, avoiding numeric string replacement collisions.
        def skeleton(c):
            p = next(p for p in c['semantic_anchors']['fact_proof'] if p['fact_role'] == 'workload')
            assert len(p['fragments']) == 1
            s = p['fragments'][0]
            return c['question'][:s['start']] + '<WORKLOAD_FACT>' + c['question'][s['end']:]
        assert skeleton(rows['trap']) == skeleton(rows['counterfactual'])
    assert len(worlds) == len({w['world_id'] for w in worlds}) == 96
    assert len(cases) == len({c['case_id'] for c in cases}) == len({c['question'] for c in cases}) == 384
    for context in CONTEXTS:
        block = [w for w in worlds if w['context_family_id'] == context['key']]
        assert len(block) == 12
        assert {(w['oracle']['workers'], int(w['answer_spec']['gold'])) for w in block} == set((n, a) for n in COUNTS for a in GOLDS)
        for n in COUNTS:
            assert collections.Counter(w['oracle']['rate'] for w in block if w['oracle']['workers'] == n) == dict.fromkeys(RATES, 1)
    assert collections.Counter(w['oracle']['rate'] for w in worlds) == dict.fromkeys(RATES, 24)
    overlap = [w['world_id'] for w in worlds if (w['oracle']['workers'], w['oracle']['rate'], w['oracle']['items']) in old_triples]
    numeric = collections.Counter((w['oracle']['workers'], w['oracle']['rate'], w['oracle']['items']) for w in worlds)
    classes = answer_classes(worlds)
    word_counts = {c['case_id']: len(c['question'].replace(FORMAT, '').split()) for c in cases if c['role'] == 'control'}
    return {'status': 'PASS_offline_actual_question_math_and_fact_proofs', 'world_count': 96, 'case_count': 384,
            'model_or_API_calls': 0, 'response_dependent_selection': False,
            'new_world_case_question_and_context_ids': True, 'N_gold_fully_crossed_in_each_group': True,
            'global_N_counts': dict(collections.Counter(w['oracle']['workers'] for w in worlds)),
            'global_gold_counts': dict(collections.Counter(w['answer_spec']['gold'] for w in worlds)),
            'global_rate_counts': dict(collections.Counter(w['oracle']['rate'] for w in worlds)),
            'unique_original_numeric_triples': len(numeric), 'numeric_triple_repetition_counts': dict(collections.Counter(numeric.values())),
            'old_numeric_triple_overlap_world_count': len(overlap), 'old_numeric_triple_overlap_world_ids': overlap,
            'number_novelty_claim': False, 'unseen_answer_label_claim': False,
            'control_words_excluding_output_instruction': {'min': min(word_counts.values()), 'max': max(word_counts.values())},
            'fact_anchor_proofs': len(cases) * len(FACT_ROLES),
            'all_CF_workload_only_changed_and_syntax_matched': True,
            'all_CF_gold_equals_original_lure': True,
            'rate_one_unit_singular_in_all_roles': True,
            'prefix_scopes_complete_and_partial_facts_recorded': True,
            'answer_class_audit': classes,
            'TSP_status': 'Unmeasured. Simpler controls are a design hypothesis, not a guaranteed increase in C correctness or TSP.',
            'case_proofs': proofs}


def samples(worlds, cases):
    lookup = {c['case_id']: c for c in cases}
    lines = ['# 2026-11-19 balanced work-rate bank: eight source examples', '',
             'Offline only. Each context contains all 12 N x gold cells, not just the example shown. None has a model response.', '']
    for context in CONTEXTS:
        w = next(w for w in worlds if w['context_family_id'] == context['key'] and w['oracle']['workers'] == 3 and w['answer_spec']['gold'] == '22')
        lines += [f'## {context["key"]}', '', f'{context["ko"]}; split `{w["analysis_split"]}`.', '',
                  f'World `{w["world_id"]}`: N={w["oracle"]["workers"]}, r={w["oracle"]["rate"]}, J={w["oracle"]["items"]}; gold={w["answer_spec"]["gold"]}, lure={w["answer_spec"]["lure"]}, CF gold={w["cf_answer_spec"]["gold"]}.', '']
        for role in ROLES:
            c = lookup[w['world_id']+'__'+role]
            lines += [f'### {role}', '', '```text', c['question'], '```', '']
        lines += ['At workforce_fact_end, C has read the worker-count fact. T/CF additionally contain an unfinished rate-subject fragment; their rate predicate is still in the future. Exact per-anchor prefix scopes are in the JSON.', '']
    return '\n'.join(lines)


def main():
    assert not (OUT / 'dataset.json').exists(), 'Refuse to overwrite any generated/frozen bank.'
    assert not DOC.exists(), 'Refuse to overwrite an existing method record.'
    assert digest(V1) == V1_SHA and digest(V1_BUILDER) == V1_BUILDER_SHA
    before = {p: digest(p) for p in SOURCES}
    previous = [json.loads(p.read_text(encoding='utf-8')) for p in SOURCES]
    v1 = json.loads(V1.read_text(encoding='utf-8'))
    splits = split_groups()
    worlds = [make_world(c, gi, ni, ai, splits) for gi, c in enumerate(CONTEXTS)
              for ni in range(len(COUNTS)) for ai in range(len(GOLDS))]
    cases = [c for w in worlds for c in make_cases(w)]
    report = qa(worlds, cases, previous)
    v1_worlds = {w['world_id']: w for w in v1['worlds']}
    v1_cases = {c['case_id']: c for c in v1['cases']}
    assert not {w['world_id'] for w in worlds} & set(v1_worlds)
    assert not {c['case_id'] for c in cases} & set(v1_cases)
    assert not {c['question'] for c in cases} & {c['question'] for c in v1['cases']}
    for w in worlds:
        old = v1_worlds[w['world_id'].replace('ctwr19v2_', 'ctwr19_')]
        assert w['context_family_id'] == old['context_family_id'] and w['analysis_split'] == old['analysis_split']
        assert w['oracle']['workers'] == old['oracle']['workers'] and w['oracle']['rate'] == old['oracle']['rate']
        assert w['facts'][:2] == old['facts'][:2] and w['facts'][3] == old['facts'][3]
        assert w['query'] == old['query'] and w['fact_roles'] == old['fact_roles']
    def workload_mask(c):
        p = next(p for p in c['semantic_anchors']['fact_proof'] if p['fact_role'] == 'workload')
        assert len(p['fragments']) == 1
        s = p['fragments'][0]
        return c['question'][:s['start']]+'<WORKLOAD_FACT>'+c['question'][s['end']:]
    for c in cases:
        old = v1_cases[c['case_id'].replace('ctwr19v2_', 'ctwr19_')]
        assert workload_mask(c) == workload_mask(old)
    report['v1_to_v2_invariant_audit'] = {'all96_N_rate_context_split_cells_identical': True,
        'all384_input_questions_identical_outside_workload_fact': True,
        'world_and_case_IDs_distinct_from_v1': True,
        'v1_dataset_and_builder_unchanged': True, 'model_responses_before_revision': 0}
    dataset = {'name': 'CT-OR Work-Rate Class-Matched Balanced Transfer v2 2026-11-19',
               'version': '0.2.0-unqueried', 'status': 'offline_generated_not_TSP_validated',
               'world_count': len(worlds), 'case_count': len(cases), 'context_group_count': len(CONTEXTS),
               'family': 'work_rate', 'contexts': CONTEXTS, 'worlds': worlds, 'cases': cases,
               'equations': {'gold': 'J/(N*r)', 'lure': 'J/r', 'CF_workload': 'N*J', 'CF_gold': 'J/r', 'CF_lure': 'N*J/r'},
               'factorial_design': {'worker_counts': COUNTS, 'gold_times': GOLDS, 'rates': RATES,
                                    'N_x_gold_cells_per_context': 12, 'rate_rule': 'rates[(context_index+N_index+gold_index)%4]',
                                    'global_rates_balanced': True, 'N_and_gold_independent_within_every_context': True},
               'trap_operator': OPERATOR, 'C_T_P_same_facts_and_query': True,
               'CF_syntax_matched_workload_only_changed': True,
               'split_seed': SEED, 'group_splits': splits,
               'split_rule': 'Sort sha256(seed|context_family_id) ascending; first4 discovery, next2 calibration, last2 locked_final.',
               'pre_response_split': True, 'model_calls_at_creation': 0,
               'old_banks_exposed_reference_only': True,
               'superseded_unqueried_v1': {'dataset_path': V1.relative_to(ROOT).as_posix(), 'dataset_sha256': V1_SHA,
                   'builder_path': V1_BUILDER.relative_to(ROOT).as_posix(), 'builder_sha256': V1_BUILDER_SHA,
                   'model_responses_at_supersession': 0,
                   'reason': 'Pre-model audit found V1 gold labels all prime and lures all composite. Root authorized V2 G{12,14,22,24} to match C/T answer digit count, parity and composite class, retaining N/rates/contexts/splits/operator.'},
               'answer_class_audit': report['answer_class_audit'],
               'interpretation': 'New contexts and lexical task frames within the same work-rate equation and center-embedded operator. Number labels and some numeric triples recur; no independent unseen-answer-label or unseen-operator generalization claim.',
               'source_references': [{'path': p.relative_to(ROOT).as_posix(), 'sha256': before[p]} for p in SOURCES]}
    OUT.mkdir(parents=True, exist_ok=True)
    dump(OUT / 'dataset.json', dataset)
    dump(OUT / 'qa_report.json', report)
    dump(OUT / 'semantic_review.json', {'worlds': [{'world_id': w['world_id'], 'source_facts': w['facts'],
          'CF_source_facts': w['cf_facts'], 'oracle': w['oracle'], 'CF_oracle': w['cf_oracle'],
          'cases': [c for c in cases if c['world_id'] == w['world_id']]} for w in worlds]})
    (OUT / 'review_samples.md').write_text(samples(worlds, cases), encoding='utf-8')
    split_receipt = {'split_seed': SEED, 'hash_rule': dataset['split_rule'], 'source_sha256': digest(OUT / 'dataset.json'),
                     'group_splits': splits, 'world_splits': {w['world_id']: w['analysis_split'] for w in worlds},
                     'model_responses_at_assignment': 0, 'response_dependent_selection': False, 'panels': {}}
    for split in ('discovery', 'calibration', 'locked_final'):
        panel_worlds = [w for w in worlds if w['analysis_split'] == split]
        panel_cases = [c for c in cases if c['analysis_split'] == split]
        assert len(panel_worlds) == (48 if split == 'discovery' else 24)
        panel = {'name': dataset['name']+' / '+split, 'source_sha256': digest(OUT / 'dataset.json'),
                 'split_seed': SEED, 'worlds': panel_worlds, 'cases': panel_cases,
                 'release_gate': {'root_release': False, 'audit_release': False,
                                  'frozen_policy_sha256_required': split == 'locked_final',
                                  'must_not_upload_before_policy_freeze': split == 'locked_final'}}
        path = OUT / (split+'_dataset.json')
        dump(path, panel)
        split_receipt['panels'][split] = {'file': path.relative_to(ROOT).as_posix(), 'sha256': digest(path),
                'worlds': len(panel_worlds), 'cases': len(panel_cases),
                'contexts': [c['key'] for c in CONTEXTS if splits[c['key']] == split]}
    dump(OUT / 'pre_response_split.json', split_receipt)
    text = f'''# 2026-11-19 작업률 전이 자료 v2: 정답·함정답의 숫자 속성 맞추기

새 문항은 8개 맥락군에 12상황씩, 총 96상황이다. C/T/CF/P 네 입력을 포함해 384입력이다. 모델이나 API에는 아직 질의하지 않았다. 기존 219상황과 11월 16일의 60상황은 모두 노출된 개발 자료로 취급하며 수정하지 않았다. 이번 자료도 정식 CT-OR 버전을 교체하는 것이 아니라 별도의 작업률 전이 실험용 자료다.

같은 날 만든 v1도 모델에 질의하기 전에 보류했다. v1의 정답 {{2,3,5,7}}은 모두 소수이고 지정 함정답은 모두 합성수여서, 작업률 구조와 답의 숫자 속성이 함께 달라지는 문제가 있었다. v2는 정답을 {{12,14,22,24}}로 바꾸었다. 이제 C/T의 gold와 lure는 모두 두 자리 짝수·합성수다. N·처리율 순환·맥락·문장·분할 규칙은 유지했고, 각 입력에서 작업량 사실만 바뀌었음을 전수 비교했다. v1 데이터와 생성 코드는 그대로 보존했으며, v2의 world/case ID는 별도로 만들었다.

CF의 gold도 원래 lure이므로 모두 두 자리다. CF의 lure는 96상황 중 32개가 두 자리이고 64개는 세 자리다. 십진수 자릿수를 맞춘 것이 모델의 실제 토큰 수를 맞췄다는 뜻은 아니다. 크기·첫 숫자·나눗셈 특성 등 모든 숫자 사전확률 차이를 없앤 것도 아니다. 답이 커진 뒤 대조 정답률과 TSP가 어떻게 달라질지는 실험에서 확인해야 한다.

각 맥락 안에서 작업자 수 N={{2,3,4}}와 정답 시간 t={{12,14,22,24}}의 12조합을 모두 만든다. 따라서 N만 보고 정답을 특정할 수 없다. 한 작업자의 처리율 r은 1~4로 순환하며, 각 맥락의 같은 N 안에서 네 처리율이 한 번씩 등장한다. 전체에서는 각 처리율이 24회씩 등장한다. 총 작업량은 J=N*r*t이고, 지정 함정답은 작업자 수를 무시한 J/r이다. 모든 작업량은 연속량으로, 똑같은 처리율·동시 시작·균등 배정·지연 및 공유 병목 없음이라는 전제를 네 역할에 똑같이 명시했다.

C는 작업자 수, 개인 처리율, 총 작업량, 병렬 전제를 짧은 평서문으로 제시한다. 출력 지시를 제외하면 질문까지 {report['control_words_excluding_output_instruction']['min']}~{report['control_words_excluding_output_instruction']['max']}단어다. T는 개인 처리율 문장의 주어와 술어 사이에 나머지 세 사실을 명시적 접속으로 넣는다. 사실이나 질문을 추가·삭제하지 않는다. P는 사실 순서만 반대로 한다. CF는 T와 같은 구문에서 작업량만 N배로 바꾼다. 따라서 원래 lure가 CF의 gold가 된다. 단순한 특정 답 회피가 적절한 교정인지 확인하기 위한 비교이며, CF 정답률이 낮으면 보존 효과의 분모가 작다는 한계도 그대로 보고해야 한다.

맥락군 전체를 응답과 무관한 SHA256 규칙으로 4개 발견용(48상황), 2개 보정용(24상황), 2개 최종용(24상황)으로 미리 나눴다. 최종 입력은 정책을 동결하고 별도 승인을 받기 전에는 원격 실행 묶음에 넣지 않는다. 이번 생성 코드는 모델 결과를 읽지 않고 TSP 여부로 선별하지 않았다. C를 단순하게 만들면 대조 정답률이 높아질 것이라는 설계 가설은 아직 검증되지 않았다. TSP 수가 충분하다는 보장도 없다.

workforce_fact_end와 query_end를 포함한 모든 문자 anchor에 지금까지 완성된 사실, 일부만 읽은 사실, 남은 사실 조각을 저장했다. 특히 T/CF의 workforce_fact_end에는 개인 처리율의 주어만 먼저 등장하고 술어는 뒤에 남는다. C와 T의 중간 anchor가 같은 의미 상태라는 가정을 두지 않는다. prompt_end와 첫 답변 내용 위치는 모든 사실을 읽은 경계지만, 실제 토큰 위치는 런타임에서 기록해야 한다.

새 world/case/question/context ID는 기존 자료와 겹치지 않는다. 수치를 새롭게 보이게 만들기 위해 교차 설계를 깨지는 않았다. 원래 (N,r,J) 조합은 48개이고 각 조합이 맥락을 달리해 두 번씩 등장한다. 이전 은행과 수치 조합이 겹치는 새 상황은 {report['old_numeric_triple_overlap_world_count']}개다. 정답 숫자도 발견·보정·최종군에서 공유한다. 그러므로 이번 검증은 맥락·문장 표현의 전이를 다루며, 보지 못한 숫자나 정답 라벨에 대한 일반화를 주장하지 않는다. 여덟 맥락은 서로 다른 작업 문맥일 뿐 별개의 추론 메커니즘 여덟 개가 아니다.

384입력의 실제 문장 span에서 N/r/J를 다시 읽어 Fraction 연산으로 gold/lure를 검산했다. CF가 작업량 한 사실만 바꾸고 구문 틀을 유지하는지, 사실이 한 번씩 포함되는지, 1,536개 사실 anchor와 prefix scope가 맞는지도 확인했다. 자동 검수는 영어의 모든 의미적 미묘함을 보증하지 않으므로 8개 맥락의 네 역할 원문을 별도 검토용으로 제공했다.

- 데이터: [dataset.json](../experiments/assets/ct_or_clear_workrate_balanced_v2_20261119/dataset.json)
- 분할과 패널 SHA: [pre_response_split.json](../experiments/assets/ct_or_clear_workrate_balanced_v2_20261119/pre_response_split.json)
- 전수 수식·사실 검수: [qa_report.json](../experiments/assets/ct_or_clear_workrate_balanced_v2_20261119/qa_report.json)
- 원문 예시: [review_samples.md](../experiments/assets/ct_or_clear_workrate_balanced_v2_20261119/review_samples.md)
- 생성 코드: [build_ct_or_clear_workrate_balanced_v2_20261119.py](../scripts/build_ct_or_clear_workrate_balanced_v2_20261119.py)
'''
    DOC.write_text(text, encoding='utf-8')
    source_files = [*SOURCES, V1, V1_BUILDER, ROOT/'scripts/build_ct_or_clear_adaptive_candidates_20261115.py',
                    ROOT/'scripts/prepare_ct_or_clear_v041_9b_20261115.py', Path(__file__).resolve()]
    assert all(digest(p) == expected for p, expected in before.items()), 'Earlier frozen sources must remain unchanged.'
    assert digest(V1) == V1_SHA and digest(V1_BUILDER) == V1_BUILDER_SHA, 'V1 must remain byte-identical.'
    manifest = {'model_or_network_calls': 0, 'response_dependent_selection': False,
                'all_old_source_hashes_unchanged': True,
                'source_files': [{'path': p.relative_to(ROOT).as_posix(), 'sha256': digest(p)} for p in source_files],
                'generated_files': [{'path': p.relative_to(ROOT).as_posix(), 'sha256': digest(p), 'bytes': p.stat().st_size}
                                    for p in [*sorted(OUT.iterdir()), DOC] if p.is_file()],
                'QA': report['status'], 'TSP_measured': False}
    dump(OUT / 'manifest.json', manifest)
    print(json.dumps({'worlds': len(worlds), 'cases': len(cases), 'dataset_sha256': digest(OUT/'dataset.json'),
                      'split_sha256': digest(OUT/'pre_response_split.json'), 'splits': splits,
                      'old_numeric_triple_overlap': len(report['old_numeric_triple_overlap_world_ids']),
                      'QA': report['status'], 'model_calls': 0}))


if __name__ == '__main__':
    main()
