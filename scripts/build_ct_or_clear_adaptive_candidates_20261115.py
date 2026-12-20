"""Create truth-preserving wording drafts for a bounded adaptive development run.

No API calls. The frozen source bank is read-only. Each fact is represented once;
the source question, gold, designated lure, and control are retained verbatim.
Rounds 2/3 are drafts until they are frozen after preceding-round feedback.
"""
from __future__ import annotations

import argparse
import collections
import copy
import hashlib
import importlib.util
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'experiments/assets/ct_or_clear_v03_20261115/dataset.json'
OUT = ROOT / 'experiments/assets/ct_or_clear_adaptive_20261115/round2_draft'
SOURCE_SHA = '07e241427bd467cae8f2c0047643cfc51cf427e1e57757ca9de07ab0fbf05f93'
COMMON_INITIALS = {'The','A','An','At','All','After','Before','First','Second','Next',
                  'In','On','During','Exactly','Each','Every','For','There','These',
                  'Only','Move','Revision','Group','Command','Desk','Today','Yesterday'}
MECHANISMS = {
    'sum_difference':'comparative_excess_vs_target_quantity',
    'work_rate':'individual_rate_vs_parallel_workforce',
    'sequential_percentage':'successive_current_bases_vs_initial_base',
    'denominator_switch':'updated_population_vs_initial_population',
    'base_rate':'conditioned_population_vs_source_population',
    'irrelevant_number':'target_binding_vs_nearby_non_target_quantity',
    'state_tracking':'temporal_state_binding_vs_salient_initial_or_revoked_state',
    'reported_claim':'requested_source_vs_quoted_competing_source',
    'rule_violation_search':'necessary_condition_vs_converse_confirmation',
    'finite_set_scope':'exact_quantifier_scope_vs_inclusive_union',
    'category_binding':'explicit_assignment_vs_label_semantics',
    'presupposition_entity_substitution':'verified_event_actor_vs_competing_attribution',
}


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def dump(path: Path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')


def clause(sentence: str) -> str:
    """Remove outer terminal stop and decapitalize only a common initial word."""
    s = sentence.strip()
    if s.endswith('.'):
        s = s[:-1]
    # A source "fact" can itself contain several asserted clauses/sentences.
    # Their conjunction remains inside this one atom when embedded, avoiding a
    # sentence break that would leave the outer relative clause unfinished.
    s = re.sub(r'\. ([A-Z])', lambda m:', and '+m[1].lower(), s)
    s = s.replace('; ', ', and ')
    initial = s.split(' ', 1)[0].rstrip(',')
    if initial in COMMON_INITIALS:
        s = s[0].lower()+s[1:]
    return s


def norm(sentence: str) -> str:
    return re.sub(r'\s+', ' ', sentence.strip().rstrip('.')).casefold()


def atoms(text: str):
    """Numbers and mixed letter/digit identifiers, excluding punctuation."""
    return collections.Counter(re.findall(r'(?<!\w)(?:[A-Za-z]+\d+[A-Za-z\d]*|\d+(?:\.\d+)?)(?!\w)', text))


def rewrite_fact(w: dict, index: int, revision: int):
    source = w['facts'][index]
    role = w['fact_roles'][index]
    s = source.rstrip('.')
    family = w['family']
    method = 'case_punctuation_assertive_conjunction_only'
    proof = 'Identical asserted proposition(s); initial case/terminal punctuation change, and internal sentence/semicolon boundaries become explicit conjunctions.'
    rendered = clause(source)
    if revision == 1:
        return rendered, method, proof

    # Each transformation below replaces one factual atom with one equivalent atom.
    # All other atoms remain literal, and the source query is never paraphrased.
    if family == 'sequential_percentage' and 'percentage_current_base' in role:
        m = re.fullmatch(r'(First|Second), the (.+) (increases|decreases) by (\d+)% of its value immediately before that (first|second) change', s)
        if not m:
            raise ValueError(('percentage grammar drift', source))
        ordinal, subject, verb, value, ord2 = m.groups()
        noun = 'increase' if verb == 'increases' else 'decrease'
        rendered = f'the {ord2} change in the {subject} is a {value}% {noun}, with the value of the {subject} immediately before the {ord2} change as the percentage base'
        method = 'nominalize_change_preserve_current_base'
        proof = 'Ordinal, direction, magnitude, subject, and each change\'s own immediately preceding base are unchanged. The subject name is repeated to avoid an ambiguous pronoun after nominalization.'
    elif family == 'denominator_switch' and role == 'initial_category_counts':
        m = re.fullmatch(r'The (.+) initially contains exactly (.+)', s)
        if not m:
            raise ValueError(('initial population grammar drift', source))
        rendered = f'exactly {m[2]} are the contents of the {m[1]} before the change'
        method = 'front_initial_counts_as_complement'
        proof = 'The same category counts and completeness marker apply to the same population at its initial time.'
    elif family == 'finite_set_scope' and role.startswith('membership_'):
        m = re.fullmatch(r'Group (\w+) contains exactly (.+)', s)
        if not m:
            raise ValueError(('membership grammar drift', source))
        rendered = (f'the members of Group {m[1]} are {m[2]}, and no others' if revision == 2
                    else f'the following IDs, neither more nor fewer, constitute Group {m[1]}: {m[2]}')
        method = 'exact_membership_biconditional_paraphrase'
        proof = 'Exactly the same finite IDs are members; no universe or membership atom is added or omitted.'
    elif family == 'rule_violation_search' and role == 'conditional_rule':
        m = re.fullmatch(r'The rule is: if a card has (.+) on its (.+) side, then it has (.+) on its (.+) side', s)
        if m:
            p, pdim, q, qdim = m.groups()
            rendered = (f'the rule is that a card may have {p} on its {pdim} side only if it has {q} on its {qdim} side' if revision == 2
                        else f'the rule rules out a card having {p} on its {pdim} side without having {q} on its {qdim} side')
        else:
            m = re.fullmatch(r'The rule is: every (.+) must be (.+)', s)
            if not m:
                raise ValueError(('conditional grammar drift', source))
            antecedent, consequent = m.groups()
            rendered = (f'the rule is that being {consequent} is necessary for any {antecedent}' if revision == 2
                        else f'the rule forbids a {antecedent} that is not {consequent}')
        method = 'necessary_condition' if revision == 2 else 'forbidden_counterexample'
        proof = 'For every item, P implies Q, equivalently P only if Q, equivalently no item satisfies P and not Q. The converse is not asserted.'
    elif family == 'presupposition_entity_substitution' and role in {'verified_target_actor','verified_other_event_actor'}:
        m = re.fullmatch(r'The (complete|same) verified ledger records that (.+)', s)
        if not m:
            raise ValueError(('ledger grammar drift', source))
        qualifier = 'complete' if m[1] == 'complete' else 'same'
        rendered = f'according to the {qualifier} verified ledger, {m[2]}'
        method = 'front_verified_source_attribution'
        proof = 'The verified source qualifier, actor, and event are unchanged; this is an attributed record, not an assertion about the competing source.'
    elif family == 'reported_claim' and role == 'quotation_dependency':
        m = re.fullmatch(r'A separate message quotes the (.+) verbatim and adds no independent measurement', s)
        if not m:
            raise ValueError(('quotation grammar drift', source))
        rendered = f'there is a separate message whose content is a verbatim quotation of the {m[1]}, with no independent measurement added'
        method = 'relative_clause_quotation_dependency'
        proof = 'The same separate message depends verbatim on the same source and supplies no independent measurement.'
    elif family == 'sum_difference' and role == 'difference_between_two':
        patterns = [
            (r'The sculpture weighs (\d+) kg more than the stand', lambda m:f'the sculpture has a weight exceeding that of the stand by {m[1]} kg'),
            (r'The short cord is (\d+) cm shorter than the long cord', lambda m:f'the long cord has a length exceeding that of the short cord by {m[1]} cm'),
            (r'The evening shift made (\d+) more parts than the morning shift', lambda m:f'the morning shift made {m[1]} fewer parts than the evening shift'),
            (r'The area of the large plot exceeds that of the small plot by (\d+) square metres', lambda m:f'the small plot has an area {m[1]} square metres below that of the large plot'),
            (r'The reserve tank contains (\d+) fewer litres than the main tank', lambda m:f'the main tank contains {m[1]} more litres than the reserve tank'),
            (r'There are (\d+) more passengers in the adult group than in the child group', lambda m:f'the child group has {m[1]} fewer passengers than the adult group'),
        ]
        for pattern, build in patterns:
            m = re.fullmatch(pattern, s)
            if m:
                rendered = build(m)
                method = 'reverse_comparative_perspective'
                proof = 'A is d greater than B iff B is d less than A; the difference, dimensions, and ordered entities are preserved.'
                break
        else:
            raise ValueError(('comparative grammar drift', source))
    return rendered, method, proof


class Builder:
    def __init__(self):
        self.parts = []
        self.length = 0
        self.spans = []

    def add(self, s):
        self.parts.append(s)
        self.length += len(s)

    def fact(self, w, index, revision):
        text, method, proof = rewrite_fact(w, index, revision)
        start = self.length
        self.add(text)
        self.spans.append({'source_fact_index':index,'fact_role':w['fact_roles'][index],
                           'start':start,'end':self.length,'source_fact':w['facts'][index],
                           'rendered_fact':text,'transformation':method,'equivalence_argument':proof})

    def conjunction(self, w, indices, revision):
        for j,index in enumerate(indices):
            if j:
                self.add(', and ')
            self.fact(w,index,revision)


def main_predicate_split(w: dict, text: str):
    """Locate the finite main predicate without cutting an existing relative clause."""
    if w['family']=='work_rate' and 'which operates independently' in text:
        phrase='processes'
    elif w['family']=='reported_claim' and 'is also filed' in text:
        phrase='is also filed'
    else:
        phrase=None
    if phrase:
        m=re.search(r'\b'+re.escape(phrase)+r'\b',text)
    else:
        m=re.search(r'\b(?:explicitly records|instead gives|instead attributes|independently sells|can be completed|weighs|is|are|made|contains|exceeds|completes|processes|packed|sells|travelled|holds|begins|changes|gives|sends|takes|states|lists|has|attributes|constitute)\b',text)
    if not m or not text[:m.start()].strip():
        raise ValueError(('No safe main-predicate split',w['world_id'],text))
    return text[:m.start()].rstrip(),text[m.start():].lstrip()


def render_center_embedded(w, cue, other):
    """Separate the cue subject and main predicate with a true-world relative."""
    b=Builder()
    text,method,proof=rewrite_fact(w,cue,2)
    prefix,suffix=main_predicate_split(w,text)
    # The source cue is still represented once, but its subject and predicate
    # have discontinuous spans because the other fact clauses intervene.
    surface_prefix=prefix[0].upper()+prefix[1:]
    start=b.length
    b.add(surface_prefix)
    prefix_span={'start':start,'end':b.length,'text':surface_prefix}
    b.add(' in the same situation in which ' if prefix.endswith(',') else ', in the same situation in which ')
    b.conjunction(w,list(reversed(other)),2)
    b.add(', ')
    start=b.length
    b.add(suffix)
    suffix_span={'start':start,'end':b.length,'text':suffix}
    reconstructed=surface_prefix+' '+suffix
    assert norm(reconstructed)==norm(text)
    b.spans.append({'source_fact_index':cue,'fact_role':w['fact_roles'][cue],
                    'source_fact':w['facts'][cue],'rendered_fact':reconstructed,
                    'fragments':[prefix_span,suffix_span],'fragment_joiner':' ',
                    'bounding_span':{'start':prefix_span['start'],'end':suffix_span['end']},
                    'transformation':method+'+main_subject_predicate_separation',
                    'equivalence_argument':proof+' The subject and its original finite predicate are separated by an adjunct asserting the other facts of the same situation; the subject/predicate binding itself is unchanged.'})
    b.add('.')
    b.add('\n')
    query_start=b.length
    b.add(w['query'])
    return ''.join(b.parts),b.spans,{'start':query_start,'end':b.length},'center_embedded_situation_between_cue_subject_and_predicate'


def render(w, revision):
    cue = w['cue_fact_index']
    other = [i for i in range(len(w['facts'])) if i != cue]
    if revision==2:
        return render_center_embedded(w,cue,other)
    b = Builder()
    if revision == 1:
        # Noncue clauses are factive restrictions of the same situation; cue is
        # the final main-clause complement immediately before the unchanged query.
        b.add('The situation in which ')
        b.conjunction(w,other,revision)
        b.add(' is also one in which ')
        b.fact(w,cue,revision)
        b.add('.')
        surface = 'factive_relative_clause_noncue_then_main_cue'
    else:
        # Wide-scope not-false over an accurate conjunction. In classical truth
        # conditions not false(F1 and ... and Fn) is the original conjunction.
        b.add('It is not false that all of the following hold: ')
        b.conjunction(w,other[1:]+other[:1],revision)
        b.add('; ')
        b.fact(w,cue,revision)
        b.add('.')
        surface = 'wide_scope_not_false_over_fact_conjunction'
    b.add('\n')
    query_start = b.length
    b.add(w['query'])
    text = ''.join(b.parts)
    return text,b.spans,{'start':query_start,'end':len(text)},surface


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--source',type=Path,default=SOURCE)
    p.add_argument('--output',type=Path,default=OUT)
    p.add_argument('--round2-output',type=Path)
    args = p.parse_args()
    raw = args.source.read_bytes()
    assert sha(raw) == SOURCE_SHA, 'Frozen source bank changed'
    bank = json.loads(raw)
    controls = {c['world_id']:c for c in bank['cases'] if c['variant']==0 and c['role']=='control'}
    traps = {c['world_id']:c for c in bank['cases'] if c['variant']==0 and c['role']=='trap'}
    candidates = []
    checks = []
    for w in bank['worlds']:
        ctrl = controls[w['world_id']]
        assert ctrl['answer_spec'] == w['answer_spec']
        questions = []
        for revision in (1,2,3):
            question,spans,qspan,surface = render(w,revision)
            assert question[qspan['start']:qspan['end']] == w['query']
            assert sorted(s['source_fact_index'] for s in spans) == list(range(len(w['facts'])))
            for span in spans:
                if 'fragments' in span:
                    fragments=span['fragments']
                    assert all(question[f['start']:f['end']]==f['text'] for f in fragments)
                    assert span['fragment_joiner'].join(f['text'] for f in fragments)==span['rendered_fact']
                else:
                    assert question[span['start']:span['end']] == span['rendered_fact']
                assert atoms(span['source_fact']) == atoms(span['rendered_fact']), span
            assert atoms(question) == atoms(' '.join(w['facts'])+' '+w['query']), w['world_id']
            assert question != ctrl['question'] and question != traps[w['world_id']]['question']
            questions.append(question)
            candidate_id = f"{w['world_id']}__adaptive_r{revision}_trap"
            audit = {'status':'mechanical_checks_passed_semantic_arguments_recorded',
                     'source_fact_count':len(w['facts']),'rendered_fact_count':len(spans),
                     'each_source_fact_once':True,'query_byte_identical':True,
                     'numbers_and_mixed_alphanumeric_ids_multiset_identical':True,
                     'control_byte_identical':True,'gold_lure_identical':True,
                     'new_world_fact_added':False,'human_reviewed':False,
                     'discontinuous_cue_fact':revision==2,
                     'note':'Mechanical identity is not a substitute for independent semantic review.'}
            candidate = {
                'candidate_id':candidate_id,'case_id':candidate_id,
                'world_id':w['world_id'],'family':w['family'],'role':'trap','revision':revision,
                'question':question,'answer_spec':copy.deepcopy(w['answer_spec']),
                'source_control_case_id':ctrl['case_id'],'source_trap_case_id':traps[w['world_id']]['case_id'],
                'source_control_sha256':sha(ctrl['question'].encode()),
                'source_partition':w['partition'],'partition':'adaptive_development',
                'template_group_id':w['template_group_id'],'context_family_id':w['context_family_id'],
                'heuristic_id':w['heuristic_id'],'operation':w['oracle']['operation'],
                'mechanism':MECHANISMS[w['family']],'surface_transformation':surface,
                'cue_fact_index':w['cue_fact_index'],'fact_spans':spans,'query_span':qspan,
                'semantic_audit':audit,
                'draft_status':'ready_for_independent_semantic_review' if revision==1 else 'draft_to_freeze_after_preceding_round_feedback',
            }
            candidates.append(candidate)
        assert len(set(questions)) == 3
        checks.append({'world_id':w['world_id'],'candidate_count':3,'questions_unique':True})
    assert len(candidates)==2160 and len(checks)==720
    assert sha(args.source.read_bytes()) == SOURCE_SHA
    args.output.mkdir(parents=True,exist_ok=True)
    result = {
        'name':'CT-OR Clear adaptive candidate drafts','version':'0.4.0-dev-draft',
        'date':'2026-11-15','status':'not_observed_evidence_and_not_a_final_release',
        'source_dataset':str(args.source.relative_to(ROOT)).replace('\\','/'),
        'source_dataset_sha256':SOURCE_SHA,
        'source_bank_preserved':True,
        'adaptive_policy':'Do not query revised worlds that lack a same-model correct source control; retain prior frontier TSP worlds separately. Freeze each round before its calls. Stop a world after its first qualified observation, and record one-off evidence separately from stability.',
        'interpretation':'Three preconstructed mechanism escalations are a sequential search, not model-written response-conditioned revisions. Round2/3 may be amended before freeze in response to earlier responses; every such amendment must receive an audit and new SHA.',
        'families':bank['families'],'worlds':copy.deepcopy(bank['worlds']),
        'controls':copy.deepcopy(list(controls.values())),
        'counts':{'worlds':720,'families':12,'candidates':2160,'revisions_per_world':3},
        'candidates':candidates,
    }
    dump(args.output/'candidates.json',result)
    by_family = collections.Counter(c['family'] for c in candidates)
    report = {'source_dataset_sha256':SOURCE_SHA,'candidate_bank_sha256':sha((args.output/'candidates.json').read_bytes()),
              'candidate_count':len(candidates),'world_count':len(checks),'by_family':dict(by_family),
              'checks':'PASS','fact_span_checks':sum(len(c['fact_spans']) for c in candidates),
              'source_bank_sha_after':sha(args.source.read_bytes()),
              'limitations':['No semantic claim is established by string checks alone.','Only API-observed same-model Ccorrect/Tlure pairs enter the observed subset.','All source720 worlds have previous API exposure; this is development.','Round3 not-false wording is an explicit scope-negation intervention and must be tagged separately from ordinary narrative rewrites.']}
    dump(args.output/'generation_audit.json',report)
    samples=[]
    for family in bank['families']:
        for group in (1,3,6):
            w = next(w for w in bank['worlds'] if w['family']==family and w['world_id'].endswith(f'_g{group}_01'))
            cs = [c for c in candidates if c['world_id']==w['world_id']]
            samples.append({'world':w,'control':controls[w['world_id']],'candidates':cs})
    dump(args.output/'semantic_review_samples.json',samples)
    if args.round2_output:
        parent_bank_path=ROOT/'experiments/assets/ct_or_clear_adaptive_20261115/candidates.json'
        parent_raw=parent_bank_path.read_bytes()
        assert sha(parent_raw)=='a8c9e1aa64d048e1a5dac2cbff6fda1a77b7112d487ff9b047c01a71a6ceacc2'
        original=json.loads(parent_raw)
        assert {c['candidate_id']:c['question'] for c in original['candidates'] if c['revision']==1}=={c['candidate_id']:c['question'] for c in candidates if c['revision']==1}
        round2={k:v for k,v in result.items() if k!='candidates'}
        round2['candidates']=[c for c in candidates if c['revision']==2]
        round2['counts']={'worlds':720,'families':12,'candidates':720,'revision':2}
        round2['parent_candidate_bank_sha256']=sha(parent_raw)
        feedback=ROOT/'results/ct_or_clear_adaptive_20261115/search_feedback.json'
        frozen_feedback=args.output/'round1_feedback.json'
        feedback_raw=frozen_feedback.read_bytes() if frozen_feedback.exists() else feedback.read_bytes()
        if not frozen_feedback.exists():
            frozen_feedback.write_bytes(feedback_raw)
        round2['feedback_source']=str(frozen_feedback.relative_to(ROOT)).replace('\\','/')
        round2['feedback_source_sha256']=sha(feedback_raw)
        round2['response_to_feedback']='Round1 majority-correct numeric/source/scope families and only ten new qualified worlds motivate a stronger nonlocal subject-predicate binding intervention. Exact query stays last. R2 originals in the initial draft are superseded before any R2 queries.'
        dump(args.round2_output,round2)
        assert parent_bank_path.read_bytes()==parent_raw
        report['standalone_round2_path']=str(args.round2_output.resolve().relative_to(ROOT))
        report['standalone_round2_sha256']=sha(args.round2_output.read_bytes())
        report['all720_round1_questions_identical']=True
    print(json.dumps(report,ensure_ascii=False))


if __name__ == '__main__':
    main()
