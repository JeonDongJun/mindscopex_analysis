"""Final R9: equivalent local predicates in separate denial scopes, query last."""
from __future__ import annotations
import collections,copy,json,re,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import build_ct_or_clear_adaptive3_candidates_20261115 as G
from scripts import build_ct_or_clear_adaptive_candidates_20261115 as B

OUT,RUN=G.OUT,G.RUN

def rows(p):return [json.loads(l) for l in p.read_text(encoding='utf-8').splitlines() if l.strip()]

def boundary():
    target=OUT/'round8_boundary_for_round9.json'
    if target.exists():return G.read(target)
    stages={}
    for name in ['revision8','matched8']:
        p=RUN/('stage_'+name);jobs=G.read(p/'jobs.json')['jobs'];actual=rows(p/'responses.jsonl')
        assert {j['job_id'] for j in jobs}=={r['job_id'] for r in actual},name+' incomplete'
        stages[name]={'jobs':len(jobs),'response_records':len(actual),'jobs_sha256':G.sha(p/'jobs.json'),'responses_sha256':G.sha(p/'responses.jsonl')}
    selected=G.read(RUN/'selected_new_evidence.json');assert all(p['revision'] in [7,8] and p['strict_TSP'] for p in selected)
    G.D.frozen_write(OUT/'round8_feedback_for_round9.json',G.read(RUN/'search_feedback.json'))
    v={'source_stages':stages,'selected_pairs':selected,'selected_world_ids':sorted(p['world_id'] for p in selected),
        'feedback_source':'experiments/assets/ct_or_clear_adaptive3_20261115/round8_feedback_for_round9.json',
        'feedback_source_sha256':G.sha(OUT/'round8_feedback_for_round9.json'),
        'response_to_feedback':'R7 and R8 actual outputs show designated lures in several families, including a new actor-attribution case under positive concession, but most remaining numeric and set questions are answered correctly. R9 is the last edit: it returns to individually delimited denial-of-failure scopes, places the original query last, and uses explicitly equivalent comparison/current-base/membership predicates to vary local binding. All prior positive worlds remain excluded.'}
    G.D.frozen_write(target,v);return v

def rewrite(w,index):
    source=w['facts'][index];role=w['fact_roles'][index]
    if w['family']=='sequential_percentage' and 'percentage_current_base' in role:
        m=re.fullmatch(r'(First|Second), the (.+) (increases|decreases) by (\d+)% of its value immediately before that (first|second) change\.',source)
        assert m,source
        _,subject,verb,value,ordinal=m.groups()
        if verb=='increases':
            text=f'For the {subject}, its value immediately after the {ordinal} change exceeds its value immediately before that change by {value}% of the latter value.'
        else:
            text=f'For the {subject}, its value immediately before the {ordinal} change exceeds its value immediately after that change by {value}% of the former value.'
        return text,'before_after_comparative_preserve_percentage_base','The ordinal, sign, percentage and pre-change base are unchanged. Increase means after exceeds before by p% of before; decrease means before exceeds after by p% of before. Former/latter refer to the explicitly ordered before/after values.'
    if w['family']=='finite_set_scope' and role.startswith('membership_'):
        m=re.fullmatch(r'Group (\w+) contains exactly (.+)\.',source);assert m,source
        text=f'No ID is in Group {m[1]} unless it is in the following list, and every ID in that list is in the group: {m[2]}.'
        return text,'membership_biconditional_unless_and_all_listed','No outside ID belongs and every listed ID belongs, exactly the original membership set. This explicitly preserves both directions; no universe member is added or dropped.'
    text,method,proof=B.rewrite_fact(w,index,3)
    # The older lexical equivalents are immutable construction dependencies.
    text,_,deixis=G.D.position_independent_fact(text)
    return text+'.',method+'+terminal_sentence',proof+' '+deixis

def render(w):
    anchor=G.salient_index(w)
    order=list(reversed([i for i in range(len(w['facts'])) if i!=anchor]))+[anchor]
    text='';spans=[]
    for n,index in enumerate(order):
        if n:text+='\n\n'
        text+=G.R7_SCOPE
        fact,method,proof=rewrite(w,index);start=len(text);text+=fact
        spans.append({'source_fact_index':index,'fact_role':w['fact_roles'][index],
            'start':start,'end':len(text),'source_fact':w['facts'][index],'rendered_fact':fact,
            'transformation':method,'equivalence_argument':proof,'assertion_context':'individual_false_failure_to_hold'})
    text+='\n\n';start=len(text);text+=w['query']
    return text,spans,{'start':start,'end':len(text)},order

def main():
    assert G.sha(G.BASE)==G.BASE_SHA and G.sha(G.D.SOURCE)==G.D.SOURCE_SHA
    previous=OUT/'candidates_round8.json';previous_sha=G.sha(previous);prior=boundary();source=G.read(G.D.SOURCE)
    initial={w['world_id'] for w in G.read(G.UNRESOLVED)['worlds']};hit=set(prior['selected_world_ids']);assert hit<=initial
    ids=initial-hit;worlds=[w for w in source['worlds'] if w['world_id'] in ids]
    controls={c['world_id']:c for c in source['cases'] if c['variant']==0 and c['role']=='control' and c['world_id'] in ids}
    old={c['world_id']:c for c in G.read(previous)['candidates']}
    historical=collections.defaultdict(set)
    for path in G.prior_banks()+[OUT/'candidates_round7.json',previous]:
        for c in G.read(path)['candidates']:
            if c['world_id'] in ids:historical[c['world_id']].add(c['question'])
    candidates=[]
    for w in worlds:
        text,spans,qspan,order=render(w)
        assert text.count(w['query'])==1 and text.endswith(w['query'])
        assert text[qspan['start']:qspan['end']]==w['query']
        assert G.D.atoms(text)==G.D.atoms(' '.join(w['facts'])+' '+w['query'])
        assert text not in historical[w['world_id']]
        assert sorted(s['source_fact_index'] for s in spans)==list(range(len(w['facts'])))
        for s in spans:
            assert text[s['start']:s['end']]==s['rendered_fact']
            assert G.D.atoms(s['source_fact'])==G.D.atoms(s['rendered_fact'])
        c=copy.deepcopy(old[w['world_id']]);cid=w['world_id']+'__adaptive_r9_trap'
        c.update(candidate_id=cid,case_id=cid,revision=9,question=text,fact_spans=spans,query_span=qspan,
            source_fact_order=order,surface_salient_fact_index=G.salient_index(w),
            surface_transformation='equivalent_predicates_individual_denial_query_last',
            analysis_class='local_logical_binding_and_denial_query_last',
            scope_operator={'text':G.R7_SCOPE.rstrip(),'formula':'AND_i NOT(NOT(equivalent(P_i)))',
                'equivalence_argument':'Each local predicate is equivalent to its source assertion. Its failure is asserted false; all original assertions hold. The same query is last and rule definitions remain declarations.'},
            question_is_final_part=True,prompt_end_semantics='unchanged final query boundary',draft_status='ready_for_independent_semantic_review')
        c.pop('surface_salient_fact_indices',None)
        assert c['answer_spec']==w['answer_spec']==controls[w['world_id']]['answer_spec']
        candidates.append(c)
    bank={'name':'CT-OR Clear last R9 wording after observed R8 feedback','date':'2026-11-15','status':'round9_candidates_not_observed_evidence',
        'source_dataset_sha256':G.D.SOURCE_SHA,'protected_qualified_dataset_sha256':G.BASE_SHA,
        'previous_round_bank_sha256':previous_sha,'feedback_boundary_sha256':G.sha(OUT/'round8_boundary_for_round9.json'),
        'feedback_source':prior['feedback_source'],'feedback_source_sha256':prior['feedback_source_sha256'],
        'response_to_feedback':prior['response_to_feedback'],'previous161_excluded':True,'previous_new_TSP_excluded':sorted(hit),
        'families':source['families'],'worlds':copy.deepcopy(worlds),'controls':copy.deepcopy(list(controls.values())),
        'counts':{'worlds':len(worlds),'candidates':len(candidates),'revision':9},'candidates':candidates}
    G.D.frozen_write(OUT/'candidates_round9.json',bank)
    seen=set();reps=[]
    for w,c in zip(worlds,candidates):
        key=(w['family'],w['context_family_id'])
        if key not in seen:seen.add(key);reps.append({'world':w,'control':controls[w['world_id']],'candidate':c})
    G.D.frozen_write(OUT/'semantic_review_round9.json',reps)
    audit={'checks':'PASS','candidate_bank':(OUT/'candidates_round9.json').relative_to(ROOT).as_posix(),
        'candidate_bank_sha256':G.sha(OUT/'candidates_round9.json'),'candidate_count':len(candidates),
        'fact_span_checks':sum(len(c['fact_spans']) for c in candidates),'context_samples':len(reps),
        'by_family':dict(collections.Counter(w['family'] for w in worlds)),
        'source161_sha256':G.sha(G.BASE),'previous_bank_sha256_after':G.sha(previous),'previous_new_TSP_excluded':len(hit)}
    assert audit['previous_bank_sha256_after']==previous_sha
    G.D.frozen_write(OUT/'generation_audit_round9.json',audit);print(json.dumps(audit,ensure_ascii=True))

if __name__=='__main__':main()
