"""R8 after actual R7 feedback: positive concessive scope, no global falsehood wrapper."""
from __future__ import annotations
import collections,copy,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import build_ct_or_clear_adaptive3_candidates_20261115 as G
from scripts import build_ct_or_clear_adaptive_candidates_20261115 as B

OUT,RUN=G.OUT,G.RUN

def rows(path):return [json.loads(l) for l in path.read_text(encoding='utf-8').splitlines() if l.strip()]

def boundary():
    saved=OUT/'round7_boundary_for_round8.json'
    if saved.exists():return G.read(saved)
    stages={}
    for name in ['revision7','matched7']:
        p=RUN/('stage_'+name);jobs=G.read(p/'jobs.json')['jobs'];actual=rows(p/'responses.jsonl')
        assert {j['job_id'] for j in jobs}=={r['job_id'] for r in actual},name+' incomplete'
        stages[name]={'jobs':len(jobs),'response_records':len(actual),'jobs_sha256':G.sha(p/'jobs.json'),'responses_sha256':G.sha(p/'responses.jsonl')}
    selected=G.read(RUN/'selected_new_evidence.json');assert all(p['revision']==7 and p['strict_TSP'] for p in selected)
    feedback=G.read(RUN/'search_feedback.json');G.D.frozen_write(OUT/'round7_feedback_for_round8.json',feedback)
    value={'source_stages':stages,'selected_pairs':selected,'selected_world_ids':sorted(p['world_id'] for p in selected),
        'feedback_source':'experiments/assets/ct_or_clear_adaptive3_20261115/round7_feedback_for_round8.json',
        'feedback_source_sha256':G.sha(OUT/'round7_feedback_for_round8.json'),
        'response_to_feedback':'R7 actual responses remain mostly correct; designated base-rate and category lures coexist with other answers. R8 removes the repeated false/failure operators and uses a positive concessive account to test background versus outer asserted detail without changing the original task. This is adaptive curation, not an isolated causal estimate or faithful-reasoning claim.'}
    G.D.frozen_write(saved,value);return value

def render(w):
    anchor=G.salient_index(w)
    outer=([i for i,r in enumerate(w['fact_roles']) if r.startswith('membership_')]
           if w['family']=='finite_set_scope' else [anchor])
    assert outer
    background=list(reversed([i for i in range(len(w['facts'])) if i not in outer]));assert background
    text=w['query']+'\n\nAlthough ';spans=[]
    for group,indices in [('concessive_background',background),('positive_outer_assertion',outer)]:
        if group=='positive_outer_assertion':text+=', it is also true that '
        for n,index in enumerate(indices):
            if n:text+=' and '
            fact,method,proof=G.D.position_independent_fact(w['facts'][index]);fact=B.clause(fact)
            start=len(text);text+=fact
            spans.append({'source_fact_index':index,'fact_role':w['fact_roles'][index],'start':start,'end':len(text),
                'source_fact':w['facts'][index],'rendered_fact':fact,'transformation':method+'+assertive_clause_conjunction',
                'equivalence_argument':proof+' Initial common-word case and terminal punctuation are adjusted; source sentence boundaries and semicolons are explicit conjunctions. Although P, Q asserts both P and Q.',
                'assertion_context':group})
    text+='.'
    return text,spans,{'start':0,'end':len(w['query'])},background+outer,outer

def main():
    assert G.sha(G.BASE)==G.BASE_SHA and G.sha(G.D.SOURCE)==G.D.SOURCE_SHA
    previous=OUT/'candidates_round7.json';before_sha=G.sha(previous);prior=boundary()
    source=G.read(G.D.SOURCE);initial={w['world_id'] for w in G.read(G.UNRESOLVED)['worlds']}
    hit=set(prior['selected_world_ids']);assert hit<=initial
    ids=initial-hit;worlds=[w for w in source['worlds'] if w['world_id'] in ids]
    controls={c['world_id']:c for c in source['cases'] if c['variant']==0 and c['role']=='control' and c['world_id'] in ids}
    old={c['world_id']:c for c in G.read(previous)['candidates']};candidates=[]
    for w in worlds:
        text,spans,qspan,order,outer=render(w)
        assert text.count(w['query'])==1 and text[:qspan['end']]==w['query']
        assert G.D.atoms(text)==G.D.atoms(' '.join(w['facts'])+' '+w['query'])
        assert sorted(s['source_fact_index'] for s in spans)==list(range(len(w['facts'])))
        for s in spans:
            assert text[s['start']:s['end']]==s['rendered_fact']
            assert G.D.atoms(s['source_fact'])==G.D.atoms(s['rendered_fact'])
        c=copy.deepcopy(old[w['world_id']]);cid=w['world_id']+'__adaptive_r8_trap'
        c.update(candidate_id=cid,case_id=cid,revision=8,question=text,fact_spans=spans,query_span=qspan,
            source_fact_order=order,surface_salient_fact_indices=outer,
            surface_transformation='query_first_positive_concessive_background_and_asserted_detail',
            analysis_class='positive_concessive_information_structure',
            scope_operator={'formula':'AND(background) AND AND(outer)','text':'Although P, it is also true that Q',
                'equivalence_argument':'The concessive construction asserts all original clauses. It does not retract the background or say that the outer assertion is an answer. No new world premise is added.'},
            draft_status='ready_for_independent_semantic_review',prompt_end_semantics='last positive source assertion; not query end')
        assert c['answer_spec']==w['answer_spec']==controls[w['world_id']]['answer_spec'] and text!=old[w['world_id']]['question']
        candidates.append(c)
    bank={'name':'CT-OR Clear R8 after actual R7 responses','date':'2026-11-15','status':'round8_candidates_not_observed_evidence',
        'source_dataset_sha256':G.D.SOURCE_SHA,'protected_qualified_dataset_sha256':G.BASE_SHA,
        'previous_round_bank_sha256':before_sha,'feedback_boundary_sha256':G.sha(OUT/'round7_boundary_for_round8.json'),
        'feedback_source':prior['feedback_source'],'feedback_source_sha256':prior['feedback_source_sha256'],
        'response_to_feedback':prior['response_to_feedback'],'previous161_excluded':True,'newly_qualified_excluded':sorted(hit),
        'families':source['families'],'worlds':copy.deepcopy(worlds),'controls':copy.deepcopy(list(controls.values())),
        'counts':{'worlds':len(worlds),'candidates':len(candidates),'revision':8},'candidates':candidates}
    G.D.frozen_write(OUT/'candidates_round8.json',bank)
    seen=set();reps=[]
    for w,c in zip(worlds,candidates):
        key=(w['family'],w['context_family_id'])
        if key not in seen:seen.add(key);reps.append({'world':w,'control':controls[w['world_id']],'candidate':c})
    G.D.frozen_write(OUT/'semantic_review_round8.json',reps)
    audit={'checks':'PASS','candidate_bank':(OUT/'candidates_round8.json').relative_to(ROOT).as_posix(),
        'candidate_bank_sha256':G.sha(OUT/'candidates_round8.json'),'candidate_count':len(candidates),
        'fact_span_checks':sum(len(c['fact_spans']) for c in candidates),'context_samples':len(reps),
        'by_family':dict(collections.Counter(w['family'] for w in worlds)),'new_R7_worlds_excluded':len(hit),
        'protected_base_sha256':G.sha(G.BASE),'previous_bank_sha256_after':G.sha(previous)}
    assert audit['previous_bank_sha256_after']==before_sha
    G.D.frozen_write(OUT/'generation_audit_round8.json',audit);print(json.dumps(audit,ensure_ascii=True))

if __name__=='__main__':main()
