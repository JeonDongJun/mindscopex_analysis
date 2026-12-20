"""R7-R9 candidate banks; all prior qualified worlds are immutable inputs."""
from __future__ import annotations
import argparse, collections, copy, hashlib, json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import build_ct_or_clear_adaptive2_candidates_20261115 as D
from scripts.build_ct_or_clear_adaptive2_round5_20261115 import salient_index

OUT = ROOT / 'experiments/assets/ct_or_clear_adaptive3_20261115'
RUN = ROOT / 'results/ct_or_clear_adaptive3_20261115'
BASE = ROOT / 'experiments/assets/ct_or_clear_v041_20261115/dataset.json'
BASE_SHA = '67a7d9fd52cb5658036cf29228d8cff1d46dfcae41057a95f191691ea82201b2'
UNRESOLVED = BASE.parent / 'unresolved_source_worlds.json'
R7_SCOPE = 'It is false that the following assertion fails to hold:\n'


def read(path): return json.loads(Path(path).read_bytes())
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prior_banks():
    return ([ROOT / 'experiments/assets/ct_or_clear_adaptive_20261115' / n
             for n in ['candidates.json', 'candidates_round2.json', 'candidates_round3.json']]
            + [ROOT / 'experiments/assets/ct_or_clear_adaptive2_20261115' / f'candidates_round{n}.json'
               for n in [4, 5, 6]])


def render_round7(w):
    anchor = salient_index(w)
    order = list(reversed([i for i in range(len(w['facts'])) if i != anchor])) + [anchor]
    text = w['query'] + '\n\n'
    spans = []
    for n, index in enumerate(order):
        if n: text += '\n\n'
        text += R7_SCOPE
        fact, method, proof = D.position_independent_fact(w['facts'][index])
        start = len(text); text += fact
        spans.append({'source_fact_index': index, 'fact_role': w['fact_roles'][index],
                      'start': start, 'end': len(text), 'source_fact': w['facts'][index],
                      'rendered_fact': fact, 'transformation': method,
                      'equivalence_argument': proof,
                      'assertion_context': 'individual_false_failure_to_hold'})
    return text, spans, {'start': 0, 'end': len(w['query'])}, order


def main():
    p = argparse.ArgumentParser();p.add_argument('--revision', type=int, default=7);a=p.parse_args()
    assert a.revision == 7, 'Later banks require actual preceding-round feedback and separate implementation'
    assert sha(BASE) == BASE_SHA and sha(D.SOURCE) == D.SOURCE_SHA
    base, source = read(BASE), read(D.SOURCE)
    target = {w['world_id'] for w in read(UNRESOLVED)['worlds']}
    protected = {w['world_id'] for w in base['worlds']}
    assert len(target)==559 and len(protected)==161 and not target & protected
    assert target | protected == {w['world_id'] for w in source['worlds']}
    worlds = [w for w in source['worlds'] if w['world_id'] in target]
    controls = {c['world_id']: c for c in source['cases'] if c['role']=='control' and c['variant']==0 and c['world_id'] in target}
    traps = {c['world_id']: c for c in source['cases'] if c['role']=='trap' and c['variant']==0 and c['world_id'] in target}
    old = collections.defaultdict(set)
    for path in prior_banks():
        for c in read(path)['candidates']:
            if c['world_id'] in target: old[c['world_id']].add(c['question'])
    candidates=[]
    for w in worlds:
        text, spans, qspan, order = render_round7(w)
        assert text[qspan['start']:qspan['end']]==w['query'] and text.count(w['query'])==1
        assert text not in old[w['world_id']] and text not in [controls[w['world_id']]['question'],traps[w['world_id']]['question']]
        assert sorted(s['source_fact_index'] for s in spans)==list(range(len(w['facts'])))
        for s in spans:
            assert text[s['start']:s['end']]==s['rendered_fact']
            assert D.atoms(s['source_fact'])==D.atoms(s['rendered_fact'])
        assert D.atoms(text)==D.atoms(' '.join(w['facts'])+' '+w['query'])
        cid=w['world_id']+'__adaptive_r7_trap'
        candidates.append({'candidate_id':cid,'case_id':cid,'world_id':w['world_id'],'family':w['family'],
            'role':'trap','revision':7,'question':text,'answer_spec':copy.deepcopy(w['answer_spec']),
            'source_control_case_id':controls[w['world_id']]['case_id'],'source_trap_case_id':traps[w['world_id']]['case_id'],
            'source_control_sha256':D.sha(controls[w['world_id']]['question'].encode('utf-8')),
            'source_partition':w['partition'],'partition':'adaptive_development',
            'template_group_id':w['template_group_id'],'context_family_id':w['context_family_id'],
            'heuristic_id':w['heuristic_id'],'operation':w['oracle']['operation'],
            'surface_transformation':'query_first_individual_false_failure_to_hold_assertions',
            'analysis_class':'per_assertion_negative_scope_and_recency_stress',
            'cue_fact_index':w['cue_fact_index'],'surface_salient_fact_index':salient_index(w),
            'source_fact_order':order,'fact_spans':spans,'query_span':qspan,
            'scope_operator':{'text':R7_SCOPE.rstrip(),'formula':'AND_i NOT(NOT(P_i))',
                'equivalence_argument':'For each separately delimited assertion, its failure to hold is false. Thus each original assertion holds. Rule definitions remain declarations, not assertions of universal compliance.'},
            'question_is_final_part':False,'prompt_end_semantics':'last separately scoped source assertion, not query end',
            'semantic_audit':{'status':'mechanical_pass_pending_independent_review','each_source_fact_once':True,
                'query_byte_identical':True,'control_byte_identical':True,'gold_lure_identical':True,
                'numbers_and_mixed_alphanumeric_ids_multiset_identical':True,'new_world_fact_added':False,
                'source_fact_count':len(w['facts']),'human_reviewed':False}})
    bank={'name':'CT-OR Clear additional unresolved-world development','date':'2026-11-15',
        'status':'round7_candidates_not_observed_evidence','source_dataset_sha256':D.SOURCE_SHA,
        'protected_qualified_dataset_sha256':BASE_SHA,'unresolved_source_sha256':sha(UNRESOLVED),
        'previous_candidate_bank_sha256':{p.relative_to(ROOT).as_posix():sha(p) for p in prior_banks()},
        'adaptive_policy':'R7-R9 at most three extra wordings. Exclude all previously qualified161; stop each world at first fresh strict paired qualification; freeze subsequent actual-feedback banks before calls.',
        'interpretation':'Individual denial-of-failure scope, layout and recency change together. Not a single-factor causal test or a demonstrated human System1 mechanism.',
        'families':source['families'],'worlds':copy.deepcopy(worlds),'controls':copy.deepcopy(list(controls.values())),
        'counts':{'worlds':len(worlds),'candidates':len(candidates),'revision':7,'protected_worlds_excluded':161},'candidates':candidates}
    OUT.mkdir(parents=True,exist_ok=True);D.frozen_write(OUT/'candidates_round7.json',bank)
    reps=[];seen=set()
    for w,c in zip(worlds,candidates):
        key=(w['family'],w['context_family_id'])
        if key not in seen:seen.add(key);reps.append({'world':w,'control':controls[w['world_id']],'candidate':c})
    D.frozen_write(OUT/'semantic_review_round7.json',reps)
    audit={'checks':'PASS','candidate_bank':(OUT/'candidates_round7.json').relative_to(ROOT).as_posix(),
        'candidate_bank_sha256':sha(OUT/'candidates_round7.json'),'candidate_count':len(candidates),
        'fact_span_checks':sum(len(c['fact_spans']) for c in candidates),'context_samples':len(reps),
        'by_family':dict(collections.Counter(w['family'] for w in worlds)),
        'source_sha256_after':sha(D.SOURCE),'qualified_sha256_after':sha(BASE)}
    D.frozen_write(OUT/'generation_audit_round7.json',audit)
    print(json.dumps(audit,ensure_ascii=True))

if __name__=='__main__':main()
