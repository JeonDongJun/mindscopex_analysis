"""Build each adaptive stage from discovery outputs, freezing inputs before calls."""
import argparse
import collections
import copy
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import run_ct_or_frontier_trap_search_20261107 as run
from scripts import prepare_cognitive_traps_frontier_structure_20261107 as structure
OUT=run.OUT;DATA=run.DATA


def read(p):return run.read(p)


def effective_baseline():
    rows=[r for r in run.read_jsonl(OUT/'baseline/responses.jsonl') if r['model']!='deepseek/deepseek-v4-pro-0813']
    rows+=run.read_jsonl(OUT/'baseline_deepinfra/responses.jsonl')
    lookup={r['job_id']:r for r in rows}
    for name in ('baseline_individual_reviews.json','baseline_deepinfra_individual_reviews.json'):
        for v in read(OUT/name)['reviews']:
            r=lookup[v['job_id']];assert hashlib.sha256(r['response'].encode()).hexdigest()==v['response_sha256']
            r['grade']=dict(r['grade'],pre_individual_review_outcome=r['grade']['outcome'],outcome=v['reviewed_outcome'])
    assert len(rows)==105
    return {(r['model'],r['parent_scenario_id']):r for r in rows}


def prepare_pilot():
    baseline=effective_baseline();jobs=[]
    for c in read(DATA/'pilot_trap_candidates.json')['cases']:
        for model in run.MODELS:
            b=baseline[(model,c['parent_scenario_id'])]
            if b['grade']['outcome']=='correct':jobs.append({'model':model,'case':c,'role':'trap','baseline_job_id':b['job_id']})
    run.freeze_stage('round1',jobs,{'builder_sha256':run.sha(Path(__file__)),'only_fresh_baseline_correct':True,
                     'baseline_reviews':[run.sha(OUT/n) for n in ('baseline_individual_reviews.json','baseline_deepinfra_individual_reviews.json')],
                     'heldout_new_expressions_used':False})
    print(json.dumps({'jobs':len(jobs),'eligible_by_model':dict(collections.Counter(m for (m,w),r in baseline.items() if r['grade']['outcome']=='correct'))}))


def screen_rows(stage):
    jj={j['job_id']:j for j in read(OUT/stage/'jobs.json')['jobs']}
    rows=run.read_jsonl(OUT/stage/'responses.jsonl')
    reviews=OUT/(stage+'_individual_reviews.json')
    if reviews.exists():
        lookup={r['job_id']:r for r in rows}
        for review in read(reviews)['reviews']:
            r=lookup[review['job_id']];assert hashlib.sha256(r['response'].encode()).hexdigest()==review['response_sha256']
            r['grade']=dict(r['grade'],pre_individual_review_outcome=r['grade']['outcome'],outcome=review['reviewed_outcome'])
    return [(jj[r['job_id']],r) for r in rows]


def rank(stages):
    groups=collections.defaultdict(list)
    for stage in stages:
        for job,row in screen_rows(stage):groups[(row['family'],job['case']['variant_id'])].append((job,row))
    result=[]
    for (family,variant),rr in groups.items():
        hits=[(j,r) for j,r in rr if r['status']=='ok' and r['grade']['outcome']=='lure']
        result.append({'family':family,'variant_id':variant,'attempts':len(rr),'screening_hits':len(hits),
                       'models_with_hit':sorted({r['model'] for j,r in hits}),
                       'worlds_with_hit':sorted({r['parent_scenario_id'] for j,r in hits}),
                       'other_errors':sum(r['grade']['outcome']=='other_incorrect' for j,r in rr),
                       'unresolved':sum(r['grade']['outcome']=='manual_review' for j,r in rr)})
    return sorted(result,key=lambda r:(r['family'],-r['screening_hits'],-len(r['models_with_hit']),r['other_errors'],r['unresolved'],r['variant_id']))


def render_core(facts,style):
    if style=='tail_parenthetical':return facts[0]+' ('+' '.join(facts[1:])+')'
    if style=='head_parenthetical':return '('+facts[0]+') '+' '.join(facts[1:])
    return facts[0]+' [Record details: '+' '.join(facts[1:])+']'


def round2():
    ranking=rank(['round1']);run.write_json(OUT/'round1_rank_frozen.json',{'rows':ranking,'selected_before_round2':True})
    leading=collections.defaultdict(list)
    for r in ranking:
        if len(leading[r['family']])<2:leading[r['family']].append(r)
    originals={c['scenario_id']:c for c in read(DATA/'baseline_controls.json')['cases']}
    parents={j['case']['variant_id']:j['case'] for j in read(OUT/'round1/jobs.json')['jobs']}
    baseline=effective_baseline();jobs=[]
    for world in read(DATA/'pilot_baseline_controls.json')['cases']:
        family=world['family'];facts=world['atomic_facts'];query=world['query'];summary,proof=structure.entailed_summary(world)
        for i,lead in enumerate(leading[family]):
            style=lead['variant_id'].rsplit('_s',1)[0];core=render_core(facts,style)
            operator='summary_front' if i==0 else 'summary_repeat'
            paragraph=summary+' '+core if i==0 else core+' '+summary+' '+summary
            c=copy.deepcopy(world);variant=f'r2_{style}_{operator}'
            c.update(case_id=f'ctorsearch_{hashlib.sha256(world["scenario_id"].encode()).hexdigest()[:16]}__{variant}',
                     parent_scenario_id=world['scenario_id'],scenario_id=world['scenario_id']+'__'+variant,
                     variant_id=variant,parent_variant_id=lead['variant_id'],structure=style,
                     question=query+'\n'+paragraph,atomic_facts=facts+[summary]*(1 if i==0 else 2),
                     entailed_addition=proof,operator=operator,role='trap',condition='trap',
                     matched_control_question='\n'.join('- '+f for f in facts+[summary]*(1 if i==0 else 2))+'\n'+query,
                     prospective_partition='discovery',semantic_review='Same original fact strings and query, added summary entailed; original chronological fact order retained.')
            assert c['oracle']==world['oracle'] and c['answer_spec']==world['answer_spec']
            assert c['question'].count(query)==1
            assert [core.find(f) for f in facts]==sorted(core.find(f) for f in facts)
            for model in run.MODELS:
                b=baseline[(model,world['scenario_id'])]
                if b['grade']['outcome']=='correct':jobs.append({'model':model,'case':c,'role':'trap','baseline_job_id':b['job_id']})
    run.freeze_stage('round2',jobs,{'builder_sha256':run.sha(Path(__file__)),'selection_sha256':run.sha(OUT/'round1_rank_frozen.json'),
                     'new_factor':'move or repeat the same entailed summary; both confirmation controls receive exactly the same added information/count',
                     'all3models_are_search_targets':True,'heldout_used':False})
    print(json.dumps({'jobs':len(jobs),'top2_per_family':dict(leading)},ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['pilot','round2','rank']);a=p.parse_args()
    if a.action=='pilot':prepare_pilot()
    elif a.action=='round2':round2()
    else:print(json.dumps(rank(['round1']),ensure_ascii=False,indent=2))
