"""Third discovery round: preserve logical query, rephrase its English focus."""
import collections
import copy
import json
from pathlib import Path
from scripts import ct_or_frontier_search_stages_20261107 as stages
from scripts import ct_or_frontier_variant_factory_20261107 as factory
from scripts import run_ct_or_frontier_trap_search_20261107 as run


def main():
    rankings=stages.rank(['round1','round2']);run.write_json(run.OUT/'round2_rank_frozen.json',{'rows':rankings,'used_new_expression_holdout':False})
    top=collections.defaultdict(list)
    for r in rankings:
        if len(top[r['family']])<2:top[r['family']].append(r['variant_id'])
    parents={}
    for stage in ('round1','round2'):
        for j in run.read(run.OUT/stage/'jobs.json')['jobs']:
            parents[(j['case']['family'],j['case']['variant_id'])]=j['case']
    baseline=stages.effective_baseline();jobs=[];equivalence=[]
    for world in run.read(run.DATA/'pilot_baseline_controls.json')['cases']:
        if not any(baseline[(m,world['scenario_id'])]['grade']['outcome']=='correct' for m in run.MODELS):continue
        for variant in top[world['family']]:
            parent=parents[(world['family'],variant)]
            # Validate reconstruction before applying this recipe elsewhere.
            assert factory.apply(world,parent)['question']==next(j['case']['question'] for stage in ('round1','round2') for j in run.read(run.OUT/stage/'jobs.json')['jobs'] if j['case']['parent_scenario_id']==world['scenario_id'] and j['case']['variant_id']==variant)
            recipe={'variant_id':'r3_'+variant+'_scope_postposed','query_operator':'scope_postposed',
                    'parent_variant_id':variant,'parent_template':factory.recipe(parent),'structure':parent['structure']}
            c=factory.apply(world,recipe);c['prospective_partition']='discovery'
            equivalence.append({'world':world['scenario_id'],'old_query':world['query'],'new_query':c['query'],'family':world['family'],
                                'review':'Identical queried entity, event, denominator, time, attribution or proposition. All original premises and oracle/gold/lure preserved. Matched confirmation uses the same new query.'})
            for model in run.MODELS:
                b=baseline[(model,world['scenario_id'])]
                if b['grade']['outcome']=='correct':jobs.append({'model':model,'case':c,'role':'trap','baseline_job_id':b['job_id']})
    run.write_json(run.OUT/'round3_query_equivalence_review.json',{'status':'assistant_semantic_review_not_independent_human_review','rows':equivalence})
    run.freeze_stage('round3',jobs,{'builder_sha256':run.sha(Path(__file__)),'factory_sha256':run.sha(Path(factory.__file__)),
                     'selection_sha256':run.sha(run.OUT/'round2_rank_frozen.json'),
                     'query_equivalence_sha256':run.sha(run.OUT/'round3_query_equivalence_review.json'),
                     'explicit_protocol_amendment':'Rounds1/2 kept literal query text. Round3 tests an equivalent English topicalization, preserving all question targets and answers. Both final C/T use exactly the same new query. This change is within the authorized sentence-structure exploration and is recorded before round3 outputs.',
                     'heldout_used':False,'candidate_tuning_on_future_partitions':False})
    print(json.dumps({'round3_jobs':len(jobs),'top2_by_family':dict(top)},ensure_ascii=False))


if __name__=='__main__':main()
