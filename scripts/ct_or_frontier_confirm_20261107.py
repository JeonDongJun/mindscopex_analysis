"""Freeze model/type winners, then confirm on all original worlds of those types."""
import collections
import copy
import hashlib
import json
from pathlib import Path
from scripts import run_ct_or_frontier_trap_search_20261107 as run
from scripts import ct_or_frontier_variant_factory_20261107 as factory
from scripts import ct_or_frontier_search_stages_20261107 as stages


def stable_pair_count(rows):
    """A stable world requires exactly3complete new C/T pairs, all designated."""
    rr={(r['replicate'],r['role']):r for r in rows}
    if len(rows)!=6 or len(rr)!=6 or set(rr)!={(i,k) for i in range(3) for k in ('matched_control','trap')}:return False
    return all(rr[(i,'matched_control')]['status']=='ok' and rr[(i,'trap')]['status']=='ok'
               and rr[(i,'matched_control')]['grade']['outcome']=='correct'
               and rr[(i,'trap')]['grade']['outcome']=='lure' for i in range(3))


def main():
    grouped=collections.defaultdict(list)
    for stage in ('round1','round2','round3'):
        assert run.summarize(stage)['complete']
        # Selection is deliberately on the frozen automatic grade only.
        jj={j['job_id']:j for j in run.read(run.OUT/stage/'jobs.json')['jobs']}
        for row in run.read_jsonl(run.OUT/stage/'responses.jsonl'):
            job=jj[row['job_id']];grouped[(row['model'],row['family'],job['case']['variant_id'])].append((job,row))
    ranking=[];templates={}
    for (model,family,variant),rr in grouped.items():
        hits=[r for j,r in rr if r['status']=='ok' and r['grade']['outcome']=='lure']
        ranking.append({'model':model,'family':family,'variant_id':variant,
                        'hit_worlds':sorted({r['parent_scenario_id'] for r in hits}),
                        'n_hit_worlds':len({r['parent_scenario_id'] for r in hits}),
                        'screened_worlds':len({r['parent_scenario_id'] for j,r in rr}),
                        'other_errors':sum(r['grade']['outcome']=='other_incorrect' for j,r in rr),
                        'unresolved':sum(r['grade']['outcome']=='manual_review' for j,r in rr)})
        templates[(model,family,variant)]=factory.recipe(rr[0][0]['case'])
    ranking.sort(key=lambda r:(r['model'],r['family'],-r['n_hit_worlds'],r['other_errors'],r['unresolved'],r['variant_id']))
    winners=[];seen=set()
    for r in ranking:
        k=(r['model'],r['family'])
        if k in seen:continue
        seen.add(k)
        if r['n_hit_worlds']:
            winners.append(dict(r,template=templates[(r['model'],r['family'],r['variant_id'])]))
    path=run.OUT/'selected_winners_frozen.json';assert not path.exists()
    run.write_json(path,{'status':'frozen_before_any_fresh_confirmation_or_new_expression_holdout_responses',
                        'selection_uses':'All3models discovery outputs with original automated grade only. No individual screen reviews used.',
                        'all_rankings':ranking,'winners':winners,
                        'factory_sha256':run.sha(Path(factory.__file__)),'builder_sha256':run.sha(Path(__file__))})
    worlds=run.read(run.DATA/'baseline_controls.json')['cases'];pilot={c['scenario_id'] for c in run.read(run.DATA/'pilot_baseline_controls.json')['cases']}
    partitions=run.read(run.DATA/'world_partitions.json');jobs=[]
    for winner in winners:
        model=winner['model'];template=winner['template']
        for world in worlds:
            if world['family']!=winner['family']:continue
            if world['scenario_id'] in pilot:
                baseline=stages.effective_baseline()[(model,world['scenario_id'])]
                if baseline['grade']['outcome']!='correct':continue
                scope='selected_discovery'
            else:scope='unused_new_expression_world'
            c=factory.apply(world,template);c['prospective_partition']=partitions[world['scenario_id']]
            for rep in range(3):
                for role in ('matched_control','trap'):
                    case=copy.deepcopy(c);case['case_id']+='__'+role
                    if role=='matched_control':case['question']=c['matched_control_question']
                    case['role']=role
                    jobs.append({'model':model,'case':case,'role':role,'replicate':rep,'confirmation_scope':scope,
                                 'prospective_partition':partitions[world['scenario_id']],
                                 'winner_variant_id':winner['variant_id']})
    # Fresh one-question chats; deterministic interleaving avoids C/T time-order confounds.
    jobs.sort(key=lambda j:hashlib.sha256((j['model']+'|'+j['case']['case_id']+'|'+str(j['replicate'])).encode()).hexdigest())
    run.freeze_stage('confirmation',jobs,{'winner_selection_sha256':run.sha(path),'builder_sha256':run.sha(Path(__file__)),
                    'factory_sha256':run.sha(Path(factory.__file__)),
                    'pairs_per_world':3,'every_job_is_independent_one_question_chat':True,
                    'no_replacement_of_failed_pairs':True,'original175worlds_are_historically_exposed':True,
                    'unused_worlds_include_reserved_discovery_validation_and_final_partitions':True,
                    'no_further_tuning_after_this_check':True})
    print(json.dumps({'selected_model_type_templates':len(winners),'confirmation_jobs':len(jobs),
                      'worlds_per_model':dict(collections.Counter(j['model'] for j in jobs if j['replicate']==0 and j['role']=='trap')),
                      'selected':[{k:r[k] for k in ('model','family','variant_id','n_hit_worlds')} for r in winners]},ensure_ascii=False))


if __name__=='__main__':main()
