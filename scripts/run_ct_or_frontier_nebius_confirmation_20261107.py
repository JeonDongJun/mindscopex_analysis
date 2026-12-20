"""Independent technical cohort for frozen DeepSeek winners after shared-pool429."""
import copy
import json
from pathlib import Path
from scripts import run_ct_or_frontier_trap_search_20261107 as run


def main():
    source=run.OUT;target=source.with_name('cognitive_traps_frontier_nebius_confirmation_20261107')
    assert not target.exists();target.mkdir()
    model='deepseek/deepseek-v4-pro-0813';plan=run.read(source/'run_plan.json')
    endpoints=run.read(run.ROOT/'_workspace/cognitive_traps_frontier_run_20261107/deepseek_deepseek-v4-pro-0813_endpoints.json')['data']['endpoints']
    plan['endpoints'][model]=next(e for e in endpoints if e['tag']=='nebius/fp8')
    plan['provider_only'][model]='nebius/fp8';plan['concurrency']=2;plan['max_API_calls']=700;plan['budget_USD_cap']=5.
    plan['sources'][Path(__file__).relative_to(run.ROOT).as_posix()]=run.sha(Path(__file__))
    plan['independent_technical_cohort']={'reason':'DeepInfra shared upstream pool overloaded:387explicit429failures across round3/confirmation. No account settings changed.',
        'source_selected_winners_sha256':run.sha(source/'selected_winners_frozen.json'),
        'same_model_ID_and_same_published_FP8_class':True,'no_weight_revision_equivalence_claim':True,
        'scope':'Repeat all35baseline controls and every one of the103originally fixed confirmationworlds, all3pairs each. No selection by prior confirmation outcome; no reuse/mixing of provider responses.',
        'provider_preflight_sha256':run.sha(source/'nebius_route_preflight.json')}
    run.write_json(target/'run_plan.json',plan)
    run.OUT=target
    jobs=run.read(source/'baseline_deepinfra/jobs.json')['jobs']
    for j in jobs:
        j.pop('job_id',None);j['source_stage']='original35controls'
    run.freeze_stage('baseline',jobs,plan['independent_technical_cohort'])
    jobs=run.read(source/'confirmation/jobs.json')['jobs'];jobs=[j for j in jobs if j['model']==model]
    for j in jobs:j.pop('job_id',None)
    assert len(jobs)==618
    run.freeze_stage('confirmation',jobs,plan['independent_technical_cohort'])
    print(json.dumps({'cohort':'Nebius FP8','baseline':35,'confirmation':618,'selection_changed':False}),flush=True)
    run.run('baseline');run.run('confirmation')


if __name__=='__main__':main()
