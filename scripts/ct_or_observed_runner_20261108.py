"""New bounded API run, with per-model2concurrency and shared429cooldown."""
import argparse
import copy
import json
from pathlib import Path
import threading
import time
import urllib.error
from scripts import run_ct_or_frontier_trap_search_20261107 as engine
from scripts import review_ct_or_frontier_trap_search_20261107 as semantics
from scripts import ct_or_observed_dataset_20261108 as dataset

ROOT=engine.ROOT;OUT=dataset.RUN
ORIGINAL_GRADE=engine.grade;ORIGINAL_HTTP=engine.http_json
LOCK=threading.Lock();NEXT={};LIMIT={m:threading.Semaphore(2) for m in engine.MODELS}


def grade(case,text,finish,evidence):
    g=ORIGINAL_GRADE(case,text,finish,evidence)
    if g['outcome']=='manual_review':
        reviewed=semantics.review(case,text)
        if reviewed:
            outcome,reason=reviewed
            return dict(g,pre_semantic_outcome=g['outcome'],outcome=outcome,
                        frozen_semantic_review={'outcome':outcome,'reason':reason,'source_sha256':engine.sha(Path(semantics.__file__))})
    return g


def http(url,**kwargs):
    model=(kwargs.get('payload') or {}).get('model')
    if model not in LIMIT:return ORIGINAL_HTTP(url,**kwargs)
    with LIMIT[model]:
        with LOCK:delay=max(0,NEXT.get(model,0)-time.monotonic())
        if delay:time.sleep(min(delay,35))
        try:return ORIGINAL_HTTP(url,**kwargs)
        except urllib.error.HTTPError as exc:
            if exc.code==429:
                with LOCK:NEXT[model]=time.monotonic()+30
            # Preserve noncredential provider diagnostics. The engine logs the
            # attempt and retries explicit429only; no unknown-result replay.
            try:
                body=json.loads(exc.read().decode());error=body.get('error',{});metadata=error.get('metadata',{})
                engine.append_jsonl(OUT/'provider_diagnostics.jsonl',{'utc':engine.utc_now(),'model':model,'HTTP':exc.code,
                    'message':error.get('message'),'provider_name':metadata.get('provider_name'),
                    'provider_error_code':metadata.get('provider_error_code'),'limit_source':metadata.get('limit_source')})
            except Exception:pass
            raise


def bind():
    engine.OUT=OUT;engine.grade=grade;engine.http_json=http


def prepare():
    assert not (OUT/'run_plan.json').exists()
    work=ROOT/'_workspace/cognitive_traps_observed_expansion_20261108';catalog=engine.read(work/'catalog.json')
    metadata={m:next(v for v in catalog['data'] if v['id']==m) for m in engine.MODELS};endpoints={};only={}
    for m in engine.MODELS:
        assert not metadata[m]['reasoning']['mandatory'] and 'none' in metadata[m]['reasoning']['supported_efforts']
        tag='nebius/fp8' if m.startswith('deepseek/') else 'openai';only[m]=tag
        endpoints[m]=next(e for e in engine.read(work/(m.replace('/','_')+'_endpoints.json'))['data']['endpoints'] if e['tag']==tag)
        assert endpoints[m]['status']==0
    sources=engine.frozen_sources()+[Path(__file__),Path(semantics.__file__),Path(dataset.__file__)]
    plan={'client_date':'2026-11-08','protocol_id':'CT-OR-observed-once-expansion-v1','prepared_utc':engine.utc_now(),
          'models':engine.MODELS,'metadata':metadata,'endpoints':endpoints,'catalog_sha256':engine.sha(work/'catalog.json'),
          'system':engine.SYSTEM,'request':{'reasoning':{'enabled':False,'effort':'none'},'max_tokens':64,
               'provider':{'require_parameters':True,'allow_fallbacks':False}},
          'provider_only':only,'ignore_provider_variants':['openai/flex','openai/fast'],
          'sources':{p.relative_to(ROOT).as_posix():engine.sha(p) for p in sources},
          'concurrency':6,'per_model_concurrency':2,'budget_USD_cap':10.,'max_API_calls':6000,
          'initial_observed_worlds':76,'initial_no_observation_worlds':99,'original_world_pool':175,
          'initial_snapshot_sha256':engine.sha(dataset.DATA/'initial_snapshot/summary.json'),
          'sampling':'Provider defaults, no temperature or seed specified; each request is an independent one-question chat.',
          'stages':'Fresh clear baseline for all175worlds in3models. Up to3adaptive rounds on currently unobserved worlds,2candidate wordings each. Test traps only after original baseline is correct; for any designated lure, test the exact matched-information control once. Stop revising a world after a qualifying observed pair.',
          'transport':'Explicit429only retried up to3attempts with additional30second shared cooldown. At most2concurrent requests/model. Unknown-result transport failures preserved and not automatically resent.',
          'success':'One valid OFF designated-lure response and a correct control from the same model/provider. Same complete facts/query/additions in new matched pairs. No invented successes; no guarantee that everyworld can be made to fail.',
          'grading':'Existing source and explicit semantic rules frozen before new outputs. Both prior and reviewed grades retained. BareFalse/Supported remain unresolved; APIerrors/empty/truncated/thinking-tag answers are not lure evidence.',
          'no_pristine_holdout_claim':'All175parents are known/adaptive source material. This run intentionally curates an observed challenge set, not a population failure-rate estimate.',
          'all_old_versions_unchanged':True}
    engine.write_json(OUT/'run_plan.json',plan)
    jobs=[]
    for c in dataset.original_worlds().values():
        # Standard clear rendering from original fact strings and original query.
        c=copy.deepcopy(c);c['question']='\n'.join('- '+f for f in c['atomic_facts'])+'\n'+c['query'];c['parent_scenario_id']=c['scenario_id']
        c['case_id']='ctorObs8_baseline_'+dataset.textsha(c['scenario_id'])[:16]
        for model in engine.MODELS:jobs.append({'model':model,'case':c,'role':'baseline'})
    engine.freeze_stage('baseline',jobs,{'scope':'All175original worlds, all3models, fresh clear control; no historical-response reuse.'})
    print(json.dumps({'baseline_jobs':len(jobs),'initial_dataset_worlds':76,'unobserved_targets':99}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run','summarize']);p.add_argument('--stage');a=p.parse_args();bind()
    if a.action=='prepare':prepare()
    elif a.action=='run':engine.run(a.stage)
    else:engine.summarize(a.stage)
