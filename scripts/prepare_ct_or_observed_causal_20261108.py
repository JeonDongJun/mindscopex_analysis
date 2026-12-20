"""Freeze native revalidation, discovery/evaluation splits and intervention scope."""
import collections
import copy
import hashlib
import json
from pathlib import Path
import zipfile
from scripts import ct_or_observed_qwen_20261108 as q
from scripts import ct_or_observed_dataset_20261108 as d

ROOT=d.ROOT;OUT=ROOT/'results/ct_or_observed_causal_20261108'
KEYS={'2b':'Qwen/Qwen3.5-2B','9b':'qwen/qwen3.5-9b','27b':'qwen/qwen3.5-27b','35ba3b':'qwen/qwen3.5-35b-a3b'}


def main():
    OUT.mkdir(exist_ok=True);assert not (OUT/'plan.json').exists()
    current=d.read(ROOT/'experiments/datasets/ct_or_frontier_observed_current.json')
    assert d.sha(ROOT/current['dataset_path'])==current['dataset_sha256']
    raw=d.read(q.OUT/'report/TSP_pairs.json')['pairs'];cases=d.read(q.OUT/'fixed_eval_cases.json')['cases']
    byworld=collections.defaultdict(dict)
    for c in cases:byworld[c['scenario_id']][c['role']]=c
    original=d.original_worlds()
    cfpath=ROOT/'experiments/assets/cognitive_traps_open_response_v2_30_20261103/en/core.json'
    oldcases=d.read(cfpath)['cases']
    cfs={c['scenario_id']:c for c in oldcases if c['condition']=='counterfactual_clean'}
    oldclean={c['scenario_id']:c for c in oldcases if c['condition']=='clean'}
    cohorts={};panels=[]
    for key,model in KEYS.items():
        ids={p['parent_world_id']for p in raw if p['model']==model};families=collections.defaultdict(list)
        for wid in ids:families[byworld[wid]['trap']['family']].append(wid)
        split={}
        for family,ww in families.items():
            ordered=sorted(ww,key=lambda w:d.textsha('ct-causal-1108|'+key+'|'+w))
            if len(ordered)==1:split[ordered[0]]='exploratory_only'
            else:
                for i,w in enumerate(ordered):split[w]='discovery'if i%2==0 else 'evaluation'
        cohort=[]
        for wid in sorted(ids):
            w=original[wid];cf=cfs.get(wid);checked=False;reason=None
            if cf:
                if 'counterfactual_edit'in w:
                    expected=copy.deepcopy(w['oracle']);edit=w['counterfactual_edit']
                    expected[edit['section']][edit['field']]=copy.deepcopy(edit['after'])
                    counterpart_ok=expected==cf['oracle']
                else:
                    # Retained v1 worlds have a stored authored counterpart,
                    # but no separately serialized edit operator.
                    counterpart_ok=wid in oldclean and oldclean[wid]['oracle']==w['oracle'] and cf['oracle']!=w['oracle']
                checked=(counterpart_ok and cf['answer_spec']['gold']['canonical']==w['answer_spec']['lure']['canonical'])
                if not checked:reason='Stored counterfactual differs from explicit source-world edit or lure-as-gold check.'
            else:reason='No stored counterfactual.'
            cc=[]
            for role in ('control','trap'):
                c=copy.deepcopy(byworld[wid][role]);c.update(model_key=key,analysis_split=split[wid]);cc.append(c)
            if checked:
                c=copy.deepcopy(cf);c.update(role='counterfactual',model_key=key,analysis_split=split[wid],parent_world_id=wid)
                c['case_id']='ctorCausalCF_'+d.textsha(wid)[:16];cc.append(c)
            panels.extend(cc)
            cohort.append({'world_id':wid,'family':w['family'],'analysis_split':split[wid],
                'previous_model':model,'counterfactual_validated':checked,'counterfactual_exclusion_reason':reason,
                'case_ids':{c['role']:c['case_id']for c in cc}})
        cohorts[key]=cohort
    old=d.read(ROOT/'results/cognitive_traps_four_model_transfer_20261103/frozen_plan.json')['models']
    worker=ROOT/'experiments/jobs/ct_or_observed_causal_20261108.py'
    source_names=set(d.read(q.OUT/'run_plan.json')['sources'])|{'scripts/ct_or_observed_dataset_20261108.py'}
    # Bundle only executor/grader imports and immutable input records, no secrets.
    d.dump(OUT/'cases.json',{'cases':panels});d.dump(OUT/'cohorts.json',cohorts)
    plan={'experiment_id':OUT.name,'client_date':'2026-11-08','dataset_version':'1.1.0',
        'dataset_sha256':current['dataset_sha256'],'source_TSP_pairs_sha256':d.sha(q.OUT/'report/TSP_pairs.json'),
        'model_order':['27b','9b','2b','35ba3b'],'models':old,'system':q.engine.SYSTEM,
        'worker_sha256':d.sha(worker),'source_sha256':{n:d.sha(ROOT/n)for n in source_names},
        'cases_sha256':d.sha(OUT/'cases.json'),'cohorts_sha256':d.sha(OUT/'cohorts.json'),
        'software':{'transformers':'5.21.0'},'native':{'dtype':'bfloat16','quantized':False,'CPU_offload':False,
            'attn_implementation':'sdpa','TF32':False,'batch_size':1,'do_sample':False,'seed':42,'enable_thinking':False,'max_new_tokens':64},
        'source_model_TSP_counts':{k:len(v)for k,v in cohorts.items()},'baseline_inputs':len(panels),
        'native_revalidation':'Prior TSP cohorts only. Re-generate control/trap/validated stored counterfactual in pinned native BF16. Only currently correct-control/designated-lure pairs qualify for intervention success.',
        'split':'Before any new activation: hash-ordered alternating discovery/evaluation within model/family. Singleton families exploratory only; no heldout claim.',
        'capture':'Every decoder layer, prompt_end and user_end, post-block residual, raw BF16 bits.',
        'layer_scan':'Every layer and both anchors on at most3hash-first currently TSP discovery worlds/family. One-token gold-vs-lure alias-set logit margin, not full-answer correctness. No evaluation-world states used to select sites.',
        'sites_per_family':2,'probe_discovery_cap':3,'min_discovery_for_steering':2,
        'steering_budget_fractions':[.03,.10,.30],'random_seeds':[1108,2108,3108],
        'patch_selection':'Select two sites by mean discovery gold-vs-lure logit improvement. Select final patch site by discovery full-answer correction count; tie lower control/state perturbation, then fixed order.',
        'steering_selection':'Mean clean-minus-trap vector from other discovery TSP worlds, normalize. Discovery readout uses leave-one-world-out. Select site and budget on discovery full-answer correction minus control damage minus counterfactual damage. Evaluate the frozen best candidate even if training net benefit is nonpositive, explicitly flagging that limitation. Evaluation never changes the selected site/strength/direction.',
        'counterfactual':'Use existing English counterfactual-clean iff its oracle matches the published source-world edit (or its stored source-clean oracle exactly matches a retained v1 world) and its gold is the original designated lure. Baseline-correct counterfactuals measure answer-bias damage.',
        'validation_conditions':['identity','same_case_control_patch','other_discovery_control_patch','same_case_counterfactual_patch',
            'reverse_trap_to_control_patch','patch_random_norm3','positive_type_steering','negative_type_steering','steer_random_norm3'],
        'success':'Full short-answer gold, with control gold retained; stricter specificity additionally requires every available baseline-correct CF to remain gold. Other wrong/manual/truncated answers are not correction.',
        'limitations':['Response-conditioned adaptive dataset, no novel-template holdout.','Oracle patch uses the target control; it is not a deployable correction policy.',
            'Residual directions are not SAE features. No SAE-specific causal attribution claimed.','API-selected TSP may not reproduce in native BF16; non-reproduced cases excluded, explicitly counted.',
            'First-token site screen can miss later-token effects; selected-site generation is not an exhaustive free-generation layer sweep.'],
        'max_generated_answers_per_model':5000,'intervention_scope':'One post-block token, prefill only; decoding states are not directly edited.',
        'evaluation_locked_before_capture':True,'all_old_releases_and_experiments_unchanged':True}
    d.dump(OUT/'plan.json',plan)
    with zipfile.ZipFile(OUT/'bundle.zip','x',compression=zipfile.ZIP_DEFLATED)as z:
        z.write(worker,'worker.py')
        for n in ('plan.json','cases.json','cohorts.json'):z.write(OUT/n,n)
        for n in source_names:z.write(ROOT/n,n)
    h=d.sha(OUT/'bundle.zip');d.dump(OUT/'bundle_manifest.json',{'sha256':h,'bytes':(OUT/'bundle.zip').stat().st_size})
    start="""from pathlib import Path
import zipfile,subprocess,sys,hashlib,json
p=Path('/content/ctor_causal_bundle.zip');assert hashlib.sha256(p.read_bytes()).hexdigest()==BUNDLE_SHA
r=Path('/content/ctor_causal_20261108');assert not r.exists();r.mkdir()
with zipfile.ZipFile(p)as z:
 assert all(not n.startswith('/')and '..'not in Path(n).parts for n in z.namelist())
 z.extractall(r)
f=(r/'worker.log').open('w')
p=subprocess.Popen([sys.executable,str(r/'worker.py')],cwd=r,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
print(json.dumps({'started':True,'pid':p.pid,'root':str(r)}))
""".replace('BUNDLE_SHA',repr(h))
    (OUT/'start.py').write_text(start,encoding='utf-8')
    (OUT/'status.py').write_text("from pathlib import Path\nr=Path('/content/ctor_causal_20261108')\nfor n in ('status.json','error.json','complete.json'):\n p=r/n\n if p.exists():print(n,p.read_text())\n",encoding='utf-8')
    (OUT/'pack.py').write_text("from pathlib import Path\nimport zipfile,json\nr=Path('/content/ctor_causal_20261108')\nassert (r/'complete.json').exists()or(r/'error.json').exists()\nwith zipfile.ZipFile('/content/ctor_causal_results.zip','w',compression=zipfile.ZIP_DEFLATED)as z:\n for p in r.rglob('*'):\n  if p.is_file()and'pinned_models'not in p.parts:z.write(p,p.relative_to(r).as_posix())\nprint('packed')\n",encoding='utf-8')
    print(json.dumps({'source_TSP_counts':plan['source_model_TSP_counts'],'baseline_inputs':len(panels),
        'CF_supported':{k:sum(w['counterfactual_validated']for w in v)for k,v in cohorts.items()},'bundle_sha256':h}))


if __name__=='__main__':main()
