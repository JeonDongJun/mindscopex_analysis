"""Freeze descriptive TSP cohorts and outcome-independent SAE choices before steering."""
from __future__ import annotations
import csv
import hashlib
import json
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import cognitive_traps_9b_rewrite_score_20261103 as grader
from scripts import review_cognitive_traps_four_model_transfer_20261103 as secondary

WORK=ROOT/'_workspace/cognitive_traps_tsp_steering_20261104'
OUT=ROOT/'results/cognitive_traps_tsp_steering_20261104'
OLD=ROOT/'results/cognitive_traps_type_features_20261103'
TRANSFER=ROOT/'results/cognitive_traps_four_model_transfer_20261103'
MODELS=('2b','9b','27b','35ba3b')

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def grade(case,row):
    g=grader.grade(case,row['score_text'],row['generated_ids'],row['generation_stop_ids'])
    reviewed=secondary.review(case,dict(row,outcome=g['outcome'],semantic_review=g['semantic_review']))
    if reviewed:g['outcome']=reviewed['outcome'];g['secondary_review']=reviewed
    return g

def final_possible_outcomes(grade):
    """A resolved secondary grade cannot retain ambiguity from its earlier review."""
    if grade['outcome']=='manual_review':
        return grade.get('semantic_review',{}).get('possible_outcomes',['manual_review'])
    return [grade['outcome']]

def main():
    WORK.mkdir(exist_ok=True);OUT.mkdir(exist_ok=True)
    source=WORK/'source';source.mkdir(exist_ok=True)
    if (source/'plan.json').exists():raise ValueError('Frozen experiment already exists')
    core_path=ROOT/'experiments/assets/cognitive_traps_open_response_v2_30_20261103/en/core.json'
    data=load(core_path);cases={c['case_id']:c for c in data['cases']}
    taxonomy=load(core_path.parents[1]/'taxonomy.json')['types']
    by_world=defaultdict(dict)
    for c in cases.values():by_world[c['scenario_id']][c['condition']]=c
    core_results={};cohorts={m:[] for m in MODELS};baseline_sources={m:{} for m in MODELS}
    for m in MODELS:
        raw=OLD/'runs'/m/'behavior.jsonl'
        rows={r['case_id']:r for r in map(json.loads,raw.read_text().splitlines())}
        assert len(rows)==1440 and sha(raw)==load(raw.parent/'completion.json')['behavior_sha256']
        grades={cid:grade(cases[cid],r) for cid,r in rows.items()}
        counts=Counter();pairs=[];unknown=[];general=[];cf=[]
        for world,cc in by_world.items():
            a,b=cc['trap'],cc['clean'];ga,gb=grades[a['case_id']],grades[b['case_id']]
            counts['control_correct']+=gb['outcome']=='correct'
            if ga['outcome']=='lure' and gb['outcome']=='correct':
                pairs.append(world)
                cohorts[m].append({'dataset':'core360','scenario_id':world,'family':a['family'],
                    'cases':[dict(a,intervention_role='trap'),dict(b,intervention_role='control')]})
                for c in (a,b):baseline_sources[m][c['case_id']]=rows[c['case_id']]
            if ga['outcome'] in ('lure','other_incorrect') and gb['outcome']=='correct':general.append(world)
            poss_a=final_possible_outcomes(ga)
            poss_b=final_possible_outcomes(gb)
            if ('lure' in poss_a and 'correct' in poss_b) and world not in pairs:unknown.append(world)
            a,b=cc['counterfactual'],cc['counterfactual_clean']
            if grades[a['case_id']]['outcome']=='lure' and grades[b['case_id']]['outcome']=='correct':cf.append(world)
        core_results[m]={'n_worlds':360,'control_correct':counts['control_correct'],'TSP_worlds':pairs,
            'n_TSP':len(pairs),'TSP_families':dict(Counter(by_world[w]['trap']['family'] for w in pairs)),
            'additional_possible_TSP_worlds':unknown,'n_any_incorrect_control_correct':len(general),
            'counterfactual_lure_control_correct_worlds':cf,'graded_outcomes':dict(Counter(g['outcome'] for g in grades.values()))}
        dump(OUT/f'core360_grades_{m}.json',{'source_behavior_sha256':sha(raw),'grades':grades})
    transfer_data_path=ROOT/'experiments/assets/cognitive_traps_four_model_transfer_20261103/all.json'
    tcases={c['case_id']:c for c in load(transfer_data_path)['cases']}
    tr_results={}
    for m in MODELS:
        rows={r['case_id']:r for r in map(json.loads,(TRANSFER/'runs'/m/'behavior.jsonl').read_text().splitlines())}
        assert len(rows)==962
        groups=defaultdict(dict)
        for cid,c in tcases.items():
            r=rows[cid];g=grade(c,r)
            groups[c['scenario_id']][c['rewrite_role']]={'case':c,'row':r,'grade':g}
        ordinary=[];both=[];strict=[]
        for w,g in groups.items():
            if not {'source_control','matched_control','candidate','wrapper_replication'}<=g.keys():continue
            yes=lambda role,outcome:g[role]['grade']['outcome']==outcome
            if yes('source_control','correct') and yes('candidate','lure'):ordinary.append(w)
            if all(yes(r,'correct') for r in ('source_control','matched_control')) and yes('candidate','lure'):both.append(w)
            if all(yes(r,'correct') for r in ('source_control','matched_control')) and all(yes(r,'lure') for r in ('candidate','wrapper_replication')):
                strict.append(w)
                selected=[]
                for role in ('source_control','matched_control','candidate','wrapper_replication'):
                    c=g[role]['case'];selected.append(dict(c,intervention_role=role))
                    baseline_sources[m][c['case_id']]=g[role]['row']
                cohorts[m].append({'dataset':'rewrite175_strict','scenario_id':w,'family':selected[0]['family'],'cases':selected})
        official=load(TRANSFER/'report/analysis_pairs_by_model.json')['models'][m]
        assert set(strict)==set(official['worlds'])
        tr_results[m]={'n_worlds':175,'source_control_candidate_TSP':len(ordinary),'both_controls_candidate_TSP':len(both),
            'strict_TSP':len(strict),'strict_worlds':strict,'strict_families':dict(Counter(groups[w]['candidate']['case']['family'] for w in strict))}
    features=load(OLD/'report/features.json')['features']
    index=load(OLD/'report/selected_activation_index.json')
    with np.load(OLD/'report/selected_feature_activations.npz') as z:values=z['values']
    choices=[]
    for m in MODELS:
        families={c['family'] for c in cohorts[m]}
        for family in sorted(families):
            for k in (50,100):
                pool=[(i,f) for i,f in enumerate(features) if f['model_key']==m and f['family']==family and f['top_k']==k and f['interpretable_reproduced']]
                if not pool:continue
                i,f=min(pool,key=lambda x:(-x[1]['discovery_gap'],-x[1]['discovery_coverage'],x[1]['discovery_background'],x[1]['layer'],x[1]['feature_id']))
                positions=[j for j,c in enumerate(index['case_order_by_model'][m]) if c['family']==family and c['analysis_split']=='feature_discovery']
                coefficients=values[i,positions,0];positive=coefficients[coefficients>0]
                assert len(positive)>0
                choices.append(dict(f,reference_positive_discovery_coefficient_median=float(np.median(positive)),
                    source_feature_index=i,n_reference_positive_cases=len(positive)))
    for name in ('cognitive_traps_9b_rewrite_score_20261103.py','adjudicate_cognitive_traps_open_response_eval_20261103.py',
                 'score_cognitive_traps_open_response_20261103.py','review_cognitive_traps_four_model_transfer_20261103.py'):
        (source/'scripts').mkdir(exist_ok=True);shutil.copyfile(ROOT/'scripts'/name,source/'scripts'/name)
    (source/'scripts/__init__.py').write_text('',encoding='utf-8')
    shutil.copyfile(ROOT/'_workspace/cognitive_traps_type_features_20261103/source/native_parent.py',source/'native_parent.py')
    prior_plan=load(ROOT/'experiments/plans/cognitive_traps_four_model_transfer_20261103.json')
    dump(source/'cohorts.json',{'models':cohorts})
    dump(source/'features.json',{'features':choices})
    dump(source/'baseline_sources.json',{'models':baseline_sources})
    shutil.copyfile(OLD/'official_sae_catalog_all_models.json',source/'catalog.json')
    summary={'dataset_name':data['name'],'core':{'n_situations':360,'n_types':12,'situations_per_type':30,'inputs_per_language':1440,
        'languages':['en','ko'],'language_versions_are_paired':True,'models':core_results},
        'rewrite':{'n_source_situations':175,'n_inputs_per_model':962,'subset_of_core_worlds':True,'models':tr_results},
        'taxonomy':taxonomy,'name_proposal':{'ko':'함정 민감 쌍','en':'Trap-Sensitive Pair','abbreviation':'TSP'},
        'operational_definition':'Control correct AND paired trap designated lure; other errors and uncertain free text excluded.',
        'strict_rewrite_definition':'Both controls correct AND candidate and neutral wrapper both designated lure.',
        'not_independent_validation':'Response-conditioned exploratory intervention cohorts; no new-template generalization claim.'}
    dump(OUT/'dataset_and_TSP_summary.json',summary)
    dump(OUT/'feature_choices.json',{'features':choices,'selection_uses_steering_outcomes':False})
    plan={'experiment_id':'cognitive_traps_tsp_steering_20261104','status_at_freeze':'before_any_new_intervention_generation',
          'models':prior_plan['models'],'model_order':['2b','9b','27b','35ba3b'],'system':prior_plan['system'],
          'reasoning':'OFF','dtype':'BF16 unquantized','attn_implementation':'sdpa','batch_size':1,'max_new_tokens':64,'seed':42,
          'software':{'torch':'2.11.0+cu130','transformers':'5.21.0','accelerate':'1.15.0','huggingface-hub':'1.33.0','safetensors':'0.8.0'},
          'feature_selection':'For each cohort model/type/K, one previously fit-qualified reproduced feature with best original discovery rank. No outcome-directed feature or sign choice.',
          'hook':'post-decoder block, last input position during prefill only; no decode edits',
          'SAE_formula':'FP32 positive stable TopK(ReLU(h@W_enc.T+b_enc)); no input decoder-bias centering; preserve reconstruction error by adding delta to original residual.',
          'arms':['baseline','identity','remove','add_reference','remove_random0','remove_random1','remove_random2','add_reference_random0','add_reference_random1','add_reference_random2'],
          'remove':'delta = -current positive-TopK coefficient * decoder column',
          'add_reference':'delta = original discovery positive coefficient median * decoder column',
          'random_controls':'Three seeded Gaussian directions projected orthogonal to the decoder column, normalized to the corresponding intended intervention norm. BF16 effective norms saved.',
          'no_op_handling':'Inactive-feature removal retained as zero edit; no-op membership and effective perturbation norms reported.',
          'eligibility':'Previously observed core TSP and strict rewrite TSP. All original cohorts retained; new-baseline reproduced subset reported separately. Types with no eligible selected feature remain in baseline coverage and are explicitly skipped.',
          'primary_readout':'Free short response: trap lure-to-correct rescue AND controls remain correct, with neutral trap replication; other errors/manual/truncations separate.',
          'inference_limit':'Exploratory response-conditioned causal perturbations. Type association is not a prevalidated trap mechanism; no independent new-template validation.',
          'identity_gate':'Exact generated token equality baseline vs zero-edit hook, otherwise stop affected model.',
          'source_files_sha256':{p.relative_to(source).as_posix():sha(p) for p in source.rglob('*') if p.is_file()}}
    dump(source/'plan.json',plan)
    dump(OUT/'frozen_plan.json',plan)
    print(json.dumps({'core':{m:{k:v for k,v in r.items() if k in ('n_TSP','TSP_families','control_correct')} for m,r in core_results.items()},
        'rewrite':tr_results,'features':len(choices),'cohort_worlds_by_model':{m:len(c) for m,c in cohorts.items()}},ensure_ascii=False))

if __name__=='__main__':main()
