"""Freeze multi-feature banks, counterfactual probes and equal-budget intervention plans."""
import hashlib
import json
from pathlib import Path
import shutil
from collections import Counter,defaultdict
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
WORK=ROOT/'_workspace/cognitive_traps_multi_feature_20261104';OUT=ROOT/'results/cognitive_traps_multi_feature_20261104'
OLD=ROOT/'results/cognitive_traps_tsp_steering_20261104';TYPE=ROOT/'results/cognitive_traps_type_features_20261103'
MODELS=('2b','9b','27b','35ba3b')
def load(p):return json.loads(p.read_text(encoding='utf-8'))
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rank(x):return (-x['discovery_gap'],-x['discovery_coverage'],x['discovery_background'],x['layer'],x['feature_id'])

def main():
    source=WORK/'source';source.mkdir(parents=True,exist_ok=True)
    assert not (source/'plan.json').exists()
    oldsource=ROOT/'_workspace/cognitive_traps_tsp_steering_20261104/source'
    cohort=load(oldsource/'cohorts.json')['models'];core=load(ROOT/'experiments/assets/cognitive_traps_open_response_v2_30_20261103/en/core.json')['cases']
    lookup={(x['scenario_id'],x['condition']):x for x in core};baseline={}
    for m in MODELS:
        previous={r['case_id']:r for r in map(json.loads,(OLD/f'runs/{m}/baseline.jsonl').read_text().splitlines())}
        original={r['case_id']:r for r in map(json.loads,(TYPE/f'runs/{m}/behavior.jsonl').read_text().splitlines())}
        baseline[m]={}
        for group in cohort[m]:
            for condition in ('counterfactual','counterfactual_clean'):
                c=dict(lookup[group['scenario_id'],condition],intervention_role='probe_'+condition)
                group['cases'].append(c)
            for c in group['cases']:
                r=previous.get(c['case_id'],original.get(c['case_id']));assert r is not None
                baseline[m][c['case_id']]={k:r[k] for k in ('case_id','prompt','generated_ids','score_text','generation_stop_ids','outcome')}
    features=load(TYPE/'report/features.json')['features'];index=load(TYPE/'report/selected_activation_index.json')
    with np.load(TYPE/'report/selected_feature_activations.npz') as z:values=z['values']
    banks=[]
    for m in MODELS:
        for family in sorted({g['family'] for g in cohort[m]}):
            for k in (50,100):
                ff=[(i,f) for i,f in enumerate(features) if f['model_key']==m and f['family']==family and f['top_k']==k and f['interpretable_reproduced']]
                ff.sort(key=lambda x:rank(x[1]))
                if len(ff)<2:continue
                members=[]
                for i,f in ff:
                    pos=[j for j,c in enumerate(index['case_order_by_model'][m]) if c['family']==family and c['analysis_split']=='feature_discovery']
                    a=values[i,pos,0];a=a[a>0];assert len(a)>0
                    members.append(dict(f,reference_coefficient=float(np.median(a))))
                configurations=[{'name':f'single_{j}','members':[j],'is_joint':False} for j in range(len(members))]
                joint=[('joint2',[0,1])]
                if len(members)>2:joint.append((f'joint_all{len(members)}',list(range(len(members)))))
                by_layer=defaultdict(list)
                for j,f in enumerate(members):by_layer[f['layer']].append(j)
                same=[indices for indices in by_layer.values() if len(indices)>=2]
                if same:
                    pair=min(same,key=lambda ids:tuple(ids))[:2]
                    if not any(set(pair)==set(ids) for _,ids in joint):joint.append(('joint_same_layer2',pair))
                for name,ids in joint:configurations.append({'name':name,'members':ids,'is_joint':True})
                for c in configurations:
                    layers={members[j]['layer'] for j in c['members']};c['same_layer']=len(layers)==1;c['layers']=sorted(layers)
                banks.append({'bank_id':f'{m}_{family}_k{k}','model_key':m,'family':family,'top_k':k,
                    'reference_layer':members[0]['layer'],'features':members,'configurations':configurations})
    planned={}
    for m in MODELS:
        cases=[c for g in cohort[m] for c in g['cases']];assert len({c['case_id'] for c in cases})==len(cases)
        n=0
        for b in banks:
            if b['model_key']!=m:continue
            count=sum(c['family']==b['family'] for c in cases)
            n+=count*sum(8 if c['is_joint'] else 2 for c in b['configurations'])
        planned[m]={'baselines':len(cases),'identities':len(cases),'interventions':n,'total':len(cases)*2+n,
            'banks':sum(b['model_key']==m for b in banks),'TSP_worlds_with_multifeature_bank':dict(Counter(g['dataset'] for g in cohort[m] if any(b['model_key']==m and b['family']==g['family'] for b in banks)))}
    dump(source/'cohorts.json',{'models':cohort});dump(source/'baseline_sources.json',{'models':baseline});dump(source/'banks.json',{'banks':banks})
    for name in ('native_parent.py','sae_math.py'):
        shutil.copyfile(oldsource/name,source/name)
    (source/'scripts').mkdir(exist_ok=True)
    for p in (oldsource/'scripts').glob('*.py'):shutil.copyfile(p,source/'scripts'/p.name)
    shutil.copyfile(oldsource/'catalog.json',source/'catalog.json')
    prior=load(oldsource/'plan.json')
    plan={'experiment_id':'cognitive_traps_multi_feature_20261104','status_at_freeze':'before any new multi-feature generation',
        'models':prior['models'],'model_order':list(MODELS),'system':prior['system'],'software':prior['software'],
        'reasoning':'OFF','dtype':'BF16 unquantized','attn_implementation':'sdpa','batch_size':1,'max_new_tokens':64,'seed':42,
        'planned':planned,'selection':'All previously fit-qualified reproduced features (2 to5 per model/type/K); original discovery rank only. No selection by prior steering outcomes.',
        'configurations':'Every member alone; top2 jointly; all members jointly when >2; same-layer pair when available and not already a duplicate.',
        'weights':'Original discovery positive activation median times decoder column, separately summed within each layer.',
        'budget_fraction':0.05,'budget':'Every single and joint uses the same concatenated-layer L2 perturbation norm:5% of baseline hidden norm at the bank lead feature layer. Both signs. This is signed additive steering, not an exact latent clamp.',
        'random_controls':'For every joint and sign,3 seeded Gaussian directions orthogonal to each edited-layer joint direction; same intended per-layer norm distribution and total budget.',
        'hook':'Last input token post-decoder output, prefill only. Across-layer sets edit each member at its own layer; never add features from different layers into one layer.',
        'counterfactual_probes':'Both original counterfactual conditions of each selected semantic world. Record damage on probes that were initially correct, especially answers other than undetermined.',
        'primary_readout':'Both trap expressions correct with both ordinary controls correct; core pair uses one trap. Also report counterfactual preservation and joint-only correction relative to all constituent single-feature arms at the same sign/budget.',
        'scoring':'Frozen existing short-answer semantic grader and explicit paraphrase review; ambiguities/truncations retained.',
        'identity_gate':'Zero-edit hooks at every intervention layer must reproduce exact baseline generated IDs.',
        'scope':'Exploratory response-conditioned cohorts; no new-template generalization, no confirmatory interaction significance. Same-layer and across-layer groups reported separately.'}
    dump(source/'plan.json',plan);dump(OUT/'frozen_plan.json',plan);dump(OUT/'feature_banks.json',{'banks':banks})
    print(json.dumps({'planned':planned,'banks':len(banks),'features':sum(len(b['features']) for b in banks),'total_completed_generations_planned':sum(p['total'] for p in planned.values())},ensure_ascii=False))

if __name__=='__main__':main()
