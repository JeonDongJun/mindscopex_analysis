"""Freeze train-selected validation proposals and predeclared diagnostics before val.

No GPU/API; later final selection is deterministic under root's frozen rule.
"""
from pathlib import Path
import collections,datetime,hashlib,json,sys,math
R=Path(__file__).resolve().parents[1];O=R/'results/ct_or_clear_v041_9b_causal_20261115';V=O/'verified_remote'
def read(p):return json.loads(p.read_text(encoding='utf8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,value):p.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
def rows(p):return [json.loads(line) for line in p.read_text().splitlines()]
def policy_id(p):return f'{p["family"]}__{p["checkpoint"]}__{p["group"]}_{p.get("mode","prefill")}__n{p["feature_count"]}_d{p["dose"]}'
def verify_vectors(p):
    for name in ('vector','raw_vector','coefficient'):
        assert sha(V/p[name+'_file'])==p[name+'_sha256'],(name,p)
def prevalidation():
    path=O/'prevalidation_policy_freeze.json';assert not path.exists(),'Immutable prevalidation freeze already exists'
    assert not any(p.stat().st_size for panel in ('validation','evaluation','transfer') for p in (V/'run'/panel).glob('*.jsonl')),'Cannot prefreeze after validation or locked-panel outputs'
    candidates=read(V/'run/sae_fit/all_policy_candidates.json');sites=read(O/'root_sae_fit_release.json')['sites']
    original=rows(V/'run/baseline/baseline.jsonl');by_world={}
    assert sha(V/'run/baseline/baseline.jsonl')==read(O/'root_raw_release.json')['baseline_sha256']
    for r in original:by_world.setdefault(r['world_id'],{})[r['role']]=r
    correct=lambda r:r['valid'] and r['grade']['outcome']=='correct'
    native_train_TSP=collections.defaultdict(set)
    for wid,rr in by_world.items():
        if rr['trap']['analysis_split']=='train' and correct(rr['control']) and rr['trap']['valid'] and rr['trap']['grade']['outcome']=='lure':native_train_TSP[rr['trap']['family']].add(wid)
    assert len(candidates)==160 and len(list((V/'run/sae_fit').glob('*/fit_complete.json')))==8
    expected=collections.Counter((site['family'],site['layer'],site['group'],site['mode'],f'9b_k{k}_L{site["layer"]:02d}',count,dose) for site in sites for k in (50,100) for count in (1,4,16,64) for dose in (.25,.5,1.,2.,4.))
    actual=collections.Counter((p['family'],p['layer'],p['group'],p.get('mode','prefill'),p['checkpoint'],p['feature_count'],p['dose']) for p in candidates)
    assert actual==expected and all(value==1 for value in actual.values()),'Missing/duplicate/unexpected training grid'
    assert all(math.isfinite(p['mean_TF_margin_change']) and len(p['features'])==p['feature_count'] and len(set(p['features']))==p['feature_count'] and all(type(i)is int and 0<=i<65536 for i in p['features']) for p in candidates)
    assert all(p['train_worlds'] and len(p['TF_train_seed_worlds'])<=2 for p in candidates)
    for p in candidates:
        assert set(p['train_worlds'])==native_train_TSP[p['family']] and len(p['train_worlds'])==len(native_train_TSP[p['family']]),'Positive fitting population differs from native train-only TSP'
        matches=[site for site in sites if site['family']==p['family'] and site['layer']==p['layer'] and site['group']==p['group'] and site['mode']==p.get('mode','prefill')]
        assert len(matches)==1 and len(matches[0]['seed_worlds'])==2 and p['TF_train_seed_worlds']==matches[0]['seed_worlds'],'Finite TF seeds differ from audited nonempty training seeds'
    family_counts=collections.Counter(p['family'] for p in candidates);assert len(family_counts)==2
    selected=[];diagnostics=[]
    for family in sorted(family_counts):
        for k in (50,100):
            group=[p for p in candidates if p['family']==family and p['checkpoint'].split('_')[1]=='k'+str(k)]
            group.sort(key=lambda p:(-p['mean_TF_margin_change'],p['feature_count'],p['dose'],p['layer'],p['group'],p.get('mode','prefill'),p['checkpoint']))
            policy=dict(group[0]);policy['policy_id']=policy_id(policy);verify_vectors(policy);selected.append(policy)
        first=next(site for site in sites if site['family']==family)
        matches=[p for p in candidates if p['family']==family and p['checkpoint'].split('_')[1]=='k100' and p['feature_count']==16 and p['dose']==1 and p['layer']==first['layer'] and p['group']==first['group'] and p.get('mode','prefill')==first['mode']]
        assert len(matches)==1;policy=dict(matches[0]);policy['policy_id']=policy_id(policy);policy['predefined_role']='natural-dose diagnostic if main becomes identity';verify_vectors(policy);diagnostics.append(policy)
    frozen={'created_UTC':datetime.datetime.now(datetime.timezone.utc).isoformat(),'scope':'Train-selected validation proposals; diagnostic site/K100/n16/dose1 fixed before any validation intervention output','root_rule_sha256':sha(O/'root_validation_selection_rule.json'),'raw_site_rule_sha256':sha(O/'raw_site_selection_rule.json'),'training_candidates_sha256':sha(V/'run/sae_fit/all_policy_candidates.json'),'validation_policies':selected,'predefined_diagnostics':diagnostics,'validation_outputs_at_freeze':0}
    dump(path,frozen)
    save=O/'prevalidation_vector_bytes';save.mkdir(exist_ok=True)
    for p in selected+diagnostics:
        for name in ('vector','raw_vector','coefficient'):
            target=save/(p['policy_id']+'__'+name+'.npz');target.write_bytes((V/p[name+'_file']).read_bytes());assert sha(target)==p[name+'_sha256']
    job={'stage':'validation','root_release':False,'audit_release':False,'baseline_sha256':sha(V/'run/baseline/baseline.jsonl'),'prevalidation_policy_freeze_sha256':sha(path),'policies':selected,'selection_rule_sha256':sha(O/'root_validation_selection_rule.json')};dump(O/'proposed_validation_job.json',job)
    print(json.dumps({'freeze_sha256':sha(path),'validation_job_sha256':sha(O/'proposed_validation_job.json'),'policies':[p['policy_id'] for p in selected],'diagnostics':[p['policy_id'] for p in diagnostics]}))
def final():
    assert not(O/'frozen_policy.json').exists(),'Final policy immutable'
    assert not any(p.stat().st_size for panel in ('evaluation','transfer') for p in (V/'run'/panel).glob('*.jsonl')),'No final selection after any locked-panel baseline/intervention/extension exposure'
    freeze=read(O/'prevalidation_policy_freeze.json');validation=rows(V/'run/validation/results.jsonl');complete=read(V/'run/validation/complete.json')
    assert complete['policy_count']==4 and complete['evaluation_outputs']==0
    assert sha(O/'root_validation_selection_rule.json')==freeze['root_rule_sha256'],'Root selection-rule bytes changed after prefreeze'
    val_job=read(V/'run/phase_configs/validation/job.json')
    assert val_job['baseline_sha256']==sha(V/'run/baseline/baseline.jsonl')==read(O/'root_raw_release.json')['baseline_sha256'],'Validation baseline bytes differ from frozen native baseline'
    assert val_job['prevalidation_policy_freeze_sha256']==sha(O/'prevalidation_policy_freeze.json')
    assert val_job['selection_rule_sha256']==freeze['root_rule_sha256'] and val_job['policies']==freeze['validation_policies']
    assert all(type(r['policy_index'])is int and 0<=r['policy_index']<len(freeze['validation_policies']) for r in validation),'Unknown validation policy index'
    original=rows(V/'run/baseline/baseline.jsonl');baseline={r['case_id']:r for r in original};pairs={}
    for r in original:pairs.setdefault(r['world_id'],{})[r['role']]=r
    records=[]
    for index,p in enumerate(freeze['validation_policies']):
        observed=[r for r in validation if r['policy_index']==index]
        assert observed and all(r['policy']==p for r in observed),'Validation policy payload differs from frozen train proposal'
        correct=lambda r:r['valid'] and r['grade']['outcome']=='correct'
        family_worlds=[wid for wid,rr in pairs.items() if rr['trap']['family']==p['family'] and rr['trap']['analysis_split']=='validation']
        tsp={wid for wid in family_worlds if correct(pairs[wid]['control']) and pairs[wid]['trap']['valid'] and pairs[wid]['trap']['grade']['outcome']=='lure'}
        expected={pairs[wid][role]['case_id'] for wid in family_worlds for role in ('control','counterfactual')}
        expected.update(pairs[wid]['trap']['case_id'] for wid in tsp)
        assert len(observed)==len(expected) and {r['case_id'] for r in observed}==expected,'Missing/duplicated validation safety coverage'
        assert all(all(r[key]==baseline[r['case_id']][key] for key in ('case_id','world_id','family','role','analysis_split')) and r['baseline_valid']==baseline[r['case_id']]['valid'] and r['baseline_outcome']==baseline[r['case_id']]['grade']['outcome'] and r['baseline_TSP']==(r['world_id'] in tsp) for r in observed)
        losses={role:sum(r['baseline_valid'] and r['baseline_outcome']=='correct' and not correct(r) for r in observed if r['role']==role) for role in ('control','counterfactual')}
        corrected=sum(correct(r) for r in observed if r['role']=='trap' and r['baseline_TSP'])
        item={'policy':p,'validation_TSP':sum(r['role']=='trap' and r['baseline_TSP'] for r in observed),'actual_corrected_TSP':corrected,'control_harm':losses['control'],'counterfactual_harm':losses['counterfactual'],'eligible':corrected>=1 and not any(losses.values())};records.append(item)
    families={x['family'] for x in read(O/'root_frozen_split.json')['worlds']}
    extra=O/'locked_additional_transfer_dataset.json'
    if extra.exists():families.update(c['family'] for c in read(extra)['cases'])
    mapping={family:{'main':'identity','reason':'No train-selected family policy'} for family in sorted(families)};policies=[]
    for diagnostic in freeze['predefined_diagnostics']:
        family=diagnostic['family'];eligible=[r for r in records if r['policy']['family']==family and r['eligible']]
        if eligible:
            eligible.sort(key=lambda r:(-r['actual_corrected_TSP'],r['policy']['feature_count'],r['policy']['dose'],r['policy']['policy_id']))
            chosen=dict(eligible[0]['policy']);chosen['policy_role']='validation_eligible_main';mapping[family]={'main':chosen['policy_id'],'reason':'At least1 actual validation TSP correction and zero loss among all baseline-correct C/CF'}
        else:
            chosen=dict(diagnostic);chosen['policy_role']='predefined_natural_dose_diagnostic_only';mapping[family]={'main':'identity','reason':'No validation-eligible SAE policy; separately frozen diagnostic is tested without a successful-main claim'}
        verify_vectors(chosen);policies.append(chosen)
    final={'created_UTC':datetime.datetime.now(datetime.timezone.utc).isoformat(),'scope':'Predesignated exposed-world transfer evaluation, no fresh-world confirmatory claim','prevalidation_freeze_sha256':sha(O/'prevalidation_policy_freeze.json'),'validation_results_sha256':sha(V/'run/validation/results.jsonl'),'selection_rule_sha256':sha(O/'root_validation_selection_rule.json'),'main_policy_by_family':mapping,'policies':policies,'validation_all_attempted_policies':records,'no_evaluation_outputs_used':True,'no_evaluation_or_transfer_retuning':True,'root_release':False,'audit_release':False}
    dump(O/'frozen_policy.json',final);print(json.dumps({'frozen_policy_sha256':sha(O/'frozen_policy.json'),'main_policy_by_family':mapping,'actual_locked_policy_roles':[(p['family'],p['policy_role']) for p in policies]}))
if __name__=='__main__':
    assert len(sys.argv)==2 and sys.argv[1] in ('prevalidation','final')
    prevalidation() if sys.argv[1]=='prevalidation' else final()
