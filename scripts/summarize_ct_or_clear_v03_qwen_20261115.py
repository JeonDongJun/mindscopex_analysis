from pathlib import Path
import collections,csv,hashlib,json
import numpy as np
R=Path(__file__).resolve().parents[1];O=R/'results/ct_or_clear_v03_qwen_sae_20261115/strict';Q=O/'recovered';X=Q/'exploratory_scarce_TSP_27b'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def rows(p):return[json.loads(x)for x in p.read_text(encoding='utf-8').splitlines()if x.strip()]if p.exists()else[]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def correct(r):return r['valid']and r['grade']['outcome']=='correct'
def summarize_effects(rr):
    c=collections.Counter()
    for r in rr:
        role=r['role'];b=r.get('baseline',r.get('before'));a=r.get('after',r.get('response'));c[role+'_n']+=1;c[role+'_baseline_correct']+=correct(b);c[role+'_after_correct']+=correct(a)
        if correct(b):c[role+'_damaged']+=not correct(a)
        if role=='trap'and b['valid']and b['grade']['outcome']=='lure':c['lure_denominator']+=1;c['lure_repaired']+=correct(a)
    return dict(c)
def main():
    model={}
    for key in('27b','9b'):
        d=Q/'run'/key;completion=read(d/'baseline_complete.json');base=rows(d/'baseline.jsonl');assert len(base)==960 and sha(d/'baseline.jsonl')==completion['baseline_sha256'];families={}
        for family in sorted({r['family']for r in base}):
            rr=[r for r in base if r['family']==family];pairs={}
            for r in rr:pairs.setdefault(r['world_id'],{})[r['role']]=r
            tsp=[wid for wid,p in pairs.items()if correct(p['control'])and p['trap']['valid']and p['trap']['grade']['outcome']=='lure'];counts=collections.Counter(r['role']+'|'+r['grade']['outcome']for r in rr)
            families[family]={'worlds':40,'TSP':len(tsp),'TSP_ids':tsp,'outcomes':dict(counts)}
        model[key]={'worlds':480,'C_T_inputs':960,'control_correct':sum(correct(r)for r in base if r['role']=='control'),'trap_correct':sum(correct(r)for r in base if r['role']=='trap'),'trap_lure':sum(r['valid']and r['grade']['outcome']=='lure'for r in base if r['role']=='trap'),'TSP':len(completion['TSP_worlds']),'layers':completion['layers_captured'],'states':completion['states'],'families':families,'primary_policy_identity':read(Q/'causal'/key/'frozen_policy.json')['identity'],'eligibility':read(Q/'causal'/key/'eligibility.json')['families'],'truncated':sum(r['truncated']for r in base),'baseline_sha256':completion['baseline_sha256']}
    effects=rows(X/'effects.jsonl');configs=read(X/'all_configs_no_winner_promotion.json');vectors=np.load(X/'candidate_vectors.npz');bf=rows(X/'BF16_reencoding.jsonl');summary=[]
    for cfg in configs:
        rr=[r for r in effects if r['config_id']==cfg['id']];groups={g:summarize_effects([r for r in rr if r['group']==g])for g in sorted({r['group']for r in rr})};total=summarize_effects(rr);rounding=[r for r in bf if r['config_id']==cfg['id']]
        summary.append({'id':cfg['id'],'family':cfg['family'],'layer':cfg['layer'],'K':cfg['K'],'features':len(cfg['feature_ids']),'feature_ids':cfg['feature_ids'],'natural_weights':cfg['natural_weights'],'requested_vector_norm':float(np.linalg.norm(vectors[cfg['id']])),'mean_BF16_fraction_of_hidden':float(np.mean([r['fraction_of_hidden']for r in rounding]))if rounding else None,'groups':groups,'total':total,'FVU':cfg['quality']['FVU_cohort_diagnostic'],'contrast_cosine':cfg['quality']['train_contrast_cosine'],'min_selected_positive_count':cfg['quality']['min_selected_positive_count'],'all_rows_at_least_K_positive':cfg['quality']['all_rows_at_least_K_positive']})
    controls=rows(X/'controls.jsonl');controlsummary=[]
    for cfg in configs:
        rr=[r for r in controls if r['config_id']==cfg['id']]
        for condition in sorted({r['condition']for r in rr}):controlsummary.append({'config_id':cfg['id'],'family':cfg['family'],'condition':condition,'fit_seed_only':True,'effects':summarize_effects([r for r in rr if r['condition']==condition])})
    oracle=rows(X/'oracle_diagnostics.jsonl');oracle_summary=[]
    for family in sorted({r['family']for r in oracle}):
        for condition in sorted({r['condition']for r in oracle if r['family']==family}):
            for fitted in(True,False):
                rr=[r for r in oracle if r['family']==family and r['condition']==condition and r['fit_world']==fitted]
                if rr:oracle_summary.append({'family':family,'condition':condition,'fit_seed':fitted,'checkpoint_case_runs':len(rr),'corrected':sum(correct(r['response'])for r in rr),'warning':'K50/K100repeatsarenotindependentworlds.'})
    final={'study':'CT-OR Clear v0.3 native Qwen OFF','discovery':model,'posthoc_case_study':{'complete':read(X/'complete.json'),'configs':summary,'controls':controlsummary,'oracle_diagnostics':oracle_summary,'warnings':['Only1fitTSP/type; nonfitstatecasealreadyoutcome-selecteddiscoveryTSP,notconfirmatory.','All8configsreported; noprimarypolicyorfinalworldpromotion.','Natural1vs16changedvectornorm; notisolatedfeature-countcausality.','BF16coefficientdiagnosticsarestored-statearithmetic,notruntimecapture.','OfficialK50/K100IDsareseparate;targetmodelrevisionduringSAEtrainingnotpublished.']},'heldout':{key:read(Q/'holdout'/key/'complete.json')for key in('27b','9b')if(Q/'holdout'/key/'complete.json').exists()},'hardware':'ColabA10080GB,nativeunquantizedBF16,OFF; PCusedCPUanalysis/recoveryonly.'}
    final['whole_bank']={}
    for key,held in final['heldout'].items():
        d=model[key];m=held['metrics']['ALL'];final['whole_bank'][key]={'worlds':720,'C_T_inputs':1440,'control_correct':d['control_correct']+m['control_baseline_correct'],'trap_correct':d['trap_correct']+m['trap_baseline_correct'],'trap_lure':d['trap_lure']+m['trap_baseline_lure'],'TSP':d['TSP']+m['baseline_TSP'],'final_CF_inputs':240,'final_CF_correct':m['counterfactual_baseline_correct'],'actual_main_baseline_inputs':1680,'primary_policy_identity':held['policy_identity'],'actual_final_SAE_generations':held['actual_primary_SAE_generations'],'final_identity_reused_outputs':held['identity_reused_outputs']}
    (O/'native_summary.json').write_text(json.dumps(final,ensure_ascii=False,indent=2),encoding='utf-8')
    fields=['family','layer','K','features','requested_vector_norm','mean_BF16_fraction_of_hidden','FVU','contrast_cosine']
    with(O/'posthoc_config_summary.csv').open('w',encoding='utf-8',newline='')as f:
        writer=csv.DictWriter(f,fieldnames=fields+['fit_repaired','fit_n','nonfit_repaired','nonfit_n','control_damaged','counterfactual_damaged']);writer.writeheader()
        for c in summary:
            a=c['groups'].get('fit_TSP',{});b=c['groups'].get('nonfit_discovery_TSP_already_outcome_selected',{});writer.writerow({**{k:c[k]for k in fields},'fit_repaired':a.get('lure_repaired',0),'fit_n':a.get('lure_denominator',0),'nonfit_repaired':b.get('lure_repaired',0),'nonfit_n':b.get('lure_denominator',0),'control_damaged':c['total'].get('control_damaged',0),'counterfactual_damaged':c['total'].get('counterfactual_damaged',0)})
    print(json.dumps({'discovery':{k:{n:v[n]for n in('control_correct','trap_correct','trap_lure','TSP')}for k,v in model.items()},'configs':[{'family':c['family'],'K':c['K'],'features':c['features'],'layer':c['layer'],'fit':c['groups'].get('fit_TSP',{}),'nonfit':c['groups'].get('nonfit_discovery_TSP_already_outcome_selected',{}),'total':c['total'],'FVU':c['FVU'],'cos':c['contrast_cosine']}for c in summary]},ensure_ascii=False))
if __name__=='__main__':main()
