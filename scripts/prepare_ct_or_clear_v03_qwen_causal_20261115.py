from pathlib import Path
import hashlib,json,shutil,zipfile
R=Path(__file__).resolve().parents[1];O=R/'results/ct_or_clear_v03_qwen_sae_20261115';W=R/'_workspace/ct_or_clear_v03_qwen_sae_20261115'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def main():
    bundle=W/'causal_bundle';bundle.mkdir(exist_ok=True);out=O/'strict';assert not(out/'causal_worker_plan.json').exists()
    shutil.copy2(R/'experiments/jobs/ct_or_clear_v03_qwen_causal_20261115.py',bundle/'causal_worker.py')
    shutil.copy2(R/'results/ct_or_observed_sae_20261108/recovered/official_encoder.py',bundle/'official_encoder.py')
    amendment=O/'causal_design_amendment3_random_SAE.json'
    if not amendment.exists():
        dump(amendment,{'date':'2026-11-15','parent_design_sha256':sha(O/'causal_design.json'),'reason':'RootclarifiesrandomcontrolsassamecheckpointSAEfeaturesbeforecausalanalysisandjointfreeze; baselineunaffected.','random_SAE_rule':'For eachselectedconfigurationandseed1115/2115/3115 choosekdistinctfeatureIDsfromsamedictionaryexcludingselectedIDs; assignselecteddose*signednaturalweightsinselectedorder; decodeWdec; rescaletoprimaryrequestedvectornorm. SavefeatureIDs,coefficients,normalization,vectorfiles+SHAsinsidepolicybeforejointfreeze.','selection':'Noheldoutdataused; controlsneverchoosepolicy.','Gaussian_controls':'Removed; notsubstitutedforrandomSAE.'})
    shutil.copy2(amendment,bundle/amendment.name)
    catalogpath=R/'results/ct_or_observed_sae_20261108/catalog.json';catalog=json.loads(catalogpath.read_text());cps={}
    for repo in catalog['repositories']:
        if repo['model_key']not in('27b','9b'):continue
        for entry in repo['entries']:
            ident=f'{repo["model_key"]}_k{repo["top_k"]}_L{entry["layer"]:02d}'
            cps[ident]={'checkpoint_id':ident,'model_key':repo['model_key'],'repo_id':repo['repo_id'],'revision':repo['revision'],'layer':entry['layer'],'top_k':repo['top_k'],'d_model':repo['d_model'],'d_sae':repo['d_sae'],'checkpoint_sha256':entry['sha256'],'target_repo_matches':repo['target_repo_matches'],'sae_training_target_repo':repo['sae_training_target_repo'],'training_weight_revision_published':repo['training_weight_revision_published'],'filename':entry['filename'],'bytes':entry['bytes']}
    plan={'date':'2026-11-15','strict_baseline_plan_sha256':sha(out/'baseline_plan.json'),'design_sha256':sha(O/'causal_design.json'),'amendment1_sha256':sha(O/'causal_design_amendment1.json'),'strict_amendment2_sha256':sha(O/'causal_design_amendment2_strict.json'),'worker_sha256':sha(bundle/'causal_worker.py'),'encoder_sha256':sha(bundle/'official_encoder.py'),'catalog_sha256':sha(catalogpath),'checkpoints':cps,'implementation_strengthening':{'9B_Base_SAE_transfer_fit':'FVU<1,statecosine>=.5,pairedmeancontrastcosine>=.1, then same generatedC/CFpreservation gates','CF_acceptance_minimum':'Atleast2baselinecorrectvalidationCFoutputs; prevents vacuouszero-damage gate.','identity':'Zero-vector fullanswerLLR within1e-5 and generatedtokenIDs exactlybaseline.','K_pairing':'FeatureIDs andweights are checkpoint-specific; no crossdictionary featureID averaging.','BF16_reencoding':'Forselectedconfigs only, twohashorderedtrainTSPcontexts: storedhTplusvectorroundedBF16,reencodebefore/after,samecheckpoint,reporttarget+offtargetchanges,L0,requested/achievednorms. Stored-state arithmetic clearlydistinguishedfrom runtimecapture; diagnosticsneverchangechoice.','budget_stop':'Precomputeentirevalidationconfigurationmissingjobs;skipallwhenremainingbudgetinsufficient,ineligibleincompletedconfigs,nohalfcohortselection.'},'max_discovery_causal_generations':1500,'eligibility_source':'Strictstageprimary64 only','holdout_inputs_present':False,'holdout_release_required':True,'pretrained_training_target_warning':'27BSAEtargetmatchdoesnotpublishSAEtrainingweightrevision;9BBaseSAEisexplicittransferwithstrongerfitgates.'}
    plan['random_SAE_amendment3_sha256']=sha(amendment);plan['implementation_strengthening']['random_SAE_controls']='Amendment3sealedsamecheckpointfeatureIDs, signednaturalcoefficients, normmatching andvectorSHAs beforejointpolicy.'
    dump(out/'causal_worker_plan.json',plan);shutil.copy2(out/'causal_worker_plan.json',bundle/'causal_worker_plan.json')
    p=W/'causal_bundle.zip'
    with zipfile.ZipFile(p,'w',zipfile.ZIP_DEFLATED)as z:
        for f in bundle.iterdir():z.write(f,f.name)
    receipt={'bundle_sha256':sha(p),'causal_worker_plan_sha256':sha(out/'causal_worker_plan.json'),'bytes':p.stat().st_size};dump(out/'causal_preparation.json',receipt);print(json.dumps(receipt))
if __name__=='__main__':main()
