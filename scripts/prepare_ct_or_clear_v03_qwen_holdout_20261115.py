from pathlib import Path
import argparse,hashlib,json,shutil,zipfile
R=Path(__file__).resolve().parents[1];O=R/'results/ct_or_clear_v03_qwen_sae_20261115/strict';W=R/'_workspace/ct_or_clear_v03_qwen_sae_20261115'
SOURCE_SHA='07e241427bd467cae8f2c0047643cfc51cf427e1e57757ca9de07ab0fbf05f93'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def prepare(qroot,root_release):
    assert not(O/'holdout_plan.json').exists(),'Holdoutstage alreadysealed'
    receipt=read(root_release);assert receipt['released']is True and receipt['dataset_sha256']==SOURCE_SHA
    combined_path=Path(receipt['policy_file']);assert sha(combined_path)==receipt['policy_sha256']
    combined=read(combined_path);joint_path=qroot/'causal/joint_frozen_policy.json';assert sha(joint_path)==receipt['native_joint_policy_sha256']==combined['native_joint_policy_sha256']
    assert receipt['strict_baseline_plan_sha256']==sha(qroot/'baseline_plan.json')
    source=R/'experiments/assets/ct_or_clear_v03_20261115/dataset.json';assert sha(source)==SOURCE_SHA;data=read(source)
    worlds=[w for w in data['worlds']if w['partition']=='new_template_holdout'];cases=[c for c in data['cases']if c['partition']=='new_template_holdout'and(c['role']=='counterfactual'or(c['role']in('control','trap')and c['variant']==0))]
    assert len(worlds)==240 and len(cases)==720
    bundle=W/'holdout_bundle';bundle.mkdir(exist_ok=True)
    dump(bundle/'holdout_dataset.json',{'source_sha256':SOURCE_SHA,'worlds':worlds,'cases':cases,'partition':'new_template_holdout','selection_complete_before_upload':True})
    shutil.copy2(root_release,bundle/'root_holdout_release.json');shutil.copy2(combined_path,bundle/'combined_frozen_policy.json')
    wrapper={'authorized':True,'root_receipt_observed_before_holdout_generation':True,'joint_policy_sha256':sha(joint_path),'root_receipt_sha256':sha(root_release),'combined_manifest_sha256':sha(combined_path),'frozen_utc':receipt['frozen_utc'],'source_dataset_sha256':SOURCE_SHA,'note':'Explicitnativewrapperbindstherootreceiptandcombinedmanifestbytes; originalWindowspolicy_fileisnotresolvedremotely.'}
    dump(bundle/'holdout_release.json',wrapper)
    worker=R/'experiments/jobs/ct_or_clear_v03_qwen_holdout_20261115.py';shutil.copy2(worker,bundle/'holdout_worker.py')
    plan={'name':'CT-OR Clear v0.3 native fixedpolicy all240worlds C/T/CF','source_dataset_sha256':SOURCE_SHA,'holdout_dataset_sha256':sha(bundle/'holdout_dataset.json'),'worker_sha256':sha(worker),'strict_baseline_plan_sha256':sha(qroot/'baseline_plan.json'),'joint_policy_sha256':sha(joint_path),'root_release_sha256':sha(bundle/'holdout_release.json'),'original_root_receipt_sha256':sha(root_release),'combined_manifest_sha256':sha(combined_path),'models':['27b','9b'],'worlds':240,'C_T_CF_inputs_per_model':720,'policy':'Knownfamilyrouting forallroles/worlds; unsupportedfamilies identity cachedwithnoextra generationclaim. Noheldout-basedpolicychange.','primary_budget':64,'uniform_extension':'Everytruncatedoutput1024,sameOFF/prompt/edit,separatesupplement','controls':'Hashmax4baselineTSP/type,identity/rawrequestednormmatched/reverse/threepresealedrandomSAEfeatures; notpolicyselection.','runtime_measurement':'Actualbefore/after orderedhook firstprefillanchor residualnorms; storedtrainSAEreencodingdiagnosticsremainseparatelabel.','all_source_outcomes_before_release':'No finalworldresponses permitted; rootreceipt validatesdiscoveryonlyselection.'}
    plan['baseline_activation_capture']='All64/32 postblock layers atuser_end+prompt_end duringtheexisting720baselinegenerations/model; saveBF16uint16NPZ+SHA+shape, noextraLLMcalls. Identityrowslabelbaseline_stateprovenance, neverclaimtreatedcapture.'
    dump(O/'holdout_plan.json',plan);shutil.copy2(O/'holdout_plan.json',bundle/'holdout_plan.json')
    for name in('holdout_release.json','root_holdout_release.json','combined_frozen_policy.json','holdout_dataset.json'):shutil.copy2(bundle/name,O/name)
    p=W/'holdout_bundle.zip'
    with zipfile.ZipFile(p,'w',zipfile.ZIP_DEFLATED)as z:
        for f in bundle.iterdir():z.write(f,f.name)
    rec={'bundle_sha256':sha(p),'holdout_plan_sha256':sha(O/'holdout_plan.json'),'joint_policy_sha256':sha(joint_path),'original_root_receipt_sha256':sha(root_release),'bytes':p.stat().st_size};dump(O/'holdout_preparation.json',rec);print(json.dumps(rec))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--qwen-root',type=Path,required=True);p.add_argument('--root-release',type=Path,required=True);a=p.parse_args();prepare(a.qwen_root,a.root_release)
