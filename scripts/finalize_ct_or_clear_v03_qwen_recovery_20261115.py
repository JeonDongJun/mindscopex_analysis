"""Promote only a complete, locally verified recovery trial into final evidence."""
from pathlib import Path
import argparse,hashlib,json,shutil
import numpy as np
R=Path(__file__).resolve().parents[1];O=R/'results/ct_or_clear_v03_qwen_sae_20261115/strict';S=O/'recovery_attempt2/streamed';Q=O/'recovered'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def rows(p):return[json.loads(v)for v in p.read_text(encoding='utf-8').splitlines()if v.strip()]
def sha(p):
    h=hashlib.sha256()
    with p.open('rb')as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def correct(r):return r['valid']and r['grade']['outcome']=='correct'
def main(model=None):
    if model is None:
        allcomplete=read(S/'holdout/complete.json');assert allcomplete['study_complete']is True
    plan=read(Q/'baseline_plan.json');dataset=read(O/'holdout_dataset.json');expected={c['case_id']:c for c in dataset['cases']};assert len(expected)==720
    manifest={};modelmetrics={}
    keys=[model]if model else['27b','9b']
    for key in keys:
        folder=S/'holdout'/key;completion=read(folder/'complete.json');baseline=rows(folder/'baseline.jsonl');treated=rows(folder/'SAE_policy.jsonl')
        assert len(baseline)==len(treated)==720 and{r['case_id']for r in baseline}==set(expected)=={r['case_id']for r in treated}
        assert sha(folder/'baseline.jsonl')==completion['baseline_sha256']and sha(folder/'SAE_policy.jsonl')==completion['policy_outputs_sha256']
        assert completion['actual_primary_SAE_generations']==0 and completion['identity_reused_outputs']==720
        pairs={};bb={r['case_id']:r for r in baseline}
        for row in baseline:
            cid=row['case_id'];source=expected[cid];assert row['model']==key and row['world_id']==source['world_id']and row['role']==source['role']and row['partition']=='new_template_holdout'
            assert row['state_shape']==[plan['models'][key]['num_hidden_layers'],2,plan['models'][key]['hidden_size']]
            p=S/row['state_file'];assert sha(p)==row['state_sha256'];state=np.load(p)['states'];assert state.dtype==np.uint16 and list(state.shape)==row['state_shape']and not bool(((state&0x7f80)==0x7f80).any())
            manifest[row['state_file']]={'sha256':row['state_sha256'],'bytes':p.stat().st_size};pairs.setdefault(row['world_id'],{})[row['role']]=row
        for row in treated:
            before=bb[row['case_id']];assert row['execution']=='baseline_reuse_identity_no_intervention'and row['treated_state_captured']is False
            assert row['generated_ids']==before['generated_ids']and row['grade']==before['grade']and row['baseline_state_sha256']==before['state_sha256']
        tsp=[wid for wid,v in pairs.items()if correct(v['control'])and v['trap']['valid']and v['trap']['grade']['outcome']=='lure']
        recomputed={'worlds':240,'control_correct':sum(correct(r)for r in baseline if r['role']=='control'),'trap_correct':sum(correct(r)for r in baseline if r['role']=='trap'),'counterfactual_correct':sum(correct(r)for r in baseline if r['role']=='counterfactual'),'trap_lure':sum(r['valid']and r['grade']['outcome']=='lure'for r in baseline if r['role']=='trap'),'TSP':len(tsp),'state_files':720,'all_finite':True}
        m=completion['metrics']['ALL'];assert recomputed['TSP']==m['baseline_TSP']and recomputed['control_correct']==m['control_baseline_correct']and recomputed['trap_correct']==m['trap_baseline_correct']and recomputed['counterfactual_correct']==m['counterfactual_baseline_correct']
        modelmetrics[key]=recomputed
    # Preserveexactbytes; discovery and already recovered source files cannotbeoverwritten.
    for p in S.rglob('*'):
        if not p.is_file():continue
        name=p.relative_to(S);target=Q/name
        if model and not(str(name).replace('\\','/').startswith('holdout/'+model+'/')or name.name==f'model_receipt_{model}.json'or name.name.startswith('recovery_manifest_stream_'+model+'_')):continue
        if target.exists():assert sha(target)==sha(p),'Existingfrozenevidencechanged:'+str(name)
        else:target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,target)
    label='final'if model is None else'partial_'+model
    (O/(label+'_holdout_state_manifest.json')).write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    receipt={'recovery_attempt':2,'models':modelmetrics,'heldout_states_locally_SHA_shape_dtype_finite_verified':720*len(keys),'discovery_states_already_verified':1920,'total_main_baseline_state_files_verified_at_this_step':1920+720*len(keys),'identity_outputs_not_independent_intervention_generations':720*len(keys),'interrupted_attempt_actual_generation_count':'Unknown, at least380; separateledger, notincludedinfinaltrial','model_receipts_identical':{k:sha(Q/f'model_receipt_{k}.json')==sha(S/f'model_receipt_{k}.json')for k in keys},'final_source_root':str(Q.resolve()),'both_models_complete':model is None}
    (O/(label+'_recovery_verification.json')).write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(receipt))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model',choices=['27b','9b']);a=p.parse_args();main(a.model)
