"""Blocked-run interim SAE analysis: complete2B only, conservative family bound480."""
from __future__ import annotations
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import cognitive_traps_type_feature_statistics_20261103 as stats
from scripts.analyze_cognitive_traps_type_features_20261103 import extract_token_examples,csv_write
RESULT=ROOT/'results/cognitive_traps_type_features_20261103';OUT=RESULT/'partial_SAE_2B'
def load(p):return json.loads(p.read_text(encoding='utf-8'))
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    OUT.mkdir(exist_ok=True)
    plan={'scope':'Interim2B only; both official SAE variants/all24 layers complete. Other models are not inferred from partial layers.',
          'trigger':'Three assignments disappeared before the planned320-checkpoint experiment could finish',
          'source_sha256':sha(Path(__file__)),'statistics_source_sha256':sha(ROOT/'scripts/cognitive_traps_type_feature_statistics_20261103.py'),
          'selection':'Unchanged discovery-only recipe,5 per variant/type, at most2 per layer',
          'holm_family_upper_bound':480,'missing_hypotheses':'Pad with p=1 to the original upper bound; conservative interim inference',
          'fit_qualification':'Unchanged discovery FVU<=1 and mean cosine>=.5',
          'meaning':'Checkpoint-local sparse feature association, not causal reasoning feature'}
    p=OUT/'interim_plan_frozen.json'
    if p.exists():assert load(p)==plan
    else:dump(p,plan)
    metadata=load(RESULT/'runs/2b/capture_metadata.json');worlds=stats.build_design(metadata)
    records=[r for r in load(RESULT/'sae_completed.json')['checkpoints'] if r['model_key']=='2b']
    assert len(records)==48 and {(r['layer'],r['k']) for r in records}=={(l,k) for l in range(24) for k in (50,100)}
    candidates=[];mapping={};fits=[]
    for entry in records:
        paths={kind:RESULT/next(n for n in entry['artifacts'] if n.endswith('/'+kind)) for kind in ('anchors.npz','panel.npz','receipt.json')}
        for n,item in entry['artifacts'].items():assert sha(RESULT/n)==item['sha256']
        receipt=load(paths['receipt.json']);fits.append(receipt)
        with np.load(paths['anchors.npz']) as z:hits=stats.world_hits(z['indices'],z['values'],worlds,receipt['d_sae'])
        rows=stats.discovery_candidates(hits,worlds,receipt,3)
        for row in rows:
            row.update(sae_training_target_repo=receipt['sae_training_target_repo'],target_repo_matches=receipt['target_repo_matches'],
                discovery_prompt_end_centered_FVU=receipt['discovery_prompt_end_centered_FVU'],
                discovery_prompt_end_mean_cosine=receipt['discovery_prompt_end_mean_cosine'])
        candidates.extend(rows);mapping[entry['checkpoint_id']]=paths
    selected=stats.select_across_layers(candidates,5,2)
    for i,row in enumerate(selected):
        row['selection_index']=i;row['feature_namespace']=f"{row['repo_id']}@{row['revision']}/layer{row['layer']}/feature{row['feature_id']}"
    freeze={'status':'frozen_before_interim_heldout_evaluation','selected':selected,'plan_sha256':sha(p)}
    frozen=OUT/'feature_selection_frozen.json'
    if frozen.exists():assert load(frozen)==freeze
    else:dump(frozen,freeze)
    grouped=defaultdict(list)
    for row in selected:grouped[row['checkpoint_id']].append(row)
    output=[];tokens=load(RESULT/'runs/2b/panel_tokens.json')
    for checkpoint,rows in grouped.items():
        paths=mapping[checkpoint];receipt=load(paths['receipt.json'])
        with np.load(paths['anchors.npz']) as z:
            active=stats.world_hits(z['indices'],z['values'],worlds,receipt['d_sae'])
        with np.load(paths['panel.npz']) as z:panel={n:z[n] for n in ('indices','values')}
        for row in rows:
            feature=active[:,row['feature_id']]
            output.append(row|{'validation':stats.split_metrics(feature,worlds,row['family'],'feature_validation'),
                               'reserved_test':stats.split_metrics(feature,worlds,row['family'],'reserved_test'),
                               'token_examples':extract_token_examples(row,panel,tokens)})
    output.sort(key=lambda r:r['selection_index'])
    pvalues=[r['reserved_test']['p_one_sided'] for r in output]+[1.]*(480-len(output))
    for row,pvalue in zip(output,stats.holm_adjust(pvalues)[:len(output)],strict=True):
        def passes(m):return m['positive_hits']>=4 and m['gap']>=.3 and m['length_matched_gap']>=.25
        row['holm_adjusted_test_p']=pvalue;row['validation_pass']=passes(row['validation'])
        row['test_pass']=passes(row['reserved_test']) and pvalue<=.05
        row['reproduced']=row['validation_pass'] and row['test_pass']
        row['interpretable_reproduced']=row['reproduced'] and row['fit_qualified']
    summary={'status':'interim_complete_2B_only','full_four_model_SAE_scope_complete':False,'n_SAE_checkpoints':48,
             'n_preselected_hypotheses':len(output),'n_reproduced':sum(r['reproduced'] for r in output),
             'n_fitqualified_reproduced':sum(r['interpretable_reproduced'] for r in output),
             'n_fitqualified_checkpoints':sum(r['fit_qualified'] for r in fits),'holm_family_upper_bound':480,
             'qualified_families':sorted({r['family'] for r in output if r['interpretable_reproduced']}),
             'scope':plan['scope'],'limits':'Single rule template/type; Base-SAE transfer; OFF prompt-end association, no intervention'}
    dump(OUT/'summary.json',summary);dump(OUT/'features.json',{'features':output})
    csv_write(OUT/'SAE_fit.csv',fits)
    flat=[]
    for row in output:
        flat.append({k:v for k,v in row.items() if k not in ('validation','reserved_test','token_examples')}|
                    {'validation_hits':row['validation']['positive_hits'],'test_hits':row['reserved_test']['positive_hits'],
                     'test_other_hits':row['reserved_test']['negative_hits']})
    csv_write(OUT/'features.csv',flat)
    print(json.dumps(summary),flush=True)
if __name__=='__main__':main()
