"""Supplementary full-layer residual directions while full SAE compute is unavailable.

Directions are discovery-fitted dense residual axes, not individual SAE coordinates.
Layer choice uses validation only; reserved tests are opened after the choice freeze.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import cognitive_traps_type_feature_statistics_20261103 as stats

RESULT=ROOT/'results/cognitive_traps_type_features_20261103'
OUT=RESULT/'supplementary_directions'
MODELS=('2b','9b','27b','35ba3b')
def load(p):return json.loads(p.read_text(encoding='utf-8'))
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def sha(p):
    d=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):d.update(b)
    return d.hexdigest()
def csv_write(p,rows):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def design(metadata):
    cases=metadata['cases'];worlds=stats.build_design(metadata)
    families=sorted({r['family'] for r in cases});family_index={x:i for i,x in enumerate(families)}
    target=np.array([family_index[r['family']] for r in cases])
    train=np.array([r['analysis_split']=='feature_discovery' for r in cases])
    lengths=np.log1p(np.array([r['prompt_length'] for r in cases],dtype=np.float64))
    group=np.array([r['case_indices'] for r in worlds]);truth=np.array([family_index[r['family']] for r in worlds])
    masks={s:np.array([r['split']==s for r in worlds]) for s in stats.SPLITS}
    assert train.sum()==864 and group.shape==(360,4) and all(x.sum()==72 for s,x in masks.items() if s!='feature_discovery')
    return {'cases':cases,'worlds':worlds,'families':families,'target':target,'train':train,'lengths':lengths,'group':group,'truth':truth,'masks':masks}

def states(key,entry):
    path=RESULT/'runs'/key/entry['path'];assert sha(path)==entry['sha256']
    with np.load(path) as z:raw=z['anchors']
    assert raw.dtype==np.uint16 and list(raw.shape)==entry['anchor_shape']
    assert hashlib.sha256(raw.tobytes()).hexdigest()==entry['anchors_u16_sha256']
    h=(raw[:,0].astype(np.uint32)<<16).view(np.float32).astype(np.float64)
    assert np.isfinite(h).all()
    return h

def fit(h,d,adjust):
    tr=d['train'];mean=h[tr].mean(0);x=h-mean
    l=d['lengths']-d['lengths'][tr].mean()
    slope=np.zeros(h.shape[1],dtype=np.float64)
    if adjust:
        slope=(l[tr,None]*x[tr]).sum(0)/np.square(l[tr]).sum()
        x=x-l[:,None]*slope
    axes=np.array([x[tr & (d['target']==i)].mean(0) for i in range(12)])
    axes/=np.maximum(np.linalg.norm(axes,axis=1,keepdims=True),1e-30)
    scores=x@axes.T/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-30)
    return scores,{'mean':mean,'length_slope':slope,'unit_axes':axes,'length_mean':np.array(d['lengths'][tr].mean())}

def accuracy(scores,d,split):
    pred=scores.argmax(1);hit=pred[d['group']]==d['truth'][:,None]
    mask=d['masks'][split]
    return {'world_correct_3of4':int((hit.sum(1)[mask]>=3).sum()),'n_worlds':int(mask.sum()),
            'world_accuracy_3of4':float((hit.sum(1)[mask]>=3).mean()),'case_accuracy':float(hit[mask].mean())}

def main():
    OUT.mkdir(exist_ok=True)
    plan={'purpose':'Supplementary dense residual direction screen; not completion of all320 SAE checkpoints',
          'reason':'Three owned Colab assignments disappeared; original four-model residuals are complete locally',
          'source_sha256':sha(Path(__file__)),'n_models':4,'n_layers':160,'primary_anchor':'prompt_end',
          'fit_split':'feature_discovery:18 worlds/type, all4 conditions grouped',
          'axis':'Mean centered residual per type, normalized to unit length; positivity threshold0',
          'nuisance':'OLS removal of log(1+prompt length), fitted only on discovery cases',
          'layer_selection':'Maximum validation 3of4 case classification world accuracy after length adjustment; earliest layer on ties',
          'test_timing':'Write all4 selected layers before evaluating reserved_test',
          'type_inference':'48 predeclared selected-layer type axes; exact Fisher and Holm across48',
          'limits':'Dense directions, not SAE features; one rule template/type; association rather than causal reasoning mechanism'}
    frozen=OUT/'frozen_plan.json'
    if frozen.exists():assert load(frozen)==plan
    else:dump(frozen,plan)
    metadata={k:load(RESULT/'runs'/k/'capture_metadata.json') for k in MODELS}
    designs={k:design(v) for k,v in metadata.items()}
    layer_rows=[];choices={}
    for key in MODELS:
        d=designs[key];records=[]
        length_means=np.array([d['lengths'][d['train'] & (d['target']==i)].mean() for i in range(12)])
        length_scores=-np.abs(d['lengths'][:,None]-length_means[None,:])
        length_val=accuracy(length_scores,d,'feature_validation')
        for entry in metadata[key]['layers']:
            h=states(key,entry)
            scores,_=fit(h,d,False);plain=accuracy(scores,d,'feature_validation')
            scores,_=fit(h,d,True);adjusted=accuracy(scores,d,'feature_validation')
            row={'model_key':key,'layer':entry['layer'],'n_layers':len(metadata[key]['layers']),
                 'validation_world_correct_3of4':adjusted['world_correct_3of4'],
                 'validation_n_worlds':adjusted['n_worlds'],'validation_world_accuracy_length_adjusted':adjusted['world_accuracy_3of4'],
                 'validation_case_accuracy_length_adjusted':adjusted['case_accuracy'],
                 'validation_world_accuracy_unadjusted':plain['world_accuracy_3of4'],
                 'validation_world_accuracy_length_only':length_val['world_accuracy_3of4']}
            records.append(row);layer_rows.append(row)
        choice=min(records,key=lambda r:(-r['validation_world_correct_3of4'],r['layer']))
        choices[key]=choice
        print(json.dumps({'model_all_layers_screened':key,'layers':len(records),'validation_selected_layer':choice['layer']}),flush=True)
    choice_path=OUT/'layer_selection_frozen.json'
    selection={'status':'frozen_before_reserved_test_evaluation','choices':choices,'plan_sha256':sha(frozen)}
    if choice_path.exists():assert load(choice_path)==selection
    else:dump(choice_path,selection)
    csv_write(OUT/'all160_layer_validation.csv',layer_rows)
    # Only after layer selection is frozen do the reserved labels enter any metric.
    feature_rows=[];models=[];arrays={};case_scores={}
    for key in MODELS:
        d=designs[key];layer=choices[key]['layer']
        entry=next(e for e in metadata[key]['layers'] if e['layer']==layer)
        scores,params=fit(states(key,entry),d,True)
        for name,value in params.items():arrays[key+'_'+name]=value
        case_scores[key]=scores.astype(np.float32)
        length_means=np.array([d['lengths'][d['train'] & (d['target']==i)].mean() for i in range(12)])
        baseline=accuracy(-np.abs(d['lengths'][:,None]-length_means[None,:]),d,'reserved_test')
        test=accuracy(scores,d,'reserved_test')
        k=test['world_correct_3of4'];n=test['n_worlds']
        p=sum(math.comb(n,j)*(1/12)**j*(11/12)**(n-j) for j in range(k,n+1))
        models.append({'model_key':key,'selected_layer':layer,'all_layers_screened':len(metadata[key]['layers']),
                       'validation':accuracy(scores,d,'feature_validation'),'reserved_test':test,
                       'length_only_reserved_test':baseline,'binomial_upper_null_p':p})
        for j,family in enumerate(d['families']):
            active=(scores[d['group'],j]>0).sum(1)>=3
            validation=stats.split_metrics(active,d['worlds'],family,'feature_validation')
            test_part=stats.split_metrics(active,d['worlds'],family,'reserved_test')
            feature_rows.append({'model_key':key,'layer':layer,'family':family,'axis_index':j,
                'representation':'dense_discovery_type_mean_direction_after_length_residualization',
                'validation':validation,'reserved_test':test_part,'p':test_part['p_one_sided']})
    for row,p in zip(feature_rows,stats.holm_adjust([r['p'] for r in feature_rows]),strict=True):
        row['holm_p']=p
        def passed(m):return m['positive_hits']>=4 and m['gap']>=.3 and m['length_matched_gap']>=.25
        row['reproduced']=passed(row['validation']) and passed(row['reserved_test']) and p<=.05
    np.savez_compressed(OUT/'selected_dense_directions.npz',**arrays)
    np.savez_compressed(OUT/'case_direction_scores.npz',**case_scores)
    dump(OUT/'case_order.json',{k:metadata[k]['cases'] for k in MODELS})
    dump(OUT/'feature_directions.json',{'directions':feature_rows})
    dump(OUT/'summary.json',{'status':'supplementary_complete','n_raw_layers':160,'n_SAE_checkpoints_completed':len(list((RESULT/'sae').glob('*/k*/layer*/receipt.json'))),
        'full_SAE_scope_complete':False,'models':models,'n_reproduced_dense_type_directions':sum(r['reproduced'] for r in feature_rows),
        'not_individual_SAE_features':True,'scope':plan['limits']})
    flat=[{**{k:v for k,v in r.items() if k not in ('validation','reserved_test')},
           'validation_hits':r['validation']['positive_hits'],'test_hits':r['reserved_test']['positive_hits'],
           'test_background_hits':r['reserved_test']['negative_hits']} for r in feature_rows]
    csv_write(OUT/'feature_directions.csv',flat)
    print(json.dumps({'status':'supplementary_complete','models':models,'directions_reproduced':sum(r['reproduced'] for r in feature_rows)}),flush=True)

if __name__=='__main__':main()
