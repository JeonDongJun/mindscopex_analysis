"""Discovery-only rules for rewritten TSP contrasts, frozen before SAE encoding."""
from __future__ import annotations
import math
from collections import defaultdict
import numpy as np

EPS=1e-6
ROLES=('source_control','matched_control','candidate','wrapper_replication')


def ratios(control,trap):
    control=np.asarray(control,dtype=np.float64);trap=np.asarray(trap,dtype=np.float64)
    if np.any(control<0) or np.any(trap<0):raise ValueError('Nonnegative TopK coefficients required')
    return np.divide(control-trap,control+trap,out=np.zeros(np.broadcast_shapes(control.shape,trap.shape)),where=(control+trap)>0)


def world_contrasts(coefficients):
    """Shape(world,4,feature); never treat four pairings as independent worlds."""
    c=np.asarray(coefficients)
    if c.ndim!=3 or c.shape[1]!=4:raise ValueError('Four roles per world required')
    control=c[:,:2].mean(axis=1,dtype=np.float64)
    trap=c[:,2:].mean(axis=1,dtype=np.float64)
    return ratios(control,trap),ratios(c[:,:2].min(1),c[:,2:].max(1))


def sparse_coefficients(indices,values,worlds,feature_ids,anchor=0):
    result=np.zeros((len(worlds),4,len(feature_ids)),dtype=np.float32)
    for wi,w in enumerate(worlds):
        for role,case in enumerate(w['indices']):
            ids=indices[case,anchor];v=values[case,anchor];positive=(ids>=0)&(v>0)
            ids,v=ids[positive],v[positive]
            if len(np.unique(ids))!=len(ids):raise ValueError('Duplicate positive sparse ID')
            loc=np.searchsorted(feature_ids,ids);within=loc<len(feature_ids)
            keep=np.zeros(len(ids),dtype=bool);keep[within]=feature_ids[loc[within]]==ids[within]
            result[wi,role,loc[keep]]=v[keep]
    return result


def discover_checkpoint(indices,values,worlds,receipt):
    if any(w['analysis_split']!='discovery' for w in worlds):raise ValueError('Heldout worlds supplied to discovery')
    result=[];coverage=[]
    families=sorted({w['family'] for w in worlds})
    for family in families:
        target=[w for w in worlds if w['family']==family and w['strict_TSP']]
        background=[w for w in worlds if w['family']==family and w['all_four_correct']]
        n=len(target);nb=len(background)
        if not n:
            coverage.append({'checkpoint_id':receipt['checkpoint_id'],'model':receipt['model_key'],'family':family,'TSP_discovery_n':0,'both_correct_discovery_n':nb,'contrast_eligible':0,'enriched_eligible':0})
            continue
        cases=[case for w in target for case in w['indices']]
        ids=indices[cases,0].ravel();fids=np.unique(ids[ids>=0])
        coefficients=sparse_coefficients(indices,values,target,fids)
        r,margin=world_contrasts(coefficients)
        mean=r.mean(0);positive=(r>EPS).sum(0);strong=(margin>EPS).sum(0)
        bgmean=np.zeros(len(fids),dtype=np.float64)
        if nb:bgmean=world_contrasts(sparse_coefficients(indices,values,background,fids))[0].mean(0)
        gap=mean-bgmean
        eligible=(strong>=math.ceil(2*n/3))&(mean>=.2)
        enriched=eligible&(gap>=.1)&(nb>=3)
        coverage.append({'checkpoint_id':receipt['checkpoint_id'],'model':receipt['model_key'],'family':family,'TSP_discovery_n':n,'both_correct_discovery_n':nb,'contrast_eligible':int(eligible.sum()),'enriched_eligible':int(enriched.sum())})
        # Per-checkpoint top2 per branch suffices for later distinct-layer selection.
        for branch,mask in (('TSP_control_high',eligible),('TSP_enriched_control_high',enriched)):
            cols=np.flatnonzero(mask)
            scores=gap if branch=='TSP_enriched_control_high' else mean
            order=np.lexsort((fids[cols],-mean[cols],-strong[cols],-scores[cols]))
            for column in cols[order[:2]]:
                row={k:receipt[k] for k in ('checkpoint_id','model_key','repo_id','revision','layer','top_k','d_sae','checkpoint_sha256','sae_training_target_repo','target_repo_matches','discovery_prompt_end_centered_FVU','discovery_prompt_end_mean_cosine','fit_qualified')}
                row.update(family=family,branch=branch,feature_id=int(fids[column]),discovery_n=n,discovery_both_correct_n=nb,discovery_mean_ratio=float(mean[column]),discovery_positive=int(positive[column]),discovery_strong_positive=int(strong[column]),discovery_strong_fraction=float(strong[column]/n),discovery_mean_strong_margin=float(margin[:,column].mean()),discovery_background_mean_ratio=float(bgmean[column]) if nb else None,discovery_enrichment_gap=float(gap[column]) if nb else None,discovery_control_mean_coefficient=float(coefficients[:,:2,column].mean()),discovery_trap_mean_coefficient=float(coefficients[:,2:,column].mean()),discovery_positive_delta_median=float(np.median(coefficients[:,:2,column].mean(1)-coefficients[:,2:,column].mean(1))))
                row['feature_namespace']=f"{row['repo_id']}@{row['revision']}/layer{row['layer']}/feature{row['feature_id']}"
                result.append(row)
    return result,coverage


def select_candidates(rows):
    groups=defaultdict(list)
    for r in rows:
        if r['fit_qualified']:groups[r['model_key'],r['family'],r['top_k'],r['branch']].append(r)
    selected=[]
    for key,group in sorted(groups.items()):
        enriched=key[-1]=='TSP_enriched_control_high'
        group.sort(key=lambda r:(-(r['discovery_enrichment_gap'] if enriched else r['discovery_mean_ratio']),-r['discovery_strong_fraction'],-r['discovery_mean_ratio'],r['discovery_prompt_end_centered_FVU'],-r['layer'],r['feature_id']))
        layers=set()
        for row in group:
            if row['layer'] in layers:continue
            layers.add(row['layer']);selected.append(dict(row,selection_index=len(selected),bank_rank=len(layers)))
            if len(layers)==2:break
    return selected


def describe(values):
    v=np.asarray(values);n=len(v);positive=int((v>EPS).sum())
    p=sum(math.comb(n,i) for i in range(positive,n+1))/2**n if n else 1.
    return {'n':n,'positive':positive,'negative':int((v<-EPS).sum()),'ties':int((np.abs(v)<=EPS).sum()),'mean_ratio':float(v.mean()) if n else None,'positive_fraction':positive/n if n else None,'unadjusted_sign_p':p}
