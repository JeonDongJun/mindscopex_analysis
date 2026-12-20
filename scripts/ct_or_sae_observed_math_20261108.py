"""Discovery-only SAE contrasts; heldout validation never reselects features."""
import math
from collections import defaultdict
import numpy as np

EPS=1e-6


def ratio(c,t):
    c=np.asarray(c,dtype=np.float64);t=np.asarray(t,dtype=np.float64)
    assert np.all(c>=0)and np.all(t>=0)
    return np.divide(c-t,c+t,out=np.zeros(np.broadcast_shapes(c.shape,t.shape)),where=(c+t)>0)


def sparse_rows(indices,values,rows,fids,anchor=0):
    z=np.zeros((len(rows),len(fids)),dtype=np.float32)
    for j,i in enumerate(rows):
        ids=indices[i,anchor];v=values[i,anchor];keep=(ids>=0)&(v>0);ids=ids[keep];v=v[keep]
        loc=np.searchsorted(fids,ids);ok=loc<len(fids);matches=np.zeros(len(ids),dtype=bool)
        matches[ok]=fids[loc[ok]]==ids[ok];z[j,loc[matches]]=v[matches]
    return z


def contrast(indices,values,worlds,fids,anchor=0):
    c=sparse_rows(indices,values,[w['indices']['control']for w in worlds],fids,anchor)
    t=sparse_rows(indices,values,[w['indices']['trap']for w in worlds],fids,anchor)
    return ratio(c,t),c,t


def mine(indices,values,worlds,receipt):
    assert all(w['analysis_split']=='discovery'for w in worlds),'Heldout input to discovery'
    candidates=[];support=[]
    active=[w for w in worlds if w['native_TSP']]
    for family in sorted({w['family']for w in worlds}):
        target=[w for w in active if w['family']==family];bg=[w for w in active if w['family']!=family]
        n=len(target)
        if n<3:
            support.append({'family':family,'n':n,'background_n':len(bg),'eligible':False});continue
        rows=[w['indices'][role]for w in target for role in('control','trap')]
        ids=indices[rows,0].ravel();fids=np.unique(ids[ids>=0])
        r,c,t=contrast(indices,values,target,fids)
        background=contrast(indices,values,bg,fids)[0].mean(0)if bg else np.zeros(len(fids))
        for sign,name in((1,'control_high'),(-1,'trap_high')):
            rr=sign*r;mean=rr.mean(0);positive=(rr>EPS).sum(0);gap=mean-sign*background
            eligible=(positive>=math.ceil(2*n/3))&(mean>=.2)
            enriched=eligible&(gap>=.1)&(len(bg)>=3)
            support.append({'family':family,'direction':name,'n':n,'background_n':len(bg),'eligible':True,
                'contrast_features':int(eligible.sum()),'enriched_features':int(enriched.sum())})
            for branch,mask in(('paired_contrast',eligible),('type_enriched',enriched)):
                cols=np.flatnonzero(mask);score=gap if branch=='type_enriched'else mean
                order=np.lexsort((fids[cols],-positive[cols],-mean[cols],-score[cols]))
                for col in cols[order[:2]]:
                    candidates.append(dict(receipt,family=family,direction=name,sign=sign,branch=branch,
                        feature_id=int(fids[col]),discovery_n=n,discovery_positive=int(positive[col]),
                        discovery_mean_ratio=float(mean[col]),discovery_enrichment=float(gap[col]),
                        discovery_C_mean=float(c[:,col].mean()),discovery_T_mean=float(t[:,col].mean()),
                        discovery_mean_delta=float((c[:,col]-t[:,col]).mean()),background_n=len(bg)))
    return candidates,support


def select(rows):
    grouped=defaultdict(list)
    # Reconstruction qualification precedes global ranking, never after it.
    for r in rows:
        if r['discovery_fit_qualified']:grouped[(r['model_key'],r['family'],r['top_k'],r['direction'],r['branch'])].append(r)
    result=[]
    for key,rr in sorted(grouped.items()):
        score='discovery_enrichment'if key[-1]=='type_enriched'else'discovery_mean_ratio'
        rr.sort(key=lambda r:(-r[score],-r['discovery_positive']/r['discovery_n'],r['discovery_FVU'],-r['layer'],r['feature_id']))
        used=set()
        for r in rr:
            if r['layer']in used:continue
            used.add(r['layer']);result.append(dict(r,selection_index=len(result),rank=len(used)))
            if len(used)==2:break
    return result


def describe(values):
    v=np.asarray(values,dtype=np.float64);n=len(v);positive=int((v>EPS).sum())
    p=sum(math.comb(n,i)for i in range(positive,n+1))/2**n if n else 1.
    return {'n':n,'positive':positive,'negative':int((v<-EPS).sum()),'ties':int((np.abs(v)<=EPS).sum()),
        'mean_ratio':float(v.mean())if n else None,'sign_p':p,
        'direction_replicated':n>=2 and positive>=math.ceil(2*n/3)and float(v.mean())>=.2}


def holm(pvalues):
    p=np.asarray(pvalues,dtype=np.float64);order=np.argsort(p,kind='stable');out=np.ones(len(p));running=0.
    for rank,i in enumerate(order):
        running=max(running,(len(p)-rank)*p[i]);out[i]=min(1.,running)
    return out
