"""Independently recompute frozen directions and validate intervention budgets."""
import math
import json
import numpy as np
import torch
from scripts import ct_or_observed_dataset_20261108 as d
from scripts.analyze_ct_or_observed_causal_20261108 import OUT,RECOVERED


def main():
    cohorts=d.read(OUT/'cohorts.json');results=[]
    for folder in (RECOVERED/'runs').iterdir():
        if not(folder/'complete.json').exists():continue
        key=folder.name;worlds={w['world_id']:w for w in cohorts[key]}
        banks=d.read(folder/'frozen_selection.json')['families'];states=np.load(folder/'baseline_states.npz')
        def state(cid,site):
            return torch.from_numpy(states[cid][site[0],site[1]].copy()).view(torch.bfloat16).float().numpy()
        cosines={}
        for family,b in banks.items():
            if not b['steering']:continue
            site=b['steering']['site'];ids=b['train_worlds']
            assert len(ids)>=2 and all(worlds[w]['analysis_split']=='discovery'for w in ids)
            delta=np.mean([state(worlds[w]['case_ids']['control'],site)-state(worlds[w]['case_ids']['trap'],site)for w in ids],axis=0)
            unit=delta/np.linalg.norm(delta);saved=np.load(folder/b['direction_file'])
            np.testing.assert_allclose(unit,saved,rtol=2e-5,atol=1e-6)
            cosines[family]=float(np.dot(unit,saved))
        rows=d.jsonl(folder/'evaluation.jsonl');ratios=[];steering_rows=0
        for r in rows:
            info=r['edit'];before=info['before_norm'];intended=info['intended_delta_norm'];actual=info['actual_delta_norm']
            assert all(math.isfinite(v)for v in(before,intended,actual))and before>0
            assert info['prefill_edits']==1
            if r['condition']in('positive_type_steering','negative_type_steering','steer_random_norm'):
                assert abs(intended/before-r['fraction'])<2e-5
                steering_rows+=1
            if intended>1e-6:ratios.append(actual/intended)
        for r in d.jsonl(folder/'layer_probes.jsonl'):assert all(math.isfinite(r[k])for k in('gain','baseline_margin','patched_margin'))
        results.append({'model':key,'recomputed_direction_cosines':cosines,'steering_budget_rows_verified':steering_rows,
            'actual_over_intended_delta_norm_min':min(ratios)if ratios else None,
            'actual_over_intended_delta_norm_max':max(ratios)if ratios else None,
            'all_probe_values_finite':True,'target_world_never_used_for_evaluation_direction':True})
        states.close()
    d.dump(OUT/'direction_audit.json',{'status':'PASS','models':results})
    print(json.dumps({'status':'PASS','models':results},indent=2))


if __name__=='__main__':main()
