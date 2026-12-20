from pathlib import Path
import importlib.util,json
import numpy as np
from scripts.prepare_ct_or_sae_steering_20261108 import unit,coefficients
ROOT=Path(__file__).resolve().parents[1]

def test_normalization_keeps_sign_and_norm():
    v=np.array([3.,-4.]);u=unit(v)
    np.testing.assert_allclose(np.linalg.norm(u),1,atol=1e-7)
    assert u[0]>0 and u[1]<0

def test_frozen_groups_use_only_discovery_and_same_layer():
    b=ROOT/'results/ct_or_sae_steering_20261108'
    configs=json.loads((b/'candidates.json').read_text())['configs']
    meta=json.loads((b/'metadata.json').read_text())['models'];cache={}
    for c in configs:
        ww={w['world_id']:w for w in meta[c['model_key']]['worlds']}
        worlds=[ww[w]for w in c['discovery_worlds']]
        assert all(w['native_TSP']and w['analysis_split']=='discovery'for w in worlds)
        p=ROOT/'results/ct_or_observed_sae_20261108/recovered/sae'/c['model_key']/f"k{c['top_k']}"/f"layer{c['layer']:02d}"
        if p not in cache:
            with np.load(p/'anchors.npz')as z:cache[p]=(z['indices'],z['values'])
        ids,values=cache[p]
        for f in c['features']:
            delta=coefficients(ids,values,worlds,f['feature_id'],'control')-coefficients(ids,values,worlds,f['feature_id'],'trap')
            assert f['weight']==float(np.median(delta))
        assert len(c['features'])>=2 if c['mode'].startswith('multi')else len(c['features'])==1

def test_hook_edits_only_prefill_and_preserves_identity():
    import torch
    spec=importlib.util.spec_from_file_location('native_helpers',ROOT/'results/ct_or_observed_causal_20261108/recovered/worker_cf_v2.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    diag={};hook=module.prefill_editor(2,4,lambda h:h,diag)
    h=torch.randn(1,4,8,dtype=torch.bfloat16);result=hook(None,None,(h,'cache'))
    assert torch.equal(result[0],h)and result[1]=='cache'and diag['prefill_edits']==1
    decoded=torch.randn(1,1,8,dtype=torch.bfloat16)
    assert hook(None,None,decoded)is decoded
