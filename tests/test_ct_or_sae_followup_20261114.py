"""Verify the causal distinctions that matter for this follow-up."""
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]

def test_code_patch_keeps_original_error_and_error_patch_completes_raw_patch():
    d=np.array([[1.,.4,0.],[0.,1.,.7]])
    zt=np.array([1.,0.,2.]);zc=np.array([0.,3.,1.]);b=np.array([.2,-.3])
    et=np.array([.6,.8]);ec=np.array([-.2,.4]);ht=d@zt+b+et;hc=d@zc+b+ec
    full_code=ht+d@(zc-zt)
    np.testing.assert_allclose(full_code,d@zc+b+et)
    np.testing.assert_allclose(full_code+(ec-et),hc)
    assert not np.allclose(full_code,hc)

def test_natural_steering_dose_does_not_scale_with_residual_norm():
    d=np.array([[1.,.2],[.1,1.]]);mean_delta=np.array([3.,-2.]);fraction=.5
    v=fraction*d@mean_delta
    h1=np.array([1.,1.]);h2=10*h1
    np.testing.assert_allclose((h1+v)-h1,(h2+v)-h2)

def test_screen_and_site_choices_only_use_discovery_metrics():
    base=ROOT/'results/ct_or_sae_followup_20261114'
    screen=json.loads((base/'all_layer_screen.json').read_text())
    assert screen['uses_evaluation']is False
    rows=screen['rows']
    assert len(rows)==64*2*2*2
    sites=json.loads((base/'sites.json').read_text())['sites']
    for site in sites:
        if site['reason']!='best_discovery_contrast':continue
        q=[r for r in rows if r['family']==site['family']and r['top_k']==site['top_k']and r['qualified']]
        q.sort(key=lambda r:(-r['SAE_delta_cosine'],r['relative_delta_error'],-r['layer'],r['anchor']))
        assert(site['layer'],site['anchor'])==(q[0]['layer'],q[0]['anchor'])
