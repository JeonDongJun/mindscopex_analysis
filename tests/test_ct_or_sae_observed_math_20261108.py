import numpy as np
import pytest
from scripts.ct_or_sae_observed_math_20261108 import ratio,mine,select,describe,holm


def test_zero_coefficients_are_ties_not_positive_activation():
    np.testing.assert_allclose(ratio([0,3,0],[0,1,2]),[0,.5,-1])
    d=describe([1,0,0]);assert d['positive']==1 and not d['direction_replicated']


def test_discovery_rejects_evaluation_worlds():
    with pytest.raises(AssertionError):mine(None,None,[{'analysis_split':'evaluation'}],{})


def test_fit_filter_precedes_layer_ranking():
    base={'model_key':'27b','family':'conditional_direction','top_k':50,'direction':'control_high','branch':'paired_contrast',
        'discovery_positive':3,'discovery_n':3,'discovery_FVU':.5,'feature_id':1,'discovery_enrichment':0}
    rows=[dict(base,layer=63,discovery_mean_ratio=1.,discovery_fit_qualified=False),
        dict(base,layer=20,discovery_mean_ratio=.8,discovery_fit_qualified=True),
        dict(base,layer=21,discovery_mean_ratio=.6,discovery_fit_qualified=True)]
    assert{r['layer']for r in select(rows)}=={20,21}


def test_holm_adjustment_and_heldout_minimum():
    np.testing.assert_allclose(holm([.01,.04,.2]),[.03,.08,.2])
    assert not describe([1])['direction_replicated']
    assert describe([.5,.6,0])['direction_replicated']
