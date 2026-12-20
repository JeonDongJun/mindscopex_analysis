import numpy as np
import torch
from experiments.jobs.ct_or_observed_causal_20261108 import prefill_editor,orthogonal_unit


def test_prefill_patch_changes_one_position_and_never_decode():
    h=torch.arange(12,dtype=torch.float32).reshape(1,4,3)
    details={};hook=prefill_editor(2,4,lambda before:before+5,details)
    out=hook(None,None,h)
    assert torch.equal(out[0,2],h[0,2]+5)
    assert torch.equal(out[0,[0,1,3]],h[0,[0,1,3]])
    decode=torch.ones(1,1,3)
    assert hook(None,None,decode)is decode
    assert details['prefill_edits']==1


def test_identity_preserves_tensor_and_auxiliary_values():
    h=torch.randn(1,5,8,dtype=torch.bfloat16);aux=object();details={}
    hook=prefill_editor(4,5,lambda before:before,details)
    out=hook(None,None,(h,aux))
    assert isinstance(out,tuple)and out[1]is aux
    assert torch.equal(out[0],h)
    assert details['actual_delta_norm']==0


def test_random_null_has_matched_norm_and_is_orthogonal():
    ref=np.arange(1,33,dtype='float32')
    u=orthogonal_unit(ref,1108)
    assert abs(float(np.linalg.norm(u))-1)<1e-6
    assert abs(float(np.dot(u,ref/np.linalg.norm(ref))))<1e-6
    assert np.array_equal(u,orthogonal_unit(ref,1108))
    assert not np.array_equal(u,orthogonal_unit(ref,2108))
