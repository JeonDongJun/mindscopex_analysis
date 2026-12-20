"""Explicit layer-separated, equal-budget decoder directions and matched nulls."""
import numpy as np


def joint_unit_template(members):
    """Members have layer, positive reference coefficient and one decoder column."""
    result={}
    for member in members:
        layer=int(member['layer']);vector=np.asarray(member['decoder'],dtype=np.float64)
        assert vector.ndim==1 and np.isfinite(vector).all()
        result.setdefault(layer,np.zeros_like(vector))
        result[layer]+=float(member['reference_coefficient'])*vector
    norm=float(np.sqrt(sum(float(x@x) for x in result.values())))
    if not norm>0:raise ValueError('Joint direction cancels to zero')
    return {layer:(vector/norm).astype('float32') for layer,vector in result.items() if np.linalg.norm(vector)>0}


def matched_orthogonal_null(template,seed):
    """Match every edited layer's norm; avoid the joint direction in that layer."""
    rng=np.random.default_rng(seed);result={}
    for layer,raw in sorted(template.items()):
        vector=np.asarray(raw,dtype=np.float64);norm=float(np.linalg.norm(vector))
        q=rng.standard_normal(len(vector));q-=float(q@vector)/(norm*norm)*vector
        qnorm=float(np.linalg.norm(q))
        if not qnorm>0:raise ValueError('Degenerate orthogonal random direction')
        result[layer]=(q*(norm/qnorm)).astype('float32')
    return result


def global_norm(template):return float(np.sqrt(sum(np.square(v,dtype=np.float64).sum() for v in template.values())))
