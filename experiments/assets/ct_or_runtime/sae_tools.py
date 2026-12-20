"""Official FP32 SAE operations and discovery-only aligned feature proposals."""
from pathlib import Path
from collections import defaultdict
from fractions import Fraction
import gc,hashlib,json
import numpy as np

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def key(world):return (int(world['oracle']['workers']),str(Fraction(world['answer_spec']['gold'])))
def cosine(a,b):
    den=float(np.linalg.norm(a)*np.linalg.norm(b))
    return None if den==0 else float(np.dot(a,b)/den)

class SAE:
    """Only one encoder CUDA and one decoder CPU/mmap; LLM remains native BF16."""
    def __init__(self,n,checkpoint,run_root):
        from huggingface_hub import hf_hub_download
        from official_encoder import stable_positive_topk
        self.n=n;self.t=n.torch;self.cp=checkpoint;self.topk=stable_positive_topk
        self.root=Path(run_root);self.cache={};self.reference_checked=False
        file=Path(hf_hub_download(checkpoint['repo_id'],checkpoint['filename'],revision=checkpoint['revision'],cache_dir=self.root.parent/'sae_cache'))
        assert file.stat().st_size==checkpoint['bytes'] and sha(file)==checkpoint['sha256']
        data=self.t.load(file,map_location='cpu',weights_only=True,mmap=True)
        if 'state_dict' in data:data=data['state_dict']
        self.enc=data['W_enc'].float().to('cuda:0');self.be=data['b_enc'].float().to('cuda:0')
        self.dec=data['W_dec'].float();self.bd=data['b_dec'].float()
        assert self.enc.shape==(65536,4096) and self.dec.shape==(4096,65536)
        assert not any(x.requires_grad for x in (self.enc,self.be,self.dec,self.bd))
        n.sae=self

    def encode(self,h):
        t=self.t;x=t.as_tensor(h,device='cuda:0',dtype=t.float32)
        if x.ndim==1:x=x[None]
        with t.inference_mode(),t.autocast(device_type='cuda',enabled=False):
            rect=t.relu(x@self.enc.T+self.be);values,ids=self.topk(rect,self.cp['top_k'])
            if not self.reference_checked:
                ref=t.argsort(rect,descending=True,stable=True)[:,:self.cp['top_k']]
                rv=rect.gather(-1,ref)
                assert t.equal(values,rv) and t.equal(ids,ref.where(rv>0,t.full_like(ref,-1)))
                self.reference_checked=True
            z=t.zeros_like(rect);z.scatter_add_(-1,ids.clamp_min(0),values)
        return z[0] if len(z)==1 else z

    def decode(self,z,bias=False):
        t=self.t;x=t.as_tensor(z,device='cpu',dtype=t.float32)
        assert x.shape==(65536,)
        ids=(x!=0).nonzero().flatten()
        v=(self.dec[:,ids]*x[ids][None]).sum(-1) if len(ids) else t.zeros(4096,dtype=t.float32)
        if bias:v=v+self.bd
        return v.numpy()

    def column_norm(self,index):return float(self.dec[:,int(index)].norm())

    def at(self,case,site,folder='discovery'):
        cache_key=(case['case_id'],site['layer'],site['location'],folder)
        if cache_key not in self.cache:
            bits=self.n.load_state(case,site['layer'],site['location'],folder)
            if bits is None:
                self.cache[cache_key]=None
            else:
                h=self.t.from_numpy(bits.copy()).view(self.t.bfloat16).float().numpy()
                assert h.shape==(4096,) and np.isfinite(h).all()
                z=self.encode(h).cpu().numpy();reconstruction=self.decode(z,bias=True)
                self.cache[cache_key]={'bits':bits,'h':h,'z':z,'reconstruction':reconstruction}
        # Never encode an unavailable placeholder: encoder bias would fabricate features.
        return self.cache[cache_key]

    def decomposition(self,c,t,site):
        cc,tt=self.at(c,site),self.at(t,site)
        if cc is None or tt is None:return None
        raw=cc['h']-tt['h'];full=cc['reconstruction']-tt['reconstruction']
        error=(cc['h']-cc['reconstruction'])-(tt['h']-tt['reconstruction'])
        residual=full+error-raw
        # Check exact algebra in float64 separately from measured FP32 cancellation.
        hc,ht,rc,rt=[v.astype(np.float64) for v in (cc['h'],tt['h'],cc['reconstruction'],tt['reconstruction'])]
        reference=(rc-rt)+((hc-rc)-(ht-rt))-(hc-ht)
        round_bound=16*np.finfo(np.float32).eps*(np.abs(cc['h'])+np.abs(tt['h'])+np.abs(cc['reconstruction'])+np.abs(tt['reconstruction'])+1)
        assert np.max(np.abs(reference))<1e-9
        assert (np.abs(residual)<=round_bound).all()
        return {'full_SAE_C_minus_T_oracle':full.astype(np.float32),
                'reconstruction_error_difference_only':error.astype(np.float32),
                'T_reconstruction_only':(tt['reconstruction']-tt['h']).astype(np.float32),
                'algebra_max_absolute_error':float(np.abs(residual).max()),
                'algebra_float64_reference_max_absolute_error':float(np.abs(reference).max()),
                'algebra_FP32_round_bound_max':float(round_bound.max()),
                'raw_norm':float(np.linalg.norm(raw)),'full_SAE_norm':float(np.linalg.norm(full)),
                'error_difference_norm':float(np.linalg.norm(error)),
                'raw_vs_full_SAE_cosine':cosine(raw,full),
                'decoded_raw_norm_ratio':None if not np.linalg.norm(raw) else float(np.linalg.norm(full)/np.linalg.norm(raw))}

    def quality(self,cases,site):
        records=[];hs=[];errors=[];seen=set()
        for c in cases:
            if c['role'] not in ('control','trap') or c['case_id'] in seen:continue
            seen.add(c['case_id']);a=self.at(c,site)
            if a is None:
                records.append({'case_id':c['case_id'],'available':False});continue
            h=a['h'];hat=a['reconstruction'];err=h-hat
            energy=float(np.dot(h,h));error=float(np.dot(err,err))
            records.append({'case_id':c['case_id'],'available':True,'error_energy':error,'state_energy':energy,
                'relative_squared_error':None if energy==0 else error/energy,'reconstruction_cosine':cosine(h,hat),
                'L0':int((a['z']>0).sum())})
            hs.append(h);errors.append(error)
        centered=None;denominator=None
        if hs:
            matrix=np.asarray(hs,dtype=np.float64);mean=matrix.mean(axis=0)
            denominator=float(((matrix-mean)**2).sum())
            centered=None if denominator==0 else float(sum(errors)/denominator)
        return {'cohort':'All available discovery native C/T at this exact layer/location; no calibration/final.',
                'layer':site['layer'],'location':site['location'],'sample_count':len(hs),
                'cohort_centered_denominator':denominator,'sum_squared_reconstruction_error':float(sum(errors)),
                'centered_FVU':centered,'per_state':records,'quality_is_not_a_behavioral_gate':True}

    def contrasts(self,worlds,by_world,fit_ids,both_correct_ids,site):
        wm={w['world_id']:w for w in worlds};raw={};latent={};missing=[]
        for wid in list(dict.fromkeys(fit_ids+both_correct_ids)):
            pair=by_world[wid];c,t=self.at(pair['control'],site),self.at(pair['trap'],site)
            if c is None or t is None:
                missing.append(wid);continue
            latent[wid]=c['z']-t['z'];raw[wid]=c['h']-t['h']
        nuisance=[wid for wid in both_correct_ids if wid in latent]
        nuisance_ok=len(nuisance)>=4 and len({wm[w]['context_family_id'] for w in nuisance})>=2
        cell_z=defaultdict(list);cell_h=defaultdict(list)
        if nuisance_ok:
            for wid in nuisance:
                cell_z[key(wm[wid])].append(latent[wid]);cell_h[key(wm[wid])].append(raw[wid])
        means_z={k:np.mean(v,axis=0,dtype=np.float64).astype(np.float32) for k,v in cell_z.items()}
        means_h={k:np.mean(v,axis=0,dtype=np.float64).astype(np.float32) for k,v in cell_h.items()}
        global_z=np.mean(list(means_z.values()),axis=0,dtype=np.float64).astype(np.float32) if means_z else np.zeros(65536,dtype=np.float32)
        global_h=np.mean(list(means_h.values()),axis=0,dtype=np.float64).astype(np.float32) if means_h else np.zeros(4096,dtype=np.float32)
        adjusted=[];adjusted_raw=[];available_fit=[];estimators=[]
        raw_C=np.zeros((len(fit_ids),65536),dtype=np.float32)
        raw_T=np.zeros_like(raw_C);available=np.zeros(len(fit_ids),dtype=bool)
        for index,wid in enumerate(fit_ids):
            if wid not in latent:
                estimators.append({'world_id':wid,'available':False,'estimator':'unavailable_native_pair'});continue
            pair=by_world[wid];c,t=self.at(pair['control'],site),self.at(pair['trap'],site)
            raw_C[index]=c['z'];raw_T[index]=t['z'];available[index]=True
            cell=key(wm[wid])
            if nuisance_ok and cell in means_z:
                nz,nh=means_z[cell],means_h[cell];est='same_N_gold_cell_mean';matches=len(cell_z[cell])
            elif nuisance_ok:
                nz,nh=global_z,global_h;est='equal_weight_available_N_gold_cell_means';matches=len(nuisance)
            else:nz=np.zeros(65536,dtype=np.float32);nh=np.zeros(4096,dtype=np.float32);est='none_syntax_confounded';matches=0
            adjusted.append(latent[wid]-nz);adjusted_raw.append(raw[wid]-nh);available_fit.append(wid)
            estimators.append({'world_id':wid,'available':True,'N_gold_cell':list(cell),'estimator':est,'matching_world_count':matches})
        matrix=np.asarray(adjusted,dtype=np.float32)
        coefficient=np.mean(matrix,axis=0,dtype=np.float64).astype(np.float32) if len(matrix) else np.zeros(65536,dtype=np.float32)
        raw_vector=np.mean(adjusted_raw,axis=0,dtype=np.float64).astype(np.float32) if adjusted_raw else np.zeros(4096,dtype=np.float32)
        return {'coefficients':coefficient,'raw_vector':raw_vector,'adjusted':matrix,
                'available_fit_ids':available_fit,'all_fit_ids':list(fit_ids),'raw_C':raw_C,'raw_T':raw_T,
                'available_mask':available,'nuisance_gate_pass':nuisance_ok,
                'available_nuisance_ids':nuisance,'omitted_world_ids':missing,'estimators':estimators,
                'raw_arrays_zero_rows_are_unavailable_placeholders_not_observed_latents':True}

    def stable_pool(self,contrasts,worlds,maximum=16):
        wm={w['world_id']:w for w in worlds};all_ids=contrasts['all_fit_ids'];n_all=len(all_ids)
        available_ids=contrasts['available_fit_ids'];matrix=contrasts['adjusted'];coef=contrasts['coefficients']
        if len(available_ids)<4 or len({wm[w]['context_family_id'] for w in available_ids})<2:
            return [],{'feasible':False,'reason':'fewer_than4_available_fit_TSP_or2groups','N_all':n_all,'N_available':len(available_ids)}
        raw_C=contrasts['raw_C'];raw_T=contrasts['raw_T'];available=contrasts['available_mask']
        candidates=[]
        for i in np.flatnonzero(coef!=0):
            sign=1 if coef[i]>0 else -1;nonzero=matrix[:,i]!=0
            stability=float((np.sign(matrix[nonzero,i])==sign).mean()) if nonzero.any() else 0.
            support=available & ((raw_C[:,i]>0)|(raw_T[:,i]>0))
            support_groups={wm[w]['context_family_id'] for j,w in enumerate(all_ids) if support[j]}
            t_support=available & (raw_T[:,i]>0)
            t_groups={wm[w]['context_family_id'] for j,w in enumerate(all_ids) if t_support[j]}
            if stability<.75 or support.sum()<.5*n_all or len(support_groups)<2:continue
            if sign<0 and (t_support.sum()<.5*n_all or len(t_groups)<2):continue
            norm=self.column_norm(i)
            candidates.append({'feature_id':int(i),'coefficient':float(coef[i]),'sign_stability':stability,
                'raw_C_or_T_support_count':int(support.sum()),'raw_C_or_T_support_groups':sorted(support_groups),
                'raw_T_support_count':int(t_support.sum()),'raw_T_support_groups':sorted(t_groups),
                'N_all_fit_TSP':n_all,'N_available_fit_TSP':len(available_ids),
                'decoder_column_norm':norm,'proposal_magnitude':abs(float(coef[i]))*norm})
        candidates.sort(key=lambda q:(-q['proposal_magnitude'],-q['sign_stability'],q['feature_id']))
        return candidates[:maximum],{'feasible':bool(candidates),'qualified_before_cap':len(candidates),
             'N_all':n_all,'N_available':len(available_ids),'pool_ranking':'abs(coefficient)*decoder_norm desc, stability desc, ID asc',
             'nuisance_gate_pass':contrasts['nuisance_gate_pass'],'missing_raw_latents_not_encoded':True}

    def vector(self,ids,coefficients):
        z=np.zeros(65536,dtype=np.float32);z[np.asarray(ids,dtype=np.int64)]=np.asarray(coefficients,dtype=np.float32)
        return self.decode(z,bias=False)

    def close(self):
        self.n.sae=None;self.cache.clear();del self.enc,self.be,self.dec,self.bd
        gc.collect();self.t.cuda.empty_cache()
