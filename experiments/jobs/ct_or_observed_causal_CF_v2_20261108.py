"""Frozen native residual patching and heldout type-direction steering.

Directions are residual differences, not SAE features. Oracle state transfer is
a diagnostic. Selection uses discovery worlds only; evaluation is never tuned.
"""
import collections
import copy
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parent


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb')as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()


def load(p):return json.loads(Path(p).read_text(encoding='utf-8'))


def dump(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');t.replace(p)


def append(p,x):
    with Path(p).open('a',encoding='utf-8')as f:f.write(json.dumps(x,ensure_ascii=False)+'\n');f.flush()


def seed(text):return int(hashlib.sha256(text.encode()).hexdigest()[:8],16)


def prefill_editor(position,length,operation,diagnostics):
    """Edit exactly one prefill token; preserve output container and decoding."""
    import torch
    calls=0
    def hook(module,inputs,output):
        nonlocal calls
        calls+=1
        if calls>1:return output
        h=output if isinstance(output,torch.Tensor)else output[0]
        assert h.ndim==3 and h.shape[0]==1 and h.shape[1]==length
        before=h[0,position].float();after=operation(before)
        assert after.shape==before.shape and bool(torch.isfinite(after).all())
        changed=h.clone();changed[0,position]=after.to(h.dtype)
        actual=changed[0,position].float()-before
        diagnostics.update(prefill_edits=1,before_norm=float(before.norm()),intended_delta_norm=float((after-before).norm()),
            actual_delta_norm=float(actual.norm()),position=position,sequence_length=length)
        if isinstance(output,torch.Tensor):return changed
        if isinstance(output,tuple):return(changed,*output[1:])
        return[changed,*output[1:]]
    return hook


def orthogonal_unit(reference,random_seed):
    import numpy as np
    u=np.asarray(reference,dtype=np.float64);norm=np.linalg.norm(u)
    if not norm:raise ValueError('Zero reference direction')
    u=u/norm;r=np.random.default_rng(random_seed).standard_normal(u.shape)
    r-=np.dot(r,u)*u;r/=np.linalg.norm(r)
    return r.astype('float32')



def map_counterfactual_grade(case,grade):
    if (case.get('role')=='counterfactual'
        and case['answer_spec']['gold']['type']=='logical_status'
        and case['answer_spec']['gold']['value']=='necessarily_true'
        and 'frozen_semantic_review'in grade):
        assert case['answer_spec']['lure']['value']=='undetermined'
        before=grade['outcome']
        mapped={'correct':'lure','lure':'correct'}.get(before,before)
        grade=copy.deepcopy(grade)
        grade['before_counterfactual_status_mapping']=before
        grade['outcome']=mapped
        grade['counterfactual_status_mapping']='The inherited logical supplement maps undetermined to correct and necessary_true to lure for original tasks; CF gold/lure are reversed.'
    return grade

def run_model(key,plan,allcases,cohorts):
    import numpy as np
    import torch
    import transformers
    from huggingface_hub import snapshot_download
    from scripts import ct_or_observed_runner_20261108 as grader
    out=ROOT/'runs'/key;out.mkdir(parents=True,exist_ok=True)
    assert not(out/'baseline.jsonl').exists(),'Never silently replay an incomplete model stage'
    cfg=plan['models'][key];cache=ROOT/'pinned_models'/key
    dump(ROOT/'status.json',{'model':key,'stage':'download','completed_models':[p.parent.name for p in (ROOT/'runs').glob('*/complete.json')]})
    snapshot=Path(snapshot_download(cfg['id'],revision=cfg['revision'],cache_dir=cache,
        allow_patterns=['*.json','*.safetensors','*.jinja','*.txt','*.model']))
    assert snapshot.name==cfg['revision'] and sha(snapshot/'config.json')==cfg['config_sha256']
    files={p.name:sha(p)for p in snapshot.iterdir()if p.is_file()}
    for shard in cfg['shards']:assert files[shard['path']]==shard['sha256']
    torch.manual_seed(42);torch.set_num_threads(4);torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.set_float32_matmul_precision('highest')
    tokenizer=transformers.AutoTokenizer.from_pretrained(snapshot,local_files_only=True,use_fast=True)
    model=transformers.AutoModelForImageTextToText.from_pretrained(snapshot,local_files_only=True,
        dtype=torch.bfloat16,device_map='cuda:0',attn_implementation='sdpa').eval()
    assert {str(p.dtype)for p in model.parameters()}=={'torch.bfloat16'}
    assert all(p.device.type=='cuda'for p in model.parameters())
    blocks=model.model.language_model.layers;layers=len(blocks);hidden=cfg['hidden_size']
    assert layers==cfg['num_hidden_layers'] and model.config.text_config.hidden_size==hidden
    stop=set()
    for s in(tokenizer.eos_token_id,model.generation_config.eos_token_id):stop.update(s if isinstance(s,list)else[s])
    stop=sorted(t for t in stop if type(t)is int);assert stop
    keep={tokenizer.convert_tokens_to_ids(t)for t in('<think>','</think>')}
    drop=(set(tokenizer.all_special_ids)|set(stop))-keep
    dump(out/'model_receipt.json',{'model_id':cfg['id'],'revision':cfg['revision'],'snapshot_files_sha256':files,
        'BF16_unquantized':True,'cpu_offload':False,'layers':layers,'hidden_size':hidden,
        'gpu':torch.cuda.get_device_name(0),'gpu_bytes':torch.cuda.get_device_properties(0).total_memory,
        'packages':{n:importlib.metadata.version(n)for n in('torch','transformers','accelerate','huggingface-hub','numpy')},
        'worker_sha256':sha(__file__),'plan_sha256':sha(ROOT/'plan_v2.json'),
        'chat_template_sha256':hashlib.sha256(tokenizer.chat_template.encode()).hexdigest(),
        'generation_stop_ids':stop,'enable_thinking':False,'do_sample':False,'batch_size':1,'seed':42,'TF32':False})
    cases={c['case_id']:c for c in allcases if c['model_key']==key};lookup={w['world_id']:w for w in cohorts[key]}
    prompts={}
    for cid,c in cases.items():
        messages=[{'role':'system','content':plan['system']},{'role':'user','content':c['question']}]
        text=tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
        assert text.endswith('<think>\n\n</think>\n\n')
        encoded=tokenizer(text,add_special_tokens=False,return_offsets_mapping=True)
        a=text.index(c['question']);b=a+len(c['question'])
        u=max(i for i,(x,y)in enumerate(encoded['offset_mapping'])if y>x and x<b and y>a)
        prompts[cid]={'text':text,'input_ids':encoded['input_ids'],'positions':[len(encoded['input_ids'])-1,u]}
    dump(out/'prompts.json',prompts)
    baseline={};states={};generations=0;probe_count=0
    def status(stage,**kwargs):dump(ROOT/'status.json',dict(model=key,stage=stage,full_generations=generations,probe_forwards=probe_count,**kwargs))
    def generate(cid,site=None,operation=None,capture=False,probe=False):
        nonlocal generations,probe_count
        p=prompts[cid];handles=[];captured={};diagnostics={}
        if capture:
            for l,block in enumerate(blocks):
                def cap(module,inputs,output,index=l):
                    if index not in captured:
                        h=output if isinstance(output,torch.Tensor)else output[0]
                        assert h.shape[1]==len(p['input_ids'])
                        captured[index]=h[0,p['positions']].detach().cpu().view(torch.uint16).numpy().copy()
                handles.append(block.register_forward_hook(cap))
        if site is not None:
            l,anchor=site;pos=p['positions'][anchor]
            handles.append(blocks[l].register_forward_hook(prefill_editor(pos,len(p['input_ids']),operation,diagnostics)))
        x=torch.tensor([p['input_ids']],device='cuda:0');start=time.monotonic()
        try:
            with torch.inference_mode():
                g=model.generate(input_ids=x,attention_mask=torch.ones_like(x),do_sample=False,num_beams=1,
                    max_new_tokens=1 if probe else 64,use_cache=True,past_key_values=None,eos_token_id=stop,
                    pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
                    repetition_penalty=1.0,return_dict_in_generate=True,output_scores=probe)
            ids=g.sequences[0,len(p['input_ids']):].tolist()
            assert g.sequences[0,:len(p['input_ids'])].tolist()==p['input_ids']
            text=tokenizer.decode([t for t in ids if t not in drop],skip_special_tokens=False,clean_up_tokenization_spaces=False)
            ended=bool(ids and ids[-1]in stop);truncated=len(ids)>=64 and not ended
            if probe:
                probe_count+=1
                return g.scores[0][0].float().cpu().numpy(),ids,diagnostics
            generations+=1;assert generations<=plan['max_generated_answers_per_model']
            ev={'reasoning_tokens':0,'trace_fields':[],'visible_thinking_tags':'<think>'in text or'</think>'in text}
            grade=grader.grade(cases[cid],text,'length'if truncated else'stop',ev)
            grade=map_counterfactual_grade(cases[cid],grade)
            row={'case_id':cid,'world_id':cases[cid]['scenario_id'],'family':cases[cid]['family'],'role':cases[cid]['role'],
                'model_key':key,'analysis_split':cases[cid]['analysis_split'],'response':text,'generated_ids':ids,
                'generated_tokens':len(ids),'eos_terminated':ended,'truncated':truncated,'grade':grade,
                'native_OFF_template_verified':True,'visible_thinking_tags':ev['visible_thinking_tags'],
                'valid':not truncated and not ev['visible_thinking_tags']and bool(text.strip()),
                'elapsed_seconds':time.monotonic()-start,'site':list(site)if site is not None else None,'edit':diagnostics}
            if capture:
                assert len(captured)==layers
                states[cid]=np.stack([captured[l]for l in range(layers)])
            if site is not None:assert diagnostics['prefill_edits']==1
            if generations%10==0:status('generating',last_case=cid)
            return row
        finally:
            for h in handles:h.remove()
            del x
    def hstate(cid,site):
        l,a=site
        return torch.from_numpy(states[cid][l,a].copy()).view(torch.bfloat16).float().numpy()
    def operation_for(vector,kind='patch',fraction=None,sign=1):
        v=torch.from_numpy(np.asarray(vector,dtype='float32')).to('cuda:0')
        if kind=='patch':return lambda before:v
        if kind=='delta':return lambda before:before+v
        assert kind=='steer'
        return lambda before:before+sign*fraction*before.norm()*v
    def correct(r):return r['valid']and r['grade']['outcome']=='correct'
    def islure(r):return r['valid']and r['grade']['outcome']=='lure'
    # Every source-selected pair is freshly revalidated in this exact model.
    status('baseline',expected=len(cases))
    for cid in cases:
        row=generate(cid,capture=True);baseline[cid]=row;append(out/'baseline.jsonl',row)
    np.savez_compressed(out/'baseline_states.npz',**states)
    eligible=[];cf_correct=set()
    for w in cohorts[key]:
        cc=w['case_ids'];live=correct(baseline[cc['control']])and islure(baseline[cc['trap']])
        if live:eligible.append(w)
        if'counterfactual'in cc and correct(baseline[cc['counterfactual']]):cf_correct.add(w['world_id'])
    dump(out/'revalidation.json',{'source_TSP':len(cohorts[key]),'native_TSP':len(eligible),
        'worlds':[dict(w,native_TSP=w in eligible,control_outcome=baseline[w['case_ids']['control']]['grade']['outcome'],
            trap_outcome=baseline[w['case_ids']['trap']]['grade']['outcome'])for w in cohorts[key]]})
    byfamily=collections.defaultdict(list)
    for w in eligible:byfamily[w['family']].append(w)
    def token_sets(c):
        g=list(c['answer_spec']['gold']['aliases']);l=list(c['answer_spec']['lure']['aliases'])
        if c['answer_spec']['gold']['type']=='logical_status':
            g+=['Cannot be determined','Insufficient information','Undetermined','Not necessarily true','Unknown']
            l+=['True','Yes','Necessarily true','Must be true','Logically entailed','It follows']
        if c['answer_spec']['gold']['type']=='no_such_event':g+=['No such entry occurred','No entry','No ticket','None']
        def tokens(xx):
            return{tokenizer.encode(x,add_special_tokens=False)[0]for x in xx if x and tokenizer.encode(x,add_special_tokens=False)}
        gg,ll=tokens(g),tokens(l);overlap=gg&ll;return sorted(gg-overlap),sorted(ll-overlap)
    def margin(logits,sets):
        gg,ll=sets
        if not gg or not ll:return None
        x=torch.from_numpy(logits)
        return float(torch.logsumexp(x[gg],0)-torch.logsumexp(x[ll],0))
    banks={};selection={}
    for family,ww in byfamily.items():
        train=sorted([w for w in ww if w['analysis_split']=='discovery'],key=lambda w:seed(key+'|'+w['world_id']))
        singleton=[w for w in ww if w['analysis_split']=='exploratory_only']
        if not train:
            if singleton:
                banks[family]={'train':[],'sites':[(layers-1,0),(max(0,3*layers//4-1),1)],'exploratory_only':True}
            continue
        probes=train[:plan['probe_discovery_cap']];sums=collections.defaultdict(list);effects={}
        status('all_layer_probe',family=family,discovery_worlds=len(probes),layers=layers,anchors=2)
        for w in probes:
            cc=w['case_ids'];tc=cc['trap'];sets=token_sets(cases[tc])
            base_logits,base_ids,_=generate(tc,probe=True)
            assert base_ids==baseline[tc]['generated_ids'][:1]
            base=margin(base_logits,sets)
            if base is None:
                append(out/'probe_exclusions.jsonl',{'world_id':w['world_id'],'reason':'No discriminative first-token alias sets'})
                continue
            for layer in range(layers):
                for anchor in(0,1):
                    site=(layer,anchor);v=hstate(cc['control'],site)
                    logits,ids,diag=generate(tc,site,operation_for(v),probe=True)
                    new=margin(logits,sets);gain=new-base;sums[site].append(gain)
                    append(out/'layer_probes.jsonl',{'family':family,'world_id':w['world_id'],'site':list(site),
                        'baseline_margin':base,'patched_margin':new,'gain':gain,'next_token':ids,'edit':diag})
                if layer%8==0:status('all_layer_probe',family=family,layer=layer,world=w['world_id'])
        ordered=sorted(sums,key=lambda x:(-float(np.mean(sums[x])),x[0],x[1]))
        sites=ordered[:plan['sites_per_family']]if ordered else[(layers-1,0),(max(0,3*layers//4-1),1)]
        bank={'train':[w['world_id']for w in train],'sites':sites,'exploratory_only':False,
            'probe_worlds':[w['world_id']for w in probes],'probe_mean_gain':{f'{l}:{a}':float(np.mean(sums[(l,a)]))for l,a in ordered}}
        banks[family]=bank
    dump(out/'probe_site_banks.json',banks)
    # Select a patch site and one steering strength on discovery full answers.
    for family,bank in banks.items():
        train=[lookup[w]for w in bank['train']];sites=[tuple(s)for s in bank['sites']]
        patch_results=[];steer_results=[];directions={}
        for site in sites:
            successes=0
            for w in train:
                cc=w['case_ids'];v=hstate(cc['control'],site)
                r=generate(cc['trap'],site,operation_for(v));r.update(condition='discovery_control_patch',family_bank=family)
                append(out/'discovery.jsonl',r);successes+=correct(r)
            patch_results.append({'site':list(site),'corrected':successes,'n':len(train)})
            if len(train)<plan['min_discovery_for_steering']:continue
            # Discovery readout is leave-one-world-out: never steer a training
            # target using its own control/trap state difference.
            mean=np.mean([hstate(w['case_ids']['control'],site)-hstate(w['case_ids']['trap'],site)for w in train],axis=0)
            norm=float(np.linalg.norm(mean))
            if norm<=1e-8:continue
            directions[site]=mean/norm
            for fraction in plan['steering_budget_fractions']:
                corrected=damaged=cf_damaged=0;support=0
                for w in train:
                    donors=[u for u in train if u['world_id']!=w['world_id']]
                    v=np.mean([hstate(u['case_ids']['control'],site)-hstate(u['case_ids']['trap'],site)for u in donors],axis=0)
                    n=float(np.linalg.norm(v))
                    if n<=1e-8:continue
                    v=v/n;cc=w['case_ids'];support+=1
                    for role in('trap','control','counterfactual'):
                        if role not in cc or(role=='counterfactual'and w['world_id']not in cf_correct):continue
                        r=generate(cc[role],site,operation_for(v,'steer',fraction));r.update(condition='discovery_steering',fraction=fraction,family_bank=family,leave_one_world_out=True)
                        append(out/'discovery.jsonl',r)
                        if role=='trap':corrected+=correct(r)
                        elif role=='control':damaged+=not correct(r)
                        else:cf_damaged+=not correct(r)
                steer_results.append({'site':list(site),'fraction':fraction,'corrected':corrected,'control_damaged':damaged,
                    'CF_damaged':cf_damaged,'net':corrected-damaged-cf_damaged,'n':support})
        patch=min(patch_results,key=lambda r:(-r['corrected'],r['site']))
        steer=min(steer_results,key=lambda r:(-r['net'],-r['corrected'],r['fraction'],r['site']))if steer_results else None
        selected={'family':family,'train_worlds':bank['train'],'patch':patch,'steering':steer,
            'patch_candidates':patch_results,'steering_candidates':steer_results,'exploratory_only':bank['exploratory_only']}
        if steer:
            direction=directions[tuple(steer['site'])]
            np.save(out/f'direction_{family}.npy',direction)
            selected['direction_file']=f'direction_{family}.npy';selected['direction_sha256']=sha(out/selected['direction_file'])
            selected['steering_positive_training_net']=steer['net']>0
        selection[family]=selected
        dump(out/'frozen_selection.json',{'families':selection,'evaluation_outputs_used':False})
    # Evaluation-only free generations, after sites and strengths are frozen.
    validation_rows=0
    for family,selected in selection.items():
        train=[lookup[w]for w in selected['train_worlds']]
        targets=[w for w in byfamily[family]if w['analysis_split']in('evaluation','exploratory_only')]
        site=tuple(selected['patch']['site'])
        status('evaluation',family=family,worlds=len(targets))
        def save(r,condition,w,**meta):
            nonlocal validation_rows
            r.update(condition=condition,family_bank=family,target_world=w['world_id'],**meta)
            append(out/'evaluation.jsonl',r);validation_rows+=1
        for w in targets:
            cc=w['case_ids'];wid=w['world_id'];control_h=hstate(cc['control'],site);trap_h=hstate(cc['trap'],site)
            roles=['trap','control']+(['counterfactual']if wid in cf_correct else[])
            for role in roles:
                # Exact no-op catches hook, cache, and decoding-scope mistakes.
                r=generate(cc[role],site,lambda h:h);assert r['generated_ids']==baseline[cc[role]]['generated_ids']
                save(r,'identity',w)
            for role in roles:
                r=generate(cc[role],site,operation_for(control_h))
                save(r,'same_case_control_patch',w,oracle_target_control=True,
                    counterfactual_mismatched_donor_probe=role=='counterfactual')
            r=generate(cc['control'],site,operation_for(trap_h));save(r,'reverse_trap_to_control_patch',w)
            if train:
                donor=min(train,key=lambda u:seed(wid+'|'+u['world_id']))
                r=generate(cc['trap'],site,operation_for(hstate(donor['case_ids']['control'],site)))
                save(r,'other_discovery_control_patch',w,donor_world=donor['world_id'])
            if wid in cf_correct:
                r=generate(cc['trap'],site,operation_for(hstate(cc['counterfactual'],site)))
                save(r,'same_case_counterfactual_patch',w,mismatched_donor=True)
            delta=control_h-trap_h;delta_norm=float(np.linalg.norm(delta))
            for null_seed in plan['random_seeds']:
                if delta_norm<=1e-8:continue
                v=orthogonal_unit(delta,seed(f'{key}|{family}|{wid}|patch|null{null_seed}'))*delta_norm
                r=generate(cc['trap'],site,operation_for(v,'delta'))
                save(r,'patch_random_norm',w,null_seed=null_seed,intended_norm=delta_norm)
            if selected['steering']:
                st=selected['steering'];ss=tuple(st['site']);fraction=st['fraction']
                direction=np.load(out/selected['direction_file'])
                assert abs(float(np.linalg.norm(direction))-1)<1e-5
                conditions=[('positive_type_steering',direction,1,None),('negative_type_steering',direction,-1,None)]
                for null_seed in plan['random_seeds']:
                    v=orthogonal_unit(direction,seed(f'{key}|{family}|{ss}|steer|null{null_seed}'))
                    conditions.append(('steer_random_norm',v,1,null_seed))
                for name,v,sign,null_seed in conditions:
                    for role in roles:
                        r=generate(cc[role],ss,operation_for(v,'steer',fraction,sign))
                        save(r,name,w,fraction=fraction,sign=sign,null_seed=null_seed,
                            direction_uses_target_world=False,discovery_donor_count=len(train))
    artifacts={p.name:{'sha256':sha(p),'bytes':p.stat().st_size}for p in out.iterdir()if p.is_file()}
    dump(out/'complete.json',{'complete':True,'model_key':key,'source_TSP':len(cohorts[key]),'native_TSP':len(eligible),
        'baseline_generations':len(baseline),'all_full_generations':generations,'probe_forwards':probe_count,
        'evaluation_rows':validation_rows,'selected_families':len(selection),'all_identity_checks_passed':True,'artifacts':artifacts})
    # Release only this job's verified private cache; no shared cache is touched.
    model=None;gc.collect();torch.cuda.empty_cache()
    resolved=cache.resolve();base=(ROOT/'pinned_models').resolve()
    assert resolved.is_relative_to(base)and resolved!=base
    shutil.rmtree(resolved)
    status('model_complete',source_TSP=len(cohorts[key]),native_TSP=len(eligible))


def main():
    plan=load(ROOT/'plan_v2.json');assert sha(__file__)==plan['worker_sha256']
    for p,h in plan['source_sha256'].items():assert sha(ROOT/p)==h,p
    assert sha(ROOT/'cases.json')==plan['cases_sha256'] and sha(ROOT/'cohorts.json')==plan['cohorts_sha256']
    dump(ROOT/'status.json',{'stage':'installing'})
    r=subprocess.run([sys.executable,'-m','pip','install','--quiet','transformers==5.21.0','accelerate','safetensors','huggingface_hub'],capture_output=True,text=True)
    if r.returncode:raise RuntimeError('Install failed: '+r.stderr[-1600:])
    os.environ['HF_HUB_DISABLE_PROGRESS_BARS']='1';os.environ['HF_HUB_DISABLE_TELEMETRY']='1'
    allcases=load(ROOT/'cases.json')['cases'];cohorts=load(ROOT/'cohorts.json')
    for key in plan['model_order']:
        if(ROOT/'runs'/key/'complete.json').exists():continue
        run_model(key,plan,allcases,cohorts)
    dump(ROOT/'complete.json',{'complete':True,'models':plan['model_order'],'all_old_datasets_unchanged':True,
        'per_model':{k:load(ROOT/'runs'/k/'complete.json')for k in plan['model_order']}})
    dump(ROOT/'status.json',{'stage':'complete','models':plan['model_order']})


if __name__=='__main__':
    try:main()
    except Exception as e:
        dump(ROOT/'error.json',{'type':type(e).__name__,'message':str(e)[:1800]})
        raise
