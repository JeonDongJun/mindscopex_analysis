"""One-shot, location-aligned native BF16 capture/intervention primitives.

No model is imported or instantiated at module import. The audited worker passes
the root-bound plan and a mandatory ledger callback before invoking Native.
"""
from pathlib import Path
import hashlib,json,re,time
import native_base as base

LOCATIONS=('workforce_fact_end','prompt_end','first_answer_content_prediction')
FIRST_CONTENT=LOCATIONS[2]
ROLES=('control','trap','counterfactual','paraphrase')

def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def dump(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf8');temp.replace(path)

def advance_prefix(previous,decoded):
    """A canonical prefix must be observed before any answer content is emitted."""
    if previous!='not_open':return previous
    if decoded.startswith('FINAL: '):return 'open' if decoded=='FINAL: ' else 'missed_boundary'
    return previous

def capped_add(torch,before,delta,dose,cap):
    """Actual BF16 displacement cap, with bounded rounding backoff and zero fallback."""
    h=before.float();v=torch.as_tensor(delta,device=before.device,dtype=torch.float32)
    hn=float(h.norm());vn=float(v.norm())
    assert hn>0 and torch.isfinite(h).all() and torch.isfinite(v).all()
    scale=float(dose)
    if cap is not None and vn>0:scale=min(scale,float(cap)*hn/vn)
    after=(h+scale*v).to(before.dtype);backoff=0;fallback=False
    while cap is not None and float((after.float()-h).norm())>cap*hn and backoff<8:
        scale*=.99;after=(h+scale*v).to(before.dtype);backoff+=1
    if cap is not None and float((after.float()-h).norm())>cap*hn:
        scale=0.;after=before.clone();fallback=True
    actual=float((after.float()-h).norm())
    assert cap is None or actual<=cap*hn+1e-7
    return after,{'before_norm':hn,'vector_norm':vn,'dose':float(dose),
        'requested_uncapped_ratio':float(dose)*vn/hn,'requested_applied_ratio':scale*vn/hn,
        'actual_delta_norm':actual,'actual_ratio':actual/hn,'scale_after_cap_rounding':scale,
        'backoff_count':backoff,'fallback_zero':fallback,
        'BF16_roundoff_norm':float((after.float()-h-scale*v).norm())}

class Native(base.Native):
    def __init__(self,plan,charge,status,run_root):
        self.plan=plan;self.charge=charge;self.run_root=Path(run_root)
        super().__init__('9b',plan,status)
        from importlib.metadata import version
        for package,expected in plan['software'].items():
            assert version(package)==expected,(package,version(package),expected)
        self.model.requires_grad_(False);self.sae=None
        assert len(self.blocks)==32 and not any(p.requires_grad for p in self.model.parameters())
        dump(self.run_root/'tokenizer_receipt.json',{'stop_token_ids':self.stop,
            'canonical_prefix':'FINAL: ','canonical_prefix_token_ids':self.tok.encode('FINAL: ',add_special_tokens=False),
            'enable_thinking':False,'forced_prefix':False,'greedy':True,
            'model_revision':plan['models']['9b']['revision']})

    def prompt(self,c):
        if c['case_id'] in self.prompts:return self.prompts[c['case_id']]
        p=super().prompt(c);question=c['question'];assert p['text'].count(question)==1
        start=p['text'].index(question)
        encoded=self.tok(p['text'],add_special_tokens=False,return_offsets_mapping=True)
        assert encoded['input_ids']==p['input_ids']
        end=int(c['semantic_anchors']['character_ends']['workforce_fact_end'])
        assert 0<end<=len(question)
        char=start+end-1
        hits=[i for i,(a,b) in enumerate(encoded['offset_mapping']) if a<=char<b]
        assert len(hits)==1,(c['case_id'],char,hits)
        pos=hits[0];n=len(p['input_ids'])
        p.update(anchor_token_positions={'workforce_fact_end':pos,'prompt_end':n-1},
            anchor_proof={'workforce_fact_end':{'question_character_end':end,'template_character_end':start+end,
                'token_index':pos,'token_id':p['input_ids'][pos],'token_offset':encoded['offset_mapping'][pos],
                'scope':c['semantic_anchors']['prefix_scope']['workforce_fact_end']},
                'prompt_end':{'token_index':n-1,'token_id':p['input_ids'][-1],
                    'scope':c['semantic_anchors']['runtime_anchor_scope']['prompt_end']}},
            question_character_start=start,offsets=encoded['offset_mapping'])
        return p

    def state_path(self,case_id,folder='discovery'):
        return self.run_root/folder/'states'/(case_id+'.npz')

    def load_state(self,c,layer,location,folder='discovery'):
        assert location in LOCATIONS and 0<=layer<32
        path=self.state_path(c['case_id'],folder)
        with self.np.load(path) as data:
            i=LOCATIONS.index(location)
            if not bool(data['available'][i]):return None
            bits=data['states'][layer,i].copy()
        return bits

    def generate_one(self,c,*,capture=False,edit=None,record_tag=None,record_logits=False):
        """Edit one actual block output once. Never repeats a prompt vector.

        edit.kind=replace copies donor BF16 bits; add applies a fixed FP32 vector.
        A missing naturally observed answer boundary produces no edit and stays
        in the cohort. Gold/lure are read only AFTER generation for grading.
        """
        assert not (capture and edit is not None),'Full32 capture is native-baseline only; edit traces are separate'
        self.charge('generation');t=self.torch;np=self.np;p=self.prompt(c)
        n=len(p['input_ids']);started=time.monotonic();handles=[]
        ctx={'prefix_ids':[],'prefill':False,'gate':'not_open','boundary_step':False,
             'captured_boundary':False,'edited':False}
        captured={};available=[False,False,False];events=[];pending={};forecast_logits=[]
        def observe(module,args,kwargs):
            ids=kwargs.get('input_ids',args[0] if args else None)
            assert ids is not None and ids.ndim==2 and ids.shape[0]==1
            if ids.shape[1]==n:
                assert not ctx['prefix_ids'] and ids[0].tolist()==p['input_ids']
                ctx['prefill']=True;ctx['boundary_step']=False
            else:
                assert ids.shape[1]==1;ctx['prefill']=False
                ctx['prefix_ids'].append(int(ids[0,0]))
                decoded=self.tok.decode(ctx['prefix_ids'],skip_special_tokens=False,clean_up_tokenization_spaces=False)
                old=ctx['gate'];ctx['gate']=advance_prefix(old,decoded)
                ctx['boundary_step']=old=='not_open' and ctx['gate']=='open'
                if old=='not_open' and ctx['gate']!='not_open':
                    ctx['boundary_prefix_ids']=list(ctx['prefix_ids']);ctx['boundary_prefix_text']=decoded
                    ctx['boundary_forecast_generated_index']=len(ctx['prefix_ids'])
        handles.append(self.model.register_forward_pre_hook(observe,with_kwargs=True))
        if capture:
            for layer,block in enumerate(self.blocks):
                def capture_hook(module,args,output,layer=layer):
                    h=output if isinstance(output,t.Tensor) else output[0]
                    target=captured.setdefault(layer,np.zeros((3,4096),dtype=np.uint16))
                    if ctx['prefill']:
                        assert h.shape[1]>=n
                        for i,name in enumerate(LOCATIONS[:2]):
                            target[i]=h[0,p['anchor_token_positions'][name]].detach().view(t.uint16).cpu().numpy()
                            available[i]=True
                    elif ctx['boundary_step']:
                        target[2]=h[0,0].detach().view(t.uint16).cpu().numpy();available[2]=True
                        ctx['captured_boundary']=True
                handles.append(block.register_forward_hook(capture_hook))
        def edit_hook(module,args,output):
            if ctx['edited'] or edit.get('available') is False:return output
            h=output if isinstance(output,t.Tensor) else output[0];location=edit['location']
            if location==FIRST_CONTENT:
                if not ctx['boundary_step']:return output
                pos=0;pred=len(ctx['prefix_ids']);phase='native_first_content_forecast'
            else:
                if not ctx['prefill']:return output
                pos=p['anchor_token_positions'][location]
                pred=0 if location=='prompt_end' else None
                phase='prompt_prefill'
            before=h[0,pos].detach().clone()
            assert before.dtype==t.bfloat16 and t.isfinite(before.float()).all()
            if edit.get('expected_T_bits') is not None:
                expected=t.from_numpy(np.asarray(edit['expected_T_bits'],dtype=np.uint16).copy()).view(t.bfloat16).to(before.device)
                assert t.equal(before,expected),'Native target state differs from its frozen baseline at matching location'
            if edit['kind']=='replace':
                bits=np.asarray(edit['donor_bits'],dtype=np.uint16)
                assert bits.shape==(4096,)
                after=t.from_numpy(bits.copy()).view(t.bfloat16).to(before.device)
                assert t.isfinite(after.float()).all()
                hn=float(before.float().norm());actual=float((after.float()-before.float()).norm())
                info={'before_norm':hn,'actual_delta_norm':actual,'actual_ratio':actual/hn,
                      'uncapped_direct_replacement':True,'donor_bits_sha256':hashlib.sha256(bits.tobytes()).hexdigest()}
            elif edit['kind']=='add':
                after,info=capped_add(t,before,edit['vector'],edit.get('dose',1.),edit.get('norm_cap_ratio'))
            else:raise ValueError('Unknown one-shot edit kind')
            changed=h.clone();changed[0,pos]=after
            pending.update(before=before,expected=after,pos=pos,pred=pred,phase=phase,info=info)
            ctx['edited']=True
            return changed if isinstance(output,t.Tensor) else (changed,*output[1:])
        def verify_hook(module,args,output):
            if not pending:return
            h=output if isinstance(output,t.Tensor) else output[0]
            before=pending['before'];after=h[0,pending['pos']].detach()
            assert t.equal(after,pending['expected']),'Actual post-hook BF16 differs from requested edit'
            item={**pending['info'],'layer':edit['layer'],'location':edit['location'],'phase':pending['phase'],
                  'token_index_local':pending['pos'],'forecast_generated_index':pending['pred'],
                  'observed_prefix_ids':list(ctx['prefix_ids']),'exact_BF16_expected_match':True}
            saved={'before_bits':before.view(t.uint16).cpu().numpy(),
                   'after_bits':after.view(t.uint16).cpu().numpy()}
            if self.sae is not None:
                zb=self.sae.encode(before);za=self.sae.encode(after)
                ids=list(edit.get('feature_ids',[]));mask=t.zeros_like(zb,dtype=t.bool)
                if ids:mask[ids]=True
                ib=(zb>0).nonzero().flatten();ia=(za>0).nonzero().flatten()
                saved.update(z_before_ids=ib.cpu().numpy().astype(np.int32),z_before_values=zb[ib].cpu().numpy(),
                    z_after_ids=ia.cpu().numpy().astype(np.int32),z_after_values=za[ia].cpu().numpy())
                item.update(latent_reencoded=True,monitor_feature_ids=ids,
                    selected_before=zb[ids].cpu().tolist(),selected_after=za[ids].cpu().tolist(),
                    selected_change_L1=float((za-zb)[mask].abs().sum()),
                    nonselected_change_L1=float((za-zb)[~mask].abs().sum()),
                    L0_before=len(ib),L0_after=len(ia),support_changed=int(((za>0)!=(zb>0)).sum()))
            else:item['latent_reencoded']=False
            assert record_tag,'Every actual edit must have a durable, collision-free trace tag'
            safe_tag=hashlib.sha256(str(record_tag).encode('utf8')).hexdigest()
            path=self.run_root/'edit_states'/(safe_tag+'.npz');path.parent.mkdir(parents=True,exist_ok=True)
            assert not path.exists(),'Never overwrite actual intervention states'
            np.savez_compressed(path,**saved)
            item.update(record_tag=str(record_tag),state_file=path.relative_to(self.run_root.parent).as_posix(),state_sha256=digest(path))
            events.append(item);pending.clear()
        if edit is not None:
            assert edit['location'] in LOCATIONS and 0<=int(edit['layer'])<32
            handles.append(self.blocks[edit['layer']].register_forward_hook(edit_hook))
            handles.append(self.blocks[edit['layer']].register_forward_hook(verify_hook))
        if record_logits:
            assert record_tag,'QA logits require a durable trace tag'
            def logits_hook(module,args,output):
                if ctx['boundary_step']:
                    assert not forecast_logits
                    forecast_logits.append(output.logits[0,-1].detach().float().cpu().numpy())
            handles.append(self.model.register_forward_hook(logits_hook))
        x=t.tensor([p['input_ids']],device='cuda:0')
        try:
            with t.inference_mode():
                g=self.model.generate(input_ids=x,attention_mask=t.ones_like(x),do_sample=False,num_beams=1,
                    max_new_tokens=64,use_cache=True,past_key_values=None,eos_token_id=self.stop,
                    pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id,repetition_penalty=1.)
            ids=g[0,n:].tolist();assert ctx['prefix_ids']==ids[:len(ctx['prefix_ids'])]
            response=self.tok.decode([i for i in ids if i not in self.drop],skip_special_tokens=False,clean_up_tokenization_spaces=False)
            eos=bool(ids and ids[-1] in self.stop);trunc=len(ids)>=64 and not eos
            think=bool(re.search(r'</?(?:think|analysis|thinking)\b',response,re.I))
            grade=base.grade(c['answer_spec'],response,trunc)
            valid=bool(response.strip()) and eos and not trunc and not think and grade['outcome'] in ('correct','lure','other_incorrect')
            assert len(events)<=1
            for event in events:
                j=event['forecast_generated_index']
                if j is None:
                    event.update(actual_forecast_token_id=None,forecast_was_EOS=None,forecast_token_whitespace=None,
                                 generated_forecast_note='Earlier question token; no direct assistant-token forecast is assigned.')
                else:
                    assert 0<=j<len(ids)
                    event.update(actual_forecast_token_id=ids[j],forecast_was_EOS=ids[j] in self.stop,
                                 forecast_token_whitespace=self.tok.decode([ids[j]],skip_special_tokens=False).isspace())
            boundary={k:v for k,v in ctx.items() if k not in ('prefix_ids','prefill','boundary_step')}
            missing_reason=None
            if edit is not None and not events:
                if edit.get('available') is False:missing_reason=edit.get('unavailable_reason','donor_state_unavailable')
                elif edit['location']==FIRST_CONTENT:missing_reason='target_natural_boundary_'+ctx['gate']
                else:missing_reason='target_prompt_anchor_not_observed'
            row={'case_id':c['case_id'],'world_id':c['world_id'],'family':c['family'],'role':c['role'],
                'analysis_split':c['analysis_split'],'context_family_id':c['context_family_id'],
                'model':'9b','response':response,'generated_ids':ids,'grade':grade,'valid':valid,
                'eos_terminated':eos,'truncated':trunc,'visible_thinking_tags':think,
                'output_cap':64,'primary':True,'prompt_tokens':n,'elapsed_seconds':time.monotonic()-started,
                'native_boundary':boundary,'actual_edits':events,'edit_requested':edit is not None,
                'missing_edit_boundary':edit is not None and not events,
                'missing_edit_reason':missing_reason,
                'oracle_donor_case_id':None if edit is None else edit.get('donor_case_id')}
            if record_logits and forecast_logits:
                safe_tag=hashlib.sha256(str(record_tag).encode('utf8')).hexdigest()
                path=self.run_root/'qa_logits'/(safe_tag+'.npz');path.parent.mkdir(parents=True,exist_ok=True)
                assert not path.exists()
                np.savez_compressed(path,logits=forecast_logits[0])
                row.update(first_content_logits_file=path.relative_to(self.run_root.parent).as_posix(),
                    first_content_logits_sha256=digest(path),first_content_raw_argmax=int(forecast_logits[0].argmax()))
            states=None
            if capture:
                assert len(captured)==32
                states={'states':np.stack([captured[i] for i in range(32)]),
                        'available':np.asarray(available,dtype=np.bool_)}
                assert states['states'].shape==(32,3,4096)
                row['capture_locations']=list(LOCATIONS);row['capture_available']=available
                row['first_content_proof']=None if not available[2] else {
                    'native_prefix_ids':ctx['boundary_prefix_ids'],'native_prefix_text':ctx['boundary_prefix_text'],
                    'global_token_index':n+len(ctx['boundary_prefix_ids'])-1,
                    'forecast_generated_index':ctx['boundary_forecast_generated_index'],
                    'scope_source_key':'first_content',
                    'scope':c['semantic_anchors']['runtime_anchor_scope']['first_content']}
            return row,states
        finally:
            for handle in handles:handle.remove()

    def full_answer_score(self,c,*,layer,location,delta,dose=.5,cap=.1,native_prefix_ids):
        """Secondary canonical full-answer LLR; never used for site/policy promotion.

        At first-content the edit is at the same causal prefix boundary. The
        naturally generated prefix is checked before any teacher-forced answer.
        Full-sequence kernels can round differently from cached generation;
        actual free generation remains the behavioral decision.
        """
        t=self.torch;p=self.prompt(c);n=len(p['input_ids']);prefix=self.tok.encode('FINAL: ',add_special_tokens=False)
        assert native_prefix_ids==prefix,'Secondary scoring requires exact native canonical prefix IDs'
        pos=(n+len(prefix)-1) if location==FIRST_CONTENT else p['anchor_token_positions'][location]
        scores={};lengths={};traces={};terminal_scores={}
        for role in ('gold','lure'):
            self.charge('TF')
            answer=self.tok.encode('FINAL: '+base.canonical(c['answer_spec'],role),add_special_tokens=False)
            assert answer[:len(prefix)]==prefix
            ids=p['input_ids']+answer;trace={}
            def hook(module,args,output):
                h=output if isinstance(output,t.Tensor) else output[0]
                assert h.shape[1]==len(ids)
                before=h[0,pos].detach();after,info=capped_add(t,before,delta,dose,cap)
                changed=h.clone();changed[0,pos]=after;trace.update(info)
                return changed if isinstance(output,t.Tensor) else (changed,*output[1:])
            handle=self.blocks[layer].register_forward_hook(hook) if delta is not None else None
            try:
                x=t.tensor([ids],device='cuda:0')
                with t.inference_mode():logits=self.model(input_ids=x,attention_mask=t.ones_like(x),use_cache=False).logits[0,n-1:].float()
                assert logits.shape[0]==len(answer)+1
                target=t.tensor(answer,device='cuda:0')
                logp=t.log_softmax(logits,-1)
                terminal=float(t.logsumexp(logp[-1,self.stop],dim=0))
                scores[role]=float(logp[:-1].gather(1,target[:,None]).sum())+terminal
                terminal_scores[role]=terminal
                lengths[role]=len(answer);traces[role]=trace
            finally:
                if handle is not None:handle.remove()
        return {'margin':scores['gold']-scores['lure'],'scores':scores,'answer_lengths':lengths,
                'location':location,'layer':layer,'secondary_only':True,'edit':traces,
                'terminal_event':'sum probability of any accepted native stop token; no EOS token teacher-forced as input',
                'accepted_stop_token_ids':self.stop,'terminal_logprob':terminal_scores}
