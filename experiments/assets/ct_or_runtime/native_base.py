"""Native BF16 Qwen OFF baseline and reusable, full-answer causal probes.

Only a separately uploaded release.json can authorize holdout generation.
"""
from pathlib import Path
import collections, gc, hashlib, json, os, re, sys, time, traceback
from fractions import Fraction
ROOT=Path(__file__).resolve().parent
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb')as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def dump(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(x,ensure_ascii=False,indent=2));t.replace(p)
def append(p,x):
    with Path(p).open('a',encoding='utf-8')as f:f.write(json.dumps(x,ensure_ascii=False)+'\n');f.flush();os.fsync(f.fileno())
def normalize(text,kind):
    s=text.strip()
    if s.startswith('```')and s.endswith('```'):s='\n'.join(s.splitlines()[1:-1]).strip()
    if kind=='number':
        s=s.strip(' \t\r\n"\'`$').removesuffix('%').strip().removesuffix('.').replace(',','')
        if not re.fullmatch(r'[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:\s*/\s*[+-]?\d+)?',s):return None
        try:return Fraction(s.replace(' ',''))
        except(ValueError,ZeroDivisionError):return None
    def entity(v):return re.sub(r'\s+',' ',v.casefold()).strip(' \n\t."\'`')
    if kind=='entity':return entity(s)
    s=re.sub(r'\band\b',',',s.strip(' \n\t{}[]."\'`'),flags=re.I)
    vv=[entity(t)for t in re.split('[,;\n]+',s)if t.strip()]
    return frozenset(vv)if vv and len(vv)==len(set(vv))else None
def canonical(spec,role):return ','.join(spec[role])if spec['kind']=='set'else spec[role]
def extract_final(text,kind):
    def strip_md(s):return s.strip().strip('`* _').strip()
    fields=list(re.finditer(r'(?im)^\s*(?:\*\*)?FINAL(?:\s+ANSWER)?\s*(?:\*\*)?\s*:\s*',text))
    if fields:return strip_md(text[fields[-1].end():].strip()),'explicit_FINAL'
    entire=strip_md(text)
    if normalize(entire,kind)is not None and(kind!='entity'or len(entire.split())<=3):return entire,'entire_response'
    lines=[strip_md(x)for x in text.splitlines()if x.strip()]
    if lines and normalize(lines[-1],kind)is not None and(kind!='entity'or len(lines[-1].split())<=3):return lines[-1],'standalone_last_line'
    return'','unresolved'
def grade(spec,text,truncated=False):
    if truncated:return{'outcome':'truncated','normalized':None}
    # Same primary extraction grammar as frozen frontier protocol2.
    answer,rule=extract_final(text,spec['kind'])
    if not answer:return{'outcome':'manual_review','normalized':None,'final_extraction':rule}
    v=normalize(answer,spec['kind']);g=normalize(canonical(spec,'gold'),spec['kind']);l=normalize(canonical(spec,'lure'),spec['kind'])
    o='correct'if v==g else'lure'if v==l else'manual_review'if v is None or(spec['kind']=='entity'and len(v.split())>3)else'other_incorrect'
    return{'outcome':o,'normalized':None if v is None else sorted(v)if isinstance(v,frozenset)else str(v),'extracted_final':answer,'final_extraction':rule}

class Native:
    def __init__(self,key,plan,status):
        import numpy as np,torch,transformers
        from huggingface_hub import snapshot_download
        self.torch=torch;self.np=np;self.key=key;self.plan=plan;self.status=status;cfg=plan['models'][key]
        torch.set_grad_enabled(False);torch.set_num_threads(4);torch.manual_seed(42)
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.set_float32_matmul_precision('highest')
        assert torch.cuda.get_device_properties(0).total_memory>20*1024**3
        status('model_verify',model=key)
        snap=Path(snapshot_download(cfg['id'],revision=cfg['revision'],cache_dir=ROOT/'private_model',allow_patterns=['*.json','*.safetensors','*.jinja','*.txt','*.model'],local_files_only=True))
        assert snap.name==cfg['revision']and sha(snap/'config.json')==cfg['config_sha256']
        for s in cfg['shards']:assert sha(snap/s['path'])==s['sha256']
        status('model_load',model=key)
        self.model=transformers.AutoModelForImageTextToText.from_pretrained(snap,local_files_only=True,dtype=torch.bfloat16,device_map='cuda:0',attn_implementation='sdpa').eval()
        assert all(p.device.type=='cuda'and p.dtype==torch.bfloat16 for p in self.model.parameters())
        self.tok=transformers.AutoTokenizer.from_pretrained(snap,local_files_only=True,use_fast=True);self.blocks=self.model.model.language_model.layers
        assert len(self.blocks)==cfg['num_hidden_layers']
        self.stop=set()
        for s in(self.tok.eos_token_id,self.model.generation_config.eos_token_id):self.stop.update(s if isinstance(s,list)else[s])
        self.stop=sorted(x for x in self.stop if type(x)is int)
        think={self.tok.convert_tokens_to_ids(t)for t in('<think>','</think>')};self.drop=(set(self.tok.all_special_ids)|set(self.stop))-think
        dump(ROOT/f'model_receipt_{key}.json',{'model':cfg,'GPU':torch.cuda.get_device_name(0),'GPU_bytes':torch.cuda.get_device_properties(0).total_memory,'unquantized_BF16':True,'CPU_offload':False,'thinking':False,'sampling':False,'TF32':False,'torch':torch.__version__,'transformers':transformers.__version__,'baseline_plan_sha256':sha(ROOT/'baseline_plan.json')})
        self.prompts={};self.generations=0
    def prompt(self,c):
        if c['case_id']not in self.prompts:
            text=self.tok.apply_chat_template([{'role':'system','content':self.plan['system']},{'role':'user','content':c['question']}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
            ids=self.tok.encode(text,add_special_tokens=False);iend=self.tok.convert_tokens_to_ids('<|im_end|>');positions=[i for i,t in enumerate(ids)if t==iend]
            assert positions and positions[-1]<len(ids)-1
            self.prompts[c['case_id']]={'input_ids':ids,'text':text,'positions':[positions[-1]-1,len(ids)-1],'position_names':['user_end','prompt_end']}
        return self.prompts[c['case_id']]
    def editor(self,p,layer,delta,mode='prefill',anchor=1,diag=None):
        """Edit full-sequence teacher forcing and cached generation consistently.

        prefill: one prompt anchor only. continuation: anchor prompt_end and each
        subsequent answer-input position. Final block prefill is an immediate-token
        negative control when answer strings share their first token.
        """
        torch=self.torch;v=torch.as_tensor(delta,dtype=torch.float32,device='cuda:0');pos=p['positions'][anchor];n=len(p['input_ids'])
        used=False
        def hook(module,inputs,output):
            nonlocal used
            h=output if isinstance(output,torch.Tensor)else output[0];length=h.shape[1]
            if length>=n:
                if used:raise AssertionError('Repeated full-prefill edit')
                used=True
                indices=[pos]if mode=='prefill'else list(range(n-1,length))
            elif mode=='continuation'and length==1:indices=[0]
            else:return output
            edited=h.clone();edited[:,indices,:]=(h[:,indices,:].float()+v).to(h.dtype)
            if diag is not None:diag['edited_positions']=diag.get('edited_positions',0)+len(indices)
            return edited if isinstance(output,torch.Tensor)else(edited,*output[1:])
        return self.blocks[layer].register_forward_hook(hook)
    def generate(self,c,capture=False,layer=None,delta=None,mode='prefill',anchor=1):
        torch=self.torch;np=self.np;p=self.prompt(c);handles=[];states={};diag={};start=time.monotonic()
        if capture:
            for l,b in enumerate(self.blocks):
                def cap(module,inputs,output,l=l):
                    if l in states:return
                    h=output if isinstance(output,torch.Tensor)else output[0]
                    states[l]=h[0,p['positions']].detach().to(torch.bfloat16).view(torch.uint16).cpu().numpy()
                handles.append(b.register_forward_hook(cap))
        if layer is not None:handles.append(self.editor(p,layer,delta,mode,anchor,diag))
        x=torch.tensor([p['input_ids']],device='cuda:0')
        try:
            with torch.inference_mode():g=self.model.generate(input_ids=x,attention_mask=torch.ones_like(x),do_sample=False,num_beams=1,max_new_tokens=self.plan['max_new_tokens'],use_cache=True,past_key_values=None,eos_token_id=self.stop,pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id,repetition_penalty=1.)
            if layer is not None and mode=='prefill':assert diag.get('edited_positions')==1
            ids=g[0,len(p['input_ids']):].tolist();text=self.tok.decode([i for i in ids if i not in self.drop],skip_special_tokens=False,clean_up_tokenization_spaces=False)
            trunc=len(ids)>=self.plan['max_new_tokens']and not(ids and ids[-1]in self.stop)
            think=bool(re.search(r'</?(?:think|analysis|thinking)\b',text,re.I));result=grade(c['answer_spec'],text,trunc)
            self.generations+=1
            r={'case_id':c['case_id'],'world_id':c['world_id'],'family':c['family'],'role':c['role'],'variant':c['variant'],'partition':c['partition'],'model':self.key,'response':text,'generated_ids':ids,'grade':result,'valid':bool(text.strip())and not trunc and not think,'truncated':trunc,'visible_thinking_tags':think,'edit':diag,'elapsed_seconds':time.monotonic()-start,'prompt_tokens':len(p['input_ids'])}
            return r,np.stack([states[l]for l in range(len(self.blocks))])if capture else None
        finally:
            for h in handles:h.remove()
    def score(self,c,layer=None,delta=None,mode='prefill',anchor=1):
        """Sum full canonical response logP including fixed FINAL prefix and EOT.

        No first-token proxy, no length normalization. Both continuation sequences
        are scored against identical prompt IDs. Full generated answers decide
        policy acceptance; this answer-length-sensitive score only screens sites.
        """
        torch=self.torch;p=self.prompt(c);scores={};lengths={};answer_ids={}
        for role in('gold','lure'):
            answer=self.tok.encode('FINAL: '+canonical(c['answer_spec'],role),add_special_tokens=False)+[self.tok.eos_token_id]
            ids=p['input_ids']+answer;handle=None;diag={}
            if layer is not None:handle=self.editor(p,layer,delta,mode,anchor,diag)
            try:
                x=torch.tensor([ids],device='cuda:0')
                with torch.inference_mode():logits=self.model(input_ids=x,attention_mask=torch.ones_like(x),use_cache=False).logits[0,len(p['input_ids'])-1:-1].float()
                if layer is not None and mode=='prefill':assert diag.get('edited_positions')==1
                y=torch.tensor(answer,device='cuda:0');scores[role]=float(torch.log_softmax(logits,-1).gather(1,y[:,None]).sum());lengths[role]=len(answer);answer_ids[role]=answer
            finally:
                if handle is not None:handle.remove()
        return{'margin':scores['gold']-scores['lure'],'scores':scores,'lengths':lengths,'canonical_ids':answer_ids}
    def close(self):
        del self.model;gc.collect();self.torch.cuda.empty_cache()

def main():
    plan=read(ROOT/'baseline_plan.json');assert sha(ROOT/'worker.py')==plan['worker_sha256'];assert sha(ROOT/'dataset.json')==plan['dataset_sha256']
    def status(stage,**kw):dump(ROOT/'status.json',dict(stage=stage,**kw))
    data=read(ROOT/'dataset.json');assert all(c['partition']=='new_discovery'for c in data['cases'])
    for key in plan['model_order']:
        out=ROOT/'run'/key;out.mkdir(parents=True,exist_ok=True);(out/'states').mkdir(exist_ok=True)
        existing={r['case_id']:r for r in map(json.loads,(out/'baseline.jsonl').read_text().splitlines())}if(out/'baseline.jsonl').exists()else{}
        if(out/'baseline_complete.json').exists():continue
        n=Native(key,plan,status);cases=sorted([c for c in data['cases']if c['variant']==0 and c['role']in('control','trap')],key=lambda c:hashlib.sha256(('baseline-order-1115|'+c['case_id']).encode()).hexdigest())
        assert len(cases)==960
        for c in cases:
            if c['case_id']in existing:continue
            r,s=n.generate(c,capture=True);r['analysis_split']=plan['world_splits'][c['world_id']]
            n.np.savez_compressed(out/'states'/(c['case_id']+'.npz'),states=s)
            r['state_sha256']=sha(out/'states'/(c['case_id']+'.npz'));r['state_shape']=list(s.shape);append(out/'baseline.jsonl',r);existing[c['case_id']]=r
            if len(existing)%10==0:status('discovery_baseline',model=key,completed=len(existing),expected=960)
        rows=list(existing.values());pairs={}
        for r in rows:pairs.setdefault(r['world_id'],{})[r['role']]=r
        tsp=[w for w,rr in pairs.items()if rr['control']['valid']and rr['control']['grade']['outcome']=='correct'and rr['trap']['valid']and rr['trap']['grade']['outcome']=='lure']
        summary={'model':key,'inputs':len(rows),'worlds':len(pairs),'outcomes':dict(collections.Counter(r['role']+'|'+r['grade']['outcome']for r in rows)),'TSP_worlds':tsp,'TSP_by_family':dict(collections.Counter(pairs[w]['trap']['family']for w in tsp)),'baseline_sha256':sha(out/'baseline.jsonl'),'states':len(list((out/'states').glob('*.npz'))),'layers_captured':len(n.blocks),'anchors':['user_end','prompt_end'],'holdout_used':False}
        dump(out/'baseline_complete.json',summary);dump(out/'prompts.json',n.prompts);n.close();status('discovery_model_complete',**summary)
    status('discovery_baselines_complete',holdout_used=False)

if __name__=='__main__':
    try:main()
    except Exception as e:
        dump(ROOT/'error.json',{'error':type(e).__name__,'message':str(e),'traceback':traceback.format_exc()});raise
