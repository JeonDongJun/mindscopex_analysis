"""Capture both input anchors at every layer for all rewritten core quartets."""
from __future__ import annotations
import argparse
import gc
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
import time


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()


def dump(path,value):
    t=path.with_suffix(path.suffix+'.tmp');t.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');t.replace(path)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--model',required=True);key=parser.parse_args().model
    source=Path(__file__).resolve().parent;root=source.parent;sys.path.insert(0,str(source))
    import numpy as np
    import torch
    import transformers
    import native_parent as parent
    plan=json.loads((source/'capture_plan.json').read_text());assert sha(__file__)==plan['worker_sha256']
    for name,h in plan['source_sha256'].items():assert sha(source/name)==h,name
    for name,v in plan['software'].items():assert importlib.metadata.version(name)==v,name
    torch.set_grad_enabled(False);torch.manual_seed(42);torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.set_float32_matmul_precision('highest')
    out=root/'runs'/key;out.mkdir(parents=True,exist_ok=True)
    assert not (out/'capture_completion.json').exists()
    proof=json.loads((root/f'snapshot_{key}.json').read_text());snapshot=Path(proof['snapshot_path'])
    for n,h in proof['files_sha256'].items():assert sha(snapshot/n)==h
    tokenizer=transformers.AutoTokenizer.from_pretrained(snapshot,local_files_only=True,use_fast=True)
    model=transformers.AutoModelForImageTextToText.from_pretrained(snapshot,local_files_only=True,dtype=torch.bfloat16,device_map='cuda:0',attn_implementation='sdpa').eval()
    assert {str(p.dtype) for p in model.parameters()}=={'torch.bfloat16'}
    assert {str(p.device) for p in model.parameters()}=={'cuda:0'}
    blocks=model.model.language_model.layers;layers=len(blocks);hidden=plan['models'][key]['hidden_size']
    assert layers==plan['models'][key]['num_hidden_layers']
    cases=json.loads((source/'cases.json').read_text())['cases'];assert len(cases)==700
    old=json.loads((source/f'old_{key}.json').read_text())['cases']
    worlds=json.loads((source/'cohorts.json').read_text())['models'][key]
    strict={w['scenario_id'] for w in worlds if w['strict_TSP']}
    stop=set()
    for x in (tokenizer.eos_token_id,model.generation_config.eos_token_id):stop.update(x if isinstance(x,list) else [x])
    stop=sorted(x for x in stop if isinstance(x,int));assert stop
    states=[np.zeros((len(cases),2,hidden),dtype=np.uint16) for _ in blocks]
    metadata=[];receipts=[];started=time.monotonic()
    for index,case in enumerate(cases):
        cid=case['case_id'];previous=old[cid]
        p=parent.make_prompt(tokenizer,[{'role':'system','content':plan['system']},{'role':'user','content':case['question']}])
        assert p['input_ids']==previous['prompt']['input_ids'],cid
        assert p['text']==previous['prompt']['text'],cid
        text=p['text'];start=text.index(case['question']);end=start+len(case['question'])
        user_end=max(i for i,(a,b) in enumerate(p['offsets']) if a<end and b>start and b>a)
        positions=[len(p['input_ids'])-1,user_end]
        captured=set();handles=[]
        for layer,block in enumerate(blocks):
            def hook(module,inputs,output,l=layer):
                if l not in captured:
                    h=output if isinstance(output,torch.Tensor) else output[0]
                    assert h.shape[1]==len(p['input_ids'])
                    states[l][index]=h[0,positions].detach().cpu().view(torch.uint16).numpy()
                    captured.add(l)
            handles.append(block.register_forward_hook(hook))
        full=case['scenario_id'] in strict
        x=torch.tensor([p['input_ids']],device='cuda:0')
        try:
            with torch.inference_mode():
                generated=model.generate(input_ids=x,attention_mask=torch.ones_like(x),do_sample=False,num_beams=1,max_new_tokens=64 if full else 1,use_cache=True,past_key_values=None,eos_token_id=stop,pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id)[0].tolist()[len(p['input_ids']):]
        finally:
            for h in handles:h.remove()
        assert len(captured)==layers
        assert generated==previous['generated_ids'] if full else generated==previous['generated_ids'][:1],cid
        receipts.append({'index':index,'case_id':cid,'scenario_id':case['scenario_id'],'role':case['rewrite_role'],'strict_TSP':full,'generated_ids':generated,'old_generated_ids':previous['generated_ids'],'comparison':'full_token_equality' if full else 'first_token_equality','passed':True})
        metadata.append({'index':index,'case_id':cid,'scenario_id':case['scenario_id'],'family':case['family'],'role':case['rewrite_role'],'prompt_length':len(p['input_ids']),'anchor_positions':positions,'anchor_token_ids':[p['input_ids'][i] for i in positions],'prompt_ids_sha256':p['ids_sha256']})
        if (index+1)%25==0:
            dump(out/'status.json',{'stage':'capture','model':key,'cases':index+1,'of':700,'elapsed_seconds':time.monotonic()-started})
            print(json.dumps({'model':key,'captured':index+1,'of':700}),flush=True)
    files={};layer_records=[]
    for layer,state in enumerate(states):
        path=out/f'layer{layer:02d}.npz';np.savez_compressed(path,anchors=state)
        record={'path':path.name,'sha256':sha(path),'bytes':path.stat().st_size,'layer':layer,'shape':list(state.shape)}
        files[path.name]={k:record[k] for k in ('sha256','bytes')};layer_records.append(record)
    dump(out/'capture_metadata.json',{'model_key':key,'anchor_names':['prompt_end','user_end'],'hook_point':'post decoder block; before final global RMSNorm','reasoning':'OFF','cases':metadata,'layers':layer_records,'historical_strict_TSP_worlds':sorted(strict)})
    dump(out/'behavior_reproduction.json',{'status':'PASS','full_token_checks':sum(r['strict_TSP'] for r in receipts),'first_token_checks':sum(not r['strict_TSP'] for r in receipts),'rows':receipts,'nonTSP_outcome_labels':'historical adjudicated outputs; only first token newly verified'})
    dump(out/'model_receipt.json',{'model_key':key,'model_id':plan['models'][key]['id'],'revision':plan['models'][key]['revision'],'gpu':torch.cuda.get_device_name(0),'packages':{n:importlib.metadata.version(n) for n in (*plan['software'],'numpy')},'BF16_unquantized':True,'TF32':False,'worker_sha256':sha(__file__),'seed':42,'batch_size':1})
    for name in ('capture_metadata.json','behavior_reproduction.json','model_receipt.json'):
        p=out/name;files[name]={'sha256':sha(p),'bytes':p.stat().st_size}
    dump(out/'capture_completion.json',{'status':'complete','model':key,'cases':700,'layers':layers,'strict_TSP_worlds':len(strict),'full_token_checks':len(strict)*4,'artifacts':files,'elapsed_seconds':time.monotonic()-started})
    del model;states=None;gc.collect();torch.cuda.empty_cache()
    print(json.dumps({'status':'capture_complete','model':key}),flush=True)


if __name__=='__main__':main()
