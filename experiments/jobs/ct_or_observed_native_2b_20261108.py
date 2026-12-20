"""Pinned Qwen3.5-2B BF16 native OFF on the fixed138-world transfer panel."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'run'


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()


def dump(p,x):
    q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');q.replace(p)


def main():
    OUT.mkdir(exist_ok=True)
    plan=json.loads((ROOT/'plan.json').read_text())
    assert sha(__file__)==plan['worker_sha256'] and sha(ROOT/'cases.json')==plan['cases_sha256']
    assert not (OUT/'behavior.jsonl').exists(),'Fresh run only; never silently replay a request'
    dump(OUT/'status.json',{'stage':'installing','saved':0})
    pip=subprocess.run([sys.executable,'-m','pip','install','--quiet','transformers==5.21.0','accelerate','safetensors','huggingface_hub'],capture_output=True,text=True)
    if pip.returncode:raise RuntimeError('Dependency install failed: '+pip.stderr[-1800:])
    os.environ['HF_HUB_DISABLE_PROGRESS_BARS']='1';os.environ['HF_HUB_DISABLE_TELEMETRY']='1'
    import torch
    import transformers
    from huggingface_hub import snapshot_download
    assert torch.cuda.is_available()
    assert torch.cuda.is_bf16_supported()
    dump(OUT/'status.json',{'stage':'downloading_pinned_snapshot','saved':0})
    snapshot=Path(snapshot_download(plan['model_id'],revision=plan['revision'],allow_patterns=['*.json','*.safetensors','*.jinja','*.txt','*.model']))
    assert snapshot.name==plan['revision']
    assert sha(snapshot/'config.json')==plan['config_sha256']
    files={p.name:sha(p) for p in snapshot.iterdir() if p.is_file()}
    torch.manual_seed(42);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.set_float32_matmul_precision('highest')
    dump(OUT/'status.json',{'stage':'loading_model','saved':0})
    tokenizer=transformers.AutoTokenizer.from_pretrained(snapshot,local_files_only=True,use_fast=True)
    model=transformers.AutoModelForImageTextToText.from_pretrained(snapshot,local_files_only=True,
        dtype=torch.bfloat16,device_map='cuda:0',attn_implementation='sdpa').eval()
    assert {str(p.dtype) for p in model.parameters()}=={'torch.bfloat16'}
    assert all(p.device.type=='cuda' for p in model.parameters())
    tc=model.config.text_config;assert (tc.num_hidden_layers,tc.hidden_size)==(24,2048)
    stops=set()
    for ids in (tokenizer.eos_token_id,model.generation_config.eos_token_id):stops.update(ids if isinstance(ids,list) else [ids])
    stops=sorted(t for t in stops if type(t)is int);assert stops
    receipt={'model_id':plan['model_id'],'revision':plan['revision'],'snapshot_files_sha256':files,
        'gpu':torch.cuda.get_device_name(0),'dtype':'bfloat16','quantized':False,'cpu_offload':False,
        'model_class':type(model).__name__,'num_hidden_layers':tc.num_hidden_layers,'hidden_size':tc.hidden_size,
        'attn_implementation':'sdpa','tf32_allowed':False,'seed':42,'batch_size':1,'do_sample':False,
        'stop_ids':stops,'chat_template_sha256':hashlib.sha256(tokenizer.chat_template.encode()).hexdigest(),
        'packages':{n:importlib.metadata.version(n) for n in ('torch','transformers','accelerate','huggingface-hub','safetensors')},
        'plan_sha256':sha(ROOT/'plan.json'),'cases_sha256':sha(ROOT/'cases.json'),'worker_sha256':sha(__file__)}
    dump(OUT/'model_receipt.json',receipt)
    cases=json.loads((ROOT/'cases.json').read_text())['cases'];assert len(cases)==276
    suffix='<think>\n\n</think>\n\n'
    for i,c in enumerate(cases):
        messages=[{'role':'system','content':plan['system']},{'role':'user','content':c['question']}]
        prompt=tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
        assert prompt.endswith(suffix),'Native OFF template differs'
        ids=tokenizer.encode(prompt,add_special_tokens=False)
        x=torch.tensor([ids],device='cuda:0');start=time.monotonic()
        with torch.inference_mode():
            generated=model.generate(input_ids=x,attention_mask=torch.ones_like(x),do_sample=False,num_beams=1,
                max_new_tokens=64,use_cache=True,past_key_values=None,eos_token_id=stops,pad_token_id=tokenizer.pad_token_id,
                repetition_penalty=1.0)
        out=generated[0,len(ids):].tolist()
        assert generated[0,:len(ids)].tolist()==ids
        keep={tokenizer.convert_tokens_to_ids(t) for t in ('<think>','</think>')}
        drop=(set(tokenizer.all_special_ids)|set(stops))-keep
        response=tokenizer.decode([t for t in out if t not in drop],skip_special_tokens=False,clean_up_tokenization_spaces=False)
        ended=bool(out and out[-1]in stops)
        row={'case_id':c['case_id'],'parent_scenario_id':c['scenario_id'],'family':c['family'],'role':c['role'],
            'model':'Qwen/Qwen3.5-2B','status':'ok','response':response,'raw_completion':tokenizer.decode(out,skip_special_tokens=False),
            'input_ids':ids,'generated_ids':out,'generated_tokens':len(out),'eos_terminated':ended,
            'truncated':len(out)>=64 and not ended,'native_off_template_verified':True,
            'visible_thinking_tags':'<think>'in response or '</think>'in response,
            'enable_thinking':False,'elapsed_seconds':time.monotonic()-start}
        with (OUT/'behavior.jsonl').open('a',encoding='utf-8')as f:f.write(json.dumps(row,ensure_ascii=False)+'\n')
        dump(OUT/'status.json',{'stage':'generating','saved':i+1,'expected':276,'last_case_id':c['case_id']})
        del generated,x
    dump(OUT/'complete.json',{'complete':True,'rows':276,'model_receipt_sha256':sha(OUT/'model_receipt.json'),
        'behavior_sha256':sha(OUT/'behavior.jsonl'),'cases_sha256':sha(ROOT/'cases.json')})
    dump(OUT/'status.json',{'stage':'complete','saved':276,'expected':276})


if __name__=='__main__':
    try:main()
    except Exception as e:
        OUT.mkdir(exist_ok=True);dump(OUT/'error.json',{'type':type(e).__name__,'message':str(e)[:2000]})
        raise
