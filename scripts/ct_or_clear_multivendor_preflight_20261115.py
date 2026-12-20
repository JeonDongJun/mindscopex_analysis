"""Snapshot current candidate catalog and verify OFF routes, without secrets."""
from __future__ import annotations
import argparse,json,os,re,sys,urllib.error
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.openrouter_common import http_json,load_dotenv,write_json,append_jsonl,utc_now,extract_content,read_jsonl
OUT=ROOT/'results/ct_or_clear_multivendor_20261115'
VENDORS=['anthropic','google','x-ai','mistralai','meta-llama','qwen','z-ai','moonshotai']
def main():
    p=argparse.ArgumentParser();p.add_argument('--models',nargs='*');a=p.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    catpath=OUT/'catalog.json'
    if not catpath.exists():write_json(catpath,http_json('https://openrouter.ai/api/v1/models',timeout=60))
    cat=json.loads(catpath.read_text(encoding='utf-8'))
    candidates={v:sorted([m for m in cat['data'] if m['id'].split('/')[0]==v],key=lambda m:m.get('created',0),reverse=True) for v in VENDORS}
    write_json(OUT/'candidate_metadata.json',candidates)
    if not a.models:
        for v,models in candidates.items():
            print(json.dumps({'vendor':v,'latest':[{'id':m['id'],'created':m.get('created'),'reasoning':m.get('reasoning'),'parameters':m.get('supported_parameters'),'pricing':m.get('pricing')} for m in models[:12]]}))
        return
    load_dotenv(ROOT/'.env');key=os.environ.get('OPENROUTER_API_KEY','').strip();assert key,'Missing API credential'
    prior=read_jsonl(OUT/'preflight.jsonl')
    for mid in a.models:
        if any(r['model']==mid for r in prior):continue
        meta=next((m for m in cat['data'] if m['id']==mid),None)
        if not meta:append_jsonl(OUT/'preflight.jsonl',{'model':mid,'status':'not_in_catalog'});continue
        reasoning=meta.get('reasoning') or {}
        if reasoning.get('mandatory'):append_jsonl(OUT/'preflight.jsonl',{'model':mid,'status':'mandatory_reasoning','reasoning':reasoning});continue
        ep=http_json('https://openrouter.ai/api/v1/models/'+mid+'/endpoints',timeout=60)
        write_json(OUT/(mid.replace('/','_')+'_endpoints.json'),ep)
        routes=[e for e in ep['data']['endpoints'] if e.get('status')==0 and 'reasoning' in e.get('supported_parameters',[])]
        preferred={'anthropic':['anthropic'],'google':['google-ai-studio','google-vertex'],'x-ai':['xai'],'mistralai':['mistral'],'qwen':['alibaba','alibaba/intl'],'z-ai':['z-ai'],'moonshotai':['moonshotai'],'meta-llama':['together','deepinfra']}
        tags=preferred.get(mid.split('/')[0],[])
        routes.sort(key=lambda e:(next((i for i,t in enumerate(tags) if e.get('tag')==t),len(tags)),float((e.get('pricing') or {}).get('completion',1))))
        if not routes:append_jsonl(OUT/'preflight.jsonl',{'model':mid,'status':'no_reasoning_supported_route','reasoning':reasoning});continue
        route=routes[0]
        payload={'model':mid,'messages':[{'role':'system','content':'Return only a final answer. No explanation.'},{'role':'user','content':'What is 12 + 17? Give only the number.'}],'reasoning':{'enabled':False,'effort':'none'},'max_tokens':128,'provider':{'only':[route['tag']],'require_parameters':True,'allow_fallbacks':False}}
        row={'model':mid,'utc':utc_now(),'metadata':meta,'route':route,'request':payload}
        try:
            res=http_json('https://openrouter.ai/api/v1/chat/completions',method='POST',headers={'Authorization':'Bearer '+key,'X-Title':'CT-OR multi-vendor OFF verification'},payload=payload,timeout=90)
            msg=res['choices'][0]['message'];u=res.get('usage') or {};text=extract_content(msg)
            rt=(u.get('completion_tokens_details') or {}).get('reasoning_tokens',u.get('reasoning_tokens'))
            traces=[k for k in ['reasoning','reasoning_content','reasoning_details'] if msg.get(k)]
            row.update(response=res,reasoning_tokens=rt,status='PASS' if rt==0 and not traces and not re.search(r'</?(?:think|analysis|thinking)\b',text,re.I) and text.rstrip('.')=='29' and res['choices'][0].get('finish_reason')!='length' and res.get('provider')==route['provider_name'] else 'not_verified')
        except urllib.error.HTTPError as exc:
            row.update(status='http_error',http_status=exc.code,error_body=exc.read().decode(errors='replace')[:1500])
        except Exception as exc:row.update(status='transport_error',error_type=type(exc).__name__)
        append_jsonl(OUT/'preflight.jsonl',row)
        print(json.dumps({k:row.get(k) for k in ['model','status','http_status','reasoning_tokens']}),flush=True)
        if row.get('http_status') in [401,402,403]:break
if __name__=='__main__':main()
