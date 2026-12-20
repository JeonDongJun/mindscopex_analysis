"""Snapshot exact OFF model routes without exposing credentials."""
from __future__ import annotations
import json, os, sys, urllib.error
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.openrouter_common import http_json,load_dotenv,write_json,append_jsonl,utc_now,extract_content
OUT=ROOT/'results/ct_or_clear_20261114';OUT.mkdir(parents=True,exist_ok=True)
MODELS=['openai/gpt-6.1-terra','openai/gpt-6-luna','deepseek/deepseek-v4-pro-0813']
def main():
    cat=http_json('https://openrouter.ai/api/v1/models',timeout=45);write_json(OUT/'catalog.json',cat)
    meta={m:next((x for x in cat['data'] if x['id']==m),None) for m in MODELS};write_json(OUT/'target_metadata.json',meta)
    print(json.dumps({'catalog_models':len(cat['data']),'targets':{m:None if v is None else {'reasoning':v.get('reasoning'),'pricing':v.get('pricing')} for m,v in meta.items()}}),flush=True)
    load_dotenv(ROOT/'.env');key=os.environ.get('OPENROUTER_API_KEY','').strip()
    if not key:write_json(OUT/'preflight_block.json',{'reason':'missing_OPENROUTER_API_KEY'});return
    old=[]
    if (OUT/'preflight.jsonl').exists():old=[json.loads(x) for x in (OUT/'preflight.jsonl').read_text().splitlines()]
    for m,v in meta.items():
        if any(x['model']==m for x in old):continue
        if v is None:continue
        reasoning=v.get('reasoning',{})
        if reasoning.get('mandatory') or 'none' not in reasoning.get('supported_efforts',[]):continue
        end=http_json('https://openrouter.ai/api/v1/models/'+m+'/endpoints',timeout=45);write_json(OUT/(m.replace('/','_')+'_endpoints.json'),end)
        ep=end['data']['endpoints'];tags=['openai'] if m.startswith('openai/') else ['nebius/fp8','deepseek','deepinfra']
        route=next((e for tag in tags for e in ep if e.get('tag')==tag and e.get('status')==0 and 'reasoning' in e.get('supported_parameters',[])),None)
        if not route:print('No eligible route '+m,flush=True);continue
        payload={'model':m,'messages':[{'role':'user','content':'What is 12 + 17? Give only the number.'}],'reasoning':{'enabled':False,'effort':'none'},'max_tokens':64,'provider':{'only':[route['tag']],'require_parameters':True,'allow_fallbacks':False}}
        row={'model':m,'route':route,'utc':utc_now(),'request':payload}
        try:
            response=http_json('https://openrouter.ai/api/v1/chat/completions',method='POST',headers={'Authorization':'Bearer '+key,'X-Title':'CT-OR Clear OFF preflight'},payload=payload,timeout=90)
            row['response']=response;msg=response['choices'][0]['message'];u=response.get('usage',{});rt=(u.get('completion_tokens_details') or {}).get('reasoning_tokens',u.get('reasoning_tokens'))
            trace=any(msg.get(k) for k in ['reasoning','reasoning_content','reasoning_details'])
            row['status']='PASS' if extract_content(msg).rstrip('.')=='29' and rt==0 and not trace and response['choices'][0].get('finish_reason')!='length' else 'not_verified'
            row['reasoning_tokens']=rt
        except urllib.error.HTTPError as exc:row.update(status='http_error',http_status=exc.code)
        except Exception as exc:row.update(status='transport_error',error_type=type(exc).__name__)
        append_jsonl(OUT/'preflight.jsonl',row);print(json.dumps({k:row.get(k) for k in ['model','status','http_status','reasoning_tokens']}),flush=True)
        if row.get('http_status') in [401,402,403]:break
if __name__=='__main__':main()
