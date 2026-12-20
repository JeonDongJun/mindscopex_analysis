"""Final provenance, OFF, budget and untouched-template audit."""
import hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.openrouter_common import read_jsonl,extract_content
from scripts.run_ct_or_clear_v02_20261114 import write_json
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    out=ROOT/'results/ct_or_clear_v02_20261114';plan=read(out/'run_plan.json');datafile=ROOT/'experiments/assets/ct_or_clear_v02_20261114/dataset.json';data=read(datafile);assert sha(datafile)==plan['dataset_sha256'];assert sha(ROOT/'scripts/ct_or_clear_v02_engine_20261114.py')==plan['runner_sha256'];assert sha(ROOT/'scripts/run_ct_or_clear_v02_20261114.py')==plan['protocol2_runner_sha256']
    untouched={w['world_id'] for w in data['worlds'] if w['partition']!='discovery'};seen=[];allrows=[];stages=[]
    for folder in sorted(out.glob('stage_*')):
        frozen=read(folder/'jobs.json');assert frozen['run_plan_sha256']==sha(out/'run_plan.json');jobs={j['job_id']:j for j in frozen['jobs']};rows=read_jsonl(folder/'responses.jsonl');assert len(rows)==len(jobs);assert len({r['job_id'] for r in rows})==len(rows)
        raw={r['job_id']:r['response'] for r in read_jsonl(folder/'raw_api_responses.jsonl')};requests=read_jsonl(folder/'requests.jsonl');assert len(requests)==len(jobs)
        req={r['job_id']:r['payload'] for r in requests}
        for r in rows:
            j=jobs[r['job_id']];p=req[r['job_id']];assert r['status']=='ok';assert r['world_id'] not in untouched;assert p['reasoning']=={'enabled':False,'effort':'none'};assert p['max_tokens']==1024;assert len(p['messages'])==2 and p['messages'][1]['content']==j['case']['question'];assert r['off_evidence']['reasoning_tokens']==0 and not r['off_evidence']['trace_fields'] and not r['off_evidence']['visible_thinking_tags'];assert r['finish_reason']!='length';assert extract_content(raw[r['job_id']]['choices'][0]['message'])==r['response'];assert raw[r['job_id']]['provider']==plan['routes'][r['model']]['provider_name'];seen.append(r['world_id'])
        allrows.extend(rows);stages.append({'stage':folder.name,'completed':len(rows),'all_unique_jobs':True})
    totalcalls=plan['prior_protocol_requests']+len(allrows);totalcost=plan['prior_protocol_cost']+sum(r['charged_or_upper_USD'] for r in allrows);assert totalcalls<=2500 and totalcost<=10
    obs=read(out/'report/selected_observations.json');stable=[o['world_id'] for o in obs if o['stable_three_of_three']];robust=[o['world_id'] for o in obs if o['stable_three_of_three'] and o['counterfactual_outcome']=='correct' and o['paraphrase_outcome']=='correct'];write_json(out/'report/stable_tsp_view.json',{'name':data['name'],'version':data['version'],'view':'stable_tsp','world_ids':stable,'source_bank_sha256':sha(datafile),'criterion':'SelectedfirstTSPplus2freshmatchedpairsallTSP;3of3notestimateduniversalprobability.'});write_json(out/'report/stable_tsp_CF_P_view.json',{'name':data['name'],'version':data['version'],'view':'stable_tsp_CF_P','world_ids':robust,'source_bank_sha256':sha(datafile),'criterion':'3of3selectedTSPandonefreshCFcorrectandonefreshPcorrect;Pisfactorderpermutation.'})
    result={'status':'PASS','stages':stages,'new_responses':len(allrows),'all_api_calls_including_v01_recheck_preflight':totalcalls,'all_charged_or_upper_USD':totalcost,'all_new_OFF_reported_zero':True,'all_new_cutoff_free':True,'all_requests_independent_one_question_chats':True,'all_provider_routes_match':True,'tested_unique_worlds':len(set(seen)),'untouched_template_worlds':len(untouched),'untouched_world_ids':sorted(untouched),'source_bank_sha256':sha(datafile),'observed_tsp_worlds':len(obs),'stable_selected_worlds':len(stable),'stable_with_CF_and_P_worlds':len(robust),'budget_caps':{'requests':2500,'USD':10}}
    write_json(out/'report/final_delivery_audit.json',result);print(json.dumps({k:v for k,v in result.items() if k not in ['untouched_world_ids','stages']},ensure_ascii=False))
if __name__=='__main__':main()
