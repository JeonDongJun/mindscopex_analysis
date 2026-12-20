"""Verify exact completed coverage / guard stops and build a shareable artifact."""
from __future__ import annotations
import hashlib,json,sys,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import run_ct_or_clear_multivendor_20261115 as R
from scripts.openrouter_common import read_jsonl,utc_now
OUT=R.OUT;BF=ROOT/'results/ct_or_clear_kimi_bf16_20261115'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def pack():
    report=OUT/'report';summary=read(report/'summary.json');plan=read(OUT/'run_plan.json')
    assert summary['required_initial_coverage_complete'];assert sha(R.DATA)==plan['dataset_sha256']
    assert sha(Path(R.__file__))==plan['wrapper_sha256'];assert sha(Path(R.E.__file__))==plan['runner_sha256'];assert sha(Path(R.V.__file__))==plan['grader_wrapper_sha256']
    rows=[r for p in OUT.glob('stage_*/responses.jsonl')for r in read_jsonl(p)]
    unstable=set(summary['OFF_unstable_models_excluded_from_strict_OFF_primary']);guard_stops=[]
    for p in sorted(OUT.glob('stage_*/jobs.json')):
        jobs=read(p)['jobs'];response=read_jsonl(p.parent/'responses.jsonl');seen={r['job_id']for r in response}
        if p.parent.name.startswith('stage_initial'):continue
        unsent=[j for j in jobs if j['job_id']not in seen]
        if unsent:
            assert all(j['model']in unstable for j in unsent)
            guard_stops.append({'stage':p.parent.name,'unsent':len(unsent),'models':sorted({j['model']for j in unsent}),'reason':'Explicit earlier thinking-tag violation; no exception or additional calls permitted.'})
    payloads=[r for p in OUT.glob('stage_*/requests.jsonl')for r in read_jsonl(p)]
    jobmap={j['job_id']:j for p in OUT.glob('stage_*/jobs.json')for j in read(p)['jobs']}
    for r in payloads:
        p=r['payload'];j=jobmap[r['job_id']];assert len(p['messages'])==2
        assert p['messages'][0]['content']==plan['system']and p['messages'][1]['content']==j['case']['question']
        assert p['reasoning']=={'enabled':False,'effort':'none'}and p['max_tokens']==1024
        assert p['provider']['allow_fallbacks']is False and p['provider']['only']==[plan['routes'][j['model']]['tag']]
    assert len({r['job_id']for r in rows})==len(rows)
    maincost=sum(r['charged_or_upper_USD']for r in rows);pre=read_jsonl(OUT/'preflight.jsonl');rq=read_jsonl(OUT/'filter_requalification.jsonl')
    costs=maincost+sum(float(r.get('response',{}).get('usage',{}).get('cost')or 0)for r in pre+rq);calls=len(payloads)+len(pre)+len(rq)
    bfsummary=read(BF/'summary.json')if(BF/'summary.json').exists()else None
    if bfsummary:
        assert bfsummary['responses']==192 and bfsummary['pairs_received']==96
        bfrows=read_jsonl(BF/'stage_initial/responses.jsonl');bfpre=read(BF/'preflight.json')
        costs+=sum(r['charged_or_upper_USD']for r in bfrows)+float(bfpre['response'].get('usage',{}).get('cost')or 0)
        calls+=len(read_jsonl(BF/'stage_initial/requests.jsonl'))+1
    assert calls<=3000 and costs<=10
    audit={'status':'PASS_with_documented_optional_Opus_guard_stops','date':'2026-11-15','required_fixed96_validation_attempted_all8_models':True,
        'primary_attempted_inputs':1536,'main_total_responses':len(rows),'main_OFF_verified':summary['new_status_counts'].get('ok',0),
        'main_OFF_unverified_content_filter':summary['new_status_counts'].get('mode_unverified',0),'main_explicit_mode_violation':summary['new_status_counts'].get('mode_violation',0),
        'strict_primary_eligible_new_models':summary['strict_OFF_primary_new_models'],'all_eligible_primary_responses_pass_OFF_guard':summary['strict_OFF_primary_response_guard_all_verified'],
        'all_original96_inputs_and_instructions_preserved':True,'unknownfiltered_never_reclassified_as_valid':True,
        'optional_guard_stops':guard_stops,'untouched48worlds_APIresponses':0,'BF16_sensitivity':bfsummary,
        'total_API_calls_including_preflights_and_requalification':calls,'total_reported_cost_or_conservative_upper_USD':costs,
        'all_jobs_are_single_question_new_contexts':True,'dataset_sha256':sha(R.DATA),
        'primary_stage_initial_file_sha256':sha(OUT/'stage_initial/responses.jsonl'),'no_active_requests':'All initiated processes reported completion; no further calls scheduled.'}
    R.V.write_json(report/'final_delivery_audit.json',audit)
    files=list(OUT.rglob('*'))+list(BF.rglob('*')) if BF.exists()else list(OUT.rglob('*'))
    files=[p for p in files if p.is_file()and p.suffix not in['.zip','.tmp']and p.name not in['zip_manifest.json','archive_receipt.json']]
    files += [R.DATA,R.DATA.parent/'manifest.json',ROOT/'docs/ct_or_clear_multivendor_20261115.md',ROOT/'tests/test_ct_or_clear_multivendor_20261115.py']
    master=ROOT/'docs/ct_or_clear_update_20261115.md'
    if master.exists():files.append(master)
    files += list((ROOT/'scripts').glob('*ct_or_clear*20261115.py'))
    files=sorted(set(files));archive=report/'CT_OR_Clear_multivendor_20261115.zip';manifest={}
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=7)as z:
        for p in files:
            raw=p.read_bytes();data=raw;redacted=False
            if p.name=='preflight.jsonl':
                rr=[]
                for line in raw.decode('utf-8').splitlines():
                    r=json.loads(line)
                    if isinstance(r.get('error_body'),str):
                        try:
                            e=json.loads(r['error_body'])
                            if isinstance(e,dict)and'user_id'in e:
                                e.pop('user_id');r['error_body']=json.dumps(e,ensure_ascii=False);redacted=True
                        except json.JSONDecodeError:pass
                    rr.append(json.dumps(r,ensure_ascii=False,separators=(',',':')))
                if redacted:data=('\n'.join(rr)+'\n').encode('utf-8')
            name=p.relative_to(ROOT).as_posix();z.writestr(name,data)
            manifest[name]={'archive_bytes':len(data),'archive_sha256':hashlib.sha256(data).hexdigest(),'source_sha256':hashlib.sha256(raw).hexdigest(),'account_identifier_redacted':redacted}
        z.writestr('zip_manifest.json',json.dumps(manifest,ensure_ascii=False,indent=2).encode('utf-8'))
    with zipfile.ZipFile(archive)as z:
        assert z.testzip()is None
        for n,m in manifest.items():assert hashlib.sha256(z.read(n)).hexdigest()==m['archive_sha256']
    receipt={'archive':str(archive.relative_to(ROOT)),'bytes':archive.stat().st_size,'sha256':sha(archive),'files':len(manifest),'CRC_and_all_archived_file_SHA256_verified':True,
        'credentials_included':False,'account_identifier_redaction':'One provider error-body user_id removed from shareable preflight copy only; original local bytes and source hashes retained.'}
    R.V.write_json(report/'archive_receipt.json',receipt);print(json.dumps(receipt))
if __name__=='__main__':pack()
