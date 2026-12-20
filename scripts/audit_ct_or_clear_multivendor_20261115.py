"""Root independent coverage, pairing, payload and OFF-compliance audit."""
import collections
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'results/ct_or_clear_multivendor_20261115'
data_path=ROOT/'experiments/assets/ct_or_clear_v02_20261114/dataset.json'
load=lambda p:json.loads(p.read_text(encoding='utf-8'))
def lines(p):
    return [json.loads(x) for x in p.read_text(encoding='utf-8').splitlines() if x.strip()] if p.exists() else []
def off(row):
    e=row.get('off_evidence',{})
    return row.get('status')=='ok' and e.get('reasoning_tokens')==0 and not e.get('trace_fields') and not e.get('visible_thinking_tags')
def outcome(row):
    return row.get('grade',{}).get('outcome') if off(row) else 'not_evaluable'
def usable(row):
    return off(row) and outcome(row) in ['correct','lure','other_incorrect'] and bool(row.get('response','').strip())

plan=load(BASE/'run_plan.json');bank=load(data_path)
assert hashlib.sha256(data_path.read_bytes()).hexdigest()==plan['dataset_sha256']=='c3333f27e3627cc2da6acfff0e31e3208d00c139c2951cdae39a8cd75b2f07b5'
worlds={w['world_id']:w for w in bank['worlds']};cases={c['case_id']:c for c in bank['cases']}
rows=[];payload_count=0
for stage in sorted(BASE.glob('stage_*')):
    if not (stage/'jobs.json').exists():
        continue
    jobs={j['job_id']:j for j in load(stage/'jobs.json')['jobs']}
    for row in lines(stage/'responses.jsonl'):
        assert row['job_id'] in jobs
        case=jobs[row['job_id']]['case']
        assert case['question']==cases[row['case_id']]['question']
        assert worlds[row['world_id']]['partition']=='discovery'
        assert row['model'] in plan['models']
        rows.append(dict(row,stage=stage.name))
    for request in lines(stage/'requests.jsonl'):
        j=jobs[request['job_id']];p=request['payload']
        assert p['messages']==[{'role':'system','content':plan['system']},{'role':'user','content':j['case']['question']}]
        assert p['model']==j['model']
        assert p['reasoning']==plan['request']['reasoning']
        assert p['reasoning']['enabled'] is False and p['reasoning']['effort']=='none'
        assert p['max_tokens']==1024
        assert p['provider']['allow_fallbacks'] is False
        assert p['provider']['only']==[plan['routes'][j['model']]['tag']]
        payload_count+=1
assert len({r['job_id'] for r in rows})==len(rows)
primary=[r for r in rows if r['stage'].startswith('stage_initial')]
assert len(primary)==1536
assert len({(r['model'],r['case_id']) for r in primary})==1536
expected={c['case_id'] for c in cases.values() if c['partition']=='discovery' and c['role'] in ['control','trap'] and c['variant']==0}
assert len(expected)==192
models=[];first_hits=[]
for model in plan['models']:
    rr=[r for r in primary if r['model']==model]
    assert {r['case_id'] for r in rr}==expected
    grouped=collections.defaultdict(dict)
    for r in rr:grouped[r['world_id']][r['role']]=r
    assert len(grouped)==96 and all(set(v)=={'control','trap'} for v in grouped.values())
    hits=[wid for wid,v in grouped.items() if outcome(v['control'])=='correct' and outcome(v['trap'])=='lure']
    for wid in hits:first_hits.append({'model':model,'world_id':wid,'family':worlds[wid]['family']})
    models.append({'model':model,'attempted_inputs':len(rr),'worlds_attempted':len(grouped),
                   'OFF_verified_inputs':sum(off(r) for r in rr),
                   'strict_usable_pairs':sum(all(usable(r) for r in roles.values()) for roles in grouped.values()),
                   'C_correct':sum(outcome(roles['control'])=='correct' for roles in grouped.values()),
                   'T_lure':sum(outcome(roles['trap'])=='lure' for roles in grouped.values()),'TSP':len(hits),
                   'raw_status_counts':dict(collections.Counter(r['status'] for r in rr))})
# All fixed same-variant panels, excluding confirmation and availability retries.
panel=primary+[r for r in rows if r['stage']=='stage_transfer']
grouped=collections.defaultdict(dict)
for r in panel:
    key=(r['model'],r['world_id'],r['variant'])
    assert r['role'] not in grouped[key]
    grouped[key][r['role']]=r
all_hits=[]
for (model,wid,variant),roles in grouped.items():
    assert set(roles)=={'control','trap'}
    if outcome(roles['control'])=='correct' and outcome(roles['trap'])=='lure':
        all_hits.append({'model':model,'world_id':wid,'variant':variant,'family':worlds[wid]['family']})
firstworlds=collections.defaultdict(set)
for r in first_hits:firstworlds[r['world_id']].add(r['model'].split('/')[0])
shared=[{'world_id':wid,'family':worlds[wid]['family'],'vendors':sorted(v)} for wid,v in firstworlds.items() if len(v)>=2]
report={'status':'PASS_WITH_DOCUMENTED_UNAVAILABLE_OUTPUTS','date':'2026-11-15',
        'new_responses':len(rows),'original_96_attempted_inputs':len(primary),'original_96_all_models_input_coverage':True,
        'models':models,'payloads_checked':payload_count,'all_payloads_single_question_fresh_chat':True,
        'new_48_locked_API_responses':0,'v03_new_bank_API_responses':0,
        'initial_TSP_unique_worlds':len({r['world_id'] for r in first_hits}),
        'initial_TSP_model_worlds':len(first_hits),'initial_shared_new_vendors':shared,
        'fixed_panels_strict_TSP_unique_worlds':len({r['world_id'] for r in all_hits}),
        'fixed_panels_strict_TSP_model_worlds':len({(r['model'],r['world_id']) for r in all_hits}),
        'all_raw_status_counts':dict(collections.Counter(r['status'] for r in rows)),
        'strict_pair_evidence':all_hits,
        'limits':['OFF-unverified filtered rows and explicit thinking-tag violations are not treated as OFF-compliant answers.',
                  'Opus follow-up OFF violation makes its route a sensitivity/exploratory condition, not proof of stable OFF.',
                  'Coverage means every original input was attempted; it does not mean every model produced a usable answer.',
                  'This audit reproduces strict stored grades and validates their pairing; the separately frozen semantic audit is not merged.',
                  'Old three-model historical references are separate from new calls and costs.']}
summary=load(BASE/'report/summary.json')
for row in models:
    sr=next(r for r in summary['models'] if r['model']==row['model'])
    assert sr['exact_TSP']==row['TSP'] and sr['exact_usable_answer_pairs']==row['strict_usable_pairs'],(row,sr)
assert summary['initial_new_TSP_worlds']==report['initial_TSP_unique_worlds']
assert summary['all_fixed_panels_new_strict_TSP_worlds']==report['fixed_panels_strict_TSP_unique_worlds']
(BASE/'root_independent_audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in report.items() if k not in ['strict_pair_evidence','limits']},ensure_ascii=False,indent=2))
