"""Bounded three-edit frontier search; immutable matched-control qualification.

Every actual inference send, including preflights and 429 retries, is in one
campaign ledger. No source v0.3 files are modified. This is development curation.
"""
from __future__ import annotations
import argparse, collections, concurrent.futures, copy, csv, hashlib, json, os, re, sys, threading, time, urllib.error
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.openrouter_common import append_jsonl, extract_content, http_json, load_dotenv, read_jsonl, utc_now
from scripts.run_ct_or_clear_v02_20261114 import write_json, extract_final
from scripts import ct_or_clear_v03_frontier_engine_20261115 as E
from scripts.ct_or_clear_multivendor_semantic_20261115 import clean_scalar, terminal_box

OUT = ROOT / 'results/ct_or_clear_adaptive_20261115'
DATA = ROOT / 'experiments/assets/ct_or_clear_v03_20261115/dataset.json'
CAND = ROOT / 'experiments/assets/ct_or_clear_adaptive_20261115/candidates.json'
OLD = ROOT / 'results/ct_or_clear_v03_frontier_20261115'
ELIG = OUT / 'eligibility.json'
SOURCE_SHA = '07e241427bd467cae8f2c0047643cfc51cf427e1e57757ca9de07ab0fbf05f93'
MODELS = ['x-ai/grok-4.3', 'z-ai/glm-5.2', 'mistralai/mistral-medium-3-5', 'anthropic/claude-haiku-5.5']

def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def rel(path): return str(Path(path).relative_to(ROOT)).replace('\\', '/')
def rows(): return [r for p in sorted(OUT.glob('stage_*/responses.jsonl')) for r in read_jsonl(p)]
def emit(x): print(json.dumps(x, ensure_ascii=False), flush=True)

def grade(spec, text, finish):
    if finish == 'length': return {'outcome': 'truncated', 'normalized': None}
    final, rule = extract_final(text, spec['kind'])
    if not final: return {'outcome': 'manual_review', 'normalized': None, 'final_extraction': rule}
    return dict(E.grade(spec, final, finish), final_extraction=rule, extracted_final=final)

def format_grade(spec, text, finish):
    g = grade(spec, text, finish)
    if finish == 'length' or g['outcome'] != 'manual_review': return g
    fields = list(re.finditer(r'(?i)\bFINAL(?:\s+ANSWER)?\s*(?:\*\*)?\s*:\s*', text))
    final = clean_scalar(text[fields[-1].end():]) if fields else terminal_box(text)
    if final is None: return g
    return dict(E.grade(spec, clean_scalar(final), finish), final_extraction='prefrozen_format_only_sensitivity')

def prepare_protocol():
    OUT.mkdir(parents=True, exist_ok=True)
    assert sha(DATA) == SOURCE_SHA
    assert not (OUT / 'protocol.json').exists(), 'Protocol already frozen'
    eligible = read(ELIG)
    assert eligible['source_bank_sha256'] == SOURCE_SHA
    for p, h in eligible['source_response_hashes'].items(): assert sha(ROOT / p) == h
    old = read(OLD / 'run_plan.json')
    protocol = {
        'name': 'CT-OR Clear v0.4.0-dev adaptive frontier wording search', 'utc': utc_now(),
        'source_dataset_sha256': SOURCE_SHA, 'eligibility_sha256': sha(ELIG),
        'models': MODELS, 'route_tags': {m: old['routes'][m]['tag'] for m in MODELS},
        'system': old['system'], 'request': old['request'], 'budget_USD_cap': 10.0,
        'max_actual_model_attempts': 10000, 'concurrency': 12, 'per_model_concurrency': 4,
        'target_rule': 'Up to first two original-control-correct models by Grok,GLM,Mistral,Haiku priority. Fixed before new outputs. No capability ordering claim.',
        'three_edit_limit': 3, 'screening': 'Edited trap only. Lure observation queues freshly queried unchanged source control, same model. Original control success alone is insufficient for new TSP qualification.',
        'stop_rule': 'Stop new edits for a world after at least one valid fresh same-model Ccorrect plus edited designatedTlure. Otherwise try next edit, at most three.',
        'selection_rule': 'First qualifying revision, then fixed model priority. Later confirmation cannot change selection or trigger more search.',
        'confirmation': 'Selected new pair gets two additional fresh C/T pairs. Original CF and fact-order P are diagnostics only; they do not validate edited syntax. One-observed and 3/3 repeat-stable reported separately.',
        'grading': 'Frozen explicit FINAL/standalone exact numeric Fraction,entity,set primary; prefrozen inline-FINAL/terminal-box format-only sensitivity separate. Only strict primary TSP qualifies or stops search. Format-only lure may queue fresh C for diagnostic sensitivity. No rounding tolerance; no arbitrary numeric scan.',
        'OFF_guard': 'Pinned route, require_parameters, no fallback; request reasoning enabled false and effort none; actual reasoning_tokens must explicitly equal0; no trace fields or visible thinking tags. Missing telemetry never zero.',
        'transport': 'Only explicit429 retried at most twice; every send counted and independently reserved within budget; uncertain transport errors not automatically retried. Full request bodies and raw responses stored without credentials.',
        'development_scope': 'All720 source worlds already exposed. Previous240 is not a fresh holdout. Positivity-selected subset is not an unbiased trap-rate benchmark.',
        'preserve_existing': '18 original API-qualified TSP worlds retain original wording and historical evidence/repeat metadata; not newly replicated in this campaign.',
        'excluded': '8 worlds with no original correct API control remain explicit excluded/negative ledger; no trap-only search there.',
        'version_policy': 'Full attempted/candidate development bank separate from frontier-observed-only derived evidence subset; unresolved worlds never relabeled TSP. Candidate wording can adapt after prior-round feedback; each complete round snapshot is frozen with SHA before that round calls. Previously queried wording immutable.',
        'sampling': old['sampling'], 'limitations': old.get('limitations', []),
    }
    write_json(OUT / 'protocol.json', protocol)
    emit({'frozen_protocol': rel(OUT / 'protocol.json'), 'SHA256': sha(OUT / 'protocol.json'), 'eligible': eligible['counts']})

class Campaign:
    def __init__(self, plan):
        self.plan = plan
        self.lock = threading.Lock()
        self.count = len(read_jsonl(OUT / 'requests.jsonl'))
        receipts = read_jsonl(OUT / 'attempt_receipts.jsonl')
        receipt_ids = {r['attempt_id'] for r in receipts}
        # A send with no receipt may have reached the provider: charge its bound,
        # and never silently retry it after a process interruption.
        outstanding = [r for r in read_jsonl(OUT / 'requests.jsonl') if r['attempt_id'] not in receipt_ids]
        self.spent = sum(r['charged_or_upper_USD'] for r in receipts) + sum(r['upper_USD'] for r in outstanding)
        self.reserved = 0.0
        self.uncertain_jobs = {r['job_id'] for r in outstanding}
        self.blocked = {r['model'] for r in rows() if r['status'] in ['mode_unverified', 'mode_violation', 'provider_mismatch'] or r.get('http_status') in [400,401,402,403]}
        self.limits = {m: threading.Semaphore(plan['per_model_concurrency']) for m in MODELS}
        self.cooldown = {}
        load_dotenv(ROOT / '.env')
        self.key = os.environ.get('OPENROUTER_API_KEY', '').strip()
        assert self.key, 'Missing API credential'

    def invoke(self, job, stage, route):
        m, c = job['model'], job['case']
        payload = {'model': m, 'messages': [{'role':'system','content': self.plan['system']}, {'role':'user','content':c['question']}], **copy.deepcopy(self.plan['request'])}
        payload['provider']['only'] = [route['tag']]
        pricing = route['pricing']
        pp = max([float(pricing['prompt'])] + [float(v.get('prompt', pricing['prompt'])) for v in pricing.get('overrides', [])])
        op = max([float(pricing['completion'])] + [float(v.get('completion', pricing['completion'])) for v in pricing.get('overrides', [])])
        upper = (len(json.dumps(payload['messages']).encode()) + 512) * pp + int(payload['max_tokens']) * op
        result = {'job_id':job['job_id'], 'stage':stage, 'model':m, 'case_id':c['case_id'], 'world_id':c['world_id'], 'family':c['family'], 'role':c['role'], 'revision':c.get('revision',0), 'replicate':job.get('replicate',0), 'utc':utc_now()}
        started = time.monotonic()
        attempts_cost = 0.0
        response = None
        if job['job_id'] in self.uncertain_jobs:
            result.update(status='uncertain_previous_send', grade={'outcome':'not_evaluable'})
            return result
        with self.limits[m]:
            for attempt in range(3):
                with self.lock: delay = max(0, self.cooldown.get(m,0) - time.monotonic())
                if delay: time.sleep(min(delay,30))
                with self.lock:
                    if m in self.blocked or self.count >= self.plan['max_actual_model_attempts'] or self.spent+self.reserved+upper > self.plan['budget_USD_cap']:
                        result.update(status='blocked_or_budget_exhausted',grade={'outcome':'not_evaluable'})
                        break
                    self.count += 1
                    self.reserved += upper
                    attempt_id = f'{self.count:05d}|{job["job_id"]}|{attempt}'
                    append_jsonl(OUT / 'requests.jsonl', {'attempt_id':attempt_id,'job_id':job['job_id'],'stage':stage,'attempt':attempt,'utc':utc_now(),'upper_USD':upper,'payload':payload})
                receipt = {'attempt_id':attempt_id,'job_id':job['job_id'],'stage':stage,'model':m,'attempt':attempt,'utc':utc_now()}
                charge = upper
                retry = False
                try:
                    response = http_json('https://openrouter.ai/api/v1/chat/completions', method='POST', headers={'Authorization':'Bearer '+self.key,'X-Title':'CT-OR Clear bounded adaptive OFF search'}, payload=payload, timeout=90)
                    append_jsonl(OUT / 'raw_api_responses.jsonl', {'attempt_id':attempt_id,'job_id':job['job_id'],'utc':utc_now(),'response':response})
                    usage = response.get('usage') or {}
                    if isinstance(usage.get('cost'),(int,float)): charge = float(usage['cost'])
                    receipt.update(status='received',generation_id=response.get('id'))
                except urllib.error.HTTPError as exc:
                    receipt.update(status='http_error',http_status=exc.code)
                    result.update(status='http_error',http_status=exc.code,grade={'outcome':'not_evaluable'})
                    if exc.code == 429 and attempt < 2:
                        retry = True
                        with self.lock: self.cooldown[m] = time.monotonic()+30
                    if exc.code in [400,401,402,403]:
                        with self.lock: self.blocked.add(m)
                except Exception as exc:
                    receipt.update(status='transport_error',error_type=type(exc).__name__)
                    result.update(status='transport_error',error_type=type(exc).__name__,grade={'outcome':'not_evaluable'})
                finally:
                    receipt['charged_or_upper_USD'] = charge
                    attempts_cost += charge
                    with self.lock:
                        self.spent += charge
                        self.reserved -= upper
                        append_jsonl(OUT / 'attempt_receipts.jsonl',receipt)
                if not retry: break
        if response is not None and (not isinstance(response,dict) or not isinstance(response.get('choices'),list) or not response['choices'] or not isinstance(response['choices'][0],dict) or not isinstance(response['choices'][0].get('message'),dict)):
            result.update(status='malformed_response',grade={'outcome':'not_evaluable'})
            response = None
        if response is not None:
            choice = response['choices'][0]
            text = extract_content(choice['message'])
            ev = E.evidence(response)
            if response.get('provider') != route['provider_name']: status = 'provider_mismatch'
            elif ev['reasoning_tokens'] is None: status = 'mode_unverified'
            elif ev['reasoning_tokens'] != 0 or ev['trace_fields'] or ev['visible_thinking_tags']: status = 'mode_violation'
            else: status = 'ok'
            result.update(status=status,response=text,finish_reason=choice.get('finish_reason'),off_evidence=ev,usage=response.get('usage'),response_model=response.get('model'),provider=response.get('provider'),generation_id=response.get('id'))
            result['grade'] = grade(c['answer_spec'],text,choice.get('finish_reason')) if status=='ok' else {'outcome':'not_evaluable'}
            result['format_grade'] = format_grade(c['answer_spec'],text,choice.get('finish_reason')) if status=='ok' else {'outcome':'not_evaluable'}
            if status != 'ok':
                with self.lock: self.blocked.add(m)
        result.update(charged_or_upper_USD=attempts_cost,elapsed_seconds=time.monotonic()-started)
        return result

def preflight():
    protocol = read(OUT / 'protocol.json')
    if not (OUT / 'catalog.json').exists(): write_json(OUT / 'catalog.json',http_json('https://openrouter.ai/api/v1/models',timeout=60))
    catalog = read(OUT / 'catalog.json')
    campaign = Campaign(protocol)
    completed = {r['model']:r for r in read_jsonl(OUT / 'preflight.jsonl')}
    for m in MODELS:
        if m in completed:
            assert completed[m]['status']=='PASS', 'Existing preflight failed; no silent substitution'
            continue
        meta = next(x for x in catalog['data'] if x['id']==m)
        assert not (meta.get('reasoning') or {}).get('mandatory')
        endpoints = http_json('https://openrouter.ai/api/v1/models/'+m+'/endpoints',timeout=60)
        write_json(OUT / (m.replace('/','_')+'_endpoints.json'),endpoints)
        route = next(x for x in endpoints['data']['endpoints'] if x.get('tag')==protocol['route_tags'][m] and x.get('status')==0 and 'reasoning' in x.get('supported_parameters',[]))
        case = {'case_id':'OFF_preflight','world_id':'OFF_preflight','family':'preflight','role':'preflight','question':'What is 12 + 17?','answer_spec':{'kind':'number','gold':'29','lure':'0'}}
        result = campaign.invoke({'job_id':'preflight|'+m,'model':m,'case':case},'preflight',route)
        passed = result['status']=='ok' and result['grade']['outcome']=='correct'
        row = {'utc':utc_now(),'model':m,'status':'PASS' if passed else 'FAIL','route':route,'metadata':meta,'result':result}
        append_jsonl(OUT / 'preflight.jsonl',row)
        emit({'preflight':m,'status':row['status'],'route':route['tag'],'reasoning_tokens':result.get('off_evidence',{}).get('reasoning_tokens')})
        assert passed, 'Preflight failed; route blocked, no dataset calls'

def prepare():
    assert not (OUT / 'run_plan.json').exists()
    protocol = read(OUT / 'protocol.json')
    pre = read_jsonl(OUT / 'preflight.jsonl')
    assert len(pre)==4 and all(r['status']=='PASS' for r in pre)
    bank = read(CAND)
    assert bank['source_dataset_sha256']==SOURCE_SHA
    candidates = bank['candidates']
    assert len({(c['world_id'],c['revision']) for c in candidates})==len(candidates)
    assert all(len([c for c in candidates if c['world_id']==w['world_id']])==3 for w in read(ELIG)['worlds'] if w['status']=='adapt_eligible')
    plan = dict(protocol, protocol_sha256=sha(OUT/'protocol.json'), candidates_file=rel(CAND), candidates_sha256=sha(CAND), preflight_sha256=sha(OUT/'preflight.jsonl'), runner_sha256=sha(Path(__file__)), grader_sha256=sha(ROOT/'scripts/run_ct_or_clear_v02_20261114.py'), engine_sha256=sha(Path(E.__file__)), semantic_helper_sha256=sha(ROOT/'scripts/ct_or_clear_multivendor_semantic_20261115.py'), transport_helper_sha256=sha(ROOT/'scripts/openrouter_common.py'), routes={r['model']:r['route'] for r in pre})
    write_json(OUT / 'run_plan.json',plan)
    write_json(OUT / 'target_selection.json',{'utc':utc_now(),'eligibility_sha256':sha(ELIG),'targets':{w['world_id']:w['target_priority'][:2] for w in read(ELIG)['worlds'] if w['status']=='adapt_eligible'}})
    emit({'run_plan_frozen':sha(OUT/'run_plan.json'),'candidates':len(candidates),'target_worlds':len(read(OUT/'target_selection.json')['targets'])})

def assert_frozen():
    plan = read(OUT/'run_plan.json')
    for path,h in [(DATA,SOURCE_SHA),(ELIG,plan['eligibility_sha256']),(OUT/'protocol.json',plan['protocol_sha256']),(OUT/'preflight.jsonl',plan['preflight_sha256']),(Path(__file__),plan['runner_sha256']),(ROOT/'scripts/run_ct_or_clear_v02_20261114.py',plan['grader_sha256']),(Path(E.__file__),plan['engine_sha256']),(ROOT/'scripts/ct_or_clear_multivendor_semantic_20261115.py',plan['semantic_helper_sha256']),(ROOT/'scripts/openrouter_common.py',plan['transport_helper_sha256'])]: assert sha(path)==h,str(path)
    return plan

def source_cases(): return {(c['world_id'],c['role']):c for c in read(DATA)['cases'] if c['variant']==0 or c['role'] in ['counterfactual','paraphrase']}
def frozen_candidates():
    result={}
    for p in sorted((OUT/'candidate_rounds').glob('revision*.json')):
        rev=int(p.stem.removeprefix('revision'))
        stage=OUT/f'stage_revision{rev}'/'jobs.json'
        if stage.exists():assert read(stage)['notes']['candidate_snapshot_sha256']==sha(p),'Frozen round candidate snapshot changed'
        for c in read(p)['candidates']:result[(c['world_id'],c['revision'])]=c
    return result
def candidate_case(c):
    return dict(c,case_id=c['candidate_id'],role='trap',partition='exposed_development',variant=c['revision'])

def qualify():
    rr=rows()
    controls={(r['model'],r['world_id'],r['revision']):r for r in rr if r['role']=='control' and r['replicate']==0}
    pairs=[]
    for t in rr:
        if t['role']!='trap' or t['replicate']!=0: continue
        c=controls.get((t['model'],t['world_id'],t['revision']))
        if c is None: continue
        valid=t['status']==c['status']=='ok'
        strict=valid and t['grade']['outcome']=='lure' and c['grade']['outcome']=='correct'
        fmt=valid and t['format_grade']['outcome']=='lure' and c['format_grade']['outcome']=='correct'
        pairs.append({'world_id':t['world_id'],'family':t['family'],'model':t['model'],'revision':t['revision'],'strict_TSP':strict,'format_TSP':fmt,'control_job_id':c['job_id'],'trap_job_id':t['job_id'],'control_outcome':c['grade']['outcome'],'trap_outcome':t['grade']['outcome']})
    return sorted(pairs,key=lambda p:(p['revision'],MODELS.index(p['model']),p['world_id']))

def freeze(stage,jobs,notes):
    folder=OUT/('stage_'+stage)
    if (folder/'jobs.json').exists(): return read(folder/'jobs.json')['jobs']
    folder.mkdir(parents=True,exist_ok=True)
    for j in jobs: j['job_id']=f'{stage}|{j["model"]}|{j["case"]["case_id"]}|{j.get("replicate",0)}'
    assert len({j['job_id'] for j in jobs})==len(jobs)
    write_json(folder/'jobs.json',{'utc':utc_now(),'stage':stage,'plan_sha256':sha(OUT/'run_plan.json'),'jobs':jobs,'notes':notes})
    emit({'frozen_stage':stage,'jobs':len(jobs)})
    return jobs

def run_stage(stage,jobs,notes):
    plan=assert_frozen()
    jobs=freeze(stage,jobs,notes)
    frozen=read(OUT/('stage_'+stage)/'jobs.json')
    assert frozen['plan_sha256']==sha(OUT/'run_plan.json')
    if frozen['notes'].get('candidate_snapshot_file'):
        assert sha(ROOT/frozen['notes']['candidate_snapshot_file'])==frozen['notes']['candidate_snapshot_sha256']
    folder=OUT/('stage_'+stage)
    seen={r['job_id'] for r in read_jsonl(folder/'responses.jsonl')}
    campaign=Campaign(plan)
    def one(j):
        r=campaign.invoke(j,stage,plan['routes'][j['model']])
        append_jsonl(folder/'responses.jsonl',r)
        return r
    pending=[j for j in jobs if j['job_id'] not in seen]
    with concurrent.futures.ThreadPoolExecutor(max_workers=plan['concurrency']) as pool:
        futures={pool.submit(one,j) for j in pending}
        last=0
        while futures:
            done,futures=concurrent.futures.wait(futures,timeout=10,return_when=concurrent.futures.FIRST_COMPLETED)
            for f in done: f.result()
            if time.monotonic()-last>20 or not futures:
                status={'utc':utc_now(),'stage':stage,'saved':len(read_jsonl(folder/'responses.jsonl')),'expected':len(jobs),'actual_model_attempts':campaign.count,'spent_or_upper_USD':campaign.spent,'blocked':sorted(campaign.blocked)}
                write_json(OUT/'status.json',status);emit(status);last=time.monotonic()
    report()

def run_round(revision):
    assert_frozen()
    targets=read(OUT/'target_selection.json')['targets']
    hit={p['world_id'] for p in qualify() if p['strict_TSP']}
    snapshot=OUT/'candidate_rounds'/f'revision{revision}.json'
    if not snapshot.exists():
        if revision>1:
            previous=OUT/f'stage_matched{revision-1}'/'jobs.json'
            assert previous.exists(),'Prior round qualification must finish before adapting next round'
            expected=len(read(previous)['jobs']);received=len(read_jsonl(previous.parent/'responses.jsonl'))
            assert expected==received,'Prior matched-control stage incomplete'
        write_json(snapshot,{'utc':utc_now(),'source_bank_sha256':sha(CAND),'prior_response_hashes':{rel(p):sha(p) for p in sorted(OUT.glob('stage_*/responses.jsonl'))},'candidates':[c for c in read(CAND)['candidates'] if c['revision']==revision]})
    candidates={c['world_id']:c for c in read(snapshot)['candidates']}
    jobs=[{'model':m,'case':candidate_case(candidates[w])} for w in sorted(targets) if w not in hit for m in targets[w]]
    run_stage('revision'+str(revision),jobs,{'revision':revision,'candidate_snapshot_file':rel(snapshot),'candidate_snapshot_sha256':sha(snapshot),'excluded_already_qualified_worlds':sorted(hit),'screen_trap_only':True})
    cases=source_cases()
    screen=[r for r in rows() if r['stage']=='revision'+str(revision) and r['status']=='ok' and(r['grade']['outcome']=='lure' or r['format_grade']['outcome']=='lure')]
    jobs=[]
    for r in screen:
        c=copy.deepcopy(cases[(r['world_id'],'control')]);c.update(case_id=f'{r["world_id"]}__r{revision}_fresh_control',revision=revision,variant=revision,partition='exposed_development')
        jobs.append({'model':r['model'],'case':c})
    run_stage('matched'+str(revision),jobs,{'fresh_same_model_control_after_lure_screen':True,'screen_lures':len(screen)})

def confirm():
    assert_frozen()
    chosen={}
    for p in qualify():
        if p['strict_TSP']: chosen.setdefault(p['world_id'],p)
    selection=OUT/'confirmation_selection.json'
    if not selection.exists():write_json(selection,{'utc':utc_now(),'rule':'first qualifying revision then fixed model priority, frozen before repeats','chosen':chosen})
    chosen=read(selection)['chosen']
    candidates=frozen_candidates()
    cases=source_cases();jobs=[]
    for w,p in chosen.items():
        t=candidate_case(candidates[(w,p['revision'])]);c=copy.deepcopy(cases[(w,'control')]);c.update(case_id=f'{w}__r{p["revision"]}_fresh_control',revision=p['revision'],variant=p['revision'])
        for rep in [1,2]:
            for case in [c,t]:jobs.append({'model':p['model'],'case':case,'replicate':rep})
        for role in ['counterfactual','paraphrase']:
            d=copy.deepcopy(cases[(w,role)]);d['revision']=p['revision'];jobs.append({'model':p['model'],'case':d})
    run_stage('confirmation',jobs,{'selection_sha256':sha(selection),'CF_P_scope':'Original source diagnostics only, not validation of edited syntax'})

def report():
    rr=rows();pairs=qualify();chosen={}
    for p in pairs:
        if p['strict_TSP']: chosen.setdefault(p['world_id'],p)
    look={(r['model'],r['world_id'],r['revision'],r['role'],r['replicate']):r for r in rr}
    selected=[]
    for w,p in chosen.items():
        reps=[]
        for rep in [1,2]:
            c=look.get((p['model'],w,p['revision'],'control',rep));t=look.get((p['model'],w,p['revision'],'trap',rep))
            reps.append(None if c is None or t is None else c['status']==t['status']=='ok' and c['grade']['outcome']=='correct' and t['grade']['outcome']=='lure')
        selected.append(dict(p,additional_repeat_TSP=reps,strict_3_of_3=bool(p['strict_TSP'] and reps==[True,True])))
    attempts=read_jsonl(OUT/'requests.jsonl');receipts=read_jsonl(OUT/'attempt_receipts.jsonl');recids={x['attempt_id'] for x in receipts}
    summary={'utc':utc_now(),'source_worlds':720,'historical_frontier_TSP_worlds':18,'adapt_eligible_worlds':694,'no_correct_original_control_worlds':8,'new_qualified_worlds':len(chosen),'new_strict_qualified_worlds':len({p['world_id'] for p in pairs if p['strict_TSP']}),'new_format_sensitivity_worlds':len({p['world_id'] for p in pairs if p['format_TSP']}),'combined_frontier_observed_worlds':18+len(chosen),'new_strict_3_of_3_worlds':sum(x['strict_3_of_3'] for x in selected),'actual_model_attempts':len(attempts),'receipts':len(receipts),'charged_or_upper_USD':sum(x['charged_or_upper_USD'] for x in receipts)+sum(x['upper_USD'] for x in attempts if x['attempt_id'] not in recids),'response_statuses':dict(collections.Counter(r['status'] for r in rr)),'new_qualified_by_family':dict(collections.Counter(p['family'] for p in chosen.values())),'by_stage':{s:dict(collections.Counter(r['grade']['outcome'] for r in rr if r['stage']==s)) for s in sorted({r['stage'] for r in rr})},'warning':'Adaptive development curation; positivity selected; no unbiased trap rate or unexposed holdout claim.'}
    write_json(OUT/'summary.json',summary);write_json(OUT/'paired_evidence.json',pairs);write_json(OUT/'selected_new_evidence.json',selected)
    grouped=collections.defaultdict(list)
    for r in rr:
        if r['role']=='trap' and r['replicate']==0:grouped[(r['revision'],r['model'],r['family'])].append(r)
    family_rows=[{'revision':rev,'model':m,'family':f,'outputs':len(rs),'valid_OFF':sum(r['status']=='ok' for r in rs),'correct':sum(r['grade']['outcome']=='correct' for r in rs),'designated_lure':sum(r['grade']['outcome']=='lure' for r in rs),'other_or_unresolved':sum(r['grade']['outcome'] not in ['correct','lure'] for r in rs),'qualified_worlds':sum(p['model']==m and p['revision']==rev and p['family']==f and p['strict_TSP'] for p in pairs)} for (rev,m,f),rs in sorted(grouped.items())]
    if family_rows:
        with (OUT/'search_model_family.csv').open('w',encoding='utf-8-sig',newline='') as h:
            writer=csv.DictWriter(h,list(family_rows[0]));writer.writeheader();writer.writerows(family_rows)
    feedback=[]
    source=source_cases();candidate_by_id={c['candidate_id']:c for c in frozen_candidates().values()}
    for (rev,m,f),rs in sorted(grouped.items()):
        for outcome in ['correct','lure','other_incorrect','manual_review']:
            sample=next((r for r in sorted(rs,key=lambda r:r['world_id']) if r['grade']['outcome']==outcome),None)
            if sample:
                cand=candidate_by_id[sample['case_id']]
                feedback.append({'revision':rev,'model':m,'family':f,'outcome':outcome,'world_id':sample['world_id'],'candidate_id':sample['case_id'],'control_question':source[(sample['world_id'],'control')]['question'],'edited_trap_question':cand['question'],'answer_spec':cand['answer_spec'],'response':sample['response'],'job_id':sample['job_id']})
    write_json(OUT/'search_feedback.json',{'utc':utc_now(),'model_family_counts':family_rows,'representative_samples':feedback})
    emit(summary)

def export():
    assert_frozen();report()
    rr=rows();look={r['job_id']:r for r in rr};eligible=read(ELIG)['worlds'];cases=source_cases();candidates=frozen_candidates()
    selected={p['world_id']:p for p in read(OUT/'selected_new_evidence.json')}
    source=read(DATA);sourceworld={w['world_id']:w for w in source['worlds']}
    observed=[];unresolved=[]
    historical_raw=[r for stage in ['initial','holdout','followup'] for r in read_jsonl(OLD/('stage_'+stage)/'responses.jsonl')]
    oldlook={r['job_id']:r for r in historical_raw}
    for w in eligible:
        wid=w['world_id']
        if w['status']=='existing_frontier_TSP':
            evidence=[]
            for m in w['existing_TSP_models']:
                e=w['evidence'][m];c=oldlook[e['control_job_id']];t=oldlook[e['trap_job_id']]
                repeats=[]
                for rep in [1,2]:
                    cr=next((r for r in historical_raw if r['model']==m and r['world_id']==wid and r['role']=='control' and r.get('replicate')==rep),None)
                    tr=next((r for r in historical_raw if r['model']==m and r['world_id']==wid and r['role']=='trap' and r.get('replicate')==rep),None)
                    repeats.append(None if cr is None or tr is None else cr['grade']['outcome']=='correct' and tr['grade']['outcome']=='lure' and cr['status']==tr['status']=='ok')
                evidence.append({'model':m,'control_job_id':c['job_id'],'trap_job_id':t['job_id'],'control_response':c['response'],'trap_response':t['response'],'additional_repeat_TSP':repeats,'strict_3_of_3':repeats==[True,True],'newly_replicated':False})
            observed.append({'world_id':wid,'family':w['family'],'origin':'historical_v03','source_world':sourceworld[wid],'control':cases[(wid,'control')],'trap':cases[(wid,'trap')],'evidence':evidence})
        elif wid in selected:
            p=selected[wid];c=look[p['control_job_id']];t=look[p['trap_job_id']]
            observed.append({'world_id':wid,'family':w['family'],'origin':'new_adaptive_v04','source_world':sourceworld[wid],'control':cases[(wid,'control')],'trap':candidate_case(candidates[(wid,p['revision'])]),'evidence':[dict(p,control_response=c['response'],trap_response=t['response'])]})
        else:
            attempted=[r for r in rr if r['world_id']==wid and r['role']=='trap' and r['replicate']==0]
            valid=[r for r in attempted if r['status']=='ok' and r['grade']['outcome'] not in ['truncated','manual_review','not_evaluable']]
            expected=3*len(w.get('target_priority',[])[:2])
            reason='no_original_control_correct' if w['status']=='no_original_control_correct' else 'no_qualified_TSP_in_three_complete_edits' if len(valid)==expected else 'incomplete_or_not_evaluable_three_edit_search'
            unresolved.append({'world_id':wid,'family':w['family'],'reason':reason,'candidate_revisions_attempted':sorted({r['revision'] for r in attempted}),'trap_outputs':len(attempted),'valid_trap_outputs':len(valid),'expected_trap_outputs':expected,'statuses':dict(collections.Counter(r['status'] for r in attempted)),'outcomes':dict(collections.Counter(r['grade']['outcome'] for r in attempted))})
    common={'name':'CT-OR Clear Frontier-Observed','version':'0.4.0-dev','utc':utc_now(),'source_dataset_sha256':SOURCE_SHA,'candidate_bank_sha256':sha(CAND),'frozen_round_sha256':{rel(p):sha(p) for p in sorted((OUT/'candidate_rounds').glob('revision*.json'))},'protocol_sha256':sha(OUT/'protocol.json'),'definition':'At least one frontier same-model valid matched Ccorrect and designatedTlure observation. Stability tier separately recorded.','selection_warning':'Positivity-selected exposed development evidence subset; not unbiased performance benchmark.'}
    write_json(OUT/'frontier_observed_dataset.json',dict(common,world_count=len(observed),pair_forms=2*len(observed),worlds=observed))
    write_json(OUT/'unresolved_worlds.json',{'world_count':len(unresolved),'worlds':unresolved})
    for name,records in [('selected_new_evidence',list(selected.values())),('unresolved_worlds',unresolved)]:
        if records:
            keys=list(dict.fromkeys(k for x in records for k in x))
            with (OUT/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as h:
                writer=csv.DictWriter(h,keys);writer.writeheader();writer.writerows(records)
    emit({'exported_observed_worlds':len(observed),'unresolved_worlds':len(unresolved),'family_counts':dict(collections.Counter(w['family'] for w in observed))})

def main():
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['protocol','preflight','prepare','round','confirm','report','export','campaign']);parser.add_argument('--revision',type=int);a=parser.parse_args()
    if a.action=='protocol':prepare_protocol()
    elif a.action=='preflight':preflight()
    elif a.action=='prepare':prepare()
    elif a.action=='round':run_round(a.revision)
    elif a.action=='confirm':confirm()
    elif a.action=='report':report()
    elif a.action=='export':export()
    else:
        for revision in [1,2,3]:run_round(revision)
        confirm();export()

if __name__=='__main__':main()
