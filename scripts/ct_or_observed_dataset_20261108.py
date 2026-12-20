"""Observed-once curation with exact failing strings and per-provider evidence.

Original175worlds remain unchanged. A parent world is one sample; variants and
model observations remain nested children rather than independent situations.
"""
from __future__ import annotations
import collections
import copy
import csv
import hashlib
import html
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT/'results/cognitive_traps_frontier_trap_search_20261107'
ALT=ROOT/'results/cognitive_traps_frontier_nebius_confirmation_20261107'
RUN=ROOT/'results/cognitive_traps_observed_expansion_20261108'
DATA=ROOT/'experiments/assets/cognitive_traps_frontier_observed_v1_20261108'
MODELS=('openai/gpt-6.1-terra','openai/gpt-6-luna','deepseek/deepseek-v4-pro-0813')


def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def textsha(s):return hashlib.sha256(s.encode()).hexdigest()
def dump(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def jsonl(p):return [json.loads(s) for s in Path(p).read_text(encoding='utf-8').splitlines()] if Path(p).exists() else []


def original_worlds():
    reg=read(ROOT/'experiments/datasets/ct_or_current.json');p=ROOT/reg['primary_view_path'];assert sha(p)==reg['primary_view_sha256']
    return {c['scenario_id']:c for c in read(p)['cases'] if c['role']=='control_base'}


def valid_response(row):
    ev=row.get('off_evidence',{})
    return (row.get('status')=='ok' and ev.get('reasoning_tokens')==0
            and not ev.get('trace_fields') and not ev.get('visible_thinking_tags')
            and row.get('finish_reason')!='length' and bool(row.get('generation_id')))


def evidence_row(row,outcome,source):
    return {'source':source,'job_id':row['job_id'],'generation_id':row.get('generation_id'),
            'utc':row.get('utc'),'model':row['model'],'provider':row.get('provider'),
            'response':row.get('response',''),'response_sha256':textsha(row.get('response','')),
            'outcome':outcome,'primary_outcome':row.get('primary_outcome',row.get('grade',{}).get('pre_semantic_outcome',row.get('grade',{}).get('outcome'))),
            'reported_reasoning_tokens':row['off_evidence']['reasoning_tokens']}


def pair_record(world,control_case,trap_case,crow,trow,source,matched):
    if not(valid_response(crow) and valid_response(trow)):return None
    if crow['model']!=trow['model'] or crow.get('provider')!=trow.get('provider'):return None
    co=crow.get('reviewed_outcome',crow['grade']['outcome']);to=trow.get('reviewed_outcome',trow['grade']['outcome'])
    if co!='correct' or to!='lure':return None
    assert trap_case['oracle']==world['oracle'] and trap_case['answer_spec']==world['answer_spec']
    assert control_case['oracle']==trap_case['oracle'] and control_case['answer_spec']==trap_case['answer_spec']
    if matched:assert control_case['query']==trap_case['query'] and control_case['atomic_facts']==trap_case['atomic_facts']
    assert all(f in trap_case['atomic_facts'] for f in world['atomic_facts'])
    return {'parent_world_id':world['scenario_id'],'family':world['family'],
            'control_question':control_case['question'],'trap_question':trap_case['question'],
            'query':trap_case['query'],'source_query':world['query'],'atomic_facts':trap_case['atomic_facts'],
            'oracle':copy.deepcopy(world['oracle']),'answer_spec':copy.deepcopy(world['answer_spec']),
            'variant_id':trap_case.get('variant_id'),'matched_information_control':matched,
            'control':evidence_row(crow,co,source),'trap':evidence_row(trow,to,source)}


def collect_previous():
    worlds=original_worlds();pairs=[]
    for folder in (OLD,ALT):
        for w in read(folder/'confirmation_world_results.json')['worlds']:
            for rep in range(3):
                rr={r['role']:r for r in w['rows'] if r['replicate']==rep}
                c,t=rr['matched_control'],rr['trap']
                p=pair_record(worlds[w['parent_scenario_id']],c['case'],t['case'],c,t,str(folder.relative_to(ROOT)),True)
                if p:pairs.append(p)
    # Discovery hits have a correct source-control, but additions/new wording
    # were not necessarily verified in a freshly matched control: flag them.
    baseline=[]
    for r in jsonl(OLD/'baseline/responses.jsonl'):
        if r['model']!='deepseek/deepseek-v4-pro-0813':baseline.append(r)
    baseline+=jsonl(OLD/'baseline_deepinfra/responses.jsonl')
    byid={r['job_id']:r for r in baseline}
    for name in ('baseline_individual_reviews.json','baseline_deepinfra_individual_reviews.json'):
        for v in read(OLD/name)['reviews']:
            byid[v['job_id']]['reviewed_outcome']=v['reviewed_outcome']
    by={(r['model'],r['parent_scenario_id']):r for r in baseline}
    for stage in ('round1','round2','round3'):
        jobs={j['job_id']:j for j in read(OLD/stage/'jobs.json')['jobs']}
        for r in jsonl(OLD/stage/'responses.jsonl'):
            j=jobs[r['job_id']];c=j['case'];w=worlds[c['parent_scenario_id']];b=by[(r['model'],c['parent_scenario_id'])]
            p=pair_record(w,w,c,b,r,str((OLD/stage).relative_to(ROOT)),False)
            if p:pairs.append(p)
    return pairs


def aggregate(pairs):
    grouped=collections.defaultdict(list)
    for p in pairs:
        key=(p['parent_world_id'],textsha(p['control_question']),textsha(p['trap_question']))
        grouped[key].append(p)
    variants=[]
    for key,rows in grouped.items():
        unique={r['control']['source']+'|'+r['control']['job_id']+'|'+r['trap']['source']+'|'+r['trap']['job_id']:r for r in rows}
        rows=list(unique.values());p=copy.deepcopy(rows[0]);p.pop('control');p.pop('trap')
        p.update(observations=[{'control':r['control'],'trap':r['trap'],'matched_information_control':r['matched_information_control']} for r in rows],
                 n_positive_observations=len(rows),models=sorted({r['trap']['model'] for r in rows}),
                 matched_information_control=any(r['matched_information_control'] for r in rows))
        p['evidence_level']='matched_pair_observed_once_or_more' if p['matched_information_control'] else 'source_control_only_screening_observation'
        variants.append(p)
    best={}
    for p in sorted(variants,key=lambda p:(p['parent_world_id'],not p['matched_information_control'],-p['n_positive_observations'],-len(p['models']),len(p['trap_question']),textsha(p['trap_question']))):
        best.setdefault(p['parent_world_id'],p)
    return variants,list(best.values())


def publish(pairs,folder,status):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    variants,primary=aggregate(pairs);worlds=original_worlds();taxonomy=read(ROOT/'experiments/assets/cognitive_traps_open_response_v3_20261105/taxonomy.json')['types']
    cases=[]
    for p in primary:
        common={k:copy.deepcopy(p[k]) for k in ('parent_world_id','family','query','source_query','atomic_facts','oracle','answer_spec','variant_id','models','evidence_level','matched_information_control')}
        common['dataset_id']='CT-OR-Frontier-Observed-v1';common['n_positive_observations']=p['n_positive_observations'];common['observation_references']=p['observations']
        for role in ('control','trap'):
            c=copy.deepcopy(common);c.update(case_id='ctorObs_'+textsha(p['parent_world_id'])[:16]+'__'+role,
                question=p['control_question'] if role=='control' else p['trap_question'],role=role)
            cases.append(c)
    counts=collections.Counter(p['family'] for p in primary)
    info={'dataset_id':'CT-OR-Frontier-Observed-v1','version':'1.0.0-dev' if status!='sealed' else '1.0.0',
          'status':status,'parent_dataset':'CT-OR-v3','parent_world_pool':175,'language':'en',
          'n_observed_worlds':len(primary),'n_primary_inputs':len(cases),'n_observed_variants':len(variants),
          'n_matched_control_worlds':sum(p['matched_information_control'] for p in primary),
          'n_source_control_only_worlds':sum(not p['matched_information_control'] for p in primary),
          'n_remaining_worlds':175-len(primary),'types_present':len(counts),'by_type':dict(counts),
          'inclusion':'At least one approved frontier model/provider has a valid OFF correct control and designated lure on this exact trap wording. Source-control-only discovery evidence is explicitly flagged.',
          'unit':'One parent world is one sample. Primary C/T pair perworld; additional variants and all observations are nested children.',
          'not_a_structural_causality_proof':True,'not_a_population_failure_rate_estimate':True,
          'no_independent_human_review_claim':True,'historically_exposed_parent_worlds':True}
    dump(folder/'en/core.json',dict(info,cases=cases));dump(folder/'observed_variants.json',{'variants':variants});dump(folder/'summary.json',info)
    dump(folder/'taxonomy.json',{'types':[dict(t,n_observed_worlds=counts[t['family']]) for t in taxonomy]})
    statuses=[{'parent_world_id':w,'family':c['family'],'observed':w in {p['parent_world_id'] for p in primary}} for w,c in worlds.items()]
    dump(folder/'all_175_membership.json',statuses)
    esc=lambda x:html.escape(str(x));labels={t['family']:t['name_ko'] for t in taxonomy};cards=[]
    for p in primary:
        ev=''.join('<tr><td>'+esc(v['trap']['model'])+'</td><td>'+esc(v['trap']['provider'])+'</td><td>'+esc(v['control']['response'])+'</td><td>'+esc(v['trap']['response'])+'</td></tr>' for v in p['observations'])
        cards.append('<details><summary>'+esc(labels[p['family']])+' · '+esc(p['parent_world_id'])+' · '+esc(p['evidence_level'])+'</summary><p>정답: <b>'+esc(p['answer_spec']['gold']['canonical'])+'</b> · 지정 함정답: '+esc(p['answer_spec']['lure']['canonical'])+'</p><div class="grid"><div><b>대조 문항</b><pre>'+esc(p['control_question'])+'</pre></div><div><b>실제로 함정답이 나온 문항</b><pre>'+esc(p['trap_question'])+'</pre></div></div><table><tr><th>모델</th><th>제공 경로</th><th>대조 응답</th><th>함정 응답</th></tr>'+ev+'</table></details>')
    page='<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>CT-OR Frontier Observed v1</title><style>body{max-width:1400px;margin:32px auto;padding:0 18px;font:16px/1.65 system-ui;background:#f5f7fa;color:#18283d}details{background:white;border:1px solid #d2dce8;border-radius:8px;padding:14px;margin:12px 0}summary{cursor:pointer}.grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}pre{white-space:pre-wrap;font:14px/1.6 system-ui;background:#f0f4f8;padding:12px}table{border-collapse:collapse;width:100%}th,td{border:1px solid #d2dce8;padding:8px;text-align:left}@media(max-width:750px){.grid{grid-template-columns:1fr}}</style><h1>CT-OR Frontier-Observed v1</h1><p>기존175상황 중 한 모델에서라도 대조 정답·지정 함정답이 1회 이상 관찰된 실제 영어 표현을 선별했다. 현재 '+str(len(primary))+'상황·'+str(len(cases))+'주 입력이며, 추가 표현은 별도 파일에 유지한다. 반복 횟수나 표현 개수를 독립 상황 수로 세지 않는다.</p><p>동일한 추가 정보·질문을 사용한 대응 대조가 있는 상황: '+str(info['n_matched_control_worlds'])+'개. 원래 대조군만 확인된 탐색 관찰: '+str(info['n_source_control_only_worlds'])+'개. 이는 구조적 원인의 확정이나 매번 실패한다는 뜻이 아니다. API 오류·잘림·미판정은 포함 근거가 아니다.</p>'+''.join(cards)+'</html>'
    (folder/'examples.html').write_text(page,encoding='utf-8')
    manifest={p.relative_to(folder).as_posix():{'sha256':sha(p),'bytes':p.stat().st_size} for p in folder.rglob('*') if p.is_file() and p.name!='manifest.json'}
    dump(folder/'manifest.json',manifest)
    return info


def initial():
    path=DATA/'initial_snapshot';assert not path.exists()
    pairs=collect_previous();RUN.mkdir(parents=True,exist_ok=True);dump(RUN/'initial_pair_observations.json',{'pairs':pairs})
    info=publish(pairs,path,'frozen_before_new_search')
    assert info['n_observed_worlds']==76 and info['n_matched_control_worlds']==72
    remaining=[w for w in original_worlds() if w not in {p['parent_world_id'] for p in pairs}]
    dump(RUN/'remaining_before_search.json',{'worlds':remaining,'n':len(remaining),'initial_dataset_summary_sha256':sha(path/'summary.json')})
    print(json.dumps(info,ensure_ascii=False))


if __name__=='__main__':initial()
