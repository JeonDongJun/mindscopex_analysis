"""One formal v0.4 dataset; qualification-only and complete development ledger."""
from __future__ import annotations
import ast,collections,copy,hashlib,json,sys,zipfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import run_ct_or_clear_adaptive_20261115 as R

FORMAL=R.ROOT/'experiments/assets/ct_or_clear_v04_20261115'

def merge():
    primary=R.read(R.OUT/'frontier_observed_dataset.json')
    rescue=R.read(R.OUT/'control_rescue/summary.json')
    source=R.read(R.DATA);worldsource={w['world_id']:w for w in source['worlds']}
    rescuebank=R.read(R.ROOT/'experiments/assets/ct_or_clear_adaptive_20261115/control_rescue_candidates.json')
    rescuecontrols={c['world_id']:c for c in rescuebank['controls']};rescuetraps={(c['world_id'],c['revision']):c for c in rescuebank['candidates']}
    pairs=R.qualify();raw={r['job_id']:r for r in R.rows()}
    oldrows=[r for p in R.OLD.glob('stage_*/responses.jsonl') for r in R.read_jsonl(p)];oldraw={r['job_id']:r for r in oldrows}
    rescuerecords={r['job_id']:r for p in (R.OUT/'control_rescue').glob('stage_*/responses.jsonl') for r in R.read_jsonl(p)}
    rescuepairs=R.read(R.OUT/'control_rescue/paired_evidence.json')
    def details(e,records):
        for role in ['control','trap']:
            r=records[e[role+'_job_id']]
            for field in ['utc','provider','off_evidence','response_model','finish_reason']:
                e[role+'_'+field]=r.get(field)
        return e
    worlds=[];cases=[]
    for p in primary['worlds']:
        row=copy.deepcopy(p);row['cohort']='historical_original_control' if p['origin']=='historical_v03' else 'new_original_control';row['control_edited']=False;row['paired_control_edited']=False
        if p['origin']=='new_adaptive_v04':
            selected=p['evidence'][0];evidence=[]
            for q in pairs:
                if q['world_id']!=p['world_id'] or not q['strict_TSP']:continue
                c,t=raw[q['control_job_id']],raw[q['trap_job_id']]
                e=dict(q,control_response=c['response'],trap_response=t['response'],selected_for_fixed_confirmation=q['model']==selected['model'] and q['revision']==selected['revision'])
                if e['selected_for_fixed_confirmation']:e.update(additional_repeat_TSP=selected['additional_repeat_TSP'],strict_3_of_3=selected['strict_3_of_3'])
                else:e.update(additional_repeat_TSP=[None,None],strict_3_of_3=False)
                evidence.append(details(e,raw))
            row['evidence']=evidence
        else:
            row['evidence']=[details(e,oldraw) for e in row['evidence']]
        row['stable_3_of_3_any_model']=any(e.get('strict_3_of_3') for e in row['evidence'])
        worlds.append(row)
    for s in rescue['observed']:
        w=s['world_id'];control=rescuecontrols[w];trap=rescuetraps[(w,s['revision'])]
        evidence=[]
        for q in rescuepairs:
            if q['world_id']!=w or q['replicate']!=0 or not q['strict_TSP']:continue
            e=copy.deepcopy(s) if q['model']==s['model'] else dict(q,additional_repeat_TSP=[None,None],strict_3_of_3=False,control_response=rescuerecords[q['control_job_id']]['response'],trap_response=rescuerecords[q['trap_job_id']]['response'])
            e['selected_for_fixed_confirmation']=q['model']==s['model'];evidence.append(details(e,rescuerecords))
        worlds.append({'world_id':w,'family':s['family'],'origin':'new_chronological_control_rescue','cohort':'new_edited_chronological_control','control_edited':True,'paired_control_edited':True,'control_version':control.get('control_version'),'source_world':worldsource[w],'control':control,'trap':trap,'evidence':evidence,'stable_3_of_3_any_model':s['strict_3_of_3']})
    assert len({w['world_id'] for w in worlds})==len(worlds)
    notes_path=R.ROOT/'results/ct_or_clear_adaptive_audit_20261115/selected_linguistic_review_notes.json'
    notes={w['world_id']:w for w in R.read(notes_path)['worlds']} if notes_path.exists() else {}
    for w in worlds:
        assert w['evidence'] and any(e.get('strict_TSP',True) for e in w['evidence'])
        if w['world_id'] in notes:
            note=notes[w['world_id']]
            assert hashlib.sha256(w['trap']['question'].encode()).hexdigest()==note['question_sha256']
            w['linguistic_review_notes']=[note]
        w['case_ids']={}
        for role in ['control','trap']:
            c=w[role];case_id=f'{w["world_id"]}__v04_{role}';w['case_ids'][role]=case_id
            cases.append({'case_id':case_id,'world_id':w['world_id'],'family':w['family'],'role':role,'question':c['question'],'answer_spec':c['answer_spec'],'source_case_id':c['case_id'],'source_candidate_id':c.get('candidate_id'),'cohort':w['cohort'],'control_edited':w['control_edited'],'partition':'positivity_selected_development','evidence_world_id':w['world_id'],'linguistic_review_notes':w.get('linguistic_review_notes',[]) if role=='trap' else []})
        assert w['control']['answer_spec']==w['trap']['answer_spec']
    eligible=R.read(R.ELIG)['worlds'];selectedids={w['world_id'] for w in worlds}
    primaryunresolved={w['world_id']:w for w in R.read(R.OUT/'unresolved_worlds.json')['worlds']}
    unresolved=[copy.deepcopy(primaryunresolved[w['world_id']]) for w in eligible if w['world_id'] not in selectedids]
    searchrows=R.rows()
    for w in unresolved:
        answered={rev:{(r['model'],r['case_id']) for r in searchrows if r['world_id']==w['world_id'] and r['role']=='trap' and r['replicate']==0 and r['revision']==rev and r['status']=='ok' and r['grade']['outcome'] in ['correct','lure','other_incorrect']} for rev in [1,2,3]}
        w['valid_semantic_answers_by_revision']={str(rev):len(v) for rev,v in answered.items()}
        w['all_three_wording_edits_answered']=all(answered.values())
        w['reason']='no_qualified_TSP_after_three_answered_wording_edits' if all(answered.values()) else 'incomplete_or_not_evaluable_wording_search'
        w['model_level_missing_or_failed_attempts_retained']=True
    formal={'name':'CT-OR Clear','version':'0.4.0-dev','expanded_name':'Cognitive Traps: Open Response — Clear','utc':R.utc_now(),'status':'frontier-qualified positivity-selected development dataset','qualification':'At least one valid same-model matched control correct and predesignated trap lure. A single observed TSP qualifies; fixed repeat evidence is a separate field.','world_count':len(worlds),'case_count':len(cases),'cases_per_world':2,'source_worlds_considered':720,'families_present':sorted({w['family'] for w in worlds}),'family_counts':dict(collections.Counter(w['family'] for w in worlds)),'cohort_counts':dict(collections.Counter(w['cohort'] for w in worlds)),'stable_3_of_3_any_model_worlds':sum(w['stable_3_of_3_any_model'] for w in worlds),'source_dataset_sha256':R.SOURCE_SHA,'protocol_sha256':R.sha(R.OUT/'protocol.json'),'round_snapshot_sha256':{R.rel(p):R.sha(p) for p in sorted((R.OUT/'candidate_rounds').glob('revision*.json'))},'limitations':['All720source worlds previously exposed: no fresh holdout claim.','Positivity-selected adaptive dataset; not an unbiased model error rate.','Historical TSP observations retained with their original dates/model/OFF evidence; not newly replicated by default.','GLM/Baidu was disabled after one actual reasoning trace and token violation; its unconfirmed new lures are excluded.','Eight rescue worlds use an explicitly labeled chronological control version.','Model composition changed after OFF failure, so per-round gains do not isolate the causal effect of sentence structure.','R3 relocates the query; future activation comparisons require explicitly consistent token/semantic anchors.','No inference about causal SAE features from this wording experiment.'],'worlds':worlds,'cases':cases}
    legacy_keys={(w['world_id'],e['model']) for w in worlds if w['origin']=='historical_v03' for e in w['evidence']}
    legacyrows=[r for r in oldrows if (r['world_id'],r['model']) in legacy_keys]
    legacydir=R.OUT/'legacy_evidence';legacydir.mkdir(exist_ok=True)
    legacyids={r['job_id'] for r in legacyrows}
    for name,records in [('responses',legacyrows),('raw_api_responses',[r for p in R.OLD.glob('stage_*/raw_api_responses.jsonl') for r in R.read_jsonl(p) if r['job_id'] in legacyids]),('requests',[r for p in R.OLD.glob('stage_*/requests.jsonl') for r in R.read_jsonl(p) if r['job_id'] in legacyids])]:
        (legacydir/(name+'.jsonl')).write_text(''.join(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n' for r in records),encoding='utf-8')
    for name in ['run_plan.json','preflight.jsonl']:
        (legacydir/name).write_bytes((R.OLD/name).read_bytes())
    R.write_json(legacydir/'provenance.json',{'original_evidence_rows':len(legacyrows),'original_model_worlds':len(legacy_keys),'original_worlds':18,'old_source_hashes':{R.rel(p):R.sha(p) for p in R.OLD.glob('stage_*/responses.jsonl')},'old_run_plan_sha256':R.sha(R.OLD/'run_plan.json'),'historical_evidence_not_new_replication':True})
    FORMAL.mkdir(parents=True,exist_ok=True);R.write_json(FORMAL/'dataset.json',formal)
    R.write_json(FORMAL/'unresolved_source_worlds.json',{'source_world_count':720,'selected_world_count':len(worlds),'unresolved_world_count':len(unresolved),'worlds':unresolved,'note':'Development search outcomes, not formal dataset cases. Complete3semanticattempts and unevaluable/incomplete scope distinguished in each ledger row.'})
    receipt={'utc':R.utc_now(),'formal_dataset':R.rel(FORMAL/'dataset.json'),'formal_dataset_sha256':R.sha(FORMAL/'dataset.json'),'world_count':len(worlds),'case_count':len(cases),'family_counts':formal['family_counts'],'cohort_counts':formal['cohort_counts'],'stable_3_of_3_any_model_worlds':formal['stable_3_of_3_any_model_worlds'],'unresolved_world_count':len(unresolved)}
    R.write_json(R.OUT/'formal_dataset_receipt.json',receipt)
    stats={'utc':R.utc_now(),'world_count':len(worlds),'selected_fixed_model_by_cohort':{},'supporting_model_worlds_by_cohort':{},'fixed_repeated_TSP_histogram_by_cohort':{},'source_CF_P_diagnostics':{}}
    for cohort in sorted({w['cohort'] for w in worlds}):
        group=[w for w in worlds if w['cohort']==cohort];first=collections.Counter();support=collections.Counter();hist=collections.Counter()
        for w in group:
            chosen=next((e for e in w['evidence'] if e.get('selected_for_fixed_confirmation')),w['evidence'][0]);first[chosen['model']]+=1
            for m in {e['model'] for e in w['evidence']}:support[m]+=1
            if cohort=='historical_original_control':
                tested=[e for e in w['evidence'] if len(e.get('additional_repeat_TSP',[]))==2 and all(v is not None for v in e['additional_repeat_TSP'])]
                if not tested:hist['untested']+=1
                else:hist[str(max(1+sum(e['additional_repeat_TSP']) for e in tested))+'_of_3_any_historically_tested_model']+=1
            else:
                reps=chosen.get('additional_repeat_TSP',[None,None]);hist['incomplete' if any(v is None for v in reps) else str(1+sum(reps))+'_of_3_fixed_selected_model']+=1
        stats['selected_fixed_model_by_cohort'][cohort]=dict(first);stats['supporting_model_worlds_by_cohort'][cohort]=dict(support);stats['fixed_repeated_TSP_histogram_by_cohort'][cohort]=dict(hist)
    stats['first_model_scope']='New cohorts use preselected fixed-confirmation model. Historical cohort reports first positive by frozen priority, not a newly fixed selection.'
    for label,records in [('main_new',[r for r in R.rows() if r['stage']=='confirmation']),('rescue_new',list(rescuerecords.values())),('legacy',legacyrows)]:
        stats['source_CF_P_diagnostics'][label]={role:{'outputs':sum(r['role']==role for r in records),'outcomes':dict(collections.Counter(r['grade']['outcome'] for r in records if r['role']==role)),'valid_OFF':sum(r['role']==role and r['status']=='ok' for r in records)} for role in ['counterfactual','paraphrase']}
    stats['CF_P_scope']='Original-source comprehension checks; CF changes query/truth so designated original lure becomes gold, P is source fact-order reversal. They do not validate edited trap syntax.'
    R.write_json(R.OUT/'final_analysis_statistics.json',stats)
    R.emit(receipt)
    return formal

def report(formal):
    summary=R.read(R.OUT/'summary.json');rescue=R.read(R.OUT/'control_rescue/summary.json')
    source=R.read(R.DATA);families=source['families'];counts=formal['family_counts']
    stable=collections.Counter(w['family'] for w in formal['worlds'] if w['stable_3_of_3_any_model'])
    lines=['# CT-OR Clear v0.4.0-dev — frontier-qualified dataset','',f"전체 720상황에서 최소 한 프론티어 모델의 TSP가 관찰된 {formal['world_count']}상황, {formal['case_count']}개 C/T 문항만 정식 버전에 포함했다. TSP는 같은 모델이 대조군에서 정답을 맞히고 함정 문항에서 미리 지정한 함정답을 낸 쌍이다. 1회 관찰과 세 번 모두 재현된 결과를 분리했다.",'',f"구성: 기존 원문 18상황 + 원래 대조군을 유지한 새 문구 {summary['new_qualified_worlds']}상황 + 대조군의 시간 순서를 명확히 정리한 별도 8상황. 대조군 수정 여부는 각 항목의 control_edited/cohort에 기록했다.",'','| 유형 | 최종 선정 상황 | 최소 한 모델 3/3 재현 |','|---|---:|---:|']
    for family in families:lines.append(f'| {family} | {counts.get(family,0)} | {stable.get(family,0)} |')
    lines+=['','| 구성 | 1회 이상 TSP 상황 | 추가 두 쌍 확인 완료 | 3/3 TSP 상황 | 3/3 / 확인 완료 |','|---|---:|---:|---:|---:|']
    for cohort in ['historical_original_control','new_original_control','new_edited_chronological_control']:
        group=[w for w in formal['worlds'] if w['cohort']==cohort]
        followed=sum(any(len(e.get('additional_repeat_TSP',[]))==2 and all(v is not None for v in e['additional_repeat_TSP']) for e in w['evidence']) for w in group)
        nstable=sum(w['stable_3_of_3_any_model'] for w in group)
        lines.append(f'| {cohort} | {len(group)} | {followed} | {nstable} | {nstable/followed:.1%} |' if followed else f'| {cohort} | {len(group)} | 0 | {nstable} | 미확인 |')
    lines+=['',f"선정된 전체 중 {formal['stable_3_of_3_any_model_worlds']}상황은 같은 모델·같은 문구로 총 세 번 TSP가 재현됐다. 새 두 구성은 확인 전에 모델과 문구를 지정했고, 확인 성적이 좋지 않더라도 다른 성공 후보로 교체하지 않았다. 과거 구성은 당시 확인한 모델 중 하나라도 3/3인 경우를 표시했으며 이번에 새로 반복한 결과가 아니다. 표의 비율은 선별·반복 절차가 달라 구성 간 인과 비교용이 아니다.",'','실험은 원래 사실·질문·정답·함정답을 유지하고 최대 세 번 문장을 바꿨다. 첫 번째는 종속절 안에 조건을 배치하고, 두 번째는 주어와 핵심 술어 사이에 다른 사실을 넣었다. 세 번째는 질문을 중간에 두고 같은 상황의 핵심 단서를 뒤에 제시했다. 각 단계 후보와 SHA를 호출 전에 동결하고 이미 TSP가 확인된 상황은 다음 수정에서 제외했다. R2에서는 OFF 위반 때문에 대상 모델 구성도 바뀌었으므로 단계별 증가분을 문장 구조만의 효과로 해석하지 않는다. R3는 질문의 토큰 위치도 바꾸므로 향후 활성 분석은 비교 위치를 명시해야 한다.','',f"이번 캠페인 실제 API 전송은 사전 점검·명시적 재시도·별도 대조군 확인을 포함해 {summary['actual_model_attempts']:,}회이며, 비용 또는 보수적 상한의 합계는 ${summary['charged_or_upper_USD']:.6f}다. 공동 한도는 10,000회/$10이다.",'','GLM/Baidu에서 OFF 요청에도 reasoning_tokens=1과 추론 필드가 나온 응답 한 건을 확인해 해당 모델의 새 호출을 차단했다. 그 응답과 미전송 항목은 오답/TSP로 집계하지 않았다. 새 GLM 함정답 중 대조군을 다시 확인하지 못한 항목도 양성으로 포함하지 않았다. 원래 대조군을 맞혔던 Mistral/Haiku로 제한된 대체 검증을 수행했고, 그 뒤에는 GLM을 제외한 모델로 진행했다. Grok의 일시적인 공급자 오류는 원응답을 보존한 채 같은 입력으로 제한적으로 복구했다.','',f"정식 데이터에 들어가지 않은 {720-formal['world_count']}상황은 별도 기록으로 남겼다. 탐색한 720상황과 후보 문장 전체는 실험 보관 자료이며 정식 데이터셋의 또 다른 보강 버전으로 취급하지 않는다. TSP가 확인되지 않은 sequential_percentage, base_rate, finite_set_scope, presupposition_entity_substitution 네 유형은 정식 버전에서 제외했다.",'','모든 원래 상황이 이미 모델에 노출되어 있으므로 이번 결과는 개발용 선별 데이터다. 이 집합에서의 함정답 빈도를 일반적인 오류 확률로 해석하거나 새로운 홀드아웃 성능으로 보고하지 않는다. 새 모델·새 맥락으로 독립 평가하는 단계가 별도로 필요하다.','',f"정식 데이터: `{R.rel(FORMAL/'dataset.json')}`",f"미선정 기록: `{R.rel(FORMAL/'unresolved_source_worlds.json')}`",f"실험 원자료: `{R.rel(R.OUT)}`",'']
    path=R.ROOT/'docs/ct_or_clear_v04_adaptive_20261115.md';path.write_text('\n'.join(lines),encoding='utf-8')

def archive():
    paths=[p for p in R.OUT.rglob('*') if p.is_file() and p.suffix!='.zip' and p.name!='archive_receipt.json']
    paths += [p for p in FORMAL.rglob('*') if p.is_file()]
    assets=R.ROOT/'experiments/assets/ct_or_clear_adaptive_20261115'
    paths += [p for p in assets.rglob('*') if p.is_file()]
    paths += [R.DATA,R.ROOT/'docs/ct_or_clear_v04_adaptive_20261115.md']
    paths += [R.ROOT/'scripts'/n for n in ['run_ct_or_clear_adaptive_20261115.py','repair_ct_or_clear_adaptive_transport_20261115.py','extend_ct_or_clear_adaptive_20261115.py','run_ct_or_clear_adaptive_standalone_20261115.py','finalize_ct_or_clear_adaptive_dataset_20261115.py','ct_or_clear_v03_frontier_engine_20261115.py','run_ct_or_clear_v02_20261114.py','ct_or_clear_multivendor_semantic_20261115.py','openrouter_common.py']]
    # Include independently read-only audit receipts when already finalized.
    audit=R.ROOT/'results/ct_or_clear_adaptive_audit_20261115'
    paths += [p for p in audit.glob('*.json') if p.is_file()]
    paths += [R.ROOT/'docs/ct_or_clear_adaptive_audit_20261115.md',R.ROOT/'scripts/audit_ct_or_clear_adaptive_20261115.py']
    paths += [R.ROOT/'docs/ct_or_clear_adaptive_design_20261115.md']
    paths += [R.ROOT/'docs/ct_or_clear_v04_wording_examples_20261115.md']
    paths += [R.ROOT/'scripts'/n for n in ['build_ct_or_clear_adaptive_candidates_20261115.py','build_ct_or_clear_adaptive_round3_20261115.py','build_ct_or_clear_control_rescue_20261115.py','build_ct_or_clear_v03_20261115.py']]
    # Independent audits compare selected historical rows to their original
    # source logs, so preserve those original paths in the replay archive.
    paths += [p for p in R.OLD.glob('stage_*/responses.jsonl') if p.is_file()]
    paths += [R.OLD/'run_plan.json',R.OLD/'preflight.jsonl']
    pending=[p for p in paths if p.suffix=='.py'];known=set(paths)
    while pending:
        p=pending.pop()
        for node in ast.walk(ast.parse(p.read_text(encoding='utf-8-sig'))):
            modules=[]
            if isinstance(node,ast.ImportFrom) and node.module=='scripts':modules=[a.name for a in node.names]
            elif isinstance(node,ast.ImportFrom) and node.module and node.module.startswith('scripts.'):modules=[node.module.removeprefix('scripts.')]
            elif isinstance(node,ast.Import):modules=[a.name.removeprefix('scripts.') for a in node.names if a.name.startswith('scripts.')]
            for module in modules:
                dep=R.ROOT/'scripts'/Path(*module.split('.')).with_suffix('.py')
                if dep.exists() and dep not in known:known.add(dep);paths.append(dep);pending.append(dep)
    paths=sorted(set(p.resolve() for p in paths))
    # Never include credential files or HTTP headers. Exact credential content is
    # checked silently; no secret is printed, embedded, or used as a digest.
    R.load_dotenv(R.ROOT/'.env');key=R.os.environ.get('OPENROUTER_API_KEY','').strip()
    manifest={R.rel(p):R.sha(p) for p in paths}
    destination=R.ROOT/'results/ct_or_clear_adaptive_20261115_evidence.zip'
    with zipfile.ZipFile(destination,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in paths:
            data=p.read_bytes();assert p.name!='.env' and(not key or key.encode() not in data),'Credential content prohibited'
            z.writestr(R.rel(p),data)
        z.writestr('SOURCE_SHA256_MANIFEST.json',json.dumps(manifest,ensure_ascii=False,indent=2))
    receipt={'utc':R.utc_now(),'archive':R.rel(destination),'sha256':R.sha(destination),'bytes':destination.stat().st_size,'source_files':len(paths)}
    R.write_json(R.OUT/'archive_receipt.json',receipt);R.emit(receipt)

if __name__=='__main__':
    formal=merge();report(formal);archive()
