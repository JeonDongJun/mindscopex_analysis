"""Read-only detailed analysis of frozen v0.3 frontier campaign; no API calls."""
from __future__ import annotations
import collections,csv,hashlib,itertools,json,statistics,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import run_ct_or_clear_v03_frontier_20261115 as R
from scripts.openrouter_common import read_jsonl,utc_now
LABELS={'sum_difference':'합계와 차이','work_rate':'작업률·병렬 처리','sequential_percentage':'연속 비율','denominator_switch':'분모 전환','base_rate':'기저율·역조건부','irrelevant_number':'무관한 숫자','state_tracking':'상태 추적','reported_claim':'보고된 주장·출처','rule_violation_search':'조건 규칙의 반례','finite_set_scope':'유한 집합 범위','category_binding':'범주·속성 결속','presupposition_entity_substitution':'전제·엔티티 대체'}
OUT=R.OUT/'report'
def csvout(name,records):
    if not records:return
    keys=list(dict.fromkeys(k for r in records for k in r))
    with(OUT/(name+'.csv')).open('w',encoding='utf-8-sig',newline='')as f:
        w=csv.DictWriter(f,keys);w.writeheader();w.writerows(records)
def usable(c,t,field):return c=='correct'and t=='lure'
def main():
    R.bind();data=R.read(R.DATA);rows,pairs=R.paired();cases={c['case_id']:c for c in data['cases']};worlds={w['world_id']:w for w in data['worlds']};byjob={r['job_id']:r for r in rows};lookup={(r['model'],r['world_id'],r['role'],r.get('replicate',0)):r for r in rows};OUT.mkdir(exist_ok=True)
    modelrows=[];familyrows=[];overlap={};observations=[];follow=[];transitions=[];unique_types=[]
    for part,n in [('new_discovery',480),('new_template_holdout',240)]:
        pp=[p for p in pairs if p['partition']==part and p['replicate']==0];rr=[r for r in rows if cases[r['case_id']]['partition']==part and r.get('replicate',0)==0 and r['role']in['control','trap']]
        for model in R.MODELS:
            p=[x for x in pp if x['model']==model];r=[x for x in rr if x['model']==model]
            rec={'partition':part,'model':model,'expected_pairs':n,'received_pairs':len(p),'API_OFF_valid_pairs':sum(byjob[x['control_job_id']]['status']==byjob[x['trap_job_id']]['status']=='ok'for x in p)}
            for tier,cf,tf,flag in [('exact','control_exact','trap_exact','strict_TSP'),('format','control_format','trap_format','format_TSP')]:
                rec.update({tier+'_control_correct':sum(x[cf]=='correct'for x in p),tier+'_trap_correct':sum(x[tf]=='correct'for x in p),tier+'_trap_lure':sum(x[tf]=='lure'for x in p),tier+'_TSP':sum(x[flag]for x in p),tier+'_usable_pairs':sum(x[cf]in['correct','lure','other_incorrect']and x[tf]in['correct','lure','other_incorrect']for x in p),tier+'_Tlure_Cnotcorrect':sum(x[tf]=='lure'and x[cf]!='correct'for x in p)})
            rec.update({'responses':len(r),'empty_content':sum(not x.get('response','').strip()for x in r),'truncated':sum(x.get('finish_reason')=='length'for x in r),'non_ok':sum(x['status']!='ok'for x in r)})
            rec['Cgold_Tnongold']=sum(x['control_exact']=='correct'and x['trap_exact']!='correct'for x in p);rec['Cnongold_Tgold']=sum(x['control_exact']!='correct'and x['trap_exact']=='correct'for x in p)
            token_values=[x['usage']['completion_tokens']for x in r if isinstance(x.get('usage',{}).get('completion_tokens'),int)];rec['completion_tokens_median']=statistics.median(token_values)if token_values else None;rec['completion_tokens_max']=max(token_values)if token_values else None
            modelrows.append(rec)
            for (c,t),count in sorted(collections.Counter((x['control_exact'],x['trap_exact'])for x in p).items()):transitions.append({'partition':part,'model':model,'control_exact':c,'trap_exact':t,'count':count})
            for fam in data['families']:
                f=[x for x in p if x['family']==fam];familyrows.append({'partition':part,'model':model,'family':fam,'family_KO':LABELS[fam],'pairs':len(f),'Cgold':sum(x['control_exact']=='correct'for x in f),'Tgold':sum(x['trap_exact']=='correct'for x in f),'Tlure':sum(x['trap_exact']=='lure'for x in f),'strict_TSP':sum(x['strict_TSP']for x in f),'format_TSP':sum(x['format_TSP']for x in f)})
        overlap[part]={}
        for tier,flag in [('exact','strict_TSP'),('format','format_TSP')]:
            wm=collections.defaultdict(set)
            for p in pp:
                if p[flag]:wm[p['world_id']].add(p['model'])
            overlap[part][tier]={'unique_worlds':len(wm),'worlds_by_vendor_count':dict(collections.Counter(len(ms)for ms in wm.values())),'at_least_two_vendors':sum(len(ms)>=2 for ms in wm.values()),'all_four_vendors':sum(len(ms)==4 for ms in wm.values()),'world_models':{w:sorted(ms)for w,ms in sorted(wm.items())},'pairwise_shared_worlds':{'|'.join(mm):sum(set(mm)<=ms for ms in wm.values())for mm in itertools.combinations(R.MODELS,2)}}
        for fam in data['families']:
            rec={'partition':part,'family':fam,'family_KO':LABELS[fam],'expected_worlds':n//12}
            for tier in['exact','format']:
                wm={w:ms for w,ms in overlap[part][tier]['world_models'].items()if worlds[w]['family']==fam};rec.update({tier+'_unique_TSP_worlds':len(wm),tier+'_at_least_two_vendors':sum(len(ms)>=2 for ms in wm.values()),tier+'_all_four_vendors':sum(len(ms)==4 for ms in wm.values())})
            unique_types.append(rec)
    selection=R.read(R.OUT/'followup_selection.json')if(R.OUT/'followup_selection.json').exists()else{'selected':[]}
    for s in selection['selected']:
        m,w=s['model'],s['world_id'];reps={p['replicate']:p for p in pairs if p['model']==m and p['world_id']==w};cf=lookup.get((m,w,'counterfactual',0));pa=lookup.get((m,w,'paraphrase',0))
        f={'model':m,'world_id':w,'family':s['family'],'selected_initial_exact_TSP':s['strict_TSP'],'selected_initial_format_TSP':s['format_TSP'],'received_CTpairs':len(reps),'CF_exact':cf['grade']['outcome']if cf else'missing','P_exact':pa['grade']['outcome']if pa else'missing','CF_format':R.semantic(cases[cf['case_id']],cf)if cf else'missing','P_format':R.semantic(cases[pa['case_id']],pa)if pa else'missing'}
        for tier,flag in [('exact','strict_TSP'),('format','format_TSP')]:
            f[tier+'_TSP_3of3']=all(k in reps and reps[k][flag]for k in[0,1,2]);f[tier+'_TSP_count_3']=sum(reps.get(k,{}).get(flag,False)for k in[0,1,2]);f[tier+'_stable_CF_P']=f[tier+'_TSP_3of3']and f['CF_'+tier]==f['P_'+tier]=='correct'and cf['status']==pa['status']=='ok'
        follow.append(f)
    for p in pairs:
        if p['replicate']or not(p['strict_TSP']or p['format_TSP']):continue
        c,t=byjob[p['control_job_id']],byjob[p['trap_job_id']];observations.append({**p,'template_group_id':worlds[p['world_id']]['template_group_id'],'heuristic_id':worlds[p['world_id']]['heuristic_id'],'control_question':cases[c['case_id']]['question'],'trap_question':cases[t['case_id']]['question'],'gold':cases[t['case_id']]['answer_spec']['gold'],'lure':cases[t['case_id']]['answer_spec']['lure'],'control_response':c['response'],'trap_response':t['response'],'control_OFF':c['off_evidence'],'trap_OFF':t['off_evidence']})
    combined=[]
    for model in R.MODELS:
        source=[m for m in modelrows if m['model']==model];rec={'partition':'all720','model':model}
        for key in source[0]:
            if key not in['partition','model','completion_tokens_median','completion_tokens_max']:rec[key]=sum(m[key]for m in source)
        token_values=[r['usage']['completion_tokens']for r in rows if r['model']==model and r.get('replicate',0)==0 and r['role']in['control','trap']and isinstance(r.get('usage',{}).get('completion_tokens'),int)];rec['completion_tokens_median']=statistics.median(token_values)if token_values else None;rec['completion_tokens_max']=max(token_values)if token_values else None
        combined.append(rec)
    combined_types=[]
    for fam in data['families']:
        source=[f for f in unique_types if f['family']==fam];rec={'partition':'all720','family':fam,'family_KO':LABELS[fam]}
        for key in source[0]:
            if key not in['partition','family','family_KO']:rec[key]=sum(f[key]for f in source)
        combined_types.append(rec)
    changes=[{'job_id':r['job_id'],'model':r['model'],'case_id':r['case_id'],'exact':r['grade']['outcome'],'format':R.semantic(cases[r['case_id']],r)}for r in rows if r['grade']['outcome']!=R.semantic(cases[r['case_id']],r)]
    pre=read_jsonl(R.OUT/'preflight.jsonl');attempts=sum(len(read_jsonl(p))for p in R.OUT.glob('stage_*/requests.jsonl'));spent=sum(r['charged_or_upper_USD']for r in rows)+sum(float(r.get('response',{}).get('usage',{}).get('cost')or 0)for r in pre)
    summary={'utc':utc_now(),'dataset_sha256':R.SHA,'run_plan_sha256':R.sha(R.OUT/'run_plan.json'),'all_dataset_responses':len(rows),'all_API_attempts_including_preflight':attempts+len(pre),'cost_or_conservative_upper_including_preflight_USD':spent,'status_counts':dict(collections.Counter(r['status']for r in rows)),'models':modelrows,'overlaps':overlap,'followup':{'candidate_model_worlds':selection.get('candidate_model_worlds',0),'selected_model_worlds':len(selection['selected']),'not_selected_model_worlds':selection.get('not_selected_model_worlds',0),'received_model_worlds':sum(f['received_CTpairs']>1 or f['CF_exact']!='missing'or f['P_exact']!='missing'for f in follow),'complete_model_worlds':sum(f['received_CTpairs']==3 and f['CF_exact']!='missing'and f['P_exact']!='missing'for f in follow),'exact_3of3':sum(f['exact_TSP_3of3']for f in follow),'format_3of3':sum(f['format_TSP_3of3']for f in follow),'exact_3of3_CF_Pcorrect':sum(f['exact_stable_CF_P']for f in follow),'format_3of3_CF_Pcorrect':sum(f['format_stable_CF_P']for f in follow)}}
    summary['format_only_outcome_changes']=len(changes)
    summary['combined_all720_models']=combined
    summary['combined_all720_unique_TSP_worlds']={tier:sum(overlap[part][tier]['unique_worlds']for part in overlap)for tier in['exact','format']}
    summary['combined_all720_TSP_two_or_more_vendors']={tier:sum(overlap[part][tier]['at_least_two_vendors']for part in overlap)for tier in['exact','format']}
    for name,obj in [('analysis_summary',summary),('overlaps',overlap),('observations',observations),('followup',follow),('format_only_changes',changes)]:R.V.write_json(OUT/(name+'.json'),obj)
    for name,obj in [('models_detailed',modelrows),('families_detailed',familyrows),('unique_types',unique_types),('models_all720',combined),('unique_types_all720',combined_types),('followup',follow),('outcome_transitions',transitions),('format_only_changes',changes)]:csvout(name,obj)
    complete_initial=sum(m['received_pairs']for m in modelrows if m['partition']=='new_discovery')==1920
    complete_holdout=sum(m['received_pairs']for m in modelrows if m['partition']=='new_template_holdout')==960
    doc=['# CT-OR Clear v0.3 신규 상황의 프론티어 OFF 검증','',f'실행 상태: discovery {"완료"if complete_initial else"진행 중"}, holdout {"완료"if complete_holdout else"미완료 또는 release 대기"}. 표의 분모와 수신 수를 함께 확인해야 한다.','',f'생성 시각: {utc_now()}. 데이터 SHA256 `{R.SHA}`. API 호출 수는 사전 검증과 명시적429 재전송을 포함해 {attempts+len(pre):,}회, 보고 비용 또는 보수적 상한 합계는 ${spent:.6f}다.','',
         '720개 신규 상황 중 discovery480개와 맥락 템플릿 홀드아웃240개를 구분한다. template_group_id와 맥락은 나누지만 유형별 추상 문법을 공유하므로 새 문법 일반화 검증이라고 부르지 않는다. 같은 맥락에서 나온 수치·엔티티 변형들은 독립 표본이 아니다. 각 상황에서 같은 사실과 정답을 가진 v0 대조(C)·함정(T)를 각각 독립 API 요청으로 준다. v1/v2는 이번 검증에서 사용하지 않는다. TSP(Trap-Sensitive Pair)는 C 정답이면서 T가 사전에 정한 함정답인 모델–상황 쌍이다. 다른 오답·빈 출력·잘림·OFF 미확인 응답은 함정답으로 승격하지 않는다.','',
         '모든 숫자 문항은 exact integer/fraction을 명시한다. 주 결과는 동결 FINAL 채점기의 exact Fraction/entity/set 판정이다. 명시적 inline FINAL·terminal boxed를 읽는 보조 형식 판정은 수집 전에 동결했고 반올림 허용은 전혀 없다. 두 결과를 합치지 않는다.','']
    doc+=['## 전체720상황 집계','','| 모델 | 수신 쌍 | OFF 유효 쌍 | C 정답 | T 정답 | T 지정 함정답 | TSP | 보조 TSP |','| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for m in combined:doc.append(f"| {m['model']} | {m['received_pairs']}/{m['expected_pairs']} | {m['API_OFF_valid_pairs']} | {m['exact_control_correct']} | {m['exact_trap_correct']} | {m['exact_trap_lure']} | {m['exact_TSP']} | {m['format_TSP']} |")
    doc+=['','이 합계는 discovery와 동결 후 홀드아웃의 최초 C/T 한 쌍씩을 합친 기술통계다. 선택된 discovery 반복·CF/P 응답은 위 표에 더하지 않는다. 두 분할의 일반화 평가 의미가 다르므로 아래에 별도로 제시한다.','']
    if complete_initial and complete_holdout:
        doc+=['이번 고정 표현의 유발 효과는 제한적이다. 신규 discovery에서는 적어도 한 모델의 TSP인 상황이17/480개였지만, 맥락 홀드아웃에서는1/240개였다. 전체720상황에서 C/T 정답 수는 Grok·Mistral·GLM이 같고 Haiku는711 대708이다. 따라서 현재 은행이 프론티어 모델 전반에서 정답률을 낮추는 안정적인 함정이라고 주장하기 어렵다. 관찰된 일부 실패와 반복 사례는 보존하되, 향후 개선은 별도 개발 데이터와 새 홀드아웃을 두어 검증해야 한다.','']
    if(OUT/'CT_OR_Clear_v03_TSP_types.png').exists():doc+=['![유형별 원 채점 TSP](../results/ct_or_clear_v03_frontier_20261115/report/CT_OR_Clear_v03_TSP_types.png)','']
    if(OUT/'exposure_manifest.json').exists():
        exposure=R.read(OUT/'exposure_manifest.json');doc+=[f"완료된 API 노출은 전체720상황의 서로 다른 문항 형태 {exposure['queried_unique_question_forms']:,}개다. 남은 {exposure['unqueried_forms_sharing_seen_worlds']:,}형태는 미조회지만 이미 읽은 같은 상황의 형제 표현이므로 새로운 상황 홀드아웃으로 사용할 수 없다. 원 은행의 never_queried_at_creation 표시는 생성 당시 이력이며, 현재 노출 이력은 report/exposure_manifest.json에 기록했다.",'','![출처와 API 노출 범위](../results/ct_or_clear_v03_frontier_20261115/report/CT_OR_Clear_v03_source_exposure.png)','']
    for part,label in [('new_discovery','Discovery 480상황'),('new_template_holdout','템플릿 홀드아웃 240상황')]:
        doc+=['## '+label,'','| 모델 | 수신 쌍 | OFF 유효 쌍 | C 정답 | T 정답 | T 지정 함정답 | TSP | 보조 TSP |','| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
        for m in modelrows:
            if m['partition']==part:doc.append(f"| {m['model']} | {m['received_pairs']}/{m['expected_pairs']} | {m['API_OFF_valid_pairs']} | {m['exact_control_correct']} | {m['exact_trap_correct']} | {m['exact_trap_lure']} | {m['exact_TSP']} | {m['format_TSP']} |")
        ov=overlap[part]['exact'];doc+=['',f"원 채점 TSP 합집합은 {ov['unique_worlds']}상황, 두 개발사 이상 공통 {ov['at_least_two_vendors']}상황, 네 개발사 공통 {ov['all_four_vendors']}상황이다. 같은 상황의 한 번 관찰은 오류 확률이나 공통 내부 기전을 증명하지 않는다.",'']
        doc+=['| 유형 | Haiku | Grok | Mistral | GLM |','| --- | ---: | ---: | ---: | ---: |']
        for fam in data['families']:
            f=[x for x in familyrows if x['partition']==part and x['family']==fam];doc.append('| '+LABELS[fam]+' | '+' | '.join(str(x['strict_TSP'])+'/'+str(x['pairs'])for x in f)+' |')
        doc+=['','각 셀은 원 채점 TSP/수신 C–T 쌍이다. 유형당 최종 분모는 discovery40, holdout20이다. 아직 수신하지 않은0/0을 함정이 없다는 결과로 해석하지 않는다.','']
    fs=summary['followup'];doc+=['## 반복 및 의미 대조','',f"최초 원/보조 TSP 합집합 {fs['candidate_model_worlds']} 모델–상황 쌍 중 사전 해시 순서와 모델별 최대40개 제한으로 {fs['selected_model_worlds']}쌍을 선택했다. 선택 쌍마다 새로운 C/T 두 번과 CF/P를 별도 요청하는 계획이며, 이중 {fs['complete_model_worlds']}쌍의 후속 응답이 완료됐다. 최초 포함 3/3 원 TSP는 {fs['exact_3of3']}쌍, 여기에 CF/P 모두 정답인 쌍은 {fs['exact_3of3_CF_Pcorrect']}쌍이다. 보조 판정은 각각 {fs['format_3of3']}, {fs['format_3of3_CF_Pcorrect']}쌍이며 주 결과에 소급 합치지 않는다.",'',
         'CF는 필요한 사실을 바꾸어 원 함정답이 정답이 되게 한 반사실 대조다. P는 사실 순서 역전이므로 독립적으로 새로 쓴 패러프레이즈나 별도 문법 일반화 검증으로 보지 않는다. 반복 대상은 최초 오류로 선택된 코호트이며 전체 데이터의 불편 추정치가 아니다.','',
         '## 실행과 해석 범위','',
         'Haiku5.5는 Anthropic, Grok4.3은 xAI, MistralMedium3.5는 Mistral 경로로 고정했다. GLM5.2는 Baidu의 공개 FP8 경로이며 다른 모델과 같은 정밀도라고 가정하지 않는다. 각 응답마다 reported reasoning_tokens=0, trace 없음, thinking 태그 없음, 제공자 일치를 확인한다. OFF 설정·계측은 서비스 내부 사고 부재를 입증하지 않는다. 실제로 GLM의 일부 응답은 content에 자기설명식 풀이를 쓴다. 이 응답을 사후 임의 제외하지 않았고 모델별 출력 토큰 중앙값·최댓값을 CSV에 남겼다. 공개 모델·경로 metadata를 저장했으며 가중치 바이트·서빙 템플릿은 직접 검증하지 않았다.','',
         'Holdout은 root가 Qwen feature/steering 정책 파일의 SHA를 동결한 release receipt를 제공한 뒤에만 요청한다. 프론티어 홀드아웃 결과로 정책이나 표현을 다시 선택하지 않는다. 이번 결과는 SLM feature 발견이나 개입 효과를 직접 입증하지 않으며 별도 Qwen 분석과 구분한다.','',
         '## 산출물','',
         '- 동결 계획·사전 검증: `results/ct_or_clear_v03_frontier_20261115/{run_plan.json,preflight.jsonl}`',
         '- 요청·원 API·주 채점: 같은 경로 `stage_*/{jobs.json,requests.jsonl,raw_api_responses.jsonl,responses.jsonl}`',
         '- 모델·유형·공통 상황·실제 문제/답·반복 결과: `report/{analysis_summary.json,models_detailed.csv,families_detailed.csv,overlaps.json,observations.json,followup.json}`','']
    (ROOT/'docs/ct_or_clear_v03_frontier_20261115.md').write_text('\n'.join(doc),encoding='utf-8')
    print(json.dumps({'responses':len(rows),'API_attempts_including_preflight':attempts+len(pre),'cost_or_upper':spent,'discovery_TSP_unique':overlap['new_discovery']['exact']['unique_worlds'],'holdout_TSP_unique':overlap['new_template_holdout']['exact']['unique_worlds'],'followup':fs},ensure_ascii=False))
if __name__=='__main__':main()
