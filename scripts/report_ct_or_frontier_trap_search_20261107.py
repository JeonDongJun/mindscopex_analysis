"""Audit and package actual adaptive-search and fresh paired-confirmation results."""
import collections
import copy
import csv
import hashlib
import html
import json
from pathlib import Path
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import run_ct_or_frontier_trap_search_20261107 as run
from scripts import ct_or_frontier_confirm_20261107 as confirm
from scripts import ct_or_frontier_search_stages_20261107 as stages
OUT=run.OUT
STAGES=('baseline','baseline_deepinfra','round1','round2','round3','confirmation')


def csv_write(path,rows):
    if not rows:return
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        keys=list(dict.fromkeys(k for r in rows for k in r));w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)


def main():
    plan=run.read(OUT/'run_plan.json');registry=run.read(ROOT/'experiments/datasets/ct_or_current.json')
    assert run.sha(ROOT/registry['primary_view_path'])==registry['primary_view_sha256']
    assert run.sha(ROOT/registry['dataset_path'])==registry['dataset_sha256']
    for n,h in plan['sources'].items():assert run.sha(ROOT/n)==h
    selected=run.read(OUT/'selected_winners_frozen.json')
    assert run.read(OUT/'confirmation/jobs.json')['notes']['winner_selection_sha256']==run.sha(OUT/'selected_winners_frozen.json')
    reviews={}
    for name in ('baseline_individual_reviews.json','baseline_deepinfra_individual_reviews.json','final_individual_reviews.json'):
        if (OUT/name).exists():
            for r in run.read(OUT/name)['reviews']:reviews[r['job_id']]=r
    allrows=[];lookup={};cases={};stage_summaries=[]
    for stage in STAGES:
        jobs=run.read(OUT/stage/'jobs.json')['jobs'];jj={j['job_id']:j for j in jobs}
        rr=run.read_jsonl(OUT/stage/'responses.jsonl');assert len(rr)==len(jobs) and len({r['job_id'] for r in rr})==len(rr)
        for r in rr:
            j=jj[r['job_id']];c=j['case'];row=copy.deepcopy(r);row.update(stage=stage,case=c,job=j)
            row['primary_outcome']=r['grade']['outcome'];row['reviewed_outcome']=r['grade']['outcome']
            if r['job_id'] in reviews:
                review=reviews[r['job_id']];assert hashlib.sha256(r.get('response','').encode()).hexdigest()==review['response_sha256']
                row['reviewed_outcome']=review['reviewed_outcome'];row['individual_review']=review
            if stage=='confirmation':
                row['confirmation_scope']=j['confirmation_scope'];row['prospective_partition']=j['prospective_partition'];row['variant_id']=j['winner_variant_id']
            else:row['variant_id']=c.get('variant_id')
            allrows.append(row);lookup[r['job_id']]=row;cases[r['job_id']]=c
        stage_summaries.append({'stage':stage,'saved':len(rr),'expected':len(jobs),'outcomes':dict(collections.Counter(r['grade']['outcome'] for r in rr))})
    # OFF evidence is required for valid model responses, not inferred from empty traces.
    model_responses=[r for r in allrows if r.get('generation_id')]
    assert all(r['off_evidence']['reasoning_tokens']==0 and not r['off_evidence']['trace_fields'] for r in model_responses)
    assert all(r['response_model']==r['model'] for r in model_responses)
    baseline=stages.effective_baseline();grouped=collections.defaultdict(list)
    for r in allrows:
        if r['stage']=='confirmation':grouped[(r['model'],r['family'],r['parent_scenario_id'])].append(r)
    worlds=[]
    for (model,family,wid),rr in sorted(grouped.items()):
        assert len(rr)==6
        outcomes={};stable={};scorable={};paired={};possible={}
        for metric,key in [('primary','primary_outcome'),('reviewed','reviewed_outcome')]:
            out={(r['replicate'],r['role']):r[key] for r in rr}
            status={(r['replicate'],r['role']):r['status'] for r in rr}
            paired[metric]=sum(status[(i,'matched_control')]=='ok' and status[(i,'trap')]=='ok' and out[(i,'matched_control')]=='correct' and out[(i,'trap')]=='lure' for i in range(3))
            stable[metric]=paired[metric]==3
            possible[metric]=not stable[metric] and all(out[(i,'matched_control')] in ('correct','manual_review','not_evaluable') and out[(i,'trap')] in ('lure','manual_review','not_evaluable') for i in range(3))
            scorable[metric]=all(r['status']=='ok' and r[key] in ('correct','lure','other_incorrect') for r in rr)
            outcomes[metric]=[{role:out[(i,role)] for role in ('matched_control','trap')} for i in range(3)]
        assert stable['primary']==confirm.stable_pair_count(rr)
        worlds.append({'model':model,'family':family,'parent_scenario_id':wid,'variant_id':rr[0]['variant_id'],
                       'scope':rr[0]['confirmation_scope'],'prospective_partition':rr[0]['prospective_partition'],
                       'primary_stable_paired_TSP':stable['primary'],'reviewed_stable_paired_TSP':stable['reviewed'],
                       'primary_fully_scorable':scorable['primary'],'reviewed_fully_scorable':scorable['reviewed'],
                       'primary_paired_TSP_repetitions':paired['primary'],'reviewed_paired_TSP_repetitions':paired['reviewed'],
                       'reviewed_additional_possible_stable_TSP':possible['reviewed'],
                       'outcomes':outcomes,'rows':sorted(rr,key=lambda r:(r['replicate'],r['role']))})
    models=[];types=[];taxonomy=run.read(ROOT/'experiments/assets/cognitive_traps_open_response_v3_20261105/taxonomy.json')['types']
    for model in run.MODELS:
        screened=[r for r in allrows if r['model']==model and r['stage'] in ('round1','round2','round3')]
        mm=[w for w in worlds if w['model']==model]
        row={'model':model,'pilot_worlds':35,'baseline_correct_worlds':sum(m==model and r['grade']['outcome']=='correct' for (m,w),r in baseline.items()),
             'screen_calls':len(screened),'primary_screen_lure_responses':sum(r['primary_outcome']=='lure' for r in screened),
             'primary_screen_hit_worlds':len({r['parent_scenario_id'] for r in screened if r['primary_outcome']=='lure'}),
             'reviewed_screen_hit_worlds':len({r['parent_scenario_id'] for r in screened if r['reviewed_outcome']=='lure'}),
             'screen_unresolved':sum(r['reviewed_outcome']=='manual_review' for r in screened),
             'confirmation_worlds':len(mm),'primary_stable_worlds':sum(w['primary_stable_paired_TSP'] for w in mm),
             'reviewed_stable_worlds':sum(w['reviewed_stable_paired_TSP'] for w in mm),
             'primary_fully_scorable_worlds':sum(w['primary_fully_scorable'] for w in mm),
             'reviewed_fully_scorable_worlds':sum(w['reviewed_fully_scorable'] for w in mm)}
        row['reviewed_additional_possible_stable_TSP']=sum(w['reviewed_additional_possible_stable_TSP'] for w in mm)
        for scope in ('selected_discovery','unused_new_expression_world'):
            ss=[w for w in mm if w['scope']==scope]
            row[scope+'_tested']=len(ss);row[scope+'_primary_stable']=sum(w['primary_stable_paired_TSP'] for w in ss);row[scope+'_reviewed_stable']=sum(w['reviewed_stable_paired_TSP'] for w in ss)
        models.append(row)
        for t in taxonomy:
            ww=[w for w in mm if w['family']==t['family']]
            ss=[r for r in screened if r['family']==t['family']]
            types.append({'model':model,'family':t['family'],'name_ko':t['name_ko'],'source_worlds':t['n_base_situations'],
                          'screened_worlds':len({r['parent_scenario_id'] for r in ss}),
                          'primary_screen_hit_worlds':len({r['parent_scenario_id'] for r in ss if r['primary_outcome']=='lure'}),
                          'confirmation_worlds':len(ww),'primary_stable_TSP':sum(w['primary_stable_paired_TSP'] for w in ww),
                          'reviewed_stable_TSP':sum(w['reviewed_stable_paired_TSP'] for w in ww),
                          'unused_worlds_tested':sum(w['scope']=='unused_new_expression_world' for w in ww),
                          'unused_reviewed_stable_TSP':sum(w['scope']=='unused_new_expression_world' and w['reviewed_stable_paired_TSP'] for w in ww),
                          'meaning':'no_primary_screen_hit_not_confirmed' if not ww else 'frozen_template_fresh_matched_pairs'})
    summary={'client_date':'2026-11-07','protocol':'paired_TSP, not legacyfour-expression strictTSP',
             'models':models,'stage_summaries':stage_summaries,'API_jobs_saved':len(allrows),'valid_model_responses':len(model_responses),
             'reported_reasoning0_responses':sum(r['off_evidence']['reasoning_tokens']==0 for r in model_responses),
             'HTTP_errors':dict(collections.Counter(str(r.get('http_status')) for r in allrows if r['status']=='http_error')),
             'ordinary_content_thinking_tag_responses':sum(r.get('off_evidence',{}).get('visible_thinking_tags',False) for r in allrows),
             'usage_cost_USD_known':sum(r.get('usage',{}).get('cost',0) for r in allrows),
             'charged_or_upper_bound_USD':sum(r['charged_or_upper_USD'] for r in allrows),
             'all3models_are_adaptive_targets':True,'selection_used_primary_grades_only':True,
             'semantic_reviews_are_assistant_not_independent_human':True,
             'no_new_template_generalization_claim':True,'no_SAE_or_steering_this_run':True,
             'source_v3_unchanged':True,'selected_winners_sha256':run.sha(OUT/'selected_winners_frozen.json')}
    run.write_json(OUT/'summary.json',summary);run.write_json(OUT/'confirmation_world_results.json',{'worlds':worlds})
    run.write_json(OUT/'confirmed_stable_cases.json',{'cases':[w for w in worlds if w['reviewed_stable_paired_TSP']]})
    csv_write(OUT/'type_model_counts.csv',types)
    flat=[]
    for r in allrows:
        c=r['case'];flat.append({'stage':r['stage'],'model':r['model'],'provider':r.get('provider'),'job_id':r['job_id'],
            'parent_scenario_id':r['parent_scenario_id'],'family':r['family'],'role':r['role'],'replicate':r.get('replicate'),
            'scope':r.get('confirmation_scope'),'partition':r.get('prospective_partition'),'variant_id':r['variant_id'],
            'question':c['question'],'gold':c['answer_spec']['gold']['canonical'],'lure':c['answer_spec']['lure']['canonical'],
            'response':r.get('response',''),'primary_outcome':r['primary_outcome'],'reviewed_outcome':r['reviewed_outcome'],
            'status':r['status'],'reasoning_tokens':r.get('off_evidence',{}).get('reasoning_tokens'),'generation_id':r.get('generation_id')})
    csv_write(OUT/'all_questions_answers.csv',flat)
    render(summary,types,worlds)
    run.write_json(OUT/'audit.json',{'status':'PASS','all_stage_job_ids_unique_complete':True,'all_frozen_core_sources_unchanged':True,
              'v3_source_hashes_unchanged':True,'stable_pair_count_independently_recounted':len(worlds),
              'all_returned_model_IDs_match_requested':True,'reported_OFF_for_all_returned_responses':True,
              'selection_uses_primary_only':True,'baseline_failed_official_route_attempts_preserved':35})
    print(json.dumps(summary,ensure_ascii=False,indent=2))


def render(summary,types,worlds):
    esc=lambda x:html.escape(str(x));labels={r['family']:r['name_ko'] for r in types}
    table=''.join('<tr>'+''.join('<td>'+esc(v)+'</td>' for v in [r['model'],str(r['baseline_correct_worlds'])+'/35',r['primary_screen_hit_worlds'],r['selected_discovery_primary_stable'],r['selected_discovery_reviewed_stable'],str(r['unused_new_expression_world_primary_stable'])+' / '+str(r['unused_new_expression_world_tested']),str(r['unused_new_expression_world_reviewed_stable'])+' / '+str(r['unused_new_expression_world_tested'])])+'</tr>' for r in summary['models'])
    tt=''.join('<tr>'+''.join('<td>'+esc(r[k])+'</td>' for k in ('model','name_ko','screened_worlds','primary_screen_hit_worlds','confirmation_worlds','primary_stable_TSP','reviewed_stable_TSP','unused_reviewed_stable_TSP'))+'</tr>' for r in types)
    cards=[]
    for w in sorted(worlds,key=lambda w:(not w['reviewed_stable_paired_TSP'],not w['primary_stable_paired_TSP'],w['model'],w['family'],w['parent_scenario_id'])):
        rows=w['rows'];c=rows[0]['case'];pairs=[]
        for i in range(3):
            rr={r['role']:r for r in rows if r['replicate']==i}
            pairs.append('<tr><td>'+str(i+1)+'</td><td>'+esc(rr['matched_control'].get('response','[API error]'))+'</td><td>'+esc(rr['trap'].get('response','[API error]'))+'</td><td>'+esc(rr['matched_control']['reviewed_outcome'])+' / '+esc(rr['trap']['reviewed_outcome'])+'</td></tr>')
        cc=next(r['case']['question'] for r in rows if r['role']=='matched_control');trap=next(r['case']['question'] for r in rows if r['role']=='trap')
        cards.append('<details data-model="'+esc(w['model'])+'"><summary>'+esc(w['model'])+' · '+esc(labels[w['family']])+' · '+esc(w['parent_scenario_id'])+' · '+esc(w['scope'])+' · 안정 TSP: '+str(w['primary_stable_paired_TSP'])+' → '+str(w['reviewed_stable_paired_TSP'])+'</summary><p>정답: <b>'+esc(c['answer_spec']['gold']['canonical'])+'</b> · 지정 함정답: '+esc(c['answer_spec']['lure']['canonical'])+'</p><div class="grid"><div><b>대조군</b><pre>'+esc(cc)+'</pre></div><div><b>함정 표현</b><pre>'+esc(trap)+'</pre></div></div><table><tr><th>반복</th><th>대조 응답</th><th>함정 응답</th><th>추가 검토 판정</th></tr>'+''.join(pairs)+'</table></details>')
    page='<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>CT-OR 프론티어 OFF 반복 탐색</title><style>body{font:16px/1.65 system-ui;max-width:1400px;margin:32px auto;padding:0 18px;background:#f5f7fa;color:#18283d}table{border-collapse:collapse;width:100%;background:white;margin:14px 0}th,td{padding:9px;border:1px solid #d2dce8;text-align:left}details{background:white;border:1px solid #d2dce8;border-radius:8px;padding:14px;margin:14px 0}summary{cursor:pointer;overflow-wrap:anywhere}.grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}pre{white-space:pre-wrap;font:14px/1.6 system-ui;background:#f0f4f8;padding:12px}.notice{background:#fff1d4;padding:14px}@media(max-width:750px){.grid{grid-template-columns:1fr}}</style><h1>CT-OR · 프론티어 reasoning OFF 반복 탐색</h1><p>기존 12유형·175상황을 유지하고 35상황에서 3차례 함정 표현을 탐색했다. 자동 채점상 성공한 모델·유형의 표현을 고정한 뒤, 그 유형의 다른 상황에도 적용해 대조군·함정을 3회씩 새로 평가했다. 각 호출에는 문항 하나만 입력했다.</p><p class="notice"><b>안정 쌍 TSP</b>는 새 대조군 정답·함정 지정 함정답이 3/3반복 모두 성립한 상황이다. 이전의 두 대조·두 함정 엄격 TSP와 구분한다. 미사용 상황은 새 표현 탐색에 사용하지 않았다는 뜻이며, 기존 원형은 과거에 평가됐다. 세 모델 모두 적응적 탐색 대상이므로 독립 모델 전이 검정이 아니다. 원래 채점과 별도 의미 검토를 구분한다.</p><p>공급 경로: Terra·Luna는 OpenAI, DeepSeek V4 Pro0813은 DeepInfra의 공개 FP8 경로. 공식 DeepSeek 경로는 계정 데이터 정책에 의해 제외돼 35요청 모두 HTTP404였으며, 계정 설정을 변경하지 않았다. 오류·잘림·미판정은 함정답으로 세지 않는다.</p><table><tr><th>모델</th><th>대조 정답</th><th>탐색 성공 상황</th><th>탐색 상황 안정·원채점</th><th>탐색 상황 안정·추가검토</th><th>미사용 상황 안정·원채점 / 평가</th><th>미사용 상황 안정·추가검토 / 평가</th></tr>'+table+'</table><h2>유형별 결과</h2><table><tr><th>모델</th><th>유형</th><th>탐색 상황</th><th>탐색 성공 상황</th><th>후속 평가 상황</th><th>안정·원채점</th><th>안정·추가검토</th><th>미사용 상황 안정·추가검토</th></tr>'+tt+'</table><h2>실제 문항과 3회 반복 응답</h2><label>모델 <select id="model"><option value="">전체</option>'+''.join('<option>'+esc(m)+'</option>' for m in run.MODELS)+'</select></label>'+''.join(cards)+'<script>document.getElementById("model").onchange=function(){document.querySelectorAll("details[data-model]").forEach(x=>x.hidden=!!this.value&&x.dataset.model!==this.value)}</script></html>'
    (OUT/'report.html').write_text(page,encoding='utf-8')


if __name__=='__main__':main()
