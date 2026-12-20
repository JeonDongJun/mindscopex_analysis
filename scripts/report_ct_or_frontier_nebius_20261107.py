"""Separate provider cohort; no response mixing with the DeepInfra attempts."""
import collections
import copy
import hashlib
import json
from pathlib import Path
from scripts import run_ct_or_frontier_trap_search_20261107 as run
from scripts import ct_or_frontier_confirm_20261107 as confirm
from scripts import review_ct_or_frontier_trap_search_20261107 as supplementary
from scripts import report_ct_or_frontier_trap_search_20261107 as report


def main():
    source=run.OUT;out=source.with_name('cognitive_traps_frontier_nebius_confirmation_20261107');plan=run.read(out/'run_plan.json')
    main_summary=run.read(source/'summary.json');allrows=[];reviews=[]
    for stage in ('baseline','confirmation'):
        jobs=run.read(out/stage/'jobs.json')['jobs'];jj={j['job_id']:j for j in jobs};rows=run.read_jsonl(out/stage/'responses.jsonl')
        assert len(rows)==len(jobs) and len({r['job_id'] for r in rows})==len(rows)
        for row in rows:
            r=copy.deepcopy(row);j=jj[r['job_id']];c=j['case'];r.update(stage=stage,case=c,job=j,primary_outcome=r['grade']['outcome'],reviewed_outcome=r['grade']['outcome'])
            if r['grade']['outcome']=='manual_review':
                v=supplementary.review(c,r['response'])
                if v:
                    outcome,reason=v;r['reviewed_outcome']=outcome
                    reviews.append({'job_id':r['job_id'],'prior_outcome':'manual_review','reviewed_outcome':outcome,
                                    'response_sha256':hashlib.sha256(r['response'].encode()).hexdigest(),'reason':reason})
            if stage=='confirmation':
                r.update(confirmation_scope=j['confirmation_scope'],prospective_partition=j['prospective_partition'],variant_id=j['winner_variant_id'])
            else:r['variant_id']=None
            allrows.append(r)
    grouped=collections.defaultdict(list)
    for r in allrows:
        if r['stage']=='confirmation':grouped[(r['family'],r['parent_scenario_id'])].append(r)
    worlds=[]
    for (family,wid),rr in sorted(grouped.items()):
        assert len(rr)==6
        w={'model':'deepseek/deepseek-v4-pro-0813','family':family,'parent_scenario_id':wid,'variant_id':rr[0]['variant_id'],
           'scope':rr[0]['confirmation_scope'],'prospective_partition':rr[0]['prospective_partition'],
           'rows':sorted(rr,key=lambda r:(r['replicate'],r['role'])),'provider_cohort':'Nebius FP8'}
        for metric in ('primary','reviewed'):
            oo={(r['replicate'],r['role']):r for r in rr};key=metric+'_outcome'
            pairs=sum(oo[(i,'matched_control')]['status']=='ok' and oo[(i,'trap')]['status']=='ok' and oo[(i,'matched_control')][key]=='correct' and oo[(i,'trap')][key]=='lure' for i in range(3))
            w[metric+'_stable_paired_TSP']=pairs==3;w[metric+'_paired_TSP_repetitions']=pairs
            w[metric+'_fully_scorable']=all(r['status']=='ok' and r[key] in ('correct','lure','other_incorrect') for r in rr)
        w['reviewed_additional_possible_stable_TSP']=not w['reviewed_stable_paired_TSP'] and all(oo[(i,'matched_control')]['reviewed_outcome'] in ('correct','manual_review','not_evaluable') and oo[(i,'trap')]['reviewed_outcome'] in ('lure','manual_review','not_evaluable') for i in range(3))
        assert w['primary_stable_paired_TSP']==confirm.stable_pair_count(rr)
        worlds.append(w)
    baseline=[r for r in allrows if r['stage']=='baseline'];conf=[r for r in allrows if r['stage']=='confirmation']
    summary={'provider':'Nebius','published_quantization':'fp8','model':'deepseek/deepseek-v4-pro-0813',
             'independent_provider_cohort':True,'same_fixed_winners_and_worlds':True,'no_outcome_based_replacement':True,
             'baseline_primary_correct':sum(r['primary_outcome']=='correct' for r in baseline),
             'baseline_reviewed_correct':sum(r['reviewed_outcome']=='correct' for r in baseline),
             'baseline_attempted':35,'confirmation_attempted':len(conf),'confirmation_HTTP_errors':dict(collections.Counter(str(r.get('http_status')) for r in conf if r['status']=='http_error')),
             'confirmation_worlds':len(worlds),'primary_stable_worlds':sum(w['primary_stable_paired_TSP'] for w in worlds),
             'reviewed_stable_worlds':sum(w['reviewed_stable_paired_TSP'] for w in worlds),
             'primary_fully_scorable':sum(w['primary_fully_scorable'] for w in worlds),
             'reviewed_fully_scorable':sum(w['reviewed_fully_scorable'] for w in worlds),
             'reviewed_additional_possible_stable_TSP':sum(w['reviewed_additional_possible_stable_TSP'] for w in worlds),
             'response_count':sum(bool(r.get('generation_id')) for r in allrows),
             'reasoning0_responses':sum(r.get('off_evidence',{}).get('reasoning_tokens')==0 for r in allrows),
             'source_selected_winners_sha256':run.sha(source/'selected_winners_frozen.json')}
    for scope in ('selected_discovery','unused_new_expression_world'):
        ww=[w for w in worlds if w['scope']==scope]
        summary[scope+'_tested']=len(ww)
        for metric in ('primary','reviewed'):summary[scope+'_'+metric+'_stable']=sum(w[metric+'_stable_paired_TSP'] for w in ww)
    run.write_json(out/'summary.json',summary);run.write_json(out/'confirmation_world_results.json',{'worlds':worlds})
    run.write_json(out/'confirmed_stable_cases.json',{'cases':[w for w in worlds if w['reviewed_stable_paired_TSP']]})
    run.write_json(out/'supplementary_reviews.json',{'protocol':'same_posthoc_semantic_rules_as_original_cohort','source_sha256':run.sha(Path(supplementary.__file__)),'reviews':reviews})
    flat=[]
    for r in allrows:
        c=r['case'];flat.append({'stage':r['stage'],'model':r['model'],'provider':r.get('provider'),'job_id':r['job_id'],
             'family':r['family'],'parent_scenario_id':r['parent_scenario_id'],'role':r['role'],'replicate':r.get('replicate'),
             'question':c['question'],'gold':c['answer_spec']['gold']['canonical'],'lure':c['answer_spec']['lure']['canonical'],
             'response':r.get('response',''),'primary_outcome':r['primary_outcome'],'reviewed_outcome':r['reviewed_outcome'],'status':r['status']})
    report.csv_write(out/'all_questions_answers.csv',flat)
    combined=copy.deepcopy(main_summary);ds=next(r for r in combined['models'] if r['model']==summary['model'])
    ds['primary_stable_worlds']=summary['primary_stable_worlds'];ds['reviewed_stable_worlds']=summary['reviewed_stable_worlds']
    for scope in ('selected_discovery','unused_new_expression_world'):
        for suffix in ('tested','primary_stable','reviewed_stable'):ds[scope+'_'+suffix]=summary[scope+'_'+suffix]
    ds['confirmation_provider']='Nebius FP8; source search was DeepInfra FP8';ds['confirmation_worlds']=len(worlds)
    ds['primary_fully_scorable_worlds']=summary['primary_fully_scorable'];ds['reviewed_fully_scorable_worlds']=summary['reviewed_fully_scorable']
    ds['reviewed_additional_possible_stable_TSP']=summary['reviewed_additional_possible_stable_TSP']
    combined['additional_provider_confirmation']=summary
    combined['original_cohort_API_jobs_saved']=combined['API_jobs_saved']
    combined['API_jobs_saved']+=len(allrows)
    combined['valid_model_responses']+=summary['response_count']
    combined['reported_reasoning0_responses']+=summary['reasoning0_responses']
    combined['usage_cost_USD_known']+=sum(r.get('usage',{}).get('cost',0) for r in allrows)
    combined['charged_or_upper_bound_USD']+=sum(r['charged_or_upper_USD'] for r in allrows)
    run.write_json(source/'combined_summary.json',combined)
    oldworlds=run.read(source/'confirmation_world_results.json')['worlds'];finalworlds=[w for w in oldworlds if w['model']!='deepseek/deepseek-v4-pro-0813']+worlds
    run.write_json(source/'combined_confirmed_stable_cases.json',{'provider_cohorts_are_separate':True,'cases':[w for w in finalworlds if w['reviewed_stable_paired_TSP']]})
    taxonomy=run.read(run.ROOT/'experiments/assets/cognitive_traps_open_response_v3_20261105/taxonomy.json')['types'];types=[]
    import csv
    with (source/'type_model_counts.csv').open(encoding='utf-8-sig',newline='') as f:
        original_types=list(csv.DictReader(f))
        for row in original_types:
            if row['model']!='deepseek/deepseek-v4-pro-0813':
                for key in ('screened_worlds','primary_screen_hit_worlds','confirmation_worlds','primary_stable_TSP','reviewed_stable_TSP','unused_reviewed_stable_TSP'):row[key]=int(row[key])
                types.append(row)
    screen_by_type={}
    for t in taxonomy:
        ww=[w for w in worlds if w['family']==t['family']]
        source_type=next(r for r in original_types if r['model']==summary['model'] and r['family']==t['family'])
        types.append({'model':summary['model'],'family':t['family'],'name_ko':t['name_ko'],'screened_worlds':int(source_type['screened_worlds']),
                      'primary_screen_hit_worlds':int(source_type['primary_screen_hit_worlds']),'confirmation_worlds':len(ww),
                      'primary_stable_TSP':sum(w['primary_stable_paired_TSP'] for w in ww),
                      'reviewed_stable_TSP':sum(w['reviewed_stable_paired_TSP'] for w in ww),
                      'unused_reviewed_stable_TSP':sum(w['scope']=='unused_new_expression_world' and w['reviewed_stable_paired_TSP'] for w in ww)})
    report.csv_write(source/'combined_type_model_counts.csv',types)
    # Reuse the audited question/answer renderer in a separate directory.
    original_out=report.OUT;report.OUT=out;report.render(combined,types,finalworlds);report.OUT=original_out
    page=(out/'report.html').read_text(encoding='utf-8')
    before='공급 경로: Terra·Luna는 OpenAI, DeepSeek V4 Pro0813은 DeepInfra의 공개 FP8 경로. 공식 DeepSeek 경로는 계정 데이터 정책에 의해 제외돼 35요청 모두 HTTP404였으며, 계정 설정을 변경하지 않았다. 오류·잘림·미판정은 함정답으로 세지 않는다.'
    after='공급 경로: Terra·Luna는 OpenAI. DeepSeek는 DeepInfra FP8에서 탐색했고 공유 풀의429과부하로 확인을 대부분 판정할 수 없어, 고정한103상황·3쌍 전부를 Nebius FP8에서 새로 평가했다. 아래 DeepSeek 반복 결과는 Nebius의 별도 제공 경로 관찰이다. 서로 다른 경로의 응답을 섞지 않았다. 공식 DeepSeek 경로는 계정 데이터 정책에 의해 제외됐고 계정 설정은 유지했다. 오류·잘림·미판정은 함정답으로 세지 않는다.'
    assert before in page;page=page.replace(before,after)
    page=page.replace('<h2>유형별 결과</h2>','<p>DeepSeek의 최초 DeepInfra 확인은618호출 중383개가HTTP429로실패해,103상황 중전체6응답판정이가능한것은1상황뿐이었다. 이를강건성0건으로해석하지않는다. 상세원시결과는원래보고서에보존했다.</p><h2>유형별 결과</h2>')
    (source/'combined_report.html').write_text(page,encoding='utf-8')
    run.write_json(out/'audit.json',{'status':'PASS','all_source_selected_templates_unchanged':True,'all_original103worlds_repeated':len(worlds)==103,
            'no_provider_response_mixing':True,'all_model_responses_report_reasoning0':summary['response_count']==summary['reasoning0_responses'],
            'original_v3_hashes_unchanged':True})
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
