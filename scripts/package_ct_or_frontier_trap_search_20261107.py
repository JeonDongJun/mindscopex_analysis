"""Seal the completed experiment with exact sources, raw API logs and hashes."""
import hashlib
import json
from pathlib import Path
import zipfile
from scripts import run_ct_or_frontier_trap_search_20261107 as run


def main():
    out=run.OUT;root=run.ROOT;s=run.read(out/'combined_summary.json');types=[]
    import csv
    with (out/'combined_type_model_counts.csv').open(encoding='utf-8-sig',newline='') as f:types=list(csv.DictReader(f))
    lines=['# CT-OR 프론티어 OFF: 함정 표현 반복 탐색','',
        '2026-11-07. 기존 CT-OR v3의12유형·175상황을 보존했다. 35상황에서 함정 표현을3차례 탐색하고, 자동 채점에서 성공한 모델·유형의 표현을 고정한 뒤 같은 유형의 다른 상황에도 적용했다. 모든 호출은 한 문항의 독립 대화이며 reasoning OFF다.','',
        '기본 지표는 새 대조군 정답·함정 지정 함정답이3/3반복에서 모두 성립하는 안정 쌍 TSP다. 과거 두 대조·두 함정의4표현 엄격 TSP와 직접 비교하지 않는다. 반복을 독립 상황 수로 늘려 세지 않는다.','',
        '| 모델 | 기준 대조 정답 | 탐색 성공 상황·자동채점 | 탐색 상황 안정·자동채점 | 탐색 상황 안정·추가검토 | 미사용 상황 안정·자동채점/평가 | 미사용 상황 안정·추가검토/평가 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for m in s['models']:
        lines.append(f'| {m["model"]} | {m["baseline_correct_worlds"]}/35 | {m["primary_screen_hit_worlds"]} | {m["selected_discovery_primary_stable"]} | {m["selected_discovery_reviewed_stable"]} | {m["unused_new_expression_world_primary_stable"]}/{m["unused_new_expression_world_tested"]} | {m["unused_new_expression_world_reviewed_stable"]}/{m["unused_new_expression_world_tested"]} |')
    lines+=['','## 방법','',
        '1차는3개 문장 배치×참인 유인정보 유무의6변형이다. 2차는발견용 결과에서 유형별 상위2개를 골라 참인 요약의 위치·반복을 바꿨다. 3차는 같은 질문 대상을 유지하면서 영어의 초점·한정 조건을 뒤에 배치했다. 3차의문자열 재작성은 질문 원문을그대로유지한1·2차와다르며 사전실행주석과질문대응표에명시했다. 정답·지정함정답·원래 사실·oracle은 유지했다.','',
        '후속확인은모델·유형별한표현만고정했다. 탐색에사용한상황과새표현을시험하지않은상황을분리하고각상황의대조군·함정을3회씩새로호출했다. 추가된참인요약은대조군에도같은횟수로포함했다. 확인결과를보고다시표현을고치거나실패한반복을교체하지않았다.','',
        '순서·서식네표현을모든탐색후보에서반복평가하지않았다. 최종대조군은목록형·질문뒤,함정은선정된문단형·질문앞이므로순수한괄호효과라고해석하지않는다. 원인분리를위한위치교차·중립반복·반사실은추후진단이다.','',
        '## 유형별 확인 결과','',
        '| 모델 | 유형 | 탐색한상황 | 자동채점탐색성공 | 후속평가상황 | 안정·자동채점 | 안정·추가검토 | 미사용상황안정·추가검토 |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for t in types:
        lines.append('| '+' | '.join(str(t[k]) for k in ('model','name_ko','screened_worlds','primary_screen_hit_worlds','confirmation_worlds','primary_stable_TSP','reviewed_stable_TSP','unused_reviewed_stable_TSP'))+' |')
    lines+=['','## 채점과 실행 한계','',
        '후보선정은동결된자동채점결과로만수행했다. 기준대조군의표현미판정은함정출력전에별도검토해탐색대상여부를정했고,원채점은보존했다. 발견및후속응답의명시적표현추가검토는사후분석이다. 원채점과추가검토후집계를병기하며독립사람검증이나사전등록된확증분석으로보지않는다. 단독False·Supported같은모호한답은유보했다.잘린답·API오류·추론태그는함정답으로세지않았다.','',
        'Terra·Luna는OpenAI표준경로로고정했다. DeepSeek공식경로는계정의paid-model-training데이터정책에의해제외돼기준대조35요청모두HTTP404였다. 계정설정은변경하지않았고동일한deepseek/deepseek-v4-pro-0813의DeepInfra FP8경로에서새대조군과탐색을수행했다. DeepInfra공유풀이과부하되어후속618호출중383개가429로실패했고103상황중6응답모두판정가능한것은1상황뿐이었다. 이를안정TSP0건이라는강건성결과로해석하지않는다. 후보를바꾸지않고고정된103상황·3쌍전부를Nebius FP8에서새로확인했다. 아래DeepSeek후속결과는Nebius별도제공경로의결과다. 서로다른경로의반복응답을섞지않았다. 이전연결테스트Relace FP4결과도본문평가에재사용하지않았다. 이결과는원본비양자화weight검증이아니며제공경로별관찰이다.','',
        f'총저장요청은{s["API_jobs_saved"]}개,실제모델응답은{s["valid_model_responses"]}개다. 응답을받은모든요청의API보고reasoning토큰은0이었다. API원시응답을채점전에보존했고generation ID·provider·usage·UTC를기록했다. 오류집계는{s["HTTP_errors"]}이며실패요청은성공응답으로포장하지않았다.','',
        '모든3모델은적응적탐색대상이다. 독립적인미사용모델전이검정이아니다. 미사용상황은새표현탐색에사용하지않았다는뜻이며175상황의기존원형은과거에평가했다. 소재가바뀐상황에같은표현을적용한결과이고새문장틀일반화가아니다. 연속백분율은원래상황이2개라유형내독립후속표본을확보할수없었다. SAE·steering은이번실행범위에포함하지않았다.','',
        '## 산출물','',
        '- [실제 대조·함정 문항과3회응답](../results/cognitive_traps_frontier_trap_search_20261107/combined_report.html)',
        '- [전체 질문·응답CSV](../results/cognitive_traps_frontier_trap_search_20261107/all_questions_answers.csv)',
        '- [안정TSP 사례JSON](../results/cognitive_traps_frontier_trap_search_20261107/combined_confirmed_stable_cases.json)',
        '- [선정 고정기록](../results/cognitive_traps_frontier_trap_search_20261107/selected_winners_frozen.json)',
        '- [원시 API·실행 코드·결과 묶음](../results/cognitive_traps_frontier_trap_search_20261107.zip)',
    ]
    note=root/'docs/cognitive_traps_frontier_trap_search_2026_11_07.md';note.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    package=root/'results/cognitive_traps_frontier_trap_search_20261107.zip';assert not package.exists()
    members={}
    for p in out.rglob('*'):
        if p.is_file() and p.suffix!='.tmp':members['results/'+p.relative_to(out).as_posix()]=p
    alternate=out.with_name('cognitive_traps_frontier_nebius_confirmation_20261107')
    for p in alternate.rglob('*'):
        if p.is_file() and p.suffix!='.tmp':members['independent_Nebius_cohort/'+p.relative_to(alternate).as_posix()]=p
    names=['run_ct_or_frontier_trap_search_20261107.py','ct_or_frontier_search_stages_20261107.py','ct_or_frontier_search_stages_v2_20261107.py',
           'ct_or_frontier_round3_20261107.py','ct_or_frontier_variant_factory_20261107.py','ct_or_frontier_confirm_20261107.py',
           'review_ct_or_frontier_trap_search_20261107.py','report_ct_or_frontier_trap_search_20261107.py',Path(__file__).name,
           'prepare_cognitive_traps_frontier_structure_20261107.py','run_ct_or_frontier_nebius_confirmation_20261107.py','report_ct_or_frontier_nebius_20261107.py']
    for name in names:members['source/scripts/'+name]=root/'scripts'/name
    for name,h in run.read(out/'run_plan.json')['sources'].items():members['source/'+name]=root/name
    members['source/tests/test_ct_or_frontier_trap_search_20261107.py']=root/'tests/test_ct_or_frontier_trap_search_20261107.py'
    for p in run.DATA.iterdir():
        if p.is_file():members['prepared_inputs/'+p.name]=p
    for p in (root/'_workspace/cognitive_traps_frontier_run_20261107').glob('*.json'):members['model_metadata/'+p.name]=p
    members['notes.md']=note
    manifest={n:{'sha256':run.sha(p),'bytes':p.stat().st_size} for n,p in members.items()}
    with zipfile.ZipFile(package,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for n,p in members.items():z.write(p,n)
        z.writestr('MANIFEST.json',json.dumps(manifest,indent=2))
    with zipfile.ZipFile(package) as z:
        for n,r in manifest.items():assert hashlib.sha256(z.read(n)).hexdigest()==r['sha256']
    run.write_json(out/'delivery_manifest.json',{'status':'complete','zip':str(package),'sha256':run.sha(package),
                    'bytes':package.stat().st_size,'verified_members':len(manifest),'summary_sha256':run.sha(out/'combined_summary.json')})
    pointer=run.read(root/'experiments/ct_or_frontier_current.json')
    pointer.update(dataset_screening_status='completed_3rounds_and_fresh_confirmation',
                   results_summary_path=(out/'combined_summary.json').relative_to(root).as_posix(),results_summary_sha256=run.sha(out/'combined_summary.json'),
                   actual_run_plan_path=(out/'run_plan.json').relative_to(root).as_posix(),actual_run_plan_sha256=run.sha(out/'run_plan.json'),
                   DeepSeek_provider='Discovery:DeepInfra FP8; independentconfirmation:Nebius FP8; official route excluded by account data policy')
    run.write_json(root/'experiments/ct_or_frontier_current.json',pointer)
    print(json.dumps(run.read(out/'delivery_manifest.json'),ensure_ascii=False))


if __name__=='__main__':main()
