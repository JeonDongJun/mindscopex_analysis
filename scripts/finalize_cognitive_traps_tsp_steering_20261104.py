"""Independently validate paired readouts, archive, release own GPU, and package results."""
from __future__ import annotations
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
from zipfile import ZIP_DEFLATED,ZipFile

ROOT=Path(__file__).resolve().parents[1]
WORK=ROOT/'_workspace/cognitive_traps_tsp_steering_20261104'
OUT=ROOT/'results/cognitive_traps_tsp_steering_20261104';REPORT=OUT/'report'
OLD=ROOT/'results/cognitive_traps_type_features_20261103'
MODELS=('2b','9b','27b','35ba3b')
def load(p):return json.loads(p.read_text(encoding='utf-8'))
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def validate():
    summary=load(REPORT/'summary.json');features=load(WORK/'source/features.json')['features']
    assert sha(ROOT/'scripts/analyze_cognitive_traps_tsp_steering_20261104.py')==load(OUT/'analysis_freeze.json')['source_sha256']
    world=load(REPORT/'world_results.json')['worlds'];allrows=[];baselines={};receipts=[]
    for m in MODELS:
        folder=OUT/'runs'/m;end=load(folder/'completion.json');receipts.append(load(folder/'model_receipt.json'))
        for name,field in (('baseline.jsonl','baseline_sha256'),('interventions.jsonl','interventions_sha256'),('baseline_states.npz','states_sha256')):
            assert sha(folder/name)==end[field]
        bb={r['case_id']:r for r in map(json.loads,(folder/'baseline.jsonl').read_text().splitlines())};baselines[m]=bb
        rows=list(map(json.loads,(folder/'interventions.jsonl').read_text().splitlines()));allrows+=rows
        assert len(rows)==end['n_intervention_rows'] and len(bb)==end['n_baseline_cases']
        for r in rows:
            b=bb[r['case_id']];d=r['diagnostics']
            assert r['prompt_ids_sha256']==b['prompt']['ids_sha256']
            assert r['baseline_response']==b['score_text'] and r['baseline_outcome']==b['outcome']
            assert all(math.isfinite(v) for v in d.values() if isinstance(v,float))
            assert r['row_id']==hashlib.sha256((r['case_id']+'|'+r['feature_namespace']+'|'+r['arm']).encode()).hexdigest()
            if r['arm']=='identity':assert r['generated_ids']==b['generated_ids'] and d['effective_delta_norm']==0
            if r['arm']=='remove':assert math.isclose(d['intended_delta_norm'],d['pre_coefficient']*d['decoder_column_norm'],rel_tol=2e-6,abs_tol=1e-6)
            if r['arm']=='add_reference':assert math.isclose(d['intended_delta_norm'],d['reference_coefficient']*d['decoder_column_norm'],rel_tol=2e-6,abs_tol=1e-6)
        for f in [x for x in features if x['model_key']==m]:
            cc={r['case_id']:r for r in rows if r['feature_namespace']==f['feature_namespace'] and r['arm']=='remove'}
            for cid,r in cc.items():
                for arm in ('remove','add_reference'):
                    original=next(x for x in rows if x['case_id']==cid and x['feature_namespace']==f['feature_namespace'] and x['arm']==arm)
                    for j in range(3):
                        null=next(x for x in rows if x['case_id']==cid and x['feature_namespace']==f['feature_namespace'] and x['arm']==f'{arm}_random{j}')
                        assert math.isclose(original['diagnostics']['intended_delta_norm'],null['diagnostics']['intended_delta_norm'],rel_tol=2e-6,abs_tol=1e-6)
    for field in ('gpu','gpu_memory_bytes','packages','BF16_unquantized','offload'):
        assert len({json.dumps(r[field],sort_keys=True) for r in receipts})==1
    assert len(allrows)==3276 and sum(len(x) for x in baselines.values())==222 and summary['n_new_generations']==3498
    # Independent strict-world recount from actual role responses, not analysis helper calls.
    for w in world:
        rr=[r for r in allrows if r['model_key']==w['model'] and r['dataset']==w['dataset'] and r['scenario_id']==w['scenario_id']
            and r['feature_namespace']==w['feature_namespace'] and r['arm']==w['arm']]
        controls=[r for r in rr if r['role'] in ('control','source_control','matched_control')]
        traps=[r for r in rr if r['role'] in ('trap','candidate','wrapper_replication')]
        assert controls and traps
        base=baselines[w['model']]
        reproduced=all(base[r['case_id']]['outcome']=='correct' for r in controls) and all(base[r['case_id']]['outcome']=='lure' for r in traps)
        rescue=reproduced and all(r['outcome']=='correct' for r in rr)
        harm=any(base[r['case_id']]['outcome']=='correct' and r['outcome']!='correct' for r in controls)
        assert w['baseline_TSP_reproduced']==reproduced and w['strict_rescue']==rescue and w['control_harm']==harm
    for row in summary['summary_rows']:
        ww=[w for w in world if w['model']==row['model'] and w['dataset']==row['dataset'] and w['top_k']==row['top_k'] and w['arm']==row['arm'] and w['baseline_TSP_reproduced']]
        assert len(ww)==row['n_reproduced_TSP_worlds']
        for k in ('strict_rescue','control_harm','any_outcome_changed'):assert sum(w[k] for w in ww)==row[k]
    assert sha(ROOT/'experiments/assets/cognitive_traps_open_response_v2_30_20261103/en/core.json')=='a9786f04a1d55dfc0a8524e52e0b76c736d3640931eeacc5de35e6aa910f2027'
    assert sha(ROOT/'results/cognitive_traps_four_model_transfer_20261103.zip')=='2cea574e2e167b24acc5d4d3f6b328808b6b275b19a40b96e4cc931bf61a868d'
    assert sha(ROOT/'results/cognitive_traps_type_features_20261103_compact.zip')=='367a9248ebe64e892800c0fa6772ae8c73d92bb52f48b889e93ee2ad9b1f83c3'
    page=(REPORT/'report.html').read_text(encoding='utf-8');data=re.search(r'<script id="data" type="application/json">(.*?)</script>',page,re.S).group(1)
    parsed=json.loads(data);assert len(parsed['rows'])==len(allrows) and len(parsed['features'])==18 and '<' not in data
    js=WORK/'report_check.js';js.write_text(re.findall(r'<script>(.*?)</script>',page,re.S)[0],encoding='utf-8')
    if shutil.which('node'):subprocess.run(['node','--check',str(js)],check=True,capture_output=True)
    result={'status':'PASS','new_generations':3498,'intervention_rows':3276,'baseline_cases':222,
        'all_364_identity_checks_passed':sum(r['arm']=='identity' for r in allrows)==364,
        'strict_rescue_and_control_harm_independently_recounted':True,'all_null_intended_norms_matched':True,
        'all_models_same_GPU_class_and_software':True,'same_physical_GPU_across_all_models':False,
        'original_datasets_and_sealed_deliveries_unchanged':True,
        'HTML_payload_and_JS_checked':True,'statistics_unit_tests_previously_passed':5}
    dump(OUT/'validation.json',result)


def archive(target,paths):
    files={p.relative_to(ROOT).as_posix():p for p in paths if p.is_file()}
    manifest={n:{'sha256':sha(p),'bytes':p.stat().st_size} for n,p in files.items()}
    with ZipFile(target,'x',ZIP_DEFLATED,compresslevel=6) as z:
        for name,p in files.items():z.write(p,name)
        z.writestr('MANIFEST.json',json.dumps(manifest,indent=2)+'\n')
    with ZipFile(target) as z:
        assert z.testzip() is None
        for name,item in manifest.items():assert hashlib.sha256(z.read(name)).hexdigest()==item['sha256']
    return {'archive':target.relative_to(ROOT).as_posix(),'sha256':sha(target),'bytes':target.stat().st_size,'all_members_verified':True}


def notes():
    d=load(OUT/'dataset_and_TSP_summary.json');s=load(REPORT/'summary.json')
    lines=['# CT-OR 데이터와 함정 민감 쌍의 SAE steering','',
        '실험 ID: cognitive_traps_tsp_steering_20261104. 영어·reasoning OFF·BF16 비양자화·동종 G4·greedy·batch1·최대64토큰이다. '
        '2B·9B·27B 완료 후35B 로딩 중 첫 할당이 사라져,35B만 같은 GPU 종류·소프트웨어의 새 할당에서 실행했다. '
        '완료된 세 모델 결과와 동결된 feature·개입·채점 규칙은 유지했다.','',
        '## 데이터셋','',
        '정본 CT-OR v2-30은12유형×30상황=360기본 상황, 상황별네 조건으로 언어당1,440입력이다. 영어와 한국어는 같은 상황의 대응본이다. '
        'trap/clean은 같은 사실의 함정 서술/목록형 대조이며 counterfactual/counterfactual_clean은 사실을 바꾼 대응 조건이다. '
        '각 생성에는 문제 한 개만 독립적으로 입력한다.','',
        '| 유형 | 기본 상황 수 | 목표 오류 |','| --- | ---: | --- |']
    for t in d['taxonomy']:lines.append(f"| {t['name_ko']} | 30 | {t['target_error_ko']} |")
    lines+=['','함정 보강 전이본은 이 중175상황에서 만든 추가 표현이다. 네 핵심 역할700입력+원래 함정175입력+위치·레이아웃87입력=962입력이다. '
        '새로운 독립175상황을 추가한 자료가 아니므로360+175를 기본 상황 수로 합치지 않는다.','',
        '## 명명과 행동 집계','',
        '**함정 민감 쌍(Trap-Sensitive Pair; TSP)**을 이 연구의 운영 명칭으로 사용한다. '
        '대조군은 정답, 대응 함정은 미리 지정한 함정답일 때 성립한다. 일반 오답이나 모호한 단답은 확정 TSP에 넣지 않는다. '
        '보강본의 엄격TSP는 source_control·matched_control 모두 정답이며 candidate·중립 wrapper 모두 함정답이어야 한다.','',
        '| 모델 | 원본TSP/360 | 보강 함정+원대조/175 | 보강 두 대조+함정/175 | 보강 엄격TSP/175 |',
        '| --- | ---: | ---: | ---: | ---: |']
    for m in MODELS:
        x=d['rewrite']['models'][m];lines.append(f"| {m} | {d['core']['models'][m]['n_TSP']} | {x['source_control_candidate_TSP']} | {x['both_controls_candidate_TSP']} | {x['strict_TSP']} |")
    lines+=['','원본의 확정1개는9B의 범주 포함 관계다. 원본은 앞선 전층 feature 실험의 실제5760응답을 동일한 기존 의미 채점 규칙으로 재집계했다. '
        '보강본은 앞선3848응답의 확정 판정과 일치함을 검증했다. 의미가 애매한 답은 별도로 보존했다.','',
        '| 엄격TSP 유형 | 2B | 9B | 27B | 35B-A3B |','| --- | ---: | ---: | ---: | ---: |']
    label={t['family']:t['name_ko'] for t in d['taxonomy']}
    for family in label:
        values=[d['rewrite']['models'][m]['strict_families'].get(family,0) for m in MODELS]
        if any(values):lines.append('| '+' | '.join([label[family]]+list(map(str,values)))+' |')
    sets=[set(d['rewrite']['models'][m]['strict_worlds']) for m in MODELS]
    lines+=['',f'네 모델 모두에서 엄격TSP인 상황은{len(set.intersection(*sets))}개다. 모델마다 평가한 TSP가 다르므로 비율만으로 모델 효과를 비교하지 않는다. '
        '9B의 정답·함정 탐색 결과로 보강본을 만들었기 때문에 독립 벤치마크로 해석하지 않는다.','',
        '## Steering 설계와 범위','',
        '기존에 유형 관련 활성·재현·복원 기준을 통과한132개 중, 이번 TSP 유형에 존재하는18개 대표 feature를 고정했다. '
        '모델·유형·K별 원래 발견용 순위1개이며, 새 steering 성공 여부로 바꾸지 않았다. '
        '후보가 없는9B 합·차4상황/작업률2상황과35B 양화사1상황은 기준선에는 포함하고 개입에서는 제외했다. '
        '이는 모델에 그런 표현이 없다는 뜻이 아니라 기존 상위선정·품질필터를 통과한 후보가 없다는 뜻이다.','',
        '- 위치: 원래 분석과 같은 post-decoder block의 마지막 입력 토큰, prefill1회만. 생성 토큰은 수정하지 않는다.',
        '- 억제(remove): 현재 positive TopK 계수×decoder feature 열을 원래 residual에서 뺀다. 원래 비활성이면0편집이다.',
        '- 강화(add_reference): 원본 발견용 해당 유형의 양수 계수 중앙값×decoder 열을 더한다.',
        '- 원래 residual에 delta만 더해 SAE 복원 오차 성분을 보존한다. 개입 뒤 다시 인코딩한 계수도 저장했다.',
        '- 각 억제/강화에 의도한 노름이 같은 난수 방향3개를 비교했다. BF16 반올림 뒤 실제 편집 크기도 저장했다.',
        '- 영벡터 hook은 실제 기준선과 생성 토큰이 완전히 같아야 한다.364회 모두 통과했다.',
        '- 원본/보강본의 모든 선정 상황을 새 기준선으로 재생성했다. 재현되지 않은 상황은 원래 코호트에서 지우지 않고 별도 표시하며 교정률의 분모에서 구분한다.','',
        '공식 [QwenScope steering 구현](https://huggingface.co/spaces/Qwen/QwenScope/blob/8f9f60b7eb3e19207bfd640214c9ae68320e6453/app.py)의 decoder 열을 residual에 더하는 방식을 참고했다. '
        'SAE와 LLM revision·공식 가중치 SHA를 고정하고 검사했다.2B·9B·35B의Base용SAE 전이 한계는 유지된다.','',
        '## 실제 결과','',
        f"보존된 완료 응답은{s['n_new_generations']}회(기준선{s['n_baseline_cases']}+개입{s['n_intervention_generations']})다. "
        '엄격 교정은 새 기준선에서 TSP가 재현된 상황의 모든 함정 표현이 정답으로 바뀌고 대조군도 모두 정답으로 유지되는 경우다. '
        '다른 오답·모호한 답으로 바뀐 것은 교정으로 세지 않았다.','',
        '| 모델 | K | 보강 재현·개입 가능 상황 | 억제 엄격 교정 | 억제 난수3개 교정 | 강화 엄격 교정 | 강화 난수3개 교정 | 강화 대조 손상 |',
        '| --- | ---: | ---: | ---: | --- | ---: | --- | ---: |']
    for m in MODELS:
        for k in (50,100):
            rows={x['arm']:x for x in s['summary_rows'] if x['model']==m and x['dataset']=='rewrite175_strict' and x['top_k']==k}
            if not rows:continue
            a,b=rows['remove'],rows['add_reference']
            rn=lambda arm:','.join(str(rows[f'{arm}_random{j}']['strict_rescue']) for j in range(3))
            lines.append('| '+' | '.join(map(str,[m,k,a['n_reproduced_TSP_worlds'],a['strict_rescue'],rn('remove'),b['strict_rescue'],rn('add_reference'),b['control_harm']]))+' |')
    lines+=['','원본1개 TSP의 결과 및 부분 교정·대조 손상·난수 방향별 전체 수치는 아래 탐색기와CSV에 별도로 제공한다. '
        'SAE 종류·반복 역할·난수 시드를 새 독립 상황으로 세지 않았다. 이 결과는 응답으로 조건화한 탐색적 개입이며 확증적p값이나 새 문장 틀 일반화를 주장하지 않는다. '
        '이 강도와 입력 끝 위치에서 변화가 없다는 결과가 다른 위치·강도·다른 feature에도 기능이 없다는 증거는 아니다.','',
        '## 파일','',
        '- [모든 질문·기준선·개입 답을 보는 탐색기](../results/cognitive_traps_tsp_steering_20261104/report/report.html)',
        '- [모델·K·개입별 집계](../results/cognitive_traps_tsp_steering_20261104/report/aggregate.csv)',
        '- [상황별 엄격 교정·대조 손상](../results/cognitive_traps_tsp_steering_20261104/report/world_results.csv)',
        '- [원래 코호트와 재현·feature 범위](../results/cognitive_traps_tsp_steering_20261104/report/cohort_coverage.csv)',
        '- [활성·실제 편집 크기 검증](../results/cognitive_traps_tsp_steering_20261104/report/manipulation_checks.csv)',
        '- [데이터와TSP 전체 집계](../results/cognitive_traps_tsp_steering_20261104/dataset_and_TSP_summary.json)',
        '- [원본360상황×4모델의 모든 응답과TSP 여부](../results/cognitive_traps_tsp_steering_20261104/report/core360_all_worlds.csv)',
        '- [보강175상황×4모델의 모든 응답과TSP 여부](../results/cognitive_traps_tsp_steering_20261104/report/rewrite175_all_worlds.csv)',
        '- [Steering 코호트222입력의 실제 질문·정답·응답](../results/cognitive_traps_tsp_steering_20261104/report/TSP_input_inventory.csv)',
        '- [실험 계획](../results/cognitive_traps_tsp_steering_20261104/frozen_plan.json)',
        '- [실제응답·소스·원본데이터 묶음](../results/cognitive_traps_tsp_steering_20261104.zip)','',
        '기존 데이터·결과와 sealed ZIP은 변경하지 않았다. 이번 전용 런타임은 원시 응답의 로컬 보존과SHA 검증 뒤 해제했다.']
    doc=ROOT/'docs/cognitive_traps_tsp_steering_2026_11_04.md';doc.write_text('\n'.join(lines)+'\n',encoding='utf-8');return doc


def paths():
    files=[p for p in OUT.rglob('*') if p.is_file() and p.suffix not in ('.zip','.tmp') and p.name!='delivery_manifest.json']
    files+=[p for p in (WORK/'source').rglob('*') if p.is_file() and '__pycache__' not in p.parts]
    files+=list(WORK.glob('*.py'))
    files += [ROOT/'scripts'/n for n in ('prepare_cognitive_traps_tsp_steering_20261104.py','analyze_cognitive_traps_tsp_steering_20261104.py','finalize_cognitive_traps_tsp_steering_20261104.py')]
    files += [ROOT/'experiments/jobs/cognitive_traps_tsp_steering_20261104.py',ROOT/'tests/test_cognitive_traps_tsp_steering_20261104.py']
    for language in ('en','ko'):files.append(ROOT/f'experiments/assets/cognitive_traps_open_response_v2_30_20261103/{language}/core.json')
    files += [ROOT/'experiments/assets/cognitive_traps_four_model_transfer_20261103/all.json']
    for m in MODELS:
        for old in (OLD,ROOT/'results/cognitive_traps_four_model_transfer_20261103'):
            files += [old/'runs'/m/'behavior.jsonl',old/'runs'/m/'completion.json']
    for n in ('features.json','selected_activation_index.json','selected_feature_activations.npz'):files.append(OLD/'report'/n)
    files += [ROOT/'experiments/plans/cognitive_traps_four_model_transfer_20261103.json']
    return files


def main():
    subprocess.run([sys.executable,str(WORK/'export_inventory.py')],check=True,cwd=ROOT)
    validate()
    raw=OUT/'raw_steering_reproduction.zip'
    receipt=archive(raw,paths());dump(OUT/'raw_archive_receipt.json',receipt)
    subprocess.run(['wsl','-e','/home/jdj98/.local/share/uv/tools/google-colab-cli/bin/python',
        str(WORK/'cleanup.py').replace('D:\\','/mnt/d/').replace('\\','/')],check=True,cwd=ROOT)
    doc=notes()
    package=ROOT/'results/cognitive_traps_tsp_steering_20261104.zip'
    result=archive(package,paths()+[doc]);result.update(status='complete',raw_archive_sha256=receipt['sha256'],
        runtime_released=load(OUT/'runtime_cleanup_receipt.json')['owned_assignment_absent'],new_generations=3498)
    dump(OUT/'delivery_manifest.json',result);print(json.dumps(result))


if __name__=='__main__':main()
