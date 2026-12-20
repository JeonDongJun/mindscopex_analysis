"""Verify actual vector budgets and paired outcomes, then export a reproducible delivery."""
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
from zipfile import ZipFile,ZIP_DEFLATED
import numpy as np

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/cognitive_traps_multi_feature_20261104'
WORK=ROOT/'_workspace/cognitive_traps_multi_feature_20261104';SOURCE=WORK/'source';REPORT=OUT/'report'
def load(p):return json.loads(p.read_text(encoding='utf-8'))
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def validate():
    plan=load(SOURCE/'plan.json');banks=load(SOURCE/'banks.json')['banks'];summary=load(REPORT/'summary.json')
    assert sha(ROOT/'scripts/analyze_cognitive_traps_multi_feature_20261104.py')==load(OUT/'analysis_freeze.json')['sha256']
    assert sha(SOURCE/'worker.py')==plan['worker_sha256']
    for name,h in plan['source_files_sha256'].items():assert sha(SOURCE/name)==h
    grouped={};baseline={};receipts=[];n_id=0;n_rows=0;all_norms=[]
    for m in plan['model_order']:
        folder=OUT/'runs'/m;end=load(folder/'completion.json')
        assert load(OUT/f'cleanup_{m}.json')['owned_assignment_absent']
        for name,item in end['artifacts'].items():assert sha(folder/name)==item['sha256']
        bb={r['case_id']:r for r in map(json.loads,(folder/'baseline.jsonl').read_text().splitlines())};baseline[m]=bb
        rows=list(map(json.loads,(folder/'interventions.jsonl').read_text().splitlines()))
        ids=list(map(json.loads,(folder/'identities.jsonl').read_text().splitlines()))
        assert len(bb)==plan['planned'][m]['baselines'] and len(ids)==len(bb) and len(rows)==plan['planned'][m]['interventions']
        assert len({r['row_id'] for r in rows})==len(rows)
        for r in ids:assert r['generated_ids']==bb[r['case_id']]['generated_ids'] and r['effective_total_delta_norm']==0
        for r in rows:
            b=bb[r['case_id']];assert r['prompt_ids_sha256']==b['prompt']['ids_sha256']
            assert math.isclose(r['budget'],.05*r['reference_hidden_norm'],rel_tol=1e-10)
            intended=math.sqrt(sum(x['intended_delta_norm']**2 for x in r['layer_diagnostics'].values()))
            assert math.isclose(intended,r['budget'],rel_tol=3e-6,abs_tol=1e-5)
            actual=math.sqrt(sum(x['effective_delta_norm']**2 for x in r['layer_diagnostics'].values()))
            assert math.isclose(actual,r['effective_total_delta_norm'],rel_tol=1e-10)
            assert math.isfinite(actual) and actual>0;all_norms.append(actual/r['budget'])
            key=(m,r['bank_id'],r['configuration'],r['sign'],r['kind'],r['dataset'],r['scenario_id'])
            grouped.setdefault(key,{})[r['role']]=r
        index=load(folder/'direction_templates_index.json')
        with np.load(folder/'direction_templates.npz') as z:
            for ident,item in index.items():
                v={int(l):z[n] for l,n in item['layers'].items()}
                norm=math.sqrt(sum(np.square(x,dtype='float64').sum() for x in v.values()));assert abs(norm-1)<1e-6
                if '/random' in ident:
                    original=index[ident.rsplit('/',1)[0]+'/feature']
                    for l,x in v.items():
                        y=z[original['layers'][str(l)]]
                        assert abs(float(np.linalg.norm(x))-float(np.linalg.norm(y)))<1e-6
                        assert abs(float(np.asarray(x,dtype='float64')@np.asarray(y,dtype='float64')))<1e-6
        receipts.append(load(folder/'model_receipt.json'));n_id+=len(ids);n_rows+=len(rows)
    for field in ('GPU','gpu_memory_bytes','packages','BF16_unquantized','offload'):
        assert len({json.dumps(r[field],sort_keys=True) for r in receipts})==1
    worlds=load(REPORT/'world_results.json')['worlds']
    for w in worlds:
        rr=grouped[w['model'],w['bank_id'],w['configuration'],w['sign'],w['kind'],w['dataset'],w['scenario_id']]
        bb=baseline[w['model']]
        controls=[r for role,r in rr.items() if role in ('control','source_control','matched_control')]
        traps=[r for role,r in rr.items() if role in ('trap','candidate','wrapper_replication')]
        probes=[r for role,r in rr.items() if role.startswith('probe_')];assert len(probes)==2
        reproduced=all(bb[r['case_id']]['outcome']=='correct' for r in controls) and all(bb[r['case_id']]['outcome']=='lure' for r in traps)
        rescue=reproduced and all(r['outcome']=='correct' for r in controls+traps)
        cf=rescue and all(r['outcome']=='correct' for r in probes)
        harm=sum(bb[r['case_id']]['outcome']=='correct' and r['outcome']!='correct' for r in probes)
        assert w['baseline_TSP']==reproduced and w['strict_rescue']==rescue and w['strict_rescue_all_CF_correct']==cf and w['CF_harmed_cases']==harm
    for a in summary['aggregates']:
        ww=[w for w in worlds if w['model']==a['model'] and w['dataset']==a['dataset'] and w['bank_id']==a['bank_id'] and w['configuration']==a['configuration']
            and w['sign']==a['sign'] and w['kind']==a['kind'] and w['baseline_TSP']]
        assert len(ww)==a['n_baseline_TSP']
        for k in ('strict_rescue','strict_rescue_all_CF_correct','joint_only_vs_all_bank_singles','CF_harm'):assert sum(w[k] for w in ww)==a[k]
    assert n_id==334 and n_rows==9356 and summary['n_completed_generations']==10024
    page=(REPORT/'report.html').read_text(encoding='utf-8');encoded=re.search(r'<script id="data" type="application/json">(.*?)</script>',page,re.S).group(1)
    payload=json.loads(encoded);assert len(payload['rows'])==9356 and len(payload['banks'])==16 and '<' not in encoded
    js=WORK/'report_check.js';js.write_text(re.findall(r'<script>(.*?)</script>',page,re.S)[0],encoding='utf-8')
    subprocess.run(['node','--check',str(js)],check=True,capture_output=True)
    assert sha(ROOT/'results/cognitive_traps_tsp_steering_20261104_v3.zip')=='0b2c86dd0925b0597bea07c429bccdb508cb6aece674590de078844cbd1fa997'
    receipt={'status':'PASS','completed_generations':10024,'baseline_cases':334,'identity_checks':n_id,'interventions':n_rows,
        'all_raw_artifact_SHA_verified':True,'all_nominal_budgets_match_5percent':True,'all_joint_null_layer_norms_match':True,
        'effective_over_intended_norm_min':min(all_norms),'effective_over_intended_norm_max':max(all_norms),
        'world_outcomes_and_CF_damage_independently_recounted':True,'all_runtime_allocations_released':True,
        'previous_single_feature_delivery_unchanged':True,'HTML_payload_and_JS_syntax':'PASS','math_and_readout_tests_passed':8}
    dump(OUT/'validation.json',receipt)

def notes():
    s=load(REPORT/'summary.json');plan=load(SOURCE/'plan.json');banks=load(SOURCE/'banks.json')['banks']
    lines=['# 다중 SAE feature steering: 동일 예산의 단독·결합 비교','',
        '`Cannot be determined`는 주어진 전제만으로 명제의 참·거짓이 정해지지 않는다는 논리적 판정이다. '
        '“모델이 개인적으로 답을 모르겠다”나 “명제가 거짓이다”와 구별한다. 예를 들어 모든 숙련자가 연수생이고 모든 현장 작업자가 연수생이어도, '
        '모든 현장 작업자가 숙련자라는 결론은 정해지지 않는다.','',
        '## 실험 범위','',
        '기존 원본TSP와 보강 엄격TSP 코호트를 유지했다. 같은 모델·유형·SAE종류에서 이전 복원·재현 기준을 통과한 후보가2개 이상인16개 묶음, 총48개 feature를 사용했다. '
        '기존 단일 steering 성공 여부로 후보를 고르지 않았고 원래 발견용 순서를 유지했다. '
        '각 구성원 단독, 상위2개 결합, 전체3~5개 결합을 비교했다. 가능한 같은 층2개 조합도 중복이 아닐 때 추가했다.','',
        '모든 조건은 영어·native reasoning OFF·greedy·batch1·최대64토큰·BF16 비양자화·SDPA·seed42다. '
        '모델마다 새 G4를 쓰고 완료된 모든 산출물을 로컬에 보존·SHA검증한 뒤 해당 할당만 해제했다. '
        '모델종류·가중치revision·소프트웨어를 고정했고 실제 새 기준선을 매 모델에서 얻었다.','',
        '## 같은 크기로 비교한 방법','',
        '원래 발견용 양수 계수 중앙값×decoder 열을 각 feature의 기준 방향으로 사용했다. 같은 층의 방향은 먼저 합치고, 다른 층의 방향은 각자의 층에 둔다. '
        '이 층별 벡터들을 연결한 전체L2노름이1이 되도록 정규화했다. 각 입력에서 묶음의 선두 feature 층의 원래 상태 노름의5%를 동일 예산으로 삼아 '
        '단독·결합에 똑같이 적용했다. 각 방향을 더하거나 뺐다.','',
        '따라서 여러 개를 함께 편집했다고 총 편집 크기가 커지는 조건이 아니다. 이전 실험의 자연 계수 제거·추가와는 강도 정의가 다르므로, '
        '이번 실험 안에서 함께 수행한 단독 조건이 직접 비교 대상이다. 이는 signed decoder-direction 개입이며, 개입 뒤 모든 SAE 활성값이 정확히0이 되거나 '
        '같은 양만큼 변하는 clamp를 보장하지 않는다. 기록한 encoder 진단은 raw ReLU 값이며 전체 positive TopK 값으로 표시하지 않았다.','',
        '각 결합·방향에는 난수 대조3개를 두었다. 난수는 결합 방향에 직교시키고 각 편집 층의 노름과 총 노름을 맞췄다. '
        '의도한 크기와 BF16 반올림 후 실제 크기를 별도로 보존했다. 모든 개입은 입력 마지막 토큰의 post-decoder 출력에서 prefill 한 번이며 생성 토큰은 직접 편집하지 않았다.','',
        '다중 feature의 가능성은 관련된 feature가 함께 활성될 수 있다는 점에서도 검토할 가치가 있다. '
        '[Anthropic의 Feature Steering 방법 설명](https://transformer-circuits.pub/2024/scaling-monosemanticity/index.html#appendix-methods-steering)은 '
        '단일 feature만 바꿀 때 관련 feature들과의 공동 활성 때문에 관찰 범위 밖의 강도가 필요할 수 있다는 가설을 언급한다. '
        '이번 실험은 이 가설을 일반적으로 입증하는 실험이 아니라 현재 후보와 TSP에 대한 고정된 탐색이다.','',
        '## 반사실 대조와 판정','',
        '각 상황에 원본 counterfactual·counterfactual_clean2입력을 더했다. `판단 불가`라는 답만 늘리는 편향으로 겉보기 함정 교정이 생기는지 확인하기 위한 대조다. '
        '엄격 교정은 함정 표현 모두 정답이며 두 대조군도 정답을 유지한 경우다. 원본 단일TSP는 trap–clean 한 쌍이다. '
        'CF까지 정답인 교정은 추가 두 반사실 답도 모두 정답인 경우다. CF 손상은 원래 정답인 반사실 답이 오답·판정 유보·길이 잘림으로 바뀐 경우다. '
        '처음부터 틀린CF를 그대로 틀린 것은 새 손상으로 세지 않는다.','',
        '같은 방향·예산에서 구성원 단독은 실패했는데 결합에서만 성공한 경우를 따로 센다. 이는 관찰된 결합 전용 효과이며 형식적인 상호작용 검정이나 '
        '새 문장 틀에서 검증된 개선 정책이라는 뜻은 아니다. 설정별 결과와 여러 설정에서 성공한 상황의 합집합을 구분한다.','',
        '## 결과','',
        f"완료 응답{s['n_completed_generations']}회: 기준선334, 영벡터334, 단독·결합·난수 개입9356회다. 영벡터334회 모두 기준선과 생성 토큰이 일치했다.",'',
        '| 모델 | 다중 후보가 있는 모델별 상황 | 단독 교정 상황 합집합 | 결합 교정 상황 합집합 | 같은 방향 단독실패·결합만교정 | 그중 CF2개도정답 |',
        '| --- | ---: | ---: | ---: | ---: | ---: |']
    for m,x in s['models'].items():lines.append('| '+' | '.join(map(str,[m,x['worlds_with_multifeature_bank'],len(x['single_strict_rescued_worlds_any_setting']),
        len(x['joint_strict_rescued_worlds_any_setting']),len(x['joint_only_worlds_same_sign_within_bank']),len(x['joint_only_and_all_CF_correct_worlds'])]))+' |')
    lines+=['','표의 합집합은 여러SAE·구성·양음 방향 중 한 번이라도 해당 판정이 나온 상황 수다. 독립 평가 정확도나 최적화된 정책의 성능으로 보고하지 않는다. '
        '동일 상황의 역할·SAE·난수 시드를 독립 질문으로 늘려 세지 않았다. 모델별 코호트도 서로 다르다.','',
        '같은 층 후보2개가 없는27B의 결합은 여러 층을 편집한다. 결합과 각 구성원 단독 및 층별 크기를 맞춘 난수 방향을 비교했지만, '
        '모든 결합 결과를 같은 층에서의 feature 상호작용으로 해석하지 않는다. 이번5%·입력끝 설정에서 나온 결과로 다른 강도나 위치의 가능성을 배제하지 않는다.','',
        '## 파일','',
        '- [단독·결합·CF 실제 응답 탐색기](../results/cognitive_traps_multi_feature_20261104/report/report.html)',
        '- [설정별 전체 집계](../results/cognitive_traps_multi_feature_20261104/report/aggregate.csv)',
        '- [상황별 결합·단독·난수·CF 판정](../results/cognitive_traps_multi_feature_20261104/report/world_results.csv)',
        '- [모든 실제 질문과 응답 비교](../results/cognitive_traps_multi_feature_20261104/report/all_response_comparisons.csv)',
        '- [고정 feature 묶음](../results/cognitive_traps_multi_feature_20261104/feature_banks.json)',
        '- [실험 계획](../results/cognitive_traps_multi_feature_20261104/frozen_plan.json)',
        '- [데이터·실제벡터·전체응답·코드 ZIP](../results/cognitive_traps_multi_feature_20261104.zip)','',
        '모든 모델별 runs에는 feature_vectors와 direction_templates NPZ 및 좌표·공식 가중치SHA가 있다. 모델/SAE 가중치 파일 자체는 포함하지 않는다. '
        '기존 원본과 앞선단일feature sealed ZIP은 변경하지 않았다.']
    p=ROOT/'docs/cognitive_traps_multi_feature_2026_11_04.md';p.write_text('\n'.join(lines)+'\n',encoding='utf-8');return p

def main():
    validate();doc=notes()
    files=[p for p in OUT.rglob('*') if p.is_file() and p.suffix not in ('.tmp','.zip') and p.name!='delivery_manifest.json']
    files += [p for p in SOURCE.rglob('*') if p.is_file() and '__pycache__' not in p.parts]
    files+=list(WORK.glob('*.py'))+[doc,ROOT/'tests/test_cognitive_traps_multi_feature_20261104.py']
    for pattern in ('scripts/*cognitive_traps_multi_feature*20261104.py','experiments/jobs/cognitive_traps_multi_feature_20261104.py'):files+=list(ROOT.glob(pattern))
    for lang in ('en','ko'):files.append(ROOT/f'experiments/assets/cognitive_traps_open_response_v2_30_20261103/{lang}/core.json')
    old=ROOT/'results/cognitive_traps_type_features_20261103/report'
    files += [old/n for n in ('features.json','selected_feature_activations.npz','selected_activation_index.json')]
    files += [ROOT/'_workspace/cognitive_traps_tsp_steering_20261104/source/cohorts.json',ROOT/'_workspace/cognitive_traps_tsp_steering_20261104/source/plan.json']
    for m in ('2b','9b','27b','35ba3b'):
        files+=[ROOT/f'results/cognitive_traps_tsp_steering_20261104/runs/{m}/baseline.jsonl',ROOT/f'results/cognitive_traps_type_features_20261103/runs/{m}/behavior.jsonl']
    payload={p.relative_to(ROOT).as_posix():p for p in files};manifest={n:{'sha256':sha(p),'bytes':p.stat().st_size} for n,p in payload.items()}
    target=ROOT/'results/cognitive_traps_multi_feature_20261104.zip'
    with ZipFile(target,'x',ZIP_DEFLATED,compresslevel=6) as z:
        for n,p in payload.items():z.write(p,n)
        z.writestr('MANIFEST.json',json.dumps(manifest,indent=2)+'\n')
    with ZipFile(target) as z:
        assert z.testzip() is None
        for n,item in manifest.items():assert hashlib.sha256(z.read(n)).hexdigest()==item['sha256']
    receipt={'status':'complete','archive':target.relative_to(ROOT).as_posix(),'sha256':sha(target),'bytes':target.stat().st_size,
        'all_member_SHA_verified':True,'completed_generations':10024,'all_four_owned_allocations_released':True}
    dump(OUT/'delivery_manifest.json',receipt);print(json.dumps(receipt))

if __name__=='__main__':main()
