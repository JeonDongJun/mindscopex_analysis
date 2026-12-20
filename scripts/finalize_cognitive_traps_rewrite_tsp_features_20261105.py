"""Audit and package the real rewritten-TSP SAE discovery without causal claims."""
from __future__ import annotations
import csv
import hashlib
import json
from pathlib import Path
import zipfile
import sys
from collections import defaultdict

ROOT=Path(__file__).resolve().parents[1];ID='cognitive_traps_rewrite_tsp_features_20261105';OUT=ROOT/'results'/ID;WORK=ROOT/'_workspace'/ID
MODELS=('2b','9b','27b','35ba3b')
LABELS={'sum_difference':'합계·차이','denominator_switch':'분모 전환','irrelevant_number':'무관한 수치','work_rate':'개인·팀 작업률','sequential_percentage':'연속 백분율','conditional_direction':'조건문의 방향','belief_bias':'범주 포함 관계','false_premise':'거짓 전제','quantifier_scope':'양화사 범위','reported_claim':'발언·사실 출처','state_tracking':'상태 갱신','base_rate':'기저율·조건부 비율'}


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()


def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def dump(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def csv_write(p,rows):
    with Path(p).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    sys.path.insert(0,str(ROOT))
    from scripts import analyze_cognitive_traps_rewrite_layout_20261105 as layout
    layout.main()
    assert read(OUT/'runtime_cleanup_receipt.json')['owned_assignment_absent']
    extra_counts=[]
    for model in MODELS:
        p=OUT/'runs'/model/'capture_extra_completion.json';original=read(p)
        proof=read(OUT/'runs'/model/'behavior_extra_reproduction.json')
        assert proof['status']=='PASS' and len(proof['rows'])==262 and all(r['passed'] for r in proof['rows'])
        full=sum(r['comparison']=='full_token_equality' for r in proof['rows'])
        first=sum(r['comparison']=='first_token_equality' for r in proof['rows'])
        assert proof['full_token_checks']==full and proof['first_token_checks']==first
        corrected=dict(original,full_token_checks=full,first_token_checks=first,
                       metadata_correction='Completion header inherited four-times-worlds from core capture; extra roles per world vary. Authoritative counts recomputed from individual behavior_extra_reproduction rows. Original receipt and raw artifacts preserved.',
                       original_completion_sha256=sha(p))
        dump(p.with_name('capture_extra_completion_corrected.json'),corrected)
        extra_counts.append({'model':model,'original_header_full_token_checks':original['full_token_checks'],'actual_full_token_checks':full,'actual_first_token_checks':first})
    dump(OUT/'extra_count_metadata_correction.json',{'scope':'count header only; no prompts, activations, feature selection or outcomes changed','models':extra_counts})
    freeze=read(OUT/'feature_selection_frozen.json');results=read(OUT/'candidate_results.json')['candidates'];summary=read(OUT/'summary.json')
    identity=read(OUT/'official_dataset_identity.json')
    assert identity['canonical_all_sha256']==sha(ROOT/'experiments/assets/cognitive_traps_open_response_v3_20261105/en/all.json')
    summary['dataset_id']='CT-OR-v3';summary['canonical_dataset_sha256']=identity['canonical_all_sha256'];dump(OUT/'summary.json',summary)
    report=OUT/'report.html'
    report.write_text(report.read_text(encoding='utf-8').replace('보강본의 실제 TSP','CT-OR v3의 실제 TSP').replace('보강본 TSP SAE 후보','CT-OR v3 TSP SAE 후보'),encoding='utf-8')
    assert len(results)==len(freeze['selected'])
    with (OUT/'paired_activations_and_answers.csv').open(encoding='utf-8-sig',newline='') as f:pairs=list(csv.DictReader(f))
    grouped=defaultdict(list)
    for p in pairs:grouped[int(p['selection_index'])].append(p)
    for r in results:
        for split,key in [('discovery','discovery_TSP'),('direction_check','heldout_TSP')]:
            rows=[p for p in grouped[r['selection_index']] if p['strict_TSP']=='True' and p['analysis_split']==split]
            ratios=[];margins=[]
            for p in rows:
                a=[float(p[role+'_coefficient']) for role in ('source_control','matched_control','candidate','wrapper_replication')]
                cm=(a[0]+a[1])/2;tm=(a[2]+a[3])/2;ratio=(cm-tm)/(cm+tm) if cm+tm else 0
                lo=min(a[:2]);hi=max(a[2:]);margin=(lo-hi)/(lo+hi) if lo+hi else 0
                assert abs(ratio-float(p['ratio']))<1e-12 and abs(margin-float(p['strong_margin']))<1e-12
                assert p['source_control_outcome']=='correct' and p['matched_control_outcome']=='correct' and p['candidate_outcome']=='lure' and p['wrapper_replication_outcome']=='lure'
                ratios.append(ratio);margins.append(margin)
            assert len(rows)==r[key]['ratio']['n']
            assert sum(x>1e-6 for x in margins)==r[key]['strong_margin']['positive']
            if ratios:assert abs(sum(ratios)/len(ratios)-r[key]['ratio']['mean_ratio'])<1e-12
    cohorts=read(OUT/'cohorts.json')['models'];matrix=[]
    for model in MODELS:
        for family in LABELS:
            ww=[w for w in cohorts[model] if w['family']==family];rr=[r for r in results if r['model_key']==model and r['family']==family]
            nt=sum(w['strict_TSP'] for w in ww);nh=sum(w['strict_TSP'] and w['analysis_split']=='direction_check' for w in ww)
            matrix.append({'model':model,'family':family,'strict_TSP_worlds':nt,'TSP_discovery_worlds':nt-nh,'TSP_direction_check_worlds':nh,'all_four_correct_worlds':sum(w['all_four_correct'] for w in ww),'selected_unique_features':len({r['feature_namespace'] for r in rr}),'direction_reproduced_unique_features':len({r['feature_namespace'] for r in rr if r['heldout_control_high_direction_reproduced']}),'interpretation':'no_strict_TSP_not_searched' if not nt else ('case_level_only' if not nh else 'small_heldout_direction_check')})
    csv_write(OUT/'type_model_feature_matrix.csv',matrix)
    note=['# CT-OR v3의 실제 TSP에서 새로 찾은 SAE 후보','',
          '2026-11-05. 정식 데이터 CT-OR v3의175상황을 사용한다. 이전에 보강본이라 부르던 문항을 텍스트·정답 변경 없이 정식화한 버전이다. 실행 파일의legacyID는 official_dataset_identity.json과정식 case_id_mapping.json으로 연결한다. 앞선v2 원본360상황에서 찾은11개 대비 후보와는 별개 결과다.','',
          '## 수집과 행동 재현','',
          '보강본175상황의 source_control·matched_control·candidate·wrapper_replication 네 표현을2B·9B·27B·35B-A3B에 하나씩 독립적으로 입력했다. 모델당700입력, 총2800입력이다. 각 모델의 모든 decoder block에서 prompt_end와 user_end 상태를 원래 BF16 비트로 저장했고,160층 모두에 대해 공식K50/K100 SAE 총320개를 새로 인코딩했다. 생성 후 토큰의 활성값은 사용하지 않았다.','',
          '엄격 TSP는 두 대조 표현 모두 정답이고 두 함정 표현 모두 미리 지정한 함정답인 상황이다. 이전 의미 채점 결과로 선정한2B1·9B30·27B9·35B15상황, 합계55모델별 상황의220입력은 최대64토큰 전체 응답을 다시 생성해 이전 생성 토큰과 정확히 일치함을 확인했다. 나머지2580입력은 첫 토큰만 새로 생성·검증했고 행동 그룹에는 기존 확정 판정을 사용했다. 모든2800입력의 전체 응답을 재검증했다고 주장하지 않는다.','',
          '모델 revision·공식SAE revision과 전체 weight SHA, BF16 비양자화·SDPA·native reasoning OFF·greedy·batch1·seed42를 고정했다. 첫 G4 할당은 전층 상태 수집과116개SAE 완료 뒤 종료되어 보존 상태로204개 인코딩을 재개했다. 두 번째 할당도 종료되어 총300개를 보존한 뒤, 세 번째 같은 종류 GPU 할당에서 남은20개만 처리했다. 각 복구에서 원시 상태 SHA와 이미 완료한27B SAE의64앵커 TopK·계수 일치를 확인했다. 세 할당 모두 동일한 인코더·선정 규칙을 사용했으며 모델 추론은 반복하지 않았다. 모든 산출물 로컬SHA검증 뒤 자체 새 할당만 해제했다. 모델·SAE 가중치 자체는 배포 묶음에 포함하지 않는다.','',
          f'추가로 원래 함정 문장175개와 기존 위치·서식 비교87개, 모델당262입력도 새로 수집했다. 전체로는 기존 보강본962입력×4모델=3848프롬프트의 입력 상태다. 추가 입력 중{sum(r["actual_full_token_checks"] for r in extra_counts)}개는 전체 생성 토큰, 나머지는 첫 토큰이 기존과 일치했다. 추가 입력의 원시 상태와 SAE 활성은 별도 파일에 저장했다. 주 후보 선정·분할·fit 계산에는 추가262입력을 사용하지 않았다. 이 확장은 새SAE 출력 전에 기록했고, 대기 중이던 자체SAE프로세스만 교체했다.','',
          '추가수집 completion 원래 헤더의 full_token_checks에는 핵심4표현 수집 코드의4×상황 수가 남아 있었다. 개별 behavior_extra_reproduction 행에서 실제 전체·첫토큰 검증 수를 재집계한 corrected 영수증과 정정 기록을 함께 제공하며 원본 영수증은 보존했다. 활성값·문항·응답·feature 선정에는 영향이 없다.','',
          '## 결과','',
          '| 모델 | 엄격 TSP 상황 | 고유 선정 후보 | 별도 TSP 확인 가능 | 별도 TSP에서 방향 재현 | 재현 유형 |',
          '| --- | ---: | ---: | ---: | ---: | --- |']
    for m in summary['models']:
        names=', '.join(LABELS[f] for f in m['reproduced_types']) or '—'
        note.append(f'| {m["model"]} | {m["strict_TSP_worlds"]} | {m["selected_unique_features"]} | {m["heldout_evaluable_unique_features"]} | {m["heldout_direction_reproduced_unique_features"]} | {names} |')
    note += ['',
        '후보 수는 정확한 모델·SAE revision·층·feature 좌표의 개수다. 동일 좌표가 두 검색 분기에 뽑혔으면 위 표에서는 한 번만 센다. 서로 다른K·모델의 feature 번호를 같은 개념으로 묶지 않는다. 35B-A3B는 총35B·활성 약3B MoE이며 dense35B와 구분한다.','',
        '**방향 재현은 정답률 개선이나 인과적 검증이 아니다.** 별도 확인용 TSP는 유형별3~4상황으로 작다. 작은 표본의 양의 차이를 기술적으로 확인한 것으로, 유의한 feature나 새 문장 틀에서 일반화한 feature라고 보고하지 않는다. Steering은 수행하지 않았다.','',
        '## 새 후보 선정 기준','',
        '핵심 대비는 같은 상황의 두 대조 표현 평균 계수C와 두 함정 표현 평균 계수T로 r=(C−T)/(C+T)를 계산하며, 둘 다0이면0이다. 추가로 강한 차이 m=(min(두 대조)−max(두 함정))/(min(두 대조)+max(두 함정))를 계산한다. m>0이면 두 대조 모두에서 두 함정보다 활성값이 높다. 네 개 비교를 독립 상황 네 개로 늘려 세지 않는다.','',
        '유형별 엄격TSP가6개 이상이면 모델·유형별 상황ID 해시로 대략60%를 발견용에, 나머지를 별도 확인용에 배정하되 각 쪽 최소3상황을 유지했다. 그 결과9B 범주 포함·거짓 전제6/4,27B 범주 포함3/3,35B 범주 포함4/3·거짓 전제3/3이다. 전체 상황의 네 표현은 항상 같은 분할에 둔다. TSP가6개 미만이면 모두 발견용으로 사용하고 사례 수준 후보로만 기록한다. 2B는TSP1개라 별도 확인을 하지 못한다.','',
        '발견용TSP의2/3 이상에서 강한 차이가 양수이고 평균r≥.2인 feature를 검색했다. 새 보강본 발견용 입력에서 계산한 pooled centered FVU≤1·평균cosine≥.5인 SAE 층을 먼저 적용하고, 모델·유형·K별 서로 다른 층에서 최대2개를 선정했다. 모든320개 SAE를 검색했고 fit 미충족 층의 발견용 후보도 진단 자료에 남겼다. FVU는 SAE 전체 복원 진단이며 개별 feature의 의미·인과 품질을 보증하지 않는다.','',
        '첫 분기는 TSP에서 대조군이 높은 후보(TSP_control_high)다. 둘째 분기는 같은 유형에서 네 표현 모두 정답인 발견용 배경이3개 이상일 때, TSP의 평균r이 배경보다.1 이상 큰 후보(TSP_enriched_control_high)다. 후보를 고정한 뒤에만 별도 확인용 활성값을 평가했다.','',
        '별도TSP에서2/3 이상 강한 차이가 양수이고 평균r≥.2면 방향 재현으로 표시한다. TSP 특이성의 별도 재현은 같은 유형의 모두 정답 배경도3개 이상 있어야 평가한다. 이 배경이 부족하면 특이성을 확인했다고 말하지 않는다.','',
        '9B 범주 포함·거짓 전제와35B 범주 포함에는 네 표현을 모두 맞힌 보강본 배경이 없고,27B 범주 포함·35B 거짓 전제도 배경이 매우 적다. 따라서 주된 TSP 유형에서 오답 특이성을 안정적으로 분리하지 못한다.','',
        '## 원래 문장과의 부차 비교','',
        '선정된 고정 좌표에 한해, 같은 상황의 원본clean–trap 대비와 새 source_control–candidate 대비를 비교했다. 원래 문장에서는 둘 다 정답이던 상황의 대비가 보강본에서 얼마나 달라졌는지 기록했다. 원본과 새 source_control 계수의 차이·양수TopK 포함 여부도 기록한다. 기존 원본은 transcript replay·일부 다른SAE GPU 실행을 포함하므로 부동소수 실행 차이와 표현 차이가 남는다. 이 부차 비교로 후보를 교체하거나 주 판정 기준을 바꾸지 않았다.','',
        '추가 수집에서는 원래 함정175개도 같은 새실행으로 인코딩했으므로 fresh_original_contrast.csv에서 과거 원시 상태를 쓰지 않은 대비를 별도로 확인할 수 있다. 기존 paragraph_question_last·bullets_question_first·paragraph_question_last_wrapper는29상황의 위치·서식 비교다. 이29상황은9B 엄격TSP28/30,27B4/9,35B8/15를 포함하고2BTSP는 포함하지 않는다.','',
        '선정 feature를 고정한 뒤에만 위치·서식 문항의 활성값을 보았다. 정답인 위치변형에서도 활성값이 두 함정의 최댓값 이하인 경우와, 함정답인데 두 대조의 최솟값 이상인 경우를 기록했다. 이는 단순한 정답/오답 feature 해석의 반례를 찾는 진단이며 해당 feature의 인과 기능 부재를 증명하는 검정이 아니다. 변형문항 여러 개를 독립상황으로 늘려 세지 않고 별도 확인용TSP 상황 여부도 유지했다.','',
        '## 해석의 범위','',
        '이번 후보는 실제 TSP에서 대조군 쪽에 높은 feature다. 답을 올바르게 추론하는 기능, 특정 정답 어구를 준비하는 기능, 목록형 서식이나 질문 단어를 처리하는 기능을 아직 분리하지 못했다. 보강본은9B 출력에 적응적으로 만들어진 데이터이고, 유형마다 독립 문장 틀이 충분하지 않다. 서로 다른 모델에서 같은 유형 후보가 나와도 같은 feature나 같은 계산을 찾았다는 뜻은 아니다.','',
        '후속 인과 검증에서는 이 후보를 대조군 수준으로 올리는 개입을 단독·결합·크기 일치 난수와 비교하고, 함정 교정뿐 아니라 대조군·반사실 정답 유지도 확인해야 한다. 대조군의 실제 상태를 사용하는 초기개입은 원인 확인용 oracle 실험이며 배포 가능한 교정 정책과 구분한다. 2B·9B·35B의Base용SAE 전이 한계와27B SAE 학습 weight revision 비공개 한계는 유지된다.','',
        '## 파일','',
        '- [TSP 실제 질문·응답·활성값 탐색기](../results/cognitive_traps_rewrite_tsp_features_20261105/report.html)',
        '- [후보별 좌표·발견·별도 확인 수치](../results/cognitive_traps_rewrite_tsp_features_20261105/candidates.csv)',
        '- [실제 네 표현과 계수 CSV](../results/cognitive_traps_rewrite_tsp_features_20261105/paired_activations_and_answers.csv)',
        '- [유형·모델별 TSP와 후보 수](../results/cognitive_traps_rewrite_tsp_features_20261105/type_model_feature_matrix.csv)',
        '- [위치·서식 진단](../results/cognitive_traps_rewrite_tsp_features_20261105/layout_diagnostics.csv)',
        '- [위치·서식 실제 문항·답·활성](../results/cognitive_traps_rewrite_tsp_features_20261105/layout_pair_activations.csv)',
        '- [새로 수집한 원래 함정과의 대비](../results/cognitive_traps_rewrite_tsp_features_20261105/fresh_original_contrast.csv)',
        '- [선정 고정 기록](../results/cognitive_traps_rewrite_tsp_features_20261105/feature_selection_frozen.json)',
        '- [검색 규칙](../results/cognitive_traps_rewrite_tsp_features_20261105/sae_plan.json)',
        '- [결과·선정 활성·실행 코드 묶음](../results/cognitive_traps_v3_TSP_features_20261105.zip)',
        '- [전층 원시 상태·320 SAE 활성 전체 묶음](../results/cognitive_traps_v3_TSP_features_20261105_raw.zip)',
    ]
    (ROOT/'docs/cognitive_traps_rewrite_tsp_features_2026_11_05.md').write_text('\n'.join(note)+'\n',encoding='utf-8')
    (ROOT/'docs/cognitive_traps_v3_TSP_features_2026_11_05.md').write_text('\n'.join(note)+'\n',encoding='utf-8')
    dump(OUT/'independent_readout_audit.json',{'status':'PASS','candidate_rows_recounted':len(results),'paired_rows_recounted':len(pairs),'strict_TSP_outcome_combinations_verified':True,'selection_sha256':sha(OUT/'feature_selection_frozen.json')})
    # Exact execution sources and compact source inputs; no weights or credentials.
    archive_members={}
    for sub in ('source','sae_source','extra_source','sae_source_v2'):
        for p in (WORK/sub).rglob('*'):
            if p.is_file() and '__pycache__' not in p.parts:archive_members['execution_source/'+sub+'/'+p.relative_to(WORK/sub).as_posix()]=p
    for p in [ROOT/'scripts/analyze_cognitive_traps_rewrite_tsp_features_20261105.py',ROOT/'scripts/cognitive_traps_rewrite_contrast_math_20261105.py',ROOT/'scripts/analyze_cognitive_traps_rewrite_layout_20261105.py',ROOT/'scripts/extend_cognitive_traps_rewrite_layout_20261105.py',Path(__file__),ROOT/'tests/test_cognitive_traps_rewrite_contrast_20261105.py']:
        archive_members['repository_source/'+p.relative_to(ROOT).as_posix()]=p
    archive_members['notes.md']=ROOT/'docs/cognitive_traps_rewrite_tsp_features_2026_11_05.md'
    for p in OUT.rglob('*'):
        if not p.is_file() or p.suffix=='.tmp' or 'diagnostics' in p.parts:continue
        rel=p.relative_to(OUT).as_posix()
        if rel.startswith('sae/') or (rel.startswith('runs/') and (p.name.startswith('layer') or p.name.startswith('extra_layer')) and p.suffix=='.npz'):continue
        archive_members[rel]=p
    package=ROOT/'results'/'cognitive_traps_v3_TSP_features_20261105.zip';assert not package.exists()
    manifest={name:{'sha256':sha(p),'bytes':p.stat().st_size} for name,p in archive_members.items()}
    with zipfile.ZipFile(package,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for name,p in archive_members.items():z.write(p,name)
        z.writestr('MANIFEST.json',json.dumps(manifest,ensure_ascii=False,indent=2))
    with zipfile.ZipFile(package) as z:
        for name,r in manifest.items():assert hashlib.sha256(z.read(name)).hexdigest()==r['sha256']
    raw_package=ROOT/'results'/'cognitive_traps_v3_TSP_features_20261105_raw.zip';assert not raw_package.exists();raw_manifest={}
    for model in MODELS:
        end=read(OUT/'runs'/model/'capture_completion.json')
        for name,r in end['artifacts'].items():raw_manifest[f'runs/{model}/{name}']=r
        p=OUT/'runs'/model/'capture_completion.json';raw_manifest[p.relative_to(OUT).as_posix()]={'sha256':sha(p),'bytes':p.stat().st_size}
        end=read(OUT/'runs'/model/'capture_extra_completion.json')
        for name,r in end['artifacts'].items():raw_manifest[f'runs/{model}/{name}']=r
        p=OUT/'runs'/model/'capture_extra_completion.json';raw_manifest[p.relative_to(OUT).as_posix()]={'sha256':sha(p),'bytes':p.stat().st_size}
        p=OUT/'runs'/model/'capture_extra_completion_corrected.json';raw_manifest[p.relative_to(OUT).as_posix()]={'sha256':sha(p),'bytes':p.stat().st_size}
    for e in read(OUT/'sae_completed.json')['checkpoints']:raw_manifest.update(e['artifacts'])
    with zipfile.ZipFile(raw_package,'x',compression=zipfile.ZIP_STORED) as z:
        for name in raw_manifest:z.write(OUT/name,name)
        z.writestr('MANIFEST.json',json.dumps(raw_manifest,indent=2))
    with zipfile.ZipFile(raw_package) as z:
        for name,r in raw_manifest.items():assert hashlib.sha256(z.read(name)).hexdigest()==r['sha256']
    dump(OUT/'delivery_manifest.json',{'status':'complete','compact':{'path':str(package),'sha256':sha(package),'bytes':package.stat().st_size,'verified_members':len(manifest)},'raw':{'path':str(raw_package),'sha256':sha(raw_package),'bytes':raw_package.stat().st_size,'verified_members':len(raw_manifest)},'owned_runtime_released':True,'summary':summary})
    print(json.dumps(read(OUT/'delivery_manifest.json'),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
