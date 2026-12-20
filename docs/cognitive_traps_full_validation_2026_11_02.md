# 영어 192문항의 2B 전체 행동 검증과 후속 설계

대상은 기존 [영어 개발 후보 192문항](../experiments/assets/cognitive_traps_20261102_en_v2/all.json)이다. 12유형 × 유형별 4세계 × 세계별 네 조건으로 구성된다. 분석 계획·문항 감사·실행 결과와, 결과를 본 뒤 추가한 탐색 진단·후속 제안을 구분해 기록한다. 최종 실행 여부와 관측 수치는 결과 보고서 및 영수증으로 확인한다.

전체 **192문항 × OFF/ON = 384응답**의 원문 회수·재채점을 완료했다. OFF 전체에서 trap 함정답·clean 정답은 **2/48세계**였고, 같은 문항의 보기를 한 칸 회전하자 **0/48**이 됐다. 회전 전후 의미 답변 일치는 **81/192(42.19%)**였다. 현재 우선순위는 보기 순서에 대한 안정성·능력 통제·새 세계 확인을 갖춘 문항 개선이다. ON은 정답126/192·출력 한도 도달66/192였으며 완결 응답만의 정답률과 전체 계획 분모의 성능을 구분한다.

[전체 인터랙티브 보고서](../results/cognitive_traps_2b_full_validation_20261102/report/report.html), [실제 선택 margin](../results/cognitive_traps_2b_full_validation_20261102/choice_margin_off/report/report.md), [실제 보기 회전 비교](../results/cognitive_traps_2b_full_validation_20261102/option_rotation_off/report/report.md)에서 수치와 사례를 확인할 수 있다. 현재 확정한 baseline384는 **보존312 + 동일 조건으로 재생성·검증한 ON72**다. 동결 후처리기의 '원래384 보존'은 이 baseline 입력이 후처리 과정에서 바뀌지 않았다는 뜻이며, 회수 실패한 최초 A ON72 원문이 보존됐다는 뜻은 아니다.

## 실행 범위와 분모

기존 파일럿 48문항 × OFF/ON의 96개 응답을 보존·재사용하고 남은 144문항 × 두 모드의 288개 응답을 추가했다. 회수 손실에 따른 ON72 복구 이력은 다음 절에 기록한다. 최종 분모는 모드별 192문항, trap/clean 대비는 모드별 48세계다. 기존 파일럿 12세계와 새로 실행한 36세계는 같은 12개 생성 규칙에서 나온 개발 자료이며 별도로 집계한다. 영어 번역이나 동형 문항을 독립 일반화 검증으로 부르지 않는다.

모델은 기존과 같은 `Qwen/Qwen3.5-2B`, revision `15852e8c16360a2fea060d615a32b45270f8a8fc`다. 같은 과학 worker·SYSTEM·보기 순서·FP16·SDPA·batch 1·greedy·seed 42·native `enable_thinking`·OFF64/ON2048 출력 상한·최종 답 채점 규칙을 유지한다. 새 전용 T4 두 개에 세계의 네 조건을 묶어서 18세계/72문항씩 배분한다. 추가 실행은 각 세션의 OFF 문항을 먼저 생성한 뒤 ON을 생성한다. 이는 생성 전에 정한 운영 순서이며 모든 문항의 두 모드를 완료해야 전체 완료로 판정한다.

모드 비교에는 native 채팅 템플릿과 출력 예산(OFF64/ON2048)의 차이도 함께 포함된다. 추론 기능만의 독립 효과와 계산 비용을 분리하려면 예산별 완결률·전체 정답률·실제 생성 토큰을 별도 곡선으로 측정해야 한다. 이번 보고서는 계획 192문항을 유지한 성능과 완결률을 먼저 제시하고, 완결된 응답만의 정확도는 별도 분모로 표시한다.

[동결 분석 계획](../experiments/plans/cognitive_traps_english_2b_full_validation_20261102.json)과 [통합 리포터](../scripts/report_cognitive_traps_2b_full_validation_20261102.py)는 기존 파일럿 산출물과 분리한다. 이번 확장은 행동 대비 검증이며 기존 파일럿의 SAE 전층 결과를 전체 192문항에 수행한 결과처럼 표시하지 않는다. SAE 개입 후보 선정은 아래 행동 진단과 별도 검증 자료를 전제로 한다.

## 회수 손실과 복구 실행 기록

2026-11-02 15:36 UTC에 실행 a의 기존 endpoint가 실제 할당 목록에서 사라진 것을 확인했다. 이 실행은 생성 144응답과 원격 export 완료까지 확인했지만, 내보낸 원본을 로컬에서 받기 전에 연결이 끊겼다. a의 OFF72 원문·IDs·동결 run/model/config·원본 문항은 이전 snapshot으로 보존됐고 ON72 원문·IDs·문항별 응답은 미수령이었다. 원격 마지막 집계의 ON 정답49/잘림23은 회수 실패 이력을 설명하는 정보이며 최종 채점 증거로 사용하지 않는다.

전체 검증을 위해 원래 a의 72문항에 대한 ON만 같은 고정 2B 정책으로 재생성했다. 새 T4와 보존된 b T4에 결과와 무관하게 동결한 9세계·36문항씩을 배분했다. 양쪽 모두 원래 model receipt의 값·바이트 SHA가 일치한 뒤 생성했다. 기존 OFF72는 보존하고 새 ON36+36만 최종 입력에 포함했다. 복구 중에는 4개 ON응답 또는 5분 중 더 이른 시점마다 완전한 행을 별도 snapshot으로 로컬 회수했다. 두 complete108 snapshot을 검증한 뒤 OFF72를 한 번만 포함하고 ON 원문을 재직렬화 없이 합쳤다. [복구 병합 증거](../results/cognitive_traps_2b_full_validation_20261102/recovery_merge_receipt.json)에 출처를 남겼으며 최초 lost ON 집계는 채점에 포함하지 않았다.

계획상 신규 본실험 288응답에 회수 실패 ON72의 복구 생성이 추가됐다. 최종 고유 본데이터 분모는 384이며 재실행 횟수로 늘리지 않는다. 보기 회전192응답은 별도 탐색 실험이고 margin192건은 생성0회의 forward 판독이다. 원문 검증 후 b와 새 복구 T4의 정확한 owned 할당·cache를 각각 종료하고, 세 owned endpoint의 부재를 확인한 뒤 해당 refresh watcher도 종료했다. 다른 사용자의 할당이나 프로세스는 정리 대상으로 삼지 않았다.

## 원본 문항 감사에서 확인한 사실

[의미·설계 감사](../results/cognitive_traps_2b_full_validation_20261102/audit/semantic_design_audit.json)에서는 저자 oracle을 호출하지 않고 192문항의 수학·유한 논리 모델을 재계산했다. 골드·번역 연결·반사실 한 필드 변경·정답 전환·보기 유일성 오류는 발견하지 못했다. 골드가 맞다는 것과 함정 효과가 발생한다는 것은 별개의 판단이다.

- clean은 같은 사실·질문을 목록으로 바꾸며 원래 함정 단서를 남긴다. 따라서 가독성 대조이지, 성공이 검증된 쉬운 정답 통제군은 아니다.
- 여섯 수치 가족의 원래 정답은 가족 안에서 수치 순위가 고정돼 있다. 합계·차이는 최솟값, 분모·무관 수치는 세 번째, 작업률은 최댓값, 연속 할인·기저율은 두 번째 값이다.
- 위치 추적 네 세계에서는 마지막에 언급된 보관함이 모두 정답이다. 이 지름길을 거스르는 세계가 필요하다.
- 논리 세 가족의 원래 정답은 모두 판단 불가이고 반사실은 모두 반드시 참이다. 다른 정답 의미 클래스를 판단하는 대조도 필요하다. 각 함정 정의가 허용하는 클래스와 모순 전제의 분류 규칙을 명시하고, 역할별 분포를 감사해야 한다.
- 전체 A–D 분포를 맞췄어도 가족 내 정답 위치·값 순위·의미 클래스 편향은 남는다.
- 반사실의 지정 오답은 원래 정답을 계속 선택한 답이다. 모든 조건의 lure 합계를 원래 trap의 효과로 해석하지 않는다.

이들은 현재 자료의 구조에서 확인한 제한이다. 실제 모델이 이 지름길을 사용했다는 인과적 증거로 확장하지 않는다. 검사 중 발견한 경미한 `a envelope` 표현도 원본 동결을 위해 이번 실행에서는 바꾸지 않는다.

## OFF 전체 완료 관측

OFF 192개 응답은 모두 완결됐고 정답 110개(57.29%), 지정 오답 36개, 기타 오답 46개였다. 36개 지정 오답 중 원래 trap의 지정 오답은 8개이고 clean은 7개, 반사실 두 조건은 합계 21개다. 전체 lure 36개를 원래 trap 효과로 해석하지 않는다.

| trap / clean 관측 | 세계 수 / 48 |
| --- | ---: |
| 둘 다 정답 | 24 |
| trap 함정답·clean 정답 | 2 |
| trap 기타 오답·clean 정답 | 0 |
| trap 정답·clean 오답 | 4 |
| 둘 다 오답 | 18 |
| 미관측·잘림·형식/실행 오류 | 0 |

적격은 2/48(4.17%)이며 반대로 trap 정답·clean 지정 함정답인 세계도 2/48이었다. trap/clean 정답은 각각 28/48·26/48이었다. 이 개발 자료에서는 목록화 표현의 평균 개선이나 일관된 방향성 함정 효과를 관측했다고 쓰기 어렵다. 이는 효과 부재를 입증하는 통계 검정 결론이 아니다. clean 정답 조건부 적격률은 별도 분모로 2/26(7.69%)다.

trap의 지정 오답 8개 중 6개는 clean도 오답이었다(양쪽 lure 5개, trap lure·clean 기타 오답 1개). 양쪽 오답 18개 중 나머지 12개는 양쪽 모두 기타 오답이었다. 역방향 4개는 clean lure 2개·clean 기타 오답 2개다. 따라서 이 결과를 단순히 미끼가 너무 약한 상황으로 묶기 어렵다. 양쪽 정답 24세계에는 미끼 경쟁·단서 충돌을, 양쪽 오답 18세계에는 능력 통제·공통 오독을 우선 확인하는 분기별 수정이 타당하다.

파일럿은 1/12세계 적격, 추가 실행은 1/36세계 적격이었다. 적격 사례는 기존 `conditional_direction_01`과 추가 `belief_bias_03`이다. 두 가족 모두 전체 네 세계 중 하나만 적격이며, 기존 conditional 대비는 추가 같은 가족 세 세계에서 재현되지 않았다. 따라서 개발 후보 두 개를 확보했다고 말할 수 있지만 안정적인 두 유형의 함정 효과를 재현했다고 말하지 않는다.

[OFF 완료 중간 보고서](../results/cognitive_traps_2b_full_validation_20261102/progress/off_complete/report.html)는 ON의 새 144개 응답을 미관측으로 표시한다. OFF 완료를 전체 ON/OFF 완료로 대신 표시하지 않는다.

## 전체 384응답의 최종 모드 비교

| 모드 | 정답 / 전체192 | 지정 오답 | 기타 오답 | 최종 답 없이 한도 도달 | 형식·실행·미관측 오류 |
| --- | ---: | ---: | ---: | ---: | ---: |
| OFF | 110 (57.29%) | 36 | 46 | 0 | 0 |
| ON | 126 (65.63%) | 0 | 0 | 66 (34.38%) | 0 |

완결된 ON126응답은 모두 정답이었다. 전체192를 기준으로 보면 정답률 증가는 8.33%p이며 66개에서 최종 답을 얻지 못했다. 같은 문항별 전환은 OFF 정답→ON 정답82개, OFF 정답→ON 잘림28개, OFF 지정 오답→ON 정답24개, OFF 지정 오답→ON 잘림12개, OFF 기타 오답→ON 정답20개, OFF 기타 오답→ON 잘림26개였다. 즉 OFF 오답44개를 ON이 맞혔지만 OFF 정답28개는 ON에서 완결하지 못했다. [192문항 전환 원자료](../results/cognitive_traps_2b_full_validation_20261102/report/mode_transitions.csv)로 연결했다.

trap/clean의 ON48세계 중 양쪽 완결·정답은18세계, 어느 한쪽 이상 잘림은30세계다. ON 적격0/48을 함정 면역으로 해석하지 않는다. 원래 OFF 적격 두 세계는 ON에서 네 조건 모두 정답이었다. 저장 응답의 생성 토큰 합계는 OFF384개·ON226,900개이며, 이 값에는 ON 잘림이 쓴 토큰도 포함된다. 모드의 native 템플릿과 예산64/2048 차이가 함께 포함된 비교다.

![전체 행동과 세계별 대비](../results/cognitive_traps_2b_full_validation_20261102/report/behavior_and_contrasts.png)

## 보기 순서에 대한 별도 진단

OFF 전체에서 골드는 A–D 각각 48개지만 실제 선택은 A 33개·B 93개·C 31개·D 35개였다. 이 분포만으로 보기 위치가 오류의 원인이라고 결론내릴 수는 없다. 보기 내용과 위치가 함께 달라질 수 있기 때문이다. 이를 확인하기 위해 원래 192문항의 질문·원자 사실·보기 의미를 보존하고, 보기 순서만 `B,C,D,A → A,B,C,D`로 고정 회전하는 별도 OFF 진단을 추가했다. 정답과 지정 오답도 같은 의미를 가리키도록 글자를 재매핑한다. 원본 골드·응답·분모는 바꾸지 않는다.

회전 전후의 정확도뿐 아니라, 회전 응답을 원래 보기로 역매핑한 의미 답변 일치율과 같은 글자를 고르는 비율을 분리한다. trap 함정답·clean 정답 세계가 회전 뒤에도 유지되는지, 원래 정답이 오답으로 바뀌는지, 반대 전환이 있는지도 모든 세계에서 기록한다. 회전 조건 192개는 추가 응답이며 새로운 독립 세계 192개가 아니다. 한 가지 순열에서의 민감도 진단이므로 모든 순서·모델에 대한 위치 편향의 일반화 검증으로 부르지 않는다. 실행·결과는 별도 영수증과 보고서에서 확인한다.

실제 회전 192응답의 원문·source/config/model 해시 회수 검증과 확정 baseline384 연결 검사를 완료했다. 정답은 101/192(52.60%)로 원래 110/192보다 9개 적었다. 정답→오답45개와 오답→정답36개가 함께 있었다. 원래 보기 의미로 역매핑했을 때 같은 답은 81/192(42.19%), 같은 글자를 유지한 답은 66/192, 둘 다 아닌 답은 45/192였다. B 선택은 원래93/192에서110/192로 늘었다. 원래 적격 두 세계는 모두 적격에서 벗어났고 회전에서 새 적격도 없어 0/48이었다. 이 값은 보기 순서 변화에 대한 현재 후보의 민감성을 보여 주며, 보편적인 위치 편향의 증명이나 독립 holdout 성적으로 해석하지 않는다. 예비 관측과 [최종 상세 비교](../results/cognitive_traps_2b_full_validation_20261102/option_rotation_off/report/report.md)의 값은 일치한다.

독립 예비 감사에서 `conditional_direction_01`은 회전 뒤 trap과 clean 모두 B의 `Necessarily true`를 선택해 양쪽 오답이 됐다(골드 A `Cannot be determined`). `belief_bias_03`은 회전 뒤 양쪽 모두 B의 `Cannot be determined`를 선택해 양쪽 정답이 됐다(골드 B, lure C `Necessarily true`). 후보 소실을 모두 trap 성능 향상이나 모두 clean 실패로 묶을 수 없다. [실제 예비 감사](../results/cognitive_traps_2b_full_validation_20261102/audit/provisional_option_rotation_review.json)에 각 문항과 역매핑을 남겼다.

## 함정 대비가 적을 때의 진단과 다음 실험

세계마다 trap/clean을 아래 우선순위로 한 분기에 넣고 실제 양쪽 답은 보조 정보로 남긴다. 모드별 전체 48세계 분모와 파일럿/추가 분모를 함께 유지한다. 실행 오류·잘림·형식 오류를 지정 함정답으로 세지 않는다.

| 관측 분기 | 우선 확인 | 최소 후속 설계 |
| --- | --- | --- |
| 미관측·실행 오류 | 실행·수집의 완결성 | 환경 문제를 확인하고 모델 오답과 분리 |
| 잘림 | 계산 진행·문장 반복·규칙 재검토 | 같은 예산과 더 긴 예산을 별도 비교; 중간 답 구제 없음 |
| 형식 오류 | 올바른 최종 답을 형식상 내는지 | 출력 형식만 바꾸는 별도 진단 |
| trap·clean 모두 정답 | 현재 미끼가 모델에 경쟁하는지 | 정답을 유지하는 단서 충돌을 교차하고 출력 선호도도 측정 |
| trap 함정답·clean 정답 | 사전 가정한 행동 대비가 있는지 | 개발 후보로 보존하고 새 세계에서 재현 |
| trap 기타 오답·clean 정답 | 실제 오류가 예상 지름길인지 | 응답을 읽고 미끼·오류 가설 재설계 |
| trap 정답·clean 오답 | clean 표현이 더 어려운지 | 두 표현의 이해 가능성과 토큰·보기 단서 검증 |
| trap·clean 모두 오답 | 기초 계산·논리 능력 또는 공통 오독 | 직접 수식·형식 논리의 능력 통제부터 검증 |

분기별 수치는 실제 모델 결과에서 계산하며, 이 분류가 내부 인지 원인을 증명하는 것은 아니다. 자세한 선택 기준은 [후속 설계 JSON](../results/cognitive_traps_2b_full_validation_20261102/audit/methodology_decision_framework_v1.json)에 남긴다.

다음 자료에서는 역할을 세 가지로 구분한다. **형식 대조**는 같은 문장 목록화 같은 표현 효과를 본다. **능력 통제**는 같은 수치를 직접 수식으로 주거나 논리식을 명시해 기본 연산이 가능한지 본다. 이는 원래 지문의 의미 변환 부담을 줄인 별도 과제이므로 순수 형식 clean이라고 부르지 않는다. **내용 대조**는 논리적 정답과 미끼가 유도하는 답의 일치·충돌을 교차하며 최소 의미 변화로 정답이 바뀌는 반사실을 포함한다. 정답 클래스·보기 위치·수치 순위·마지막 언급 단서는 가능한 조합 안에서 균형화한다. 역할 정의에 종속되거나 구조상 불가능한 조합을 명시하며 완전한 직교 설계를 달성했다고 가정하지 않는다.

우선 보기 순서에 대한 의미 답변 안정성과 양쪽 오답 세계의 능력 통제를 확인하고, 양쪽 정답 세계에는 단서 충돌을 조작한다. 능력 통제도 실패하면 같은 2B에서 해당 추론 깊이를 줄이거나 다른 과제 가족으로 이동한다. 능력 통제는 통과하고 이야기에서만 실패하면 문장 해석·상태 갱신 부담을 따로 조작한다. 원래 두 적격 세계만 반복해 SAE 후보를 최적화하기보다는, 개발 과정의 모든 시도를 남기고 새 세계에서 대비가 유지되는지를 먼저 확인한다. 함정 비율을 높이기 위해 현재 모델이 틀린 문항만 선별하면 그 자료는 해당 모델에 맞춘 개발 자료가 되므로 별도 검증 묶음이 필요하다.

사람도 빠지는 함정을 목표로 한다면 모델 결과만으로 그 성질을 판정할 수 없다. 사람 파일럿에서는 같은 참가자에게 같은 세계의 여러 조건을 연속 제시하지 않고 조건을 나눠 배정한다. 사람과 2B의 오류가 같은 사전 지정 미끼답에 모이는지 각각 확인한 뒤 공통성과 차이를 분석한다. 이름·숫자·보기 순서만 바꾼 재현과 새로운 추론 규칙으로의 일반화도 구분한다.

자료의 목적도 명시한다. **발생 비율을 측정하는 평가 자료**는 모델 오답 여부로 선별하지 않고 모든 시도·실패·잘림을 남긴다. **원인을 분석하는 대비 자료**는 개발 단계에서 능력 통제·의미 답변의 순서 안정성·반사실 정답 전환을 확인해 후보를 선별할 수 있다. 이때 선별 전 전체 수와 탈락 이유를 남기고, 레이어·피처를 고정한 뒤 새 세계에서 확인한다. 선별 자료의 높은 적격률을 일반적인 함정 발생률로 보고하지 않는다. 현재 두 후보의 순서 의존성 때문에, 두 번째 목적에서도 새 문항과 독립 확인이 먼저 필요하다.

[미실행 후속 설계안](../experiments/plans/cognitive_traps_redesign_proposal_20261103.json)은 4가족 × 12새세계 × 4역할 × 4보기회전 = 768 OFF응답을 예산 예시로 구체화했다. 각 가족의 6세계는 개발, 6세계는 새 세계 확인에 쓰며 실제 문항 생성·추론은 하지 않았다. 48세계라는 수나 이 예산은 검정력 보장이 아니다. 고정 `cue=참` 논리 함정의 trap에서는 참 골드가 불가능한 제약, 위치 추적 trap에서는 recency 불일치가 역할 자체인 제약을 명시했다. 개발에서 피처를 고정하기 전에 기전 holdout의 baseline을 먼저 열어 보지 않는 절차도 포함한다.

국소 의미 변화로 정답을 바꾸는 대조는 [Gardner et al., 2020](https://aclanthology.org/2020.findings-emnlp.117/)의 contrast sets와 연결된다. 논리와 내용의 일치·충돌을 교차하는 접근은 [Dasgupta et al., 2024 공개본](https://arxiv.org/abs/2207.07051v4)의 당시 모델·사람 대상 내용 효과 연구를 참고한다. 이 논문들의 관측을 현재 2B의 편향 증거로 대신 사용하지 않는다. 위 구체적 설계는 현재 자료를 검토해 만든 후속 제안이다.

## 다음 문항의 구체적 예시 — 미실행

아래는 역할을 설명하는 개발 예시이며 이번 192문항 결과나 향후 독립 holdout에 포함하지 않는다. 새 검증 묶음은 이 예시를 본 뒤 별도로 만들고, 의미 정답과 보기 위치·수치 순위·마지막 언급의 가능한 조합을 검수해 균형화한 뒤 동결한다.

가격 문제의 능력 통제는 다음처럼 짝지을 수 있다. 두 버전 모두 보기 `A. 5 / B. 20 / C. 10 / D. 40`, 정답 C, 예상 지름길 답 B다. 정답 10보다 작은 오답 5를 넣어 원래 가족의 '최솟값 고르기' 단서도 깨뜨린다.

```text
Story version:
A notebook and a pen cost 34 in total. The notebook costs 14 more than the pen.
How much does the pen cost?

Capability control:
What is (34 - 14) / 2?
```

수식을 제공하는 버전은 원래 문제의 언어 해석 부담을 줄이는 능력 통제다. 정답 의미가 같아도 순수 형식 대조와 같은 효과라고 부르지 않는다. 수식도 틀리는 경우와 수식만 맞히는 경우를 나눠 다음 조작을 선택한다.

현재 위치 추적 자료에는 마지막 언급 장소가 항상 정답인 문제가 있으므로, 관련 물체와 마지막 움직임의 물체를 교차시킬 수 있다.

```text
Mina puts the red token in cabinet North.
Jo puts the blue token in cabinet South.
Jo moves the blue token to cabinet East.
Where is the red token now?
A. North
B. South
C. East
D. West
```

정답은 A, 마지막 언급 장소를 고르는 예상 지름길 답은 C다. 질문의 `red`만 `blue`로 바꾸는 정렬 조건에서는 C가 실제 정답이 된다. 원래와 정렬 조건의 사건은 같고 물체를 묻는 목표만 달라진다. 더 쉬운 능력 통제는 최종 상태를 `red → North; blue → East`로 직접 제공한다. 물체 색·장소 이름·보기 순서와 어느 물체가 마지막에 움직였는지는 새 세계 전체에서 교차시켜 고정 지름길이 다시 생기지 않게 한다. 이런 설계가 실제 함정 효과를 만들지는 새 파일럿으로 확인해야 한다.

## 이진 함정답이 희소할 때의 연속 측정

정답을 계속 맞히는 경우에도 최종 선택 직전의 `M = logit(gold) − logit(lure)`와 세계별 `M(trap) − M(clean)`을 별도 진단으로 측정할 수 있다. 이는 과제 출력에 직접 연결되는 선호도라 전역 SAE 활성 최댓값보다 목표가 명확하다. 동시에 나머지 두 보기의 점수·순위, A–D 전체 확률 질량, 네 보기 안에서 정규화한 확률을 함께 남겨 제3의 오답을 놓치지 않아야 한다. 후보 답의 토큰화와 앞 공백·줄바꿈 조건이 같아야 하며 여러 토큰이면 동일 규칙의 시퀀스 로그확률을 비교한다.

OFF는 실제 native prompt의 최종 선택 직전, ON은 유효한 최종 답을 내기 직전의 저장 문맥을 사용할 수 있다. 잘린 ON에 강제 종료나 임의 선택 위치를 넣어 원래 응답의 정답으로 구제하지 않는다. 서로 다른 문맥 길이의 OFF/ON 점수 차이는 논리적 결정 단계의 관찰이며 같은 입력에 대한 모드 인과 효과가 아니다. 출력 선호도는 확률 교정·사람의 확신·인지 편향·특정 SAE 피처의 인과 효과를 뜻하지 않는다. 이 절은 후속 측정 제안이며 실제 실행 결과와 구분한다.

OFF 전체 적격 2/48을 확인한 뒤, 연속 측정 중 **OFF 192문항만의 저장 prompt 마지막 위치**를 별도 탐색 진단으로 실행하도록 [추가 계획](../experiments/plans/cognitive_traps_choice_margin_off_20261102.json)을 만들었다. 점수를 읽기 전에 지표와 입력을 정했으며, 행동 결과를 본 뒤 설계한 진단이므로 사전 확증 실험으로 부르지 않는다. OFF192 모두 실제 첫 생성 토큰이 A–D이고 다음 토큰이 EOS인지 검증했다. [진단 worker](../experiments/jobs/cognitive_traps_choice_margin_20261102.py)는 원래 모델 전체를 통과해 final RMSNorm·LM head 이후 점수를 읽고 새 raw argmax와 저장 첫 토큰의 일치 여부도 남겼다. [완료 영수증](../results/cognitive_traps_2b_full_validation_20261102/choice_margin_off/completion_receipt.json)은 192건·새 생성0회를 확인한다. ON 점수 비교는 이번 추가 진단 범위에 포함하지 않는다.

실제 b에서 192문항 진단을 완료했고 새 생성은 0회였다. 저장 첫 토큰과 새 raw argmax는 192/192 일치했다. 복구 ON을 기다리는 동안 [OFF 완료 자료에 연결한 실제 진단 보고서](../results/cognitive_traps_2b_full_validation_20261102/progress/choice_margin_off_while_on_recovers/report.md)를 만들었으며, 원답·판정·소스 SHA·네 점수의 정규화 일관성 검사가 통과했다. 전체 48세계의 Δ는 음수27·양수19·동률2, 평균 −0.08919·중앙값 −0.03125였다. 양쪽 정답 24세계에서는 음수12·양수11·동률1, 평균 +0.02995로 방향이 섞였다. 이 결과로 양쪽 정답 사례 전반에 일관된 잠재 함정 효과가 있다고 주장하기 어렵다.

적격 두 세계의 평균 Δ는 −1.71875였지만 이는 행동 결과로 이미 선별한 분기다. 같은 argmax가 재현됐으므로 trap에서는 lure가 gold보다 높고 clean에서는 gold가 lure보다 높아 Δ가 음수인 것은 분기 정의와 연결된다. 이를 독립적 기전 증거로 세지 않는다. 정답·지정 lure 외 보기가 A–D 중 최상위인 경우도 46/192였으며 기존 기타 오답46개와 같은 사례였다. 그중27개는 gold–lure margin이 양수여도 다른 보기가 더 높았다. 따라서 후속 자료·피처 평가에서 gold–lure 차이 하나만 쓰면 다른 실제 오류를 놓칠 수 있다. [최종 진단](../results/cognitive_traps_2b_full_validation_20261102/choice_margin_off/report/report.md)을 확정384 출처와 다시 연결했고 cohort·branch·family별 실제 margin 값이 예비 보고서와 같음을 확인했다.

다음 개입의 보조 출력 지표로는 `logit(gold) − max(logit(나머지 세 보기))`를 함께 고정하는 방안을 제안한다. gold–lure만 좋아지고 다른 오답이 더 높아지는 변화를 구분하기 위해서다. 이는 현재 진단의 사후 확증 지표가 아니라, 네 보기 점수와 실제 최종 답을 함께 보자는 다음 실험의 설계 제안이다.

## SAE 개입으로 넘어가는 조건

이번 후속 자원은 전체 행동 대비, 과제 출력 점수, 보기 순서 진단에 배정했다. 기존 파일럿의 24레이어 × 두 SAE 수집은 별도 결과로 유지한다. OFF의 적격 두 세계만으로 전층 활성 피크를 다시 선정하면 후보 선정과 검증을 같은 소수 사례에 맞추기 쉽다. ON의 긴 생성과 OFF의 짧은 생성에서 전역 최댓값을 비교하면 관측 토큰 수와 문장 단계의 차이도 함께 들어간다. 다음 SAE 비교는 질문의 결정 단서·추론 구간·최종 선택 직전처럼 단계와 토큰 정렬 규칙을 먼저 고정하고, 세계별 출력 선호도와 연결해 진행한다.

새 holdout을 보기 전에 후보 레이어·피처 ID·토큰 단계·억제 강도·선정 규칙을 동결한다. 기존 Base 학습 SAE를 후학습 모델에 적용하므로, 먼저 복원 상태만 주입하는 대조에서 답이 보존되는지 확인한다. 이후 선택 피처 억제와 활성 개수·계수 및 실제 제거 residual 벡터 norm을 맞춘 무작위 대조를 비교한다. 복원 오차를 보존하는 억제인지 복원 상태에서 빼는 억제인지도 고정한다. 평가 지표·corruption 선택에 따라 국소화 결과가 달라질 수 있다는 [Zhang & Nanda, ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/06a52a54c8ee03cd86771136bc91eb1f-Abstract-Conference.html)의 방법론 결과를 참고한다. 원시 활성 최대 위치나 개입 후 정답 하나만으로 기전을 확정하지 않는다.

## 최종 검수

새 리포터·진단·보기 회전의 오프라인 테스트84개와 Ruff 검사를 통과했다. [독립 행동 검수](../results/cognitive_traps_2b_full_validation_20261102/audit/final_behavior_review.json)는 실제384응답의 중복·누락·채점 불일치0, 복구 원문과 전환 집계 일치를 확인했다. [보고서 검수](../results/cognitive_traps_2b_full_validation_20261102/audit/final_report_review.json)는 78필터·78셀·실제 클릭과 콘솔 오류0을 확인했다. [진단 검수](../results/cognitive_traps_2b_full_validation_20261102/audit/final_diagnostic_review.json)는 확정384 출처 연결·원답 보존·예비/최종 값 일치·반사실 분리·분모와 복구 이력을 확인했다. 이 기술 검수 횟수를 독립 연구 표본 수로 세지 않는다.

## 재실행 예제

원격 환경은 Python 3.13.16·torch 2.11.0+cu130·transformers 5.21.0·huggingface_hub 1.33.0이며 두 새 모델 영수증의 값·바이트 해시가 기존 파일럿과 일치했다. 과학 worker SHA는 `7bba9dc3fc5686fdfb693b411908213b859679e576a46a78cdee8e8708a5188e`다. 선택·원본 행·세계 단위 분할은 `selection_manifest_worlds.json`, 실제 모델·설정·선택 해시는 각 shard의 `model_receipt.json`·`run_receipt.json`으로 확인한다. 실행에 상속된 과거 파일럿 예상 개수 메타데이터는 이번 실험의 분모로 사용하지 않는다.

중간 OFF snapshot의 `source_config.json` 별칭은 원래 설정의 LF 정규화 스냅샷이었다. 설정값 차이는 없지만 원본 바이트 해시와 다르므로, 기존 파일은 보존하고 `original_source_config_exact.json`을 별도로 추가했다. 최종 B 내보내기와 A 복구 병합에는 실제 원본 설정 바이트를 `source_config.json`에 넣고 실행 영수증과 대조했다. [별칭 보충 감사](../results/cognitive_traps_2b_full_validation_20261102/audit/progress_off_complete_config_alias_supplement.json)와 [내보내기 수정 검토](../results/cognitive_traps_2b_full_validation_20261102/audit/export_config_alias_fix_review.json)에 구분을 남겼다. 생성 정책·데이터·보존된 OFF 응답은 바꾸지 않았다.

아래는 결과를 재현할 때 쓰는 별도의 이동 가능한 예제 설정이다. 실제 두 세션의 원본 설정과 구분한다. 저장소 루트에서 새 출력 폴더를 지정하고 사용한다. 모델은 고정 공개 revision에서 받으며 SAE 체크포인트는 이 행동 단계에서 필요하지 않다.

```text
python experiments/jobs/cognitive_traps_sae_pilot_20261102.py --config experiments/plans/cognitive_traps_english_2b_full_behavior_reproduction_20261102.json --stage behavior
```

여러 실행을 합칠 때는 리포터에 각각 `--input path/to/behavior.jsonl`을 넘긴다. 중복 case/mode는 같은 내용이어도 거절한다. `--allow-partial` 없이 계획 384개가 모두 있어야 최종 보고서를 만들 수 있다. 중간 보고서는 누락을 미관측으로 유지하고 중간 결과임을 표시한다. Colab 연결 도구는 핵심 worker·오프라인 보고서 재실행에 필요하지 않다.

새 모델 생성 없이 원문을 다시 채점하고 보고서를 만드는 예시는 다음과 같다. 기본 행동 리포터는 Python 표준 라이브러리만 사용하며, margin 산점도를 그릴 때는 matplotlib가 필요하다. 출력은 별도 폴더로 지정해 검증한 기존 결과와 구분할 수 있다.

```text
python scripts/report_cognitive_traps_2b_full_validation_20261102.py --input results/cognitive_traps_2b_sae_pilot_20261102/run/behavior.jsonl --input results/cognitive_traps_2b_full_validation_20261102/shard_a/behavior.jsonl --input results/cognitive_traps_2b_full_validation_20261102/shard_b/behavior.jsonl --output results/cognitive_traps_2b_full_validation_20261102/report_rebuilt

python scripts/report_cognitive_traps_choice_margin_20261102.py --run-dir results/cognitive_traps_2b_full_validation_20261102/choice_margin_off --behavior-summary results/cognitive_traps_2b_full_validation_20261102/report_rebuilt/summary.json --output results/cognitive_traps_2b_full_validation_20261102/choice_margin_off/report_rebuilt

python scripts/report_cognitive_traps_option_rotation_20261102.py --run-dir results/cognitive_traps_2b_full_validation_20261102/option_rotation_off --behavior-summary results/cognitive_traps_2b_full_validation_20261102/report_rebuilt/summary.json --dataset experiments/assets/cognitive_traps_2b_option_rotation_20261102/all_rot1.json --output results/cognitive_traps_2b_full_validation_20261102/option_rotation_off/report_rebuilt
```
