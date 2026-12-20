# 한국어 함정 후보 팩 v2 — 192문항 확장

작성일: 2026-11-02, Asia/Seoul.

기존 96문항에 96문항을 추가해 **12개 유형·48개 상황·192문항**을 구성했다. 기존 8개 유형은 상황을 3개에서 4개로 늘리고, 새 4개 유형은 각각 4개 상황을 만들었다. 상황당 `trap`, `clean`, `counterfactual`, `counterfactual_clean` 네 조건이 있다.

원본 v1의 데이터와 문항 ID는 보존했다. v2에는 기존 96문항이 포함되어 있으므로 v1과 v2를 합치면 중복된다. 이번에 추가한 상황 24개 중 8개는 기존 규칙의 새 적용 사례이고, 16개는 새 유형 네 가지의 적용 사례다. 모든 자료는 `unvalidated_candidate`, `development` 상태다.

## 구성

위치: [cognitive_traps_20261102_v2](../experiments/assets/cognitive_traps_20261102_v2/).

| 파일 | 유형 수 | 상황 수 | 문항 수 | 추가한 내용 |
| --- | ---: | ---: | ---: | --- |
| [numeric.json](../experiments/assets/cognitive_traps_20261102_v2/numeric.json) | 5 | 20 | 80 | 기존 수리 3유형 보강, 작업률·연속 할인 추가 |
| [language.json](../experiments/assets/cognitive_traps_20261102_v2/language.json) | 4 | 16 | 64 | 기존 논리 3유형 보강, 양화사 범위 추가 |
| [context.json](../experiments/assets/cognitive_traps_20261102_v2/context.json) | 2 | 8 | 32 | 발언 출처·상태 추적의 새 상황 추가 |
| [probability.json](../experiments/assets/cognitive_traps_20261102_v2/probability.json) | 1 | 4 | 16 | 기저율과 조건부 비율의 분모 구분 추가 |
| 합계 | 12 | 48 | 192 | 기존 96 + 추가 96 |

각 상황의 정답·함정답·반사실 조건·근거는 [examples.csv](../experiments/assets/cognitive_traps_20261102_v2/examples.csv)에 있다. 파일은 연구자용이며 사람에게 배포할 때는 아래 참가자용 폼을 사용한다.

## 새 유형의 설계 의도

| 유형 | 예상 오류 | 대조에서 확인할 점 |
| --- | --- | --- |
| `work_rate` | 팀 전체의 생산량을 개인의 생산량처럼 사용 | 작업자 수·기간·동일 작업률 조건을 명시하고, 개인/전체 팀 질문을 구분 |
| `sequential_percentage` | 연속 할인율을 더해서 처음 가격에 적용 | 두 번째 할인 기준이 남은 가격인지 처음 가격인지 한 조건을 변경 |
| `quantifier_scope` | ‘각자 하나 이상’에서 ‘모두에게 공통인 하나’를 도출 | 가능한 개별 배치를 열거해 특정 사람의 대상까지 결정되는지 확인 |
| `base_rate` | 표시된 물건 중 진짜 대상의 비율을 대상 탐지율과 혼동 | 같은 수량 기록에서 질문의 조건 집단만 바꾸고 분모를 재계산 |

기저율 문제는 물품 검사 등 가상의 수량 기록을 사용한다. 외부 상식이나 실제 검사 성능을 정답 근거로 쓰지 않는다. 유형 이름은 가설이며, 해당 인지 편향이 사람이나 모델에서 관찰됐다는 의미는 아니다. 양화사·조건 방향·그럴듯한 결론 과제는 논리적 연산을 일부 공유하며, 기저율과 기존 분모 전환도 조건 집단을 구분하는 연산이 겹친다. 따라서 12개 유형을 12개의 독립 인지 기전으로 해석하지 않는다.

추가 문항의 연구자용 예시는 다음과 같다.

| 유형 | 문제 요약 | 정답 | 예상 함정답 |
| --- | --- | --- | --- |
| 작업률 | 같은 속도의 작업자 3명이 키트 6개를 12분에 완성. 한 명이 같은 6개를 만들 시간은? | 36분 | 12분 |
| 연속 할인 | 10,000원에서 먼저 20% 할인하고 남은 금액에서 25% 할인. 최종 가격은? | 6,000원 | 5,500원 |
| 양화사 범위 | 세 사람이 도예·사진 중 각자 한 과목을 수강했고 가람은 도예 수강. 누리도 반드시 도예인가? | 판단할 수 없다 | 반드시 참 |
| 기저율 | 실제 표시 제품 25개 중 20개, 무표시 제품 중 80개를 선별. 선별 제품 중 실제 표시 비율은? | 20% | 80% |

`clean`은 사실의 순서와 질문·정답을 유지한 목록 형식이다. 해설이나 중간 계산을 추가하지 않는다. `counterfactual`은 결정적인 사실 또는 질문을 바꿔 원래 지름길 답이 정답이 되도록 한다. 원래 지름길은 `shortcut_answer`로 추적하며 반사실에서는 정답과 일치한다. `lure_answer`는 각 조건에서 지정한 오답 보기이므로 네 조건을 합친 함정답 선택률을 직관적 답변율로 해석하지 않는다.

## 사람용 배정

[participants](../experiments/assets/cognitive_traps_20261102_v2/participants/)에 **12문항짜리 설문지 16종**이 있다. 한 사람에게는 한 폼만 배정한다.

- 폼마다 12개 유형에서 하나씩 제시한다.
- 한 폼에 네 조건을 각각 3문항씩 배정한다.
- 16개 폼 전체에서는 각 유형의 4개 상황 × 4개 조건을 한 번씩 포함한다.
- 문항 ID는 불투명하며 보기·문제·빈 `response` 열만 제공한다.
- `private_key.csv`는 연구자용 정답 매핑이다.

이 배정은 소규모 파일럿과 문항 검수용이다. 사람마다 한 폼을 풀기 때문에 개인 안에서 같은 유형의 네 조건을 직접 비교할 수는 없다. 참가자를 폼에 균형 배정하고, 사람·유형·상황 차이를 반영한 분석을 별도로 설계한다. 문항별 반응 시간이나 확신도를 수집하려면 해당 열 또는 수집 도구를 추가한다.

## 생성과 로컬 모델 입력 내보내기

생성기와 실행기는 Python 표준 라이브러리로 동작한다. 저장소 루트에서 실행한다.

```powershell
python scripts/build_cognitive_traps_20261102.py
python scripts/build_cognitive_traps_20261102.py --check
```

```powershell
python scripts/evaluate_cognitive_traps_20261101.py --dataset experiments/assets/cognitive_traps_20261102_v2/numeric.json experiments/assets/cognitive_traps_20261102_v2/language.json experiments/assets/cognitive_traps_20261102_v2/context.json experiments/assets/cognitive_traps_20261102_v2/probability.json --output results/cognitive_traps_20261102_preview --dry-run
```

실제 로컬 서버에는 이미 로드한 모델 ID를 넣는다.

```powershell
python scripts/evaluate_cognitive_traps_20261101.py --dataset experiments/assets/cognitive_traps_20261102_v2/numeric.json --model YOUR_LOADED_MODEL_ID --base-url http://127.0.0.1:1234/v1 --output results/cognitive_traps_20261102_numeric
```

서버의 thinking 설정, 모델 revision, 양자화, 채팅 템플릿은 별도로 기록한다. 기본 출력 상한 256토큰은 짧은 보기 답변용이며 추론 완결을 보장하지 않는다. 형식 오류·출력 잘림·통신 오류는 함정답과 분리해 보고한다. `--seed`는 문항 순서에만 적용된다.

## 사람 응답 채점

참가자가 채운 폼을 별도 CSV로 저장하고 참가자마다 다른 출력 디렉터리를 사용한다. 아래 `filled_form_01.csv`는 `response` 열에 A–D를 기입한 파일이다.

```powershell
python scripts/evaluate_cognitive_traps_20261101.py --dataset experiments/assets/cognitive_traps_20261102_v2/numeric.json experiments/assets/cognitive_traps_20261102_v2/language.json experiments/assets/cognitive_traps_20261102_v2/context.json experiments/assets/cognitive_traps_20261102_v2/probability.json --responses filled_form_01.csv --human-key experiments/assets/cognitive_traps_20261102_v2/private_key.csv --response-items-only --output results/cognitive_traps_20261102_human_p01
```

`--response-items-only`는 폼에 있는 12문항을 분모에 넣고 빈 응답도 미응답으로 남긴다. 사람용 전체 배정은 유형당 한 문항이므로 개별 참가자의 trap/clean 짝 지표는 계산되지 않는다. 조건별 비교는 여러 참가자와 폼을 모아 분석한다.

## 해석 범위

192행은 같은 상황의 네 조건을 포함한다. 유형당 네 상황은 같은 규칙의 적용 사례이며 192개의 독립 함정으로 세지 않는다. 기존 문항·새 상황·새 유형을 구분해 결과를 보고한다. 같은 규칙으로 만든 변형을 행 단위로 학습/평가 세트에 나누면 구조가 누출될 수 있다.

정답 계산과 대조 조건의 의미는 검수하지만, 새 문항의 실제 함정 유발률은 아직 측정하지 않았다. 초기 파일럿에서는 유형별 정답률·지정 함정답 선택률·기타 오류를 보고, clean 정답이 확보되는지 함께 확인한다. 연구 배경·측정상 주의점·문헌은 [v1 검토 문서](cognitive_trap_dataset_review_2026_11_01.md)에 정리되어 있다.

## 이번 확장의 검증 결과

- 기존·신규 생성기 및 실행기 관련 테스트 42개와 하위 검증 36개, lint 검사 통과.
- 생성기 `--check`로 23개 v2 산출물의 재생성 바이트와 해시 확인.
- v1의 10개 원본 산출물 해시 유지와 기존 96문항 사전 내용의 완전한 보존 확인.
- 192개 모델 입력을 호출 없이 내보내기 완료.
- 참가자 폼의 빈 응답 12개를 ‘미응답 12, 유효 답변 0’으로 채점하는 입출력 점검 완료.
- 추가된 24개 상황의 함정·반사실 문항을 별도 의미 검수하고 한국어 조사를 수정.

모델 호출·모델 다운로드·사람 대상 응답 수집은 하지 않았다. 위 검증은 데이터·프로그램 검증이며 실제 함정 유발 효과의 검증과 구분한다.
