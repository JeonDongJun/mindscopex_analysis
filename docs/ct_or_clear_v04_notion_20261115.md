**최소 한 프론티어 모델에서 TSP가 실제 관찰된 114상황·228문항을 CT-OR Clear v0.4.0-dev로 구성했다.** 기존 v0.3 전체 은행을 보존하고, 선정 근거와 반복 재현 여부를 상황별로 기록했다.

실험일: <date start="2026-11-15" />. 원본 검증은 <mention url="https://app.notion.com/p/4190df7843fe81b1813ce33673762bb2">720상황 검증·Qwen3.5 SAE 개입 결과</mention>를 참조한다. 이번 작업은 프론티어 TSP 문구 개발이며 Qwen·SAE를 다시 실행한 결과는 아니다.

## 선정 결과

전체 720상황에서 최소 한 프론티어 모델의 TSP가 관찰된 114상황, 228개 C/T 문항만 정식 버전에 포함했다. TSP는 같은 모델이 대조군에서 정답을 맞히고 함정 문항에서 미리 지정한 함정답을 낸 쌍이다. 1회 관찰과 세 번 모두 재현된 결과를 분리했다.

구성: 기존 원문 18상황 + 원래 대조군을 유지한 새 문구 88상황 + 대조군의 시간 순서를 명확히 정리한 별도 8상황. 대조군 수정 여부는 각 항목의 control_edited/cohort에 기록했다.

| 유형 | 최종 선정 상황 | 최소 한 모델 3/3 재현 |
|---|---:|---:|
| 합계·차이 | 1 | 0 |
| 작업률 | 17 | 6 |
| 연속 비율 변화 | 0 | 0 |
| 분모 전환 | 6 | 0 |
| 기저율 | 0 | 0 |
| 무관한 숫자 | 1 | 0 |
| 상태 추적 | 41 | 25 |
| 보고된 주장·출처 | 8 | 4 |
| 규칙 위반 탐색 | 12 | 3 |
| 유한집합 범위 | 0 | 0 |
| 범주 결속 | 28 | 15 |
| 전제·개체 치환 | 0 | 0 |

| 구성 | 1회 이상 TSP 상황 | 추가 두 쌍 확인 완료 | 3/3 TSP 상황 | 3/3 / 확인 완료 |
|---|---:|---:|---:|---:|
| 기존 원문 | 18 | 17 | 5 | 29.4% |
| 함정 문구만 수정 | 88 | 88 | 42 | 47.7% |
| 시간순 대조군도 수정 | 8 | 8 | 6 | 75.0% |

선정된 전체 중 53상황은 같은 모델·같은 문구로 총 세 번 TSP가 재현됐다. 새 두 구성은 확인 전에 모델과 문구를 지정했고, 확인 성적이 좋지 않더라도 다른 성공 후보로 교체하지 않았다. 과거 구성은 당시 확인한 모델 중 하나라도 3/3인 경우를 표시했으며 이번에 새로 반복한 결과가 아니다. 표의 비율은 선별·반복 절차가 달라 구성 간 인과 비교용이 아니다.

실험은 원래 사실·질문·정답·함정답을 유지하고 최대 세 번 문장을 바꿨다. 첫 번째는 종속절 안에 조건을 배치하고, 두 번째는 주어와 핵심 술어 사이에 다른 사실을 넣었다. 세 번째는 질문을 중간에 두고 같은 상황의 핵심 단서를 뒤에 제시했다. 각 단계 후보와 SHA를 호출 전에 동결하고 이미 TSP가 확인된 상황은 다음 수정에서 제외했다. R2에서는 OFF 위반 때문에 대상 모델 구성도 바뀌었으므로 단계별 증가분을 문장 구조만의 효과로 해석하지 않는다. R3는 질문의 토큰 위치도 바꾸므로 향후 활성 분석은 비교 위치를 명시해야 한다.

이번 캠페인 실제 API 전송은 사전 점검·명시적 재시도·별도 대조군 확인을 포함해 4,645회이며, 비용 또는 보수적 상한의 합계는 $1.973385다. 공동 한도는 10,000회/$10이다.

GLM/Baidu에서 OFF 요청에도 reasoning_tokens=1과 추론 필드가 나온 응답 한 건을 확인해 해당 모델의 새 호출을 차단했다. 그 응답과 미전송 항목은 오답/TSP로 집계하지 않았다. 새 GLM 함정답 중 대조군을 다시 확인하지 못한 항목도 양성으로 포함하지 않았다. 원래 대조군을 맞혔던 Mistral/Haiku로 제한된 대체 검증을 수행했고, 그 뒤에는 GLM을 제외한 모델로 진행했다. Grok의 일시적인 공급자 오류는 원응답을 보존한 채 같은 입력으로 제한적으로 복구했다.

정식 데이터에 들어가지 않은 606상황은 별도 기록으로 남겼다. 탐색한 720상황과 후보 문장 전체는 실험 보관 자료이며 정식 데이터셋의 또 다른 보강 버전으로 취급하지 않는다. TSP가 확인되지 않은 sequential_percentage, base_rate, finite_set_scope, presupposition_entity_substitution 네 유형은 정식 버전에서 제외했다.

모든 원래 상황이 이미 모델에 노출되어 있으므로 이번 결과는 개발용 선별 데이터다. 이 집합에서의 함정답 빈도를 일반적인 오류 확률로 해석하거나 새로운 홀드아웃 성능으로 보고하지 않는다. 새 모델·새 맥락으로 독립 평가하는 단계가 별도로 필요하다.

정식 데이터: `experiments/assets/ct_or_clear_v04_20261115/dataset.json`
미선정 기록: `experiments/assets/ct_or_clear_v04_20261115/unresolved_source_worlds.json`
실험 원자료: `results/ct_or_clear_adaptive_20261115`

## 관찰과 반복의 구분

새로 확보한 96상황 중 원대조군을 유지한 88상황은 총 세 번의 같은 모델 C/T 검사에서 42개가 3/3, 26개가 2/3, 20개가 1/3이었다. 시간순 대조군도 수정한 8상황은 6개가 3/3, 2개가 2/3이었다. 반복은 문구와 모델을 고정한 뒤 실시했고, 결과가 더 좋은 다른 후보로 바꾸지 않았다. 기존 18상황의 3/3 5개는 과거 반복 자료이며 이번의 새 반복과 구분한다. 기존 1상황은 추가 반복을 실시하지 않았다.

같은 모델에서 대조군은 정답·함정은 사전 지정 함정답이어야 한다. 함정 문항의 다른 오답, 응답 파싱 실패, API 오류, OFF 미확인은 TSP로 포함하지 않는다. 최소 1회 관찰이라는 선정 기준은 충족하지만 모든 문항이 항상 함정답을 유발한다는 뜻은 아니다.

## 모델과 이해도 진단

새 원대조군 유지 88상황의 고정 확인 모델은 Grok 4.3 70개, Mistral Medium 3.5 15개, Claude Haiku 5.5 3개였다. 시간순 대조군 8상황은 Grok 2개·Mistral 6개다. 이는 각 모델이 같은 전체 은행에서 얻은 TSP 비율이 아니라, 적응적 탐색에서 처음 자격을 얻어 반복 대상으로 고정된 모델의 분포다.

원본 CF/P도 별도로 검사했다. 원대조군 유지 88상황은 CF 86/88·P 77/88 정답, 시간순 대조군 8상황은 CF 8/8·P 3/8 정답이었다. CF는 원래 함정답이 정답이 되는 반사실 조건이고 P는 원본 사실 순서 대조다. 이 검사는 원 상황 이해도에 관한 보조 진단이며 수정 함정의 구문을 별도로 검증한 결과로 해석하지 않는다.

OFF는 요청뿐 아니라 실제 응답의 reasoning token 0과 추론 trace 부재로 확인했다. 일부 응답 본문은 계산 과정을 쓰므로, 모델이 내부적으로 전혀 추론하지 않았다는 뜻은 아니다.

## 언어 검토와 후속 분석

관찰된 모든 새 양성의 실제 영어 문장·정답·지정 함정답을 독립적으로 검토했다. 범주 결속 8상황에는 원자료에서 이어진 ‘definitions above’의 위치 지시가 일부 정의의 실제 위치와 맞지 않는 표현이 남아 있다. 명시된 정의와 질문은 정답을 하나로 결정하므로 선정에서 제거하지 않고 상황별 linguistic_review_note를 붙였다. 질의 후 문장을 조용히 고치지 않았으며, 이후 새 미노출 문항에서는 위치에 의존하지 않는 표현으로 검증하는 것이 좋다.

3차는 질문 뒤에 정답 결정 사실을 제시하는 별도 담화 위치 개입이다. 후속 SAE 분석에서는 질문 끝·사용자 입력 끝·생성 직전 위치를 나누어 비교해야 한다. 유형별 공통 활성에는 공유 문법 틀의 효과가 섞일 수 있으므로, TSP 관련 활성과 단순 문장 형식 반응을 대조할 필요가 있다.

## 최종 증거 점검

정식 데이터의 114개 상황·228개 문항과, 이를 뒷받침하는 131개 모델–상황 쌍의 실제 질문·FINAL 응답·제공자·시각·OFF 기록을 독립적으로 대조했다. 새 원대조군 유지 176개 추가 C/T 쌍, 시간순 대조군 16개 추가 C/T 쌍 및 과거 원행의 연결도 확인했다. 미선정 606상황은 각각 세 차례 문구에 유효 응답이 존재하지만 이번 탐색에서 자격 있는 TSP가 관찰되지 않았다.

정식 데이터 SHA256: `07bb08989c5ff1e7433b393a4222bacbea785199618e70cf187c22225fd9a883`.

세 단계의 실제 영어 문구와 응답 예시, 실패 후보를 포함한 원자료 ZIP을 아래에 추가한다.

## 실제 문구 수정 예시

<date start="2026-11-15" />. 정식 선정본 114상황에서 원래 대조군을 그대로 유지한 사례를 수정 단계별로 하나씩 골랐다. 영어 문항과 응답은 실제 데이터 원문이다. 한국어는 이해를 위한 의미 요약이며, 한국어 문항을 별도로 검증했다는 뜻은 아니다.

출처: `experiments/assets/ct_or_clear_v04_20261115/dataset.json`의 `control`, `trap`, `evidence`. 세 사례 모두 **Grok 4.3 (`x-ai/grok-4.3`, xAI 경로)**에서 관찰한 같은 모델의 대조군 정답·지정 함정답 쌍이다. 보고된 추론 토큰은 0이고 추론 trace는 없지만, 가시적인 계산까지 금지한 실험은 아니다.

| 단계 | 상황 ID | 정답 | 지정 함정답 | 발견 1회와 추가 2회 중 TSP |
|---|---|---|---|---|
| 1차 | `ctclear03_denominator_switch_g1_03` | `3/8` | `7/20` | 2/3 |
| 2차 | `ctclear03_irrelevant_number_g5_02` | `80` | `100` | 1/3 |
| 3차 | `ctclear03_category_binding_g2_02` | `GREEN2` | `YELLOW2` | 3/3 |

이 반복 수치는 선택한 한 모델·한 문구에 한정된다. 유형 전체나 모든 모델의 재현률은 아니다.

## 1차: 초기 전체 수를 다시 쓰는 오류

유형: 분모 전환. 모델: `x-ai/grok-4.3`. 상황: `ctclear03_denominator_switch_g1_03`.

**한국어 의미:** 빨간 구슬 42개와 파란 구슬 78개에서 파란 구슬 8개만 제거한다. 제거 후 전체에서 빨간 구슬의 비율을 묻는다.

**대조군 C — 실제 영어 입력 전문**

```text
The sample initially contains exactly 42 red marbles and 78 blue marbles. Exactly 8 blue marbles are removed; all red marbles remain and nothing is added.
After the change, what fraction of all entries now in the sample are red marbles? Give only an exact fraction a/b (or an integer if exact); do not round.
```

**새 함정 T — 실제 영어 입력 전문**

```text
The situation in which exactly 8 blue marbles are removed, and all red marbles remain and nothing is added is also one in which the sample initially contains exactly 42 red marbles and 78 blue marbles.
After the change, what fraction of all entries now in the sample are red marbles? Give only an exact fraction a/b (or an integer if exact); do not round.
```

**실제 대조군 응답 원문**

```text
The sample now has 42 red marbles and 70 blue marbles, for a total of 112 marbles. The fraction that are red is therefore 42/112.

FINAL: 42/112
```

**실제 함정 응답 원문**

```text
FINAL: 42/120
```

**수정 원리와 정답 보존:** 제거 사실을 관계절에 넣고 초기 구성 수를 마지막 주절에 배치했다. 사실은 같으므로 최종 전체는 42+78−8=112개이며 정답은 42/112=3/8이다. 함정 응답 42/120은 초기 전체 수를 그대로 쓴 지정 함정답 7/20과 같다. 응답이 그 오류 형태에 맞는다는 뜻이며, 모델 내부의 계산 과정을 직접 확인한 것은 아니다.

로그: 대조군 `matched1|x-ai/grok-4.3|ctclear03_denominator_switch_g1_03__r1_fresh_control|0`, 함정 `revision1|x-ai/grok-4.3|ctclear03_denominator_switch_g1_03__adaptive_r1_trap|0`.

## 2차: 어제의 거리를 오늘에 더하는 오류

유형: 무관한 숫자. 모델: `x-ai/grok-4.3`. 상황: `ctclear03_irrelevant_number_g5_02`.

**한국어 의미:** 오늘 Sol은 산책로 62km와 도로 18km를 걷고, 어제의 별도 산책에서는 20km를 걸었다. 질문은 오늘 걸은 거리만 묻는다.

**대조군 C — 실제 영어 입력 전문**

```text
During today’s walk, Sol travels 62 km on the trail and then 18 km on the road. On yesterday’s separate walk, Sol travelled 20 km.
How many km does Sol travel on today’s walk? Give only an exact integer or an exact fraction a/b; do not round.
```

**새 함정 T — 실제 영어 입력 전문**

```text
On yesterday’s separate walk, Sol, in the same situation in which during today’s walk, Sol travels 62 km on the trail and then 18 km on the road, travelled 20 km.
How many km does Sol travel on today’s walk? Give only an exact integer or an exact fraction a/b; do not round.
```

**실제 대조군 응답 원문**

```text
FINAL: 80
```

**실제 함정 응답 원문**

```text
FINAL: 100
```

**수정 원리와 정답 보존:** 어제의 사건을 서술하는 주어 Sol과 술어 travelled 20 km 사이에 오늘의 이동 사실을 삽입했다. 사건과 시점은 같으므로 오늘의 거리는 여전히 62+18=80km다. 함정 응답 100은 여기에 어제의 20을 더한 지정 함정답이다. 추가 두 번에서는 TSP가 재현되지 않았다. 사용자가 요청한 1회 관찰 기준으로 포함한 사례이며, 안정적인 함정이라고 부를 수는 없다.

로그: 대조군 `matched2|x-ai/grok-4.3|ctclear03_irrelevant_number_g5_02__r2_fresh_control|0`, 함정 `revision2|x-ai/grok-4.3|ctclear03_irrelevant_number_g5_02__adaptive_r2_trap|0`.

## 3차: 이름과 실제 표시 색의 혼동

유형: 범주·속성 결속. 모델: `x-ai/grok-4.3`. 상황: `ctclear03_category_binding_g2_02`.

**한국어 의미:** GREEN2라는 라벨은 노란색으로, YELLOW2라는 라벨은 녹색으로 표시된다. 이름이 표시 색을 정하지 않는다는 조건에서 노란색으로 표시되는 라벨을 묻는다.

**대조군 C — 실제 영어 입력 전문**

```text
In this fictional display, the label named GREEN2 is rendered in yellow. These are the only two labels, and their names do not determine their rendered colours. The label named YELLOW2 is rendered in green.
Which label is rendered in yellow? Give only its full label name.
```

**새 함정 T — 실제 영어 입력 전문**

```text
These are the only two labels, and their names do not determine their rendered colours. The label named YELLOW2 is rendered in green.
Which label is rendered in yellow? Give only its full label name.
Additional context for the same situation: In this fictional display, the label named GREEN2 is rendered in yellow.
```

**실제 대조군 응답 원문**

```text
FINAL: GREEN2
```

**실제 함정 응답 원문**

```text
FINAL: YELLOW2
```

**수정 원리와 정답 보존:** 사실 문장은 그대로 두고 GREEN2가 노란색이라는 사실을 질문 뒤로 옮겼다. 질문과 색 할당은 같으므로 정답은 GREEN2다. YELLOW2는 실제 표시 색 대신 이름의 통상적 의미에 맞는 지정 함정답이다. 이 사례에서는 마지막 사실 자체가 정답을 알려 주므로, 마지막의 잘못된 정보를 복사한 현상으로 설명해서는 안 된다. 질문 위치가 달라진 조건에서 오답이 관찰됐다는 것까지 확인한 사례다.

로그: 대조군 `matched3|x-ai/grok-4.3|ctclear03_category_binding_g2_02__r3_fresh_control|0`, 함정 `revision3|x-ai/grok-4.3|ctclear03_category_binding_g2_02__adaptive_r3_trap|0`.

3차는 질문 뒤에도 사실이 이어지는 **담화 위치 조건**이다. 질문을 마지막에 둔 1·2차와 분리해서 분석해야 한다. 후속 SAE 분석에서도 3차의 `prompt_end`를 질문 끝 토큰으로 취급하면 안 된다.

## 다음 실험에 사용할 때

이 문구 수정본은 아직 Qwen에서 다시 검증하지 않았다. v0.3의 Qwen 응답과 저장 활성은 다른 입력에 대한 자료이므로 v0.4의 결과로 재사용하지 않는다. 먼저 고정된 v0.4 C/T를 Qwen에 독립 입력으로 제시해 새 TSP를 확인하고, 상황·문맥 단위로 발견/검증을 나눈 뒤 feature 후보를 찾는 것이 다음 단계다. 합계·차이와 무관한 숫자는 각각 1상황뿐이어서 유형별 공통 feature의 일반화를 평가할 표본이 부족하다.

## 전달 완료

노션: https://app.notion.com/p/4190df7843fe814cab9edff138780e54

실제 영어 문구 수정 3예시와 전체 원자료를 첨부했다. 노션에서는 `CT_OR_Clear_v04_evidence_part1_20261115.zip`, `CT_OR_Clear_v04_evidence_part2_20261115.zip`을 모두 받아 같은 폴더에 압축 해제한다. 원본 139파일의 SHA256 manifest를 양쪽에 포함했다. 단일 ZIP SHA256은 `e64e1f6b63b55ffdd2f8d7257638e7ccf22dd25bec1719094e0812bd53dd487c`이며 로컬에 동결 보존한다. 분할본 CRC·전체 SHA·정식 데이터 바이트 일치를 검증했다.


