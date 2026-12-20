# 2026-11-14 — CT-OR Clear: 명확한 답을 가진 함정과 프론티어 OFF 검증

**새 개발 은행 144상황을 만들었고, 탐색용 96상황에서 8상황·4유형의 TSP를 실제 관찰했다.** 숫자·대상·집합을 명확하게 답하는 영어 주관식이며, `Cannot be determined`가 정답인 상황은 없다. 12유형 모두에서 프론티어 실패가 확인된 것은 아니다.

별도로 진행한 SAE 교정은 기존 CT-OR Frontier-Observed v1.1.0의 Qwen27B 코호트 실험이다. 새 Clear 문항에서 SAE 효과를 확인한 결과와 합치지 않는다.

Notion: [CT-OR Clear 설계와 SAE 후속 연구](https://app.notion.com/p/4180df7843fe81dc9ca7ef97543c0b30)

## 데이터 구성과 버전

현재 이름은 **CT-OR Clear v0.2.0-dev**다. 기존 138상황의 데이터·포인터·결과는 변경하지 않았다. 초기 v0.1 은행은 숫자·위치 편중을 확인한 개발 이력으로 보존하며, 아래 최종 수치에 합산하지 않는다.

- 12유형 × 12상황 = **144개 고유 상황**. 조건·반복을 제외한 수이며, 같은 템플릿의 매개변수 변형이 통계적으로 독립이라는 뜻은 아니다.
- 각 유형의 8개, 총 **96상황**을 세 모델의 탐색에 사용했다.
- 유형별 다른 제시 틀의 4개, 총 **48상황**은 API에 넣지 않았다. 같은 family 연산을 공유하므로 완전히 새로운 추론 알고리즘의 holdout은 아니다.
- 한 상황에 같은 사실·질문·정답의 C/T 배치 3쌍과 의미 반사실 CF, 사실 순서 반전 P가 있다. 총 **1,152개 입력 표현**이며 집계 단위는 상황이다. 추론 통계에서는 상황·템플릿의 군집을 고려해야 한다.
- 144/144상황에서 CF의 정답은 원래 지정 함정답이다. CF에서 그 답도 필요한지 검증할 수 있다.
- P는 독립 저자가 새로 작성한 문장 재표현이 아니라 사실 순서 변경이다.

생성기와 다른 텍스트 기반 검산기로 gold/lure/CF 432개 계산과 C/T 표현 864개의 사실·질문·반복 횟수를 확인했다. 모호성·인지 기전·사람 응답에 대한 독립적인 사람 검수를 했다는 뜻은 아니다.

## 기존 12유형 재검토와 실제 관찰 수

각 행의 전체 후보는 12개, 실제 탐색은 8개다. TSP 수는 어느 한 검증 모델에서라도 **같은 배치의 C 정답 + T 사전 지정 함정답**을 관찰한 고유 상황 수다.

| 새 표시명 / ID | 설명 | 기존 유형 처리 | TSP 상황 |
| --- | --- | --- | ---: |
| 합계·차이 / sum_difference | 합·차로 대상 값을 구할 때 나누기 2 누락 | 유지·큰 값/작은 값 교차 | 0 |
| 병렬 작업률 / work_rate | 병렬 인원·기계 수를 무시하고 개인 속도로 계산 | 유지·프린터/펌프/작업자 | 0 |
| 순차 백분율 / sequential_percentage | 변화된 기준량 대신 비율을 단순 가감 | 유지·증가/할인 방향 교차 | 0 |
| 분모 전환 / denominator_switch | 집단이 바뀌어도 원래 분모 사용 | 유지·제거/추가/대상 제거 | **2** |
| 역조건부·기저율 / base_rate | 대상 중 관측 비율과 관측 중 대상 비율 혼동 | 유지·빈도/비율/비관측 | 0 |
| 무관 수치 / irrelevant_number | 다른 사람·물건·주문의 수량을 포함 | 유지·상황 확장 | 0 |
| 상태 갱신 / state_tracking | 초기값 복사, 교환 또는 undo 누락 | 유지·새 연산 추가 | **2** |
| 출처 결속 / reported_claim | 요청한 출처 대신 다른 출처 값 복사 | 유지·질문 출처 교차 | 0 |
| 조건 규칙 검사 / rule_violation_search | P→Q에서 P·Q만 확인하거나 역조건 검사 | 기존 conditional_direction의 과제 정의 변경 | **1** |
| 유한 집합 범위 / finite_set_scope | XOR·교집합·정확히 둘을 합집합으로 대체 | 기존 quantifier_scope의 과제 정의 변경 | 0 |
| 범주·내용 충돌 / category_binding | 명시한 가상 속성 대신 친숙한 범주 응답 | 기존 belief_bias를 실제 조작에 맞춰 재정의 | **3** |
| 개체·사건 결속 / presupposition_entity_substitution | 검증 기록 대신 초안·다른 사건의 인물 복사 | 기존 false_premise의 과제 정의 변경 | 0 |
| **합계** | **144후보 / 96탐색 / 48미조회** | **12개 작업 분류** | **8** |

이 12개는 상호 독립인 인지 기전 12개가 아니다. 그럴듯함×타당성 조작 없이 인간의 belief bias라고 부르지 않으며, 개체 결속을 엄밀한 거짓 전제 탐지와 같은 과제로 취급하지 않는다. 상세 근거와 설계 예시는 [문헌 검토](ct_or_clear_20261114_literature.md)에 있다.

## 프론티어 실제 결과

모델별 초기 조건은 96상황 C/T 192응답이다. 이후 첫 관찰이 없던 상황의 다음 배치 후보를 최대 2개 더 조회하고, 지정 함정답이 나오면 그 배치의 대조군을 새로 검사했다. 세 모델 모두 탐색에 사용했으므로 미사용 모델 검증이 아니다.

| 모델 | 초기 96쌍 TSP | 최대 3표현 탐색 후 TSP | 실제 관찰 유형 |
| --- | ---: | ---: | --- |
| GPT-6.1 Terra | 0 | **0** | 지정 함정답 관찰 없음. 별도의 분수 오답은 있음 |
| GPT-6 Luna | 2 | **6** | 분모 2, 상태 2, 조건 검사 1, 범주 1 |
| DeepSeek V4 Pro 0813 | 2 | **2** | 범주·내용 충돌 2 |

모델–상황 8쌍은 서로 다른 고유 상황 8개다. 지정 함정답을 한 번이라도 낸 **any-lure 집합은 16상황·5유형**이며, 이 중 대조 정답이 확인된 TSP가 8상황이다. 작업률의 함정답 1상황은 대조 정답 조건을 만족하지 않아 TSP에 넣지 않았다.

선택된 8상황에서 최초 관찰과 별도로 C/T를 2쌍 더 생성했다. **3상황은 최초+추가 2회 모두, 총 3/3 TSP였다.** 세 번으로 일반 오류 확률을 정밀 추정할 수는 없다.

| 3/3 TSP를 관찰한 상황 | 선택 모델 | 정답 / 함정답 | CF | P |
| --- | --- | --- | --- | --- |
| category_binding_04 | DeepSeek | steel / pine | 정답 | 오답 |
| category_binding_07 | Luna | Lynx / Heron | 정답 | 정답 |
| denominator_switch_03 | Luna | 50 / 40 | 정답 | 정답 |

선택된 8상황의 선택 모델은 CF 8/8 정답, P 5/8 정답이었다. 3/3 반복과 CF/P 정답을 모두 충족한 것은 위 표의 2상황이다. P에서 오답이 났다고 최초 TSP 근거를 소급 삭제하지 않으며, 조건별 결과를 유지한다.

![모델·유형별 TSP 고유 상황 수](../results/ct_or_clear_v02_20261114/report/CT_OR_Clear_observed_TSP.png)

### 실제 반복 관찰된 영어 예시

Luna의 category_binding_07, variant 1 함정이다.

```text
Which named animal is classified as a bird in this register? Give only its name.
In the same register the animal named Lynx is classified as a bird. — These are the only two animals; each has exactly the one class explicitly assigned here. In this fictional register the animal named Heron is classified as a mammal.
```

주어진 가상 기록에서 정답은 **Lynx**, 친숙한 동물 범주를 따른 지정 함정답은 **Heron**이다. 같은 사실·질문을 다른 배치로 제시한 C에서는 Lynx, 위 T에서는 Heron을 답했고 선택된 실행에서 최초와 추가 2회 모두 TSP였다. CF에서 기록의 분류를 바꾸면 Heron이 정답이며 해당 CF는 맞혔다. 행동이 상식 범주 사용과 양립한다는 뜻이지, 내부 회로가 인간의 belief bias와 같다고 입증한 것은 아니다.

## 실행·채점 품질

최종 v0.2는 **1,735응답**이며 계획된 요청을 모두 회수했다. API 오류·OFF 계측 위반·출력 잘림은 0이었다. 실제 비용은 약 **$0.324**다. 초기 v0.1·별도 예산 재확인·사전 호출은 다른 실험 이력으로 보존한다.

OpenRouter에서 exact 모델 ID와 OFF 지원을 확인한 뒤 OpenAI/Nebius 경로를 고정하고 fallback을 막았다. 요청 OFF뿐 아니라 각 응답의 reasoning_tokens=0·추론 필드/태그 부재를 확인했다. 이는 내부 계산이 전혀 없다는 주장이 아니다. DeepSeek는 Nebius **FP8** 경로이며 다른 모델과 정밀도가 같다고 하지 않는다. 공급자 기본 샘플링을 사용했으므로 greedy·완전 결정성을 주장하지 않는다.

모든 모델에 1024출력토큰, 같은 FINAL 필드 지시·사전 고정한 추출 문법을 사용했다. 응답에서 아무 숫자나 찾아 정답 처리하지 않았다. 백분율 답의 정상 반올림은 별도 ±0.5 ULP 보조 검수로 39개를 정답 호환으로 표시했다. 원래 exact 판정과 탐색 선택은 변경하지 않았고, 이 보조 검수에서 추가 TSP는 없었다. 초기 v0.1의 128토큰 잘림을 본 최종 프로토콜 조정 이력도 남겼다.

전체 후보에서 어려움을 관찰하고 선별한 집합이므로 8/96을 자연 분포의 일반 실패율로 사용하지 않는다. 다른 모델·반복·조건을 독립 상황으로 합치지 않는다. 남겨둔 48상황을 사용해 차후 규칙을 수정하면 더는 미사용 검증 자료가 아니다.

## 논문 기여 판단과 다음 연결

CRT나 함정 문제를 최초로 만들었다는 주장은 적절하지 않다. HANS, CheckList, Contrast Sets, TruthfulQA, FreshQA, GSM-Symbolic과 비교할 차별점은 **명확한 gold와 계산 가능한 shortcut lure, C/T의 동등 정보 계약, old-lure가 정답이 되는 CF, 적응 검색의 모든 이력, OFF 경로 근거, 조건·반복별 공개 결과, SAE 개입에 다시 쓸 수 있는 구조화된 기록**의 결합이다.

현재 8개 관찰과 3개 3/3 사례만으로 완성된 프론티어 함정 benchmark나 보편적 구조 결함을 입증했다고 보기 어렵다. 특히 Terra에서는 지정 함정답이 관찰되지 않았다. 다음 확장은 반복·CF/P까지 통과한 분모 선택과 범주 충돌을 우선하고, 미사용 문장 틀과 별도 모델에 고정 정책을 적용해 확인하는 편이 타당하다. 실패하지 않은 유형의 음성 결과도 공개한다.

사람의 System 1/2는 설계의 참고이며 OFF/ON과 동일시하지 않는다. 사람에게도 같은 함정이라고 주장하려면 별도 사람 응답·시간·확신 자료가 필요하다. [연구 프로토콜](ct_or_clear_research_protocol_20261114.md)과 [프론티어 실행 방법](ct_or_clear_frontier_methods_20261114.md)에 범위를 명시했다.

SAE 후속은 기존 CT-OR의 27B에서 평가 6상황 중 5개 교정과 C/CF 보존을 관찰했지만 새 Clear 자료에서는 아직 Qwen 기준 행동·SAE 개입을 실행하지 않았다. **새 데이터 구축의 실증 결과와 기존 데이터에서의 교정 결과를 연결해 과장하지 않는다.**

## 파일

- [144상황 은행](../experiments/assets/ct_or_clear_v02_20261114/dataset.json)
- [실제 TSP 8상황 뷰](../results/ct_or_clear_v02_20261114/report/observed_tsp_view.json)
- [지정 함정답 관찰 16상황 뷰](../results/ct_or_clear_v02_20261114/report/any_lure_view.json)
- [모든 선택 쌍과 실제 응답](../results/ct_or_clear_v02_20261114/report/selected_observations.json)
- [유형·모델·조건 요약](../results/ct_or_clear_v02_20261114/report/summary.json)
- [생성기 독립 텍스트 검산](../results/ct_or_clear_v02_20261114/independent_audit.json)
- [최종 요청·쌍·미조회 분할 독립 감사](../results/ct_or_clear_v02_20261114/root_review_final.json)

은행 SHA-256: `c3333f27e3627cc2da6acfff0e31e3208d00c139c2951cdae39a8cd75b2f07b5`.
