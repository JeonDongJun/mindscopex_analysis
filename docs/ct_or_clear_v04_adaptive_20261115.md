# CT-OR Clear v0.4.0-dev — frontier-qualified dataset

전체 720상황에서 최소 한 프론티어 모델의 TSP가 관찰된 114상황, 228개 C/T 문항만 정식 버전에 포함했다. TSP는 같은 모델이 대조군에서 정답을 맞히고 함정 문항에서 미리 지정한 함정답을 낸 쌍이다. 1회 관찰과 세 번 모두 재현된 결과를 분리했다.

구성: 기존 원문 18상황 + 원래 대조군을 유지한 새 문구 88상황 + 대조군의 시간 순서를 명확히 정리한 별도 8상황. 대조군 수정 여부는 각 항목의 control_edited/cohort에 기록했다.

| 유형 | 최종 선정 상황 | 최소 한 모델 3/3 재현 |
|---|---:|---:|
| sum_difference | 1 | 0 |
| work_rate | 17 | 6 |
| sequential_percentage | 0 | 0 |
| denominator_switch | 6 | 0 |
| base_rate | 0 | 0 |
| irrelevant_number | 1 | 0 |
| state_tracking | 41 | 25 |
| reported_claim | 8 | 4 |
| rule_violation_search | 12 | 3 |
| finite_set_scope | 0 | 0 |
| category_binding | 28 | 15 |
| presupposition_entity_substitution | 0 | 0 |

| 구성 | 1회 이상 TSP 상황 | 추가 두 쌍 확인 완료 | 3/3 TSP 상황 | 3/3 / 확인 완료 |
|---|---:|---:|---:|---:|
| historical_original_control | 18 | 17 | 5 | 29.4% |
| new_original_control | 88 | 88 | 42 | 47.7% |
| new_edited_chronological_control | 8 | 8 | 6 | 75.0% |

선정된 전체 중 53상황은 같은 모델·같은 문구로 총 세 번 TSP가 재현됐다. 새 두 구성은 확인 전에 모델과 문구를 지정했고, 확인 성적이 좋지 않더라도 다른 성공 후보로 교체하지 않았다. 과거 구성은 당시 확인한 모델 중 하나라도 3/3인 경우를 표시했으며 이번에 새로 반복한 결과가 아니다. 표의 비율은 선별·반복 절차가 달라 구성 간 인과 비교용이 아니다.

실험은 원래 사실·질문·정답·함정답을 유지하고 최대 세 번 문장을 바꿨다. 첫 번째는 종속절 안에 조건을 배치하고, 두 번째는 주어와 핵심 술어 사이에 다른 사실을 넣었다. 세 번째는 질문을 중간에 두고 같은 상황의 핵심 단서를 뒤에 제시했다. 각 단계 후보와 SHA를 호출 전에 동결하고 이미 TSP가 확인된 상황은 다음 수정에서 제외했다. R2에서는 OFF 위반 때문에 대상 모델 구성도 바뀌었으므로 단계별 증가분을 문장 구조만의 효과로 해석하지 않는다. R3는 질문의 토큰 위치도 바꾸므로 향후 활성 분석은 비교 위치를 명시해야 한다.

이번 캠페인 실제 API 전송은 사전 점검·명시적 재시도·별도 대조군 확인을 포함해 4,645회이며, 비용 또는 보수적 상한의 합계는 $1.973385다. 공동 한도는 10,000회/$10이다.

GLM/Baidu에서 OFF 요청에도 reasoning_tokens=1과 추론 필드가 나온 응답 한 건을 확인해 해당 모델의 새 호출을 차단했다. 그 응답과 미전송 항목은 오답/TSP로 집계하지 않았다. 새 GLM 함정답 중 대조군을 다시 확인하지 못한 항목도 양성으로 포함하지 않았다. 원래 대조군을 맞혔던 Mistral/Haiku로 제한된 대체 검증을 수행했고, 그 뒤에는 GLM을 제외한 모델로 진행했다. Grok의 일시적인 공급자 오류는 원응답을 보존한 채 같은 입력으로 제한적으로 복구했다.

정식 데이터에 들어가지 않은 606상황은 별도 기록으로 남겼다. 탐색한 720상황과 후보 문장 전체는 실험 보관 자료이며 정식 데이터셋의 또 다른 보강 버전으로 취급하지 않는다. TSP가 확인되지 않은 sequential_percentage, base_rate, finite_set_scope, presupposition_entity_substitution 네 유형은 정식 버전에서 제외했다.

모든 원래 상황이 이미 모델에 노출되어 있으므로 이번 결과는 개발용 선별 데이터다. 이 집합에서의 함정답 빈도를 일반적인 오류 확률로 해석하거나 새로운 홀드아웃 성능으로 보고하지 않는다. 새 모델·새 맥락으로 독립 평가하는 단계가 별도로 필요하다.

정식 데이터: `experiments/assets/ct_or_clear_v04_20261115/dataset.json`
미선정 기록: `experiments/assets/ct_or_clear_v04_20261115/unresolved_source_worlds.json`
실험 원자료: `results/ct_or_clear_adaptive_20261115`
