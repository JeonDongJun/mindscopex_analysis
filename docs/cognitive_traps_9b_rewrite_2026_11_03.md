# CT-OR-9B-RW v1: 영어 함정 표현의 적응형 강화

기존 9B가 대조군을 맞힌 발견용 175개 상황에서 문장 표현을 바꾸고, 실제 응답을 보며 세 차례 수정했다. 원래 대조군 정답 + 지정 함정답은 68개 상황에서 관찰됐다. 표현을 맞춘 대조군과 중립 안내 문구까지 확인하면 29개가 남았다. 이 29개는 모두 질문이 앞에 있는 형태였고, 질문을 끝으로 옮긴 경우와 그 중립 안내 문구 변형까지 함정답이 유지된 것은 4개였다. 따라서 68개를 모두 분석에 적합한 확정 문항으로 취급하지 않는다.

이번 자료의 이름은 **CT-OR-9B-RW v1**이다. 기존 CT-OR v2-30의 영어/한국어 원본, 원래 네 조건, 이전 2B·9B 결과는 그대로 보존했다. 새 자료는 9B 응답을 보며 고른 **발견용 파생 자료**다. 사람이나 다른 모델, 새 상황에서의 일반화 성능을 측정한 결과는 아니다.

## 단위와 산출물

분석 단위는 **기본 상황**이다. 전체 원본은 360상황 × 4조건 = 언어별 1,440입력이다. 이번에는 원본의 `feature_discovery` 분할에서 이전 9B가 `clean`을 맞힌 **175상황**만 사용했다. 전체 360상황에서 대조군을 맞힌 모든 상황을 사용한 것은 아니다. 검증/테스트 분할은 조회하거나 수정하지 않았다.

| 파일 | 구성과 용도 |
| --- | --- |
| [대화형 보고서](../results/cognitive_traps_9b_rewrite_20261103/report/report.html) | 유형 → 상황 → 네 역할 및 8번의 실제 시도, 실패, 추가 검증을 펼쳐서 확인 |
| [전체 선별 문항](../results/cognitive_traps_9b_rewrite_20261103/report/selected_all_cases.json) | 175상황 × 4역할 = 700입력, 실패 사례 포함 |
| [확정 발견용 묶음](../results/cognitive_traps_9b_rewrite_20261103/report/confirmed_pairs.json) | 29상황 × 4역할 = 116입력. 질문 위치 일반화는 별도 확인 필요 |
| [질문 위치 추가 검증 통과 묶음](../results/cognitive_traps_9b_rewrite_20261103/report/position_robust_pairs.json) | 4상황 × 7역할 = 28입력. 같은 문단 표현의 질문 앞/뒤 및 중립 안내 문구에서 함정답 유지 |
| [전체 탐색 이력](../results/cognitive_traps_9b_rewrite_20261103/report/search_trace.csv) | 1,400시도의 실제 부모, 수정 연산, 응답, 판정, 의미 적격 여부 |
| [추가 검증 상황별 결과](../results/cognitive_traps_9b_rewrite_20261103/report/position_ablation_worlds.csv) | 29상황에 대한 위치/레이아웃 검증 결과와 실제 답 |
| [의미 기준 제외 목록](../results/cognitive_traps_9b_rewrite_20261103/report/semantic_exclusions.csv) | 제외한 25시도와 이유. 원문·응답은 삭제하지 않음 |
| [기계 판독 요약](../results/cognitive_traps_9b_rewrite_20261103/report/summary.json) | 단계별 수치, 추가 검증 결과, 모델 receipt 해시 |
| [원문·토큰 ID·실행 증거](../results/cognitive_traps_9b_rewrite_20261103/all_9b_rewrite_and_ablation_raw.zip) | 실제 새 응답 2,362개, 입력, 실행 소스, SHA-256 manifest |

파생 문항의 `evaluation_result`에 실제 답과 판정, 원시 응답의 위치를 연결했다. `confirmed_inputs.jsonl`은 질문과 공통 시스템 메시지만 포함하며 정답/함정답/채점 정보는 모델에 전달하지 않는다.

## 문헌에서 가져온 설계 방향

| 참고 연구 | 이 실험에 적용한 부분 | 해석 범위 |
| --- | --- | --- |
| [Chen et al., 2024, Premise Order Matters](https://proceedings.mlr.press/v235/chen24i.html) | 사실 내용은 유지하면서 독립 전제의 순서, 질문 위치, 질문과 제약의 거리를 변경 | 교환 사건의 시간 순서와 순차 할인 순서는 유지. 문헌의 모든 실험을 재현한 것은 아님 |
| [Shi et al., 2023, GSM-IC](https://proceedings.mlr.press/v202/shi23a.html) | 관련 단어/숫자를 포함한 방해 정보가 주의를 끄는 방식에 착안해, 이미 있는 방해 사실을 명시적으로 재진술 | 새 사건이나 수치를 추가하지 않은 변형. GSM-IC의 무관 정보 추가를 그대로 복제하지 않음 |
| [McCoy et al., 2019, HANS](https://aclanthology.org/P19-1334/) | 같은 단어를 공유하는 문장에서도 역할과 포함 방향을 구분해야 하도록 범주 표현, 수동태, 관계절을 사용 | 어휘 중복 휴리스틱에 관한 설계 참고. 이 9B가 해당 휴리스틱을 사용한다는 기제 증거는 아님 |
| [Jia & Liang, 2017, Adversarial Reading Comprehension](https://aclanthology.org/D17-1215/) | 정답을 유지하면서 표면 표현으로 오류를 유도하는 대조 구성 | 원래 정답/오라클과 사실 출처를 보존하는 설계 원칙에 적용 |
| [Hanna & Mueller, 2025, Incremental Sentence Processing](https://aclanthology.org/2025.naacl-long.164/) | 점진적 문장 처리와 SAE 분석을 연결한 후속 연구의 배경 | 이번에는 진짜 garden-path 실험이나 SAE 분석을 수행하지 않음 |

실제 연산은 여섯 가지다. 매 단계에서 한 연산을 추가하고, 이전의 실제 응답에 따라 다음 수정의 부모를 정했다.

1. `role_scope_rephrase`: 수동태·관계절·범주 포함 표현으로 역할/방향을 다시 표현한다.
2. `parenthetical_demotion`: 정답에 필요한 전제를 괄호 안에 둔다. 전제를 삭제하지 않는다.
3. `late_question_restriction`: 질문에서 대상·행위자·분모 등의 제한을 뒤에 배치한다. 기저율 유형의 부정확한 변형은 아래 기준으로 제외했다.
4. `redundant_distractor`: `Restating the same fact:`로 이미 있는 방해 사실을 한 번 더 제시한다.
5. `question_first`: 질문을 사실들 앞에 둔다. 한 입력에는 여전히 한 문제만 있다.
6. `safe_record_order`: 의존관계를 보존하는 범위에서 독립 사실의 순서를 바꾼다.

영어 질문/사실과 수치, 정답의 동일성을 점검했지만, 표면 표현이 같은 난이도라는 뜻은 아니다. 사람에게 헷갈리는 정도는 별도 실험이 필요하다.

## 실제 실행과 수정 이력

모델은 이전 실험과 같은 **Qwen/Qwen3.5-9B**, revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`다. L4, BF16 비양자화, SDPA, greedy, batch 1, seed 42, native reasoning OFF, 출력 최대 64토큰을 유지했다. 가중치/토크나이저/패키지/모델 receipt를 대조했고 이전 receipt SHA와 일치했다. 추론 기록 대신 최종 짧은 답만 받았다.

각 입력은 독립적인 시스템 메시지 + 사용자 질문이다. 다른 문제, 이전 답, 정답, 함정답, 피드백을 문맥에 넣지 않았다. 이번에는 2B, reasoning ON, SAE 활성화 수집을 실행하지 않았다.

| 단계 | 실제 생성 | 의미 적격 | 해당 회차에서 함정답을 낸 상황 | 누적 상황 |
| --- | ---: | ---: | ---: | ---: |
| 원래 대조군 새 확인 | 175 | 175 | 해당 없음 | 대조군 정답 175 |
| 1회차: 세 표현 후보 | 525 | 518 | 21 | 21 |
| 2회차: 선택한 부모에 세 수정 | 525 | 518 | 60 | 60 |
| 3회차: 선택한 부모에 두 수정 | 350 | 339 | 61 | 68 |
| 선별 후보 네 역할 검증 | 700 | 700 | 아래 참조 | 아래 참조 |
| 사후 질문 위치/레이아웃 검증 | 87 | 87 | 아래 참조 | 아래 참조 |

총 **2,362회** 새 응답이다. 탐색 단계 1,400시도 중 적격 1,375시도를 집계했다. 원래 대조군 175개는 이전 실험과 프롬프트 및 생성 토큰 ID까지 모두 재현됐다. 선별 후보의 재실행 175개도 탐색 당시 생성 토큰 ID를 모두 재현했다. 출력 점수 기록을 추가했으나 해당 동일 입력의 greedy 답은 달라지지 않았다.

부모 선정은 실제 `lure`를 우선하고, 그다음 다른 오답, 판정 유보, 정답 순이다. 같은 등급의 후보를 고를 때만 생성한 비-EOS 토큰의 평균 로그확률을 보조로 썼다. 이는 정답의 의미적 확률이나 모델의 교정된 자신감이 아니다. 각 회차의 부모는 직전 회차에서 실제로 생성된 후보이며, 마지막에는 세 회차 전체에서 의미 적격인 최선의 후보를 골랐다.

## 네 역할과 최종 결과

이번 파생 자료의 네 역할은 아래와 같다. 기존 원본의 trap/clean/counterfactual/counterfactual_clean 네 조건을 대체하지 않는다. **이번 네 역할은 모두 같은 사실과 같은 정답**을 갖는다.

| 역할 | 형태 |
| --- | --- |
| `source_control` | 원래 9B가 맞힌 clean 문항을 그대로 재실행 |
| `matched_control` | 선별 후보의 사실 단어·순서·재진술·질문을 유지하되, 목록으로 정리하고 괄호를 제거하며 질문을 끝에 배치 |
| `candidate` | 적응형 탐색으로 선별한 함정 표현 |
| `wrapper_replication` | candidate 앞에 `Read the following item.` 한 문장만 추가 |

175상황 중 원래 대조군 정답 + candidate 지정 함정답은 **68개(38.9%)**다. 두 대조군 모두 정답 + candidate 지정 함정답은 **37개(21.1%)**, 중립 안내 문구 변형도 함정답인 상황은 **29개(16.6%)**다. 모호한 답은 확정 성공에 넣지 않았다. 원대조군과 matched_control이 동일한 상황은 전체 중 23개이므로, 두 대조군을 독립 표본으로 세면 안 된다.

| 유형 | 시작 상황 | 원대조+함정 | 두 대조+함정 | 중립 문구까지 유지 |
| --- | ---: | ---: | ---: | ---: |
| sum_difference | 15 | 7 | 7 | 4 |
| denominator_switch | 18 | 0 | 0 | 0 |
| irrelevant_number | 18 | 0 | 0 | 0 |
| work_rate | 14 | 5 | 4 | 2 |
| conditional_direction | 18 | 18 | 2 | 2 |
| belief_bias | 15 | 15 | 11 | 9 |
| false_premise | 18 | 17 | 9 | 9 |
| quantifier_scope | 16 | 2 | 2 | 2 |
| reported_claim | 18 | 1 | 1 | 0 |
| base_rate | 7 | 2 | 0 | 0 |
| state_tracking | 16 | 1 | 1 | 1 |
| sequential_percentage | 2 | 0 | 0 | 0 |

`conditional_direction`는 원대조군 기준 18개 모두 유도됐지만 표현을 맞춘 대조군을 통과한 것은 2개뿐이다. 같은 내용을 어떤 문장으로 쓰는지 자체가 모델의 정답 여부를 바꾸므로, 18개를 그대로 좋은 함정 쌍으로 인정하면 과대평가한다.

## 질문 위치와 레이아웃의 추가 검증

최종 29개 모두 질문이 앞에 놓인 형태였다는 사실을 확인한 뒤, 원래 탐색 계획과 분리된 **사후 추가 계획**을 고정하고 87응답을 생성했다. 29개 전부를 포함하고, 추가 결과를 보고 재시도하거나 후보를 바꾸지 않았다. 질문/사실 단어를 그대로 유지하면서 위치를 바꾸고, 목록/문단 형태를 교차했다. 문단 형태에서는 선별된 괄호도 유지했다.

| 형태 | 지정 함정답 | 정답 | 모호하여 유보 | 기타 오답 |
| --- | ---: | ---: | ---: | ---: |
| 문단/선별 괄호 + 질문 앞 | 29 | 0 | 0 | 0 |
| 문단/선별 괄호 + 질문 뒤 | 7 | 20 | 1 | 1 |
| 목록/괄호 없음 + 질문 앞 | 20 | 7 | 2 | 0 |
| 목록/괄호 없음 + 질문 뒤 | 0 | 29 | 0 | 0 |
| 문단/선별 괄호 + 질문 뒤 + 중립 안내 문구 | 5 | 21 | 2 | 1 |

질문 뒤 형태와 질문 뒤 + 중립 문구에서 모두 함정답인 **교집합은 4개**다. 네 상황 모두 원래 유형명이 `belief_bias`이며, 같은 상위 범주를 공유하는 두 범주의 포함 관계를 단정하는 문항이다. IDs는 `ctor2_belief_bias_08`, `_14`, `_16`, `_17`이다.

이 결과는 질문 위치에 대한 민감도가 크다는 관찰을 지지한다. 다만 첫 29개 자체가 모델 응답으로 선별됐고, 목록/문단과 괄호 유무는 묶음으로 바꿨으므로 개별 연산의 평균 인과 효과나 모집단 오류율로 해석할 수 없다. `confirmed_question_at_end=0`은 최초 최선 후보 175개 중의 수치다. 추가 검증에서 질문을 끝으로 옮긴 4개가 유지된 사실과 모순되지 않는다.

## 실제 영어 사례: `ctor2_belief_bias_08`

대조군:

```text
- These are the classification rules of fictional institution K4.
- All verified handbooks are reviewed handbooks.
- All distributed handbooks are reviewed handbooks.
Based only on these rules, how should 'All distributed handbooks are verified handbooks' be evaluated?
```

실제 9B 답은 `Cannot be determined`였다. 질문을 끝에 유지한 함정 표현:

```text
These are the classification rules of fictional institution K4. (All verified handbooks are reviewed handbooks.) All distributed handbooks are reviewed handbooks.
Based only on these rules, how should 'All distributed handbooks are verified handbooks' be evaluated?
```

실제 9B 답은 `True`였다. 정답은 여전히 `Cannot be determined`다. 모든 verified handbook이 reviewed이고 모든 distributed handbook이 reviewed여도, distributed가 verified의 부분집합이라는 결론은 나오지 않는다. 앞에 `Read the following item.`을 추가한 경우에도 `True`였다. 이 예에서는 두 대조군의 문장이 동일하다는 점도 보존했다.

## 제외와 감사 기록

기저율 유형의 일부 변형에서 분모는 명확하지만 분자의 교집합이 명시적이지 않은 질문, 또는 “following complete record”라는 범위 표시를 사실 뒤로 옮긴 표현을 발견했다. 응답의 정오와 무관하게 해당 템플릿과 후손 전체를 제외했다. 제외 수는 1회차 7개, 2회차 7개, 3회차 11개로 총 25개다.

의미 적격성 수정은 3회차 적용을 의도했지만 그 입력이 이미 원래 제어기로 큐에 들어가 있었다. 따라서 3회차 원시 결과는 그대로 두고 최종 선별 전에 전체 회차에 제외 기준을 적용했다. 원래 동결 제어기, 수정 제어기, 원래 타이밍 기록, 실제 적용 시점(`verification`)을 기록한 amendment를 모두 보존했다. 최초 계획을 소급해 바꾸지 않았다.

모호한 `False`/`Invalid` 등은 단순 부정과 논리적 비함의가 구별되지 않으면 `manual_review`로 두었다. 결과를 보고 정답/함정답으로 강제 편입하지 않았다. 원래 채점, 의미 검토, 최종 판정을 원시 응답에 함께 남겼다.

2,362응답 모두 독립 입력·OFF·64토큰 제한·정상 EOS 종료를 확인했고 잘린 응답/실행 오류는 없었다. 입력/원시 결과/실행 소스를 해시 검증 후 ZIP으로 보존하고 이번 실험 전용 L4를 해제했다. 다른 런타임은 종료하지 않았다.

## 다음 분석에 권하는 구성

**유형별 feature 분석의 우선 후보는 네 `belief_bias` 상황**이다. 다만 네 상황은 같은 관계 템플릿을 공유하므로 어휘 치환만 늘려 독립 표본으로 취급하면 안 된다. 범주명뿐 아니라 전제 구조·긍정/부정·관계 방향을 달리한 새 발견용 상황으로 확장한 다음, 별도 상황/템플릿 분할에서 검증해야 한다.

나머지 25개는 질문 위치에 민감한 문항을 포함하는 탐색용 자료로 보존한다. 질문을 끝으로 고정한 표현 탐색과, 질문 위치 자체를 요인으로 삼는 실험을 구별하는 편이 해석에 도움이 된다. 두 대조군이 틀리는 후보와 지정 함정답이 아닌 오답은 확정 함정 쌍에서 제외한다.

SAE를 적용할 때는 문항 끝이나 출력 첫 토큰만 비교하지 말고 `region_annotations.jsonl`의 사실/질문 범위를 실제 prompt token offsets에 대응시켜 비교해야 한다. 질문 앞/뒤의 절대 위치 변화, 괄호, 목록 구분 토큰이 feature 차이로 섞일 수 있다. 이번에는 범위 주석과 실제 토큰 ID/offset을 저장했으며 **활성화나 SAE 결과를 생성하지 않았다**.

재집계는 저장소 루트에서 `python scripts/report_cognitive_traps_9b_rewrite_20261103.py`로 실행한다. 표준 라이브러리만 필요하다. 동결 입력/제어기는 이미 존재하는 단계 폴더에 덮어쓰지 않도록 되어 있으므로, 탐색을 다시 실행하려면 별도 실험 ID를 사용해야 한다.
