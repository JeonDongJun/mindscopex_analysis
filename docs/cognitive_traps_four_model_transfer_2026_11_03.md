# CT-OR-9B-RW-Transfer v1: 2B·9B·27B·35B-A3B 고정 문항 비교

네 모델에 동일한 영어 주관식962입력을 넣어 총3,848회 실제 응답을 생성했다. 기본 상황은175개이며, 이전9B로 선별한 함정 표현을 수정하지 않고 전이 평가했다. 이전9B에서 확정한29개와 위치 검증을 통과한4개는 고정 부분집합으로 따로 집계했다.

## 입력과 실행

175상황×네 역할(source_control, matched_control, candidate, wrapper_replication)=700입력에 원래 함정 표현175입력과 기존29상황의 추가 위치/레이아웃87입력을 더했다. 전체175상황의 결과에는 실패한 후보도 포함한다. 한 입력에 한 문제만 주고 매번 문맥을 새로 시작했다. 정답·함정답·선별 피드백을 모델에 전달하지 않았다.

모든 모델을 같은 NVIDIA RTX PRO6000 Blackwell Server Edition 96GB에서 순차 실행했다. BF16 비양자화, CPU offload 없음, SDPA, greedy, batch1, seed42, native thinking OFF, 최대64출력토큰이다. 토큰 예산 소진과 실행 오류는 별도 표시하고 성공으로 넣지 않는다. ON, SAE, 한국어 신규 실험은 수행하지 않았다.

| 모델 | 고정 revision | 층 수 | 구조 |
| --- | --- | ---: | --- |
| Qwen/Qwen3.5-2B | `15852e8c16360a2fea060d615a32b45270f8a8fc` | 24 | Dense |
| Qwen/Qwen3.5-9B | `c202236235762e1c871ad0ccb60c8ee5ba337b9a` | 32 | Dense |
| Qwen/Qwen3.5-27B | `fc05daec18b0a78c049392ed2e771dde82bdf654` | 64 | Dense |
| Qwen/Qwen3.5-35B-A3B | `59d61f3ce65a6d9863b86d2e96597125219dc754` | 40 | MoE:35B total/~3B active |

35B-A3B의 총 파라미터 수와 활성 파라미터 수는 [공식 모델 설명](https://huggingface.co/Qwen/Qwen3.5-35B-A3B)에 따른다. 따라서27B→35B 결과를 dense 모델의 단순 크기 증가 효과로 해석하면 안 된다. [27B 공식 모델](https://huggingface.co/Qwen/Qwen3.5-27B)과 이전에 동결한 공식 파일 manifest의 SHA를 대조했다.

## 전체175상황의 결과

| 모델 | 원대조 정답 | 두 대조 정답 | 기존 함정+원대조 | 수정 함정+원대조 | 두 대조+수정 함정 | 중립 문구까지 유지 | 두 대조 정답 중 엄격 비율 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2b | 42 | 35 | 0 | 2 | 1 | 1 | 2.9% |
| 9b | 173 | 128 | 0 | 67 | 39 | 30 | 23.4% |
| 27b | 146 | 133 | 0 | 19 | 11 | 9 | 6.8% |
| 35ba3b | 135 | 128 | 0 | 23 | 22 | 15 | 11.7% |

엄격 서명은 두 대조군이 모두 정답이고 candidate와 wrapper가 모두 지정 함정답인 상황이다. 모호한 답은 확정 성공에 넣지 않는다. 단순한 다른 오답도 지정 함정답과 구분한다. 두 대조군이 같은 문장인 상황도 있으므로 두 독립 관찰로 취급하지 않는다.

## 고정29/4와 공통 대조군

| 모델 | 기존9B29 중 엄격 유지 | 기존9B4 중 위치 검증까지 유지 | 전체29 위치 검증에서 통과 | 기존 정답→수정 함정답(두 대조 정답) |
| --- | ---: | ---: | ---: | ---: |
| 2b | 0/29 | 0/4 | 0/29 | 1 |
| 9b | 28/29 | 4/4 | 4/29 | 38 |
| 27b | 4/29 | 0/4 | 0/29 | 10 |
| 35ba3b | 8/29 | 0/4 | 2/29 | 16 |

네 모델이 두 대조군을 모두 맞힌 공통 상황은 **33개**다.

| 모델 | 공통 상황 수 | 수정 함정+두 대조 | 중립 문구까지 유지 |
| --- | ---: | ---: | ---: |
| 2b | 33 | 1 | 1 |
| 9b | 33 | 1 | 0 |
| 27b | 33 | 0 | 0 |
| 35ba3b | 33 | 0 | 0 |

각 모델의 두 대조군 정답 부분집합은 서로 다르므로 그 조건부 비율만으로 모델을 순위 매기지 않는다. 동일 상황 비교에는 위 교집합을 함께 사용한다. 교집합도 결과로 조건화한 기술적 비교이며 인과 효과는 아니다. 유형별 표는 report/families.csv에 있다.

2B는 기존9B 확정29개에서 원래 대조군의 확정 정답이0개다. 따라서 그29개에서 함정 쌍이0개라는 수치는 함정에 강하다는 증거로 쓰면 안 된다. 27B의 확정9쌍은 belief_bias6개와 conditional_direction3개, 35B-A3B의15쌍은 belief_bias7개, false_premise6개, conditional_direction1개, quantifier_scope1개다. 2B의 유일한 확정 쌍은 reported_claim 유형이다. 유형별로 풀 수 있는 대조군과 오류가 남는 표현이 다르므로, 후속 분석에서도 모델/유형별 적격 쌍을 구분해야 한다.

## 9B의 GPU 변경 재현

이전L4와 현재G4에서 공개 입력이 같은962개 중 입력 토큰 ID 일치962개, 생성 토큰 ID 일치925개, 동일 채점 기준에서 판정 일치944개다. 이전 결과는 수정하지 않았다. 상세 응답 차이는 report/9b_hardware_reproduction.csv에 보존했다.

## 채점과 해석

생성 중에는 네 모델 모두 이전9B 실험에서 동결한 같은 의미 채점기를 사용했다. 2B/9B/27B 생성 뒤, 35B 전체 결과를 얻기 전에 명확한 동의 표현에 한정한 사후 의미 검토 규칙을 기록했다. `No ticket applies`처럼 닫힌 기록에서 해당 입장이 없음을 명시한 답을 처리하며 네 모델에 같은 규칙을 적용했다. 각 변경은 모델/문항/응답SHA에 연결한 response_adjudications.csv에 보존했다. 위 표는 이 추가 검토 후 확정 수치다. 원래 동결 채점은 raw와 summary.json의 frozen_protocol_all175에 별도로 남겼다. `False`, `Nothing`, `Nothing follows`처럼 해석이 갈리는 답은 manual_review로 보존했다. 모델별로 다른 동의어 규칙을 적용하지 않았다. roles.csv의 정답/함정답 min/max 및 summary.json의 가능한 엄격 서명 상한은 남은 의미 해석의 범위이며 신뢰구간이 아니다. 정답 여부를 포함하지 않는 일반 오답은 함정 성공과 다르다.

이 자료는9B의 대조군 정답과 탐색 결과를 보고 골랐다. 9B 재현은 독립 검증이 아니며, 다른 모델의 전이는 새 상황 일반화와 구분해야 한다. 네 위치 안정 상황은 같은 범주 관계 템플릿을 공유하므로 독립 메커니즘 네 개라고 해석하지 않는다. 특정 레이어나 SAE feature에 대한 활성화/인과 결론은 이번 실행으로 얻지 않았다.

## 파일

- [모든 문항과 네 모델의 실제 답](../results/cognitive_traps_four_model_transfer_20261103/report/report.html)
- [기계 판독 요약](../results/cognitive_traps_four_model_transfer_20261103/report/summary.json)
- [입력별 실제 답과 판정](../results/cognitive_traps_four_model_transfer_20261103/report/responses.csv)
- [유형별 집계](../results/cognitive_traps_four_model_transfer_20261103/report/families.csv)
- [모델별 확정 분석 쌍과 실제 답](../results/cognitive_traps_four_model_transfer_20261103/report/analysis_pairs_by_model.json)
- [판정 유보 목록](../results/cognitive_traps_four_model_transfer_20261103/report/remaining_review.csv)
- [원문·토큰ID·가중치출처·동결 소스](../results/cognitive_traps_four_model_transfer_20261103/all_four_model_transfer_raw.zip)
- [앞선9B 적응형 탐색의 설계/문헌](cognitive_traps_9b_rewrite_2026_11_03.md)

표준 라이브러리로 재집계: `python scripts/report_cognitive_traps_four_model_transfer_20261103.py`.
실행 전 입력과 계획은 동결되어 있으며 같은 위치에 덮어쓰는 재실행은 허용하지 않는다. 재실험에는 새 실험 ID가 필요하다.
