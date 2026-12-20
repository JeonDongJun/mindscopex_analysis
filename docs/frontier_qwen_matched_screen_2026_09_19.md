# Qwen용 합성 trap/clean 자동 선별 실험 (2026-09-19)

## 한 줄 결론

프론티어 모델이 만든 24쌍을 Qwen3.5-2B로 자동 선별해 **엄격 기준 2쌍/2 family**,
탐색 기준 5쌍/3 family를 확보했다. 합성 확장 경로는 작동하지만, 아직 SAE 다차원
공간을 안정적으로 학습할 만큼 다양하지 않다.

## 무엇을 했나

1. GPT-5.6 Sol이 `months/fathers/race/dead/wolf/letter`의 새 trap/clean 쌍 12개를 생성했다.
2. Qwen3.5-2B가 reasoning OFF 상태에서 정답과 함정답 중 어느 쪽을 더 선호하는지 측정했다.
3. `trap margin ≥ +0.5`, `clean margin ≤ -0.5`인 쌍만 엄격 데이터로 저장했다.
4. 1차 실패 패턴을 생성 프롬프트에 다시 넣어 12쌍을 추가 생성·평가했다.

점수는 `함정답 logit − 정답 logit`이다. 양수면 함정답 선호, 음수면 정답 선호다.

## 결과

| 등급 | 문항 쌍 | 독립 family | 용도 |
|---|---:|---:|---|
| 엄격 (`±0.5`) | 2 | 2 (`wolf`, `letter`) | 다음 확인 실험의 우선 후보 |
| 탐색 (`±0.25`) | 5 | 3 (`wolf`, `letter`, `fathers`) | SAE 후보 탐색 보조용 |
| 피드백 기반 2차 생성 | 0 / 12 | 0 | 실패 원인 분석용 |

엄격 통과 사례:

| family / variant | trap | clean | 차이 |
|---|---:|---:|---:|
| letter / clock-noon-day | +1.473 | -0.911 | +2.384 |
| wolf / two-stall-canoe | +0.848 | -0.682 | +1.530 |

생성 비용은 1차 약 `$0.057`, 2차 약 `$0.052`, 합계 약 `$0.109`였다.

## 쉽게 해석하면

- `wolf`, `letter` 문항은 **같은 논리와 같은 정답**인데도 핵심 조건이 숨어 있으면 Qwen이
  익숙한 함정답을 고르고, 조건을 앞에 분명히 쓰면 정답으로 바뀌었다.
- `months`, `dead`는 clean을 더 명확히 써도 함정답 회상이 너무 강했다.
- 2차 생성에서 “더 명확하게 써 달라”는 피드백만 주는 방법은 새 통과 사례를 만들지 못했다.
- 따라서 다음 확장은 자유로운 문장 재생성보다, 한 문항에서 조건 위치·강조·길이만 단계적으로
  바꾸는 **통제된 문장 사다리**가 적합하다.

## 연구 주장에 대한 현재 위치

이 데이터는 SAE/J-lens 분석에 들어갈 수 있는 행동 후보를 늘렸지만 아직 development-selected다.
엄격 세트가 2 family뿐이므로 여기서 공통 “직관 공간”을 주장하면 안 된다. 다음에는 다른 proposer가
만든 봉인 변형에서 같은 trap→clean 전환을 재현하고, 최소 5~8 family를 확보한 뒤 SAE feature와
다층 causal subspace를 비교해야 한다.

## 애니메이션 도식

- 인터랙티브 HTML: `docs/reports/sae_feature_flow_2026_09_19.html`
- 정적 미리보기: `docs/reports/sae_feature_flow_2026_09_19.png`

도식은 `문제 → 토큰화 → Transformer → activation 추출 → SAE 희소 feature → trap/clean 비교 →
feature 억제 → 정답`의 흐름을 보여준다. 이는 목표 가설을 설명하는 그림이며, 그림에 표시된 특정
feature 번호와 steering 성공은 아직 확정된 실험 결과가 아니다.

## 주요 산출물

- 엄격 데이터: `src/mindscopex_analysis/data/frontier_qwen_matched_validated_v1.json`
- 탐색 데이터: `src/mindscopex_analysis/data/frontier_qwen_matched_exploratory_v1.json`
- 1차 후보: `src/mindscopex_analysis/data/frontier_qwen_matched_candidates_v1.json`
- 2차 후보: `src/mindscopex_analysis/data/frontier_qwen_matched_candidates_round2_v1.json`
- 1차 점수: `results/runs/20260919-155657_frontier_qwen_matched_candidates_choice_margin_2b/`
- 2차 점수: `results/runs/20260919-160327_frontier_qwen_matched_candidates_round2_choice_margin_2b/`
- 자동 선별기: `scripts/select_qwen_matched_pairs.py`

## 추천 다음 실험

1. `wolf/letter/fathers` 각각에 조건 위치 4단계 × 표현 강도 3단계의 문장 사다리를 만든다.
2. 개발용 변형에서 Qwen margin 곡선이 부드럽게 바뀌는 구간을 찾는다.
3. 다른 proposer가 만든 봉인 문장으로 재현성을 확인한다.
4. 엄격한 독립 family가 5개 이상 모이면 SAE feature scan과 여러 레이어 causal subspace를 다시 돌린다.
5. 마지막에 실제 자유 생성으로 `reasoning token=0`과 함정답/정답 전환을 확인한다.
