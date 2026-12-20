# Canonical 데이터 2B 선별 및 causal subspace 탐색 (2026-09-17)

## 한 줄 결론

현재 canonical 데이터에는 여러 방향이 존재하지만, 새 문제 family에도 통하는 **공통 직관
subspace**는 확인되지 않았다. rank 1/2/4 모두 held-out 함정답을 정답으로 바꾼 사례가 0개였다.

## 데이터 선별

봉인된 confirmation 세트는 열지 않고 calibration 세트만 Qwen3.5-2B, thinking OFF,
first-divergent-token choice margin으로 측정했다.

| 세트 | 독립 쌍 | 행동 교차 | 엄격 교차 (trap ≥ +0.5, clean ≤ -0.5) |
|---|---:|---:|---:|
| clean twins calibration | 7 | 1 | 0 |
| trap candidates calibration | 11 | 0 | 0 |
| trap microsearch calibration | 12 | 0 | 0 |
| canonical traps v1: original → backgrounded | 23 | 8쌍 / 6 family | 8쌍 / 6 family |

새 calibration 데이터는 trap과 clean이 대부분 같은 답을 선호했다. 그대로 representation을
학습하면 직관이 아니라 문제 주제나 답 형식을 분리할 위험이 있으므로 subspace 학습에서 제외했다.

## subspace 실험

- 입력: `canonical_traps_v1`의 엄격 교차 8쌍, 독립 family 6개
- 위치: 답 출력 직전 토큰
- 레이어: 15, 19, 21
- rank: 1, 2, 4
- 검증: 평가 family를 완전히 제외하고 나머지 family로 PCA basis 학습
- 개입: backgrounded-original 차이 중 학습 basis에 투영되는 성분만 제거하거나 반대로 주입

### 핵심 결과

| 레이어 | rank | 학습 공간 설명률 | held-out 차이 재구성률 | 함정→정답 | 정답→함정 |
|---:|---:|---:|---:|---:|---:|
| 15 | 1 | 27.9% | 4.7% | 0 | 0 |
| 15 | 4 | 86.3% | 8.4% | 0 | 0 |
| 19 | 1 | 25.7% | 3.0% | 0 | 0 |
| 19 | 4 | 84.2% | 4.0% | 0 | 0 |
| 21 | 1 | 24.5% | 1.3% | 0 | 0 |
| 21 | 2 | 46.1% | 1.8% | 0 | 0 |
| 21 | 4 | 84.1% | 2.4% | 0 | 0 |

rank 4가 학습 family를 잘 압축하는 것은 사실이지만, 새 family의 변화 방향과 거의 겹치지 않는다.
따라서 이는 재사용 가능한 직관 subspace라기보다 family별 문장 변화 공간을 압축한 결과에 가깝다.

## 다음 데이터 설계

새 family 수를 무작정 늘리기보다, 2B에서 이미 엄격 교차가 확인된 다음 6개 family 안에
3~5단계의 같은-의미 편집 사다리를 만든다.

- `months` (이미 backgrounded 변형 3개 보유)
- `fathers`
- `race`
- `dead`
- `wolf`
- `letter`

각 family 안에서 일부 rung으로 subspace를 학습하고 보지 않은 rung에 적용한 뒤, 마지막에 보지
않은 family로 일반화한다. 이 설계가 먼저 성공해야 cross-family causal subspace를 주장할 수 있다.

## 산출물

- choice margins: `results/runs/20260917-002704_canonical_traps_v1_choice_margin_2b/artifacts/`
- subspace result: `results/runs/20260917-003403_canonical_subspace_patching_2b/artifacts/`
- implementation: `experiments/jobs/canonical_subspace_patching.py`
