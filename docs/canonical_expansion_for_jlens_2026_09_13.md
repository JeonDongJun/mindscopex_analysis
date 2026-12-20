# 데이터셋 확장 설계 — 밈을 늘리지 말고 밈 안을 채운다 (2026-09-13)

## 한 줄 결론

발화 margin 분산의 **약 75%가 "어떤 밈인가"** 이고 25%만 "어떤 편집인가"다. 새 밈을 만드는 것은
지배적 항을 예측 없이 도박하는 것이고(실제로 0/23), 작성자가 움직일 수 있는 건 나머지 25%다.
따라서 확장은 **같은 밈 안에 여러 편집을 쌓는 방향**이어야 한다 — 이건 J-lens가 요구하는
입력 형태와도 정확히 일치한다.

## 1. 왜 방향을 바꾸는가

### 측정된 분산 분해

`canonical_traps_v1` backgrounded 23문항, 프로토콜 정렬 choice margin 기준:

| 성분 | 분산 | 비중 |
|---|---:|---:|
| family 간 (밈 정체성) | 26.93 | **~75%** |
| family 내 (편집 차이) | 9.05 | ~25% |

전체 범위는 −9.72 ~ +8.83인데, 그 대부분이 **문항을 쓰기도 전에 밈을 고르는 순간 결정**된다.

### 이게 지금까지의 실패를 설명한다

- **새 밈 작성 0/23** — 지배적 항(밈)을 통제할 수 없고 예측 지표도 없다. 인출 키 강도는
  trap margin과 무관했다(r = −0.062, n=23).
- **구조 feature가 발화를 못 가름** (|d| ≤ 0.67, 양성 대조 1.74) — family 간 비교라
  75%의 잡음 위에서 25%의 신호를 찾고 있었다.

### family 안에서 보면 다르다

`lily`는 같은 밈·같은 정답쌍(46 vs 47)에 편집만 다른 두 문항이 **부호가 갈린다**:

| seed | choice margin |
|---|---:|
| lily_two_days | **+7.34** |
| lily_half_of_half | **−4.10** |

밈이 고정돼 있으므로 이 차이는 **전적으로 편집 때문**이다. 이런 짝이 현재 세트에 딱 하나 있다.

## 2. J-lens가 요구하는 형태

J-lens는 "층마다 어떤 답을 겨누는가"를 읽는다. 그러려면 **표면은 최대한 같고 결과는 다른**
입력 짝이 필요하다. 그래야 궤적 차이가 주제나 길이가 아니라 발화 때문이라고 말할 수 있다.

기존 bg/focused 짝은 구조상 짝이 맞지만 **어휘가 너무 다르다** — 편집 단어 수 5.4 vs 15.2,
유사도 0.874 vs 0.705. 그 대조로 J-lens를 돌리면 궤적 차이에 문장 길이가 섞인다.

반면 같은 밈의 backgrounded 두 개는 편집 기하학이 비슷하고(둘 다 짧은 한정어) 결과만 다르다.
**그래서 확장 목표와 J-lens 요구가 같은 것을 가리킨다.**

## 3. 어디에 쓸 수 있는가 — 측정으로 고른다

두 수치가 맞아떨어져야 한다.

| 수치 | 뜻 |
|---|---|
| `edit_sensitivity` | 편집을 바꿨을 때 margin이 얼마나 움직이는가 (bg↔focused 폭) |
| `distance_to_boundary` | 현재 margin이 0에서 얼마나 떨어져 있는가 |

편집이 만드는 진폭이 0까지의 거리보다 크면 교차가 가능하고, 작으면 어떻게 고쳐 써도 못 넘는다.

**proxy 검증**: `edit_sensitivity`는 bg↔focused에서 재는데, 이건 실제 대안 backgrounded 편집보다
큰 재작성이라 낙관적이다. 다만 backgrounded seed가 여럿인 세 family에서 둘이 잘 맞는다.

| family | bg끼리 실측 폭 | bg↔focused 폭 |
|---|---:|---:|
| lily | 11.43 | 11.92 |
| months | 3.70 | ~4.26 |
| widgets | 0.38 | ~0.48 |

### 결과 (18 밈)

| tier | 밈 | 뜻 |
|---|---|---|
| **have** (1) | lily | 이미 교차 짝 보유 |
| **priority** (2) | brick, race | 진폭이 간격의 2배 이상 |
| **borderline** (5) | hole, letter, feathers, monty, dead | 진폭 ≈ 간격, proxy로는 판정 불가 |
| **unreachable** (10) | months, pills, apples, wolf, fathers, widgets, subtract, coin, sock, divide | 진폭 < 간격 |

가장 선명한 두 극단:

- **brick_kg**: margin **+0.09** (경계 위), 진폭 6.76 → 어느 쪽으로든 밀 수 있다
- **widgets**: 편집 클래스 3종(each/per_machine/apiece)이 **0.5 nat 안에** 모여 있는데 경계에서
  3.5 nat 떨어져 있다 → 재작성으로는 못 넘는다

## 4. 권하는 설계 — 교차 짝이 아니라 **사다리**

같은 밈에 편집 강도를 단계적으로 바꾼 문항을 3~5개 놓는다(goal_affordance dose 축과 같은 발상).
이진 짝보다 나은 이유:

1. J-lens에 **연속 변화**를 준다 — "margin이 커질수록 겨눔 시작 층이 앞당겨지는가"를 물을 수 있다.
2. 경계를 못 넘는 밈도 쓸 수 있다. months(+5.13~+8.83)는 교차는 못 해도 **등급 차이**는 만든다.
3. 밈이 고정되므로 75% 잡음이 차분으로 제거된다.

사다리 용량 (1.5 nat 간격 기준):

| 밈 | 진폭 | 계단 | tier |
|---|---:|---:|---|
| feathers | 8.33 | 6 | borderline |
| brick | 6.76 | 5 | priority |
| hole | 5.88 | 4 | borderline |
| letter | 5.46 | 4 | borderline |
| race | 3.72 | 3 | priority |
| months | 3.09 | 3 | 교차 불가, 등급만 |
| pills | 2.58 | 2 | 교차 불가, 등급만 |
| lily | 2.00 | 2 | have |
| monty | 1.99 | 2 | borderline |
| dead | 1.53 | 2 | borderline |

**10개 밈 × 2~6 계단 ≈ 33 문항.** 전부 반응성이 확인된 밈 안이라 0/23 같은 전멸은 구조적으로
일어나지 않는다 — 최악의 경우에도 등급이 촘촘해질 뿐이다.

## 5. 하지 말 것

- **새 밈 추가.** 두 번 시도해 0/23. 지배 항을 예측할 지표가 없다.
- **장르 확장.** `famous_constant` 7건의 평균 trap margin은 −3.82로 `numeric_puzzle`(−2.12)보다
  나빴다. 장르를 넓혀도 양성이 늘지 않았다.
- **widgets 계열에 편집 추가.** 진폭 0.5 nat으로 측정상 무반응이다.
- **편집 기하학 최적화.** 발화를 예측하지 않는다는 것이 이번 분석의 결론이다.

## 6. 실행 순서

1. `plan_trap_expansion.py`로 대상 확정 (완료 — 위 표).
2. priority 2개(brick, race)에 각 3~5 계단 작성 → 27B choice margin 측정.
   **교차가 실제로 일어나는지**가 이 설계의 첫 검증이다.
3. 되면 borderline 5개로 확장, 안 되면 `sensitivity_discount`를 실측으로 보정하고 재계산.
4. 교차 짝이 모이면 J-lens 입력으로 넘긴다.

2단계가 싼 것이 핵심이다 — 8~10문항 작성 + 측정 1회로 설계 전체가 검증되거나 반증된다.

## 재현

```bash
uv run python scripts/plan_trap_expansion.py \
  --margins results/runs/20260913-110153_canon_traps_v1_choice_margin_27b/artifacts/choice_margins.csv \
  --output-json results/canonical_trap_structure/expansion_targets.json
```

| 경로 | 내용 |
|---|---|
| `src/mindscopex_analysis/expansion_targeting.py` | 반응성·경계거리·tier·사다리 용량 |
| `scripts/plan_trap_expansion.py` | 작성 대상 CLI |
| `tests/test_expansion_targeting.py` | 13개 테스트 |
| `docs/canonical_trap_structure_2026_09_13.md` | 이 설계의 근거가 된 구조 분석 |
