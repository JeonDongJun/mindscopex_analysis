# 함정의 구조적 특징 분석 — 발화 법칙은 배경화를 정의하지만 발화를 예측하지 못한다 (2026-09-13)

## 한 줄 결론

발화 법칙이 말하는 구조적 성질(인출 키 보존·배경 위치·짧은 편집)은 **실제로 측정 가능하고
backgrounded/focused를 강하게 가른다**(|d| 최대 1.79). 그러나 **backgrounded 안에서 발화하는
함정과 안 하는 함정은 그 성질로 전혀 구분되지 않는다**(|d| ≤ 0.51, 그마저도 답 자릿수).
즉 배경화는 **필요조건이지만 충분조건에 대한 정보를 담고 있지 않다** — 9월 7일 작성 실험이
법칙을 지키고도 0/23을 낸 이유가 여기서 설명된다.

## 왜 지금 이 분석인가

발화 법칙은 양성 사례 약 4건에서 귀납됐고, 그 뒤 산문으로만 서술돼 왔다("배경 위치의 짧은
한정어", "인출 키를 원형 유지"). 인용할 수는 있지만 검증할 수는 없는 형태였다.

그 사이 **음성 데이터가 쌓였다** — 작성 1차 0/11, 미세 탐색 0/12. 판별 분석은 음성이 있어야
가능하므로, 실패 자체가 이 분석을 처음으로 가능하게 만들었다.

## 방법

법칙의 세 구절을 표면 쌍(원본, 편집본)에서 계산되는 수치로 바꿨다
(`src/mindscopex_analysis/trap_structure.py`, 모델 불필요).

| feature | 법칙의 어느 구절인가 |
|---|---|
| `similarity_to_original` | 인출 키가 얼마나 남았는가 |
| `first_edit_position` / `mean_edit_position` | 결정적 편집이 어디서 시작하는가 |
| `n_edit_spans` | 편집이 얼마나 흩어져 있는가 |
| `edit_word_count` / `length_delta_words` | 편집이 얼마나 긴가 |
| `digit_delta` | 답 자릿수 차 (문장이 아닌 답이 만드는 함정) |

**양성 대조를 의무화했다.** 같은 feature로 먼저 backgrounded vs focused를 가른다. 이 대조는
실재가 확인된 것이므로(112/112 무력화), 여기서 못 가르면 이후의 null은 법칙이 아니라
feature가 둔하다는 뜻이다.

## 결과

### 양성 대조 — backgrounded(23) vs focused(23)

| feature | bg | focused | d |
|---|---:|---:|---:|
| `edit_word_count` | 5.44 | 15.22 | **−1.79** |
| `length_delta_words` | 3.04 | 10.26 | −1.59 |
| `similarity_to_original` | 0.874 | 0.705 | **+1.55** |
| `n_edit_spans` | 1.70 | 3.00 | −1.29 |
| `first_edit_position` | 0.444 | 0.311 | +0.74 |

feature는 둔하지 않다. "배경화"가 처음으로 수치가 됐다 — **한정어 2개(5.4단어)를 늦게 얹는
것** vs **구간 3개(15.2단어)를 이르게 재진술하는 것**.

### 본 대조 — backgrounded 안에서 발화(10) vs 미발화(13)

| feature | 발화 | 미발화 | d |
|---|---:|---:|---:|
| `digit_delta` | 0.20 | −0.08 | +0.51 |
| `length_delta_words` | 2.60 | 3.39 | −0.22 |
| `first_edit_position` | 0.422 | 0.461 | −0.20 |
| `n_edit_spans` | 1.80 | 1.62 | +0.18 |
| `similarity_to_original` | 0.864 | 0.881 | −0.18 |
| `edit_word_count` | 5.10 | 5.69 | −0.12 |
| `mean_edit_position` | 0.481 | 0.498 | −0.09 |

**법칙이 이름 붙인 모든 어휘/위치 feature가 |d| ≤ 0.22다.** 가장 큰 것은 `digit_delta`인데
이건 문장 구조가 아니라 답의 모양이고, 크기도 중간(0.51)이며 n=10/13에서 신뢰할 수 없다.

## 해석

> 배경화는 함정의 **문턱**이지 **동력**이 아니다.

같은 정도로 배경화된 편집 23개 중 10개만 발화한다. 무엇이 그 10개를 가르는지는 **편집의
기하학에 없다.** 작성자가 통제할 수 있는 것은 편집 기하학뿐이었으므로, 9월 7일 실험이
법칙을 충실히 지키고도 0/23을 낸 것은 놀랍지 않다 — 통제 가능한 축이 결과를 결정하지 않는다.

남은 후보는 편집이 아니라 **밈 자체 또는 답**에 있다. `digit_delta`가 (약하게나마) 가장 큰
분리를 보인 것이 그 방향의 유일한 힌트다.

## 한계 — 이 분석이 아직 못 하는 것

1. **n이 작다.** 10 vs 13에서 d=0.5는 검출도 배제도 못 한다. 확실히 말할 수 있는 건
   "대조가 양성 대조만큼(1.5 이상) 크지는 않다"까지다.
2. **양성과 음성이 다른 프로토콜로 측정돼 있다.** `canonical_traps_v1`(양성 10건 포함)은
   전체 문자열 logprob margin으로, 9월 작성 음성 46건은 프로토콜 정렬 first-branch choice
   margin으로 측정됐다. 두 값은 다른 양이므로 **아직 함께 분석할 수 없다.**
   `compare_groups`가 프로토콜 혼합을 기본적으로 거부한다.
3. **feature가 어휘·위치에 한정된다.** 의미적 특징(편집이 만드는 추론 단계 수, 편집된 조건이
   원본 답을 얼마나 강하게 무효화하는지)은 아직 수치화되지 않았다.

## 갱신 — 프로토콜 통일 후 (같은 날, Lane A 완료)

`canon_traps_v1_choice_margin_27b`로 64문항을 프로토콜 정렬 choice margin에서 재측정했다
(`results/runs/20260913-110153_canon_traps_v1_choice_margin_27b`). 대조는 살아 있다.

| condition | n | mean choice margin | lure 선호 |
|---|---:|---:|---|
| original | 18 | −6.88 | 1/18 |
| backgrounded | 23 | **+0.26** | **13/23** |
| focused | 23 | −1.96 | 10/23 |

### pseudo-replication을 잡았다

seed 단위로 세면 `digit_delta`가 d=+0.87로 뛴다. 그런데 발화 13건 중 **months가 3건(전부
0/1 vs 12), widgets가 3건(전부 1 vs 5)** 이다. 같은 밈의 답 모양이 세 번씩 계산되고 있었다.

family 단위로 집계하니(`aggregate_by`) 예상대로 내려간다.

| 단위 | 발화/미발화 | 최대 |d| | 무엇이 최대인가 |
|---|---|---:|---|
| seed | 13 / 10 | 0.87 | `digit_delta` |
| **family** | **8 / 9 / 1 무승부** | **0.67** | `digit_delta` |
| family 양성 대조 | 18 / 18 | **1.74** | `edit_word_count` |

### 결론은 강화된다

프로토콜을 통일하고 독립 단위를 바로잡아도 결과가 같다.

- 양성 대조는 family 단위에서도 |d| = **1.74** — feature는 여전히 민감하다.
- 본 대조는 |d| ≤ **0.67**, 그마저도 편집이 아니라 **답의 자릿수**다.
- 법칙이 이름 붙인 편집 feature는 전부 |d| ≤ 0.36이다.

`digit_delta`가 남은 유일한 후보인데, 이건 문장 구조가 아니라 답 모양이고 n=8/9에서
0.67은 검출도 배제도 못 한다. **편집 기하학으로 발화를 예측하려는 시도는 여기서 닫힌다.**

## 다음

1. ~~프로토콜 통일~~ **완료** — 위 갱신 참조. 편집 기하학 가설은 닫혔다.
2. **9월 작성 음성 46건을 같은 분석에 넣는다.** 이제 같은 프로토콜이므로 합칠 수 있고,
   family 수가 18 → 29로 는다. `digit_delta` 0.67이 유지되는지가 초점.
3. **프론티어 일반화 측정** — `scripts/evaluate_canonical_frontier.py` (구현·smoke 완료).
   27B에서 걸리고 프론티어에서 안 걸린다면, 그 차이가 남은 가장 강한 구조 축이다.
4. 새 문항 작성은 2–3이 무엇을 통제해야 하는지 알려준 뒤에. 편집 기하학은 통제해도
   소용없다는 것이 지금까지의 결론이다.

## 재현

```bash
uv run python scripts/analyze_trap_structure.py \
  --dataset src/mindscopex_analysis/data/canonical_traps_v1.json \
  --label-from-note qwen27b_status --fired-value fires \
  --output-json results/canonical_trap_structure/canonical_traps_v1.json
```

산출물: `results/canonical_trap_structure/canonical_traps_v1.{json,md}`
(`verdict=no_structural_separation`, control |d| 1.79, contrast |d| 0.51)

| 경로 | 내용 |
|---|---|
| `src/mindscopex_analysis/trap_structure.py` | feature 계산, 프로토콜 가드, 군 비교 |
| `scripts/analyze_trap_structure.py` | 양성 대조 의무화된 CLI |
| `tests/test_trap_structure.py` | 24개 테스트 (`aggregate_by` 포함) |
| `experiments/configs/canon_traps_v1_choice_margin_27b.toml` | 프로토콜 통일 측정 |
| `scripts/evaluate_canonical_frontier.py` | 프론티어 무추론 측정 (resumable) |
| `src/mindscopex_analysis/frontier_screening.py` | 프론티어 발화율 집계 |
