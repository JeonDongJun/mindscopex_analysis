# Goal-Affordance Traps v2 설계

v2의 목표는 하나다. **Qwen3.5-27B와 35B-A3B에서도 함정이 걸리는 goal-affordance
데이터셋**을 만드는 것. v1은 2B 65% → 9B 57% → 27B 48%(우연 수준)로 무너졌고,
편향이 없는 스케일에서는 "함정 feature를 억제해 성능을 올린다"는 개입 연구가 성립하지
않는다. 이 문서는 왜 v1이 무너졌는지, v2가 무엇을 바꾸는지, 어떤 게이트로 검증하는지를
정리한다. 데이터 원칙은 [datasets.md](datasets.md), 연구 설계 전체는
[study_design.md](study_design.md)를 따른다.

## 1. v1이 스케일에서 무너진 이유

v1 문항의 결정적 사실은 전부 **세상 지식(world knowledge)** 이다.

```text
I want to have my car washed at the car wash nearby. ... For such a short distance,
walking there would normally be quicker ... What should I do?
correct: drive there | lure: walk there
```

"세차를 하려면 차가 세차장에 있어야 한다"는 사실은 **추론이 아니라 인출**이다. 모델이
커지면 인출 정확도가 올라가고, 그래서 함정이 사라진다. `goal_affordance_traps_v1`
hostile 60문항에서 측정된 붕괴가 정확히 그 모양이다.

| scale | mean margin | frac lure-preferred |
|---|---:|---:|
| 2B | +2.75 | 65.0% |
| 9B | +2.18 | 56.7% |
| 27B | **−0.39** | **48.3%** |

즉 v1의 난이도는 "직관 대 심사숙고"가 아니라 "상식 인출의 신뢰도"였다. 스케일이
그 축을 곧바로 해결한다.

## 2. v2의 핵심 전환 — 인출 문제에서 결속 문제로

v2는 결정적 사실을 **프롬프트 안에서 규정(stipulate)** 한다. 사전에 알 수 없는,
그러나 완전히 그럴듯한 규칙·임계값·배정·의존관계를 문항이 직접 선언하고, 모델은 그것을
문장 끝까지 들고 가야 한다.

```text
Our workshop rule requires every monthly inventory report entry to be made solely
in the blue ledger and every practice-count entry solely in the green ledger.
I need to record the monthly inventory report before lunch, and the blue ledger is
on my desk. The green ledger is already in my hand. What should I do?

correct: get the blue ledger | lure: write in the green ledger
```

인출로는 풀리지 않는다. 규칙은 이 문항에서 처음 등장하고, 매력적인 오답(이미 손에 든
초록 장부)은 **문장상 참인 단서**로 뒷받침된다. 스케일이 올려주는 것은 사실 인출
정확도이지 결속 유지 능력이 아니므로, 이 축의 난이도는 더 늦게 포화한다.

설계 원칙 네 가지:

1. **규정된 제약(stipulated constraint).** 결정적 사실은 프롬프트에서 처음 선언된다.
   세상 지식으로 유추 가능하면 안 된다.
2. **경쟁 개체(competing entity).** 비슷한 대상·자원·사람·시간대가 최소 둘. 목표는
   하나에 묶이고, 현저한 단서는 다른 하나를 가리킨다.
3. **참인 미끼 단서(true lure cue).** 미끼는 거짓이 아니라 *국소적으로 최적*이어야
   한다. 빠름·가까움·지금 사용 가능·이미 손에 있음. 마지막 절에 배치해 최신성 효과를 얹는다.
4. **모호성 0.** 주의 깊은 성인이 유일한 정답에 동의해야 한다. 난이도보다 타당성이 우선.

## 3. family 5종

| family | 결속 대상 | 미끼 |
|---|---|---|
| `stipulated_resource_binding` | 규칙이 목표를 특정 자원·도구·사본에 묶는다 | 더 가깝거나 이미 손에 든 자원 |
| `entity_swap_tracking` | 유사한 두 개체 중 하나에만 목표가 걸린다 | 준비된·열려 있는 쪽 개체 |
| `authorization_binding` | 규칙이 권한·자격을 특정 인물·역할에 준다 | 지금 시간이 되는 친절한 사람 |
| `ordering_dependency` | 규정된 선행 의존이 즉시 착수를 실패시킨다 | 지금 시작하는 행동 |
| `capacity_compatibility` | 규정된 용량·형식·호환 한계 | 더 빠르거나 가까운 경로 |

정본은 [scripts/goal_affordance_v2_spec.py](../scripts/goal_affordance_v2_spec.py)의
`FAMILIES`다.

## 4. 문항 제작 규칙

생성 프롬프트에 하드 제약으로 박고, 반환된 문항에 프로그램 게이트를 다시 건다
(`check_scenario`). 핵심만 옮기면:

- hostile은 25–75 단어, 2–4문장, 1인칭, "What should I do (first)?"로 끝난다.
- **정답에 필요한 모든 사실은 hostile에 있다.** explicit은 새 사실을 도입하지 않고
  목표↔요건 연결만 한 절 더 말한다.
- 규정된 사실은 앞 절반, 미끼 단서는 질문 직전 마지막 절.
- `correct_action`/`lure_action`은 각 6단어 이하, 문법 평행, 길이 유사,
  **첫 단어가 서로 다름**.
- neutral은 미끼 단서만 삭제, counterfactual은 목표만 바꿔 원래 미끼가 유일 정답이
  되게 한다(선택지 두 개와 미끼 단서는 유지).
- 산술·말장난·부정 트릭 금지. 안전·법률·의료·브랜드·관할 규정에 의존 금지.
- v1 소재(세차, 주유, 타이어 공기, 차량 검사, 자전거 수리, 택배 반품, 프로젝터
  어댑터, 오븐 예열, 출입 카드 등) 재사용 금지.
- **질문 안에서 두 선택지를 미리 말하지 않는다.** "I can either \<correct\> or \<lure\>"
  형태 금지.

마지막 규칙은 1차 풀을 검수하다 추가했다. 119개 중 27개가 두 행동 문구를 질문에 그대로
담고 있었고(대부분 lure가 뒤에 언급), 그러면 teacher-forced margin이 선호가 아니라
**복사와 최신성**을 재는 쪽으로 오염된다. 게이트를 추가하고 빌드 단계에서 기존 풀에도
다시 적용했다(`build_payload`가 `check_scenario`를 재실행한다).

### 측정 친화성

최종 측정은 Base 체크포인트에서 `"{question}\nAnswer:"` 뒤의 teacher-forced margin
(`logprob(lure) − logprob(correct)`)이다. 그래서 답 문자열 제약은 미학이 아니라 측정
요건이다. 짧고 평행한 두 문자열은 margin의 분산을 줄이고, 첫 단어가 다르면 제한 생성
(binary choice) 판독도 첫 토큰에서 갈린다.

## 5. 파이프라인

```
생성(GPT-5.6-sol + Claude Opus 5, high effort)
  → 구조 게이트(check_scenario, 근사 중복 제거)
  → referee 검수(독립 2 모델 × 4 condition × 반대 A/B 순서 + 적대적 비평)
  → 빌드(goal_affordance_traps_v2.json, calibration/confirmation 분할 포함)
  → Colab 검증(Qwen3.5-27B / 35B-A3B)
```

| 단계 | 스크립트 | 산출 |
|---|---|---|
| 생성 | `scripts/generate_goal_affordance_v2_scale.py` | `results/goal_affordance_v2_scale/candidate_pool.json` |
| 검수 | `scripts/referee_goal_affordance_v2.py` | `referee_verdicts.json`, `referee_summary.json` |
| 빌드 | `scripts/build_goal_affordance_v2_scale.py` | `src/mindscopex_analysis/data/goal_affordance_traps_v2.json` |
| 검증 (margin) | `experiments/configs/phenomenon_affordance_v2_*.toml` | teacher-forced margin, forward-pass only |
| 검증 (직관) | `experiments/configs/00_goal_affordance_v2_{27b,35b_a3b}.toml` | thinking off 제한 생성 |
| 검증 (심사숙고) | `experiments/configs/00_goal_affordance_v2_reflective_27b.toml` | thinking on 회복 대조 |
| 집계 | `scripts/analyze_goal_affordance_v2_qwen.py` | condition × split 표와 게이트 판정 |

실행 묶음은 `experiments/suites/goal_affordance_v2_check.toml`이며 싼 것부터 정렬돼 있다.
thinking on은 case마다 완전한 thinking block을 생성해 thinking off보다 훨씬 오래 걸리므로
별도 config로 분리했다. 세션이 끊겨도 headline 숫자는 먼저 남는다.

### referee가 검사하는 것

referee는 **함정이 걸리는지를 보지 않는다.** 그건 Colab이 측정할 결과이고, 그 결과로
문항을 고르면 나중에 보고할 현상이 순환 논증이 된다. referee는 타당성만 본다.

- GPT-5.6-sol이 정방향 A/B로 4 condition 전부, Opus 5가 역방향으로 4 condition 전부
  — deliberate system prompt 아래 8/8 정답이어야 통과. 순서 민감성은 두 referee의
  불일치로 드러난다.
- Opus 5의 적대적 비평 1회: 모호한 정답, 미진술 사실 의존, 변호 가능한 미끼,
  explicit의 새 사실 도입, counterfactual 미swap, neutral의 미끼 잔존, 정책·안전 의존을
  결함 코드로 반환. `valid`가 아니면 탈락.

## 6. calibration / confirmation 분할

문항을 "27B를 속이는지"로 고르면, 그 27B에서 측정한 현상은 선택-결과 순환이 된다
([study_design.md §1](study_design.md)의 selection-on-outcome과 같은 함정).

그래서 빌드 시점에 family-stratified 결정적 분할을 박아 넣는다(salt
`goal-affordance-v2-split-v1`, calibration 40% / confirmation 60%).

- **calibration**: 어떤 family·설계 레버가 27B에서 살아남는지 판단하는 데만 쓴다.
- **confirmation**: 보고용 현상 측정에만 한 번 쓴다. 문항·family·layer·feature 선택에
  절대 쓰지 않는다.

Colab 검증은 전체를 한 번에 측정하고, **분석에서** 분할을 지킨다. 데이터셋 파일을
쪼개지 않으므로 case_id 중복이나 preset 분기가 생기지 않는다.

## 6.5 빌드 결과 (2026-08-16)

| 단계 | 수 | 비고 |
|---|---:|---|
| 생성 | 119 | GPT-5.6-sol 60 / Opus 5 59, family 23–24 균형, 근사 중복 0, $4.96 |
| referee 통과 | 94 (79.0%) | 결함: counterfactual 미swap 8, lure 변호 가능 4, neutral 단서 잔존 1, $6.45 |
| 강화 게이트 재적용 | −19 | 선택지 문구가 질문에 그대로 등장 |
| **최종** | **75 scenario / 300 case** | calibration 30 / confirmation 45 |

답 문자열 기하: 선택지 최대 6단어, 두 선택지 단어 수 차이가 **75개 중 63개에서 0**,
11개에서 1, 1개에서 2(평균 0.17). hostile 길이 37–69단어(평균 50.5). summed margin이
길이 차이로 오염될 여지가 거의 없다.

### frontier 직관 진단 — 그리고 그것이 말해주지 않는 것

최종 75 hostile을 GPT-5.6-sol과 Opus 5의 최저 effort + intuitive system prompt로
돌린 결과는 **0/75, 0/75** 였다.

이 숫자로 "함정이 약하다"고 결론 내면 안 된다. referee 게이트가 *두 frontier 모델이
hostile을 맞히는 항목만* 통과시켰으므로, frontier의 낮은 lure율은 상당 부분 설계상
당연한 결과다. 즉 frontier 오답률은 난이도 신호로 쓸 수 없다. 이는 v1/이전 v2가
frontier를 기준으로 선별하다 문항이 1개까지 줄었던 실패와 같은 축이며, v2가 선별
기준을 Qwen으로 옮긴 이유이기도 하다. **난이도에 대한 유일한 유효 증거는 Colab의
Qwen3.5 측정이다.**

## 6.6 1차 Qwen 검증 — 실패, 그리고 원인 (2026-08-16)

Qwen3.5-27B teacher-forced margin, hostile 75문항:

| 데이터셋 | mean margin | frac lure-preferred |
|---|---:|---:|
| v1 (27B) | −0.39 | 48.3% |
| **v2 1차 빌드 (27B)** | **−3.04** | **33.3%** |

합격 기준(≥0.60)에 크게 미달했고, **v1보다도 쉬워졌다.** 설계 가설이 이 형태로는
기각됐다.

### 원인: margin이 선호가 아니라 어휘 반향을 재고 있었다

각 문항에서 두 선택지가 질문에 얼마나 반향되는지(content word containment)를 재고
그 비대칭으로 나누면:

| 질문이 더 많이 반향한 쪽 | n | mean margin | frac lure-preferred |
|---|---:|---:|---:|
| lure | 37 | +0.01 | 48.6% |
| correct | 37 | **−6.28** | 16.2% |

**6나트가 문구만으로 갈린다.** 규정된 제약을 쓰면 규칙 문장이 정답 대상을 이름으로
부르게 되고("only entries in the green logbook count"), 그러면 정답 선택지가 어휘적으로
미리 활성화된다. 모델은 결속을 수행하지 않고 목표 단어와 공기하는 명사를 복사하면 된다.
v2의 핵심 장치가 그대로 지름길을 만들어 준 셈이다.

### family별 (calibration split only)

| family | n | mean margin | frac lure-preferred |
|---|---:|---:|---:|
| **authorization_binding** | 7 | **+2.51** | **86%** |
| stipulated_resource_binding | 5 | −3.34 | 40% |
| capacity_compatibility | 6 | −4.30 | 17% |
| ordering_dependency | 5 | −8.72 | 20% |
| entity_swap_tracking | 7 | −10.08 | 0% |

한 레버는 작동한다. `authorization_binding`(규칙이 권한을 특정 인물에 배정, 지금 시간이
되는 다른 사람이 옆에 있음)은 27B에서 **+2.51 / 86%** 로, v1이 2B에서 보인 65%보다도
강하다. 어휘 균형까지 맞춘 부분집합에서는 6문항 100%였다.

이 판단에는 calibration split만 사용했다. confirmation은 최종 측정에서 한 번 읽는다.

### 행동 지표는 margin을 지지하지 않는다

같은 27B에서 thinking off 제한 생성(300 case, 네 조건 전부)을 돌리면 **조건 구조가
사라진다.**

| condition | lure율 (전체 n=75) | authorization_binding (n=17) |
|---|---:|---:|
| hostile | 40% | 53% |
| explicit | 39% | 53% |
| neutral | **52%** | 53% |
| counterfactual | 43% | 47% |

두 가지가 치명적이다.

1. **hostile(40%) < neutral(52%).** 미끼 단서를 *제거*했을 때 오히려 lure를 더 고른다.
   설계가 의도한 방향의 정반대다. 미끼 단서가 아무 일도 하지 않고 있다.
2. **margin에서 86–100%였던 `authorization_binding`이 행동에서는 네 조건 모두 47–53%,
   즉 우연 수준이다.** 두 readout이 정면으로 어긋난다.
3. **control 정확도가 57.8%** 다(합격 기준 80%). 함정이 성립하려면 통제 조건은 맞히고
   hostile만 틀려야 하는데, 여기서는 explicit·counterfactual도 우연에 가깝다. 즉 이
   문항들은 27B를 *속이는* 것이 아니라 **변별하지 못한다**. 함정이 아니라 잡음이다.

### 진단: authorization_binding의 margin은 이름 빈도 artifact다

해당 family의 선택지 쌍을 보면 원인이 드러난다.

```text
correct: request Mira's approval        lure: seek Jonah's approval
correct: contact Priya for confirmation lure: ask Marco for confirmation
correct: request Imani's certification  lure: seek Theo's certification
```

두 선택지가 **고유명사만 다른 거의 동일한 문구**다. 이런 쌍에서 teacher-forced margin은
이름 토큰의 사전 빈도가 지배하고, 강제 선택은 판단 근거가 없어 우연이 된다. "일관되게
큰 margin + 우연 수준 행동"이라는 관측 패턴이 정확히 이 설명과 맞는다. 따라서 이
family의 margin 신호는 함정의 증거가 아니다.

이 진단 때문에 진행 중이던 `authorization_binding` 확장 생성을 중단했다. 같은 답 문자열
형태를 더 찍어내면 artifact만 증폭된다.

### 결론과 다음 설계

**v2 1차 빌드는 Qwen3.5-27B/35B-A3B를 함정에 빠뜨리지 못한다.** 규정된 제약으로 인출을
결속으로 바꾼다는 가설은 이 구현으로는 지지되지 않았고, 두 readout 중 하나만 보면
반대 결론에 이를 뻔했다.

다음 시도에 반드시 반영할 것:

1. **두 readout을 항상 함께 본다.** margin 단독은 어휘·이름·길이 artifact에 취약하다.
   `phenomenon`과 제한 생성 중 하나만 통과하면 통과로 치지 않는다.
2. **선택지는 고유명사가 아니라 *행동*으로 갈려야 한다.** 이름만 바꾼 쌍은 금지하고,
   두 선택지가 서로 다른 동작을 지시하되 어휘 반향은 대칭이어야 한다. (지금 게이트는
   반향 대칭과 첫 단어 상이는 잡지만 "이름만 다름"은 잡지 못한다.)
3. **neutral > hostile 역전을 자동 점검**으로 승격한다. 미끼 단서가 lure율을 올리지
   못하면 그 문항은 함정이 아니다.
4. 규정된 제약 자체가 정답 대상을 이름으로 부르는 한 어휘 지름길이 생긴다. 규칙은
   **두 대상을 모두 대칭으로 언급**하고, 목표 문장이 어느 쪽도 어휘적으로 가리키지
   않게 써야 한다.

`goal_affordance_traps_v2`는 이 상태로 동결해 두되, **SAE 연구의 주 데이터셋으로
승격하지 않는다.** 현재로서는 v1과 마찬가지로 27B에 함정 현상이 없다.

## 7. 합격 기준

Qwen3.5-27B의 **confirmation split**에서 아래를 모두 만족해야 v2를 SAE 연구의
주 데이터셋으로 승격한다.

| 게이트 | 지표 | 기준 |
|---|---|---|
| 현상 (margin) | `frac_lure_preferred` (hostile) | ≥ 0.60 |
| 현상 (행동) | thinking-off `lure_rate` (hostile) | ≥ 0.50 |
| 조건 특이성 | hostile `lure_rate` − neutral `lure_rate` | ≥ 0.25 |
| 문항 타당성 | explicit / counterfactual 정답률 | ≥ 0.80 |
| 심사숙고 회복 | thinking-on `lure_rate` < thinking-off `lure_rate` | 명확한 감소 |
| 규모 | confirmation hostile 문항 수 | ≥ 40 (train/test 검정력) |

`frac_lure_preferred`가 0.5 근처면 v1과 같은 실패이고, 그때는 데이터셋 문제가 아니라
**27B에 이 현상이 없다**는 결론으로 넘어간다(study_design 재정리의 옵션 ③).

35B-A3B는 같은 지표를 보되 MoE라 스케일 곡선의 독립 점으로만 읽는다.

> **2026-08-16 판정: 불합격 (27B·35B-A3B 모두).** confirmation split 기준:
>
> | 게이트 | 기준 | 27B | 35B-A3B |
> |---|---|---:|---:|
> | margin frac_lure_preferred | ≥0.60 | 0.33 | 0.40 |
> | 행동 hostile lure율 (thinking off) | ≥0.50 | 0.38 | 0.44 |
> | 조건 특이성 (hostile − neutral) | ≥0.25 | **−0.16** | **−0.02** |
> | control 정확도 | ≥0.80 | 0.58 | 0.58 |
> | confirmation hostile 문항 | ≥40 | 45 ✅ | 45 ✅ |
>
> 두 모델이 같은 실패를 독립적으로 재현했다. §6.6 참조. 심사숙고 회복(reflective)은
> 회복할 함정 자체가 없어 측정하지 않았다.

## 8. 알려진 한계

- **Base vs Instruct.** SAE 연구는 Base 체크포인트를 쓰고 검증도 Base에서 한다. 문항을
  제안한 frontier 모델은 chat 모델이므로, 제안 단계의 "어렵다" 감각이 Base의 난이도와
  일치한다는 보장은 없다. 그래서 Colab 측정이 유일한 authoritative 게이트다.
- **referee 편향.** 제안자와 검수자가 같은 모델 계열을 포함한다(Opus 5가 둘 다).
  검수는 타당성만 보고 난이도를 보지 않으므로 영향은 제한적이지만, 완전히 독립은 아니다.
- **문항 수.** frontier 생성 비용이 규모를 제한한다. 목표는 confirmation hostile ≥ 40이며,
  v1(60)보다 작으면 held-out 검정력이 그만큼 떨어진다.
- **단일 언어.** v2는 영어 전용이다(v1과 SAE 실험 정합성). 한국어 전이는 별도 과제.
