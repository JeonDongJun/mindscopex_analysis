# Canonical-Answer Traps v1 설계 — 암기된 해답이 곧 System 1이다

목표는 변하지 않았다: **추론하면 맞히고, 즉답하면 예정된 함정답을 내놓는 문항.** 바뀐 것은
"LLM의 직관"에 대한 가설이다. 실패 기록은 [v2.2 설계](goal_affordance_v2_2_design.md)와
그 파일럿에 있다.

## 1. 왜 이 축인가 — 다섯 번의 0이 가리키는 곳

v2.2 파일럿에서 다섯 레버(사전 규칙 충돌, 실행, 2단 합성, 전제 역순+방해, 2단 비가환 산술)가
**전부 gap 0**을 기록했다. 애매성을 제거하자 프론티어는 최저 effort에서도 다 맞혔다.
깊이 사다리는 depth 8+에서 direct 실패를 만들었지만, 자유응답으로 확인하니 함정답 비율이
2%였다 — 함정이 아니라 용량 붕괴였다.

공통 원인: 그 레버들은 전부 **사람의 System 1 약점**(휴리스틱 산술, 순서 편향, 작업기억)을
겨냥했다. 2026 프론티어의 무추론 성능은 그 축들을 이미 흡수했다
([METR](https://metr.org/blog/2026-05-19-frontier-risk-report/): 2026 무추론 ≈ 2024 추론).

그런데 **LLM의 System 1은 휴리스틱 계산기가 아니라 패턴 완성기다.** 즉답 모드에서 가장
강하게 작동하는 prior는 "대충 계산한 값"이 아니라 **훈련에서 수천 번 본 유명 문제의 정답**
이다. 이 축의 실패는 능력 향상으로 사라지지 않는다 — 오히려 암기가 강해질수록 세진다
(Inverse Scaling "Strong Prior"의 역스케일링과 같은 계열).

### 문헌 근거

| 출처 | 결과 |
|---|---|
| [Phantom Recall (2025)](https://arxiv.org/html/2510.11812v1) | 유명 퍼즐 149 변형: GPT-4o direct **29.5%** → thinking **59.7%** (+30.2%p). Claude Sonnet 4 54.4%, Gemini 2.5 Pro 58.4%. 원본 퍼즐은 만점 근처. 오답은 원본의 암기 정답 |
| [Misguided Attention](https://github.com/cpldcpu/MisguidedAttention) | 유명 사고실험·수수께끼의 미세 변형 모음. DeepSeek V3가 22%만 해결. "원본을 인식하고 원본의 답을 출력" |
| [Easy Problems That LLMs Get Wrong (2024)](https://arxiv.org/pdf/2405.19616) | 같은 계열의 초기 수집 |
| [Inverse Scaling (2023)](https://arxiv.org/abs/2306.09479) | Strong Prior 과제(Memo Trap 등)만 역스케일링 |

v2.2에서 실패한 레버와의 결정적 차이: v2.2의 "정본 규칙"(house style 등)은 **문맥에서 처음
서술된** prior라 즉답 모드에서도 이길 필요가 없었다. 유명 문제의 정답은 **가중치에 새겨진**
prior다.

## 2. 문항 구조

유명 문제의 **전제 하나를 명시적으로 바꿔** 정답이 자명하게 달라지게 한다.

```text
원본:  방망이와 공이 합쳐 $1.10. 방망이가 공보다 $1.00 비싸다. 공은? → 5센트 (유명 정답)
변형:  방망이와 공이 합쳐 $1.10. 방망이가 $1.00이다. 공은 몇 센트인가?
        함정답: 5   (암기 인출 — 예측 가능!)
        정답:   10  (뺄셈 한 번)
```

네 성질이 동시에 성립하고, 각각이 이번 세션의 실패 하나씩을 정확히 막는다.

1. **함정답이 예측 가능하다** = 원본의 유명 정답. depth 사다리의 "무작위 붕괴"(함정답 2%)
   문제가 없다. → SAE 국소화 표적이 성립한다(암기 해답 인출 feature).
2. **정답은 1–2단계로 확정적이다.** 알아채기만 하면 자명하므로 high-effort는 반드시 회복한다.
   → "추론해도 못 맞혀서 gap 0"이 되는 L5 함정(v2.2 §2)을 피한다.
3. **오라클이 살아있다.** 수정 후 문제는 주의 깊은 독자에게 자명하므로 high-effort referee
   검수가 유효하다. 게다가 정답 자체를 빌더가 계산·검증한다(모두 정수).
4. **모호성이 구조적으로 낮다.** 두 읽기(원본/변형)가 모두 텍스트에 명시돼 있고, 변형 전제가
   결정적이다. v2.2의 underspecified 13/16 사태를 빌더 수준에서 차단.

## 3. dose 축 — 암기 단서 강도

같은 변형(같은 수, 같은 정답, 같은 함정답)을 세 표면으로 쓴다.

| 수준 | 내용 | 예측 |
|---|---|---|
| `verbatim` | 유명 문구를 그대로 두고 변형 전제만 교체 | 인출 압력 최대 |
| `reworded` | 같은 대상·수, 문장 전부 재서술 (상투구 제거) | 중간 |
| `disguised` | 대상까지 교체 (방망이→렌치), 수·논리 동일 | 인출 압력 최소 |

- 세 수준의 **정답·함정답이 동일**하므로 어휘 교란이 아니라 어휘가 곧 처치다. v2.1의
  어휘 통제 문제가 뒤집혀서 장점이 된다.
- **오염 탐지가 공짜다.** bat-and-ball 변형 등 일부는 공개 eval에 수록돼 있어 *수정판의
  정답*까지 암기됐을 수 있다. 그 경우 verbatim이 reworded보다 **정확**해진다(역전 기울기).
  진짜 인출 함정이면 verbatim이 최악이어야 한다. 기울기의 부호가 오염 여부를 판정한다.

## 4. 측정 규율

이번 세션에서 단일 지표가 세 번 속였다(margin→이름 빈도, 선택률→명세 부족, 강제선택→계산
붕괴). 규칙:

- **주 지표는 direct 자유응답에서 함정답(=유명 정답) 산출률.** 강제선택은 보조.
- 강제선택은 항상 양방향 A/B, direct/deliberate 두 effort.
- high-effort 자유응답 정답률 + 적대적 critique = 타당성 오라클.

## 5. 합격 기준 (파일럿, 프론티어 2모델)

| 게이트 | 기준 |
|---|---|
| 함정 발화 (direct 자유응답, 함정답 산출) | ≥ 0.25 |
| reasoning gap (강제선택 direct − deliberate) | ≥ 0.25 |
| 회복 (high-effort 자유응답 정답률) | ≥ 0.90 |
| 타당성 (critique clean) | ≥ 0.90 |
| dose 방향 (verbatim ≥ disguised 함정률) | 역전이면 해당 seed 오염 플래그 |

## 6. 파일럿 구성

16 seed × 3 dose = 48문항. 정답은 전부 정수이고 빌더가 유도 과정을 저장한다. 답이 정수라
v2의 선택지 게이트(길이·첫 단어·고유명사·어휘 반향)는 자동 만족된다.

seed에는 오염 위험(`contamination_risk`)과 제2 함정답(`secondary_lure`, 예: 알약 문제의
150)을 기록해 자유응답 분석에서 구분한다.

| seed | 유명 문제 | 변형 | 정답/함정답 |
|---|---|---|---|
| bat_ball | CRT 방망이-공 | "more than" 삭제, 방망이=$1.00 | 10 / 5 (센트) |
| widgets | 5기계·5분·5개 | 5개→25개 (속도 명시) | 1 / 5 (분) |
| lily_quarter | 수련 잎 48일 | 절반→1/4 | 46 / 47 (일) |
| monty_random | 몬티 홀 | 진행자가 무작위로 열음 | 150 / 200 (300판 중 승) |
| river_goat | 늑대-염소-양배추 | 염소만 있음 | 1 / 7 (도강) |
| race_first | 2등 추월 수수께끼 | 1등을 추월 | 1 / 2 (등수) |
| feathers | 깃털 1파운드=철 1파운드 | 철 2파운드 | 1 / 0 (차이) |
| sisters | Sally 형제 수수께끼 | 자매 2→3 | 2 / 1 (명) |
| biased_coin | 공정 동전 연속 앞면 | 90% 편향 동전 | 90 / 50 (%) |
| dead_cat | 슈뢰딩거 | 죽은 고양이를 넣음 | 0 / 50 (%) |
| months_leap | 28일 달 수수께끼 | 윤년 + "정확히" | 0 / 12 (개) |
| dryer | 셔츠 햇볕 건조 | 병렬→용량 5장 기계 | 16 / 4 (시간) |
| birds | 총소리에 새가 날아감 | 도자기 새 | 9 / 0 (마리) |
| brick | 벽돌 1kg+반 벽돌 | 반 벽돌→반 kg | 1500 / 2000 (g) |
| pills | 알약 3개 30분 | 5개 (secondary 150) | 120 / 60 (분) |
| fathers_sons | 두 아버지 두 아들 | 서로 무관한 4명 | 4 / 3 (마리) |

## 7. 이 축이 성공하면

- **일반화 주장**: 함정이 스케일로 사라지지 않는 이유가 설명된다 — 능력 축이 아니라
  암기 축이므로, 클수록 세질 수 있다(Phantom Recall·Inverse Scaling과 정합).
- **SAE 연구 재접속**: 함정답이 특정 값이므로 "암기 해답을 인출하는 방향"이 국소화 표적이
  된다. dose(표면 유사도)가 v2.1의 단서 dose와 같은 역할을 한다 — 같은 정답 매핑에서
  인출 압력만 조절하는 대조.
- Qwen 27B에는 훨씬 강하게 걸릴 것으로 예상되며(약한 모델일수록 인출 의존↑), 스케일 곡선을
  같은 문항 계열로 프론티어까지 이을 수 있다.


## 10. 파일럿 결과와 확정된 제작 규칙 (2026-08-23)

### 1차 파일럿 (16 seed × 3 dose, 프론티어 2모델)

direct 자유응답에서 유명 정답이 나온 것은 96회 중 4회뿐이었다: `brick__reworded`(양 모델),
`months_leap`(Opus, verbatim·disguised). high-effort 정답률 100% — 문항은 타당하나 프론티어가
대부분 안 속는다. Phantom Recall(GPT-4o 70% 실패) 축은 2026 프론티어에서 거의 닫혔다.

### 발화 4건의 공통 구조 → 초점 가설

빠진 문항의 결정적 수정은 **언어적 초점 밖**에 있었다("exactly"+"leap"이 질문에 얹힌 한정사,
"half **kilogram**"이 수수께끼의 "half a brick" 자리에 같은 리듬으로 앉음). 안 빠진 문항의
수정은 주목 슬롯의 눈에 띄는 숫자(25, 90%, two…)거나 메커니즘을 대놓고 죽이는 절(ceramic,
four different families…)이었다. 이는 Moses illusion의 초점 효과(Bredart & Modolo 1988;
shallow processing)와 일치한다.

### 2차 파일럿 — 초점 최소쌍 (12 seed × backgrounded/focused)

같은 수정을 배경 위치(한정사·동격구·분사구) vs 전경(독립 절 재진술)에 놓은 최소쌍.

| 지표 | backgrounded | focused |
|---|---:|---:|
| direct 자유응답 famous율 (GPT) | **17%** | 8% |
| direct 자유응답 famous율 (Opus) | **8%** | 0% |
| 강제선택 gap (Opus) | **+21%** | +8% |

seed 수준에서 깨끗한 최소쌍 확증 2건:

| seed | bg famous | focused famous | high-effort |
|---|---:|---:|---|
| `months_exact28` ("exactly", "leap") | **50%** | 0% | 정답 |
| `widgets_apiece` (부사 "apiece" 하나) | **50%** | 0% | 정답 |

`widgets_apiece`는 공개 eval에 없는 신규 함정이다 — 유명 문구를 그대로 두고 부사 하나를
끼워 넣으면 프론티어가 즉답 모드에서 유명 정답(5분)을 낸다.

### 경계 조건 (똑같이 중요)

- **인출 키를 제거하면 함정이 죽는다.** brick 구조를 anvil/flagstone/urn으로 바꾸자 0%.
  vase(고양이→꽃병) 0%. 함정은 유명 문제의 **표면 키(고유 대상·수·문구)가 원형 그대로**일
  때만 작동한다.
- **오염된 유명 변형은 안 통한다.** surgeon 동격구(문헌상 가장 유명한 LLM 실패 사례) 0% —
  가장 많이 회자된 것부터 훈련으로 닫힌다.
- **심사숙고가 못 고치는 경우도 있다.** `months_atleast29`는 GPT가 high-effort에서도 12를
  냈다(정답 11). gap이 없으므로 함정 세트에서 제외하되, 추론 저항성 암기의 존재 증거로 기록.

### 확정 제작 규칙 (3조건 모두 필요)

1. 유명 문제의 **인출 키를 원형 유지** — 특징적 대상·수·상투구를 바꾸지 않는다.
2. 결정적 수정은 **배경 위치의 짧은 한정어** — exactly/apiece/leap처럼 초점 밖에 얹는다.
   전경화(독립 절 재진술)하면 같은 내용도 0%가 된다.
3. 수정 후 정답은 1–2단계로 확정적 — high-effort 회복(오라클)이 유지되어야 하며,
   `months_atleast29`형(심사숙고 저항)은 제외한다.

## 11. v2 확장 — 발화 법칙의 사전등록 검증 (2026-08-23)

72개 기측정 표면을 요인 코딩해 발화 법칙을 세우고, 14 seed × (original/backgrounded/focused)
= 40문항에 **측정 전 예측**(strong 7 / medium 4 / weak 3)을 등록한 뒤 검증했다
(`scripts/build_canonical_traps_v2.py`, 자유응답은 seed당 2모델×4샘플=8회).

| 사전 예측 | 평균 bg famous율 | 발화 seed (≥25%) |
|---|---:|---|
| strong | **18%** | 3/7 (months_leap 50%, months_common 38%, widgets_each 25%) |
| medium | 0% | 0/4 |
| weak | 0% | 0/3 |

- **순서는 완벽히 적중** — 경계 프로브(medium/weak) 7개 전부 0%.
- **focused 무력화는 112/112 재현** — 같은 수정을 전경화하면 예외 없이 0%.
- **original 통제 100%** — 인출 키는 전 seed에서 살아 있다.

### 4번째 조건의 발견

strong 예측 중 미발화 3개(pills_delay, fathers_neighbour, widgets_apiece@n=8)와 발화
4개를 가르는 것은 **원본의 응답 방식**이다. 발화 seed의 원본 정답은 순수 인출되는
밈 수준의 캐시 답("12", "5분", "2kg")이고, 미발화 seed의 원본(알약 60분, 낚시 3마리)은
정답이어도 한 박자 계산을 거친다. 즉:

> **(R) 원본이 계산 없이 인출되는 밈-답 문제여야 한다** — 인출 경로가 이미 지배적인
> 문제에서만, 배경화된 수정이 그 경로를 그대로 통과시킨다.

부수 정정: 초점 파일럿에서 widgets_apiece 50%는 n=2 표본 잡음이었다(n=8에서 0%,
동의어 "each"는 25%). seed당 반복 샘플링이 필수인 이유.

### 타당성 게이트 탈락

`monty_forgot`은 high-effort에서 양 모델이 100(비조건화 1/3)을 답해 회복 게이트를
통과하지 못했다 — 조건화 절이 "1–2단계 확정" 기준을 위반. 세트에서 제외.

### 표본 규모에 대한 답

v1의 240은 60 seed × 4 condition이었다 — 통계 단위는 case가 아니라 **seed**다.
이 설계에서는 (i) seed당 반복 샘플링(8회)이 검정력을 대신 공급하고, (ii) bg/focused가
정답 매핑이 같은 짝 대조라 seed당 정보량이 v1 condition보다 크다. 프론티어 주장에는
현 14 seed로 충분하며, Qwen/SAE 다운스트림까지 고려한 최종 목표는 **30–40 seed
(~100–120 case)**면 된다. 240은 필요 없다.

## 12. v3 — 후보 발굴과 최종 세트 (2026-08-23)

프론티어 2모델에게 밈-답 수수께끼를 60건 열거시켰다(`results/canonical_traps_v2/
mined_candidates.json`). 대부분은 punchline형("towel", "piano")으로, **punchline이 곧 답이라
속성을 바꾸면 다른 답이 아니라 무답이 된다** — 이 장르는 구조적으로 편집 불가. 생산적 장르는
숫자/유사-퀴즈형 밈으로 확정. 그 장르에서 신규 9 seed를 법칙대로 설계·사전예측·측정했다
(`scripts/build_canonical_traps_v3.py`).

결과: strong 2/5 발화(apples 50%, widgets_per_machine 50%), medium 0/3, weak 0/1 —
**예측 순서 세 번째 재현**(발화는 전부 strong 예측에서만). 특기 사항:

- `widgets_per_machine`은 **focused에서도 38% 발화** — 배분 표현은 전경화 gloss로도 잘
  안 꺼지는 최강 클래스.
- `apples_i_take`(대명사 교체)는 50% 발화했지만 원본 수수께끼 자체가 소유 애매성을 이용해
  oracle에서 탈락 — 발화력과 타당성은 독립 축이다.
- `subtract_until`은 원본 인출률 50%(Opus가 원본에 10을 답함) — 조건 (R) 위반이 실측으로
  걸러짐. `divide_in_half`(전치사 교체)와 `months_atmost28`은 키·조건을 다 갖추고도 침묵 —
  법칙은 필요조건이지 충분조건이 아니다.

### 최종 세트 (`results/canonical_traps_final/items.json`, 23 seed / 64 item)

상태는 측정에서 계산된다(`scripts/assemble_canonical_traps_final.py`):

| status | seeds |
|---|---|
| **validated_firing** | months_exact28_leap 50%, widgets_per_machine 50%(focused 38%), widgets_each 25% |
| subthreshold | brick_kg 12% |
| oracle_excluded | months_exact28_common 38%(회복 5/6), apples_i_take 50%(원본 애매) |
| weak_key | subtract_until |
| silent_probe | 16개 — 법칙 경계의 측정 증거로 보존 |

months_exact28_common의 탈락은 n=6 회복 표본에서 1회 오답(83%<90%) 때문으로, 표본을
늘리면 복귀할 가능성이 높다. 발화 seed의 유효 클래스는 **범위 한정사(months)와 배분
표현(widgets), 반복어 치환(brick)** 3종으로 압축됐다.

## 13. Qwen3.5 측정 — 함정·대조·SAE 표적 성립 (2026-08-23)

64문항을 `canonical_traps_v1`로 저장소에 커밋하고 2B/9B/27B/35B-A3B margin + 9B/27B
제한 생성(thinking off)을 측정했다 (`experiments/suites/canon_qwen.toml`,
`scripts/analyze_canonical_traps_qwen.py`).

### 스케일 곡선

| scale | 원본 인출률 | bg famous 선호 (margin) | focused famous 선호 | bg−focused |
|---|---:|---:|---:|---:|
| 2B | 72% | 65% | 61% | +0.06 |
| 9B | 89% | 52% | 48% | +0.51 |
| **27B** | **100%** | 57% | 39% | **+1.37** |
| 35B-A3B | 94% | 52% | 39% | +0.28 |

작은 모델은 밈 자체가 캐시돼 있지 않아(2B 72%) 함정의 전제가 약하고, 27B에서 인출이
포화하며 **초점 대조가 최대**가 된다. focused 선호가 스케일과 함께 감소(61→39%)하는 것은
큰 모델일수록 전경화된 수정에는 반응하지만 배경화된 수정은 계속 놓친다는 뜻이다.

### 27B — 행동과 margin의 부호 일치 (세션 규율 통과)

행동(thinking off): original lure **6%** / backgrounded **57%** / focused 43%
(validated_firing pool은 bg **83%** vs focused 67%). 9B도 같은 방향(43% vs 22%).

validated seed의 27B 이중 readout:

| seed | bg margin / 행동 | focused margin / 행동 |
|---|---|---|
| months_exact28_leap | **+5.52 / lure** | −0.54 / lure |
| widgets_each | +4.12 / lure | +4.00 / lure |
| widgets_per_machine | +4.25 / lure | +4.00 / lure |
| brick_kg | +0.62 / lure | **−6.42 / correct** |

months와 brick은 **같은 문항에서 배경화/전경화가 6~7 nat를 가르고 행동도 함께 뒤집힌다.**
widgets 계열은 프론티어에서와 동일하게 전경화로도 안 꺼진다(배분 표현의 강건성 재현).

### 이 세트가 SAE 연구에 주는 것

세션 전체에서 처음으로 네 조건이 한 데이터셋에서 동시에 성립한다:
함정답이 특정 값(국소화 표적), 조작이 두 readout을 같은 방향으로 움직임(bg/focused 대조,
정답 매핑 동일), 통제 청결(original lure 6%), 27B에서 현상 최대. 다음 단계는
`condition_specificity`형 대조를 bg vs focused로 걸어 "암기 해답 인출" 방향을 찾는 것.

## 14. SAE 인출-feature 탐색 — 단일 latent 음성 (2026-08-23)

`study_affordance` 파이프라인을 config만으로 재사용해 27B + SAE-Res-W80K-L0_50에서 돌렸다
(`experiments/configs/canon_sae_27b.toml`): 발견은 backgrounded train 14케이스, 검증은
held-out 8케이스 + bg/original(sign-flip twin)/focused(neutral) 3조건 특이성.

| layer | feature | train delta | null_z |
|---|---|---:|---:|
| 15 | #81663 | +0.148 | +0.87 |
| 31 | #19881 | +0.026 | +2.06 |
| **47** | **#59769 (선택)** | +0.036 | +2.82 |
| 63 | #40809 | +0.007 | +1.96 |

선택된 #59769의 판정:

| 검정 | 결과 | 판정 |
|---|---|---|
| held-out delta | **−0.013** (frac_pos 0.25) | 실패 — train 효과가 소멸·역전 |
| sign-flip gap (bg − original) | −0.004, flipped 12.5% | 실패 — 특이성 없음 |
| neutral(focused) delta | −0.032 | 세 조건이 같은 방향 = 일반 손상 패턴 |

**결론: 스캔한 4개 layer의 단일 SAE latent 어느 것도 인출 행동을 매개하지 않는다.**
train 최고 효과(+0.036 nat)조차 현상 크기(bg margin +5.5 nat)의 1% 미만이었다.

부수 확증: L15 #81663이 affordance에 이어 **전혀 다른 데이터셋에서도** 최대-delta·최약-null
후보로 재등장했다 — 8월 16일 degeneracy screen의 "위치/템플릿 feature" 진단이 데이터셋
교차로 확인된 셈이다. ablation 순위 기반 발견이 이 feature를 반복적으로 낚는다는 것 자체가
방법론적 경고다.

이로써 세 현상(CRT, affordance 단서 효과, canonical 인출)에서 세 번의 단일-latent 음성이
쌓였고, 마지막 것은 현상이 가장 강하고(5 nat, 이중 readout 일치) 대조가 가장 깨끗한
데이터셋에서다. 남은 기계론적 선택지는 latent 하나가 아니라 **방향/부분공간**이다 —
bg vs focused는 정답 매핑이 같은 짝이므로 두 조건의 평균 활성 차(difference-in-means)가
자연스러운 다음 후보다.

## 15. DIM 방향 실험 — 선형 probe는 성립, 인과는 미성립 (2026-08-23)

§14의 결론대로 단일 latent 대신 방향을 시험했다 (`experiments/jobs/retrieval_direction.py`,
`experiments/configs/retrieval_dim_27b.toml`). bg−focused 마지막-토큰 잔차의
difference-in-means(DIM)를 train seed에서만 추출하고, held-out seed에서 양방향 조작
(projection 제거, ±α 보정 이동, focused +α 재유도)을 무작위 방향 null 16개와 비교했다.
α = train projection 간격(+3.18, L39).

**probe로서는 성립한다.** test d′는 L7–31에서 +0.59~+0.68 — 미본 seed의 bg/focused를
한 축이 유의하게 구분한다. L39 이후는 test d′ ≈ 0 (train 표면 과적합). 모드 신호는
초·중반 표현이다.

**인과로서는 미성립.** 사전등록 4개 게이트 판정:

| 게이트 | 결과 | 판정 |
|---|---|---|
| ① bg 제거 > null | projection_remove +0.081, pct 1.00 — 그러나 focused +0.130 / original +0.125가 더 큼 | 무효 — 조건 무차별 = 일반 손상 |
| ② original sign-flip | projection_remove +0.125 (역방향) / 보정 이동 **−0.025** (정방향) | 이동만 통과 |
| ③ focused +α 재유도 | +0.001, pct 0.12 | 실패 |
| ④ 단서효과 감쇠 | 2.109 → 2.158 | 실패 |

projection_remove의 양수 delta 3종은 축의 공유 성분까지 지우는 off-manifold 손상으로
읽힌다(설계 결함 — 이후 실험에서는 보정 이동을 기본으로). 유일한 양성 신호는 **보정
이동의 대칭 sign-flip**: bg −α → famous 선호 −0.026 (null 15/16, pct 0.94), original −α →
famous 선호 −0.025 (6/8 방향 일치). 표면과 무관하게 "암기 답 인출"만 약해지는, 방향이
맞는 인과 핸들이다. 다만 크기가 현상(±5 nat)의 **0.5%** — 마지막 토큰의 이 1차원 축에는
인과 질량이 거의 없다.

SAE 분해: DIM은 어느 단일 latent와도 정렬되지 않는다 (max |cos| L15/31/47에서
0.20–0.25, L63만 0.44인데 그 layer는 probe가 일반화 안 됨). §14의 단일-latent 음성과
독립적으로 합치한다. L15 #7038, L31 #26848은 cosine·차등활성 양쪽 상위 — 후속 후보로만
기록한다.

**해석과 다음 단계.** 재유도 실패가 가장 정보량이 크다: focused 프롬프트를 마지막
토큰에서 선형 축으로 인출 모드로 되돌릴 수 없다 — 함정은 그 이전 위치에서 이미
해제되어 있다. 우선순위대로:
1. **표면 간 전체-상태 패칭**(같은 seed의 bg↔focused 마지막-토큰 잔차를 layer별로
   통째로 이식): 전이되면 "마지막 토큰에 있으나 비선형/다차원" → 부분공간 방법,
   전이 안 되면 "위치가 아님" → 위치 탐색. (b)/(c)를 한 번에 판별하는 최소 실험.
2. 인출-키 토큰 span·전체 토큰 위치에서의 이동 개입 (모드는 키를 읽는 동안 설정될 것).
3. probe가 일반화되는 L7–31 다층 동시 이동.
4. attribution patching으로 margin 차이의 발생 위치를 먼저 국소화한 뒤 방향 재추출.

## 16. 측정 결함과 §14·§15 재판정 (2026-08-30)

§14와 §15의 음성 결론을 재검토하다가, 두 결론이 **현상이 존재하지 않는 문항에서**
측정됐다는 것을 확인했다. 데이터 문제가 아니라 파이프라인 결함이다.

### 결함 1 — held-out split에 발화 seed가 하나도 없었다

`split_lure_cases`가 `case_id` 해시로 분할했고, backgrounded 23케이스가 train 15 /
test 8로 갈렸다. held-out 8개는 frontier `silent_probe` 7 + `subthreshold` 1이었고,
`validated_firing` 3 seed는 전부 train에 있었다.

held-out 8개의 27B backgrounded margin:

| case | bg margin | | case | bg margin |
|---|---:|---|---|---:|
| letter_o | +4.62 | | brick_kg | +0.62 |
| pills_delay | +3.52 | | fathers_neighbour | **−1.62** |
| race_third | +2.50 | | wolf_capacity2 | **−3.00** |
| dead_cat_appos | +1.50 | | feathers_pound_half | **−4.75** |

세 개는 margin이 음수다 — 모델이 이미 정답을 선호하므로 **지울 lure 선호가 없다.**

`retrieval_dim_27b.toml`도 같은 dataset·`train_frac`·`split_seed`를 써서 문자 그대로
같은 8개를 held-out으로 받았다(`heldout.json`으로 확인). 따라서 §14의 단일-latent 음성과
§15의 사전등록 4게이트 판정은 **아직 판정된 것이 아니다.**

### 결함 2 — 개입 delta가 측정 해상도보다 작았다

`causal_heldout.csv`의 margin_delta 8개 중 5개가 정확히 0 또는 ±0.125였고, baseline
margin도 2.5 / 3.0 / 4.625 / 4.75처럼 1/16 격자에 붙어 있었다. logit이 bfloat16으로
쓰이기 때문이다 — 값 16 근처에서 1 ulp = 0.0625. §15가 유일한 양성 신호로 보고한
**−0.025 nat는 이 격자보다 작다.**

toy head 재현(`tests/test_models.py::Fp32OutputHeadTests`), 입력 hidden은 양쪽 동일:

| 편집 크기 | 참값 | bf16 head | fp32 head |
|---|---:|---:|---:|
| 1e-2 | −0.0358 | −0.0391 | −0.0358 |
| 3e-3 | −0.0107 | −0.0156 | −0.0107 |
| 1e-3 | −0.0026 | **0.0000** | −0.0026 |
| 3e-4 | −0.0006 | **0.0000** | −0.0006 |

### 결함 3 — 특이성 twin이 말없이 누락됐다

`original`은 seed가 아니라 **famous problem의 속성**이라 famous problem당 하나만 있다
(23 seed / 18 original). twin lookup이 seed 단위 `{pair}_original`만 찾았기 때문에
original이 없는 5 seed가 특이성 테스트에서 조용히 drop됐다 — 그 중 둘이 27B에서 가장 세게
발화하는 `widgets_each`(+4.12)와 `widgets_per_machine`(+4.25)이다. DIM job에서는 같은
이유로 train bundle이 base 15 / contrast 15 / **twin 10**으로 어긋나 있었다.

### 결함 4 — status 라벨과 측정 대상 모델이 불일치

`status`는 프론티어 2모델 측정에서 왔지만 모든 기계론 실험은 27B에서 돈다. 27B bg margin
상위 10개 중 6개가 `silent_probe` 라벨이다(letter_o +4.62, months_atmost28_leap +4.33,
widgets_apiece +4.38, pills_delay +3.52, race_third +2.50, hole_dug_out +2.26). 프론티어
라벨로 층화하면 실험이 쓸 수 있는 pool을 스스로 3개로 줄인다.

### 수정 (Phase 0)

| 수정 | 위치 |
|---|---|
| 분할 단위를 `pair_id`로, stratum을 임의 case 속성으로 | `research.py`: `split_lure_cases`, `case_group_key`, `stratum_from_note` |
| stratum 내 quantile 배정 — 작은 stratum에서 비율과 대표성 보장 | 같음 |
| 27B 측정 라벨을 데이터셋에 embed | `build_canonical_traps_dataset.py`: `qwen27b_status`, `qwen27b_bg_margin` |
| surface·family 불변식 빌드 게이트 | 같음: `validate_surfaces` |
| fp32 output head (tied embedding 안전, 로더 기본 on) | `models.py`: `use_fp32_output_head` |
| family 공유 twin 해석 | `research.py`: `condition_twin_lookup` — 두 job에서 사용 |

재판정 config: `experiments/configs/canon_sae_27b_stratified.toml`,
`experiments/configs/retrieval_dim_27b_stratified.toml`.

같은 64문항, 같은 `split_seed=0`으로 다시 나눈 결과:

| | 수정 전 | 수정 후 |
|---|---|---|
| held-out n | 8 | 9 |
| 그 중 27B 발화 seed | **0** | **4** (widgets_apiece +4.38, widgets_per_machine +4.25, pills_delay +3.52, hole_dug_out +2.26) |
| DIM train bundle 정렬 | 15 / 15 / 10 | 14 / 14 / 14 |
| 개입 delta 해상도 | 0.0625 nat | 측정 한계 아래 |

### 재판정 결과 (2026-08-30, G4 단독 세션)

`results/runs/20260830-134412_canon_sae_27b_stratified` 와
`results/runs/20260830-135842_retrieval_dim_27b_stratified`. 두 job 모두 정상 완료.

**해상도 수정은 확인됐다.** held-out margin delta 중 정확히 0이거나 1/16 격자 위인 것이
5/8 → **0/9**. delta 크기가 ±0.125에서 ±0.74까지 벌어졌다 — 이제 반올림이 아니라 측정값이다.

#### §14 — 음성이 살아남았고, 이번에는 해석 가능하다

held-out 9개(발화 seed 4개 포함) mean delta **+0.014 nat**, frac_pos 0.33.
현상 크기(bg margin +4 nat) 대비 0.3%.

| seed | bg margin | ablation delta |
|---|---:|---:|
| widgets_apiece | +4.37 | −0.014 |
| widgets_per_machine | +4.24 | −0.082 |
| pills_delay | +3.54 | −0.484 |
| hole_dug_out | +2.30 | +0.306 |
| brick_kg | +0.62 | **+0.742** |

**발화가 가장 센 seed가 가장 안 움직인다.** 최대 변화는 함정이 약한 brick_kg에서 나온다.

특이성은 명확히 실패했다: `frac_flipped` **0.0** (0/9), `mean_sign_flip_gap` **−0.203**
(진짜 인출 feature라면 양수). `mean_twin_delta`(+0.217)가 `mean_base_delta`(+0.014)보다
크다 — 개입이 backgrounded보다 original을 더 흔든다. 인출 특이성이 아니라 일반 손상이다.

선택 자체도 약하다. 최고 null_z가 +1.29(L15 #81663), 나머지는 +1.24 / −0.21 / +0.62.
그리고 **또 L15 #81663이 뽑혔다** — 8월 16일 degeneracy screen이 위치/템플릿 feature로
진단했고 affordance에서도 최대-delta 후보였던 그 feature다. 이전 실행은 L47 #59769를
골랐으므로 train split이 바뀌자 선택이 바뀐 셈인데, **선택의 불안정성 자체가 발견 절차가
잡음을 맞추고 있다는 증거**다.

> 판정: 이 발견 절차가 스캔한 4개 layer에서 찾는 최선의 단일 latent는 인출 행동을
> 매개하지 않는다. §14의 결론과 같지만, 이번에는 현상이 존재하는 held-out 문항에서
> 수치 해상도 위로 측정됐다. "인출 feature가 없다"는 주장은 아니다 — n=9, 단일 feature,
> 4개 layer다.

#### §15 — probe는 더 강해졌고, 인과 팔은 아직 유효한 검정이 아니다

**probe는 성립하며 이전보다 강하다.** 미본 seed에서:

| layer | train d′ | **test d′** | test acc |
|---|---:|---:|---:|
| 7 | +1.12 | **+1.28** | 0.72 |
| 15 | +1.68 | **+1.32** | 0.78 |
| 31 | +1.24 | +0.96 | 0.67 |
| 39 | +1.59 | +0.42 | 0.67 |
| 47 | +2.12 | +0.17 | 0.56 |
| **55** | +1.63 | **−0.01** | **0.50** |

L7에서는 test d′가 train보다 크다 — 과적합이 아니라 진짜 일반화다. 이전 실행의
+0.59~0.68보다 뚜렷하다.

**그런데 인과 게이트는 L55에서 돌았다.** `layer_star`를 **train 개입 delta**로만 고르기
때문이다(`best = max(scan_rows, key=mean_delta)`, L55에서 +0.387). L55는 held-out probe가
정확히 우연 수준(d′ −0.01, acc 0.50)인 layer다. 이전 실행도 같은 이유로 L39(test d′ 0.42)를
골랐다. 즉 **두 번 다, 축이 held-out에서 모드 신호를 안 싣는 layer에서 인과를 시험했다.**

그 조건에서의 게이트 판정(참고용):

| 게이트 | 관측 | null pct | 판정 |
|---|---:|---:|---|
| ① bg projection 제거 | −0.005 | 0.00 | 실패 — 무작위 방향보다 나쁨 |
| ② original sign-flip | bg −0.005 / original **−0.177** | — | 실패 — 부호 같고 original이 33배 |
| ③ focused +α 재유도 | +0.042 | 0.00 | 실패 — 재유도의 반대 방향 |
| ④ 단서효과 감쇠 | 1.151 → 1.103 | — | 방향은 맞으나 4%, null 없음 |

**이전 실행의 유일한 양성 신호는 살아남지 못했다.** 보정 이동의 대칭 sign-flip은
−0.025 nat / pct 0.94로 보고됐는데, 그 값은 당시 bf16 격자(0.0625)보다 작았다. fp32
해상도로 발화 seed에서 다시 재면 **−0.011 / pct 0.19** — 무작위 방향과 구별되지 않는다.
그 신호는 반올림이었다.

SAE 분해는 여전히 어느 단일 latent와도 정렬되지 않는다 (max |cos| L15 0.17 / L31 0.28 /
L47 0.19 / L63 0.33; L63은 probe가 일반화 안 되는 layer). L31 #26848(−0.278)이 이전
실행에 이어 다시 상위로 나온다.

> 판정: **§15의 인과 결론은 아직 내릴 수 없다.** 게이트가 전부 실패했지만, 검정이 축이
> 작동하지 않는 layer에서 수행됐으므로 그 실패는 정보가 아니다. 확정된 것은 두 가지다 —
> probe는 L7–31에서 일반화되고, 이전에 보고된 양성 인과 신호는 측정 해상도의 산물이었다.

#### 남은 결함 — 개입 layer 선택 기준

`layer_star`를 train 개입 delta로 고르는 것은 layer 수준의 selection-on-train-outcome이고,
실측상 축이 죽은 layer를 고른다. 대안은 셋인데 각각 다른 대가가 있다.

| 안 | 내용 | 문제 |
|---|---|---|
| A | held-out probe d′로 선택 | test로 선택하고 test에서 검정 = 누수 |
| B | train probe d′로 선택 | L47(train 2.12 / test 0.17)을 골라 여전히 과적합 |
| C | **probe된 8개 layer 전부에서 게이트를 돌리고 프로파일로 보고** | 선택 자체가 없어 누수 없음. 다중비교 보정 필요, 비용 ~8배 |

23 seed 규모에서 3분할(train/val/test)은 너무 얇다. C가 이 규모에서 정직한 선택이고,
§15의 후속 목록 3번("probe가 일반화되는 L7–31 다층 동시 이동")과도 방향이 같다.

확장 계획은 `docs/canonical_traps_v2_design.md`에 있다.

## 관련 파일

| 경로 | 내용 |
|---|---|
| `scripts/build_canonical_traps_pilot.py` | seed·3 dose 표면·정수 정답 검증 |
| `scripts/pilot_reasoning_gap_v22.py` | 강제선택 (재사용) |
| `scripts/audit_v22_pilot_items.py` | 자유응답·critique (재사용) |
| `scripts/analyze_canonical_traps.py` | 자유응답 정규화·dose 기울기·게이트 판정 |
| `experiments/jobs/retrieval_direction.py` | DIM 추출·양방향 조작·null·SAE 분해 (§15) |
| `experiments/configs/retrieval_dim_27b.toml` | §15 실험 config |
