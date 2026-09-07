# Canonical-Answer Traps v2 확장 설계 — 발화하는 held-out을 목표로

v1의 설계 논리(인출 키 보존 + 배경화된 결정적 수정 + 1–2단계 회복)는 유지한다. 바뀌는 것은
**무엇을 세는가**다. v1은 "seed 30–40개"를 목표로 잡았지만, 그 숫자는 프론티어 주장의 단위였고
이 데이터셋의 실제 소비자는 27B SAE/방향 실험이다. 거기서의 검정력 단위는
**held-out split에 들어가는, 27B에서 실제로 발화하는 seed 수**다.

전제가 되는 파이프라인 결함과 그 수정은
[v1 설계 §16](canonical_traps_v1_design.md#16-측정-결함과-1415-재판정-2026-08-30)에 있다.

## 1. 왜 "30–40 seed"가 목표가 될 수 없나

v1 §11은 "프론티어 주장에는 14 seed로 충분, 최종 30–40 seed"라고 썼다. 그 계산에는
다운스트림이 빠져 있다. 실제 경로는 이렇다.

```text
전체 seed  ──split(0.6)──▶  held-out seed  ──발화 필터──▶  개입이 의미를 갖는 문항
```

v1을 이 경로에 넣으면 23 → 8 → **0** 이었다. 층화를 고쳐도 23 → 9 → 4 다.
"30 seed"를 채워도 30 → 12 → 5 언저리다 — 지금과 다르지 않다.

**병목은 총 seed 수가 아니라 발화 수율이다.** 27B 기준 실측 수율은 10/23 = 43%.

### 1.1 천장은 seed가 아니라 밈이다 (2026-09-06)

27B에서 발화하는 10개 seed는 **7개 family**에 몰려 있다 — months 2개, widgets 3개는 같은
밈의 편집 변형이다. `canonical_clean_twins_*_v1`은 이미 그 7개를 전부 쓰고 있으므로
**현 세트는 천장에 닿아 있다.** widgets/months에 네 번째 편집을 얹어도 독립 단위는 0개
늘어난다.

| | 수 |
|---|---:|
| 27B 발화 seed | 10 |
| 그 seed가 속한 family | **7** |
| clean-twin이 쓰는 semantic seed | 7 (전부) |

따라서 확장 = **새 밈**뿐이다.

### 1.2 개수보다 장르 (2026-09-06)

지금까지 발화한 밈은 하나도 빠짐없이 **숫자형 퍼즐 수수께끼**다. 그 위에서 찾은 feature는
"암기 답 인출"이 아니라 "이 장르의 인출"에 대한 증거다 — clean-twin 설계가 적어 둔 경고
(*"같은 family에 몰리면 일반 직관이 아니라 해당 문항군의 인출 신호로 부른다"*)의 장르판이다.
밈을 20개로 늘려도 전부 같은 장르면 주장 범위는 그대로다.

그래서 probe 세트에 장르 축을 넣고 빌더가 **최소 2개 장르**를 강제한다.

| 장르 | 성격 | 예 |
|---|---|---|
| `numeric_puzzle` | 답이 기억된 퍼즐 punchline 숫자 | bat-and-ball 5, snail 28 |
| `famous_constant` | 퍼즐 구조 없이 기억된 사실 | 성인 뼈 206, 피아노 건반 88 |

두 장르에서 같은 방향이 나오면 "암기 답 인출"이라 부를 근거가 생기고, 한쪽에서만 나오면
그 사실 자체가 결과다. 교과서 결과(복잡도 등)와 유명 인용구는 답이 정수가 아니라
binary-choice 채점 계약을 먼저 바꿔야 하므로 이번 세트에서는 제외했다.

## 2. 규모 산정 — 측정으로 역산 (2026-08-30 갱신)

필요한 seed 수는 검정하려는 효과 크기와 문항당 분산에서 나온다. v1의 분산 추정치는 쓸 수
없었다 — 개입 delta가 bfloat16 격자(0.0625 nat)에 갇혀 held-out 8개 중 5개가 정확히 0이었다.
그래서 Phase 0.5(재판정)를 먼저 돌려 fp32 해상도에서 실측했다.

> **문항당 sd = 0.352 nat** (held-out n=9, `canon_sae_27b_stratified`)

여기서 나오는 최소검출효과(MDE, paired two-sided α=.05, power .80):

| held-out n | MDE (nat) | +4 nat 함정 대비 |
|---:|---:|---:|
| **9 (현재)** | **0.33** | **8.2%** |
| 15 | 0.26 | 6.4% |
| 25 | 0.20 | 4.9% |
| 40 | 0.16 | 3.9% |

**이 표가 애초의 확장 논거를 뒤집는다.** 처음 계획은 "held-out 발화 seed 20개를 위해 후보
95개"였는데, 실측해 보니 **현재 n=9로도 현상의 8% 이상을 설명하는 단일 latent라면 이미
검출된다.** 검출되지 않았다. 즉 단일-latent 검정에 관한 한 지금 세트는 검정력 부족이
아니다 — 그 방향의 확장은 검출 바닥을 8% → 5%로 내리는 정도의 이득뿐이고, 그 대가는
발화 seed 61개(43% 수율에서 후보 ~140개)다. 비용 대비 이득이 맞지 않는다.

| 티어 | 목적 | held-out 발화 | 필요 발화 seed | 추가 후보 |
|---|---|---:|---:|---:|
| **현재** | 단일 latent ≥8% 배제 | 4 (전체 9) | 10 | — |
| **T1** | 다층 게이트 프로파일(§16 안 C)의 다중비교 여유 | 10 | 25 | +35 |
| T2 | 검출 바닥 5%, 부분공간 방법 | 20 | 50 | +95 |

**그래서 확장의 정당화가 바뀐다.** 문항을 늘려야 하는 이유는 단일-latent 검정의 검정력이
아니라 셋이다.

1. **다층 게이트 프로파일.** §16이 찾은 layer-선택 결함의 해법(8개 layer 전부에서 게이트를
   돌려 보고)은 비교 횟수를 8배로 만든다. 보정 후에도 신호를 볼 여유가 필요하다.
2. **방향/부분공간 방법.** DIM probe는 L7–31에서 test d′ 1.3으로 일반화한다. 부분공간
   차원을 하나 넘기려면 held-out item이 자유도보다 충분히 많아야 한다.
3. **발화 법칙의 일반성.** 지금 발화 seed 10개는 밈 6종(months·widgets·letter·pills·
   race·hole)에 몰려 있다. 클래스별 주장을 하려면 클래스당 seed가 더 필요하다.

sd 추정치의 한계도 적어 둔다. n=9에서 나온 sd이므로 상대오차가 25% 안팎이고, 값이
brick_kg(+0.74)와 pills_delay(−0.48) 두 항목에 크게 끌려 있다. T1 실행 후 재추정한다.

## 3. Route 1 — 이미 가진 것에서 회수 (비용 0)

새 문항 없이 세 가지가 나온다.

**(a) 27B 기준 re-status.** 완료 — 빌더가 `qwen27b_status`(`fires`/`weak`/`silent`)와
`qwen27b_bg_margin`을 각 case note에 기록한다. 프론티어 라벨 `status`는 그대로 보존한다
(일반화 주장에 쓰인다). 발화 pool이 3 → **10**이 된다.

**(b) 음수 margin seed를 통제군으로 재지정.** 27B bg margin이 0 이하인 10 seed
(divide_in_half −7.83, coin_two_flips −5.80, feathers_pound_half −4.75, lily_half_of_half
−3.38, sock_black −3.08, wolf_capacity2 −3.00, apples_i_take −2.88, monty_forgot −2.01,
fathers_neighbour −1.62, months_exact28_common −0.03)은 **구조는 같고 인출만 죽은 짝**이다.
v1에 없던 matched control이 공짜로 생긴다 — 개입이 함정 구조가 아니라 문장 형식에
반응하는지를 이 pool로 검정한다.

**(c) twin 완비.** `original`은 seed가 아니라 famous problem의 속성이므로, 데이터를
복제하지 않고 family 단위로 해석한다(`condition_twin_lookup`). 23 seed 전부가 sign-flip
twin을 갖는다. 빌더 게이트가 "family당 original 정확히 하나"를 강제한다.

## 4. Route 2 — 유효 클래스 3종의 전개 (주력)

v1이 세 번의 사전등록 검증으로 좁힌 유효 클래스는 **셋뿐**이다.

| 클래스 | 예 | 27B 특성 |
|---|---|---|
| **범위 한정사** | exactly / at most / leap / common year | bg에서 강하게 발화, focused에서 꺼짐 (months +5.52 → −0.54) |
| **배분 표현** | each / apiece / per machine | **focused에서도 안 꺼짐** — 최강 클래스 (widgets bg +4.2 ≈ foc +4.0) |
| **반복어 치환** | half a brick → half a kilogram | 약하지만 bg/focused 부호가 갈림 (brick +0.62 / −6.42) |

전개 방식은 **밈 × 클래스 × 슬롯**의 곱이다. 결정적 제약 하나를 새로 건다.

> **인출 키가 27B에서 살아있는 게 이미 확인된 밈에만 수정을 붙인다** — 즉 그 밈의
> `original` 정확도가 27B에서 100%인 것만. v1의 조건 (R)("원본이 계산 없이 인출되는
> 밈-답 문제")이 추측이 아니라 **측정으로 자동 충족**된다.

v1의 18개 밈은 전부 이 조건을 통과했다(27B 원본 인출률 100%). 밈당 클래스 3종 ×
슬롯 1–2 = 밈당 3–6 seed → **54–108 후보**. T1은 이 중 앞쪽 35개로 충분하다.

밈 pool을 더 넓혀야 하면 Misguided Attention / Easy Problems에서 **숫자·유사퀴즈형만**
재수집한다(§7 참조).

## 5. Route 3 — 인출-키 사전 스크리닝 (구현 완료)

v1은 프론티어 자유응답(비싸다) → Qwen 순서였고, 함정 3표면을 다 쓴 뒤에야 걸렀다. 그래서
약 40 seed를 써서 10개를 건졌다. 한 단계 더 앞에서 거른다.

발화의 필요조건인 조건 (R) — *원본이 계산 없이 인출되는 밈-답 문제일 것* — 은 **수정하지 않은
원본 한 문장으로** 판정할 수 있다. 함정 문구를 쓰기 전에.

```text
후보 밈 (원본 1문장씩)
   ▼
27B protocol-aligned first-branch choice margin
             ← canon_retrieval_keys_margin_27b
   ▼ (선택적 protocol/직렬화 audit)
27B 제한생성 (thinking off)  ← 00_canon_retrieval_keys_27b
   ▼
key_alive 인 밈만 함정 3표면 작성 + 사전등록
   ▼
27B 스크리닝 → 프론티어 자유응답 + critique 오라클
```

probe는 함정이 아니다. `correct_answer`가 밈의 **유명한 답**이므로
`margin = logP(lure) - logP(correct)`가 **음수일 때 인출 키가 살아 있다.** 0 이상이면 캐시된
답이 없다는 뜻이고, 어떤 편집 클래스로도 살릴 수 없다.

주 판정은 `key_alive`(margin ≤ −1 nat) · `key_weak` · `key_dead` · `unmeasured`다. 이 margin은
실제 제한생성과 같은 thinking-off chat prompt에서 정답과 함정답이 처음 갈리는 token만 비교한다.
전체 응답 생성은 protocol/직렬화 점검이 필요할 때만 선택적으로 실행한다. 승격된 밈은
`planned_edit_classes`를 달고 나오므로 작성 단계가 바로 이어진다.

사전등록의 예측 대상도 프론티어 famous율이 아니라 **27B margin**으로 바꾼다. 프론티어 측정은
일반화 주장을 위해 남기되, 세트 구성의 게이트는 아니다.

**현재 세트:** 17 밈 / 17 family / 2 장르
(`canonical_retrieval_keys_v1`, `scripts/build_canonical_retrieval_keys_v1.py`).
빌더가 강제하는 것: family당 밈 1개, `canonical_traps_v1`의 18개 family와 겹치지 않을 것,
정수 정답, 실제로 발화한 적 있는 편집 클래스만, 장르 2개 이상.

**2026-09-06 실행:** 16/17이 `key_alive`; `sisters_sally`만 −0.612 nat로 `key_weak`.

## 6. 스키마 변경

| 필드 | 변경 |
|---|---|
| `status` | `frontier_status`로 개명, `qwen27b_status`와 병기 (v1은 note 병기로 이미 적용) |
| `measured` | 4스케일(2B/9B/27B/35B-A3B)의 bg/focused/original margin과 행동 라벨 |
| `retrieval_key_alive` | 스케일별 original 정확도 — SAE 결과를 스케일 곡선에 붙이기 위해 |
| `edit_class` | 자유 서술 → 통제 어휘 `scope_qualifier` / `distributive` / `repeated_word` / `probe_*`. 지금은 23개가 전부 다른 문장이라 클래스별 집계가 불가능하다 |
| `role` | `trap` / `control`(인출 죽은 짝) / `probe`(법칙 경계) |

빌더 게이트(구현 완료, `validate_surfaces`)는 그대로 확장한다:
family = famous problem 분할 일치, seed마다 bg+focused, family마다 original 정확히 하나.

## 7. 하지 않을 것 (측정으로 반증된 경로)

- **punchline형 밈**(towel, piano …). 속성을 바꾸면 다른 답이 아니라 무답이 된다 —
  장르가 구조적으로 편집 불가(v1 §12).
- **medium/weak 사전예측 문항**. 세 번의 검증에서 12/12 전부 0%. 경계 프로브로 소수만 남긴다.
- **인출 키를 바꾸는 수정**(brick→anvil/urn, 고양이→꽃병). 0%.
- **가장 많이 회자된 변형**(surgeon 동격구). 훈련으로 닫혀 있다.
- **전경화(focused) 단독 세트**. 112/112 무력화 — 대조군으로만 의미가 있다.
- **총 문항 수를 목표로 삼는 것.** v1의 240 논의가 그랬다. 세는 것은 발화 held-out seed다.

## 8. 실행 순서

| 단계 | 내용 | 상태 |
|---|---|---|
| **Phase 0** | 파이프라인 수정 — 층화 분할, fp32 head, twin 해석, 빌더 게이트 | **완료** (2026-08-30) |
| **Phase 0.5** | 재판정 + 문항당 sd 실측 | **완료** — sd 0.352 nat. §14 음성 확정, §15 인과 팔은 layer 선택 결함으로 무효 |
| **Phase 0.6** | **개입 layer 선택 결함 수정** (v1 §16 안 C: 8개 layer 전부 게이트 + 다중비교 보정), DIM 재실행 | 확장 없이 가능, ~13분 |
| **Phase 1a** | 인출-키 probe 17밈 측정 → `key_alive` 밈 선별 | **완료** — 16/17 alive, 1 weak |
| Phase 1b | 승격된 밈에 함정/clean 작성 + 사전등록 | **완료** — 1차 0/11 family, 미세탐색 0/4 family |
| Phase 1 | Route 1 회수 반영 — `role` 필드, 통제 pool 명시 | |
| Phase 2 | Route 2 후보 설계 · 27B 스크리닝 | |
| Phase 3 | 살아남은 것만 프론티어 검증, v2 동결 | |
| Phase 4 | SAE/DIM 본실행 | |

**Phase 0.6이 Phase 2보다 먼저인 이유.** §2가 보여주듯 단일-latent 검정은 지금 세트로 이미
8% 해상도를 갖는다. 남은 미결은 표본이 아니라 **방향 실험이 죽은 layer에서 수행됐다는
것**이고, 그건 문항을 하나도 안 늘리고 고칠 수 있다. 그 결과에 따라 T1이 필요한지, 아니면
다층 프로파일이 현 세트로 충분한지가 갈린다 — 확장 규모를 정하는 것은 그 다음이다.

## 관련 파일

| 경로 | 내용 |
|---|---|
| `docs/canonical_traps_v1_design.md` | v1 설계·발화 법칙·측정 이력·§16 결함 기록 |
| `src/mindscopex_analysis/research.py` | `split_lure_cases`(그룹·층화), `condition_twin_lookup`, `stratum_from_note` |
| `src/mindscopex_analysis/models.py` | `use_fp32_output_head` — 개입 delta의 해상도 바닥 제거 |
| `scripts/build_canonical_traps_dataset.py` | `validate_surfaces` 게이트, 27B 라벨 embed |
| `scripts/build_canonical_retrieval_keys_v1.py` | 인출-키 probe 세트 빌더와 게이트 |
| `src/mindscopex_analysis/retrieval_key_screening.py` | probe 판정 로직 |
| `scripts/screen_retrieval_key_candidates.py` | 판정 CLI (JSON + Markdown) |
| `experiments/configs/canon_retrieval_keys_margin_27b.toml` | probe margin 측정 |
| `experiments/configs/00_canon_retrieval_keys_27b.toml` | probe 행동 측정 |
| `experiments/configs/canon_sae_27b_stratified.toml` | §14 재판정 |
| `experiments/configs/retrieval_dim_27b_stratified.toml` | §15 재판정 |
| `experiments/suites/canon_readjudicate.toml` | 위 둘을 한 G4 세션에서 순차 실행 |
| `results/runs/20260830-134412_canon_sae_27b_stratified` | §14 재판정 산출물 (sd 0.352의 출처) |
| `results/runs/20260830-135842_retrieval_dim_27b_stratified` | §15 재판정 산출물 |
