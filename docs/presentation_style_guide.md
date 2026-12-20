# Engineering / Research Presentation Style Guide

이 저장소에서 발표 슬라이드를 만들 때 따르는 정본 스타일 가이드다.
PPT는 화려한 디자인 자료가 아니라, **연구자·엔지니어가 직접 만든 기술 발표 자료**처럼
보여야 한다.

가장 중요한 목표는 다음 순서다.

**내용 전달 > 논리 구조 > 가독성 > 디자인**

시각적 장식은 최소화하고, 텍스트·표·그림·실험 예시·결과가 자연스럽게 중심이 되도록 한다.

---

## 1. Overall Design Philosophy

- 공대 연구실 / 논문 발표 / 프로젝트 리뷰 스타일
- White background 중심
- 디자인 요소 최소화
- Bullet point 중심의 정보 구조
- 중요한 결과는 **Bold**
- 인과관계나 해석은 `→` 화살표 활용
- Example / Case / Output 등은 옅은 배경의 사각형 박스로 구분
- 장식용 아이콘, 일러스트, 그래픽은 최대한 사용하지 않음
- 내용이 많다고 억지로 줄이지 말고 필요한 정보는 충분히 보여줌
- 한 슬라이드 안에서도 중요한 것과 덜 중요한 것의 hierarchy가 명확해야 함

목표는 "예쁜 PPT"가 아니라
**"내용을 제대로 이해한 사람이 직접 정리한 PPT"** 처럼 보이는 것이다.

---

## 2. Anti-AI-Slop Rules

아래 특징은 적극적으로 피한다.

- gradient background
- glassmorphism
- glow / shadow 남발
- 둥근 카드 UI를 모든 요소에 적용
- 의미 없는 decorative circle / blob / line
- 3D illustration
- stock illustration
- emoji
- 내용과 상관없는 아이콘
- 모든 슬라이드에 동일한 3-column card layout
- 모든 텍스트를 박스 안에 넣는 구성
- 제목 아래 의미 없는 subtitle
- "Key Takeaway", "Insight", "Impact" 같은 AI스러운 라벨 남발
- 문장을 억지로 3개 항목으로 맞추기
- 지나치게 큰 숫자나 단어 하나만 가운데 배치
- 마케팅 자료처럼 과도하게 넓은 여백
- 한 문장을 여러 개의 컬러 키워드로 쪼개기

특히 다음과 같은 전형적인 생성형 AI PPT를 만들지 않는다.

> 큰 제목
> - 3개의 동일한 카드
> - 각 카드에 아이콘
> - 짧은 설명 두 줄

기술 발표에서는 이런 레이아웃보다 **텍스트와 실제 evidence를 직접 보여주는 것**을
우선한다.

---

## 3. Color System

### Primary

Yonsei-inspired dark blue `#002664`

용도: 슬라이드 제목, 중요한 키워드, 강조 선, 핵심 결과, 화살표, 표 header,
section divider.

전체 텍스트 중 파란색 비율은 높이지 않는다.
**Blue는 강조색이지 기본 글자색이 아니다.**

### Text

| 용도 | 색 |
|---|---|
| Main text | `#111111` |
| Secondary text | `#555555` |
| Muted text | `#777777` |

### Background

| 용도 | 색 |
|---|---|
| Main | `#FFFFFF` |
| Example box | `#F4F6F8` |
| Secondary box | `#F8F9FA` |
| Border | `#D9DEE5` |

### Warning / Negative result

필요할 때만 muted red 계열(`#B42318`)을 쓴다. 빨간색 역시 최소한으로 사용한다.

---

## 4. Typography

한국어: Pretendard / Noto Sans KR / SUIT / Apple SD Gothic Neo
영어: Arial / Helvetica / Inter

폰트 종류는 한 PPT에서 **최대 1~2개**만 사용한다.

16:9 슬라이드 기준 권장 크기:

| 역할 | 크기 |
|---|---|
| Title | 26–30 pt |
| Section title | 22–26 pt |
| Body | 16–20 pt |
| Example / Caption | 13–16 pt |
| Footnote | 10–12 pt |

본문을 무조건 크게 만들 필요는 없다. 기술 발표에서는 정보량이 필요한 경우
16–18pt도 허용한다.

---

## 5. Title Style

제목은 단순하게. 왼쪽 정렬.

추천: `Why does the baseline fail?` 또는 `3. Activation Analysis`

제목 아래 짧은 파란색 line은 허용하지만 필수는 아니다.

금지: 거대한 40~50pt 제목 / 화면 중앙 제목 / 제목 옆 장식 아이콘 /
제목 영역 전체를 컬러 블록으로 만드는 것.

---

## 6. Bullet Point Rules

기본 구조: 문제 상황 → 기존 방식의 한계 → 새로운 접근 → 실험 결과 → 해석

가능하면 한 bullet에는 하나의 주장만 담는다.

좋은 형태:

```text
Lure feature 제거 → CRT accuracy +13.3%p
```

나쁜 형태:

```text
Removing the identified lure feature resulted in a significant improvement in model
performance, suggesting that this feature may play an important role in determining
incorrect reasoning behavior.
```

가능한 경우 **문장보다 정보 구조**를 보여준다.

---

## 7. Bold Usage

Bold는 핵심 내용만.

- 좋음: Accuracy increased from 71.2% to **84.5%**
- 나쁨: **Accuracy increased** from **71.2%** to **84.5%** after **removing the feature**

한 bullet당 **핵심 강조점 1개** 정도를 목표로 한다.

---

## 8. Arrow Usage

인과관계, 과정, 해석에는 화살표를 적극 활용한다.

```text
Lure detected → activation increases → wrong answer probability ↑
```

복잡한 flowchart를 그리는 대신 가능한 경우 텍스트와 `→`만 사용한다.

---

## 9. Example / Case Box

Example 영역은 명확하게 구분한다.

- background `#F4F6F8`
- border: none 또는 0.5–1pt `#D9DEE5`
- corner radius: 매우 작게 또는 없음
- shadow 없음
- padding 충분히

```text
┌────────────────────────────────────┐
│ Example                            │
│                                    │
│ Q: A bat and a ball cost $1.10...  │
│                                    │
│ Model: 10 cents                    │
│ Correct: 5 cents                   │
└────────────────────────────────────┘
```

`Example` 라벨도 작게 쓴다. 박스가 아니라 **박스 안의 내용이 주인공**이다.

---

## 10. Multiple Examples

- 2개: 좌/우 배치 가능
- 3개: 동일한 카드 3개를 강제하지 않는다. vertical list도 좋다.

스크린샷이나 긴 텍스트가 있다면 **크게 보여주는 것을 우선**한다.
예시가 중요한 슬라이드에서는 예시가 화면의 60~70%를 차지해도 된다.

---

## 11. Result Slide

화려한 KPI card 대신:

```text
Experiment
- Baseline: 71.2%
- SAE feature ablation: 84.5%
- Random feature ablation: 72.1%

→ Only the identified feature produces a meaningful behavior change.
```

그래프가 있으면 왼쪽에 그래프, 오른쪽에 observation + `→` interpretation.

---

## 12. Result vs Interpretation

Observation과 Interpretation을 명확히 구분한다.

```text
Result
- Layer 18 shows the largest activation difference.
- Difference = +2.31

Interpretation
→ Layer 18 may contain the representation associated with the lure.
→ Causal intervention is required to verify this hypothesis.
```

결과와 해석을 섞어 쓰지 않는다.

---

## 13. Figures and Screenshots

**Real artifact > decorative visualization**

실제 model response, dataset sample, activation plot, attention map, experiment
output, code snippet, architecture diagram 등을 크게 배치한다.
그림 주변에 불필요한 장식을 추가하지 않는다.

---

## 14. Annotation

- 얇은 파란색 rectangle
- 파란색 underline
- 짧은 arrow
- 작은 text label (`← lure token`, `← activation spike`)

금지: 여러 색상의 화살표 / 스티커 형태 callout / speech bubble / 장식성 label.

---

## 15. Tables

| Method | Accuracy | Δ |
|---|---:|---:|
| Baseline | 71.2 | – |
| Random ablation | 72.1 | +0.9 |
| Lure feature ablation | **84.5** | **+13.3** |

- header만 Yonsei Blue 또는 아주 연한 blue
- vertical line은 가능하면 제거, horizontal separator 위주
- 핵심 row만 bold
- 엑셀 스타일 전체 테두리는 피한다

---

## 16. Layout Principles

모든 슬라이드를 동일한 template에 강제로 맞추지 않는다.

| 유형 | 구성 |
|---|---|
| A. Text slide | Title + bullets |
| B. Figure + explanation | Figure 65% / bullets 35% |
| C. Example slide | 간단한 설명 + 큰 Example box + `→` 해석 |
| D. Comparison | Baseline vs Proposed, 각 영역 아래 실제 output |
| E. Result | Graph + result bullets + `→` interpretation |

---

## 17. Human-Made Feel

모든 슬라이드에서 동일한 bullet 개수 / box 크기 / column 구조를 강제하지 않는다.
내용에 따라 자연스럽게 배치한다. 설명을 3개 카드로 쪼개지 않는다.

---

## 18. Information Density

한 슬라이드 = 문장 하나 형태로 과도하게 단순화하지 않는다.
한 슬라이드에는 하나의 **논리적 주장**을 담되, 그 주장을 설명하는 evidence /
example / number / result / interpretation은 함께 보여준다.

---

## 19. Writing Style

피할 표현: Key Takeaway, Unlocking, Revolutionizing, Harnessing, Game-changing,
Powerful insight, "This highlights the importance of...",
"This demonstrates the potential of..."

```text
X: This result highlights the importance of feature-level analysis.
O: Feature 1837 directly affects the model's answer.

X: Our analysis reveals a significant difference between the two models.
O: Reasoning model: +2.1 activation / Base model: +0.3 activation
```

---

## 20. Slide Footer

필요한 경우에만. 좌측 하단에 짧은 발표명/프로젝트명, 우측 하단에 page number.
muted gray, 작게. 로고는 명시적으로 요구한 경우에만 추가한다.
Yonsei Blue를 쓴다고 해서 연세대학교 로고를 자동으로 넣지 않는다.

---

## 21. Section Divider

```text
03

Causal Intervention
```

한 줄 설명이 필요한 경우만 추가. White background + Yonsei Blue text면 충분하다.
배경 전체를 파란색으로 칠하지 않는다.

---

## 22. Final Visual Check

생성 후 각 슬라이드를 렌더링해서 확인한다.

- 텍스트 잘림 없음
- box 안 padding 충분
- 그림 해상도 충분
- 제목 위치 일관성
- font size 너무 작지 않음
- 예시가 충분히 크게 보임
- 중요하지 않은 decoration 없음
- Bold가 과도하지 않음
- Yonsei Blue가 너무 많이 사용되지 않음
- 슬라이드마다 시각적 hierarchy가 명확함
- 모든 슬라이드가 똑같은 카드 레이아웃이 아님

마지막 질문:

> "이 PPT가 AI 디자인 템플릿처럼 보이는가, 아니면 연구자가 직접 내용을 정리해
> 만든 PPT처럼 보이는가?"

AI template처럼 느껴진다면 디자인 요소를 더 제거한다.

---

## 23. Core Rule

**Use typography, spacing, bold text, arrows, and evidence before adding graphical
elements.**

우선순위:

1. 좋은 내용 구조
2. Bullet
3. Bold
4. `→`
5. 실제 example / figure
6. 연한 background box
7. line / border
8. 그래도 필요한 경우에만 추가 디자인

디자인을 먼저 만들고 내용을 끼워 넣지 않는다.
**Content should determine the layout.**
