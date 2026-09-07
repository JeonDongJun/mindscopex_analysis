# CRT 함정 데이터 확장 결과와 다음 결정 (2026-09-07)

## 한 줄 결론

유명 정답을 강하게 기억하는 문제를 먼저 고르는 방법은 맞았지만, 그것만으로는 새 함정이
만들어지지 않았다. 두 번의 작성 실험에서 **clean twin까지 함께 통과한 새 family는 0개**였다.
따라서 새 데이터를 SAE 학습에 넣지 않고, 기존 행동 양성군에서 층·토큰 위치를 먼저 찾는다.

## 무엇을 했나

1. 유명 숫자 문제 17개를 수정하지 않은 원형 그대로 측정했다.
2. Qwen3.5-27B가 유명 정답을 강하게 고르는 문제 16개를 확인했다.
3. 그중 답이 하나로 정해지고 자연스럽게 편집 가능한 11개 family에 대해
   `trap + clean` 문장을 만들었다.
4. 전부 실패한 뒤, 정답/함정답 경계에 가장 가까웠던 4개 family만 골라 표현을 3개씩
   바꾼 두 번째 탐색을 했다.

점수는 실제 무추론 제한생성과 같은 Qwen 채팅 형식에서 정답과 함정답이 처음 갈라지는
토큰의 logit을 비교했다. 예전의 전체 문자열 확률 방식은 실제 출력과 어긋날 수 있으므로
이번 선택 기준에는 쓰지 않았다.

## 결과

| 단계 | 규모 | 결과 |
|---|---:|---|
| 원형 정답 기억 확인 | 17 family | 16개 key alive, 1개 weak |
| 넓은 1차 작성 | 11 family / 22 case | paired gate **0/11** |
| 가까운 후보 미세 탐색 | 4 family × 3표현 / 24 case | paired gate **0/12**, family **0/4** |

고정 통과 기준은 다음과 같았다.

- trap: `함정답 logit - 정답 logit >= +0.5`
- clean: 같은 값이 `<= -0.5`
- trap/clean 입력 길이: 차이 4토큰 이하, 비율 0.9–1.1
- 이후 실제 출력도 trap=함정답, clean=정답이어야 함

첫 번째 작성에서는 모든 trap이 정답 쪽이었다. 두 번째 탐색에서는 아래 두 표현만 trap
자체가 함정답 쪽으로 갔지만 clean에서도 함정답을 골라 탈락했다.

| 후보 | trap margin | clean margin | 해석 |
|---|---:|---:|---|
| nickel — labeled other coin | +2.914 | +4.266 | clean으로도 풀리지 않아 문장 이해 실패 가능성 |
| lockers — 99 students | +0.822 | +0.977 | clean으로도 풀리지 않아 직관 억제 대조가 아님 |

이 둘을 양성 예제로 쓰면 SAE가 우리가 원하는 "유명 답 자동 인출" 대신 문장 난이도나
지시 해석 실패를 배울 위험이 크다.

## 이번에 배운 것

- **원형 정답 기억은 필요조건일 뿐 충분조건이 아니다.** 16/17에서 기억이 살아 있어도
  새 paired trap은 0개였다.
- 유명 상수 문제(피아노 88, 염색체 46 등)는 한정어가 붙으면 27B가 무추론에서도 바로
  반영했다. 단순히 장르를 넓힌다고 양성 데이터가 늘지 않는다.
- 지금 관찰하는 현상은 넓은 의미의 "직관"보다 **특정한 유명 문제의 정답 인출을 덮어쓰는
  현상**에 가깝다. 다른 CRT 전체로 일반화한다고 먼저 가정하면 안 된다.
- 새 데이터를 많이 만드는 것보다, 실제로 답이 뒤집히는 내부 위치를 먼저 좁히는 편이
  다음 feature 검색의 잡음을 줄인다.

## 다음 진행 순서

1. **오늘 실패 세트 동결:** confirmation은 실행하지 않고 음성 결과로 보존한다.
2. **행동 양성군 재구성:** 기존 `canonical_traps_v1`에서 thinking OFF는 함정답,
   thinking ON은 정답인 사례만 family 단위로 묶는다.
3. **causal localization:** trap과 resolved/focused 표현 사이의 activation을 층 × 토큰 위치별로
   바꿔 끼워, 실제 답 logit 또는 출력이 뒤집히는 위치를 찾는다.
4. **그 위치에서만 feature 탐색:** 단일 SAE latent 하나에 고정하지 않고 작은 latent 묶음,
   저차원 방향, 출력 방향 정렬을 비교한다.
5. **검증:** family holdout과 `dead_cat_appos`의 봉인 clean twin에서 재현되는지 본다.
6. **steering:** 무추론 정답률 향상과 일반 능력 손상을 함께 측정한다. 다른 benchmark 향상은
   이 단계 이후의 별도 전이 가설로 둔다.

SAE 본실험의 최소 진입선은 독립 family 3개, 권장 본실험선은 8–10개다. 다만 층·위치 찾기는
현재 확보된 행동 양성군으로 바로 시작할 수 있다. 새 문항 확장은 위치 탐색과 병렬로 하되,
같은 family의 표현 여러 개를 독립 표본으로 세지 않는다.

## 재현 경로

- 원형 retrieval screen: `results/canonical_retrieval_keys_v1/choice_margin_screen.md`
- 넓은 작성 결과: `results/canonical_trap_candidates_v1/calibration_choice_screen.md`
- 미세 탐색 결과: `results/canonical_trap_microsearch_v1/calibration_choice_screen.md`
- 1차 빌더: `scripts/build_canonical_trap_candidates_v1.py`
- 2차 빌더: `scripts/build_canonical_trap_microsearch_v1.py`
- 동일 프로토콜 스크리너: `scripts/screen_choice_twin_candidates.py`

## 같은 날 후속 결과

`dead_cat_appos`의 층별 전체 residual 패칭은 47–50층에서 답 선택 정보가 강해지는 구간을
찾았다. 그러나 calibration `clean − trap` 방향은 중립 0-vs-50 문제 10/10에서도 숫자 0을
일관되게 밀어, 직관 억제 방향이 아니라 답 토큰 편향으로 판정했다. 자세한 결과와 다음
semantic-position 실험은 `docs/canonical_causal_localization_2026_09_07.md`에 기록했다.
