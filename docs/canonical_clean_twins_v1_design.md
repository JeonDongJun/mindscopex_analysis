# Canonical clean-twin v1 — 2026-09-06 사전등록

## 목적

현재 SAE 실험의 가장 큰 위험은 "직관 feature" 대신 문장 길이, 주제, 답 형식 같은 것을
찾는 것이다. 이를 줄이기 위해 같은 문제를 두 문장으로 만든다.

- `trap`: 기존 함정 문장을 글자 그대로 재사용한다.
- `clean_twin`: 숫자와 정답은 그대로 두고, 놓치기 쉬운 조건만 분명하게 쓴다.

모델이 `trap`에서는 함정답을 고르고 `clean_twin`에서는 정답을 고를 때만 이후 SAE 후보로
사용한다. 이 데이터는 최종 성능 벤치마크가 아니라 **feature를 찾기 위한 개발용 대조군**이다.

## 데이터 구성

같은 7개 의미 문항에 대해 두 벌의 표현을 미리 만들었다.

| 구분 | 용도 | 결과 확인 뒤 문구 수정 |
|---|---|---|
| calibration | 기준과 분석 코드 점검 | 가능하나 모든 변경을 기록 |
| confirmation | calibration에서 찾은 현상이 다른 표현에도 남는지 확인 | 금지 |

두 벌은 같은 7개 문제를 다시 표현한 것이므로 **14개의 독립 표본으로 세지 않는다**.
독립 단위는 `semantic_id`이며 최대 7개다.

주 분석은 다섯 문항(`race_third`, `dead_cat_appos`, `pills_delay`, `letter_o`,
`months_atmost28_leap`)으로 한다. 아래 둘은 가정이 더 필요해 민감도 분석으로만 둔다.

- `hole_dug_out`: 실제 흙의 부피 팽창은 무시하고 직육면체 부피를 쓴다는 퍼즐 관례가 필요하다.
- `widgets_per_machine`: 각 기계가 같은 일정한 속도로 생산한다는 관례가 필요하다.

## 고정 선별 기준

각 쌍은 다음 순서로 평가한다. 중간 결과를 보고 기준을 낮추지 않는다.

1. **Margin:** `log P(함정답) - log P(정답)`이 trap에서 `+0.5 nat` 이상이고,
   clean twin에서 `-0.5 nat` 이하여야 한다.
2. **길이 보정:** 답 전체와 답 토큰당 평균 margin의 부호가 같아야 한다.
3. **실제 출력:** reasoning OFF 제한생성에서 trap은 함정답, clean twin은 정답이어야 한다.
4. **토큰 길이:** 쌍의 입력 토큰 차이는 4 이하이고 비율은 0.9–1.1이어야 한다.
5. **reasoning 회복:** 위 기준을 통과한 trap만 reasoning ON으로 3회 실행해 2/3 이상 정답을
   요구한다. 최대 토큰에 걸린 실행은 자연 회복과 별도로 표시한다.
6. calibration을 통과한 의미 문항에 같은 기준을 그대로 적용해 confirmation을 확인한다.

Margin과 실제 출력은 prompt 형식이 완전히 같지 않을 수 있으므로 둘 중 하나만 통과한 문항은
결론에 넣지 않고 `protocol-discordant`로 남긴다.

## 실행 순서와 중단 규칙

```text
calibration 14문항 margin
  → margin 통과 쌍만 reasoning OFF
  → 행동까지 통과한 trap만 reasoning ON (seed 42/43/44)
  → 같은 의미 문항의 confirmation을 동일 순서로 검증
  → 두 표현에서 모두 살아남은 문항만 SAE/DIM 학습 후보
```

- confirmation 문구와 기준은 calibration 결과를 보기 전에 Git에 고정한다.
- 주 분석 생존 문항이 3개 미만이면 SAE 방향을 강하게 해석하지 않는다. 먼저 새 의미 문항을
  추가한다.
- 3개 이상이어도 같은 family에 몰리면 "일반 직관"이 아니라 해당 문항군의 인출 신호로
  부른다.
- SAE 개입의 최종 평가는 이 개발 세트와 분리된 CRT 및 비-CRT 벤치마크에서 한다.

## 재현 파일

- 빌더: `scripts/build_canonical_clean_twins_v1.py`
- calibration: `src/mindscopex_analysis/data/canonical_clean_twins_calibration_v1.json`
- confirmation: `src/mindscopex_analysis/data/canonical_clean_twins_confirmation_v1.json`
- 자동 선별: `scripts/screen_clean_twin_candidates.py`
