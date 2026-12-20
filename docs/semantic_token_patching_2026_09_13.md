# CRT 의미 토큰 패칭 — 2026-09-13

## 질문

기존 실험은 마지막 prompt 토큰의 전체 residual을 바꿨고, 중립 0/50 대조군에서 같은 방향이
10/10 모두 숫자 0을 밀었다. 이번 실험은 답 위치 대신 문제 본문에서 같은 단어가 등장하는
위치의 내부 상태를 clean/trap 사이에 교환했다.

쉽게 말하면 다음을 구분하려는 실험이다.

- 마지막의 **답 버튼**을 바꿔서 정답이 된 것인가?
- 아니면 모델이 **"이미 죽었다"는 조건을 읽는 상태**를 바꿔서 정답이 된 것인가?

## 고정한 조건

- 모델: `Qwen/Qwen3.5-27B`, thinking OFF, fp32 output head
- calibration: `clean_twin_calibration_dead_cat_appos`
- confirmation: `clean_twin_confirmation_dead_cat_appos`
- 주 의미 위치: `died`, `morning`
- 대조 위치:
  - `probability`: 모든 조건을 읽은 뒤의 downstream 질문 위치
  - 첫 `cat`: 두 prompt의 prefix가 완전히 같은 음성 대조
  - 마지막 prompt 토큰: 이전 answer-state 결과를 재현하는 양성 대조
- whole residual 층: 15, 31, 39, 43, 47, 50, 55, 63
- attention/MLP 분해: 43, 47층
- 판정 방향:
  - clean→trap은 margin이 감소해야 한다(정답 쪽).
  - trap→clean은 margin이 증가해야 한다(함정답 쪽).
  - 같은 층에서 두 방향이 모두 맞아야 양방향 의미 효과로 읽는다.

## 결과

baseline 행동은 두 split 모두 유효했다.

| split | trap margin | clean margin | 행동 |
|---|---:|---:|---|
| calibration | +1.960 | −4.644 | trap=함정답, clean=정답 |
| confirmation | +1.960 | −1.078 | trap=함정답, clean=정답 |

15층 whole-residual 결과가 핵심이다. 숫자는 `clean→trap delta / trap→clean delta`이며,
기대 방향은 `음수 / 양수`다.

| 위치 | calibration | confirmation | 판정 |
|---|---:|---:|---|
| `died` | −0.512 / +1.208 | **+1.110** / +0.666 | confirmation 한 방향이 반대 — 실패 |
| `morning` | −0.142 / +0.108 | **+0.619** / +0.196 | confirmation 한 방향이 반대 — 실패 |
| `probability` | −0.350 / +0.115 | −0.235 / +0.133 | 양쪽 문구에서 방향 재현, 효과는 작음 |
| 첫 `cat` | 0 / 0 | 0 / 0 | 예상대로 완전한 null |

추가 관찰:

- calibration의 `died` 효과는 15층에서 가장 컸고 31층에서 약해진 뒤 39층 이후 거의
  사라졌다. 그러나 confirmation에서 방향이 뒤집혀 문구 독립적 의미 위치가 아니었다.
- 43·47층의 `died`/`morning` attention·MLP 효과는 calibration에서도 최대 약 0.021 nat,
  confirmation에서는 그보다 작거나 기대 방향이 아니었다.
- 어떤 의미 위치 패치도 최종 답을 flip하지 못했다.
- 첫 `cat`은 모든 층에서 정확히 0이었다. 반대로 마지막 prompt 토큰은 두 split에서 큰
  양방향 효과와 flip을 다시 만들었다. 따라서 패칭 hook과 점수 계산은 정상 작동했다.

## 해석

주 가설은 통과하지 못했다. **같은 `died` 또는 `morning` 토큰에 문구를 넘어서 재현되는
강한 "직관 억제" 상태가 있다는 근거는 없다.** calibration의 15층 `died` 결과만 골라 SAE를
찾으면 문장 속 `already`나 구문 차이를 잡을 위험이 크다.

confirmation clean은 `A cat died that morning. Later, ...`처럼 시간 순서를 `died` 뒤의
문장 경계와 `Later`에서 더 분명히 만든다. causal LM의 `died` 토큰 상태는 뒤에 나오는
`Later`를 볼 수 없다. 이 결과는 고정된 단어 하나가 서로 다른 표현의 의미 경계를 대표한다고
가정하면 안 된다는 것도 보여준다.

`probability`의 15층 효과는 두 문구에서 작은 양방향 재현을 보였다. 이 위치는 전체 문제를
이미 읽은 뒤라 문맥 차이가 전달됐다는 단서는 되지만, 의미 특징인지 일반적인 문장/답 상태인지
구분되지 않았고 답도 바꾸지 못했다. 따라서 SAE 후보로 승격하지 않고 탐색적 단서로만 남긴다.

## 결론과 다음 게이트

1. `died`/`morning` 단일 토큰과 43·47층 attention/MLP 경로는 현재 가설에서 중단한다.
2. calibration의 15층 `died` latent를 찾거나 강화하지 않는다.
3. 다음 iteration은 단어 동일성보다 **의미 구간의 끝**을 정렬해야 한다. 문장 경계·`Later`·
   `before`처럼 결정적 시간 관계가 모두 반영된 위치를 span 단위로 비교한다.
4. 동시에 답값이 다른 행동 양성 family를 최소 3개 확보해야 한다. 한 family뿐이면 downstream
   상태가 의미인지 답 후보 상태인지 분리할 수 없다.
5. `probability` 15층 단서는 새 family와 중립/문장구조 대조군에서 재현되고 특정 답 토큰을
   밀지 않을 때만 SAE 탐색 위치로 승격한다.

## 재현 경로

- 구현: `experiments/jobs/semantic_token_patching.py`
- 공통 위치 탐색: `src/mindscopex_analysis/activation_patching.py::find_text_token_anchor`
- calibration config: `experiments/configs/canon_dead_cat_semantic_token_patch_27b.toml`
- confirmation config:
  `experiments/configs/canon_dead_cat_semantic_token_patch_confirmation_27b.toml`
- calibration run:
  `results/runs/20260913-001909_canon_dead_cat_semantic_token_patch_27b`
- confirmation run:
  `results/runs/20260913-002401_canon_dead_cat_semantic_token_patch_confirmation_27b`
