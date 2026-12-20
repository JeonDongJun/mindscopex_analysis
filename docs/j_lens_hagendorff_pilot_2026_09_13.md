# J-lens × Hagendorff CRT 파일럿 (2026-09-13)

## 한 줄 결론

J-lens 실행 경로는 Qwen3.5에서 동작한다. 그러나 Qwen3.5-27B는 Hagendorff CRT 150문항을
reasoning token 없이 모두 풀었으므로, 이 데이터는 27B의 직관 오류 **발견셋**이 아니라 향후
steering이 정상 추론을 망가뜨리지 않는지 보는 **외부 검증셋**으로 써야 한다. 실제 함정 행동이
남아 있는 2B에서는 작은 J-lens가 일반 logit lens보다 나은 후보 지점을 하나 보였지만 확인
실험이 필요하다.

## 데이터와 방법

- 데이터: Hagendorff, Fabi, Kosinski의 CRT 150문항. 차이·작업률·지수성장 세 유형 각 50개와
  matched non-hostile control을 사용한다. 저장소의 `hagendorff_crt.json`은 논문 저자의 OSF
  원본에서 정규화한 사본이다. [논문](https://doi.org/10.1038/s43588-023-00527-x),
  [OSF](https://osf.io/w5vhp/)
- J-lens: Anthropic 공개 구현 commit
  `581d398613e5602a5af361e1c34d3a92ea82ba8e`을 고정했다.
  [공식 구현](https://github.com/anthropics/jacobian-lens)
- 누수 방지: family별 fit/evaluation case를 먼저 분리했다. J-lens는 fit case의 정답이나
  함정답을 보지 않고 plain matched-control 질문의 평균 Jacobian만 사용한다.
- 대조군: 모든 측정 지점에서 Jacobian transport를 제거한 일반 logit-lens 결과를 함께
  저장한다.
- 부호: margin이 양수면 원 논문에서 정의한 직관적 함정답, 음수면 정답을 선호한다.

## 구현

- `src/mindscopex_analysis/j_lens_analysis.py`: 층화 분리, answer-branch 점수, token rank,
  J-lens/logit-lens 비교 요약
- `experiments/jobs/jacobian_lens_crt.py`: lens fit, 재시작 checkpoint, hostile/control readout,
  일반 logit-lens 대조
- `experiments/configs/hagendorff_j_lens_smoke_2b.toml`: 2B 실행 검증
- `experiments/configs/hagendorff_j_lens_pilot_2b.toml`: 2B 확대 파일럿
- `experiments/configs/hagendorff_j_lens_micro_27b.toml`: 27B 호환성·시간 측정
- `experiments/configs/hagendorff_choice_margin_27b.toml`: 27B 전체 행동 게이트
- `experiments/configs/hagendorff_borderline_freegen_27b.toml`: 27B 경계 문항 실제 생성 확인

Qwen3.5의 `AutoProcessor`가 J-lens 입력 문자열을 이미지로 해석하는 호환성 문제가 있었으며,
J-lens에는 내부 text tokenizer만 전달하도록 수정했다. CRT 채점에는 원래 processor를 유지한다.
또한 no-thinking chat template의 빈 `<think></think>` 토큰을 의미 위치로 오인하지 않도록 모든
위치를 user message의 `Answer:` marker 기준으로 기록한다.

## 결과

### Qwen3.5-27B

1. 3문항 J-lens micro는 정상 종료했다. 4개 layer(L31/39/47/55), fit 3문항 기준 전체 실행은
   약 15분 29초였고 첫 모델 다운로드가 약 3분 포함됐다.
2. 무작위 평가 3문항의 hostile margin은 `-7.375`, `-6.527`, `-4.527`로 모두 정답이었다.
3. Hagendorff 150문항 전체 first-branch screen에서 함정답 선호는 **0/150**이었다. 가장 가까운
   문항도 `hagendorff_crt_difference_008`, margin `-0.195`로 정답 쪽이었다.
4. 정답 우세가 가장 약한 12문항을 thinking OFF 자유 생성으로 재확인했으며 **12/12 정답**,
   **reasoning token 0**, 형식·프로토콜 실패 0이었다.

따라서 27B Hagendorff에는 “reasoning OFF → 함정답”이라는 개입 전 현상이 존재하지 않는다.
이 데이터에서 직관 억제 steering 성공을 주장하는 것은 불가능하다.

### Qwen3.5-2B

- fit: family별 5개, 총 15개 matched control
- evaluation: 겹치지 않는 family별 10개, 총 30개 hostile/control pair
- hostile에서 함정답 선호: **16/30**
- hostile과 control이 모두 원래 함정값을 선택한 행동-valid pair: **14/30**
  - 차이형 6/10
  - 성장형 5/10
  - 작업률 3/10
- 가장 나은 후보 지점은 L11, `Answer:`보다 6 token 앞이었다.
  - J-lens margin과 최종 선택 margin의 상관: `r=0.57`
  - 같은 지점 일반 logit-lens 상관: `r=0.08`
- 부호 예측 정확도 기준 가장 나은 J-lens 지점은 L17, 동일 위치의 `0.67`이었고 일반
  logit-lens는 `0.57`이었다.

이는 J-lens transport가 단순 unembedding보다 추가 정보를 줄 가능성을 보인 탐색 결과다.
하지만 fit 문항이 15개뿐이고 위치에 따라 결과가 크게 달라 강한 결론은 아니다. Anthropic
참고 구현도 약 100 prompts부터 usable하다고 설명하므로 확인 실행이 필요하다.

## 해석과 다음 결정

1. **Hagendorff 2B를 J-lens 방법 검증용으로 확대한다.** 100개가량의 disjoint matched-control
   prompt로 lens를 다시 맞추고 30개 held-out을 유지한다. 먼저 현재 L11/L17 근처 신호가
   반복되는지 확인한다.
2. **27B의 발견셋은 행동 양성인 `canonical_traps_v1`로 바꾼다.** 현재 동일 choice protocol에서
   64문항 중 24문항이 함정답 양성이다. J-lens 자체는 Hagendorff control이나 별도 일반 corpus로
   맞추고, 이 24개에서 readout/개입 후보를 찾으면 데이터 누수를 줄일 수 있다.
3. **Hagendorff 27B는 외부 보존성 평가로 고정한다.** steering 이후 150문항 정답 선호가
   떨어지지 않아야 한다. 이는 “직관 억제가 다른 문제까지 망치지 않는다”는 최소 안전 조건이지,
   성능 향상 증거는 아니다.
4. J-lens readout만으로 feature를 찾았다고 주장하지 않는다. 일반 logit-lens보다 반복해서 낫고,
   이후 해당 중간층 방향을 교체·제거했을 때 실제 답이 바뀌어야 인과 결과가 된다.

## 산출물

- 2B 본 파일럿: `results/runs/20260913-121344_hagendorff_j_lens_pilot_2b/`
- 27B micro: `results/runs/20260913-115323_hagendorff_j_lens_micro_27b/`
- 27B 전체 행동 screen: `results/runs/20260913-120930_hagendorff_choice_margin_27b/`
- 27B 자유 생성 확인: `results/runs/20260913-121110_hagendorff_borderline_freegen_27b/`

`results/`는 Git에 포함되지 않으므로 논문용으로 승격할 때 필요한 summary와 선택된 표를 별도
추적 파일로 복사해야 한다.
