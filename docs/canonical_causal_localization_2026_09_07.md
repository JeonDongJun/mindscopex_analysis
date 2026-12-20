# CRT causal localization 결과 (2026-09-07)

## 한 줄 결론

`dead_cat_appos`의 답 선택 정보는 마지막 입력 토큰 기준으로 대략 47–50층부터 강해진다.
하지만 calibration에서 만든 `clean − trap` 방향은 평범한 문제에서도 숫자 **0**을 일관되게
밀었다. 따라서 지금 찾은 것은 "직관 억제 방향"이 아니라 **0-vs-50 답 토큰 방향이 섞인
후기 residual 상태**로 판정하고 steering 후보에서 제외한다.

## 왜 이 실험을 했나

새 함정 데이터 작성은 넓은 탐색 0/11 family, 미세 탐색 0/4 family로 끝났다. 문장을 계속
바꾸기보다, 실제로 `thinking OFF=함정답`, `thinking ON=정답`이 확인된 `dead_cat_appos`에서
clean 내부 상태를 trap에 넣었을 때 어느 층부터 답이 바뀌는지 먼저 확인했다.

점수는 실제 thinking-OFF 제한생성과 같은 Qwen 채팅 문맥에서 `함정답 logit − 정답 logit`을
썼다. 양수면 함정답, 음수면 정답을 고른다.

## 1. 전체 residual 층 탐색

마지막 입력 토큰의 **전체 residual vector**를 trap과 clean 사이에서 양방향으로 바꿨다.
이는 위치를 좁히는 상한선 실험이며 SAE latent 개입이 아니다.

원래 행동은 정확히 재현됐다.

| 문구 | baseline margin | 선택 |
|---|---:|---|
| trap | +1.960 | 함정답 50 |
| calibration clean | -4.644 | 정답 0 |
| confirmation clean | -1.078 | 정답 0 |

층별 결과는 다음과 같다.

- 7–31층: 영향이 사실상 없었다. 모든 절대 변화가 0.044 nat 이하였다.
- 39층부터 약한 변화가 보였다.
- calibration: 47층에서 한 방향이 처음 뒤집히고, 50층부터 양방향이 모두 뒤집혔다.
- confirmation wording: 47층에서 한 방향이 처음 뒤집히고, 49층부터 양방향이 모두 뒤집혔다.
- 두 문구에서 공통으로 양방향 flip이 유지된 구간은 **50–56층**이다.

| 층 | calibration clean→trap | calibration trap→clean | confirmation clean→trap | confirmation trap→clean |
|---:|---:|---:|---:|---:|
| 47 | -0.275 ✓ | -0.913 | +0.345 | +0.128 ✓ |
| 49 | -1.257 ✓ | -0.173 | -0.067 ✓ | +0.647 ✓ |
| 50 | -1.636 ✓ | +0.174 ✓ | -0.289 ✓ | +0.875 ✓ |
| 55 | -2.142 ✓ | +0.487 ✓ | -0.471 ✓ | +1.020 ✓ |

두 wording의 층별 효과곡선 상관은 clean→trap `r=.989`, trap→clean `r=.968`이었다. 다만
confirmation의 trap 문장은 calibration trap과 글자 그대로 같다. 따라서 이는 새 family의
독립 재현이 아니라 **clean 표현을 바꿨을 때의 강건성 확인**이다.

43·47층의 full-attention block 뒤에서 비교적 큰 증가가 보였지만, 47층을 제외하면
full-attention 층과 나머지 층의 평균 증가량이 거의 같았다. 이 결과만으로 attention이 원인이라고
말할 수 없다.

## 2. 한 방향으로 줄인 탐색용 steering

calibration 50층에서 아래 방향을 만들었다.

```text
d = residual(clean_calibration) − residual(trap_calibration)
```

calibration만 보고 정한 첫 공통 양방향 층인 **50층**, `alpha=1`을 주 설정으로 고정했다.
같은 입력에 `+d`와 `−d`를 모두 넣었고, `alpha=0` 자기 패치도 확인했다.

- 동일 trap에 `+d`: `+1.960 → -1.636`으로 정답 쪽 flip
- 새 confirmation clean에 `−d`: `-1.078 → +0.686`으로 함정답 쪽 flip
- `alpha=0` 최대 재현 오차: `0.000 nat`
- 50층 source/evaluation difference cosine: `0.466`
- `alpha=1` 개입 크기: recipient residual norm의 약 **48%**
- trap은 `alpha=.75`, 새 clean은 반대 방향 `alpha=.50`부터 flip

두 방향의 결과가 단조롭게 움직여 구현은 정상이다. 그러나 trap 입력이 source와 evaluation에서
완전히 같기 때문에 trap의 `alpha=1`은 수학적으로 기존 clean vector를 그대로 복원한다. 이 arm은
전이가 아니라 **구현 checksum**이다. 다른 clean wording에서 반대 방향 효과가 난 것만 탐색적
wording transfer로 볼 수 있다.

## 3. 가장 중요한 0-vs-50 대조군

현재 모든 학습·평가 답이 `0`과 `50`이라, 방향이 단순히 0 토큰을 올리는지 확인했다.
정답 0인 평범한 문제 5개와 정답 50인 평범한 문제 5개를 균형 있게 만들었다. 모든 baseline은
정답이었다.

50층에서 `+d`, `alpha=1` 결과:

- **10/10 모두** `logit(0) − logit(50)`가 증가했다.
- 평균 증가 `+3.335 nat`, 범위 `+1.261`~`+6.163 nat`.
- dead-cat의 정답 방향 이동 `+3.597 nat`은 이 평범한 범위 안에 있다.
- 일반 문제 정확도는 10/10에서 10/10으로 유지됐다. 원래 정답 margin이 커서 flip까지 나지는
  않았지만, 50이 정답인 다섯 문제도 모두 0 쪽으로 `+3.70`~`+6.16 nat` 밀렸다.

따라서 dead-cat 개선량을 별도의 "직관 억제" 효과로 설명할 근거가 없다. 현재 방향은 적어도
상당 부분 **답 숫자 0을 선호하게 만드는 방향**이다. norm-matched random null을 더 돌려도 이
특이성 실패는 사라지지 않으므로, 이 방향은 여기서 중단한다.

## 현재 말할 수 있는 것과 없는 것

말할 수 있는 것:

- 마지막 입력 토큰의 전체 상태에는 47–50층부터 dead-cat의 답 선택을 바꿀 정보가 충분히
  들어간다.
- 50–56층 full-residual 교환 효과는 clean wording을 바꿔도 유지된다.
- 단일 calibration 차이 방향은 같은 family의 다른 clean wording에도 영향을 준다.
- 그러나 그 방향은 평범한 문제에서도 0을 강하게 밀어 답 토큰 편향 통제를 통과하지 못했다.

아직 말할 수 없는 것:

- SAE의 "직관 feature"를 찾았다는 주장
- reasoning 계산이 47–50층에서 시작된다는 주장
- reasoning 없이 실제 자유생성 정답을 개선했다는 주장
- 다른 CRT나 일반 benchmark에 좋아지는 방향이라는 주장

## 다음 진행 순서

### 바뀐 조건으로 무엇을 구분하나

이전 실험은 답을 내기 직전 마지막 assistant 토큰의 전체 상태를 바꿨다. 이 위치에는 문제를
이해한 정보와 이미 만들어진 `0`/`50` 선택이 섞여 있다. 쉽게 말하면 **답 버튼 자체를 민
실험**에 가까웠다.

다음 실험은 질문을 바꾼다.

| 새 조건 | 실제로 묻는 것 | 직관/의미 신호라면 | 답 토큰 편향이라면 |
|---|---|---|---|
| `died`·`morning` 토큰 패칭 | "이미 죽었다"는 조건을 읽은 상태가 답에 영향을 주나 | 이 위치만 바꿔도 양방향 답 이동 | 마지막 토큰에서만 움직이고 여기서는 무효 |
| L43·L47 attention 패칭 | 조건 정보를 뒤쪽 결정 위치로 가져오는가 | attention 출력만으로 효과 일부 재현 | 특정 답 logit만 직접 움직이고 의미 위치 효과 없음 |
| L43·L47 MLP 패칭 | 읽은 조건을 판단 특징으로 바꾸는가 | MLP 출력만으로 효과 일부 재현 | 의미와 무관하게 같은 답 표면만 상승 |
| 답이 다른 family holdout | 하나의 공통 신호가 다른 문제에도 적용되나 | 정답 표면과 무관하게 correct−lure가 개선 | 특정 숫자·글자일 때만 좋아지거나 반대로 악화 |

따라서 이제 확인할 것은 단순히 "정답이 좋아지는가"가 아니다. **핵심 조건을 읽는 내부
상태를 바꿨기 때문에 정답이 좋아지는가**를 검증한다. `died`가 `morning`이나 무관 토큰보다
선택적으로 강하고, 서로 다른 답값을 가진 held-out family에서도 같은 방향으로 움직이며,
중립 문제는 유지돼야 비로소 intuition/retrieval suppression 후보로 승격한다.

1. **마지막 assistant 토큰 방향은 중단한다.** 현재 결과는 answer-state localization과 음성
   steering 기록으로 보존한다.
2. **조건 단어 위치를 패치한다.** `died`, `morning`처럼 trap과 clean에 공통으로 존재하는
   의미 토큰을 같은 토큰끼리 바꾸고, 43·47층 전후에서 최종 답이 움직이는지 본다. 마지막
   assistant 토큰과 질문의 `probability` 토큰은 양성 대조로 둔다.
3. **block을 분해한다.** 효과가 반복되는 43·47층에서 attention 출력과 MLP 출력을 따로
   패치해 어느 구성요소가 조건을 다음 토큰으로 전달하는지 본다.
4. **답값이 다른 family를 묶는다.** `race`, `dead`, `pills`, `hole`, `letter`, `months`,
   `widgets`의 행동 양성/음성 상태를 다시 고정하고, 서로 다른 답 토큰을 가진 family
   leave-one-out으로 공통 저차원 방향을 찾는다.
5. **SAE는 그 뒤에 비교한다.** semantic-position 효과가 최소 3개 독립 family에서 재현될
   때만 해당 층·토큰의 SAE latent, 작은 latent 묶음, 저차원 subspace를 비교한다. 권장 본실험
   규모는 8–10 family다.
6. **최종 검증은 실제 생성으로 한다.** 설정을 고정한 뒤 새 family에서 thinking OFF 실제
   답이 정답으로 바뀌고 reasoning token은 0인지 확인한다. 그 다음에만 일반 정확도·KL과 다른
   benchmark 전이를 평가한다.

## 재현 경로

- 전체 residual 구현: `src/mindscopex_analysis/activation_patching.py`
- coarse job: `experiments/jobs/choice_layer_patching.py`
- direction job: `experiments/jobs/residual_direction_transfer.py`
- token-bias control job: `experiments/jobs/residual_direction_token_controls.py`
- coarse run: `results/runs/20260907-071853_canon_dead_cat_choice_layer_patch_27b`
- calibration refine: `results/runs/20260907-072315_canon_dead_cat_choice_layer_patch_refine_27b`
- confirmation wording: `results/runs/20260907-072504_canon_dead_cat_choice_layer_patch_confirmation_27b`
- direction pilot: `results/runs/20260907-073621_canon_dead_cat_residual_direction_transfer_27b`
- balanced token control: `results/runs/20260907-074046_canon_dead_cat_direction_token_controls_27b`

## 2026-09-13 의미 토큰 후속 결과

마지막 답 위치 대신 `died`·`morning`의 같은 토큰을 clean/trap 사이에 교환하고, 첫 `cat`,
`probability`, 마지막 prompt 토큰을 대조군으로 함께 측정했다. calibration에서는 15층
`died`가 양방향으로 움직였지만(−0.512 / +1.208 nat), 봉인된 confirmation에서는
clean→trap이 반대 방향으로 +1.110 nat 움직여 재현에 실패했다. 43·47층 attention/MLP
효과도 최대 약 0.02 nat로 작았고 어떤 의미 위치도 답을 flip하지 못했다.

`probability`의 15층 whole residual만 두 문구에서 작은 양방향 효과를 재현했다
(calibration 최소 양방향 +0.115, confirmation +0.133 nat). 그러나 전체 문제를 읽은 뒤의
downstream 상태라 의미 신호와 일반 답 상태를 아직 구분하지 못한다. 첫 `cat`은 정확히 0,
마지막 prompt 토큰은 큰 양방향 flip을 재현해 구현 정상성은 확인됐다.

따라서 `died`/`morning` 단일 토큰이나 calibration 15층 결과를 근거로 SAE latent를 찾지
않는다. 다음 iteration은 서로 다른 표현에서 결정적 관계가 모두 끝나는 semantic span
boundary를 정렬하고, 답값이 다른 행동 양성 family를 확보한 뒤 진행한다. 상세 수치와 해석은
`docs/semantic_token_patching_2026_09_13.md`에 기록했다.
