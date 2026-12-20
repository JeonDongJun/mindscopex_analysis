# J-Lens 흐름도 발표 노트 (2026-09-20)

## 한 문장 정의

J-Lens는 특정 레이어의 activation이 평균적으로 미래의 어떤 단어 출력에 영향을 줄 수 있는지를
단어 순위로 보여주는 분석 도구다.

J-Lens는 별도의 해석용 언어 모델이 아니다. 여러 문맥에서 계산한 Jacobian을 평균한 레이어별
선형 행렬 `J_l`과 원래 모델의 normalization·unembedding을 사용한다.

## 슬라이드 순서

1. **원 논문 Figure 4:** fitting, reading, intervention이라는 전체 구조를 먼저 보여준다.
2. **개요:** 중간 activation → J-Lens → 단어 순위 → 인과 개입.
3. **J_l 계산:** 여러 프롬프트와 토큰 위치에서 미래 residual stream에 미치는 Jacobian을 평균한다.
4. **Readout:** `J_l h_l`을 모델의 vocabulary로 바꿔 상위 단어를 읽는다.
5. **Localization:** 이 readout을 모든 layer × token position에 적용해 개념의 등장 위치를 찾는다.
6. **Intervention:** 관련 J-Lens 방향을 억제·증폭·교체하고 실제 출력이 바뀌는지 확인한다.
7. **SAE와 결합:** J-Lens로 위치와 verbalizable meaning을 찾고, SAE로 세부 sparse feature를 찾는다.

## SAE와의 차이

| 방법 | 핵심 질문 | 대표 출력 |
|---|---|---|
| SAE | 어떤 sparse feature가 켜졌나? | feature activation과 decoder direction |
| J-Lens | 이 activation이 무엇을 말하게 할 수 있나? | vocabulary token 순위와 개념 방향 |

원 논문은 SAE feature direction 자체를 J-Lens로 읽어, top activating context만 봤을 때 놓칠 수 있는
추상적 의미를 보완하는 사용법도 제시한다.

## 우리 CRT 연구에서의 사용 순서

`trap/clean 행동 확인 → J-Lens로 layer·token 위치 탐색 → SAE feature 후보 탐색 → causal steering`

현재 J-Lens readout은 행동과 상관된 위치를 찾는 데는 유용했지만, readout 방향을 그대로 사용한
steering과 activation patching은 함정답을 정답으로 안정적으로 복구하지 못했다. 따라서 발표에서는
J-Lens를 “원인이 확정된 feature”가 아니라 “어디를 더 자세히 볼지 알려주는 localization 도구”로
설명하는 것이 정확하다.

## 출처

- Gurnee et al. (2026), *Verbalizable Representations Form a Global Workspace in Language Models*:
  https://transformer-circuits.pub/2026/workspace/
- Anthropic 연구 소개: https://www.anthropic.com/research/global-workspace
- 공식 구현: https://github.com/anthropics/jacobian-lens
