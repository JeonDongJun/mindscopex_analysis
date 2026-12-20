# J-Lens figure 출처와 발표 사용 메모 (2026-09-20)

## 추천 원본

1. **원 논문 Figure 4 — J-Lens의 계산·읽기·개입**
   - 파일: `docs/reports/j_lens_official_figure4_method.png`
   - 출처: Gurnee et al., *Verbalizable Representations Form a Global Workspace in
     Language Models*, Figure 4, arXiv:2607.15495 (2026)
   - 용도: 방법론 전체 구조를 정확하게 제시할 때 가장 적합하다.

2. **원 논문 Figure 3 — 여러 프롬프트에서의 내부 개념 예시**
   - 파일: `docs/reports/j_lens_official_figure3_examples.png`
   - 출처: 같은 논문 Figure 3
   - 용도: 중간 계산, 오류 감지, 단백질 인식, prompt injection이 출력 전에 나타나는 예시.

3. **원 논문 Figure 5 — 실제 interactive layer × position viewer**
   - 파일: `docs/reports/j_lens_official_figure5_viewer.png`
   - 출처: 같은 논문 Figure 5
   - 용도: 실제 연구 도구의 화면을 보여줄 때 적합하지만 발표 본문에는 다소 복잡하다.

4. **Anthropic 공식 코드 저장소의 ASCII-face slice**
   - 파일: `docs/reports/j_lens_official_slice_vis_anthropic.png`
   - 출처: `anthropics/jacobian-lens`, `assets/slice_vis.png`
   - 저장소 코드는 Apache-2.0이며 figure를 사용할 때 저장소와 논문을 함께 표기한다.

## 발표에서의 권장 사용

- 원본 Figure 4를 먼저 한 장 보여주고, 다음 장부터 자체 단순화 도식으로 설명한다.
- Figure 3은 “이 방법으로 실제 무엇이 보이는가”를 보여주는 증거 화면으로 사용한다.
- Figure 5와 ASCII-face viewer는 appendix나 질의응답용으로 두는 편이 좋다.
- 원본 figure를 잘라 쓰더라도 `Gurnee et al. (2026), arXiv:2607.15495`를 화면에 남긴다.

## 핵심 설명

J-Lens는 중간 activation을 그대로 단어로 바꾸지 않는다. 일반 문장 corpus에서 평균낸
Jacobian `J_l`을 이용해 중간 activation `h_l`을 최종 레이어의 좌표로 옮긴 뒤, 모델의 기존
unembedding `W_U`로 어휘 점수를 계산한다.

`lens(h_l) = softmax(W_U · norm(J_l h_l))`

따라서 출력은 숨겨진 생각의 정확한 원문이 아니라, 그 activation이 평균적으로 미래에
어떤 단어를 말하게 할 준비가 되어 있는지를 나타내는 rank이다.

## 1차 출처

- Anthropic 연구 설명: https://www.anthropic.com/research/global-workspace
- 논문: https://arxiv.org/abs/2607.15495
- 공식 구현: https://github.com/anthropics/jacobian-lens
