# J-Lens Figure 4 출처

- 원문: Gurnee et al., *Verbalizable Representations Form a Global Workspace in Language Models* (2026)
- Figure: Figure 4, “The Jacobian lens”
- 공식 웹 논문: https://transformer-circuits.pub/2026/workspace/
- 원본 이미지: https://transformer-circuits.pub/2026/workspace/png/img_1b62b10ab235e6e7.png
- 확인일: 2026-09-20

Figure 4는 세 부분으로 구성된다.

1. 여러 프롬프트와 토큰 위치에서 Jacobian을 계산하고 평균해 레이어별 `J_l`을 만든다.
2. 중간 activation에 `J_l`과 모델의 unembedding을 적용해 vocabulary token 순위를 읽는다.
3. J-Lens vector 좌표를 교체해 특정 개념을 인과적으로 바꾸는 intervention을 수행한다.

연구·발표 자료에 사용할 때는 저자, 논문명, Figure 번호와 공식 URL을 함께 표시한다. 공식 코드
저장소는 Apache-2.0이지만, 논문 figure 자체의 재배포 조건은 별도로 명시되어 있지 않으므로 공개
배포나 상업적 사용 전에는 권리 조건을 다시 확인하는 것이 안전하다.
