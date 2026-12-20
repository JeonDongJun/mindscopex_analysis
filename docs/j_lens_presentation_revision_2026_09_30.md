# J-Lens 발표자료 수정본

발표 파일: `reports/j_lens_presentation_revised_2026_09_30.pptx`

## 이번 수정

- `humanize-korean`으로 한국어 발표 문구를 점검했다. 짧은 문구 중 어색한 두 구간만 고쳤다. 검증 변경률은 1.5%, 내용·수치 보존 검사 통과.
- `ppt-master`의 기존 PPTX 편집 경로로 19장과 편집 가능한 도형·텍스트를 유지했다. 7장을 다시 작성했고 12장은 원본 그대로 보존했다.
- 회상·암산·prompt injection 사례 제목과 결론을 짧고 구체적으로 바꿨다.
- 기계·수련잎 문제에 실제 질문을 표시했다. `2등 추월`은 CRT 문항이 아닌 수수께끼 통제 예시로 구분했다.
- 원 논문 코드 오류 사례의 J-Lens 단어 `ValueError`와 실제 Python 실행 결과 `ZeroDivisionError`의 차이를 슬라이드와 발표자 노트에 적었다.
- 코드 예시와 CRT 문제 카드의 줄바꿈을 고쳐 화면에서 문장이 붙지 않게 했다.

## 발표할 때

- 짧은 발표: 1, 3, 5, 6, 7, 11, 12, 14, 15, 17번 슬라이드
- 7번 슬라이드: J-Lens의 단어 순위가 실제 실행 결과와 같다는 뜻은 아님을 설명
- 11–13번 슬라이드: CRT 실험 결과가 아니라 앞으로 확인할 가설·설계
- 18–19번 슬라이드: 원 논문 공식 figure. 질문이 있을 때만 사용

## 검증

- PPTX 패키지: 19장, 노트 19장, 구조 오류 0건
- 변경 슬라이드: PPT Master 텍스트 용량 검사 0 error, Chrome SVG 미리보기 검수
- 경고: 원본에서 가져온 소수점 캔버스 크기와 Windows의 `맑은 고딕` 글꼴이 감지됨. Windows PowerPoint에서는 기존 자료와 같은 글꼴을 사용한다. 다른 운영체제에서는 글꼴 대체에 따른 줄바꿈을 확인할 것.

## 근거

- Gurnee et al. (2026), *Verbalizable Representations Form a Global Workspace in Language Models*, Figure 3–4, arXiv:2607.15495
- Anthropic, `jacobian-lens` 공식 구현
