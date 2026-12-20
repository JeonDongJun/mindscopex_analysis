# Qwen3.5-9B SAE 교정 실험 독립 감사

2026-11-15. CT-OR Clear v0.4.2-dev의 219상황을 Qwen3.5-9B에서 다시 평가했고, 무개입 TSP는 50상황이었다. 일부 feature 묶음은 학습 문항을 교정했지만 네 검증 후보는 모두 교정·대조군 보존 기준을 통과하지 못했다. 사전에 정한 보조 진단도 별도 평가의 TSP를 교정하지 못했다.

## 데이터와 무개입 결과

정식 데이터는 219상황·438개 C/T 문항이다. CF/P 진단을 포함해 Qwen 기준선은 876입력이다. 각 질문을 독립 생성했고, C 정답 168개·T 지정 함정답 71개 중 두 조건이 겹친 TSP는 50개다. T에서 함정답을 냈지만 TSP가 아닌 21개는 C의 다른 오답 16개와 C의 지정 함정답 5개로 나뉜다. 기준선에는 manual review나 출력 잘림이 없었다.

| 분할 | 상황 | C 정답 | T 정답 | T 지정 함정답 | TSP |
|---|---:|---:|---:|---:|---:|
| 학습 | 105 | 73 | 56 | 27 | 14 |
| 검증 | 35 | 28 | 10 | 20 | 18 |
| 별도 평가 | 21 | 16 | 5 | 9 | 6 |
| 추가 전이 | 58 | 51 | 32 | 15 | 12 |
| 합계 | 219 | 168 | 103 | 71 | 50 |

219상황은 적어도 한 프론티어 모델에서 관찰한 TSP를 기준으로 선정했다. 이 선정 수와 Qwen의 50개 TSP는 구분한다. 원 720상황은 이미 개발 과정에서 노출됐으므로 이번 분할에서 새 문항에 대한 확증적 일반화를 주장하지 않는다. CF/P도 수정 함정과 같은 문법을 적용한 대조군이 아니라 원 상황의 이해도 진단이다.

## 개입과 검증

LLM 추론은 Colab의 NVIDIA L4에서 Qwen3.5-9B 하나로 실행했다. 가중치는 native BF16이며 양자화와 CPU 가중치 오프로딩을 사용하지 않았다. OFF는 `enable_thinking=False`, 닫힌 think template과 생성 태그 부재로 확인했다. 로컬 모델 내부의 reasoning token 수를 계측한 것은 아니다. 이 감사와 재검증 코드는 로컬 CPU에서 실행했다.

학습 TSP 네 개의 32층 잔차 패칭은 640설정이었다. 서로 다른 두 학습 문항에서 교정 위치를 찾았다. 학습 결과만으로 고른 세 층에서 공식 Base용 K50/K100 SAE 여섯 checkpoint를 사용했고, 유형·위치를 구분한 여덟 조합을 분석했다. 실제 SAE 진단 생성은 192회, 후보 설정은 160개였다. 새 SAE 가중치를 학습하지는 않았다.

C−T 활성 차이에서 같은 문법의 C/T 정답 대조를 비교해 고정 방향을 만들었다. 선택한 decoder 방향을 잔차에 더했으므로 다른 latent도 함께 바뀔 수 있다. 개입 생성의 실제 BF16 편집과 재인코딩을 기록했다. 특히 마지막 블록의 반복 개입은 다음 답의 출력 분포에 직접 영향을 주며, 답이 바뀐 사실만으로 내부 추론 절차의 교정을 입증하지는 않는다.

검증에서는 유형별 K50/K100의 학습 점수 최상위 후보 네 개를 사용했다. 13개의 서로 다른 TSP를 두 후보씩 평가한 26회에서 정답 교정은 없었다. 전체 검증 90응답 중 83개가 64-token에서 잘렸고, 원래 맞혔던 C/CF도 손상됐다. 미리 고정한 규칙에 따라 두 유형의 주 정책은 identity다.

별도 평가는 정책 선택 전에 고정한 K100·16개 feature·배율1의 보조 진단만 사용했다. 상태 추적은 L31, 작업률은 L19이며 두 경우 모두 prompt 끝의 방향을 생성 중 반복했다. 7조건은 SAE 방향, zero identity, 역방향, 같은 norm의 학습 잔차 방향, 세 무작위 SAE 방향이다. 원 21상황의 기준선 84개와 개입 168개, 추가 58상황의 기준선 232개와 개입 84개를 전부 검수했다.

본 평가의 작업률 TSP 한 개는 일곱 조건 모두 교정하지 못했다. 상태 추적 다섯 상황은 지정 함정답과 다른 오답이라 TSP 교정률의 분모가 0이다. SAE 방향은 이 C 다섯 개를 모두 손상시켰다. 추가 상태 추적 세 상황에서는 SAE와 같은 norm의 잔차 방향이 동일한 다른 오답 한 개를 고쳐 T 정답이 2/3에서 3/3이 됐다. 두 방향 모두 C/CF/P를 보존했지만, 이 사례는 엄격한 TSP 교정이 아니며 SAE 고유의 이점을 보여주지 않는다.

## 실행 기록과 감사 범위

물리 생성은 2,099회, 전체 답 문자열 점수 계산은 4,400 forward다. 이미 실행한 긴 출력 29개는 원응답으로 보존했고, 이후 생략한 긴 출력 요청 57개는 비응답 이벤트로 분리했다. 어떤 연장도 64-token primary의 실패를 구제하지 않는다. 원장과 각 단계의 실제 행 수가 일치한다.

최종 ACK 시각은 stream index의 archive SHA와 정렬된 manifest 내용 SHA에 결합했다. ZIP 안의 status 시각은 이전 체크포인트를 가리킬 수 있어 시간 상한의 증거로 쓰지 않았다. 소유 런타임 종료 확인까지 최초 할당의 보수적 기준시각으로부터 약 3.48시간이었고, 공식 클라이언트의 종료 receipt는 활성 할당 0을 기록했다. 감사 담당은 이 receipt와 코드를 읽어 대조했으며 Colab API를 직접 호출하지 않았다.

C/T 상태 NPZ는 개발 280개·보조 문법 14개·본 평가 42개·추가 전이 116개, 총 452개다. SAE 벡터 NPZ 48개도 보존했다. 모델 revision·실제 hook 위치·OFF template, 원문과 답, 토큰 offset, 전체 답 채점, 대조군 손상 분모를 확인했다. Zero identity의 생성 ID는 무개입과 같았고, 무작위 feature ID와 norm도 고정 규칙과 일치했다. 별도 CPU 검수 두 건은 선택 도우미와 잠금 평가 감사의 일관성을 확인했다. 합성 도우미 검사는 모델 성적으로 집계하지 않았다.

최초 runtime QA의 원형 생성 한 행은 파일로 남기지 못했다. 당시 메모리 내 동일성 assert와 물리 원장은 남아 있으며, 이후 별도 재현 및 복구 QA의 원형·identity 응답도 보존했다. Base용 SAE와 현재 모델의 차이, 좁은 훈련 집단의 높은 FVU, 상태 추적의 학습 TSP가 한 맥락군에 몰린 한계도 남는다. 전체 encoder 가중치를 로컬 감사에서 다시 로드하지는 않았으며, 공식 파일 SHA와 동결 실행 코드·런타임 reference 검사를 근거로 삼았다.

## 동결 자료 재검증

`qwen_frozen`의 manifest와 파일은 최종 감사 뒤 동결한다. 메타데이터 ZIP과 상태 ZIP을 같은 루트에 풀면 다음 명령이 실제 응답과 보존 상태를 CPU에서 다시 확인한다. 모델 API나 GPU를 호출하지 않는다. 결과는 `qwen_reproduction`에 저장하므로 동결된 승인·감사 자료를 덮어쓰지 않는다.

```powershell
.venv/Scripts/python.exe scripts/audit_ct_or_clear_qwen9b_snapshot_20261115.py native-joint
.venv/Scripts/python.exe scripts/audit_ct_or_clear_qwen9b_snapshot_20261115.py validation
.venv/Scripts/python.exe scripts/audit_ct_or_clear_qwen9b_snapshot_20261115.py evaluation
.venv/Scripts/python.exe scripts/audit_ct_or_clear_qwen9b_snapshot_20261115.py transfer
.venv/Scripts/python.exe scripts/audit_ct_or_clear_qwen9b_snapshot_20261115.py resources
```

`baseline`, `raw`, `decode`, `grammar`, `sae-fit`도 지원한다. 과거 launch gate는 당시의 승인 증거로 보존하며, 평가 결과가 존재하는 상태에서 다시 실행하지 않는다. 상세 결과는 `docs/ct_or_clear_v042_9b_interventions_20261115.md`와 원실험 방법·결과 문서에 있다.
