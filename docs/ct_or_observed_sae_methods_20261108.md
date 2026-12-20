<date start="2026-11-08" />

잔차 벡터만으로도 steering과 patching을 실행할 수 있습니다. SAE는 잔차를 희소한 feature들의 기여로 분해해, 개입에 사용한 방향을 더 작은 성분으로 조사하는 도구입니다. **Steering·patching은 개입 방법이고, 잔차·SAE는 표현 방식이므로 서로 다른 두 축입니다.**

관련 실험: <mention url="https://app.notion.com/p/4120df7843fe81a782bce777dc457dba">CT-OR 138상황: Qwen 함정 검증과 Steering·Patching 교정</mention>

## Steering과 patching 비교

| 구분 | Patching | Steering |
| --- | --- | --- |
| 기본 동작 | 참조 실행의 활성값을 대상 실행에 이식 | 특정 방향의 벡터를 대상 활성에 더하거나 뺌 |
| 현재 잔차 실험 | 같은 상황의 대조군 잔차 전체를 함정 실행에 이식 | 다른 discovery 상황들의 평균 대조−함정 방향을 적용 |
| 질문 | 이 위치의 상태를 바꾸면 출력이 바뀌는가? | 여러 상황에 공통된 방향으로 새로운 상황도 교정되는가? |
| 필요한 정보 | 대상 문항에 대응하는 참조 활성 | 학습 문항에서 정한 방향과 강도 |
| 해석의 한계 | 정답·내용·형식 등 여러 정보가 함께 이동할 수 있음 | 방향에 여러 성분이 섞이며 정답 편향을 만들 수 있음 |
| 실제 적용 가능성 | 정답 대조 실행을 쓰는 현재 방식은 oracle 진단 | 새로운 문항에 적용 가능하지만 대조·반사실 부작용 검증 필요 |

현재 잔차 patching은 $h_T\leftarrow h_C$입니다. Steering은 $d=\operatorname{normalize}(\operatorname{mean}(h_C-h_T))$를 정하고 $h'=h+\alpha\lVert h\rVert d$로 개입했습니다. 방향·층·위치·강도는 discovery 문항에서 선택하고 평가 문항은 분리했습니다.

현재 개입은 **prefill의 한 층·한 토큰 위치**에 적용했습니다. 생성되는 모든 토큰에 반복 적용한 실험은 아닙니다. 특히 마지막 층에서의 변화는 답변 첫 토큰의 선택을 직접 바꿀 수 있어, 앞선 추론 과정 전체가 복구됐다고 해석할 수 없습니다.

기존 실험에는 SAE를 사용하지 않았습니다. 예를 들어 27B의 heldout steering 교정 8/12는 잔차 방향 개입 결과입니다.

## SAE를 쓰면 무엇이 달라지나

SAE는 잔차 $h$를 희소한 계수 $z=E(h)$로 바꾸고, decoder 방향 $D_j$의 합으로 근사합니다.

$$
\hat h=Dz+b,\qquad e=h-\hat h
$$

잔차 평균 차이 하나로 교정이 관찰됐다면, SAE를 통해 그 차이가 수십 개 feature에 나뉘는지, 소수 feature가 대부분 설명하는지 조사할 수 있습니다. 같은 유형의 여러 상황에서 같은 좌표의 활성이 반복되는지도 검사할 수 있습니다. SAE가 추가 사실을 제공하거나 자동으로 정확도를 높이는 것은 아닙니다. [SAE 분해와 feature 개입 연구](https://transformer-circuits.pub/2024/scaling-monosemanticity/)

| 표현 | Patching | Steering |
| --- | --- | --- |
| 잔차 | 참조 잔차 전체 이식 | 대조−함정 평균 방향 추가 |
| SAE | 선택한 feature의 참조 계수 차이만 이식 | 선택한 feature decoder 방향을 증폭·억제 |

SAE feature patching은 원래 잔차에 선택 feature의 차이만 더하는 방식으로 구성할 수 있습니다.

$$
h'_T=h_T+D_S(z_{C,S}-z_{T,S})
$$

이 방식은 대상 실행의 기존 복원 오차 $e_T$를 유지합니다. Feature steering은 $h'=h+\sum_j\beta_jD_j$로 만들 수 있으며 단일·복수 feature 모두 가능합니다. Decoder 방향들이 직교하지 않고 TopK 재인코딩이 비선형이므로, 개입 뒤 다시 인코딩한 계수가 목표값으로 정확히 바뀐다고 보장되지는 않습니다.

## 복원 품질과 해석 범위

복원 품질은 SAE의 압축·복원 결과가 실제 잔차를 얼마나 보존하는지입니다. **좋은 복원은 feature 해석의 기반이지만, feature의 의미나 교정 효과 자체를 증명하지 않습니다.**

FVU는 $\sum\lVert h-\hat h\rVert^2/\sum\lVert h-\bar h\rVert^2$로 계산합니다. 0에 가까울수록 복원 오차가 작고, 1은 표본 평균으로 예측한 것과 같은 수준의 오차입니다. 1보다 크면 평균 예측보다 오차가 큽니다. 기준 표본과 토큰 위치에 따라 값이 달라집니다.

절대 잔차 복원이 좋아도 대조−함정 차이 방향이 손실될 수 있으므로, 이번에는 **원래 평균 차이와 SAE로 복원한 평균 차이의 cosine**도 별도로 측정합니다. 복원 조건을 통과하지 못한 층을 후보에서 제외한다는 것은 그 층에 모델의 유용한 정보가 없다는 뜻이 아니라, 그 SAE 좌표로 해석할 신뢰도가 부족하다는 뜻입니다.

Feature 번호는 모델·SAE 저장소·revision·층마다 별개입니다. 같은 번호나 비슷한 활성 양상만으로 동일한 의미를 부여하지 않습니다. 답변 직전 feature는 논리 기능 대신 답변 형식·정답 단어·문장 구조를 반영할 수도 있습니다.

## 이번 SAE feature 발견 실험

**전층 320개 SAE 검사와 고정 후보의 평가 검증을 완료했습니다.** [실험 결과](ct_or_observed_sae_results_20261108.md)와 [Notion 통합 문서](https://app.notion.com/p/4120df7843fe81aba09ad60da3d0dd4e)를 함께 참고하세요. 답변 교정을 위한 SAE 개입 실험과는 구분합니다.

- 데이터: CT-OR Frontier-Observed v1.1.0에서 이전 잔차 실험이 저장한 모델별 source-TSP 코호트. 전체 138상황·12유형의 완전한 활성 패널은 아닙니다.
- 모델: Qwen 2B·9B·27B·35B-A3B. 기존 BF16 잔차를 재사용하므로 신규 LLM 생성은 0회입니다.
- SAE: 공식 K50/K100의 전층 320개 checkpoint. 두 저장 위치인 prompt_end와 user_end를 모두 인코딩하며, 주 분석은 prompt_end입니다.
- 모델 대응: 27B는 SAE 카드의 대상 모델 저장소가 행동 모델과 일치합니다. SAE 학습 당시의 정확한 모델 revision은 공개되지 않았습니다. 2B·9B·35B는 Base 학습 SAE의 전이 분석으로 별도 취급합니다.
- 공식 QwenScope 데모의 ReLU + 값 기준 TopK 인코딩을 고정해 사용합니다. Decoder bias를 입력에서 빼지 않습니다. 저장소·파일 해시·모델 상태 해시를 확인합니다.
- Discovery에서 같은 유형의 native-TSP가 최소 3상황인 경우만 후보를 탐색합니다. 대조 우세와 함정 우세를 모두 조사합니다.
- 후보는 정규화 활성 차이 $(C-T)/(C+T)$의 크기·방향 일관성으로 고릅니다. 다른 유형보다 차이가 큰 후보도 별도 분류합니다.
- Discovery pooled FVU ≤ 1, 평균 cosine ≥ 0.5인 층을 먼저 남긴 후, 유형·SAE·방향·분석 분기별 최대 2개 층의 후보를 선택합니다.
- 후보를 고정한 뒤 미사용 평가 상황에서 같은 feature·같은 방향이 재현되는지 검사합니다. 최소 2평가 상황, 2/3 이상 방향 일치, 평균 signed 차이 ≥ 0.2를 기술적 재현 기준으로 사용합니다.
- 작은 표본의 기술적 재현과 통계적 유의성을 구분합니다. Exact sign test와 전체 선택 후보에 대한 Holm 보정을 함께 보고합니다.

[27B K50 공식 SAE 카드](https://huggingface.co/Qwen/SAE-Res-Qwen3.5-27B-W80K-L0_50), [27B K100 공식 SAE 카드](https://huggingface.co/Qwen/SAE-Res-Qwen3.5-27B-W80K-L0_100), [고정한 공식 QwenScope 인코더](https://huggingface.co/spaces/Qwen/QwenScope/blob/8f9f60b7eb3e19207bfd640214c9ae68320e6453/app.py)

## 발견 이후 필요한 인과 검증

활성 차이가 재현되는 후보라도 아직 함정을 유발하거나 막는 feature라고 단정할 수 없습니다. 이후 같은 크기의 무작위 방향·무작위 feature와 비교하고, 복원만 수행한 대조군을 포함해 단일·복수 feature의 증폭·억제를 시험해야 합니다. 함정 교정뿐 아니라 대조군 정답 유지, 정답이 바뀌는 반사실 문항의 보존을 함께 평가해야 합니다.

