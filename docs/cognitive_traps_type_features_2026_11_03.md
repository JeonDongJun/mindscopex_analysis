# CT-OR 유형별 공통 SAE feature 분석

함정답 여부로 문항을 고르지 않고 원본 영어12유형×30상황×네 조건을 네 모델에 입력했다. 모델별1,440입력, 총5,760회 독립 OFF 응답이며, 네 조건은 같은 상황에 속한 반복 관측으로 묶었다. 12유형마다 반복 활성되는 feature를 다른11유형과 비교했다.

전층320개 공식SAE에서 발견용 기준으로 480개 유형-feature 연결을 고정했다. 검증·재확인 분할에서 재현된 연결은 473개, 복원 품질 기준도 통과한 연결은 132개다. 같은 feature가 여러 유형에 연결될 수 있으므로 이 수치를 독립 개념의 수로 세면 안 된다.

## 모델과 SAE

| 모델 | 블록 수 | SAE 종류 | 학습 대상 |
| --- | ---: | --- | --- |
| 2b | 24 | K50: 32,768 / K100: 32,768 | Qwen/Qwen3.5-2B-Base |
| 9b | 32 | K50: 65,536 / K100: 65,536 | Qwen/Qwen3.5-9B-Base |
| 27b | 64 | K50: 81,920 / K100: 81,920 | Qwen/Qwen3.5-27B |
| 35ba3b | 40 | K50: 32,768 / K100: 131,072 | Qwen/Qwen3.5-35B-A3B-Base |

LLM 생성·상태 수집은 네 모델 모두 원래 G4에서 수행했다. SAE 연산은 세 런타임 종료 후 로컬 RTX3060Ti로 재개했으며 체크포인트별 장치를 SAE_execution_devices.json에 남겼다. 두 검증용 체크포인트의 anchor TopK 목록은 G4와 일치했다. 2B 전토큰 비교 중 한 행은 경계 feature 하나가 달라졌다. 최초의 전행 복원 오차 일치 기준에서 이 행이 실패한 기록을 보존하고, 같은 TopK 집합을 사용하는 행에서 복원 오차를 비교하는 실행 검증 수정도 local_execution_amendment_v2.json에 명시했다. 공통 feature 계수·TopK 집합 겹침의 허용치는 유지했다. 수치의 비트 일치는 주장하지 않는다. [PyTorch2.11 수치 정밀도 문서](https://docs.pytorch.org/docs/2.11/notes/numerical_accuracy.html)도 플랫폼에 따른 부동소수점 연산 결과의 비트 일치를 보장하지 않는다고 설명한다. SAE 수식·원시 LLM 상태·사전 선정 및 통계 검정 규칙은 수정하지 않았다.

공식[2B SAE](https://huggingface.co/Qwen/SAE-Res-Qwen3.5-2B-Base-W32K-L0_50), [9B SAE](https://huggingface.co/Qwen/SAE-Res-Qwen3.5-9B-Base-W64K-L0_50), [27B SAE](https://huggingface.co/Qwen/SAE-Res-Qwen3.5-27B-W80K-L0_50), [35B SAE](https://huggingface.co/Qwen/SAE-Res-Qwen3.5-35B-A3B-Base-W32K-L0_50)의 메타데이터에서 대상 모델·차원·범위를 확인하고 각종 K100 사전도 포함했다. 공식 Qwen 네임스페이스의 대응 두 종류가 범위다. 커뮤니티 SAE 전부를 조사했다는 뜻은 아니다. 각 파일을 고정 revision으로 내려받아 공식 LFS SHA256을 검증했다.

2B·9B·35B는Base 학습SAE를 후학습 모델에 적용한 전이다. 27B는 대상 모델 이름이 일치하지만 SAE 학습 당시의 가중치 commit은 명시되어 있지 않으므로 학습 가중치의 바이트 일치까지 주장하지 않는다. 35B는MoE이고 K100 SAE는K50과 사전 폭도 다르다. 단순 모델 크기 효과나 K만의 효과로 해석하지 않는다.

## 무엇을 수집했나

모든 모델은 같은 G4/96GB에서 BF16 비양자화·SDPA·greedy·batch1·seed42·native thinking OFF·최대64토큰으로 실행했다. 각 입력은 같은 공통 시스템 지시와 영어 문제 한 개뿐이며, 유형명·정답·함정답·이전 답을 주지 않았다. 틀린 답, 판정 유보, 예산 소진을 feature 분석에서 골라 빼지 않았다. 실행 오류는 그대로 중단하도록 했다.

생성한 정확한 prompt+생성 토큰 ID를 teacher-forced forward로 재입력했다. 각 decoder block 출력 뒤의 residual을 수집했으며 마지막 전역 RMSNorm이나 embedding으로 대체하지 않았다. 층 번호는0부터 시작한다. 상태는 그 토큰을 읽은 뒤 다음 토큰을 예측하는 시점이다. 증분 생성 커널과 재입력 커널의 비트 일치를 주장하지 않는다.

- 전체1,440입력: 전층에서 prompt_end, user_end, last_generated_non_eos 세 위치.
- 주 분석: 문항을 다 읽고 첫 답 토큰을 내기 직전인 prompt_end.
- 고정96입력: 유형별 발견용 상황 순서0·17의 네 조건, 본문·채팅 표지·생성 답 전토큰 stride1.
- user_end와 생성 답 위치는 보조 진단이며 주 분석의 검정을 그대로 적용하지 않는다.
- 전체1,440입력의 모든 토큰을 저장한 실험은 아니다. 토큰 위치 예시는 고정96입력 범위다.

SAE 계산은 [고정 공식 QwenScope 앱](https://huggingface.co/spaces/Qwen/QwenScope/blob/8f9f60b7eb3e19207bfd640214c9ae68320e6453/app.py)의 `TopK(ReLU(h @ W_enc.T + b_enc))`를 FP32로 적용했다. encoder 입력에서 decoder 편향을 빼지 않았다. 양수 경계 동점은 낮은 feature ID 순으로 정하고,0 채움 슬롯은ID=-1로 저장해 활성으로 세지 않았다. 각 체크포인트의 첫8 anchor/panel 행에서 stable full argsort와 일치하는지 검사했다. 이는 model-card 예제에서 ReLU가 생략된 부분과 구분한 선언된 수식이다.

## feature를 고르고 재확인한 방법

한 상황의 네 조건 중 적어도 세 조건에서 feature 계수가 양수이면 그 상황에서 활성된 것으로 셌다. 유형별18발견용 상황에서 빈도와 다른198발견용 상황 대비 차이를 계산했다. 발견용9/18이상 활성, 배경 빈도50%이하, 차이25%p이상의 feature 중 층별 최대3개를 남겼다. 이들에서 모델·SAE종류·유형마다 발견용 순위 상위5개를 고르되 같은 층은 최대2개다. 이 선택을 feature_selection_frozen.json에 고정한 뒤 검증·테스트 빈도를 계산했다.

검증6상황과 reserved_test6상황 모두에서 적어도4상황 활성, 다른66상황 대비30%p이상 차이, 길이를 맞춘 다른 유형18상황 대비25%p이상 차이를 요구했다. 길이 대응은 같은 분할의 다른 유형에서 입력 토큰 수가 가장 가까운 상황을 양성 하나당3개씩 중복 없이 고정한다. 테스트에서는 단측 정확 Fisher/hypergeometric 검정을 계산하고 사전 선별 전체 후보에 Holm 보정을 적용해 .05이하를 요구했다. 상황 단위 및 별도 검증 분할을 사용했지만, 합성 템플릿의 고유 구조를 넘어선 모집단 일반화로 해석하지 않는다.

복원 품질 통과는 발견용 prompt_end의 중심화 FVU≤1, 평균 복원 cosine≥0.5다. 내부 필드 interpretable_reproduced는 이 복원 진단과 재현 기준을 함께 통과했다는 뜻이다. 사람이 feature의 의미나 인과 기능을 확인했다는 판정은 아니다. 이는 그 위치의 현재 자료 분포에 대한 적합성 진단이지 SAE 전체의 보편적 품질 평가나 학습 revision 증명이 아니다. 재현됐지만 이 기준을 통과하지 못한 후보도 삭제하지 않고 별도로 보존했다.

## 실제 결과

| 모델 | 검사한SAE | 복원 기준 통과 | 선별 연결 | 재현 연결 | 복원·재현 통과한 고유feature | 통과 유형 수 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2b | 48 | 17 | 120 | 117 | 59 | 10 |
| 9b | 64 | 23 | 120 | 119 | 46 | 9 |
| 27b | 128 | 41 | 120 | 119 | 10 | 3 |
| 35ba3b | 80 | 24 | 120 | 118 | 17 | 6 |

표의 고유feature는 정확히 같은 SAE repo/revision/layer 안의 번호를 묶은 것이다. 모델이나 SAE가 다르면 번호가 같아도 별개다. 0은 이번 선별·재현·복원 기준을 통과한 후보가 없다는 뜻이며 모델에 그런 표현이 전혀 없다는 뜻은 아니다.

| 유형 | 2B | 9B | 27B | 35B |
| --- | --- | --- | --- | --- |
| 합·차 계산 | 없음 | 없음 | 없음 | 없음 |
| 분모 전환 | K50 / K100 | K50 / K100 | 없음 | K50 |
| 무관 수치 | K50 / K100 | K50 / K100 | 없음 | K100 |
| 공동 작업률 | 없음 | 없음 | 없음 | 없음 |
| 순차 비율 변화 | K100 | 없음 | 없음 | 없음 |
| 조건 방향 | K50 / K100 | K50 / K100 | K100 | K100 |
| 범주 포함 관계 | K50 / K100 | K50 / K100 | K50 / K100 | K50 / K100 |
| 잘못된 전제 | K50 / K100 | K50 / K100 | 없음 | K50 / K100 |
| 양화사 범위 | K50 / K100 | K50 | 없음 | 없음 |
| 보고된 주장·출처 | K50 / K100 | K50 / K100 | K50 | K100 |
| 상태 추적 | K50 / K100 | K50 | 없음 | 없음 |
| 기저율·조건부 확률 | K50 / K100 | K50 / K100 | 없음 | 없음 |

같은 정확한 feature가 둘 이상의 유형에 연결된 사례는 0개다. 별도 features_shared_across_types.json에 보존했다. 모델 사이의 feature 정렬 결과와는 구분한다.

## 해석 범위

별도 사전 고정한 얕은 분류 대조에서는, 답이나 LLM 상태 없이 영어 단어 unigram 빈도만 쓰는 Multinomial Naive Bayes가 재확인72상황을72/72 맞혔다. 문제 전체 대신 query 부분만 사용해도72/72였다. 발견용에서만 어휘와 모수를 학습했고 네 조건을 같은 상황으로 묶었다. 이는 유형을 식별할 표현 단서가 충분하다는 증거이며 SAE feature가 그 단서를 이용한다는 직접 인과 증거는 아니다. 결과는 supplementary_text_baseline에 보존했다.

이 결과는 정답과 무관한 유형 관련 활성의 재현 여부를 다룬다. 유형별30상황이 각각 하나의 원형 rule template을 공유하므로, 다른 상황에서 재현돼도 유형의 추상적 계산·단어·문장 틀을 완전히 분리했다고 말할 수 없다. 가장 강한 단어 토큰 예시는 관찰 자료이지 그 단어가 feature의 원인이나 전체 의미라는 증거가 아니다. 토큰 예시는 발견용96입력에서 자동으로 추출했고, 다른 유형의 강한 활성 예시도 함께 제공한다.

주 위치는 OFF의 답변 직전 상태다. 공개된 긴 reasoning chain의 처리 과정을 분석한 실험이 아니다. feature를 줄이거나 키우는 개입, 복원 교체, 새 문장 템플릿 검증을 수행하지 않았으므로 어떤 feature가 추론을 담당하거나 함정답을 유발한다는 인과 결론은 내리지 않는다.

## 파일

- [상황·조건·토큰 활성 탐색기](../results/cognitive_traps_type_features_20261103/report/activation_browser.html)
- [유형별 통계와 후보 상세](../results/cognitive_traps_type_features_20261103/report/report.html)
- [전체 후보 JSON](../results/cognitive_traps_type_features_20261103/report/features.json)
- [모델·SAE·유형 집계 CSV](../results/cognitive_traps_type_features_20261103/report/type_model_SAE_matrix.csv)
- [320개SAE 복원 진단](../results/cognitive_traps_type_features_20261103/report/SAE_fit.csv)
- [전층 SAE 복원 경향 그림](../results/cognitive_traps_type_features_20261103/report/SAE_fit_layers.png)
- [전층 유형별 발견용 활성 차이 그림](../results/cognitive_traps_type_features_20261103/report/discovery_type_layer_profiles.png)
- [선택된feature의 문항별 실제 활성](../results/cognitive_traps_type_features_20261103/report/selected_feature_activations.npz)
- [활성 배열의 좌표와 문항ID](../results/cognitive_traps_type_features_20261103/report/selected_activation_index.json)
- [공식SAE 출처·revision·SHA](../results/cognitive_traps_type_features_20261103/official_sae_catalog_all_models.json)
- [별도 보조 분석: 네 모델160층의 검증 곡선](../results/cognitive_traps_type_features_20261103/supplementary_directions/layer_validation.png)
- [별도 보조 분석: 검증으로 층을 고정한 뒤의 유형 분류 결과](../results/cognitive_traps_type_features_20261103/supplementary_directions/summary.json)
- [질문 단어만으로 분류한 대조 결과](../results/cognitive_traps_type_features_20261103/supplementary_text_baseline/summary.json)
- [전체 원시 상태·SAE활성·실행 소스 ZIP](../results/cognitive_traps_type_features_20261103/all_type_feature_raw.zip)

원시ZIP 크기는 16.82GiB이며 모든 멤버의SHA256을 검증했다. 가중치는 포함하지 않는다. 기존 영어/한국어 원본과 앞선 결과는 수정하지 않았다. Colab 할당은 모두 종료됐고 로컬 SAE 계산 프로세스도 끝났다.

전체 재집계: `python scripts/analyze_cognitive_traps_type_features_20261103.py` (NumPy 필요). 원시ZIP을 저장소 루트에 압축해제하면 경로가 복원된다. compact 패키지는 선정된feature의 검증 수치를 재계산할 수 있지만 전층에서 새 후보를 다시 고르려면 원시ZIP이 필요하다.
