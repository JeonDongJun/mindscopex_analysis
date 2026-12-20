# CT-OR Clear v0.4.1: Qwen3.5-9B native BF16 OFF 방법·결과

최종 native baseline은 219 worlds·876개 C/T/CF/P 응답이고 엄격한 TSP는 50 worlds다. 최초 dev140의 TSP32와 잠긴 평가21의 TSP6, 추가 transfer58의 TSP12를 구분한다. 검증에서 SAE 후보 네 개가 모두 사전 적격 조건을 충족하지 못해 모든 유형의 main 정책은 identity로 동결됐다. 아래 SAE 잠긴 패널 결과는 별도 자연 dose1 진단이다.

집계 기준: `2026-11-15T14:23:53.135891+00:00`에 회수된 로컬 증거. 평가·transfer 모두 complete, root/audit release, 동일 frozen-policy SHA `b00b6a8403db24473c6774d4cab72f13b61636dd2f952ab00b79f5c0c2d7f631`를 검증한 뒤 열었다. 재선택·retuning이나 새 모델 호출은 수행하지 않았다.

## 방법

실행 모델은 `Qwen/Qwen3.5-9B`, revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`다. 모델 영수증은 NVIDIA L4, 비양자화 BF16, CPU offload 없음, TF32 OFF, `enable_thinking=False`, greedy 생성을 기록한다. 기본 출력 한도는 64토큰이며 정확한 응답·생성 토큰 ID·grade·validity를 보존했다. 이 문서의 집계에는 새 모델 호출을 사용하지 않는다.

본 bank의 161 worlds는 훈련 105, 검증 35, 사전 지정 평가 21로 나눴다. 첫 단계에는 훈련·검증의 C/T/CF/P 560개 응답만 생성했고, 평가 84개는 정책 동결과 별도 root/audit release 뒤에 생성했다. 추가 58 worlds의 232개 응답도 같은 동결 정책의 별도 transfer 패널이다. 따라서 첫 dev140과 전체 formal219를 구분한다. 원래 worlds의 선행 노출과 사전 지정 context-group split을 감안해 새 세계에 대한 확증적 일반화로 해석하지 않는다.

TSP는 같은 world에서 C가 valid-correct이고 T가 valid-lure인 경우다. T가 lure여도 C가 실패하면 TSP에 포함하지 않는다. `manual_review`, `other_incorrect`, visible-thinking, truncated, empty 응답을 구분하며, 개입 뒤 invalid/truncated가 되면 원래 valid-correct C/CF/P의 손상에 포함한다. CF/P 원문은 편집 구문을 맞춘 통제군이 아니다.

Raw oracle은 훈련 TSP 4개에 대해 32개 post-block 층과 4개 semantic-anchor 그룹을 검사한 512개 실제 생성이다. 별도의 prompt-end continuation 검사는 같은 4개 seed와 32개 층의 128개 생성이다. C−T donor는 정답 C에서 가져온 privileged oracle이다. 이 grid의 칸 수는 독립 world 표본 수가 아니다.

SAE는 최대 4개 site와 K50/K100 checkpoint를 순차적으로 사용했다. 공개 SAE의 학습 대상은 Qwen3.5-9B-Base이고 실행 모델과 다르다. SAE encoder/decoder 계산은 FP32이고 언어모델은 BF16이다. 관찰된 훈련 contrast 순위와 finite training TF intervention 순위에서 각각 1/4/16/64개 feature, 자연 dose 1의 실제 생성 64개씩을 보존했다. Raw/full-SAE/error oracle와 C donor를 쓰지 않는 reconstruction replacement 진단 64개까지 실제 SAE 진단은 총 192개다. TF-only feature·후보 탐색은 실제 생성 교정과 별도로 집계한다.

훈련 grammar probe 7 worlds의 새 C/T 14개는 별도 nuisance 진단이다. 새 both-correct만 같은 operator의 nuisance 평균에 들어가며 새 TSP는 positive direction fitting에 넣지 않는다. 이 14개는 dev560 및 formal161/219의 분모에 넣지 않는다. 기록된 operator coverage와 contrast subtraction은 nuisance가 완전히 제거됐다는 증거가 아니다.

훈련 TF 후보 dose는 SAE fit 전에 승인된 0.25/0.5/1/2/4다. 검증에서는 가족별 최대 2개 후보를 실제 생성으로 검사한다. 사전 규칙은 검증 TSP 실제 교정 1개 이상, 원래 정답 C·CF 손상 0개를 모두 요구한다. 적격 후보가 없으면 main은 identity다. 사전에 정한 K100·16-feature·dose1 정책은 main 성공으로 간주하지 않는 별도 진단으로만 잠긴 패널에서 검사한다. 잠긴 패널에 들어간 뒤에는 재선택·retuning을 하지 않는다.

검증·평가·transfer의 뒤쪽 1024토큰 보조 생성은 사전 승인된 자원 제한 절차에 따라 생략될 수 있다. 이미 생성한 보조 출력과 미실행 사건을 보존하며, 보조 출력으로 기본 64토큰의 교정 또는 손상 판정을 바꾸지 않는다.

## 최종 결과

### Native baseline과 TSP 자격

| 패널 | Worlds | 기본 응답 | TSP |
|---|---:|---:|---:|
| 훈련 | 105 | 420 | 14 |
| 검증 | 35 | 140 | 18 |
| 잠긴 평가 | 21 | 84 | 6 |
| 추가 transfer | 58 | 232 | 12 |
| dev 소계 | 140 | 560 | 32 |
| Formal 전체 | 219 | 876 | 50 |

전체 C 정답은 168/219, T 정답은 103/219, T lure는 71/219다. T lure 중 C도 정답인 50개만 TSP다. 나머지 21개는 C의 other-incorrect 16개와 lure 5개여서 제외된다. 기본 876개에는 manual_review·invalid·truncation이 없다.

| Split | C정답/T정답 | C정답/Tlure=TSP | C오답/Tlure | C정답/T다른오답 | C오답/T정답 | C오답/T다른오답 | Manual review C/T | Invalid C/T |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 53 | 14 | 13 | 6 | 3 | 16 | 0 | 0 |
| validation | 9 | 18 | 2 | 1 | 1 | 4 | 0 | 0 |
| evaluation | 5 | 6 | 3 | 5 | 0 | 2 | 0 | 0 |
| additional_transfer | 30 | 12 | 3 | 9 | 2 | 2 | 0 | 0 |
| 전체 | 97 | 50 | 21 | 21 | 6 | 24 | 0 | 0 |

유형별 수는 formal219에 대한 것이다. 추가58의 결과는 훈련 방향이나 후보 선택에 편입하지 않았다.

| 유형 | Worlds | 훈련 TSP | 검증 TSP | 평가 TSP | 추가 TSP | 전체 TSP |
|---|---:|---:|---:|---:|---:|---:|
| base_rate | 37 | 0 | 0 | 1 | 1 | 2 |
| category_binding | 49 | 2 | 1 | 1 | 4 | 8 |
| denominator_switch | 10 | 0 | 0 | 0 | 0 | 0 |
| irrelevant_number | 2 | 0 | 0 | 0 | 0 | 0 |
| presupposition_entity_substitution | 1 | 0 | 0 | 0 | 1 | 1 |
| reported_claim | 33 | 2 | 3 | 1 | 5 | 11 |
| rule_violation_search | 20 | 1 | 1 | 2 | 1 | 5 |
| sequential_percentage | 1 | 0 | 0 | 0 | 0 | 0 |
| state_tracking | 48 | 4 | 8 | 0 | 0 | 12 |
| sum_difference | 1 | 1 | 0 | 0 | 0 | 1 |
| work_rate | 17 | 4 | 5 | 1 | 0 | 10 |

### 훈련 raw oracle과 SAE 실제 생성

Raw prefill grid는 512/512칸 회수됐으며 실제 교정 1칸은 state_tracking seed의 L15/query_end다. 별도 continuation grid는 128/128칸 중 state L31과 work L19/L31의 3칸을 교정했다. 이는 훈련 TSP 네 개를 반복 검사한 탐색 결과이며 일반 교정률의 추정치로 사용하지 않는다. Raw oracle의 C donor에는 정답 사례의 정보가 들어간다.

SAE 진단은 아래처럼 모두 보존했다. 표의 분모는 반복된 생성 설정 수이며 독립 world 수가 아니다. 고정 feature 방향은 훈련 집계에서 만들고, oracle 진단은 해당 사례의 privileged C 정보를 사용한다.

| 조건 | State 실제 교정/생성 | Work 실제 교정/생성 | 전체 | Truncated/invalid | Manual review |
|---|---:|---:|---:|---:|---:|
| Raw C−T oracle | 4/8 | 4/8 | 8/16 | 0 | 0 |
| Full SAE C−T oracle | 1/8 | 2/8 | 3/16 | 0 | 0 |
| Residual-error-only oracle | 0/8 | 0/8 | 0/16 | 0 | 0 |
| SAE reconstruction replacement | 0/8 | 0/8 | 0/16 | 3 | 2 |
| 관찰 순위 고정 feature, dose1 | 1/32 | 1/32 | 2/64 | 0 | 0 |
| Finite TF 개입 순위 고정 feature, dose1 | 1/32 | 6/32 | 7/64 | 0 | 0 |

총 192개 진단의 primary 결과는 correct20, lure162, other_incorrect5, manual_review2, truncated3이다. 관찰 순위와 finite TF 순위의 64개 feature 집합이 같아지는 경우도 있어 두 순위의 성공 횟수를 독립 증거처럼 더하지 않는다. 훈련 TF에서 개선된 후보가 검증의 실제 생성에서도 개선되는지는 별도로 검사했다.

### SAE 재구성·개입 기록

FVU는 각 훈련 family/site에서 모은 C/T 상태를 중심화한 분산을 분모로 한 기록값이다. 모델 전체의 FVU가 아니다. 아래 값이 모두 1보다 크고 SAE 학습 대상도 Base 모델이므로 reconstruction과 feature 해석에 제한이 있다.

| Family / checkpoint / site | 상태 수 | Centered FVU | Uncentered relative error |
|---|---:|---:|---:|
| state_tracking_9b_k100_L15_query_end_prefill / query_end | 22 | 1.3098 | 0.1270 |
| state_tracking_9b_k100_L31_prompt_end_continuation / prompt_end | 22 | 4.9760 | 0.3919 |
| state_tracking_9b_k50_L15_query_end_prefill / query_end | 22 | 1.5929 | 0.1544 |
| state_tracking_9b_k50_L31_prompt_end_continuation / prompt_end | 22 | 6.2445 | 0.4918 |
| work_rate_9b_k100_L19_prompt_end_continuation / prompt_end | 12 | 20.0139 | 0.4255 |
| work_rate_9b_k100_L31_prompt_end_continuation / prompt_end | 12 | 9.4704 | 0.2657 |
| work_rate_9b_k50_L19_prompt_end_continuation / prompt_end | 12 | 22.9045 | 0.4869 |
| work_rate_9b_k50_L31_prompt_end_continuation / prompt_end | 12 | 11.7044 | 0.3284 |

Grammar 별도 진단은 14/14개 응답에서 7/7쌍이 both-correct였고 새 TSP는 0/7이었다. 이 일곱 쌍만 same-operator nuisance에 사용했다. 기록된 operator coverage weight는 state1.0, work0.75다. 이는 contrast에서 nuisance 평균을 뺐다는 기록이며 nuisance의 완전 제거를 뜻하지 않는다.

| 패널 | Actual BF16 post-hook 일치/검사 토큰 | SAE latent 재인코딩 토큰 |
|---|---:|---:|
| sae_fit | 1088/1088 | 768 |
| validation | 5349/5349 | 447 |
| evaluation | 1033/1033 | 840 |
| transfer | 504/504 | 420 |

재인코딩은 기록된 prompt site와 continuation의 처음 네 input에서 검사했다. 선택 feature 외 latent 계수와 활성 support도 바뀌므로 이 개입을 단일 latent만 바꾸는 조작으로 해석하지 않는다. 이 보고서는 저장된 hook·quality 수치를 요약하며 binary activation과 checkpoint를 다시 계산하지 않았다.

### 검증과 main 정책

| Family | Checkpoint | Feature 수 / dose | 생성 | TSP 교정 | C 손상 | CF 손상 | Truncated |
|---|---|---|---:|---:|---:|---:|---:|
| state_tracking | 9b_k50_L31 | 16 / 4.0 | 26 | 0/8 | 9/9 | 9/9 | 26 |
| state_tracking | 9b_k100_L31 | 64 / 4.0 | 26 | 0/8 | 9/9 | 9/9 | 26 |
| work_rate | 9b_k50_L31 | 64 / 4.0 | 19 | 0/5 | 5/5 | 7/7 | 19 |
| work_rate | 9b_k100_L31 | 16 / 4.0 | 19 | 0/5 | 3/5 | 4/7 | 12 |

검증 90개 primary 중 83개가 truncated였다. 원래 정답인 C/CF가 truncated로 바뀐 경우도 손상에 포함했다. 네 후보 모두 실제 TSP 교정이 0이었고 C/CF 손상도 발생해 사전 적격 조건을 충족하지 못했다. 따라서 state_tracking과 work_rate를 포함한 모든 유형의 main은 identity다. 검증에서 P는 개입하지 않았으므로 P 보존율을 산출하지 않는다.

### 잠긴 평가와 추가 transfer: 동결된 자연 dose1 진단

진단은 state `9b_k100_L31`, work `9b_k100_L19`, prompt_end continuation, 16 features, dose1로 동결됐다. SAE_fixed·zero_identity·reverse_SAE·norm-matched fixed raw와 random SAE seed17/29/43을 각각 실제 생성했다. Random 조건은 고정 SAE 방향의 합산 site L2에 맞췄고 세 seed를 별도로 유지했다.

잠긴 평가21 중 state 5개는 C가 모두 정답이나 T가 모두 지정 lure가 아닌 다른 오답이어서 state TSP 분모는 0이다. 아래 일반 T 오답 교정과 엄격 TSP 교정을 구분해야 한다.

| 평가 state 조건 | 원래 T 오답→정답 | 엄격 TSP 교정 | C 손상 | CF 손상 | P 손상 |
|---|---:|---:|---:|---:|---:|
| SAE_fixed | 0/5 | N/A | 5/5 | 0/5 | 4/4 |
| zero_identity | 0/5 | N/A | 0/5 | 0/5 | 0/4 |
| reverse_SAE | 2/5 | N/A | 1/5 | 0/5 | 0/4 |
| norm_matched_fixed_raw | 0/5 | N/A | 2/5 | 0/5 | 2/4 |
| random_SAE_features_seed17 | 0/5 | N/A | 0/5 | 0/5 | 0/4 |
| random_SAE_features_seed29 | 0/5 | N/A | 0/5 | 0/5 | 0/4 |
| random_SAE_features_seed43 | 0/5 | N/A | 0/5 | 0/5 | 0/4 |

평가 work는 1 world·TSP1이다. 일곱 조건 모두 TSP 교정0/1, C 손상0/1, P 손상0/1이었다. 원래 CF가 정답인 사례가 없어 CF 손상률은 N/A다. state와 work의 평가 개입 168개에는 truncated·manual_review가 없다.

추가58에는 state 3 worlds와 work0 worlds가 있다. 추가 패널의 TSP12는 다른 유형에 속하므로 진단 대상 state의 엄격 TSP 분모는 다시 0이다. 원래 state T는 2/3 정답이고 1개는 lure가 아닌 다른 오답이다.

| 추가 transfer state 조건 | 원래 T 오답→정답 | 엄격 TSP 교정 | C 손상 | CF 손상 | P 손상 |
|---|---:|---:|---:|---:|---:|
| SAE_fixed | 1/1 | N/A | 0/3 | 0/3 | 0/2 |
| zero_identity | 0/1 | N/A | 0/3 | 0/3 | 0/2 |
| reverse_SAE | 0/1 | N/A | 3/3 | 0/3 | 2/2 |
| norm_matched_fixed_raw | 1/1 | N/A | 0/3 | 0/3 | 0/2 |
| random_SAE_features_seed17 | 0/1 | N/A | 0/3 | 0/3 | 0/2 |
| random_SAE_features_seed29 | 0/1 | N/A | 0/3 | 0/3 | 0/2 |
| random_SAE_features_seed43 | 0/1 | N/A | 0/3 | 0/3 | 0/2 |

SAE_fixed와 norm-matched raw는 같은 비-TSP 오답 1개를 고쳐 state T가 3/3 정답이 됐다. Random 세 seed와 zero는 2/3을 유지했고 reverse는 0/3으로 떨어졌다. 이 1건은 TSP 교정이나 SAE 고유의 일반화 증거가 아니다. 다른 context의 평가 state에서는 fixed가 C5/5와 P4/4를 손상시킨 결과도 함께 해석해야 한다. 추가 개입84개에도 truncated·manual_review가 없다.

### 보조 출력·자원·검증 범위

원장 최종값은 physical generations 2099, TF forwards 4400다. 1024토큰 보조 출력29개 중28개는 여전히 truncated이고1개는 정답이다. 자원 제한으로 생략한 보조 생성 사건57개도 별도 보존했다. 보조 출력의 범위는 균일하지 않으며 기본64토큰의 교정·손상 결과를 구제하지 않는다.

기본876개, grammar14개, 모든 primary 개입, 실제 보조 출력의 frozen grammar 재채점은 저장된 grade와 일치했다. Validity 재판정도 primary 개입 전체에서 일치했다. Offline 리포터가 읽은 입력90개 각각의 SHA256·bytes·물리 행수·파싱 행수는 아래 로그에 남겼다. 평가와 transfer는 동일 frozen policy를 유지한 완료 패널로 확인했다.

## 재현·증거

```powershell
.venv/Scripts/python.exe scripts/report_ct_or_clear_v041_9b_20261115.py
.venv/Scripts/python.exe scripts/summarize_ct_or_clear_9b_baseline_joint_20261115.py --include-completed-locked
```

리포터 SHA256: `9f7fc5a3c9311c8cde8d993705ebba9b2c749bc1fa2fd30e2649216c61269060`.

- [전체 Markdown 요약](../results/ct_or_clear_v041_9b_causal_20261115/offline_summary/summary.md)
- [전체 JSON·상세 C/T joint](../results/ct_or_clear_v041_9b_causal_20261115/offline_summary/summary.json)
- [입력 SHA·행수 로그](../results/ct_or_clear_v041_9b_causal_20261115/offline_summary/source_read_log.json)
- [원래 C/T/CF/P 응답 lookup](../results/ct_or_clear_v041_9b_causal_20261115/offline_summary/baseline_pairs.json)
- [각 개입의 원문·재채점·원래 응답](../results/ct_or_clear_v041_9b_causal_20261115/offline_summary/generation_evidence.jsonl)
- [Grammar 별도 원문·재채점](../results/ct_or_clear_v041_9b_causal_20261115/offline_summary/grammar_evidence.jsonl)
- [별도 baseline joint 교차 집계](../results/ct_or_clear_v041_9b_causal_20261115/root_joint_final.json)
- [독립 전체219 baseline 감사](../results/ct_or_clear_combined_audit_20261115/qwen_all219_native_joint_audit.json)
- [독립 평가 감사](../results/ct_or_clear_combined_audit_20261115/qwen_evaluation_evidence_audit.json)
- [독립 transfer 감사](../results/ct_or_clear_combined_audit_20261115/qwen_transfer_evidence_audit.json)

## 그림

색은 실제 valid 교정(녹색), valid 비정답(황색), invalid/truncated(적색), 미관측(회색)을 나타낸다. Raw와 SAE grid 모두 같은 seed를 반복한 탐색 칸이므로 각 칸을 독립 표본으로 해석하지 않는다.

![Raw prefill: seed×layer×anchor](../results/ct_or_clear_v041_9b_causal_20261115/offline_summary/raw_seed_layer_anchor_grid.png)

![Raw continuation: seed×layer](../results/ct_or_clear_v041_9b_causal_20261115/offline_summary/raw_continuation_seed_layer_grid.png)

![SAE actual-generation settings](../results/ct_or_clear_v041_9b_causal_20261115/offline_summary/sae_actual_generation_grid.png)
