# Qwen3.5-9B 함정 데이터 비교의 실행 가능성

확인일: 2026-11-03. 이 검토에서는 로컬 코드·설정과 공식 Hugging Face의 현재 메타데이터·작은 설정 파일을 읽었다. 9B GPU 할당, 모델 가중치 다운로드, 모델 추론, 새 데이터 생성은 실행하지 않았다. 아래 수량은 9B의 미실행 설계 예시다. 이번 단계에서 실제 budget-close 검증을 진행하는 adapter는 2B 전용이다.

**9B에서 양상이 달라지는지 시험할 수 있다. 우선 보기 순서를 맞춘 작은 OFF 행동 비교를 하고, 안정된 대비가 확인된 뒤 SAE를 적용하는 편이 타당하다.** 큰 모델에서 일반 정답률이 올라가더라도 `trap=lure, clean=correct`의 발생률은 올라갈 수도 내려갈 수도 있다. 현재 2B에서 원래 적격은 2/48세계, 단일 회전 뒤 0/48세계였으므로, SAE를 먼저 확대하면 불안정한 행동 대비를 더 비싸게 분석할 수 있다.

## 모델·레이어 비교

| 항목 | 실제 2B 기준 | 9B 후보 |
| --- | --- | --- |
| 행동 checkpoint | `Qwen/Qwen3.5-2B`, post-trained | `Qwen/Qwen3.5-9B`, post-trained |
| revision | `15852e8c16360a2fea060d615a32b45270f8a8fc` | `c202236235762e1c871ad0ccb60c8ee5ba337b9a` |
| decoder block 수 | 24, 인덱스 0–23 | 32, 인덱스 0–31 |
| residual 폭 | 2,048 | 4,096 |
| 대응 공식 SAE | 2B-Base W32K, K50/K100 | 9B-Base W64K, K50/K100 |
| SAE dictionary·총 checkpoint | 32,768 feature, 24층 × 2K = 48개 | 65,536 feature, 32층 × 2K = 64개 |
| layer 배치 | linear 3개 + full attention 1개를 6회 | 같은 배치를 8회 |
| full attention 인덱스 | 3, 7, 11, 15, 19, 23 | 3, 7, 11, 15, 19, 23, 27, 31 |
| 실행 정밀도·패키지 | 기존 실험 FP16, Transformers 5.21.0 | 기존 로컬 고정 loader는 BF16, Transformers 5.18.0 |

구조 값은 각 고정 revision의 [2B config](https://huggingface.co/Qwen/Qwen3.5-2B/blob/15852e8c16360a2fea060d615a32b45270f8a8fc/config.json)와 [9B config](https://huggingface.co/Qwen/Qwen3.5-9B/blob/c202236235762e1c871ad0ccb60c8ee5ba337b9a/config.json)를 대조했다. 2B SAE는 [실제 파일럿의 고정 catalog](../results/cognitive_traps_2b_sae_pilot_20261102/official_catalog.json)를 기준으로 했다. 9B는 이 config상 dense FFN과 hybrid attention을 사용한다. 모델군 전체를 설명하는 카드의 MoE 문구를 9B에 그대로 적용하지 않는다.

로컬 [pinned_qwen35_9b.py](../src/mindscopex_analysis/pinned_qwen35_9b.py)는 `Qwen3_5ForConditionalGeneration`, `model.language_model.layers.{layer}`, hidden 4096과 32층을 검증한다. `FULL_ATTENTION_LAYERS=(15,23,27,31)`는 그 loader가 검사하는 부분집합이며 전체 full-attention 층 목록이 아니다. 현재 공식 model revision과 로컬 pin은 같고, config SHA는 `d0883072e01861ed0b2d47be3c16c36a8e81c224c7ffaa310c6558fb3f932b05`로 일치한다.

이 loader는 가중치를 실제 읽는 경로와 파일 바이트, 일부 패키지 소스를 검사하며 생성은 하지 않는다. 5.21 환경에 그대로 넣으면 버전 gate를 통과하지 않는다. 새 비교에서 패키지·dtype를 통일하려면 별도 실행 설정과 provenance 검증이 필요하다. 기존 5.18/BF16 loader나 2B FP16 결과를 조용히 바꾸지 않는다. 통일하지 못하면 모델 크기 외 실행 조건도 다른 비교로 보고한다. 과거 9B 실행 전체를 같은 가중치의 재현으로 간주하지 않는다.

레이어 비교는 block 종류와 상대 깊이를 함께 기록한다. 같은 숫자 layer가 같은 계산 단계를 뜻하지 않고, 다른 모델의 feature ID를 대응시킬 수 없다. `resid_post`는 해당 block의 출력이며 마지막 LM 전체 RMSNorm 뒤 상태와 구분한다. K가 같아도 9B dictionary 폭이 두 배여서 feature 비율·의미·빈도까지 같아지는 것은 아니다.

## native OFF와 생성 중 강제 종료의 구분

[9B 공식 template](https://huggingface.co/Qwen/Qwen3.5-9B/blob/c202236235762e1c871ad0ccb60c8ee5ba337b9a/chat_template.jinja)의 마지막 분기는 `enable_thinking=False`일 때 assistant prefix에 아래 문자열을 넣는다.

```text
<think>\n\n</think>\n\n
```

따라서 **비어 있는 think 블록을 native OFF prompt에 포함하는 것은 공식 template가 정의한 모드 선택**이다. ON으로 실제 추론을 생성하다가 길이 제한에서 `</think>`를 추가해 답을 받는 방식은 별도의 개입이다. 그 결과를 native ON 완주나 원래 잘린 응답의 정답으로 바꾸지 않는다.

9B는 bool을 생략하면 ON 분기로 가지만, [고정 2B template](https://huggingface.co/Qwen/Qwen3.5-2B/blob/15852e8c16360a2fea060d615a32b45270f8a8fc/chat_template.jinja)는 명시적 `True`일 때만 ON 분기로 간다. 모델마다 bool을 명시하고 rendered prompt·IDs·초기 thinking 상태를 저장해야 한다. 두 모델 모두 `<think>`/`</think>`의 ID는 248068/248069이며 tokenizer 설정상 `special=false`다. 단순 `skip_special_tokens=True`로 추론이 사라진다고 가정하지 않는다. EOS 248046과 모델 종료 ID 248044도 각 실행에서 확인한다.

공식 [9B 사용법](https://huggingface.co/Qwen/Qwen3.5-9B#instruct-or-non-thinking-mode)은 `enable_thinking=False`를 안내하고 `/think`, `/nothink` soft switch는 공식 지원하지 않는다고 설명한다. 같은 카드의 권장 sampling·긴 출력 예산은 기존 greedy OFF64/ON2048과 다르다. 재현 비교는 기존 고정 정책으로 하고, 공식 권장 sampling이나 더 긴 예산을 시험하면 별도 조건으로 보고한다. ON2048에서 잘린 결과만으로 9B의 최대 추론 능력을 판정하지 않는다.

공식 파일에서 재확인한 9B template SHA는 `a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715`, tokenizer config SHA는 `316230d6a809701f4db5ea8f8fc862bc3a6f3229c937c174e674ff3ca0a64ac8`이다.

## 9B 공식 SAE의 범위와 비용

현재 [Qwen namespace 검색](https://huggingface.co/api/models?author=Qwen&search=SAE-Res-Qwen3.5-9B&limit=100)에는 아래 두 저장소가 있다. 각각 API 파일 목록에서 `layer0.sae.pt`부터 `layer31.sae.pt`까지 32개가 모두 있는지 확인했다.

| 저장소 | 고정 revision | config SHA256 |
| --- | --- | --- |
| [Base W64K K50](https://huggingface.co/Qwen/SAE-Res-Qwen3.5-9B-Base-W64K-L0_50) | `7bb2370d360e566b2d8acb8b3d15a0b2b88f52a8` | `df3e69935ee4b9b0c496e27ff9f27571b1bbcb7657575d58c217f2915d786bf3` |
| [Base W64K K100](https://huggingface.co/Qwen/SAE-Res-Qwen3.5-9B-Base-W64K-L0_100) | `82761c1ce15887d3da629340cb9c1826bc71dc21` | `7f0d8096eab869f63500377a900317553986f024b09556bca7540cb70b9c205e` |

두 config는 `d_model=4096`, `d_sae=65536`, `hook_point=resid_post`, `dtype=float32`다. 학습 대상은 `Qwen/Qwen3.5-9B-Base`이며 post-trained 행동 모델과 같은 checkpoint가 아니다. 카드가 Base SAE의 post-trained 모델 적용을 허용 가능한 탐색으로 설명하더라도, 새 과제·token 위치에서 재구성 품질을 따로 확인해야 한다. 공개 config에는 SAE 학습에 쓰인 Base의 정확한 model commit이 없어, Base 모델 이름이 같다는 사실만으로 정확한 가중치 revision 일치까지 주장할 수 없다.

[공식 앱의 고정 encoder](https://huggingface.co/spaces/Qwen/QwenScope/blob/8f9f60b7eb3e19207bfd640214c9ae68320e6453/app.py)는 `TopK(ReLU(h @ W_enc.T + b_enc))`를 계산한다. 입력에서 decoder bias를 빼지 않는다. decoder bias는 재구성에 포함한다. 로컬 [qwen_scope_official.py](../src/mindscopex_analysis/qwen_scope_official.py)는 FP32 계산과 동률일 때 feature ID 오름차순을 명시한다. 일부 카드 예시는 ReLU를 생략하므로 어느 규칙을 따르는지 기록해야 한다. 기존 10월 preflight의 `signed_topk_no_relu=true` 결과를 11월 공식 앱 방식과 동일한 분석으로 합치지 않는다.

| 자원 | 공식 파일 메타데이터 또는 계산값 | 실행 판단 |
| --- | --- | --- |
| 9B checkpoint 4개 합 | 19,306,310,880 bytes = 약 17.98 GiB | 디스크 크기이며 전체 peak VRAM 실측값은 아님 |
| SAE checkpoint 1개 | 2,147,764,593–2,147,764,603 bytes = 약 2 GiB | encoder·decoder 전체 FP32, 한 번에 한 층만 적재 |
| 한 K의 32개 SAE 합 | 68,728,467,196 bytes = 약 64.01 GiB | K50와 K100 전64개는 약 128.02 GiB 디스크 |
| 모든 block residual 저장 | FP16/BF16이면 token당 `32×4096×2=262144` bytes | 2,048 token 한 sequence만 약 512 MiB, token IDs 등 제외 |

가중치 수치는 [9B model API](https://huggingface.co/api/models/Qwen/Qwen3.5-9B?blobs=true), SAE 크기는 각 [K50 API](https://huggingface.co/api/models/Qwen/SAE-Res-Qwen3.5-9B-Base-W64K-L0_50?blobs=true)와 [K100 API](https://huggingface.co/api/models/Qwen/SAE-Res-Qwen3.5-9B-Base-W64K-L0_100?blobs=true)에서 확인했다. 로컬 loader에 고정한 네 shard의 크기·LFS SHA와 현재 공식 값이 일치한다.

[T4의 공식 메모리는 16 GB](https://www.nvidia.com/en-us/data-center/tesla-t4/)이므로 단일 T4에 비양자화 9B를 전부 올리는 경로는 적합하지 않다. 24 GB급은 짧은 batch-one 행동 시험의 검토 후보이고, 40/48 GB급은 모델과 임시 tensor를 함께 다룰 여유를 더 준다. 이는 파일 크기에서 얻은 공학적 추정이며 실행 보장이 아니다. 실제 resident weights는 모델 class·사용하지 않는 모듈 처리에 따라 달라지고, KV/recurrent cache·logits·CUDA workspace·SAE·중간 tensor가 추가된다. 최대 메모리는 preflight에서 측정해야 한다. CPU offload나 양자화는 가능성은 있지만 별도 성능·수치 조건이며, 원래 비양자화 2B/9B 비교와 섞지 않는다.

SAE는 모델 생성과 분리해 CPU 또는 별도 단계에서 한 층씩 처리할 수 있다. 전 token의 65,536 feature dense 배열을 영구 저장하지 않고 작은 token chunk와 top-K 희소값을 사용한다. 처음부터 64 checkpoint와 모든 긴 ON token을 보존하는 계획은 피하고, 행동 확인 뒤 필요한 단계와 저장량을 동결한다.

## 모델이 커졌을 때 생길 수 있는 다른 양상

일반 능력 향상이 함정 대비의 향상을 뜻하지는 않는다. 정의상

`P(적격)=P(clean 정답) × P(trap 미끼 | clean 정답)`

이므로 두 항을 분리해서 봐야 한다.

| 관측 변화 | 가능한 해석 | 이어서 확인할 것 |
| --- | --- | --- |
| both-wrong → clean만 정답, trap은 지정 미끼 유지 | 일반 능력이 올라가 숨겨졌던 대비가 드러날 수 있음 | 내용·형식·쉬운 능력 대조, 4회전 재현 |
| trap·clean 모두 정답 증가 | 큰 모델이 이 함정을 해결해 적격이 줄 수 있음 | 정답쌍의 선택 margin은 보조 판독, 새 세계 평가 |
| clean 정답률은 비슷하고 지정 미끼만 증가 | 내용 단서·보기 순서·사전지식 영향의 후보 | 의미 클래스·수치 순위·보기 위치를 분리한 대조 |
| B 선택 등 라벨 유지가 크거나 회전 뒤 적격 소실 | 함정 내용 효과와 출력 위치 효과가 얽혀 있음 | 4회전 균형, 필요하면 새 순열·새 세계 |
| ON 정답의 일부가 잘림으로 바뀜 | 예산·종료·반복 문제가 행동 대비를 가림 | 모든 계획 분모 유지, 소규모 예산 곡선 |

[Inverse Scaling](https://arxiv.org/abs/2306.09479)은 선택된 과제에서 크기에 따른 성능 악화와 방향 반전을 보고했고, [U-shaped scaling 연구](https://arxiv.org/abs/2211.02011)는 일부 악화 경향이 더 큰 모델에서 다시 개선됨을 보였다. 이는 과제별 방향을 미리 단정하기 어렵다는 근거이며, Qwen3.5-2B→9B에서 악화 또는 개선을 예측하는 직접 증거는 아니다. 이 데이터에서 9B의 실제 적격률은 아직 측정하지 않았다.

## 미실행 bounded pilot 제안

**기존 2B 결과와 잇는 9B OFF48을 첫 단계로 제안한다.** 현재 영어 파일럿의 12세계 각각에서 trap·clean 2역할과 기존 두 보기 순서(원래·rot1)를 모두 사용하면 `12×2×2=48` 응답이다. 2B의 대응 48응답은 이미 있어, 문항·선택 기준·순서가 같은 비교를 만들 수 있다. 세계는 12개이고 응답 48개가 독립 표본 48개는 아니다. 파일럿이 개발 자료라는 지위도 유지한다. 2B에서 틀린 문항이나 적격 두 세계만 골라 9B 발생률을 계산하지 않는다.

1. 별도 환경·실행계획에서 model/processor/template revision, 실제 class·block path·정밀도·device map, EOS, native ON/OFF prompt를 검증한다. 소수 smoke는 형식·종료·메모리 확인용으로 표시하고 주 비교와 중복 합산하지 않는다. 주 행동 비교에 SAE를 싣지 않는다.
2. 고정 9B OFF48을 greedy·64 token·동일 최종 한 글자 지시로 실행하는 방안을 사용한다. truncation·format error·실행 오류도 모두 보존한다. 2B와 runtime/dtype가 다르면 그 차이를 함께 보고하며, 크기만의 인과 효과라고 부르지 않는다.
3. 적격·역방향 미끼·both-correct·both-wrong·기타 오류를 세계별로 비교한다. 의미 선택 일치와 글자 유지, 계획 분모와 clean-정답 조건부 분모를 분리한다. CF는 이 48에 없으므로 CF 성공이나 수정 추종까지 주장하지 않는다. CF를 추가하면 별도 48응답으로 계수한다.
4. 보기 순서에 대한 진단이 필요하면 사전 고정한 rot2·rot3를 더해 9B OFF96까지 확장하는 예시가 가능하다. 공정한 4회전 비교에는 2B에도 부족한 rot2·rot3의 48응답이 추가로 필요하다. 네 cyclic rotation은 모든 24순열을 대표하지 않는다.
5. ON은 OFF에서 적격인 문항만 골라 비교하지 않는다. 예를 들어 사전에 고른 4개 개발 세계 × trap·clean × 한 순서 × 두 추론 예산 512/2048 = 16응답의 종료·반복 진단을 먼저 제안할 수 있다. 사용자 요청에 따라 후속 ON은 추론 cap에만 `\n</think>\n\n`을 삽입하고 별도 final64를 주는 budget-close 정책으로 검증한다. 현재 2B worker의 policy ID는 `native_thinking_budget_close_then_separate_final_v1`이고, 삽입을 한 경우 `close_origin=budget_forced`로 기록한다. 자연 종료와 cap 종료, 모델이 생성한 IDs와 삽입한 IDs를 나눠 저장하고, final64에서도 종료하지 못한 결과는 잘림으로 남긴다. 이 worker는 2B model ID/revision만 허용하므로 9B는 별도 adapter와 provenance 검증이 필요하며 아직 실행하지 않았다. 이 고정 예산은 최대 능력 평가가 아니고, 기존 native ON에서 이미 잘린 응답을 사후에 닫거나 재채점하지 않는다는 원칙도 유지한다.
6. 행동 대비가 남고 새 세계에서도 확인될 때 SAE 적합성을 확인한다. 첫 진단은 prompt 마지막 선택 직전과 미리 정한 query token의 `resid_post`를 사용하고, 두 K의 재구성 오차·전역 FVU·activation 분포를 기록한다. 작은 층 표본을 쓰면 linear/full 종류를 함께 포함한다. 10월에 쓴 15/23/27/31은 모두 full attention이라 전체 hybrid 층의 대표 표본이 아니다.

SAE의 층·피처·token 단계·개입량은 개발 자료에서 고정하고 새 holdout에 적용한다. reconstruction-only 대조와 norm을 맞춘 random-feature 대조를 둔 뒤 개입을 해석한다. 2B처럼 raw peak가 문장부호에 몰리는지 확인할 수 있지만, peak 위치만으로 함정 피처를 정하지 않는다. raw activation과 decoder contribution norm, 재구성 품질을 구분하고, 올바른 답을 내는 결정 시점의 대비를 중심으로 본다.

9B보다 큰 후속 후보로 [27B 공식 SAE](https://huggingface.co/Qwen/SAE-Res-Qwen3.5-27B-W80K-L0_50)는 post-trained `Qwen/Qwen3.5-27B`를 학습 대상 모델 이름으로 명시한다. Base→post 전이 문제를 줄이는 장점이 있지만, 64층·hidden5120·W81920으로 자원 요구가 커진다. 이 카드만으로 SAE의 학습 model commit까지 확정되지는 않는다. 9B 행동 대비를 확인한 뒤 별도 예산·provenance를 설계할 선택지다.

## 검토한 로컬 근거의 SHA256

| 파일 | SHA256 |
| --- | --- |
| `src/mindscopex_analysis/pinned_qwen35_9b.py` | `064b0ffc6c88c3bc508579feeedee31552d9bfedcf2fa73d6b4dfe60cc040a54` |
| `src/mindscopex_analysis/qwen_scope_official.py` | `d52f4819d9855614db86320e14f12b445ef4ca8cedb3425cfc7072743b775b62` |
| `experiments/configs/research_20261006_greedy_sae_9b_base_to_post_preflight.toml` | `209be9572ff93633ac5b8c397940be7c8eaa45c68bda117eaac50f040bdf024c` |
| `docs/qwen_scope_sae_catalog.md` | `3530ffbf8cef4f7a81ab3ea2ec8693a445c737ef6ad9a1ee9eda2fca78cb64f4` |

기존 10월 preflight inventory는 66문항·30쌍의 별도 개발 자료이며 feature selection·인과 해석·자동 재사용·독립 검증을 허용하지 않는다고 명시한다. 이번 영어 192문항의 9B 실험이나 공식 앱 encoder의 검증을 이미 끝낸 것으로 취급하지 않았다.
