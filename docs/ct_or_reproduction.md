# CT-OR 실험을 새 환경에서 시작하기

저장소 루트에서 실행한다. 기본 개발 환경은 Python 3.12와 uv를 사용한다. 모델을 다운로드하지 않아도 데이터와 실험 계획을 검증할 수 있다. 기존 실험의 분모와 해석은 [결과 요약](ct_or_results.md)에 정리했다.

## 1. CPU에서 입력과 코드 확인

```sh
git clone https://github.com/JeonDongJun/mindscopex_analysis.git
cd mindscopex_analysis
uv sync --locked --extra dev
uv run --locked python -m unittest discover -s tests -p test_ct_or_portable.py
uv run --locked python scripts/prepare_ct_or_unified_campaign.py --pilot
uv run --locked python -m zipfile -e _workspace/ct_or_unified_9b_pilot_20261128/source.zip _workspace/pilot9
uv run --locked python _workspace/pilot9/ct_or_unified_campaign.py --help
```

파일럿은 9B 전용이다. 8개 상황에서 Control, Trap, Counterfactual을 각각 한 번씩 실행하므로 OFF 입력은 24개다. 파일럿에서 TSP가 없으면 SAE patching도 실행되지 않는다. 전체 테스트는 `uv run --locked python -m unittest discover -s tests`로 실행한다. 일부 과거 실험 검사는 보관된 실행 기록이나 선택 의존성이 있어야 한다.

## 2. GPU 환경

기본 `uv.lock`은 기존 분석 코드용이다. Qwen3.5 추론에는 별도 가상환경을 사용한다. 아래 명령은 기존 실험의 CUDA 13.0 빌드 기준이다. 해당 빌드를 지원하는 NVIDIA 드라이버, BF16 GPU, 모델 다운로드 공간과 Hugging Face 접근이 필요하다. Unified는 한 장의 GPU에서 비양자화 가중치와 추가 3 GiB 이상을 요구한다. 9B 실험은 기존에 L4에서 실행했다. 27B 및 35B-A3B는 전체 가중치를 적재할 수 있어야 한다.

```sh
uv venv --python 3.12 .venv-ct-or
```

Linux에서는 `source .venv-ct-or/bin/activate`, PowerShell에서는 `.\.venv-ct-or\Scripts\Activate.ps1`로 활성화한다. 이후 명령은 이 환경의 `python`을 쓴다.

```sh
uv pip install "torch==2.14.1+cu130" --index-url https://download.pytorch.org/whl/cu130
uv pip install -r experiments/requirements-ct-or.txt
uv pip check
python -c "import torch,transformers; print(torch.__version__, transformers.__version__); assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()"
python _workspace/pilot9/ct_or_unified_campaign.py --model 9b --out results/unified-pilot-9b
```

Unified는 최초 실행 시 고정한 모델과 SAE 리비전을 내려받는다. 필요할 때만 `HF_TOKEN`을 환경 변수로 제공한다. OpenRouter 키나 Colab 인증은 이 경로에서 쓰지 않는다. 검증용 assert를 유지하려면 Python 최적화 옵션 `-O`를 사용하지 않는다.

## 3. Unified 전체 실행

```sh
python scripts/prepare_ct_or_unified_campaign.py
python -m zipfile -e _workspace/ct_or_unified_campaign_20261128/source.zip _workspace/unified
python _workspace/unified/ct_or_unified_campaign.py --model 2b --out results/unified-2b
```

모델 키는 `2b`, `9b`, `27b`, `35b`다. 각 모델에 별도 출력 폴더를 지정한다. 35b는 Qwen3.5-35B-A3B를 뜻한다. GPU 머신에는 `source.zip`과 설치 목록만 옮겨도 된다.

- [데이터 원본](../experiments/assets/ct_or_clear_unified_v050_20261128/README.md)은 759개 상황과 2,564개 입력을 담는다. 실행 계획에서는 검토 표시가 있는 문항을 제외하고, 같은 상황의 서로 다른 패널을 별도 단위로 센다. OFF는 Control 515개, Trap 759개, CF 759개로 총 2,033개다. 원본 상황 수와 실행 단위 수가 우연히 같다.
- OFF에서 TSP를 찾고 해당 Trap의 ON 응답을 먼저 얻는다. Control 또는 정답인 ON 응답을 donor로 사용해 residual 및 SAE patching을 평가한 뒤 나머지 Trap의 ON을 실행한다. ON 추론 상한은 2,048토큰이며 한도에서 `</think>`로 닫고 최종 답에 최대 64토큰을 준다.
- `--seconds` 기본값은 13,200초다. `status.json`의 단계가 `checkpoint_`로 시작하면 같은 명령으로 재개한다. 한 출력 폴더에 동시 실행하지 않는다. 모델이나 번들 해시가 다르거나 과거 기록에 식별자가 없으면 새 폴더를 사용한다.
- `complete`일 때도 `sae`가 `no_tsp`이면 패칭 표본이 없다. `behavior_and_residual_complete`는 SAE 로딩 실패로 일부만 완료된 상태다. `runtime.json`에는 실제 환경, `failure.json`에는 실행 실패 정보가 남는다.

## 4. 원본 재구성 검증

파일럿에는 이 단계가 필요 없다. 다음 순서로 작업률 분할과 donor 프로토콜을 다시 생성하면 원본 실험 결과 없이 통합 데이터의 바이트를 비교할 수 있다. 새 체크아웃에서 수행한다.

```sh
python scripts/build_ct_or_joint_steering_20261121.py
python scripts/build_ct_or_donor_transfer_20261127.py
python scripts/build_ct_or_donor_first_token_holdout_20261128.py
python scripts/build_ct_or_clear_unified_20261128.py --check
```

## 5. 별도 9B 작업률 steering 실험

4단계에서 만든 데이터를 쓴다. 이 경로는 위 GPU 환경의 패키지 버전을 엄격하게 확인한다. 기본 모델 캐시와 별도로 실행 폴더 안에 가중치를 내려받으므로 디스크 여유 공간을 확인한다.

```sh
python scripts/prepare_ct_or_steering.py stage --out _workspace/steer9
python scripts/prepare_ct_or_steering.py download --out _workspace/steer9
python _workspace/steer9/joint_worker.py develop
python _workspace/steer9/sae_followup.py develop
python scripts/prepare_ct_or_steering.py release --out _workspace/steer9
python _workspace/steer9/joint_worker.py final
python _workspace/steer9/sae_followup.py final
```

`stage`는 빈 경로에 학습과 보정 파일을 준비한다. `release`는 두 벡터의 선택 기록과 입력 해시를 검사한 뒤 최종 평가 파일을 복사한다. 보정 기준을 통과하지 못하면 최종 평가로 진행하지 않는다. 결과는 `_workspace/steer9/run/` 아래의 `final_complete.json`과 `sae_complete.json`에서 확인한다.

## 배포 범위

코드, 설정, 고정 문항, 실험에 필요한 선별 ID와 검증용 메타데이터를 포함한다. `results/`, `outputs/`, `_workspace/`, 모델 캐시와 개인 인증 파일은 새로 만든다. 과거의 전체 Colab 세션, API 재채점, 탐색용 설정과 보고서 링크에는 별도의 원시 실행 기록이 필요할 수 있다. 이 문서의 CPU 검증 범위는 Unified 재구성, 실행 번들, steering 준비와 명령행 진입점이다. GPU 수치의 재현은 별도 실행으로 확인해야 한다.

<a id="donor-2b"></a>
## 6. 2B의 첫 토큰 전달 실험 재현

[EMNLP 2027 연구 인수인계](emnlp2027_handoff.md)에서 제안하는 첫 GPU 실행이다. 이 실험은 Unified와 별도다. 기존 측정은 RTX 3060 Ti 8GB, native BF16, PyTorch `2.11.0+cu128`, Transformers `5.21.0`에서 수행했다. 같은 환경을 만들려면 2절의 9B 환경과 별개로 `uv venv --python 3.12 _workspace/venv-donor`를 만들고 활성화한다. Linux에서는 `source _workspace/venv-donor/bin/activate`, PowerShell에서는 `.\_workspace\venv-donor\Scripts\Activate.ps1`을 쓴다. 이 폴더는 로컬에만 유지한다.

```sh
uv pip install "torch==2.11.0+cu128" --index-url https://download.pytorch.org/whl/cu128
uv pip install -r experiments/requirements-ct-or.txt
uv pip check
python -c "import torch,transformers; print(torch.__version__, transformers.__version__); assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()"
python scripts/build_ct_or_donor_transfer_20261127.py
python scripts/build_ct_or_donor_first_token_holdout_20261128.py
python experiments/jobs/ct_or_donor_local_2b_20261127.py --protocol results/ct_or_donor_transfer_20261127/first_token_holdout_protocol.json --out results/ct_or_donor_transfer_20261127/local_2b_first_token_holdout --cache _workspace/hf-cache --prefill-final --distinct-donor-digit
python scripts/audit_ct_or_donor_transfer_20261127.py --first-token-holdout
```

- 두 번째 생성 명령의 SHA-256은 `4a6a52f95a308e98beed1c6656d73f99cda8f2ede5fa55f8eea84d9ca1770384`이다. 먼저 프로토콜이 일치하는지 확인한다.
- `--prefill-final`은 답변 접두어 `FINAL: `을 입력에 붙인다. `--distinct-donor-digit`은 수신 정답과 유도 오답 양쪽의 첫 숫자를 피한다. 옵션 하나라도 빠지면 다른 실험이 된다.
- 이 worker는 기존 출력이 있으면 이어서 실행한다. Unified의 실행 식별자 검사는 이 worker에 적용되지 않는다. 조건을 바꾸면 새 체크아웃을 사용한다. 감사 스크립트는 명령에 적힌 출력 경로를 사용한다.
- `results/ct_or_donor_transfer_20261127/local_2b_first_token_holdout/audit.json`에서 `status`, `tsp_by_frame`, `distinct_donor_first_token`과 `paired_tsp_and_correct_cf`를 확인한다. 기존에는 OFF 144행, ON 0행, 개입 288행이었다. 모델의 기본 응답이 바뀌면 TSP와 개입 수가 달라질 수 있다. 분모가 다르면 기존 결과와 별도 실행으로 남긴다.

이 절의 입력 생성과 감사 명령은 기존 스냅샷을 이용해 검증했다. 다른 GPU에서 동일한 결과가 나오는지는 재실행으로 확인해야 한다.
