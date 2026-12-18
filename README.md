# Mixed-τ SNN: 레이어별 τ 탐색 실험

Binary Neural Network의 3×3 커널을 레이어마다 `2^τ`개의 패턴(codebook)으로만 표현해 1bit보다 작게 압축하는 코드입니다.
τ가 작을수록 모델이 작고 연산이 적지만 정확도가 떨어지므로, **정해진 예산 안에서 레이어별로 가장 좋은 τ를 찾는 것**이 목표입니다.
모델은 BiRealNet-18이고, τ를 정할 binary conv 레이어는 16개입니다.

실험은 세 단계입니다.

| 단계 | 스크립트 | 하는 일 | 결과물 |
|---|---|---|---|
| 1. Search | `train_search.py` | 레이어별로 어떤 τ(1~8)를 선호하는지 학습 | `search_checkpoint.pth.tar` |
| 2. Select | `select_tau.py` | 예산(저장 용량, 연산량)에 맞는 τ 16개를 DP로 선택 | 화면에 출력되는 `τ_list` |
| 3. Retrain | `train_retrain.py` | 선택한 τ로 고정하고 처음부터 다시 학습 | `retrain_best.pth.tar`, 최종 정확도 |

예산만 바꿔 볼 때는 1단계를 다시 할 필요 없이 2, 3단계만 반복하면 됩니다.

## 1. 환경 준비

| 항목 | 버전 |
|---|---|
| Docker 이미지 | `pytorch/pytorch:2.1.0-cuda12.1-cudnn8-devel` |
| PyTorch / CUDA | 2.1.0 / 12.1 |
| 실험에 사용한 GPU | RTX 4090 24GB × 2 |

호스트에는 NVIDIA 드라이버, Docker, [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)이 필요합니다(Windows는 Docker Desktop + WSL2).
추가로 설치할 Python 패키지는 없습니다.

### 폴더 만들기

호스트에 아래처럼 준비합니다. 이 저장소의 파일은 `code/mixedSNN`에 넣습니다.

```
~/snn/
├── code/
│   └── mixedSNN/     # 이 저장소
└── datasets/         # 데이터셋
```

### 이미지 받기 (처음 한 번, 압축 상태로 약 9GB)

```bash
docker pull pytorch/pytorch:2.1.0-cuda12.1-cudnn8-devel
```

### 컨테이너 만들기 (처음 한 번)

```bash
docker run -it \
    --name snn \
    --gpus all \
    --shm-size=32g \
    -v ~/snn/code:/workspace/code \
    -v ~/snn/datasets:/workspace/datasets \
    pytorch/pytorch:2.1.0-cuda12.1-cudnn8-devel \
    /bin/bash
```

- `-v 호스트경로:컨테이너경로`: 폴더를 공유합니다. 코드와 결과가 호스트에 남으므로 컨테이너를 지워도 사라지지 않습니다.
- `--shm-size`: 데이터 로더가 쓰는 공유 메모리입니다. RAM이 적으면 `8g` 정도로 줄이세요.
- Windows PowerShell에서는 줄 끝의 `\`를 없애고 한 줄로 입력하고, 경로는 `C:/snn/code`처럼 씁니다.

### 컨테이너에 다시 들어가기

```bash
docker start snn
docker exec -it snn /bin/bash
```

### GPU 확인 (컨테이너 안에서)

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count())"
```

두 번째 값이 `True`여야 합니다. `False`면 학습 스크립트가 **아무 메시지 없이 바로 종료**됩니다.

## 2. 데이터셋 준비

**CIFAR-10**: 할 일이 없습니다. 첫 실행 때 `--data` 경로에 자동으로 받아집니다. 처음이라면 CIFAR-10부터 해 보세요.

**Tiny ImageNet**: 컨테이너 안에서 받아 압축을 풉니다. 검증 폴더(`val_organized`)는 첫 실행 때 자동으로 만들어집니다.

```bash
cd /workspace/datasets
python -c "import urllib.request as u; u.urlretrieve('http://cs231n.stanford.edu/tiny-imagenet-200.zip', 'tiny.zip')"
python -m zipfile -e tiny.zip .
```

**ImageNet**: 직접 받아 `ILSVRC2012/train/<클래스>/`, `ILSVRC2012/val/<클래스>/` 구조로 둡니다.

## 3. 실험하기 (CIFAR-10 예시)

모든 명령은 컨테이너 안의 코드 폴더에서 실행합니다.

```bash
cd /workspace/code/mixedSNN
```

GPU가 하나면 아래 명령의 `CUDA_VISIBLE_DEVICES=0,1`을 `CUDA_VISIBLE_DEVICES=0`으로 바꾸세요.

### 3-0. 동작 확인 (선택)

긴 학습 전에 2 epoch만 돌려 오류가 없는지 봅니다. 이때 나오는 정확도는 의미가 없습니다.

```bash
CUDA_VISIBLE_DEVICES=0,1 python train_search.py \
    --dataset cifar10 --data /workspace/datasets/CIFAR10 \
    --epochs 2 --warmup-epochs 0 --save models/smoke_test
```

### 3-1. Search (Phase 1)

```bash
CUDA_VISIBLE_DEVICES=0,1 python train_search.py \
    --dataset cifar10 --data /workspace/datasets/CIFAR10 \
    --batch_size 128 --epochs 50 \
    --lambda-cost 0.1 --alpha-cost 1.0 \
    --save models/search_cifar10_L01A1
```

기존 로그에서는 50 epoch에 약 0.9~2.8시간 걸렸습니다.

| 옵션 | 의미 | 기본값 |
|---|---|---|
| `--lambda-cost` | 비용을 얼마나 중시할지. 클수록 작은 τ를 선호 | 0.1 |
| `--alpha-cost` | 비용의 종류. 1.0은 저장 용량만, 0.0은 연산량(BitOPs)만, 0.5는 반반 | 1.0 |
| `--warmup-epochs` | τ 선호도를 학습하기 전에 가중치만 학습하는 epoch 수 | 10 |
| `--use-gumbel` | softmax 대신 Gumbel-Softmax 사용 | 꺼짐 |

학습 데이터를 반으로 나눠 가중치와 τ 선호도를 각각 학습합니다. 이 단계의 `val acc`는 나머지 절반으로 잰 값이므로 최종 정확도로 쓰지 마세요.

### 3-2. Select (Phase 2)

저장 용량(Mbit), 연산량(×10⁹ ACEv2) 중 하나 또는 둘 다 예산으로 줍니다. GPU 없이 몇 초면 끝납니다.

```bash
# 저장 용량 기준
python select_tau.py \
    --search-checkpoint models/search_cifar10_L01A1/search_checkpoint.pth.tar \
    --dataset cifar10 --storage-budget 2.44

# 연산량 기준
python select_tau.py \
    --search-checkpoint models/search_cifar10_L01A1/search_checkpoint.pth.tar \
    --dataset cifar10 --bitops-budget 0.315
```

출력 예시입니다. τ 값은 Search 결과에 따라 달라집니다.

```
  Total storage: 2.423 Mbit / 2.44 Mbit (99.3%)
  Total ACEv2:  0.3731 ×10^9
  τ_list = [4, 5, 5, 3, 5, 4, 4, 3, 3, 4, 2, 3, 5, 1, 1, 1]
```

**예산은 얼마로 정하나요?** 모든 레이어에 같은 τ를 쓸 때의 비용을 기준으로 고르면, 같은 비용의 균일 τ 모델과 비교할 수 있습니다.

| 균일 τ | 저장 용량 (Mbit, 공통) | ACEv2 (×10⁹), CIFAR-10 / Tiny ImageNet | ACEv2 (×10⁹), ImageNet |
|---|---|---|---|
| 1 | 1.221 | 0.307 | 0.939 |
| 2 | 2.442 | 0.315 | 0.965 |
| 3 | 3.663 | 0.332 | 1.016 |
| 4 | 4.885 | 0.365 | 1.118 |
| 5 | 6.108 | 0.432 | 1.322 |
| 6 | 7.333 | 0.565 | 1.730 |
| 7 | 8.563 | 0.832 | 2.547 |
| 8 | 9.802 | 1.365 | 4.180 |

τ=1 행이 가능한 최솟값입니다. 예산이 이보다 작으면 `Infeasible` 오류가 납니다.
비용은 binary conv 16개만 계산하며 첫 conv, downsample, FC 레이어는 포함하지 않습니다.

### 3-3. Retrain (Phase 3) 

3-2에서 나온 `τ_list` 16개를 `--tau-list`에 그대로 넣습니다.

```bash
CUDA_VISIBLE_DEVICES=0,1 python train_retrain.py \
    --dataset cifar10 --data /workspace/datasets/CIFAR10 \
    --batch_size 256 --learning_rate 1e-3 --epochs 200 --seed 0 \
    --tau-list 4 5 5 3 5 4 4 3 3 4 2 3 5 1 1 1 \
    --save models/retrain_cifar10_S2.44
```

마지막에 출력되는 `Retrain complete. Best val acc`가 **최종 결과**입니다(CIFAR-10 테스트셋 기준).

비교용 균일 τ 모델은 같은 값을 16번 넣고 `--save`만 바꿔 학습합니다. 예: τ=2

```bash
    --tau-list 2 2 2 2 2 2 2 2 2 2 2 2 2 2 2 2 --save models/retrain_cifar10_uniform2
```

## 4. 결과 확인

| 위치 | 내용 |
|---|---|
| `<--save 폴더>/search_checkpoint.pth.tar` | Search의 마지막 epoch 상태 |
| `<--save 폴더>/retrain_checkpoint.pth.tar` | Retrain의 마지막 epoch 상태 |
| `<--save 폴더>/retrain_best.pth.tar` | Retrain에서 정확도가 가장 높았던 모델 |
| `log/search_log.txt`, `log/retrain_log.txt` | epoch별 기록. 모든 실험이 한 파일에 이어서 쌓임 |

```bash
grep -E "args =|Best val acc|tau_list:" log/retrain_log.txt
```

## 5. 주의할 점

- **실험마다 `--save`를 다르게 지정하세요.** 같은 폴더에 체크포인트가 있으면 자동으로 이어서 학습합니다. 새 설정으로 실행해도 이전 실험을 이어받거나, 학습 없이 바로 끝나거나, τ가 다르면 `size mismatch` 오류가 납니다.
- 중단된 실험은 같은 명령을 다시 실행하면 이어집니다. 단, Retrain은 optimizer 상태를 복원하지 않아 한 번에 끝까지 돌린 것과 결과가 조금 다를 수 있습니다.
- 학습을 켜 둔 채 나가려면, `docker run` 또는 `docker exec`로 들어간 터미널에서 `Ctrl+P`, `Ctrl+Q`를 차례로 누릅니다.

| 증상 | 해결 |
|---|---|
| 메시지 없이 바로 종료 | 1장의 GPU 확인을 실행. `--gpus all` 없이 만든 컨테이너라면 다시 생성 |
| `CUDA out of memory` | `--batch_size`를 줄임 |
| `bus error` 또는 shared memory 오류 | `--shm-size`를 늘려 컨테이너를 다시 만들거나 `-j 0` 추가 |
| `Infeasible` | 3-2 표의 τ=1 값보다 큰 예산을 지정 |

## 6. 다른 데이터셋으로 실험하기

세 단계 모두 `--dataset`을, Search와 Retrain은 `--data`도 함께 바꿉니다.

| 데이터셋 | `--dataset` | `--data` |
|---|---|---|
| CIFAR-10 | `cifar10` | `/workspace/datasets/CIFAR10` |
| Tiny ImageNet | `tinyimagenet` | `/workspace/datasets/tiny-imagenet-200` |
| ImageNet | `imagenet` | `/workspace/datasets/ILSVRC2012` |

ImageNet은 두 가지가 다릅니다.

- 사전학습된 ResNet-34를 teacher로 사용하며, 첫 실행 때 자동으로 내려받습니다.
- activation만 이진화해 미리 학습한 `checkpoint_ba.pth.tar`가 `--save` 폴더에 있으면 초기값으로 불러옵니다. 없으면 **경고 없이** 처음부터 학습합니다. 이 파일을 만드는 코드는 이 저장소에 없습니다.

## 파일 구성

```
train_search.py      1단계: τ 선호도 탐색
select_tau.py        2단계: 예산에 맞는 τ 선택 (DP)
train_retrain.py     3단계: 고정 τ로 재학습
birealnet.py         모델 정의 (탐색용, 고정 τ용)
cost.py              저장 용량, BitOPs 계산식
modules/             커널을 2^τ개 패턴으로 이진화하는 모듈
utils.py             loss, 정확도, 로그 도구
```
