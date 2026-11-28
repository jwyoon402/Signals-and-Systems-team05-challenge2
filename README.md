# 2026 신호 및 시스템 2차 챌린지 — 음성 잡음 제거

**팀명:** 5조 오버클록  
**팀원:** 윤종원, 이준수, 강은비  
**제출 모델:** MossFormerGAN_SE_16K

## 1. 프로젝트 개요

본 프로젝트는 잡음이 포함된 음성(Noisy WAV)에서 배경 잡음을 제거하면서 원래 말소리를 최대한 보존하는 것을 목표로 한다.

2차 챌린지에서는 기존 U-Net 기반 모델보다 높은 음질 개선 성능을 확보하기 위해 공개 사전 학습 모델들을 검토하고, 동일한 Validation 데이터에서 성능을 비교하였다.

최종적으로 Validation PESQ-WB와 SNR이 높았던 **MossFormerGAN_SE_16K**를 제출 후보로 선택하였다.

## 2. 모델 및 접근 방법

사용 모델은 ClearerVoice-Studio의 **MossFormerGAN_SE_16K**이다.

- 딥러닝 기반 음성 향상 모델
- 16kHz 음성 입력 사용
- 공개 사전 학습 가중치 활용
- 이번 제출 버전에서는 추가 학습이나 미세조정을 진행하지 않음
- 입력 WAV의 각 채널을 독립적으로 처리
- Clean 음성은 성능 평가에만 사용하며 추론 과정에는 사용하지 않음

사전 학습 모델과 실행 코드의 출처는 7절에 기록하였다.

## 3. 개발 및 검증 환경

| 항목 | 환경 |
|---|---|
| 운영체제 | Windows |
| Python | 3.12.10 |
| GPU | NVIDIA GeForce RTX 5060 Laptop GPU |
| PyTorch | 2.14.1+cu130 |
| CUDA | 13.0 |
| ClearVoice | 0.1.2 |
| NumPy | 1.26.4 |
| SoundFile | 0.12.1 |
| Librosa | 0.10.2.post1 |

기타 의존성은 `requirements.txt`에 기록하였다.

## 4. 제출 파일 구성

- `enhance.py` — 전체 WAV에 대한 잡음 제거 실행 코드
- `clearvoice/` — 실행에 필요한 모델 구조 및 추론 소스코드
- `checkpoints/MossFormerGAN_SE_16K/last_best_checkpoint.pt` — 사전 학습 가중치
- `checkpoints/MossFormerGAN_SE_16K/last_best_checkpoint` — 가중치 선택 파일
- `requirements.txt` — Python 패키지 의존성
- `input/` — 입력 WAV 폴더
- `output/` — 출력 WAV 폴더
- `LICENSE` — 원본 프로젝트 라이선스

`input/`과 `output/`에는 제출 시 테스트 음성 데이터를 포함하지 않는다.

## 5. 설치 및 실행 방법

### 5.1 환경 준비

Python 3.12 환경을 권장한다.

Windows에서 가상환경을 생성하는 예시는 다음과 같다.

`py -3.12 -m venv .venv`

CUDA 13.0 지원 PyTorch를 설치하는 데 사용한 명령어는 다음과 같다.

`.\.venv\Scripts\python.exe -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu130`

나머지 의존성을 설치한다.

`.\.venv\Scripts\python.exe -m pip install -r requirements.txt`

GPU 환경이 다른 경우에는 해당 환경에 적합한 PyTorch 설치 방법을 사용해야 한다.

### 5.2 입력 파일 준비

잡음 제거할 WAV 파일을 저장소 최상위의 `input/` 폴더에 넣는다.

- 입력 샘플레이트: 16,000Hz
- 입력 형식: WAV
- 모노 및 다중 채널 지원
- 각 채널과 샘플 수를 유지하여 출력

### 5.3 실행 명령어

저장소 최상위 폴더에서 다음 명령어를 실행한다.

`.\.venv\Scripts\python.exe enhance.py`

가상환경이 활성화된 경우에는 `python enhance.py`로도 실행할 수 있다.

실행 결과는 `output/` 폴더에 저장된다.

입력 파일 하나당 출력 WAV 하나가 생성되며, 입력과 **동일한 파일명**을 사용한다. 출력 WAV는 32-bit FLOAT 형식으로 저장한다.

모델 가중치는 저장소에 포함되어 있으므로 추론 중 별도 다운로드가 필요하지 않다.

## 6. 실험 및 평가 결과

### 6.1 Validation PESQ-WB

동일한 Validation 음성 164개를 이용해 평가하였다.

| 모델 | 평균 PESQ-WB |
|---|---:|
| Noisy 원본 | 1.394672 |
| MetricGAN+ | 1.762098 |
| 기존 U-Net v2 | 2.302314 |
| **MossFormerGAN** | **3.135243** |

MossFormerGAN은 기존 U-Net v2보다 평균 PESQ-WB가 **0.832929** 높았다.

또한 164개 음성 모두에서 원래 Noisy 입력보다 PESQ-WB가 개선되었다.

### 6.2 Validation SNR

| 항목 | 평균 SNR |
|---|---:|
| Noisy 원본 | 9.634146 dB |
| MossFormerGAN | **18.938744 dB** |
| 개선량 | **+9.304599 dB** |

SNR은 Clean 음성과 입력 또는 복원 음성 사이의 오차를 이용해 계산하였다.

### 6.3 청취 및 스펙트로그램 비교

바람, 기계, 사이렌 잡음이 포함된 Validation 음성을 직접 청취하고 스펙트로그램을 비교하였다.

분석 결과, 배경 잡음이 크게 감소했으며 주요 음성 구조도 비교적 잘 보존되었다.

다만 일부 복원 음성에서 목소리가 미세하게 낮거나 어둡게 들리는 인상이 있었다. 음량을 보정한 음성과 원래 복원 음성을 청취 비교했을 때는 뚜렷한 차이를 느끼기 어려웠다. 실제 피치 변화 여부는 별도로 확인하지 않았다.

### 6.4 제출용 코드 재현 검증

제출용 `enhance.py`로 Validation 164개를 다시 처리하였다.

- 입력 파일: 164개
- 출력 파일: 164개
- 기존 실험 출력과 완전히 일치한 WAV: 164개
- 최대 샘플 차이: 0.0000000000
- 재현된 평균 PESQ-WB: **3.135243**
- 인터넷 차단 상태에서 추론 실행: 성공

또한 스테레오 및 3채널 테스트 WAV를 사용하여 샘플레이트, 샘플 수, 채널 수 유지 여부를 검증하였다. 각 채널의 복원 결과는 해당 모노 음성의 독립 실행 결과와 일치하였다.

## 7. 외부 모델 및 코드 출처

**ClearerVoice-Studio**

- GitHub: https://github.com/modelscope/ClearerVoice-Studio
- 사용 모델: `MossFormerGAN_SE_16K`
- 가중치 출처: https://huggingface.co/alibabasglab/MossFormerGAN_SE_16K
- 사용 범위: 사전 학습 가중치, 모델 구조, 추론 소스코드

ClearerVoice-Studio 소스코드는 Apache License 2.0으로 공개되어 있으며, 저장소에 원본 `LICENSE` 파일을 포함하였다. 사전 학습 가중치의 재배포 조건은 별도로 확인해야 한다.

## 8. 한계 및 향후 개선

현재 모델은 공개 Validation에서 높은 PESQ-WB와 SNR을 기록하였다. 그러나 비공개 Test에는 학습·Validation에 없는 잡음이 포함될 수 있다.

또한 일부 복원 음성에서 미세한 음색 변화가 느껴졌으므로, 향후에는 음성의 자연스러움과 주파수 특성 보존을 추가로 분석할 필요가 있다.

이번 제출에서는 검증된 MossFormerGAN 가중치를 변경하지 않고 사용하여 성능과 재현성을 유지하였다.