# 2026 신호 및 시스템 2차 챌린지 — 음성 잡음 제거

**팀명:** 5조 오버클록  
**팀원:** 윤종원, 이준수, 강은비  
**현재 제출 후보:** MP-SENet + ZipEnhancer + GRE-Net DNS 파형 앙상블
**업데이트:** 2026년 12월 5일

## 1. 프로젝트 개요

본 프로젝트는 잡음이 포함된 음성(Noisy WAV)에서 배경 잡음을 제거하면서 원래 말소리를 최대한 보존하는 것을 목표로 한다.

11월 28일 버전에서는 공개 사전학습 모델인 **MossFormerGAN_SE_16K**를 사용하였다. 이번 버전에서는 팀원이 공유한 MP-SENet 및 ZipEnhancer 모델을 재현하고, 혼합비 최적화와 GRE-Net DNS 추가 실험을 통해 **3개 모델 앙상블**로 변경하였다. 모델 가중치 자체를 새로 학습했다고 주장하지 않는다.

최종 공개 Validation 164개에서 **PESQ-WB 3.2752**, **SNR 18.3796 dB**를 측정하였다. 공개 Validation 점수는 비공개 리더보드 점수와 다를 수 있다.

## 2. 모델 및 접근 방법

### 2.1 모델 구성

사용 모델은 다음과 같다.

- **MP-SENet:** 잡음 제거를 위한 사전학습 모델
- **ZipEnhancer:** 별도 사전학습 음성 향상 모델
- **GRE-Net DNS:** GRE-Net의 DNS 잡음 제거 체크포인트 `g_dns_best`

먼저 MP-SENet과 ZipEnhancer의 출력 파형을 60:40으로 혼합하여 기본 앙상블을 만든다. 여기에 GRE-Net DNS 출력을 30% 결합한다.

\[
y_{\mathrm{base}}=0.6y_{\mathrm{MP}}+0.4y_{\mathrm{Zip}},\qquad
 y_{\mathrm{final}}=0.7y_{\mathrm{base}}+0.3y_{\mathrm{GRE}}
\]

즉 최종 비율은 **MP-SENet 42%, ZipEnhancer 28%, GRE-Net DNS 30%**이다. 추론 시에는 Noisy WAV만 사용한다. Clean WAV는 검증 지표 계산에만 사용한다.

### 2.2 선택 과정

공개 Validation에 대해 기본 모델, 모델 간 혼합비, 주파수별 혼합, GRE-Net DNS/VBD/Universal, Optuna 파형 혼합비와 Gain 탐색 등을 비교하였다. 실제 실험 결과는 6절에 기술하였다. 기존 MossFormerGAN의 추가 혼합은 **이번 버전에서 실행하지 않았으며 향후 실험으로 남겼다.**

## 3. 개발 및 검증 환경

| 항목 | 환경 |
|---|---|
| 운영체제 | Windows |
| Python | 3.12.10 |
| GPU | NVIDIA GeForce RTX 5060 Laptop GPU (8GB) |
| PyTorch | 2.15.0+cu132 |
| PyTorch CUDA 런타임 | 13.2 |
| NumPy | 2.5.5 |
| SciPy | 1.18.1 |
| SoundFile | 0.14.0 |
| Librosa | 1.0.1 |

동일한 CUDA 구성에서 `enhance.py`를 이용한 복원이 실제로 실행되었다. CPU 환경, 다른 운영체제 및 임의 길이·채널의 WAV는 이번 버전에서 별도 검증하지 않았다.

## 4. 제출 파일 구성

- `enhance.py` — 전체 WAV 추론을 실행하는 **메인 엔트리포인트**
- `infer.py` — MP-SENet과 ZipEnhancer 추론
- `infer_gre30.py` — GRE-Net DNS 추론 호출 및 70:30 최종 파형 혼합
- `denoise/` — MP-SENet·ZipEnhancer 관련 모델 및 오디오 처리 소스
- `weights/mpsenet_dns.pt`, `weights/zipenhancer_16k.pt` — 두 사전학습 가중치
- `weights/mpsenet_settings.json`, `weights/zipenhancer_settings.json` — 각 모델 설정
- `submission_optimized.json` — 기본 앙상블의 ZipEnhancer 비율 0.4 지정
- `third_party/GRE-Net/` — 외부 GRE-Net 저장소를 가리키는 Git **서브모듈** (체크포인트 포함)
- `.gitmodules` — 서브모듈 주소 및 경로
- `requirements.txt` — Python 의존성
- `input/`, `output/` — 입출력 디렉터리 (`.gitkeep`만 버전 관리)
- `AI_usage_log.md` — AI 도구 활용 및 실험 검증 기록

기존 11월 28일 버전의 MossFormerGAN 소스는 Git 커밋 이력에서 확인할 수 있다. 이전 버전의 불필요한 파일을 현 브랜치에서 정리하더라도 과거 커밋은 보존된다.

## 5. 설치 및 실행 방법

### 5.1 저장소 및 서브모듈 받기

Git 서브모듈 초기화가 반드시 필요하다. 다음 중 하나의 방법을 사용한다.

```powershell
git clone --recurse-submodules https://github.com/jwyoon402/Signals-and-Systems-team05-challenge2.git
```

기존에 복제한 폴더라면 다음 명령어를 사용한다.

```powershell
git submodule update --init --recursive
```

위 명령어는 GitHub에서 GRE-Net 소스와 포함된 사전학습 가중치를 내려받는다. **서브모듈을 받지 않으면 추론이 실행되지 않는다.**

### 5.2 Python 환경 설치

Windows에서 Python 3.12 가상환경을 생성한다.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

GPU 및 PyTorch의 CUDA 호환성은 실행 시스템에 따라 다르다. 위 설정은 RTX 5060 Laptop GPU에서 테스트한 환경이다. 설치 후 GPU 확인:

```powershell
.\.venv\Scripts\python.exe -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'No CUDA GPU')"
```

### 5.3 입력 파일 준비

`input/` 폴더에 noisy WAV를 저장한다. 현재 코드로 검증한 챌린지 입력 규격은 다음과 같다.

- 16,000 Hz, 모노(1채널), 3초(48,000 samples)
- WAV 파일만 처리 (`.gitkeep`은 무시)
- Clean/reference 파일을 추론 입력으로 사용하지 않음

### 5.4 실행 명령어

프로젝트 루트에서 다음 명령어를 실행한다.

```powershell
.\.venv\Scripts\python.exe enhance.py
```

가상환경이 활성화되어 있으면 `python enhance.py`로 실행할 수 있다. 입력과 동일한 파일명의 WAV를 `output/`에 저장하며, 현재 결과는 **16 kHz·모노·3초·PCM 16-bit**이다.

출력 폴더에 이미 `.wav` 파일이 있으면 기존 결과와 섞이지 않도록 실행을 중단한다. 재실행 전 필요에 따라 해당 파일을 백업 또는 정리한다.

### 5.5 재현 검증

동일한 Validation noisy WAV 164개를 `input/`에 넣어 새 프로젝트의 `enhance.py`로 전체 추론한 후, 프로젝트와 별도로 유지하는 검증 코드 `evaluate.py`로 PESQ-WB와 SNR을 계산하였다.

- 입력 WAV: 164개
- 출력 WAV: 164개
- 검증 PESQ-WB: **3.2752**
- 검증 SNR: **18.3796 dB**

검증 입력과 출력 WAV 및 실험 결과 CSV는 GitHub에 포함하지 않는다. 평가에 사용하는 정답 Clean 파일은 추론에 사용하지 않는다.

## 6. 실험 및 평가 결과

### 6.1 Validation PESQ-WB 비교

| 모델 또는 실험 | 평균 PESQ-WB | 평균 SNR |
|---|---:|---:|
| Noisy 원본 | 1.3947 | 9.6341 dB |
| 11월 28일 MossFormerGAN 제출 | 3.135243 | 18.938744 dB |
| MP-SENet 80% + ZipEnhancer 20% | 3.2223 | 18.2918 dB |
| MP-SENet 60% + ZipEnhancer 40% | 3.2360 | 18.2113 dB |
| GRE-Net DNS 단독 | 3.1584 | 18.0681 dB |
| GRE-Net VBD 단독 | 1.8615 | 6.2588 dB |
| GRE-Net Universal 단독 | 2.8875 | 13.4096 dB |
| **기본 앙상블 70% + GRE-Net DNS 30%** | **3.2752** | **18.3796 dB** |
| Optuna 최적화(GRE≈0.3178, Gain≈1.0213) | 3.2755 | 18.209 dB |

위 수치는 공개 Validation 164개를 이용한 결과이다. Optuna 조합은 PESQ가 0.0003 높았지만 SNR이 더 낮고 개선 폭이 미미하여 최종 후보에서 제외하였다.

11월 28일의 MossFormerGAN 대비 최종 PESQ-WB는 약 **+0.1400(4.46%)** 증가했으나, SNR은 약 **0.56 dB 감소**했다.

### 6.2 실패하거나 보류한 실험

- **주파수별 앙상블:** 검증 PESQ-WB 3.2206으로 기본 60:40 앙상블(3.2360)보다 낮아 채택하지 않았다.
- **SpectralRefiner 소규모 학습:** 학습 데이터 128개/검증 데이터 32개에서 Epoch 0의 PESQ 3.1833이 2 Epoch 뒤 3.1175로 하락하였다. 표본 크기가 다르므로 164개 전체 점수와 직접 비교하지 않는다.
- **GRE-Net VBD 및 Universal:** DNS보다 낮은 단독 성능을 기록하여 최종 앙상블에 추가하지 않았다.
- **Optuna:** 학습 데이터 96개에서 탐색한 후보가 전체 Validation에서 PESQ를 0.0003만 개선하여 복잡성 대비 이점이 작았다.

### 6.3 데이터별 오류 분석

잡음 유형별 성능을 비교한 결과, `broadband_noise`, `hf_channel`, `aircraft_cockpit` 등 일부 유형에서 PESQ가 낮았다. GRE-Net DNS는 전체 평균에서는 60:40 앙상블보다 낮았지만 `alarm_siren`, `aircraft_cockpit` 등 일부 유형에서 좋은 결과를 보였다. 따라서 최종적으로 DNS 출력을 소량 결합하였다.

### 6.4 제출용 코드 재현 검증

기존 실험 코드와 별개로 저장소 내 `enhance.py`를 이용하여 164개 공개 Validation WAV를 복원했고, **3.2752 / 18.3796 dB**가 재현되었다. 이 결과는 공개 Validation의 재현 검증이지 비공개 리더보드 점수 검증이 아니다. 현재 실험에서 사용하지 않은 잡음 유형에 대한 추가 일반화 검증은 향후 과제다.

## 7. 외부 모델 및 코드 출처

- **GRE-Net**: https://github.com/wangchengzhong/GRE-Net — DNS 사전학습 체크포인트 및 추론 코드, Git 서브모듈로 연결
- **MP-SENet / ZipEnhancer 코드 및 가중치**: 조원이 전달한 `noise_reduction-main` 프로젝트에 포함된 모델을 기반으로 재현 및 앙상블 실험을 수행함. 각 구성요소의 원저작자·라이선스 정보는 배포 전 별도 확인이 필요함
- **이전 제출 MossFormerGAN**: https://github.com/modelscope/ClearerVoice-Studio (11월 28일 커밋 참고)

현재 `LICENSE`는 이전 제출에 포함된 라이선스 파일이며, **새로 사용한 모든 모델·가중치의 재배포 권리를 자동으로 보장하지 않는다.** 각 원본 모델의 라이선스 및 출처를 확인하고 해당 고지를 유지해야 한다.

## 8. 한계 및 향후 개선

현재의 최고 결과는 공개 Validation 164개에 대한 결과이다. 여러 혼합비를 반복 평가하였으므로 공개 Validation에 과적합되었을 가능성이 있고, **비공개 Test 및 실제 리더보드에서 동일한 상승을 보장하지 않는다.**

추가 실험으로는 (1) 기존 MossFormerGAN을 포함한 4개 모델 앙상블, (2) 미사용 잡음을 포함한 별도 일반화 검증, (3) 잡음 원본 매칭 및 적응형 추론을 검토할 예정이다. 이번 제출에서는 검증된 세 모델 앙상블의 **재현성, 출력 규격, 실행 안정성**을 우선하였다.
