# 2026 신호 및 시스템 2차 챌린지 — 딥러닝 기반 음성 잡음 제거

**팀명:** 5조 오버클록
**팀원:** 윤종원, 이준수, 강은비
**최종 제출 후보:** MP-SENet + ZipEnhancer + GRE-Net DNS + MossFormerGAN + TF-Locoformer
**최종 실험일:** 2026년 12월 13일
**검증 결과:** 공개 Validation 164개, **PESQ-WB 3.3978 / SNR 18.6657 dB**

> 본 점수는 **공개 Validation** 데이터에서 측정한 값이다. 비공개 히든 테스트 483개에서의 점수나 순위와 동일하지 않다. 혼합비·Gain은 공개 Validation에서 탐색했으므로 과적합 가능성이 있다.

## 1. 프로젝트 개요

16 kHz 단일 채널 3초 Noisy WAV에서 말소리를 최대한 보존하고 잡음을 줄이는 프로젝트이다. 공개 사전학습된 다섯 음성 향상 모델의 출력 파형을 결합한다. **이번 최종 버전에서는 새 모델 가중치를 학습하지 않았으며**, 사전학습 가중치의 조합 및 고정 Gain을 최적화했다. 평가 정답 Clean WAV는 추론에 사용하지 않는다.

## 2. 모델 및 처리 흐름

### 2.1 사용 모델

- **MP-SENet:** 주파수 영역 기반 사전학습 음성 향상 모델
- **ZipEnhancer:** 사전학습 음성 향상 모델
- **GRE-Net DNS:** `third_party/GRE-Net/checkpoints/g_dns_best` 사용
- **MossFormerGAN:** `clearvoice/` 코드 및 `checkpoints/MossFormerGAN_SE_16K/`의 로컬 가중치 사용
- **TF-Locoformer:** MERL 공개 DNS 사전학습 가중치와 `standalone/tflocoformer_separator.py` 사용

### 2.2 앙상블 순서 및 혼합 방식

각 모델은 **같은 Noisy WAV를 독립적으로** 복원한다. MP-SENet → TF-Locoformer → MossFormerGAN 식의 순차 처리(cascade)는 **이번 제출 모델에 적용하지 않았다.**

1. Week 3 기본 앙상블: MP-SENet 42% + ZipEnhancer 28% + GRE-Net DNS 30%.
2. MossFormerGAN의 복원 파형을 별도로 생성한다.
3. TF-Locoformer의 복원 파형을 별도로 생성하고 **고정 Gain 1.468**을 적용해 PCM16으로 저장한다.
4. `final5_params.json`에 저장된 Optuna 혼합 비율과 최종 Gain을 적용한다.
5. 최종 출력을 **입력과 같은 이름**, **16 kHz·모노·48,000샘플·PCM16**으로 기록한다.

**파형 혼합식**

- `y_week3 = 0.42*y_MP + 0.28*y_Zip + 0.30*y_GRE`
- `y_tf_scaled = PCM16_clip(1.468*y_TF)`
- `y_final = PCM16_clip(gain*(w_week3*y_week3 + w_moss*y_Moss + w_tf*y_tf_scaled))`

선택된 비율은 대략 **Week 3 앙상블 43.36%, MossFormerGAN 13.42%, TF-Locoformer 43.23%, 최종 Gain 0.9609**이다. 정확한 값은 `final5_params.json`을 기준으로 한다. 가중치의 합은 1이며, 코드 내 PCM16 변환 순서도 평가 때와 동일하게 적용한다.

**주의:** TF-Locoformer는 공개 모델 가중치를 이용한 **실험용 독립 STFT 추론 구현**이다. 공식 ESPnet 전체 추론과 비트 단위 동등성을 검증한 것은 아니다. 본 제출의 재현성은 이 저장소의 해당 구현과 가중치를 기준으로 확인했다.

## 3. 개발 및 검증 환경

| 항목 | 확인한 환경 |
|---|---|
| OS | Windows |
| Python | 3.12.10 |
| GPU | NVIDIA GeForce RTX 5060 Laptop GPU |
| PyTorch | 2.15.0+cu132 |
| TorchAudio | 2.11.1+cu132 |
| 가상환경 의존성 | `pip check` 통과 |

위 조합은 **본 실험용 PC에서 동작한 버전**이며 다른 GPU, CPU, OS 환경에서의 동작을 보장하지 않는다. 특히 GPU 드라이버 및 CUDA 호환성을 확인해야 한다.

## 4. 제출 파일 구성

- `enhance.py` — **최종 추론 메인 프로그램**, 기본 `input/` → `output/`
- `infer.py`, `infer_gre30.py` — Week 3 기본 앙상블
- `infer_moss.py`, `clearvoice/`, `checkpoints/MossFormerGAN_SE_16K/` — MossFormerGAN
- `third_party/TF-Locoformer/infer_tf_loco_standalone.py`, `third_party/TF-Locoformer/standalone/tflocoformer_separator.py` — TF-Locoformer
- `third_party/TF-Locoformer/egs2/dns_ins20/enh1/exp/enh_train_enh_tflocoformer_raw/valid.loss.ave_5best.pth` — TF-Locoformer DNS 가중치
- `third_party/GRE-Net/` — GRE-Net **Git 서브모듈**
- `denoise/`, `weights/`, `submission_optimized.json` — MP-SENet 및 ZipEnhancer 구성
- `final5_params.json` — 선택된 혼합비 및 최종 Gain
- `.gitattributes` — 대용량 가중치 Git LFS 등록
- `requirements.txt`, `AI_usage_log.md`, `THIRD_PARTY_NOTICES.md` — 환경·실험·출처 기록

**MossFormerGAN 및 TF-Locoformer의 .pt/.pth 가중치는 Git LFS로 관리한다.** GitHub ZIP 다운로드가 아니라 `git clone`과 Git LFS로 실제 가중치를 내려받아야 한다.

## 5. 설치 및 실행 방법

### 5.1 소스와 가중치 받기

PowerShell에서 다음을 실행한다.

```powershell
git lfs install
git clone --recurse-submodules https://github.com/jwyoon402/Signals-and-Systems-team05-challenge2.git
cd Signals-and-Systems-team05-challenge2
git lfs pull
git submodule update --init --recursive
```

**중요:** 재현할 정확한 최종 제출 태그 또는 커밋은 제출 시 함께 안내한다. `main` 대신 해당 버전으로 체크아웃한 뒤 `git lfs pull`, `git submodule update --init --recursive`를 재실행한다.

### 5.2 Python 3.12 CUDA 환경

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132
.\.venv\Scripts\python.exe -m pip install torchaudio==2.11.1 --no-deps --index-url https://download.pytorch.org/whl/cu132
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

위 CUDA 전용 패키지 설치 명령은 **현재 PC에서 확인한 조합**을 재현하기 위한 것이며, 새 환경에서 패키지 배포·호환성 문제가 발생할 경우 검증이 필요하다. 다운로드 중 추가 모델 가중치를 받지 않도록 모델 파일 자체를 저장소에 포함한다.

### 5.3 입력 및 추론

`input/` 바로 아래에 테스트용 Noisy WAV를 넣는다. 파일마다 **16 kHz, 모노, 3초, 48,000샘플** 형식이어야 한다. 기존 결과 WAV가 있다면 별도로 보존한 뒤 `output/`이 비어 있을 때 실행한다.

```powershell
.\.venv\Scripts\python.exe enhance.py
```

기본 출력은 `output/`의 동일 파일명 WAV이다. 필요하면 별도 폴더도 지정 가능하다.

```powershell
.\.venv\Scripts\python.exe enhance.py --input-dir .\input --output-dir .\output
```

**입력 Noisy WAV 이외에 Clean WAV, 학습/검증 원본, 다른 사용자 폴더, 실행 중 가중치 다운로드가 필요하지 않아야 한다.** TF-Locoformer 및 MossFormerGAN은 로컬 경로의 체크포인트를 읽도록 구성했다.

### 5.4 검증 방법

공개 Validation Noisy WAV 164개를 별도 입력 폴더에 준비하고 같은 `enhance.py`를 이용해 164개를 직접 복원했다. 별도 평가 프로그램으로 계산한 최종 점수는 **PESQ-WB 3.3978 / SNR 18.6657 dB**이다. 입력과 결과 WAV는 GitHub에 포함하지 않는다.

## 6. 실험 과정 및 비교 결과

| 실험 | 공개 Validation PESQ-WB | 공개 Validation SNR |
|---|---:|---:|
| Noisy 원본 | 1.3947 | 9.6341 dB |
| 11월 28일 MossFormerGAN 제출 | 3.1352 | 18.9387 dB |
| 12월 5일 Week 3 앙상블 | 3.2752 | 18.3796 dB |
| Week 3 75% + MossFormerGAN 25% | 3.3048 | 18.7080 dB |
| TF-Locoformer 단독 (Gain 1.0) | 3.2972 | 9.1181 dB |
| TF-Locoformer 단독 (Gain 1.468) | 3.2973 | 20.168 dB |
| **선택: 5개 모델 Optuna 앙상블** | **3.3978** | **18.6657 dB** |

TF-Locoformer Gain 1.468은 **공개 Validation 일부 정답을 이용한 고정 보정값**이다. 추론 중 파일별 정답 참조를 사용하지 않는다. Optuna 80회 탐색에서는 공개 Validation 96개를 탐색용으로 사용하고 나머지 68개로 진단했다. 해당 68개도 반복 활용한 공개 Validation의 일부이므로 완전히 독립적인 테스트가 아니다.

Optuna 후보는 약 **Week3 43.36%, Moss 13.42%, TF 43.23%, Gain 0.9609**였고 전체 164개에서 점수를 재현했다. 기존 4개 모델만을 대상으로 한 Optuna 40회 탐색은 전체 PESQ가 개선되지 않아 채택하지 않았다.

TF-Locoformer 추가 전 4개 모델 대비 최종 PESQ-WB는 **+0.0930**, 12월 5일 Week 3 제출 대비 **+0.1226** 향상되었다. 단, 비공개 히든 테스트에서 동일한 향상이 나타난다는 보장은 없다.

## 7. 외부 코드·가중치 출처와 라이선스

- MP-SENet: https://github.com/yxlu-0102/MP-SENet
- ZipEnhancer: https://www.modelscope.cn/models/iic/speech_zipenhancer_ans_multiloss_16k_base
- GRE-Net: https://github.com/wangchengzhong/GRE-Net
- MossFormerGAN / ClearerVoice-Studio: https://github.com/modelscope/ClearerVoice-Studio
- TF-Locoformer (MERL): https://github.com/merlresearch/tf-locoformer

자세한 코드·가중치 경로, 저작권, 라이선스 확인 상태는 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)에 기록한다. 특정 프로젝트의 코드 라이선스가 사전학습 가중치의 재배포 허가까지 자동 보장하는 것은 아니다.

## 8. 한계 및 향후 개선

공개 Validation에 대한 다수의 모델 선택·Gain·혼합비 최적화로 과적합 위험이 있다. 모든 성능 수치는 공개 Validation 조건에서 측정되었으며, 실제 점수 기준인 비공개 히든 테스트에서는 잡음 유형별 성능이 달라질 수 있다. CPU 및 비Windows 환경은 별도로 검증하지 않았다. 향후에는 별도 데이터에서 일반화 검증, 순차 처리, 후처리 등을 평가할 수 있다.
