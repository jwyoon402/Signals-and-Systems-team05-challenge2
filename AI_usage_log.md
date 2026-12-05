# 2026 신호 및 시스템 2차 챌린지 — AI 활용 내역서

**팀명:** 5조 오버클록  
**팀원:** 윤종원, 이준수, 강은비  
**이전 제출:** 2026년 11월 28일 — MossFormerGAN_SE_16K
**이번 실험 기록:** 2026년 12월 5일 — MP-SENet + ZipEnhancer + GRE-Net DNS 앙상블

## 1. AI 활용 개요

### 1.1 사용 도구와 범위

생성형 AI **OpenAI ChatGPT**를 다음 작업의 보조 수단으로 사용하였다.

- 조원이 전달한 `noise_reduction-main` 프로젝트 구조 파악 및 실행 환경 구성
- Windows PowerShell / VS Code / NVIDIA CUDA 설치 관련 명령 작성과 오류 분석
- 혼합비 탐색, 주파수별 앙상블, Optuna 및 모델 결합 실험 코드 작성 보조
- 공개 Validation PESQ-WB·SNR 결과의 비교 및 다음 실험 방향 선정
- 기존 GitHub 저장소 형식을 유지한 제출 코드 통합과 문서 작성

AI는 실험 방법과 코드 초안을 제안하였다. **최종 점수는 사용자가 RTX 5060 Laptop GPU에서 직접 실행한 검증 결과**로 기록한다. AI가 제시한 수치와 실제 실험 값을 구분하여 채택했다.

### 1.2 이번 제출에서 직접 결정·검증한 사항

11월 28일의 MossFormerGAN 제출을 기준으로, 조원 모델을 로컬 환경에 재현한 뒤 MP-SENet·ZipEnhancer 혼합비를 탐색하였다. 이어 GRE-Net DNS를 독립 실행해 세 모델을 결합하고 전체 Validation을 다시 평가하였다. 파라미터 탐색에서 성능이 작게만 개선된 Optuna 후보는 사용하지 않고, **PESQ와 SNR이 모두 개선된 GRE-Net DNS 30% 결합안**을 제출 후보로 선택하였다.

## 2. AI 활용 과정 및 주요 질문·답변 요약

### 2.1 조원 모델의 로컬 실행 및 환경 구축

**AI에 질문한 내용**

- 조원 모델을 내 GitHub로 옮기고 성능을 개선하는 방법
- VS Code에서 모델을 실행하는 구체적인 명령과 가상환경 설정
- RTX 5060 Laptop GPU에서 CUDA 지원 PyTorch를 설치하는 방법

**AI가 제안한 내용**

- 가상환경 생성, CUDA 사용 가능 여부 점검, NVIDIA GPU 모델 확인
- PyTorch 2.15.0+cu132 설치 및 `infer.py` 실행
- 검증 WAV 164개 생성 후 `evaluate.py`로 성능 계산

**직접 확인한 내용**

GPU가 `NVIDIA GeForce RTX 5060 Laptop GPU`임을 확인하였고, `torch.cuda.is_available()`가 `True`로 출력되는 환경을 구성하였다. 조원 모델로 WAV 164개를 복원하여 **PESQ-WB 3.2223, SNR 18.2918 dB**를 측정하였다.

### 2.2 모델 간 혼합비 최적화

**AI에 질문한 내용**

- 기존 모델의 PESQ가 거의 변하지 않는 상황에서 추가 개선 방법
- MP-SENet과 ZipEnhancer의 혼합비를 자동 또는 반복 탐색하는 방법

**AI가 제안한 내용**

- `sweep_mix.py`를 사용한 24개 소규모 평가 및 전체 164개 검증
- 출력 혼합비를 80:20에서 60:40으로 변경해 비교

**직접 검증한 내용**

MP-SENet 60% + ZipEnhancer 40%에서 전체 Validation **PESQ-WB 3.2360, SNR 18.2113 dB**를 얻었다. 기존 80:20 설정보다 PESQ는 증가했으나 SNR은 다소 감소하였다.

### 2.3 SpectralRefiner 학습과 주파수별 앙상블 실험

**AI에 질문한 내용**

- 혼합비 개선만으로는 충분하지 않을 때 추가 학습 가능한지
- 다른 팀 아이디어의 주파수별 앙상블을 기존 모델에 적용할 수 있는지

**AI가 제안한 내용**

- 기존 `train_refiner.py`가 FastEnhancer 기반 보정 모델이라는 점을 구분하고, 앙상블 기반 보정 학습 코드를 별도로 실험
- 주파수 대역별 혼합 설정 후보를 학습 데이터에서 정한 뒤 검증에 적용

**직접 검증한 내용**

128개 학습/32개 검증을 이용한 2 Epoch 보정 실험에서는 PESQ가 **3.1833 → 3.1175**로 하락하였다. 다른 실험인 주파수별 앙상블은 전체 Validation에서 **PESQ-WB 3.2206**으로 기존 60:40보다 낮았다. 두 실험 모두 최종 모델에 사용하지 않았다.

### 2.4 GRE-Net 도입 및 모델 비교

**AI에 질문한 내용**

- 다른 모델 계열을 추가해 앙상블의 품질을 올릴 수 있는지
- GRE-Net의 DNS, VBD, Universal 사전학습 모델 실행 방법

**AI가 제안한 내용**

- GRE-Net 별도 환경 구축 및 WAV 1개 사전 테스트
- 전체 164개에 대해 DNS·VBD·Universal 모델을 개별 추론·평가
- GRE-Net DNS 출력과 60:40 기본 앙상블을 혼합

**직접 검증한 내용**

GRE-Net DNS는 단독 **PESQ 3.1584**, VBD는 1.8615, Universal은 2.8875였다. DNS 모델의 출력 30%를 혼합하자 전체 PESQ가 **3.2752**, SNR이 **18.3796 dB**로 개선되었다. 기존보다 특정 잡음 유형에서 이점이 있음을 잡음별 CSV 비교로 확인하였다.

### 2.5 Optuna 자동 최적화

**AI에 질문한 내용**

- 3.2대 PESQ에서 추가 향상을 위해 Optuna로 비율 및 출력 Gain을 탐색할 수 있는지

**AI가 제안한 내용**

- 학습 데이터 96개에서 GRE-Net 비율과 Gain을 탐색하고 전체 Validation에 적용
- 탐색 결과와 단순 GRE-Net 30% 혼합을 동시에 비교

**직접 검증한 내용**

Optuna 후보는 GRE-Net 약 31.78%, Gain 약 1.0213에서 Validation **PESQ 3.2755 / SNR 18.209 dB**를 기록하였다. PESQ 개선 폭이 **+0.0003**에 불과하고 SNR이 더 낮아, 최종적으로 GRE-Net 30%·Gain 1.0 조합을 선택했다.

### 2.6 GitHub 코드 통합 및 오류 해결

**AI에 질문한 내용**

- 11월 28일 제출 GitHub 형식과 `enhance.py` 실행 방식을 유지하는 방법
- Git 작업 브랜치, 서브모듈, 가상환경, `.gitignore` 구성 방법
- `.gitkeep` 파일을 GRE-Net이 읽으려다 발생한 음성 형식 오류의 해결 방법

**AI가 제안한 내용**

- 기존 저장소를 복제하여 `challenge2-ensemble-improvement` 브랜치에서 작업
- GRE-Net을 `third_party/GRE-Net` 서브모듈로 연결
- GRE-Net에는 WAV 파일만 모은 임시 입력 디렉터리를 전달
- 기존 테스트 출력이 남아 있을 때 덮어쓰지 않도록 안전 검사 적용

**직접 검증한 내용**

기존 저장소의 `enhance.py`를 새 앙상블 엔트리포인트로 교체하고, 프로젝트 내부 GRE-Net 가중치를 불러와 1개 WAV를 복원하였다. 이어 GitHub 작업 폴더 전용 CUDA 가상환경을 만들고 전체 164개 WAV를 다시 복원하여 **PESQ-WB 3.2752 / SNR 18.3796 dB**를 재현하였다.

## 3. 사용 모델과 알고리즘 이해

### 3.1 MP-SENet과 ZipEnhancer

두 사전학습 모델에서 독립적으로 복원된 음성 파형을 얻은 후 가중 평균하였다. 파형 혼합비 60:40은 공개 검증 데이터를 이용한 실험으로 선택하였다. 사전학습 가중치 자체를 수정한 것은 아니다.

### 3.2 GRE-Net DNS

GRE-Net DNS 모델을 추가로 적용하여 기존 앙상블과 출력을 혼합하였다. 전체 출력에서 GRE-Net 비율 30%가 단순 탐색과 실측 결과에서 유망했다.

### 3.3 Optuna 및 SpectralRefiner

Optuna는 이미 복원된 출력을 결합하는 비율과 Gain을 탐색하는 데 사용하였으며 모델 가중치를 학습한 것이 아니다. SpectralRefiner 보정 실험은 실제 학습을 수행하였지만 소규모 검증에서 성능이 떨어져 채택하지 않았다.

## 4. 실험 결과 및 성능 검증

| 실험 | 공개 Validation PESQ-WB | 공개 Validation SNR |
|---|---:|---:|
| 이전 제출 MossFormerGAN (11월 28일) | 3.135243 | 18.938744 dB |
| 조원 모델 원본 80:20 | 3.2223 | 18.2918 dB |
| 혼합비 변경 60:40 | 3.2360 | 18.2113 dB |
| 주파수별 앙상블 | 3.2206 | 18.0553 dB |
| GRE-Net DNS 단독 | 3.1584 | 18.0681 dB |
| GRE-Net VBD 단독 | 1.8615 | 6.2588 dB |
| GRE-Net Universal 단독 | 2.8875 | 13.4096 dB |
| **선택: GRE-Net DNS 30% 추가** | **3.2752** | **18.3796 dB** |
| Optuna 후보 | 3.2755 | 18.209 dB |

모든 위 점수는 **공개 Validation 164개**에 대한 값이다. SpectralRefiner 32개 소규모 실험은 표본이 달라 별도로 기록하였다. 이 수치를 비공개 Test 점수 또는 리더보드 순위로 표현하지 않는다.

## 5. AI 제안의 검증과 수정

이번 작업에서 AI가 생성한 코드와 명령을 실행 없이 신뢰하지 않았다. 특히 다음 문제를 직접 확인하고 수정하였다.

1. CPU 전용 PyTorch로 설치되어 CUDA가 `False`였던 문제
2. 원래 GitHub 폴더에 `.venv`가 없어서 Python 실행 파일을 찾지 못했던 문제
3. GRE-Net이 `input/.gitkeep`을 음성으로 처리하려다 실패한 문제
4. 이전 출력 WAV가 남아 있어 새 실행이 중단된 문제
5. GPU 모델명과 CUDA 가속 여부 확인
6. 서브모듈 내 GRE-Net 체크포인트 로딩과 경로 확인
7. 출력 WAV의 파일 개수 및 공개 Validation 지표 재현

## 6. 외부 모델 및 참고 자료

- GRE-Net: https://github.com/wangchengzhong/GRE-Net
- 기존 제출 MossFormerGAN / ClearerVoice-Studio: https://github.com/modelscope/ClearerVoice-Studio
- MP-SENet·ZipEnhancer 코드 및 체크포인트: 조원이 전달한 `noise_reduction-main` 프로젝트의 코드와 파일을 기반으로 사용; 원저작자 및 라이선스 확인 필요

외부 코드·가중치를 이용한 실험과 본 프로젝트에서 추가한 앙상블 및 실행 통합 코드를 구분하여 기록하였다.

## 7. 최종 선택 근거 및 한계

최종 선택은 검증 결과를 반복 재현한 GRE-Net DNS 30% 혼합이다. Optuna 후보는 PESQ의 소폭 상승에 비해 SNR 감소가 있었고, 주파수별 앙상블 및 Refiner 소규모 학습은 성능이 낮아 채택하지 않았다.

공개 Validation 164개를 반복해 확인한 만큼 비공개 Test에서의 일반화는 보장되지 않는다. 새로운 잡음이나 녹음 조건에서의 안정성을 추가 검증해야 하며, 리더보드 점수 및 순위는 별도 제출 결과로 확인해야 한다.

---

**AI 활용 및 검증에 관한 확인**

생성형 AI는 모델 탐색, 코드 초안 작성, 실험 설계와 오류 해결, 결과 해석, 문서 작성에 활용하였다. 최종 모델의 사용 여부와 점수 비교는 실제 실행 및 공개 Validation 검증 결과를 근거로 결정하였다.
