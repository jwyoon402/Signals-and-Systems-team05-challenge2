# 2026 신호 및 시스템 2차 챌린지 — AI 활용 내역서

**팀명:** 5조 오버클록  
**팀원:** 윤종원, 이준수, 강은비  
**이전 제출:** 2026년 11월 28일 — MossFormerGAN_SE_16K
**최종 실험 기록:** 2026년 12월 13일 — 5개 모델 앙상블 (이전 Week 3 기록 포함)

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


---

# 최종 제출 추가 기록 — 2026년 12월 13일 (5개 모델)

## 1. 사용 AI와 목적

OpenAI ChatGPT를 모델 후보 탐색(TF-Locoformer), 기존 모델 결합, Optuna 혼합비 탐색, Windows CUDA 환경 구성, 코드 작성·오류 수정 및 GitHub 제출 문서 작성 보조에 사용하였다. AI의 제안은 최종 결과로 간주하지 않고 실제 로컬 실행 결과와 평가 프로그램으로 검증하였다.

## 2. 주요 질문·AI 제안·직접 검증

1. **MossFormerGAN을 Week 3 앙상블에 추가할 수 있는가?** Week 2 커밋의 가중치와 `clearvoice`를 별도 worktree에서 복구하고 164개를 복원하였다. Week 3 출력 75% + Moss 25%에서 PESQ-WB 3.3048 / SNR 18.7080 dB를 측정했고, 통합 코드에서도 재현하였다.
2. **어떤 외부 모델이 성능을 높일 수 있는가?** MERL의 공개 TF-Locoformer DNS 사전학습 가중치(59,972,116 bytes)를 받아 실험용 standalone STFT 추론 코드를 작성·검증했다. TF-Locoformer 단독 공개 Validation 점수는 PESQ-WB 3.2972 / SNR 9.1181 dB였다. 공식 ESPnet 파이프라인과 완전한 출력 일치는 검증하지 않았다.
3. **TF-Locoformer 출력 SNR이 낮은 원인은 무엇인가?** RMS 및 Gain 진단을 수행하여, 공개 Validation 일부로 산정한 전역 Gain 1.468에서 단독 PESQ-WB 3.2973 / SNR 20.168 dB를 얻었다. 파일별 Clean 음성을 이용한 Oracle Gain은 진단에만 사용했고 최종 추론에는 적용하지 않았다.
4. **Optuna로 혼합비와 Gain을 개선할 수 있는가?** Week 3 + Moss의 2출력 40회 탐색에서는 전체 PESQ가 3.3048보다 낮아 채택하지 않았다. TF-Locoformer를 추가한 3출력 80회 탐색에서 약 Week 3 43.36%, Moss 13.42%, TF-Locoformer 43.23%, 최종 Gain 0.9609를 선택했다. 고정 TF Gain 1.468을 먼저 적용했으며, 정확한 값은 `final5_params.json`을 따른다.
5. **최종 코드를 어떻게 재현할 수 있는가?** AI가 제안한 `enhance.py` 통합 코드를 사용하여 동일한 공개 Validation Noisy WAV 164개를 다시 복원하고, 출력 수·16kHz/모노/48,000 샘플·PESQ-WB 및 SNR을 직접 확인하였다. 최종 결과는 **PESQ-WB 3.3978 / SNR 18.6657 dB**로 확인되었다.

## 3. 이전 제출과 비교

| 모델 또는 단계 | 공개 Validation PESQ-WB | 공개 Validation SNR |
|---|---:|---:|
| 11월 28일 MossFormerGAN | 3.1352 | 18.9387 dB |
| 12월 5일 3개 모델 (Week 3) | 3.2752 | 18.3796 dB |
| 4개 모델 (Moss 추가) | 3.3048 | 18.7080 dB |
| 5개 모델 (TF + Optuna) | **3.3978** | **18.6657 dB** |

모델 가중치 자체를 새로 학습하지 않았으며, 사전학습 모델의 선택·파형 결합·Gain을 조정하였다. 공개 Validation 96개 최적화, 68개 진단에 사용했지만 두 집합 모두 반복 사용된 공개 데이터이므로 독립적 비공개 검증으로 표현하지 않는다. TF-Locoformer를 순차적으로 끼워 넣는 구조는 아이디어로 검토했으나 이번 최종 선택 모델은 **병렬 파형 앙상블**이다.

## 4. AI 제안 중 수정·보류한 내용과 주의점

- 초기 TF-Locoformer 추론의 SNR이 낮아, 모델 성능이 아닌 출력 Gain·정규화 처리 차이를 의심하여 별도 진단을 수행했다.
- Optuna 후보는 탐색용 점수만 보지 않고 68개 진단용 및 전체 164개 Validation을 평가하여 선택했다.
- `yamlargparse`, `tqdm`, `torchaudio` 누락으로 발생한 런타임 오류를 실제 설치·실행으로 해결했다.
- 최종 5개 모델 코드는 가중치·코드의 로컬 경로만 사용하도록 구성했고, 새 복제 환경에서의 독립 실행 검증은 **별도로 시행 후 결과를 기록해야 한다.**
- 공개 Validation PESQ-WB 3.3978은 **히든 테스트 결과 또는 리더보드 점수로 주장하지 않는다.**

## 5. 직접 확인한 외부 코드·가중치

- TF-Locoformer (MERL): https://github.com/merlresearch/tf-locoformer — DNS 체크포인트 `valid.loss.ave_5best.pth`, standalone separator 및 DNS STFT 설정을 활용
- MossFormerGAN / ClearerVoice-Studio: https://github.com/modelscope/ClearerVoice-Studio — 기존 Week 2 제출 코드 및 체크포인트 재사용
- GRE-Net: https://github.com/wangchengzhong/GRE-Net — 기존 DNS 가중치 재사용
- MP-SENet: https://github.com/yxlu-0102/MP-SENet — 기존 제출 코드·가중치 재사용
- ZipEnhancer: https://www.modelscope.cn/models/iic/speech_zipenhancer_ans_multiloss_16k_base — 기존 제출 코드·가중치 재사용

원저작자, 라이선스 및 가중치 재배포 조건은 `THIRD_PARTY_NOTICES.md`에 별도로 정리한다.
