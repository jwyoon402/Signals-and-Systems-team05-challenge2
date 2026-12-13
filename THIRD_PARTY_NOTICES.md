# 외부 모델 라이선스 및 출처 고지 (Third-party notices)

본 프로젝트 최종 버전은 MP-SENet, ZipEnhancer, GRE-Net DNS, MossFormerGAN, TF-Locoformer의 5개 모델 앙상블이다. 공개된 소스코드와 사전학습 가중치를 프로젝트에 활용했으며, 아래의 **코드 라이선스, 가중치 동일성, 재배포 권한 확인 여부는 서로 구분**한다.

## MP-SENet

- 공식 출처: https://github.com/yxlu-0102/MP-SENet
- 원저작권: Copyright (c) 2023 Yexin Lu
- 소스 코드 라이선스: MIT. 원문은 [`licenses/MP-SENet-MIT.txt`](licenses/MP-SENet-MIT.txt)
- 프로젝트 내 수정 코드: `denoise/mpsenet/` (참조 커밋: `89932cfe90d1dacb8e170e4a331d762462c21792`)
- 체크포인트: `weights/mpsenet_dns.pt`
- SHA-256: `97a77ba67c5c484c65363bb703ea85962f773ca0819e22ce81b4ec33db5e7206`
- 해시가 일치하는 [공개 가중치 복사본](https://huggingface.co/rossijakob/toothless-esnet/commit/18b96150c8a939e955a23d9b8b5274b4a3c0cee2)

## ZipEnhancer

- 원저작권 표시: Copyright (c) Alibaba, Inc. and its affiliates.
- 모델 출처: https://www.modelscope.cn/models/iic/speech_zipenhancer_ans_multiloss_16k_base
- 코드 주석에 표기된 ModelScope 기준 커밋: `e71057cacf6b9f977e20f41e6d767b4ad1557171`
- 프로젝트 내 수정 코드: `denoise/zipenhancer/` (원본 저작권 및 수정 사실 표기 유지)
- 공개 모델 카드의 라이선스: Apache License 2.0. 라이선스 전문: 최상위 [`LICENSE`](LICENSE)
- 체크포인트: `weights/zipenhancer_16k.pt`
- SHA-256: `b18896915e27a821585584221d0c0820f35e12145315ae3f1e73ccd5a68d195f`
- 해시가 일치하는 [공개 가중치 복사본](https://huggingface.co/miche8082/omega_xsn0m/blob/main/models/iic/speech_zipenhancer_ans_multiloss_16k_base/pytorch_model.bin)
- [모델 카드 라이선스 표기의 공개 복사본](https://huggingface.co/momfun/hypelassie2-09-50/blob/d4b0f09314e954726dbb527f736c55b3fed0f6b2/models/iic/speech_zipenhancer_ans_multiloss_16k_base/README.md)

## GRE-Net DNS

- 공식 출처: https://github.com/wangchengzhong/GRE-Net
- 도입 방식: `third_party/GRE-Net` Git 서브모듈
- 사용하는 가중치: `third_party/GRE-Net/checkpoints/g_dns_best`
- **라이선스 미확인:** 원본 저장소 최상위에 명시적인 `LICENSE` 파일이 확인되지 않았다. 공식 가중치가 공개되어 있고 Git 서브모듈로 참조한다는 사실만으로 별도의 사용·수정·재배포 허가가 자동 확보되지는 않는다. 원저작자의 허가 조건을 확인할 필요가 있다.

## 라이선스 범위 및 해시 해석

- 최상위 `LICENSE` 파일이 존재한다고 해서 이 프로젝트에 포함된 모든 모델에 Apache License 2.0이 자동 적용되는 것은 아니다.
- MP-SENet의 MIT 라이선스 고지와 ZipEnhancer의 원본 저작권·Apache 2.0 고지를 유지한다.
- 체크포인트의 SHA-256과 공개된 복사본의 해시가 일치하는 것은 동일한 파일이라는 증거지만, 저작권자의 모든 재배포 허가를 입증하는 것은 아니다.
- 이 문서는 외부 저작물에 대해 새로운 라이선스나 이용 권한을 부여하지 않는다.


## MossFormerGAN / ClearerVoice-Studio — 최종 버전 추가

- 원본 공개 코드: https://github.com/modelscope/ClearerVoice-Studio
- 사용 방식: 2026년 11월 28일 기존 제출의 `clearvoice/` 코드와 `checkpoints/MossFormerGAN_SE_16K/last_best_checkpoint.pt` 재사용
- 파일 식별: `checkpoints/MossFormerGAN_SE_16K/last_best_checkpoint`에 적힌 로컬 체크포인트 이름을 따라 로딩
- 배포 시 원본 소스의 개별 라이선스·저작권 고지와 가중치 이용 조건을 확인해야 한다. 기존 저장소의 최상위 라이선스가 이 외부 가중치에 자동 적용되는 것은 아니다.

## TF-Locoformer / Mitsubishi Electric Research Laboratories (MERL) — 최종 버전 추가

- 공식 저장소: https://github.com/merlresearch/tf-locoformer
- 연구: Saijo et al., *TF-Locoformer: Transformer with Local Modeling by Convolution for Speech Separation and Enhancement*, IWAENC 2024
- 사용 소스: `standalone/tflocoformer_separator.py` (원문 Copyright (C) 2024 MERL; SPDX-License-Identifier: Apache-2.0 고지 유지)
- 사용 가중치: `egs2/dns_ins20/enh1/exp/enh_train_enh_tflocoformer_raw/valid.loss.ave_5best.pth` (59,972,116 bytes, Git LFS)
- 추론 방식: 원본 ESPnet 전체 실행 대신 공식 standalone separator와 DNS 설정(STFT n_fft=256/hop=128)을 참고하여 작성한 별도 추론 코드; 공식 ESPnet 결과와 완전 동일함은 검증하지 않음
- 소스의 Apache-2.0 표기와 가중치 재배포 조건은 구분해 검토한다. 원저작권 고지를 보존한다.
