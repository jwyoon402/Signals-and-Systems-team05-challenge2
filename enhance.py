
from pathlib import Path
import os

import numpy as np
import soundfile as sf
import torch

# 제출 폴더를 기준으로 경로 설정
ROOT = Path(__file__).resolve().parent

INPUT_DIR = ROOT / "input"
OUTPUT_DIR = ROOT / "output"

CHECKPOINT_DIR = (
    ROOT / "checkpoints" / "MossFormerGAN_SE_16K"
)

# 모델 가중치가 제출 폴더 안에 있는지 확인
checkpoint_list = CHECKPOINT_DIR / "last_best_checkpoint"

if not checkpoint_list.is_file():
    raise FileNotFoundError(
        f"체크포인트 목록이 없습니다: {checkpoint_list}"
    )

checkpoint_name = checkpoint_list.read_text(
    encoding="utf-8"
).strip()

checkpoint_path = CHECKPOINT_DIR / checkpoint_name

if not checkpoint_path.is_file():
    raise FileNotFoundError(
        f"모델 가중치가 없습니다: {checkpoint_path}"
    )

print("===== 모델 가중치 확인 =====")
print("가중치:", checkpoint_path.name)

# 실행 중 Hugging Face 다운로드 비활성화
os.environ["HF_HUB_OFFLINE"] = "1"

# ClearVoice는 상대 경로로 체크포인트를 찾으므로
# 실행 위치를 제출 폴더로 고정
os.chdir(ROOT)

from clearvoice import ClearVoice

print("\n===== MossFormerGAN 모델 로딩 =====")

model = ClearVoice(
    task="speech_enhancement",
    model_names=["MossFormerGAN_SE_16K"]
)

print("모델 로딩 완료")
print("GPU 사용 가능:", torch.cuda.is_available())

# 입력 WAV 확인
if not INPUT_DIR.is_dir():
    raise FileNotFoundError(
        f"input 폴더가 없습니다: {INPUT_DIR}"
    )

wav_files = sorted(
    p for p in INPUT_DIR.iterdir()
    if p.is_file() and p.suffix.lower() == ".wav"
)

if not wav_files:
    raise RuntimeError("input 폴더에 WAV 파일이 없습니다.")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("\n===== 음성 잡음 제거 시작 =====")
print("입력 파일 수:", len(wav_files))


def enhance_channel(audio):
    """한 채널의 음성을 독립적으로 복원한다."""
    audio_input = audio[np.newaxis, :].astype(np.float32)

    with torch.no_grad():
        result = model(audio_input, False)

    enhanced = np.asarray(result).reshape(-1)
    enhanced = enhanced.astype(np.float32)

    if len(enhanced) != len(audio):
        raise RuntimeError("입력과 출력의 샘플 수가 다릅니다.")

    if not np.isfinite(enhanced).all():
        raise RuntimeError("출력에 NaN 또는 Inf가 있습니다.")

    return enhanced


# 모든 입력 WAV 처리
for index, input_path in enumerate(wav_files, start=1):

    audio, sr = sf.read(
        input_path,
        dtype="float32",
        always_2d=True
    )

    if sr != 16000:
        raise ValueError(
            f"{input_path.name}: 16kHz WAV가 아닙니다."
        )

    channels = []

    for ch in range(audio.shape[1]):
        channel_result = enhance_channel(audio[:, ch])
        channels.append(channel_result)

    enhanced = np.column_stack(channels)

    if enhanced.shape != audio.shape:
        raise RuntimeError("입출력 크기가 다릅니다.")

    output_path = OUTPUT_DIR / input_path.name

    # 반드시 for 반복문 안에서 저장
    sf.write(
        output_path,
        enhanced,
        sr,
        subtype="FLOAT"
    )

    # 저장된 파일이 실제로 존재하는지 확인
    if not output_path.is_file():
        raise RuntimeError(
            f"출력 WAV 저장 실패: {output_path}"
        )

    print(
        f"[{index}/{len(wav_files)}] "
        f"{input_path.name} 저장 완료"
    )

# 모든 반복이 종료된 다음 출력 개수 확인
saved_files = list(OUTPUT_DIR.glob("*.wav"))

print("\n===== 전체 처리 결과 =====")
print("입력 파일 수:", len(wav_files))
print("출력 파일 수:", len(saved_files))

assert len(saved_files) == len(wav_files), (
    f"파일 개수 불일치: "
    f"입력 {len(wav_files)}, 출력 {len(saved_files)}"
)

print("전체 WAV 저장 검증 통과!")
