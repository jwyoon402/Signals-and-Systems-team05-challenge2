"""2차 챌린지 제출용 U-Net v2 Epoch 16 추론 코드.

사용:
    python enhance.py --input_dir input --output_dir output

같은 폴더에 model.pt를 두세요. 16 kHz 모노 WAV를 처리합니다.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch import nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(8, out_channels),
            nn.SiLU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(8, out_channels),
            nn.SiLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class UNetMask(nn.Module):
    def __init__(self):
        super().__init__()
        self.n_fft = 512
        self.hop = 128
        self.register_buffer("window", torch.hann_window(self.n_fft))

        self.enc1 = ConvBlock(1, 16)
        self.enc2 = ConvBlock(16, 32)
        self.enc3 = ConvBlock(32, 64)
        self.bottleneck = ConvBlock(64, 96)
        self.pool = nn.AvgPool2d(2)
        self.dec3 = ConvBlock(96 + 64, 64)
        self.dec2 = ConvBlock(64 + 32, 32)
        self.dec1 = ConvBlock(32 + 16, 16)
        self.head = nn.Conv2d(16, 1, kernel_size=1)

    def forward(self, noisy: torch.Tensor) -> torch.Tensor:
        z = torch.stft(
            noisy,
            n_fft=self.n_fft,
            hop_length=self.hop,
            window=self.window,
            return_complex=True,
        )
        x = torch.log1p(z.abs()).unsqueeze(1)
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))
        d3 = self.dec3(
            torch.cat(
                [F.interpolate(b, size=e3.shape[-2:], mode="bilinear", align_corners=False), e3],
                dim=1,
            )
        )
        d2 = self.dec2(
            torch.cat(
                [F.interpolate(d3, size=e2.shape[-2:], mode="bilinear", align_corners=False), e2],
                dim=1,
            )
        )
        d1 = self.dec1(
            torch.cat(
                [F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False), e1],
                dim=1,
            )
        )
        mask = torch.sigmoid(self.head(d1)).squeeze(1)
        return z * mask

    def enhance(self, noisy: torch.Tensor) -> torch.Tensor:
        return torch.istft(
            self(noisy),
            n_fft=self.n_fft,
            hop_length=self.hop,
            window=self.window,
            length=noisy.shape[-1],
        )


def main():
    parser = argparse.ArgumentParser(description="2차 음성 잡음 제거 챌린지 - 2D U-Net v2")
    parser.add_argument("--input_dir", type=Path, default=Path("input"))
    parser.add_argument("--output_dir", type=Path, default=Path("output"))
    parser.add_argument("--model", type=Path, default=Path(__file__).resolve().parent / "model.pt")
    args = parser.parse_args()

    if not args.input_dir.is_dir():
        raise FileNotFoundError(f"입력 폴더가 없습니다: {args.input_dir}")
    wav_files = sorted(p for p in args.input_dir.rglob("*") if p.is_file() and p.suffix.lower() == ".wav")
    if not wav_files:
        raise FileNotFoundError(f"입력 WAV가 없습니다: {args.input_dir}")
    names = [p.name for p in wav_files]
    if len(names) != len(set(names)):
        raise ValueError("입력 폴더 하위에 같은 이름의 WAV가 둘 이상 있습니다.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(args.model, map_location=device, weights_only=True)
    model = UNetMask().to(device)
    model.load_state_dict(state["model_state_dict"], strict=True)
    model.eval()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    with torch.inference_mode():
        for idx, src in enumerate(wav_files, 1):
            wave, sr = sf.read(src, dtype="float32", always_2d=False)
            if sr != 16000 or wave.ndim != 1:
                raise ValueError(f"16kHz 모노 WAV만 지원합니다: {src} / sr={sr}, shape={wave.shape}")
            if len(wave) < 257:
                raise ValueError(f"음성이 너무 짧습니다: {src}")
            x = torch.from_numpy(wave).unsqueeze(0).to(device)
            enhanced = model.enhance(x).squeeze(0).cpu().numpy()
            if len(enhanced) != len(wave) or not np.isfinite(enhanced).all():
                raise RuntimeError(f"출력 길이 또는 수치 오류: {src}")
            dst = args.output_dir / src.name
            # 부동소수점 WAV로 저장하여 불필요한 양자화 오차를 방지
            sf.write(dst, enhanced, 16000, subtype="FLOAT")
            print(f"[{idx}/{len(wav_files)}] {src.name} -> {dst.name}")

    print(f"완료: {len(wav_files)}개, 모델 Epoch {state.get('epoch', 'unknown')}, 장치 {device}")


if __name__ == "__main__":
    main()
