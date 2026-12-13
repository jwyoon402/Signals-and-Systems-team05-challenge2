"""Run the bundled Week 2 MossFormerGAN checkpoint on challenge WAVs.

Used by enhance_final.py; no training, no clean/reference WAV, no downloads.
Intermediate output is 32-bit FLOAT WAV to preserve the Week 2 output format.
"""

import argparse
import os
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description="Offline MossFormerGAN speech enhancement")
    p.add_argument("--input-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args()

    input_dir = args.input_dir.resolve()
    output_dir = args.output_dir.resolve()
    files = sorted(x for x in input_dir.iterdir() if x.is_file() and x.suffix.lower() == ".wav")
    if not files:
        raise ValueError(f"No input WAVs: {input_dir}")
    if len({x.name.casefold() for x in files}) != len(files):
        raise ValueError("Input WAV file names are not unique")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Output directory must be empty: {output_dir}")

    ckpt_dir = ROOT / "checkpoints" / "MossFormerGAN_SE_16K"
    ckpt_list = ckpt_dir / "last_best_checkpoint"
    if not ckpt_list.is_file():
        raise FileNotFoundError(f"Missing MossFormerGAN checkpoint list: {ckpt_list}")
    ckpt_name = ckpt_list.read_text(encoding="utf-8").strip()
    if not ckpt_name or not (ckpt_dir / ckpt_name).is_file():
        raise FileNotFoundError(f"Missing MossFormerGAN checkpoint: {ckpt_dir / ckpt_name}")

    # ClearVoice resolves its checkpoint path relative to the current directory.
    # Require the checked-in checkpoint and disallow runtime network downloads.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.chdir(ROOT)
    from clearvoice import ClearVoice

    print("Loading local MossFormerGAN checkpoint...", flush=True)
    model = ClearVoice(task="speech_enhancement", model_names=["MossFormerGAN_SE_16K"])
    output_dir.mkdir(parents=True, exist_ok=True)
    for i, source in enumerate(files, 1):
        audio, sample_rate = sf.read(source, dtype="float32", always_2d=True)
        if sample_rate != 16000 or audio.shape != (48000, 1):
            raise ValueError(f"Expected 16kHz mono 48000 samples: {source.name}")
        with torch.inference_mode():
            prediction = np.asarray(model(audio[:, 0][np.newaxis, :], False), dtype=np.float32).reshape(-1)
        if prediction.shape != (48000,) or not np.isfinite(prediction).all():
            raise ValueError(f"Invalid MossFormerGAN output: {source.name}")
        sf.write(output_dir / source.name, prediction, sample_rate, format="WAV", subtype="FLOAT")
        if i % 25 == 0 or i == len(files):
            print(f"MossFormerGAN {i}/{len(files)} WAVs", flush=True)
    actual = {x.name for x in output_dir.glob("*.wav")}
    if actual != {x.name for x in files}:
        raise RuntimeError("MossFormerGAN output filenames differ from inputs")


if __name__ == "__main__":
    main()
