"""Standalone TF-Locoformer DNS inference test (MERL pretrained separator).

Copy this script into the root of the cloned merlresearch/tf-locoformer repo.
The checkpoint must be downloaded via Git LFS already.

This reproduces the ESPnet DNS recipe's essential waveform-normalization,
STFT (n_fft=256, hop=128), and iSTFT operations, but is an EXPERIMENTAL
standalone inference implementation, not an official ESPnet reproduction.

Usage:
  python infer_tf_loco_standalone.py --input-dir PATH --output-dir PATH --max-files 1
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from standalone.tflocoformer_separator import TFLocoformerSeparator

ROOT = Path(__file__).resolve().parent
DEFAULT_CKPT = (
    ROOT / "egs2" / "dns_ins20" / "enh1" / "exp" / "enh_train_enh_tflocoformer_raw"
    / "valid.loss.ave_5best.pth"
)
SAMPLE_RATE = 16000
SAMPLE_COUNT = 48000
N_FFT = 256
HOP = 128


def load_checkpoint_model(checkpoint: Path, device: torch.device):
    print("Loading TF-Locoformer DNS checkpoint:", checkpoint, flush=True)
    if not checkpoint.is_file() or checkpoint.stat().st_size < 1_000_000:
        raise FileNotFoundError("DNS checkpoint missing or still an LFS pointer: " + str(checkpoint))
    model = TFLocoformerSeparator(
        num_spk=1,
        n_layers=6,
        emb_dim=128,
        norm_type="rmsgroupnorm",
        num_groups=4,
        tf_order="ft",
        n_heads=4,
        flash_attention=False,
        ffn_type=["swiglu_conv1d", "swiglu_conv1d"],
        ffn_hidden_dim=[384, 384],
        conv1d_kernel=4,
        conv1d_shift=1,
        dropout=0.0,
        eps=1e-5,
    )
    # Official pretrained weights are ESPnet state_dicts with 'separator.' prefix.
    try:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise RuntimeError("Could not load checkpoint safely with weights_only=True") from exc
    if not isinstance(state, dict):
        raise TypeError(f"Expected checkpoint state dictionary, got {type(state)}")
    if "state_dict" in state and isinstance(state["state_dict"], dict):
        state = state["state_dict"]
    elif "model" in state and isinstance(state["model"], dict):
        state = state["model"]
    sep = {}
    for k, v in state.items():
        if k.startswith("module."):
            k = k[len("module."):]
        if k.startswith("separator."):
            sep[k[len("separator."):]] = v
    if not sep:
        raise ValueError("No 'separator.' keys found in pretrained checkpoint; inspect checkpoint format")
    model.load_state_dict(sep, strict=True)
    model.eval().to(device)
    print(f"Loaded {len(sep)} tensors on {device}", flush=True)
    return model


@torch.inference_mode()
def enhance(model, wav: np.ndarray, device: torch.device, window: torch.Tensor) -> np.ndarray:
    if wav.ndim != 1 or wav.shape[0] != SAMPLE_COUNT:
        raise ValueError("Expected 48000 mono samples")
    x = torch.from_numpy(wav.astype(np.float32)).to(device).unsqueeze(0)
    # The ESPnet recipe's model_conf.normalize_variance is enabled.
    scale = x.std(dim=-1, keepdim=True).clamp_min(1e-7)
    xn = x / scale
    z = torch.stft(xn, n_fft=N_FFT, hop_length=HOP, win_length=N_FFT,
                   window=window, center=True, normalized=False, return_complex=True)
    z = z.transpose(1, 2).contiguous()  # [batch, frames, freq]
    separated = model(z)               # [batch, source, frames, freq]
    if separated.ndim != 4 or separated.shape[0] != 1 or separated.shape[1] != 1:
        raise RuntimeError(f"Unexpected TF-Locoformer output: {separated.shape}")
    y = torch.istft(separated[:, 0].transpose(1, 2).contiguous(), n_fft=N_FFT,
                    hop_length=HOP, win_length=N_FFT, window=window, center=True,
                    normalized=False, length=SAMPLE_COUNT) * scale
    out = y.squeeze(0).detach().cpu().numpy()
    if out.shape != (SAMPLE_COUNT,) or not np.isfinite(out).all():
        raise RuntimeError("Invalid output audio shape or values")
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, default=DEFAULT_CKPT)
    p.add_argument("--max-files", type=int, default=None)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    a = p.parse_args()
    if a.max_files is not None and a.max_files <= 0:
        p.error("--max-files must be positive")
    inp, out = a.input_dir.resolve(), a.output_dir.resolve()
    if inp == out:
        p.error("input and output directories must differ")
    files = sorted(inp.glob("*.wav"))
    if not files:
        raise FileNotFoundError(f"No input WAVs: {inp}")
    if a.max_files is not None:
        files = files[:a.max_files]
    out.mkdir(parents=True, exist_ok=True)
    preexisting = [out / f.name for f in files if (out / f.name).exists()]
    if preexisting:
        raise FileExistsError(f"Refusing to overwrite existing outputs: {preexisting[:3]}")
    if a.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable in this Python environment")
    device = torch.device(a.device)
    model = load_checkpoint_model(a.checkpoint.resolve(), device)
    window = torch.hann_window(N_FFT, device=device)
    for idx, f in enumerate(files, start=1):
        x, sr = sf.read(f, dtype="float32", always_2d=True)
        if sr != SAMPLE_RATE or x.shape != (SAMPLE_COUNT, 1):
            raise ValueError(f"Expected 16kHz mono 48000 samples: {f} (got {sr}, {x.shape})")
        y = enhance(model, x[:, 0], device, window)
        sf.write(out / f.name, y, SAMPLE_RATE, subtype="PCM_16")
        if idx % 25 == 0 or idx == len(files):
            print(f"TF-Locoformer {idx}/{len(files)} WAVs", flush=True)
    print(f"SUCCESS: {len(files)} WAVs written to {out}")
    print("NOTE: Experimental standalone decoding; compare PESQ/SNR before adoption.")

if __name__ == "__main__":
    main()
