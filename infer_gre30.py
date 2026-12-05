"""Reproducible GRE-Net DNS 30% ensemble, with strict submission WAV checks.

Usage 1 (blend already-created 164 validation predictions, no models rerun):
    python infer_gre30.py --input-dir input --output-dir output_gre30 \
        --base-pred-dir output_optimized --gre-pred-dir ../GRE-Net/validation_output_dns \
        --expected-count 164

Usage 2 (new unseen noisy WAV files; run both models with one CUDA-enabled Python environment):
    python infer_gre30.py --input-dir input_new --output-dir output_new_gre30 \
        --base-config submission_optimized.json --gre-root third_party/GRE-Net --device cuda

Original MP-SENet+ZipEnhancer 60:40 is preserved; GRE-Net DNS is added at 30%.
Only noisy input WAV is ever read; clean/reference audio is never used for inference.
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from denoise.audio import CHALLENGE_SAMPLES, SAMPLE_RATE, read_wav, wav_files, write_wav

ALPHA = 0.30
EXPECTED_ZIP_MIX = 0.40


def checked_wavs(folder: Path, label: str):
    if not folder.is_dir():
        raise FileNotFoundError(f"{label} folder not found: {folder}")
    files = wav_files(folder)
    if not files:
        raise ValueError(f"No WAVs found in {label} folder: {folder}")
    names = [p.name for p in files]
    if len({n.casefold() for n in names}) != len(names):
        raise ValueError(f"Duplicate WAV basenames in {label} folder")
    return {p.name: p for p in files}


def blend(input_dir: Path, base_dir: Path, gre_dir: Path,
          output_dir: Path, expected_count: int | None):
    originals = checked_wavs(input_dir, "input")
    base = checked_wavs(base_dir, "base")
    gre = checked_wavs(gre_dir, "GRE-Net")
    expected = set(originals)
    if expected_count is not None and len(expected) != expected_count:
        raise ValueError(f"Expected {expected_count} input WAVs, found {len(expected)}")
    for name, existing in (("base", base), ("GRE-Net", gre)):
        missing = sorted(expected - set(existing))
        extra = sorted(set(existing) - expected)
        if missing or extra:
            raise ValueError(f"{name} WAV names differ from input: missing={missing[:3]}, extra={extra[:3]}")

    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Output folder must be empty (will not overwrite files): {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Write all WAVs to a staging directory; don't publish partial output on error.
    with TemporaryDirectory(prefix=".gre30_stage_", dir=output_dir) as stage:
        stage_dir = Path(stage)
        for n, filename in enumerate(sorted(originals), 1):
            x, sr_in = read_wav(originals[filename], challenge_format=True)
            y, sr_base = read_wav(base[filename], challenge_format=True)
            z, sr_gre = read_wav(gre[filename], challenge_format=True)
            if (sr_in, sr_base, sr_gre) != (SAMPLE_RATE,) * 3:
                raise ValueError(f"Sampling rate mismatch: {filename}")
            if any(w.shape != (CHALLENGE_SAMPLES, 1) for w in (x, y, z)):
                raise ValueError(f"Unexpected audio shape: {filename}")
            restored = (1 - ALPHA) * y + ALPHA * z
            if not np.isfinite(restored).all():
                raise ValueError(f"Non-finite mixed audio: {filename}")
            write_wav(stage_dir / filename, restored, SAMPLE_RATE)
            if n % 50 == 0 or n == len(expected):
                print(f"Mixed {n}/{len(expected)} WAVs", flush=True)
        for filename in sorted(expected):
            (stage_dir / filename).replace(output_dir / filename)

    if set(checked_wavs(output_dir, "final output")) != expected:
        raise RuntimeError("Final output names do not exactly match input")
    print(f"SUCCESS: {len(expected)} WAVs in {output_dir} | 16kHz mono 3s PCM16")
    print("Mix: 70% base (MP-SENet 60% + ZipEnhancer 40%) + 30% GRE-Net DNS")


def assert_compatible(base_config: Path, gre_root: Path):
    config = json.loads(base_config.read_text(encoding="utf-8"))
    ratio = float(config.get("zipenhancer_mix", -1))
    if abs(ratio - EXPECTED_ZIP_MIX) > 1e-6:
        raise ValueError(f"Expected zipenhancer_mix = {EXPECTED_ZIP_MIX}, found {ratio}: {base_config}")
    if not (gre_root / "inference_denoising.py").is_file():
        raise FileNotFoundError("GRE-Net inference_denoising.py missing")
    if not (gre_root / "checkpoints" / "g_dns_best").is_file():
        raise FileNotFoundError("GRE-Net DNS checkpoint missing")


def main():
    p = argparse.ArgumentParser(description="Create exact-named submission WAVs from fixed 70:30 GRE-Net blend")
    p.add_argument("--input-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--base-pred-dir", type=Path, help="Existing 60:40 model prediction WAVs (requires --gre-pred-dir)")
    p.add_argument("--gre-pred-dir", type=Path, help="Existing GRE-Net DNS prediction WAVs (requires --base-pred-dir)")
    p.add_argument("--base-config", type=Path, default=Path("submission_optimized.json"))
    p.add_argument("--gre-root", type=Path, default=Path("third_party/GRE-Net"))
    p.add_argument("--device", choices=("cuda", "cpu", "auto"), default="cuda")
    p.add_argument("--expected-count", type=int, help="Require this many input/output WAVs (e.g., 164)")
    a = p.parse_args()
    input_dir, output_dir = a.input_dir.resolve(), a.output_dir.resolve()
    if a.expected_count is not None and a.expected_count < 1:
        p.error("--expected-count must be positive")
    if input_dir == output_dir or input_dir.is_relative_to(output_dir) or output_dir.is_relative_to(input_dir):
        p.error("input and output directories must be separate")
    if bool(a.base_pred_dir) != bool(a.gre_pred_dir):
        p.error("Specify both --base-pred-dir and --gre-pred-dir or neither")
    checked_wavs(input_dir, "input")
    if output_dir.exists() and any(output_dir.iterdir()):
        p.error(f"Output directory is not empty: {output_dir}")

    if a.base_pred_dir:
        blend(input_dir, a.base_pred_dir.resolve(), a.gre_pred_dir.resolve(),
              output_dir, a.expected_count)
        return

    cfg, gre_root = a.base_config.resolve(), a.gre_root.resolve()
    assert_compatible(cfg, gre_root)
    # Use the currently selected Python for both models. A Git submodule stores
    # source and weights, not a .venv folder. Never require an external venv.
    gre_python = Path(sys.executable).resolve()

    # Each model runs in a separate subprocess to release GPU memory between runs.
    with TemporaryDirectory(prefix="gre30_preds_") as temp:
        t = Path(temp)
        base_out, gre_out = t / "base", t / "gre"
        # GRE-Net loops over every directory entry, including .gitkeep. Feed it
        # a WAV-only temporary folder so the repository's input/.gitkeep can stay.
        gre_input = t / "gre_input"
        gre_input.mkdir()
        for wav in checked_wavs(input_dir, "input").values():
            shutil.copy2(wav, gre_input / wav.name)
        subprocess.run([
            sys.executable, str(Path(__file__).resolve().parent / "infer.py"),
            "--input-dir", str(input_dir), "--output-dir", str(base_out),
            "--config", str(cfg), "--device", a.device,
        ], check=True)
        subprocess.run([
            str(gre_python), str(gre_root / "inference_denoising.py"),
            "--checkpoint_file", str(gre_root / "checkpoints" / "g_dns_best"),
            "--input_noisy_wavs_dir", str(gre_input), "--output_dir", str(gre_out),
        ], check=True)
        blend(input_dir, base_out, gre_out, output_dir, a.expected_count)


if __name__ == "__main__":
    main()
