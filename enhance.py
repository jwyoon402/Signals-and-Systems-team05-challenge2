"""Five-model candidate for the 2026 speech enhancement challenge.

No clean/reference WAV is read here. The default mode runs all models on input WAVs.
The --precomputed option is for verifying numerical equivalence against the
already-generated Validation predictions; it is NOT required for submission.

Required project files:
  infer_gre30.py, infer_moss.py, submission_optimized.json, denoise/audio.py,
  third_party/GRE-Net/inference_denoising.py (+ local checkpoint),
  clearvoice/ (+ local MossFormerGAN checkpoint),
  third_party/TF-Locoformer/infer_tf_loco_standalone.py,
  third_party/TF-Locoformer/standalone/tflocoformer_separator.py,
  third_party/TF-Locoformer/egs2/dns_ins20/enh1/exp/
      enh_train_enh_tflocoformer_raw/valid.loss.ave_5best.pth,
  final5_params.json (from Optuna's selected_params.json).

Run from project root, after dependencies are installed:
  python enhance_final5_candidate.py --input-dir input --output-dir output

Safe reproduction check using previously computed raw predictions:
  python enhance_final5_candidate.py --input-dir ../final4_validation_input \
    --output-dir ../final5_reproduce_check \
    --precomputed \
    --week3-pred-dir output \
    --moss-pred-dir ../challenge2-week2-moss/output \
    --tf-pred-dir ../tf_loco_validation_output
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent
SAMPLE_RATE = 16000
SAMPLES = 48000
TF_GAIN = np.float32(1.468)  # Fixed Validation-calibrated global gain, never per-file clean gain


def wav_map(path: Path) -> dict[str, Path]:
    if not path.is_dir():
        raise FileNotFoundError(f"Missing WAV folder: {path}")
    files = sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() == ".wav")
    if not files:
        raise ValueError(f"No WAVs found in: {path}")
    if len({p.name.casefold() for p in files}) != len(files):
        raise ValueError(f"Duplicate case-insensitive WAV names: {path}")
    return {p.name: p for p in files}


def load_wav(path: Path) -> np.ndarray:
    audio, sr = sf.read(path, always_2d=True, dtype="float32")
    if sr != SAMPLE_RATE or audio.shape != (SAMPLES, 1) or not np.isfinite(audio).all():
        raise ValueError(f"Invalid audio format: {path}: sr={sr}, shape={audio.shape}")
    return audio[:, 0]


def equal_names(expected: dict[str, Path], actual: dict[str, Path], label: str) -> None:
    if set(expected) != set(actual):
        raise ValueError(
            f"{label} files differ from input: missing={sorted(set(expected) - set(actual))[:3]}, "
            f"extra={sorted(set(actual) - set(expected))[:3]}"
        )


def check_weight_files() -> tuple[Path, Path, Path]:
    gre = ROOT / "third_party" / "GRE-Net"
    tf_root = ROOT / "third_party" / "TF-Locoformer"
    tf_ckpt = (tf_root / "egs2" / "dns_ins20" / "enh1" / "exp" /
               "enh_train_enh_tflocoformer_raw" / "valid.loss.ave_5best.pth")
    moss_dir = ROOT / "checkpoints" / "MossFormerGAN_SE_16K"
    moss_name_file = moss_dir / "last_best_checkpoint"
    required = (
        ROOT / "infer_gre30.py",
        ROOT / "infer_moss.py",
        ROOT / "submission_optimized.json",
        gre / "inference_denoising.py",
        gre / "checkpoints" / "g_dns_best",
        tf_root / "infer_tf_loco_standalone.py",
        tf_root / "standalone" / "tflocoformer_separator.py",
        tf_ckpt,
        moss_name_file,
    )
    for f in required:
        if not f.is_file():
            raise FileNotFoundError(f"Missing submitted dependency: {f}")
    if tf_ckpt.stat().st_size != 59972116:
        raise ValueError(f"TF-Locoformer model has unexpected size (possibly LFS pointer): {tf_ckpt}")
    moss_name = moss_name_file.read_text(encoding="utf-8").strip()
    if not moss_name or not (moss_dir / moss_name).is_file():
        raise FileNotFoundError(f"Missing local MossFormerGAN model: {moss_dir / moss_name}")
    return gre, tf_root, tf_ckpt


def read_params(path: Path) -> tuple[np.ndarray, float]:
    params = json.loads(path.read_text(encoding="utf-8"))
    w = params.get("weights", {})
    if not isinstance(w, dict) or set(w) != {"week3", "moss", "tf"}:
        raise ValueError("Expected weights for week3, moss and tf in final5_params.json")
    weights = np.array([w[k] for k in ["week3", "moss", "tf"]], dtype=np.float32)
    gain = float(params.get("gain", float("nan")))
    if not np.isfinite(weights).all() or (weights < 0).any() or abs(float(weights.sum()) - 1.0) > 1e-4:
        raise ValueError(f"Invalid ensemble weights: {weights}")
    if not np.isfinite(gain) or gain <= 0:
        raise ValueError(f"Invalid final gain: {gain}")
    return weights, gain


def write_scaled_tf(raw_dir: Path, scaled_dir: Path, expected: dict[str, Path]) -> None:
    raw = wav_map(raw_dir)
    equal_names(expected, raw, "TF-Locoformer")
    scaled_dir.mkdir(parents=True, exist_ok=True)
    for i, name in enumerate(sorted(expected), 1):
        # Exactly match scale_tf_loco.py: float32 gain, clip, PCM16 write.
        audio = load_wav(raw[name])
        audio = audio * TF_GAIN
        sf.write(scaled_dir / name, np.clip(audio, -1.0, 1.0), SAMPLE_RATE,
                 format="WAV", subtype="PCM_16")
        if i % 50 == 0 or i == len(expected):
            print(f"TF fixed-gain scaled {i}/{len(expected)}", flush=True)


def merge_predictions(inp: Path, out: Path, week3_dir: Path, moss_dir: Path,
                      tf_raw_dir: Path, params_path: Path) -> None:
    inputs = wav_map(inp)
    weights, gain = read_params(params_path)
    source_dirs = {"week3": week3_dir, "moss": moss_dir}
    with TemporaryDirectory(prefix="tf_scaled_") as t:
        scaled_tf = Path(t) / "scaled_tf"
        write_scaled_tf(tf_raw_dir, scaled_tf, inputs)
        source_dirs["tf"] = scaled_tf
        names = sorted(inputs)
        sources = {}
        for key, folder in source_dirs.items():
            sources[key] = wav_map(folder)
            equal_names(inputs, sources[key], key)
        for name in names:
            load_wav(inputs[name])  # input format only; never use clean reference

        # Mirrors export_optuna_blend.py's array order and float32 einsum.
        preds = np.stack([
            np.stack([load_wav(sources[label][name]) for name in names], axis=0)
            for label in ("week3", "moss", "tf")
        ], axis=0)
        restored = np.einsum("m,mnt->nt", weights, preds, optimize=True) * np.float32(gain)
        restored = np.floor(np.clip(restored, -1.0, 32767.0 / 32768.0) * 32768.0) / 32768.0
        if restored.shape != (len(names), SAMPLES) or not np.isfinite(restored).all():
            raise RuntimeError("Invalid blended waveforms")
        out.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".staged_final5_", dir=out) as st:
            staging = Path(st)
            for i, (name, audio) in enumerate(zip(names, restored), 1):
                sf.write(staging / name, audio.astype(np.float32), SAMPLE_RATE,
                         format="WAV", subtype="PCM_16")
                info = sf.info(staging / name)
                if (info.samplerate, info.channels, info.frames, info.subtype) != (SAMPLE_RATE, 1, SAMPLES, "PCM_16"):
                    raise RuntimeError(f"Output format mismatch: {name}")
                if i % 25 == 0 or i == len(names):
                    print(f"Final5 mixed {i}/{len(names)} WAVs", flush=True)
            for name in names:
                (staging / name).replace(out / name)
    print(f"SUCCESS: {len(inputs)} WAV files written to {out} | 16kHz mono 48000 samples PCM16", flush=True)


def main():
    p = argparse.ArgumentParser(description="Five-model speech enhancement candidate")
    p.add_argument("--input-dir", type=Path, default=ROOT / "input")
    p.add_argument("--output-dir", type=Path, default=ROOT / "output")
    p.add_argument("--params", type=Path, default=ROOT / "final5_params.json")
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--precomputed", action="store_true", help="Use existing noisy-input predictions for numerical reproduction check")
    p.add_argument("--week3-pred-dir", type=Path)
    p.add_argument("--moss-pred-dir", type=Path)
    p.add_argument("--tf-pred-dir", type=Path, help="RAW TF-Locoformer predictions, before 1.468 gain")
    a = p.parse_args()
    inp, out = a.input_dir.resolve(), a.output_dir.resolve()
    if inp == out or inp.is_relative_to(out) or out.is_relative_to(inp):
        p.error("Input and output folders must be separate and nonnested")
    if out.exists() and any(p.suffix.lower() == ".wav" for p in out.iterdir() if p.is_file()):
        p.error(f"Output folder contains WAV files (preserve old results): {out}")
    inputs = wav_map(inp)
    if a.precomputed:
        if not all((a.week3_pred_dir, a.moss_pred_dir, a.tf_pred_dir)):
            p.error("--precomputed requires all three prediction directories")
        merge_predictions(inp, out, a.week3_pred_dir.resolve(), a.moss_pred_dir.resolve(),
                          a.tf_pred_dir.resolve(), a.params.resolve())
        return
    if any((a.week3_pred_dir, a.moss_pred_dir, a.tf_pred_dir)):
        p.error("Prediction folders require --precomputed")
    gre_root, tf_root, tf_ckpt = check_weight_files()
    read_params(a.params.resolve())  # verify before expensive inference
    print(f"Running all five models on {len(inputs)} noisy WAV files", flush=True)
    with TemporaryDirectory(prefix="final5_inference_") as temp:
        t = Path(temp)
        week3, moss, tfraw = t / "week3", t / "moss", t / "tf_raw"
        subprocess.run([
            sys.executable, str(ROOT / "infer_gre30.py"),
            "--input-dir", str(inp), "--output-dir", str(week3),
            "--base-config", str(ROOT / "submission_optimized.json"),
            "--gre-root", str(gre_root), "--device", a.device,
            "--expected-count", str(len(inputs)),
        ], check=True, cwd=ROOT)
        subprocess.run([
            sys.executable, str(ROOT / "infer_moss.py"),
            "--input-dir", str(inp), "--output-dir", str(moss),
        ], check=True, cwd=ROOT)
        subprocess.run([
            sys.executable, str(tf_root / "infer_tf_loco_standalone.py"),
            "--input-dir", str(inp), "--output-dir", str(tfraw),
            "--checkpoint", str(tf_ckpt), "--device", a.device,
        ], check=True, cwd=tf_root)
        merge_predictions(inp, out, week3, moss, tfraw, a.params.resolve())


if __name__ == "__main__":
    main()
