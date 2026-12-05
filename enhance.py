"""Challenge 2: MP-SENet + ZipEnhancer + GRE-Net DNS, in the original CLI format.

Run from the repository root: python enhance.py
Uses input/*.wav, writes output/*.wav with the same names.

Interim development integration: GRE-Net must be a sibling folder with its own
virtual environment. The final GitHub submission still needs its GRE-Net
source/weights and environment instructions integrated and independently tested.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "input"
OUTPUT = ROOT / "output"
GRE_ROOT = ROOT / "third_party" / "GRE-Net"
if not (GRE_ROOT / "inference_denoising.py").is_file():
    GRE_ROOT = ROOT.parent / "GRE-Net"


def main():
    runner = ROOT / "infer_gre30.py"
    config = ROOT / "submission_optimized.json"
    if not runner.is_file() or not config.is_file():
        raise FileNotFoundError("infer_gre30.py or submission_optimized.json is missing")
    if not (GRE_ROOT / "inference_denoising.py").is_file():
        raise FileNotFoundError("GRE-Net source is missing. Expected a sibling GRE-Net folder")
    if not INPUT.is_dir():
        raise FileNotFoundError("input/ folder not found")
    wavs = sorted(p for p in INPUT.iterdir() if p.is_file() and p.suffix.lower() == ".wav")
    if not wavs:
        raise RuntimeError("No .wav files under input/. Add noisy WAV files first")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    old = list(OUTPUT.glob("*.wav"))
    if old:
        raise RuntimeError(
            f"output/ already contains {len(old)} WAV file(s). "
            "Move or clear them first to prevent old results from mixing with new ones."
        )

    print(f"Input WAV files: {len(wavs)}")
    print("Ensemble: MP-SENet 42% + ZipEnhancer 28% + GRE-Net DNS 30%")
    with TemporaryDirectory(prefix="gre30_final_") as temp:
        staged = Path(temp) / "enhanced"
        subprocess.run([
            sys.executable, str(runner),
            "--input-dir", str(INPUT),
            "--output-dir", str(staged),
            "--base-config", str(config),
            "--gre-root", str(GRE_ROOT),
            "--device", "cuda",
            "--expected-count", str(len(wavs)),
        ], check=True, cwd=ROOT)
        staged_files = sorted(staged.glob("*.wav"))
        if {p.name for p in staged_files} != {p.name for p in wavs}:
            raise RuntimeError("Input and output WAV filenames differ; not publishing results")
        for f in staged_files:
            shutil.copy2(f, OUTPUT / f.name)
    print(f"SUCCESS: {len(wavs)} WAV files written to {OUTPUT}")


if __name__ == "__main__":
    main()
