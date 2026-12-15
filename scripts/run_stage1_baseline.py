"""
Reproduces the baseline on one image and logs GPU-hours / peak VRAM.
Usage:
    python run_stage1_baseline.py --image path/to/img.jpg --out outputs/baseline/ --method lhm
"""
import argparse
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.baseline_wrapper import run_baseline, fit_smplx_if_missing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--method", default="lhm", choices=["lhm", "econ", "sith"])
    args = ap.parse_args()

    result = run_baseline(args.image, args.out, method=args.method)
    print("Baseline outputs:", result)

    if result["smplx_params_path"] is None:
        print("NOTE: baseline wrote no SMPL-X params (LHM never does). Fit the body with "
              "SMPLer-X (see fit_smplx_if_missing) before running Track C.")


if __name__ == "__main__":
    main()
