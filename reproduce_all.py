"""Regenerate the numerical results and exhibits of the v8 FDR manuscript."""

import argparse
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
ENGINE = ROOT / "engine"
INPUTS = ENGINE / "archive_inputs"
DATA_HASHES = {
    "PredictorLSretWide.csv": "79aa0896d79924e1efa83f9afe51a3b4ce94137adfd2c5c3fd2d5d350532ee18",
    "SignalDoc.csv": "f6c055120bad7afe97c16e23e0f49bce0982269026605a955e8064bd661cf415",
}


def run_script(path, *args):
    subprocess.run([sys.executable, str(path), *args], cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 1),
                        help="Parallel bootstrap workers (default: up to 6)")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")

    for name, expected in DATA_HASHES.items():
        actual = sha256((INPUTS / name).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"Input differs from the manuscript data: {name}")
    # Use one numerical-library thread per process, including on Windows.
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "figures").mkdir(exist_ok=True)
    sys.path.insert(0, str(INPUTS))
    import fdr_model
    import fdr_selected

    print("Refitting the fixed-count, flexible, and free-scale models.", flush=True)
    fdr_model.main(boot=399, sim=200, workers=args.workers)
    print("Refitting the geometric-budget models and running both bootstraps.", flush=True)
    fdr_selected.main(bootstrap=399, workers=args.workers)
    print("Computing the directional FDRs and investor examples.", flush=True)
    run_script(ENGINE / "recalculate_one_sided.py", "--full", "--workers", str(args.workers))
    run_script(ENGINE / "investor_examples.py")
    print("Rebuilding Tables 1–7 and Figures 1–8.", flush=True)
    run_script(ENGINE / "build_all_exhibits.py")
    run_script(ROOT / "report_results.py")
    print("Rebuilt results/ and figures/ from the bundled input data.", flush=True)


if __name__ == "__main__":
    main()
