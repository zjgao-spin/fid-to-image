#!/usr/bin/env python3
"""Bloch equation: RF flip, T1 recovery, T2 decay, and the FID.

pypulseq builds a hard-pulse pulse-acquire sequence. MRzero-Core
``isochromat_sim`` returns the ADC samples. Those samples are the
transverse magnetization. ADC means sampled signal points, not an
apparent diffusion coefficient.

  python scripts/run_bloch_equation_demo.py --seed 42

Writes the figures and ``bloch_equation.json`` under
``docs/demo_outputs/bloch_equation/``.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import argparse

import matplotlib

matplotlib.use("Agg")

from fid_to_image.bloch_equation import DEMO_SEED, run_all_figures  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=DEMO_SEED)
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "docs" / "demo_outputs" / "bloch_equation",
        help="Directory for the figures and bloch_equation.json",
    )
    args = parser.parse_args()
    print("Simulating RF flip, T1 recovery, T2 decay, and the FID.", flush=True)
    bundle = run_all_figures(seed=args.seed, out_dir=args.out)
    rf_90 = bundle["rf_90"]
    rf_30 = bundle["rf_30"]
    fid_90 = bundle["fid_90"]
    fid_30 = bundle["fid_30"]
    rec_90 = bundle["recovery_90"]
    rec_30 = bundle["recovery_30"]
    print(
        f"90° after RF: Mz {rf_90['mz_after']:.6f}  |Mxy| {rf_90['mxy_after']:.6f}  "
        f"path err {rf_90['max_abs_path_error']:.3e}"
    )
    print(
        f"30° after RF: Mz {rf_30['mz_after']:.6f}  |Mxy| {rf_30['mxy_after']:.6f}  "
        f"path err {rf_30['max_abs_path_error']:.3e}"
    )
    print(
        f"90° FID first {fid_90['first_sample_real']:.6f}  "
        f"peak {fid_90['peak_hz']:.6f} Hz  "
        f"model err {fid_90['max_abs_model_error']:.3e}  "
        f"|Mxy|(T2)/first {fid_90['mxy_at_t2_over_first']:.6f}"
    )
    print(
        f"30° FID first {fid_30['first_sample_real']:.6f}  "
        f"model err {fid_30['max_abs_model_error']:.3e}"
    )
    print(
        f"90° Mz(T1) {rec_90['mz_at_t1']:.6f}  model {rec_90['mz_model_at_t1']:.6f}  "
        f"Mz err {rec_90['max_abs_mz_model_error']:.3e}"
    )
    print(
        f"30° Mz(T1) {rec_30['mz_at_t1']:.6f}  model {rec_30['mz_model_at_t1']:.6f}  "
        f"Mz err {rec_30['max_abs_mz_model_error']:.3e}"
    )
    for name in bundle["figure_names"]:
        print(f"wrote {args.out / name}")
    print(f"wrote {args.out / 'bloch_equation.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
