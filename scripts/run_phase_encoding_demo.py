#!/usr/bin/env python3
"""Cartesian phase encoding: one ky line at a time, then the phase-encode FOV.

pypulseq builds the sequence. MRzero-Core ``isochromat_sim`` returns the ADC
samples. Positions are a NumPy 2D FFT of those samples. ADC means sampled
signal points, not an apparent diffusion coefficient.

  python scripts/run_phase_encoding_demo.py --seed 42

Writes F1–F4 and ``phase_encoding.json`` under
``docs/demo_outputs/phase_encoding/``.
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

from fid_to_image.phase_encoding import DEMO_SEED, run_all_figures  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=DEMO_SEED)
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "docs" / "demo_outputs" / "phase_encoding",
        help="Directory for F1–F4 figures and phase_encoding.json",
    )
    args = parser.parse_args()
    bundle = run_all_figures(seed=args.seed, out_dir=args.out)
    main_acq = bundle["main"]
    meta = main_acq["meta"]
    print(
        f"|Gx|={meta['g_abs_T_per_m']:.12e} T/m  "
        f"FOV_x={meta['fov_x_m'] * 100:.1f} cm  "
        f"FOV_y={meta['fov_y_m'] * 100:.1f} cm  "
        f"Δky={meta['delta_ky_per_m']:.6f} 1/m  "
        f"Gy first={meta['gy_steps'][0]['amplitude_mT_per_m']:.4f} mT/m  "
        f"model abs err {main_acq['max_abs_error']:.3e}"
    )
    for rod in main_acq["objects"]:
        print(
            f"  {rod['name']}: prescribed ({rod['x_cm']:+.1f}, {rod['y_cm']:+.1f}) cm  "
            f"reconstructed ({rod['x_reconstructed_cm']:+.4f}, {rod['y_reconstructed_cm']:+.4f}) cm"
        )
    extra = next(rod for rod in bundle["alias"]["objects"] if rod["name"] == "x+2_y+10")
    print(
        f"alias: y {extra['y_cm']:+.1f} cm → reconstructed {extra['y_reconstructed_cm']:+.4f} cm, "
        f"x {extra['x_reconstructed_cm']:+.4f} cm"
    )
    outside = next(rod for rod in bundle["fov_narrow"]["objects"] if rod["name"] == "x+3_y+6")
    print(
        f"FOV_y 8 cm: y {outside['y_cm']:+.1f} cm → reconstructed {outside['y_reconstructed_cm']:+.4f} cm, "
        f"x {outside['x_reconstructed_cm']:+.4f} cm"
    )
    for name in bundle["figure_names"]:
        print(f"wrote {args.out / name}")
    print(f"wrote {args.out / 'phase_encoding.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
