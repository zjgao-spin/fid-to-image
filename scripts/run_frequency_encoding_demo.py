#!/usr/bin/env python3
"""Frequency-encoded 1D projection of water rods.

pypulseq builds the sequence. MRzero-Core ``isochromat_sim`` returns the ADC
samples. Projections are NumPy FFTs of those samples. ADC means sampled
signal points, not an apparent diffusion coefficient.

  python scripts/run_frequency_encoding_demo.py --seed 42

Writes F1–F5 and ``frequency_encoding.json`` under
``docs/demo_outputs/frequency_encoding/``.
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

from fid_to_image.frequency_encoding import DEMO_SEED, run_all_figures  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=DEMO_SEED)
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "docs" / "demo_outputs" / "frequency_encoding",
        help="Directory for F1–F5 figures and frequency_encoding.json",
    )
    args = parser.parse_args()
    bundle = run_all_figures(seed=args.seed, out_dir=args.out)
    main_acq = bundle["main"]
    meta = main_acq["meta"]
    print(
        f"|G|={meta['g_abs_T_per_m']:.12e} T/m  "
        f"FOV={meta['fov_m'] * 100:.1f} cm  "
        f"model abs err {main_acq['max_abs_error']:.3e}"
    )
    for rod in main_acq["rods"]:
        print(
            f"  {rod['name']}: prescribed {rod['x_cm']:+.1f} cm  "
            f"reconstructed {rod['x_reconstructed_cm']:+.4f} cm"
        )
    extra = next(rod for rod in bundle["alias"]["rods"] if rod["name"] == "x_+10cm")
    print(
        f"alias: {extra['x_cm']:+.1f} cm → reconstructed {extra['x_reconstructed_cm']:+.4f} cm"
    )
    outside = next(rod for rod in bundle["fov_narrow"]["rods"] if rod["name"] == "x_+6cm")
    print(
        f"FOV 8 cm: {outside['x_cm']:+.1f} cm → reconstructed {outside['x_reconstructed_cm']:+.4f} cm"
    )
    for name in bundle["figure_names"]:
        print(f"wrote {args.out / name}")
    print(f"wrote {args.out / 'frequency_encoding.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
