#!/usr/bin/env python3
"""Chemical-shift displacement along a frequency-encoding readout.

pypulseq builds the sequence. MRzero-Core ``isochromat_sim`` returns the ADC
samples. Projections are NumPy FFTs of those samples. ADC means sampled
signal points, not an apparent diffusion coefficient.

  python scripts/run_chemical_shift_displacement_demo.py --seed 42

Writes F1–F3 and ``chemical_shift_displacement.json`` under
``docs/demo_outputs/chemical_shift_displacement/``.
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

from fid_to_image.chemical_shift_displacement import DEMO_SEED, run_all_figures  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=DEMO_SEED)
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "docs" / "demo_outputs" / "chemical_shift_displacement",
        help="Directory for F1–F3 figures and chemical_shift_displacement.json",
    )
    args = parser.parse_args()
    bundle = run_all_figures(seed=args.seed, out_dir=args.out)
    main_acq = bundle["main"]
    meta = main_acq["meta"]
    print(
        f"|G|={meta['g_abs_T_per_m']:.12e} T/m  "
        f"pixel BW={meta['pixel_bandwidth_hz']:.6f} Hz  "
        f"model abs err {main_acq['max_abs_error']:.3e}"
    )
    for rod in main_acq["rods"]:
        print(
            f"  {rod['name']}: prescribed {rod['x_cm']:+.1f} cm  "
            f"predicted {rod['predicted_x_cm']:+.4f} cm  "
            f"reconstructed {rod['observed_x_cm']:+.4f} cm  "
            f"shift err {rod['shift_error_m']:+.3e} m"
        )
    fine = bundle["fine"]
    lipid_c = next(rod for rod in main_acq["rods"] if rod["name"] == "lipid_0cm")
    lipid_f = next(rod for rod in fine["rods"] if rod["name"] == "lipid_0cm")
    print(
        f"pixels: N={meta['n_adc']} → {lipid_c['observed_shift_px']:+.4f},  "
        f"N={fine['meta']['n_adc']} → {lipid_f['observed_shift_px']:+.4f}"
    )
    for name in bundle["figure_names"]:
        print(f"wrote {args.out / name}")
    print(f"wrote {args.out / 'chemical_shift_displacement.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
