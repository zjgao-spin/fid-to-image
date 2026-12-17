#!/usr/bin/env python3
"""One list of water spins, shown four ways.

The disk, ellipse, and bar keep the positions used by the 2D and 3D teaching
chain. A spectrum, a 1D projection, a 2D image, and 3D partitions are four
acquisitions of that list. ADC means sampled signal points, not an apparent
diffusion coefficient.

  python scripts/run_same_spins_demo.py --seed 42

Writes the figures and ``same_spins.json`` under ``docs/demo_outputs/same_spins/``.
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

from fid_to_image.same_spins import DEMO_SEED, run_all_figures  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=DEMO_SEED)
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "docs" / "demo_outputs" / "same_spins",
        help="Directory for the figures and same_spins.json",
    )
    args = parser.parse_args()
    print("Simulating one spin list: spectrum, projection, 2D image, 3D partitions.", flush=True)
    bundle = run_all_figures(seed=args.seed, out_dir=args.out)
    spectrum = bundle["spectrum"]
    projection = bundle["projection"]
    plane = bundle["plane"]
    volume = bundle["volume"]
    meta = projection["meta"]
    print(
        f"spins {bundle['n_isochromats']}  PD sum {bundle['pd_sum']:.4f}  "
        f"|Gx|={meta['g_abs_mT_per_m']:.6f} mT/m  "
        f"pixel BW {meta['pixel_bandwidth_hz']:.4f} Hz"
    )
    print(
        f"spectrum peak {spectrum['peak_hz']:.6f} Hz  "
        f"rel err {spectrum['max_rel_error']:.3e}  "
        f"bins >1% {spectrum['n_bins_above_1_percent']}  "
        f"quiet/peak {spectrum['quiet_over_peak']:.3e}"
    )
    print(
        f"projection rel err {projection['max_rel_error']:.3e}  "
        f"plane rel err {plane['max_rel_error']:.3e}  "
        f"volume rel err {volume['max_rel_error']:.3e}"
    )
    for row in bundle["agreement"]:
        print(
            f"{row['name']}: projection x {row['projection_x_com_m'] * 100:.4f} cm  "
            f"2D x {row['image_2d_x_m'] * 100:.4f} cm  "
            f"2D y {row['image_2d_y_m'] * 100:.4f} cm  "
            f"Δ(proj−2D) {row['projection_minus_image_2d_x_m'] * 1e6:.1f} µm"
        )
    for row in volume["regions"]:
        print(
            f"{row['name']}: partition {row['partition_index']}  "
            f"z {row['partition_z_m'] * 100:.1f} cm  "
            f"energy {row['energy_fraction_on_partition']:.6f}"
        )
    for name in bundle["figure_names"]:
        print(f"wrote {args.out / name}")
    print(f"wrote {args.out / 'same_spins.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
