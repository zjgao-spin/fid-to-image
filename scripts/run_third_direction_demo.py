#!/usr/bin/env python3
"""Slice thickness, slice gap, and aliasing along z.

Multislice 2D plays the slice-selection sinc at three centers. The bar sits
in the gap. A non-selective 3D volume uses a Fourier pixel of the same
10 mm, which is not the slice thickness. A disk outside FOV_z wraps.

  python scripts/run_third_direction_demo.py --seed 42

Writes F1–F4 and ``third_direction.json`` under ``docs/demo_outputs/third_direction/``.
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

from fid_to_image.third_direction import DEMO_SEED, run_all_figures  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=DEMO_SEED)
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "docs" / "demo_outputs" / "third_direction",
        help="Directory for F1–F4 figures and third_direction.json",
    )
    args = parser.parse_args()
    bundle = run_all_figures(seed=args.seed, out_dir=args.out)
    profile = bundle["metrics"]["profile"]
    multi = bundle["multislice"]
    volume = bundle["volume"]
    print(
        f"FWHM={profile['fwhm_m'] * 1e3:.3f} mm  "
        f"sidelobe={profile['sidelobe_peak_relative']:.4f} at "
        f"{profile['sidelobe_peak_z_m'] * 1e3:.2f} mm  "
        f"gap integral={profile['adjacent_gap_integral_fraction']:.4f}  "
        f"shift err={profile['shift_max_abs']:.3e}"
    )
    print(
        f"multislice rel err {multi['max_rel_error']:.3e}  "
        f"volume rel err {volume['max_rel_error']:.3e}  "
        f"spins {bundle['n_isochromats']}"
    )
    for kind in ("multislice", "volume"):
        print(kind)
        for row in bundle["metrics"][kind]:
            print(
                f"  {row['name']}: peak z={row['peak_z_m'] * 1e3:+.1f} mm  "
                f"fraction={row['peak_fraction']:.4f}  "
                f"efficiency={row['efficiency']:.4f}  "
                f"COM ({row['x_reconstructed_m'] * 100:+.3f}, "
                f"{row['y_reconstructed_m'] * 100:+.3f}) cm"
            )
    for name in bundle["figure_names"]:
        print(f"wrote {args.out / name}")
    print(f"wrote {args.out / 'third_direction.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
