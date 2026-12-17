#!/usr/bin/env python3
"""3D encoding: a second phase-encode direction fills a k-space volume.

The disk, ellipse, and bar of the phase-encoding phantom each sit at one z.
A ky loop with no Gz blip is the kz = 0 plane. Stepping kz stacks those
planes, and a 3D FFT puts each shape on its own partition.

  python scripts/run_3d_encoding_demo.py --seed 42

Writes F1–F4 and ``encoding_3d.json`` under ``docs/demo_outputs/encoding_3d/``.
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

from fid_to_image.encoding_3d import DEMO_SEED, run_all_figures  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=DEMO_SEED)
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "docs" / "demo_outputs" / "encoding_3d",
        help="Directory for F1–F4 figures and encoding_3d.json",
    )
    args = parser.parse_args()
    bundle = run_all_figures(seed=args.seed, out_dir=args.out)
    volume = bundle["volume"]
    plane = bundle["plane"]
    meta = volume["meta"]
    print(
        f"|Gx|={meta['g_abs_mT_per_m']:.6f} mT/m  "
        f"Gy={meta['gy_steps'][0]['amplitude_mT_per_m']:.6f} mT/m  "
        f"Gz={meta['gz_steps'][0]['amplitude_mT_per_m']:.6f} mT/m  "
        f"Δky={meta['delta_ky_per_m']:.4f} 1/m  "
        f"Δkz={meta['delta_kz_per_m']:.4f} 1/m  "
        f"Δz={meta['delta_z_m'] * 1e2:.1f} cm  "
        f"excitations={meta['n_excitations']}"
    )
    print(
        f"blip {meta['blip_duration_s'] * 1e6:.0f} µs  "
        f"Gy natural {meta['gy_duration_natural_s'] * 1e6:.0f} µs  "
        f"Gz natural {meta['gz_duration_natural_s'] * 1e6:.0f} µs  "
        f"Gz rise/flat/fall "
        f"{meta['gz_steps'][0]['rise_s'] * 1e6:.0f}/"
        f"{meta['gz_steps'][0]['flat_s'] * 1e6:.0f}/"
        f"{meta['gz_steps'][0]['fall_s'] * 1e6:.0f} µs"
    )
    print(
        f"volume rel err {volume['max_rel_error']:.3e}  "
        f"plane rel err {plane['max_rel_error']:.3e}  "
        f"spins {volume['n_isochromats']}  "
        f"ky area err {volume['ky_area_max_abs_error']:.3e}  "
        f"kz area err {volume['kz_area_max_abs_error']:.3e}"
    )
    scale = volume["dft_scale"]
    span = volume["within_volume"]
    agree = bundle["agreement"]
    print(
        f"peak |3D FFT| / |2D FFT| = {scale['peak_ratio']:.6f}  "
        f"(Nz = {scale['n_partition']})  "
        f"plane |FFT| span {span['max_rel_magnitude_difference']:.3e}  "
        f"kz=0 vs one volume plane {agree['max_rel_difference']:.3e}"
    )
    for record in volume["regions"]:
        print(
            f"  {record['name']}: z={record['z_cm']:+.0f} cm  "
            f"partition {record['partition_index']} at {record['partition_z_m'] * 100:+.1f} cm  "
            f"COM ({record['x_reconstructed_m'] * 100:+.4f}, {record['y_reconstructed_m'] * 100:+.4f}) cm  "
            f"energy {record['energy_fraction_on_partition']:.6f}  "
            f"crosstalk {record['other_window_mean_over_own']:.3e}"
        )
    for record in plane["regions"]:
        print(
            f"  plane {record['name']}: "
            f"COM ({record['x_reconstructed_m'] * 100:+.4f}, {record['y_reconstructed_m'] * 100:+.4f}) cm"
        )
    for probe in bundle["probes"]:
        print(
            f"phase {probe['name']}: z={probe['z_m'] * 100:+.0f} cm  "
            f"max |Δφ|={probe['max_abs_phase_error_rad']:.3e} rad  "
            f"ky span={probe['ky_phase_span_rad']:.3e}  "
            f"slope={probe['slope_rad_m']:.6f}  "
            f"expected={probe['expected_slope_rad_m']:.6f}"
        )
    for name in bundle["figure_names"]:
        print(f"wrote {args.out / name}")
    print(f"wrote {args.out / 'encoding_3d.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
