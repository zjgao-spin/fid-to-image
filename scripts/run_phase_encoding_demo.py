#!/usr/bin/env python3
"""Cartesian phase encoding: one ky line at a time, then the phase-encode FOV.

pypulseq builds the sequence. MRzero-Core ``isochromat_sim`` returns the ADC
samples of a small water phantom (disk, ellipse, bar). Positions are a NumPy
2D FFT of those samples. ADC means sampled signal points, not an apparent
diffusion coefficient.

  python scripts/run_phase_encoding_demo.py --seed 42

Writes F1–F5 and ``phase_encoding.json`` under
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
        help="Directory for F1–F5 figures and phase_encoding.json",
    )
    args = parser.parse_args()
    bundle = run_all_figures(seed=args.seed, out_dir=args.out)
    main_acq = bundle["main"]
    meta = main_acq["meta"]
    narrow = bundle["fov_narrow"]
    print(
        f"|Gx|={meta['g_abs_T_per_m']:.12e} T/m  "
        f"FOV_x={meta['fov_x_m'] * 100:.1f} cm  "
        f"FOV_y={meta['fov_y_m'] * 100:.1f} cm  "
        f"Δky={meta['delta_ky_per_m']:.6f} 1/m  "
        f"Δy={meta['delta_y_m'] * 1e3:.1f} mm  "
        f"Gy first={meta['gy_steps'][0]['amplitude_mT_per_m']:.4f} mT/m  "
        f"ky area err {main_acq['ky_area_max_abs_error']:.3e} 1/m  "
        f"model rel err {main_acq['max_rel_error']:.3e}  "
        f"n={main_acq['n_isochromats']}"
    )
    for region in main_acq["regions"]:
        print(
            f"  {region['name']}: prescribed ({region['x_cm']:+.1f}, {region['y_cm']:+.1f}) cm  "
            f"COM ({region['x_reconstructed_cm']:+.4f}, {region['y_reconstructed_cm']:+.4f}) cm  "
            f"PD {region['PD']:.2f}  spins {region['n_isochromats']}"
        )
    extra = next(region for region in bundle["alias"]["regions"] if region["name"] == "alias_disk")
    print(
        f"alias: y {extra['y_cm']:+.1f} cm → COM {extra['y_reconstructed_cm']:+.4f} cm, "
        f"x {extra['x_reconstructed_cm']:+.4f} cm  spins {extra['n_isochromats']}"
    )
    bar = next(region for region in narrow["regions"] if region["name"] == "bar")
    print(
        f"FOV_y 8 cm: Δky={narrow['meta']['delta_ky_per_m']:.6f} 1/m  "
        f"Δy={narrow['meta']['delta_y_m'] * 1e3:.1f} mm  "
        f"bar y {bar['y_cm']:+.1f} cm → COM {bar['y_reconstructed_cm']:+.4f} cm, "
        f"x {bar['x_reconstructed_cm']:+.4f} cm"
    )
    for probe in bundle["probes"]:
        phase = probe["phase"]
        print(
            f"phase {phase['name']}: y={phase['y_m'] * 100:+.1f} cm  "
            f"max |Δφ|={phase['max_abs_phase_error_rad']:.3e} rad  "
            f"slope={phase['slope_rad_m']:.6f} rad·m  "
            f"expected={phase['expected_slope_rad_m']:.6f}"
        )
    for name in bundle["figure_names"]:
        print(f"wrote {args.out / name}")
    print(f"wrote {args.out / 'phase_encoding.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
