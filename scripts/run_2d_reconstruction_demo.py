#!/usr/bin/env python3
"""2D reconstruction: the Cartesian k-space plane becomes an image.

The acquisition is the phase-encoding loop. A NumPy 2D FFT, with no
apodization, is the image. A second matrix at the same field of view
changes the pixel size. Zero-filling only interpolates the display grid.

  python scripts/run_2d_reconstruction_demo.py --seed 42

Writes F1–F3 and ``reconstruction_2d.json`` under
``docs/demo_outputs/reconstruction_2d/``.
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

from fid_to_image.reconstruction_2d import DEMO_SEED, MATRIX_FINE, MATRIX_MAIN, run_all_figures  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=DEMO_SEED)
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "docs" / "demo_outputs" / "reconstruction_2d",
        help="Directory for F1–F3 figures and reconstruction_2d.json",
    )
    args = parser.parse_args()
    bundle = run_all_figures(seed=args.seed, out_dir=args.out)
    for n, result in bundle["phantom"].items():
        meta = result["meta"]
        print(
            f"phantom {n}×{n}: Δ={meta['delta_x_m'] * 1e3:.1f} mm  "
            f"|k|={meta['ky_first_per_m']:.3f} 1/m  "
            f"|Gx|={meta['g_abs_mT_per_m']:.4f} mT/m  "
            f"pixel BW={meta['pixel_bandwidth_hz']:.4f} Hz  "
            f"rel err {result['max_rel_error']:.3e}  "
            f"spins {result['n_isochromats']}"
        )
    for record in bundle["point_records"]:
        print(
            f"point {record['n']}: null {record['y']['null_pos_m'] * 1e3:.4f} mm  "
            f"FWHM y {record['y']['fwhm_m'] * 1e3:.4f} mm  "
            f"FWHM x {record['x']['fwhm_m'] * 1e3:.4f} mm  "
            f"predicted {record['predicted_fwhm_m'] * 1e3:.4f} mm  "
            f"Dirichlet err {record['dirichlet_max_abs_error_y']:.3e}  "
            f"null level y {record['y']['null_pos_level']:.3e}  "
            f"null level x {record['x']['null_pos_level']:.3e}"
        )
    main_point = next(record for record in bundle["point_records"] if record["n"] == MATRIX_MAIN)
    fine_point = next(record for record in bundle["point_records"] if record["n"] == MATRIX_FINE)
    print(
        f"zero-fill ×{main_point['display_factor']}: "
        f"display pixel {main_point['display_pixel_m'] * 1e3:.4f} mm  "
        f"null {main_point['display_null_pos_m'] * 1e3:.4f} mm  "
        f"level at 2.5 mm {main_point['display_level_at_half_pixel']:.4f}  "
        f"complex err {main_point['display_interpolation']['complex_max_rel_error']:.3e}  "
        f"phantom complex err {bundle['phantom_interpolation']['complex_max_rel_error']:.3e}"
    )
    print(
        f"64 FWHM / 32 FWHM = {fine_point['y']['fwhm_m'] / main_point['y']['fwhm_m']:.6f}"
    )
    for name in bundle["figure_names"]:
        print(f"wrote {args.out / name}")
    print(f"wrote {args.out / 'reconstruction_2d.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
