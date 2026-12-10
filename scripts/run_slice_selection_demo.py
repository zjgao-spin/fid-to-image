#!/usr/bin/env python3
"""Slice-selective sinc and the simulated slice profile along z.

pypulseq builds the sequence. MRzero-Core ``isochromat_sim`` returns the ADC
samples. One coil reads each water isochromat, so the first sample is the
slice profile. ADC means sampled signal points, not an apparent diffusion
coefficient.

  python scripts/run_slice_selection_demo.py --seed 42

Writes F1–F3 and ``slice_selection.json`` under
``docs/demo_outputs/slice_selection/``.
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

from fid_to_image.slice_selection import DEMO_SEED, run_all_figures  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=DEMO_SEED)
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "docs" / "demo_outputs" / "slice_selection",
        help="Directory for F1–F3 figures and slice_selection.json",
    )
    args = parser.parse_args()
    bundle = run_all_figures(seed=args.seed, out_dir=args.out)
    main_acq = bundle["main"]
    thin = bundle["thin"]
    meta = main_acq["meta"]
    summary = main_acq["summary"]
    print(
        f"BW_rf={meta['bandwidth_hz']:.4f} Hz  "
        f"|Gz|={meta['g_abs_T_per_m']:.12e} T/m  "
        f"Δz={meta['predicted_thickness_m'] * 1e3:.4f} mm  "
        f"FWHM={summary['fwhm_m'] * 1e3:.4f} mm"
    )
    print(
        f"sidelobe {summary['sidelobe_peak_relative']:.4f} "
        f"at {summary['sidelobe_peak_z_m'] * 1e3:.3f} mm  "
        f"10–90% edge {summary['transition_10_90_m'] * 1e3:.3f} mm  "
        f"center {summary['center_magnitude']:.6f}  "
        f"T2 scale {summary['t2_scale']:.6f}"
    )
    thin_meta = thin["meta"]
    thin_summary = thin["summary"]
    print(
        f"2|Gz|: |Gz|={thin_meta['g_abs_mT_per_m']:.4f} mT/m  "
        f"Δz={thin_meta['predicted_thickness_m'] * 1e3:.4f} mm  "
        f"FWHM={thin_summary['fwhm_m'] * 1e3:.4f} mm"
    )
    for name in bundle["figure_names"]:
        print(f"wrote {args.out / name}")
    print(f"wrote {args.out / 'slice_selection.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
