#!/usr/bin/env python3
"""Readout prephaser, gradient-echo time, and a spin echo at the same TE.

One frequency-encoded line shows kx = 0, and the signal peak, at the designed
TE. The same ADC start with no prephaser does not form an echo. Three teaching
T2 values are imaged at three echo times. A 180° pulse at TE/2 is compared
with the gradient echo. Every isochromat is on resonance.

  python scripts/run_gradient_echo_te_demo.py --seed 42

Writes F1–F4 and ``gradient_echo_te.json`` under
``docs/demo_outputs/gradient_echo_te/``.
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

from fid_to_image.gradient_echo_te import DEMO_SEED, run_all_figures  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=DEMO_SEED)
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "docs" / "demo_outputs" / "gradient_echo_te",
        help="Directory for F1–F4 figures and gradient_echo_te.json",
    )
    args = parser.parse_args()
    bundle = run_all_figures(seed=args.seed, out_dir=args.out)
    records = bundle["window"]["records"]
    for name in ("centered", "early", "delay"):
        record = records[name]
        crossing = record["t_k0_from_excitation_s"]
        crossing_ms = "none" if crossing is None else f"{crossing * 1e3:.3f} ms"
        print(
            f"{name}: TE {crossing_ms}  ADC start {record['adc_start_after_excitation_s'] * 1e3:.3f} ms  "
            f"peak sample {record['peak_index']}  |S| {record['peak_magnitude']:.4f}  "
            f"|kx| max {record['max_abs_kx_per_m']:.3f} 1/m  "
            f"rel err {record['max_rel_error']:.3e}"
        )
    for row in bundle["comparison"]["regions"]:
        print(f"SE/GRE {row['name']}: {row['se_over_gre']:.8f}")
    reference = bundle["reference"]
    print(
        f"origin phase GRE {reference['gre_phase_rad']:.6e} rad  "
        f"SE {reference['se_phase_rad']:.6f} rad  "
        f"|M| {reference['gre_mean_magnitude']:.6f}  "
        f"predicted {reference['predicted_magnitude']:.6f}"
    )
    print(
        "sign flip max rel "
        f"{bundle['comparison']['complex_sign_flip_max_rel_error']:.3e}"
    )
    for name in bundle["figure_names"]:
        print(f"wrote {args.out / name}")
    print(f"wrote {args.out / 'gradient_echo_te.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
