#!/usr/bin/env python3
"""Extended phase graphs: stimulated echoes, CPMG trains, and T1 storage.

A matrix EPG is checked against a multi-isochromat Bloch ensemble.
ADC means sampled signal points, not an apparent diffusion coefficient.

  python scripts/run_epg_demo.py --seed 42

Writes the figures and ``epg_echo_train.json`` under
``docs/demo_outputs/epg_echo_train/``.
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

from fid_to_image.epg_echo_train import DEMO_SEED, run_all_figures  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=DEMO_SEED)
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "docs" / "demo_outputs" / "epg_echo_train",
        help="Directory for the figures and epg_echo_train.json",
    )
    args = parser.parse_args()
    print("Simulating EPG echoes and the Bloch ensemble check.", flush=True)
    bundle = run_all_figures(seed=args.seed, out_dir=args.out)
    se = bundle["stimulated_epg"]
    bloch = bundle["stimulated_bloch"]
    print(
        f"SE EPG {se['spin_echo_abs']:.6f}  Bloch {bloch['spin_echo_abs']:.6f}  "
        f"max_abs_diff {bundle['stimulated_spin_echo_max_abs_diff']:.3e}"
    )
    print(
        f"STE EPG {se['stimulated_echo_abs']:.6f}  Bloch {bloch['stimulated_echo_abs']:.6f}  "
        f"max_abs_diff {bundle['stimulated_echo_max_abs_diff']:.3e}"
    )
    print(
        f"TM sweep STE max_abs_diff {bundle['tm_sweep_max_abs_diff']:.3e}  "
        f"180° vs exp(-t/T2) {bundle['cpmg_180_t2_max_abs_diff']:.3e}"
    )
    for flip in (180.0, 120.0, 90.0):
        epg = bundle["cpmg_epg"][flip]
        print(
            f"CPMG {flip:.0f}° first {epg['echo_abs'][0]:.6f}  "
            f"last {epg['echo_abs'][-1]:.6f}  "
            f"max_abs_diff {bundle['cpmg_max_abs_diff'][flip]:.3e}"
        )
    for name in bundle["figure_names"]:
        print(f"wrote {args.out / name}")
    print(f"wrote {args.out / 'epg_echo_train.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
