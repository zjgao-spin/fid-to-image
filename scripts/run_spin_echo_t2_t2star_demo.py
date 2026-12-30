#!/usr/bin/env python3
"""Spin echoes and gradient echoes: static dispersion, T2 and T2*.

    python scripts/run_spin_echo_t2_t2star_demo.py --seed 42

Writes three Chinese-labeled figures and numerical checks in a JSON sidecar.
Teaching simulation, not a clinical tool or scanner measurement.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "output" / "mplconfig"))

import matplotlib

matplotlib.use("Agg")

from fid_to_image.spin_echo_t2_t2star import DEMO_SEED, run_all_figures  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=DEMO_SEED)
    parser.add_argument("--out", type=Path, default=ROOT / "docs/demo_outputs/spin_echo_t2_t2star")
    args = parser.parse_args()
    result = run_all_figures(seed=args.seed, out_dir=args.out)
    document = result["document"]
    for row in document["sweeps"]:
        print(f"{row['kind']} dispersed={row['dispersed']}: "
              f"fitted decay {row['fit']['time_constant_s'] * 1000:.6f} ms; "
              f"echoes {row['echo_abs']}")
    print(f"max finite vs continuous characteristic error: "
          f"{document['distribution_check']['max_abs_characteristic_error']:.6g}")
    for name in result["figure_names"] + ["spin_echo_t2_t2star.json"]:
        print(f"wrote {args.out / name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
