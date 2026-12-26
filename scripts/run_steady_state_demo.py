#!/usr/bin/env python3
"""Repeated excitation and the ideally spoiled gradient-echo steady state.

  python scripts/run_steady_state_demo.py --seed 42

Writes three Chinese-labeled figures and steady_state.json under
docs/demo_outputs/steady_state/. Teaching simulation, not a clinical tool.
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

from fid_to_image.steady_state import DEMO_SEED, run_all_figures  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=DEMO_SEED)
    parser.add_argument("--out", type=Path, default=ROOT / "docs/demo_outputs/steady_state")
    args = parser.parse_args()
    print("Simulating repeated spoiled gradient echoes and the flip-angle sweep.", flush=True)
    bundle = run_all_figures(seed=args.seed, out_dir=args.out)
    for train, sweep in zip(bundle["trains"], bundle["sweeps"]):
        print(f"TR {train['tr_s'] * 1000:.0f} ms: first {train['echo_abs'][0]:.6f}, "
              f"steady {train['steady_signal']:.6f}, within 1% from #{train['steady_from_repetition']}; "
              f"best sampled flip {sweep['best_sampled_flip_deg']:.0f} deg")
    for name in (*bundle["figure_names"], "steady_state.json"):
        print(f"wrote {args.out / name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
