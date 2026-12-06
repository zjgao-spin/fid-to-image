#!/usr/bin/env python3
"""Multi-isochromat pulse-acquire FID and FFT spectrum.

pypulseq builds the sequence. MRzero-Core ``isochromat_sim`` returns the ADC
samples. Spectra are NumPy FFTs of those samples. ADC means sampled signal
points, not an apparent diffusion coefficient.

  python scripts/run_fid_spectrum_demo.py --seed 42

Writes F1–F6 and ``fid_spectrum.json`` under ``docs/demo_outputs/fid_spectrum/``.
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

from fid_to_image.fid_spectrum import DEMO_SEED, run_all_figures  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=DEMO_SEED)
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "docs" / "demo_outputs" / "fid_spectrum",
        help="Directory for F1–F6 figures and fid_spectrum.json",
    )
    args = parser.parse_args()
    bundle = run_all_figures(seed=args.seed, out_dir=args.out)
    set_a = bundle["set_a"]
    print(
        f"set A: N={set_a['n_adc']} dwell={set_a['dwell_s']*1e3:.3f} ms  "
        f"model abs err {set_a['max_abs_error']:.3e}"
    )
    for result in bundle["spin_echo"]:
        print(
            f"spin echo TE={result['te_s']*1e3:.0f} ms  "
            f"echo |ADC|={result['echo_magnitude']:.6f}"
        )
    for name in bundle["figure_names"]:
        print(f"wrote {args.out / name}")
    print(f"wrote {args.out / 'fid_spectrum.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
