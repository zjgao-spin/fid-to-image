#!/usr/bin/env python3
"""Cartesian k-space artifacts on a BrainWeb digital slice.

The object is BrainWeb subject 04, axial slice 182. A pypulseq phase-encode
loop sets the Cartesian grid. The brain samples are the Fourier transform
of the proton-density map on that grid. They are not a simulated ADC.

  python scripts/run_brain_kspace_artifacts_demo.py --seed 42

Writes F1–F12 and ``brain_kspace_artifacts.json`` under
``docs/demo_outputs/brain_kspace_artifacts/``.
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

from fid_to_image.brain_kspace_artifacts import DEMO_SEED, run_all_figures  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=DEMO_SEED)
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "docs" / "demo_outputs" / "brain_kspace_artifacts",
        help="Directory for F1–F12 figures and brain_kspace_artifacts.json",
    )
    args = parser.parse_args()
    bundle = run_all_figures(seed=args.seed, out_dir=args.out)
    document = bundle["document"]
    reference = document["reference"]
    mild = document["truncation"]["mild"]["profile"]
    strong = document["truncation"]["strong"]["profile"]
    alias = document["aliasing"]
    replicas = document["replicas"]
    spin = document["sequence"]["one_spin"]
    print(
        f"reference {reference['n_phase']}×{reference['n_read']}: "
        f"FOV {reference['fov_y_m'] * 100:.1f} × {reference['fov_x_m'] * 100:.1f} cm  "
        f"pixel {reference['delta_y_m'] * 1e3:.2f} × {reference['delta_x_m'] * 1e3:.2f} mm  "
        f"|ky| {reference['outer_ky_per_m']:.3f}  |kx| {reference['outer_kx_per_m']:.3f} 1/m  "
        f"|Gx| {reference['g_abs_mT_per_m']:.4f} mT/m  "
        f"roundtrip {document['samples']['roundtrip_max_abs_error']:.3e}"
    )
    print(
        f"109×91 undershoot {mild['undershoot_value']:+.4f} "
        f"({mild['undershoot_fraction'] * 100:.2f}% of the step)  "
        f"edge peak {mild['tissue_peak_value']:.4f} "
        f"({mild['overshoot_fraction'] * 100:.2f}%)  "
        f"10–90% {mild['rise_10_90_m'] * 1e3:.3f} mm"
    )
    print(
        f"55×45 undershoot {strong['undershoot_value']:+.4f} "
        f"({strong['undershoot_fraction'] * 100:.2f}% of the step)  "
        f"edge peak {strong['tissue_peak_value']:.4f}  "
        f"ripple {strong['ripple']:.4f}  "
        f"10–90% {strong['rise_10_90_m'] * 1e3:.3f} mm"
    )
    for key in ("ky", "kx"):
        block = document["directional"][key]
        print(
            f"directional {key}: 10–90% {block['profile']['rise_10_90_m'] * 1e3:.3f} mm  "
            f"full {block['full_profile_rise_10_90_m'] * 1e3:.3f} mm  "
            f"|k| {block['coverage']['outer_ky_per_m']:.3f}, {block['coverage']['outer_kx_per_m']:.3f}"
        )
    print(
        f"alias: source x {alias['source_x_m'] * 100:.2f} cm → "
        f"{alias['wrapped_x_m'] * 100:.2f} cm  "
        f"shift {alias['wrap_distance_x_m'] * 100:.2f} cm  "
        f"PD {alias['source_pd']:.3f} → value {alias['wrapped_pd']:.3f}  "
        f"Δkx {abs(alias['coverage']['delta_kx_per_m']):.4f} 1/m"
    )
    print(
        f"replicas: {replicas['n_lines_acquired']}/{replicas['n_lines_full']} ky lines  "
        f"lag {replicas['lag_samples']} samples = {replicas['lag_m'] * 100:.2f} cm  "
        f"FOV/2 {replicas['fov_y_over_2_m'] * 100:.2f} cm  "
        f"corr ratio {replicas['correlation_ratio']:.4f}"
    )
    partial = document["partial_fourier"]
    window = document["window"]
    phase_wrap = document["phase_wrap"]
    incoh = document["incoherent"]
    motion = document["motion"]
    spike = document["spike"]
    zipper = document["zipper"]
    print(
        f"partial Fourier {partial['n_lines_acquired']}/{partial['n_lines_full']} "
        f"({partial['fraction']:.3f}), missing {partial['missing_side']}  "
        f"zero-fill 10–90% {partial['zero_fill']['profile']['rise_10_90_m'] * 1e3:.3f} mm  "
        f"full {partial['zero_fill']['full_rise_10_90_m'] * 1e3:.3f} mm  "
        f"imag peak {partial['zero_fill']['imag_peak']:+.3f}  "
        f"homodyne {partial['homodyne']['max_abs_error']:.3e}  "
        f"conjugate {partial['conjugate_fill']['max_abs_error']:.3e}"
    )
    print(
        f"Hamming ripple {window['unwindowed_ripple']:.3f} → {window['windowed_ripple']:.3f}  "
        f"10–90% {window['unwindowed_rise_10_90_m'] * 1e3:.3f} → "
        f"{window['windowed_rise_10_90_m'] * 1e3:.3f} mm"
    )
    print(
        f"phase wrap: source y {phase_wrap['source_y_m'] * 100:.2f} cm → "
        f"{phase_wrap['wrapped_y_m'] * 100:.2f} cm  "
        f"shift {phase_wrap['wrap_distance_y_m'] * 100:.2f} cm  "
        f"PD {phase_wrap['source_pd']:.3f} → value {phase_wrap['wrapped_pd']:.3f}  "
        f"|Δky| {abs(phase_wrap['coverage']['delta_ky_per_m']):.3f} 1/m"
    )
    print(
        f"incoherent: {incoh['n_lines_acquired']}/{incoh['n_lines_full']} ky lines  "
        f"RMS tissue {incoh['rms_tissue_pd_above_0.2']:.4f}  "
        f"background {incoh['rms_background_pd_below_0.05']:.4f}"
    )
    print(
        f"motion: A {motion['amplitude_m'] * 1e3:.1f} mm  "
        f"period {motion['period_lines']} lines  "
        f"shifts {motion['shift_min_m'] * 1e3:.2f} to {motion['shift_max_m'] * 1e3:.2f} mm  "
        f"ghost lag {motion['measured_lag_samples']} samples = {motion['measured_lag_m'] * 100:.2f} cm"
    )
    print(
        f"spike: ky {spike['ky_per_m']:.3f}  kx {spike['kx_per_m']:.3f} 1/m  "
        f"period x {spike['period_x_m'] * 1e3:.3f} mm  "
        f"y {spike['period_y_m'] * 1e3:.3f} mm"
    )
    print(
        f"zipper: Δf {zipper['delta_f_Hz']:.2f} Hz  "
        f"line x {zipper['line_x_m'] * 100:.2f} cm  "
        f"RMS {zipper['rms_on_line']:.3f}"
    )
    print(
        f"sequence ky error {document['sequence']['reference']['played_ky_max_abs_error_per_m']:.3e}  "
        f"one-spin rel {spin['max_rel_error']:.3e}  "
        f"MRzero ky {spin['mrzero_ky_first_per_m']:.4f}"
    )
    for name in bundle["figure_names"]:
        print(f"wrote {args.out / name}")
    print(f"wrote {args.out / 'brain_kspace_artifacts.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
