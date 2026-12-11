"""Slice-selective sinc excitation and the slice profile along z.

pypulseq builds a truncated sinc with a slice-select gradient and a rephaser.
MRzero-Core ``isochromat_sim`` returns the ADC samples. One coil reads each
isochromat, so the first ADC sample along the chain is |Mxy|(z).

Every isochromat is water (4.70 ppm = 0 Hz). Positions, PD, and T2 are
prescribed teaching values. The nominal thickness is

Δz = BW_rf / ((γ/2π) |Gz|),

with BW_rf = time_bandwidth_product / duration. That bandwidth is the full
width of the rectangular spectrum of the infinite sinc the pulse samples.
"""

from __future__ import annotations

import json
import os
import tempfile
import warnings
from importlib.metadata import version
from pathlib import Path

import matplotlib.pyplot as plt
import MRzeroCore as mr0
import numpy as np
import pypulseq as pp
import torch

from fid_to_image.fid_spectrum import (
    B0_TESLA,
    F0_HZ,
    GAMMA_BAR_1H_HZ_PER_T,
    WATER_PPM,
)
from fid_to_image.sequences import slice_select_excitation

DEMO_SEED = 42
FLIP_DEG = 90.0
RF_DURATION_S = 2.56e-3
TIME_BW_PRODUCT = 4.0
SLICE_THICKNESS_M = 0.010
SLICE_THICKNESS_THIN_M = 0.005
N_ADC = 16
DWELL_S = 20e-6
Z_MAX_M = 0.025
N_Z = 201
PD = 1.0
T1_PLACEHOLDER_S = 1.0
T2_S = 0.150
T2DASH_S = 1.0e6
DIFFUSION = 0.0
B1 = 1.0
SPIN_COUNT = 1
# Sub-nanometre intravoxel cloud so the one spin sits on the prescribed z.
NYQUIST_PER_M = 1.0e9
FWHM_TOLERANCE_M = 1.5e-4
LANDMARK_Z_M = (0.0, 0.0025, 0.005, 0.0075, 0.010, 0.015, 0.020, 0.025)
TAIL_Z_M = 0.020

BW_DEFINITION = (
    "BW_rf = time_bw_product / duration. The envelope is an unapodized "
    "numpy.sinc(BW_rf * (t - duration/2)), and numpy.sinc(x) = sin(pi x)/(pi x). "
    "BW_rf is the full width, in hertz, of the rectangular spectrum of that "
    "infinite sinc. The plateau amplitude in Hz/m is BW_rf / Delta_z."
)

SCOPE = (
    "Slice-selective sinc excitation of a 1D chain of water isochromats along z. "
    "ADC means sampled signal points, not a diffusion coefficient. "
    "No phase encode, no readout gradient, and no 180°."
)

SIGN_CONVENTION = (
    "MRzero applies the same rotation to gradients as to B0: phase "
    "exp(-i 2π k z) with k = ∫ G dt and G in Hz/m. The plateau is Gz = +|Gz|. "
    "The RF frequency offset is 0 and every isochromat's MRzero B0 is 0, so the "
    "slice is centered at z = 0. The plotted profile is |Mxy|, which is even in z. "
    "There is no readout FFT."
)

PARAMETERS_NOTE = "Positions, PD, and T2 are prescribed teaching values."

FIGURE_NAMES = (
    "slice_selection_sequence.png",
    "slice_selection_profile.png",
    "slice_selection_thickness.png",
)


def _package_versions() -> dict[str, str]:
    return {
        "MRzeroCore": version("MRzeroCore"),
        "pypulseq": version("pypulseq"),
        "numpy": version("numpy"),
        "torch": version("torch"),
    }


def teaching_z_axis(n_z: int = N_Z, z_max_m: float = Z_MAX_M) -> np.ndarray:
    """Uniform z grid from −z_max to +z_max, including 0."""
    if int(n_z) < 3 or int(n_z) % 2 == 0:
        raise ValueError(f"n_z must be an odd integer >= 3, got {n_z}")
    if float(z_max_m) <= 0:
        raise ValueError("z_max_m must be positive")
    return np.linspace(-float(z_max_m), float(z_max_m), int(n_z), dtype=np.float64)


def _outward_crossing(
    z_m: np.ndarray,
    magnitude: np.ndarray,
    i0: int,
    level: float,
    side: int,
) -> float:
    """Linearly interpolated z where ``magnitude`` crosses ``level`` going outward."""
    z_m = np.asarray(z_m, dtype=np.float64)
    magnitude = np.asarray(magnitude, dtype=np.float64)
    if side > 0:
        for i in range(i0, z_m.size - 1):
            y0 = float(magnitude[i])
            y1 = float(magnitude[i + 1])
            if (y0 - level) * (y1 - level) <= 0.0 and y0 >= level >= y1 and y0 != y1:
                frac = (level - y0) / (y1 - y0)
                return float(z_m[i] + frac * (z_m[i + 1] - z_m[i]))
    else:
        for i in range(i0, 0, -1):
            y_in = float(magnitude[i])
            y_out = float(magnitude[i - 1])
            if (y_in - level) * (y_out - level) <= 0.0 and y_in >= level >= y_out and y_in != y_out:
                frac = (level - y_out) / (y_in - y_out)
                return float(z_m[i - 1] + frac * (z_m[i] - z_m[i - 1]))
    raise RuntimeError(f"no outward crossing of level {level} on side {side}")


def summarize_profile(
    z_m: np.ndarray,
    profile: np.ndarray,
    *,
    predicted_thickness_m: float,
    time_rf_center_to_adc_s: float,
    t2_s: float = T2_S,
    subpulse_moment_per_m: float,
) -> dict:
    """Width, edge, sidelobe, and tail numbers for one |Mxy|(z) profile."""
    z_m = np.asarray(z_m, dtype=np.float64)
    profile = np.asarray(profile, dtype=np.complex128)
    magnitude = np.abs(profile)
    if z_m.shape != magnitude.shape:
        raise ValueError("z and profile lengths differ")
    if np.any(np.diff(z_m) <= 0):
        raise ValueError("z must be strictly increasing")
    i0 = int(np.argmin(np.abs(z_m)))
    if abs(float(z_m[i0])) > 1e-12:
        raise RuntimeError("profile grid does not include z = 0")
    center = float(magnitude[i0])
    if center <= 0.0:
        raise RuntimeError("central |Mxy| is not positive")
    predicted = float(predicted_thickness_m)
    left = _outward_crossing(z_m, magnitude, i0, 0.5 * center, -1)
    right = _outward_crossing(z_m, magnitude, i0, 0.5 * center, +1)
    fwhm = right - left
    z90 = _outward_crossing(z_m, magnitude, i0, 0.9 * center, +1)
    z10 = _outward_crossing(z_m, magnitude, i0, 0.1 * center, +1)
    half = 0.5 * predicted
    edge = 0.5 * (
        float(np.interp(half, z_m, magnitude)) + float(np.interp(-half, z_m, magnitude))
    )
    quarter = 0.25 * predicted
    at_quarter = 0.5 * (
        float(np.interp(quarter, z_m, magnitude))
        + float(np.interp(-quarter, z_m, magnitude))
    )
    # First local maximum outside the main lobe, past the 10% point, on +z.
    start = int(np.searchsorted(z_m, z10, side="right"))
    pick = None
    for j in range(max(start, 1), z_m.size - 1):
        y0 = float(magnitude[j - 1])
        y1 = float(magnitude[j])
        y2 = float(magnitude[j + 1])
        if y1 >= y0 and y1 >= y2 and y1 > y0 and y1 > 0.02 * center:
            pick = j
            break
    if pick is None:
        raise RuntimeError("no sidelobe beyond the main lobe")
    side_peak = float(magnitude[pick])
    tail = np.abs(z_m) >= TAIL_Z_M
    if not np.any(tail):
        raise RuntimeError("z grid does not reach the tail cut")
    mirrored = np.interp(-z_m, z_m, magnitude)
    inside = (z_m >= left) & (z_m <= right)
    relative = np.angle(profile[inside] * np.exp(-1j * np.angle(profile[i0])))
    t2_scale = float(np.exp(-float(time_rf_center_to_adc_s) / float(t2_s)))
    landmarks = []
    for z_mark in LANDMARK_Z_M:
        landmarks.append(float(np.interp(float(z_mark), z_m, magnitude)))
    return {
        "center_magnitude": center,
        "argmax_z_m": float(z_m[int(np.argmax(magnitude))]),
        "fwhm_m": float(fwhm),
        "fwhm_left_m": float(left),
        "fwhm_right_m": float(right),
        "predicted_thickness_m": predicted,
        "fwhm_error_m": float(fwhm - predicted),
        "magnitude_at_half_predicted": float(edge),
        "magnitude_at_quarter_predicted": float(at_quarter),
        "transition_10_90_m": float(z10 - z90),
        "transition_90_m": float(z90),
        "transition_10_m": float(z10),
        "sidelobe_peak_relative": float(side_peak / center),
        "sidelobe_peak_z_m": float(z_m[pick]),
        "sidelobe_peak_magnitude": side_peak,
        "tail_z_min_m": TAIL_Z_M,
        "tail_max_relative": float(np.max(magnitude[tail]) / center),
        "symmetry_max_abs": float(np.max(np.abs(magnitude - mirrored))),
        "phase_rms_deg": float(np.rad2deg(np.sqrt(np.mean(relative**2)))),
        "phase_max_abs_deg": float(np.rad2deg(np.max(np.abs(relative)))),
        "time_rf_center_to_adc_s": float(time_rf_center_to_adc_s),
        "t2_scale": t2_scale,
        "center_minus_t2_scale": float(center - t2_scale),
        "subpulse_moment_per_m": float(subpulse_moment_per_m),
        "landmark_z_m": [float(z) for z in LANDMARK_Z_M],
        "landmark_magnitude": landmarks,
    }


def _write_seq(seq, seq_path: Path | None) -> Path:
    own = seq_path is None
    if own:
        handle, name = tempfile.mkstemp(prefix="slice_selection_", suffix=".seq")
        os.close(handle)
        seq_path = Path(name)
    seq_path = Path(seq_path)
    seq_path.parent.mkdir(parents=True, exist_ok=True)
    seq.write(str(seq_path))
    return seq_path


def _import_mrseq(seq_path: Path, n_rf: int):
    return mr0.Sequence.import_file(
        str(seq_path),
        exact_trajectories=True,
        backend="pulseq_rs",
        samples_offres=1,
        samples_slicesel=int(n_rf),
        samples_onres=1,
    )


def acquire_profile(mrseq, z_m: np.ndarray, *, seed: int) -> np.ndarray:
    """First ADC sample at each z, one coil per isochromat.

    ``samples_slicesel`` was set when ``mrseq`` was imported. The phantom
    nyquist keeps the single spin on the prescribed coordinate.
    """
    z_m = np.asarray(z_m, dtype=np.float64).reshape(-1)
    if z_m.size < 1:
        raise ValueError("z grid is empty")
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    phantom = mr0.CustomVoxelPhantom(
        pos=[[0.0, 0.0, float(z)] for z in z_m],
        PD=PD,
        T1=T1_PLACEHOLDER_S,
        T2=T2_S,
        T2dash=T2DASH_S,
        D=DIFFUSION,
        B0=0.0,
        B1=B1,
    )
    data = phantom.build()
    data.voxel_pos = data.voxel_pos.float()
    data.nyquist = torch.tensor([NYQUIST_PER_M, NYQUIST_PER_M, NYQUIST_PER_M])
    data.coil_sens = torch.eye(z_m.size, dtype=torch.complex64)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="To copy construct from a tensor",
            category=UserWarning,
        )
        signal = mr0.isochromat_sim(
            mrseq,
            data,
            spin_count=SPIN_COUNT,
            perfect_spoiling=False,
            print_progress=False,
        )
    samples = np.asarray(signal.detach().cpu().numpy())
    if samples.ndim != 2 or samples.shape[1] != z_m.size:
        raise RuntimeError(f"unexpected signal shape {samples.shape} for {z_m.size} positions")
    if samples.shape[0] < 1:
        raise RuntimeError("imported sequence produced no ADC samples")
    return np.ascontiguousarray(samples[0]).astype(np.complex128, copy=False)


def profile_samples(
    z_m: np.ndarray,
    *,
    slice_thickness_m: float = SLICE_THICKNESS_M,
    seed: int = DEMO_SEED,
) -> np.ndarray:
    """Complex first ADC sample at each prescribed z."""
    z_m = np.asarray(z_m, dtype=np.float64).reshape(-1)
    seq, meta = slice_select_excitation(
        flip_deg=FLIP_DEG,
        duration_s=RF_DURATION_S,
        time_bw_product=TIME_BW_PRODUCT,
        slice_thickness_m=float(slice_thickness_m),
        n_adc=N_ADC,
        dwell_s=DWELL_S,
        b0_tesla=B0_TESLA,
        gamma_hz_per_t=GAMMA_BAR_1H_HZ_PER_T,
    )
    path = _write_seq(seq, None)
    try:
        mrseq = _import_mrseq(path, int(meta["n_rf"]))
    finally:
        path.unlink(missing_ok=True)
    return acquire_profile(mrseq, z_m, seed=seed)


def _subpulse_moment(mrseq) -> float:
    rep = mrseq[0]
    if int(rep.event_count) != 1:
        raise RuntimeError(
            f"expected one gradient interval between the first two RF samples, got {int(rep.event_count)}"
        )
    return float(rep.gradm[0, 2].detach().cpu())


def run_slice_profile(
    *,
    seed: int = DEMO_SEED,
    slice_thickness_m: float = SLICE_THICKNESS_M,
    z_m: np.ndarray | None = None,
    seq_path: Path | None = None,
) -> dict:
    """Simulate the slice profile of one sinc / slice-select pair."""
    if z_m is None:
        z_m = teaching_z_axis()
    z_m = np.asarray(z_m, dtype=np.float64).reshape(-1)
    seq, meta = slice_select_excitation(
        flip_deg=FLIP_DEG,
        duration_s=RF_DURATION_S,
        time_bw_product=TIME_BW_PRODUCT,
        slice_thickness_m=float(slice_thickness_m),
        n_adc=N_ADC,
        dwell_s=DWELL_S,
        b0_tesla=B0_TESLA,
        gamma_hz_per_t=GAMMA_BAR_1H_HZ_PER_T,
    )
    own = seq_path is None
    path = _write_seq(seq, seq_path)
    try:
        mrseq = _import_mrseq(path, int(meta["n_rf"]))
    finally:
        if own:
            path.unlink(missing_ok=True)
    if len(mrseq) != int(meta["n_rf"]):
        raise RuntimeError(
            f"expected {meta['n_rf']} RF sub-pulses, imported {len(mrseq)}"
        )
    moment = _subpulse_moment(mrseq)
    expected_moment = float(meta["g_plateau_Hz_per_m"]) * float(meta["rf_raster_s"])
    if abs(moment - expected_moment) > 1e-4 * abs(expected_moment):
        raise RuntimeError(
            f"sub-pulse gradient moment {moment} 1/m is not the plateau times one RF dwell "
            f"({expected_moment} 1/m)"
        )
    profile = acquire_profile(mrseq, z_m, seed=seed)
    summary = summarize_profile(
        z_m,
        profile,
        predicted_thickness_m=float(meta["predicted_thickness_m"]),
        time_rf_center_to_adc_s=float(meta["time_rf_center_to_adc_s"]),
        subpulse_moment_per_m=moment,
    )
    if summary["center_magnitude"] < 0.5:
        raise RuntimeError("the slice center was not excited")
    if summary["tail_max_relative"] > 0.25:
        raise RuntimeError("the profile does not fall off away from the slice")
    if abs(summary["fwhm_error_m"]) > FWHM_TOLERANCE_M:
        raise RuntimeError(
            f"FWHM {summary['fwhm_m']} m differs from Δz {summary['predicted_thickness_m']} m "
            f"by more than {FWHM_TOLERANCE_M} m"
        )
    return {
        "seed": int(seed),
        "sequence": seq,
        "meta": meta,
        "z_m": z_m,
        "profile": profile,
        "magnitude": np.abs(profile),
        "summary": summary,
        "versions": _package_versions(),
    }


def _mm(z_m: float) -> str:
    mm = float(z_m) * 1e3
    text = f"{mm:.2f}"
    return text.replace("-", "−")


def _dense_kz(time_s: np.ndarray, grad_hz_per_m: np.ndarray, n: int = 600):
    time_s = np.asarray(time_s, dtype=np.float64)
    grad_hz_per_m = np.asarray(grad_hz_per_m, dtype=np.float64)
    t = np.linspace(float(time_s[0]), float(time_s[-1]), int(n))
    g = np.interp(t, time_s, grad_hz_per_m)
    k = np.zeros_like(t)
    k[1:] = np.cumsum(0.5 * (g[:-1] + g[1:]) * np.diff(t))
    return t, k


def render_f1_sequence(path: Path, result: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    seq = result["sequence"]
    meta = result["meta"]
    gamma = float(meta["gamma_hz_per_t"])
    wave, tfp_ex, _tfp_ref, t_adc, _fp_adc = seq.waveforms_and_times(append_RF=True)
    gz = np.asarray(wave[2])
    rf = np.asarray(wave[3])
    t_g_ms = np.real(np.asarray(gz[0], dtype=np.complex128)) * 1e3
    g_mt = np.real(np.asarray(gz[1], dtype=np.complex128)) / gamma * 1e3
    t_rf_ms = np.real(np.asarray(rf[0], dtype=np.complex128)) * 1e3
    b1_ut = np.real(np.asarray(rf[1], dtype=np.complex128)) / gamma * 1e6
    t_adc_ms = np.real(np.asarray(t_adc, dtype=np.complex128)).reshape(-1) * 1e3
    t_center_ms = float(np.real(np.asarray(tfp_ex, dtype=np.complex128)[0, 0])) * 1e3

    if t_g_ms[0] > 0.0:
        t_g_ms = np.concatenate([[0.0], t_g_ms])
        g_mt = np.concatenate([[0.0], g_mt])
    t_k_s, k = _dense_kz(
        np.real(np.asarray(gz[0], dtype=np.complex128)).astype(np.float64),
        np.real(np.asarray(gz[1], dtype=np.complex128)).astype(np.float64),
    )
    if t_k_s[0] > 0.0:
        t_k_s = np.concatenate([[0.0], t_k_s])
        k = np.concatenate([[0.0], k])
    t_adc_last_s = float(t_adc_ms[-1]) * 1e-3
    if t_k_s[-1] < t_adc_last_s:
        t_k_s = np.concatenate([t_k_s, [t_adc_last_s]])
        k = np.concatenate([k, [k[-1]]])
    t_k_ms = t_k_s * 1e3
    k_center = float(meta["k_rf_center_per_m"])

    keys = list(seq.block_events)
    durations = [float(pp_duration(seq, key)) for key in keys]
    t_end_ms = float(np.sum(durations)) * 1e3

    plt.close("all")
    fig, axes = plt.subplots(4, 1, figsize=(9.6, 7.8), dpi=120, sharex=True)

    ax = axes[0]
    ax.axhline(0.0, color="#b0b0b0", lw=0.8, zorder=0)
    ax.plot(t_rf_ms, b1_ut, color="#4C72B0", lw=1.25)
    peak = float(np.max(b1_ut))
    ax.set_ylim(-0.35 * peak, 1.45 * peak)
    ax.set_ylabel(r"$B_1$ (µT)")
    ax.text(
        t_center_ms,
        peak * 1.08,
        f"90° sinc,  TBW = {meta['time_bw_product']:.0f},  {meta['duration_s'] * 1e3:.2f} ms",
        ha="center",
        va="bottom",
        fontsize=8,
        color="#4C72B0",
    )

    ax = axes[1]
    ax.axhline(0.0, color="#b0b0b0", lw=0.8, zorder=0)
    ax.plot(t_g_ms, g_mt, color="#C44E52", lw=1.5)
    g_pos = float(meta["g_abs_mT_per_m"])
    g_neg = float(np.min(g_mt))
    plateau_mid_ms = t_center_ms
    rephaser_mid_ms = float(t_g_ms[int(np.argmin(g_mt))])
    ax.text(
        plateau_mid_ms,
        g_pos + 1.4,
        "slice select",
        ha="center",
        va="bottom",
        fontsize=8,
        color="#C44E52",
    )
    ax.text(
        rephaser_mid_ms,
        g_neg - 1.2,
        "rephaser",
        ha="center",
        va="top",
        fontsize=8,
        color="#C44E52",
    )
    ax.set_ylabel(r"$G_z$ (mT/m)")
    ax.set_ylim(g_neg - 6.0, g_pos + 8.0)
    ax.text(
        0.01,
        0.96,
        "rephaser area = −½ slice-select area",
        transform=ax.transAxes,
        va="top",
        fontsize=8,
        color="#333333",
    )

    ax = axes[2]
    ax.vlines(t_adc_ms, 0.0, 1.0, color="#55A868", lw=0.8)
    ax.set_ylim(-0.15, 1.55)
    ax.set_yticks([])
    ax.set_ylabel("ADC")
    ax.text(
        0.01,
        0.72,
        f"N = {meta['n_adc']},  dwell = {meta['dwell_s'] * 1e6:.0f} µs,  profile uses the first sample",
        transform=ax.transAxes,
        fontsize=8,
        color="#2a7a3a",
    )

    ax = axes[3]
    ax.axhline(0.0, color="#b0b0b0", lw=0.8, zorder=0)
    ax.axhline(k_center, color="#888888", lw=0.8, ls="--", zorder=1)
    ax.plot(t_k_ms, k, color="#222222", lw=1.2)
    ax.plot([t_center_ms], [k_center], marker="o", color="#222222", ms=5, zorder=3)
    ax.plot([t_adc_ms[0]], [k_center], marker="*", color="#222222", ms=11, zorder=4)
    ax.annotate(
        "RF center",
        xy=(t_center_ms, k_center),
        xytext=(t_center_ms - 0.15, k_center + 90),
        fontsize=8,
        ha="right",
        arrowprops=dict(arrowstyle="->", color="#222222", lw=0.8),
    )
    ax.annotate(
        "ADC",
        xy=(t_adc_ms[0], k_center),
        xytext=(t_adc_ms[0] - 0.55, k_center - 110),
        fontsize=8,
        ha="center",
        arrowprops=dict(arrowstyle="->", color="#222222", lw=0.8),
    )
    ax.text(
        0.99,
        0.92,
        r"rephaser returns $k_z$ to the RF center",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8,
        color="#333333",
    )
    ax.set_ylabel(r"$k_z$ (1/m)")
    ax.set_xlabel("Time from sequence start (ms)")
    ax.set_ylim(-40.0, float(np.max(k)) * 1.18)
    ax.set_xlim(-0.08, t_end_ms + 0.12)

    fig.suptitle("F1  Slice-selective excitation", fontsize=12)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.97))
    fig.savefig(path, dpi=120)
    plt.close(fig)


def pp_duration(seq, key) -> float:
    return float(pp.calc_duration(seq.get_block(key)))


def render_f2_profile(path: Path, result: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = result["meta"]
    summary = result["summary"]
    z_mm = np.asarray(result["z_m"]) * 1e3
    mag = np.asarray(result["magnitude"])
    half_mm = 0.5 * float(meta["predicted_thickness_m"]) * 1e3
    height = float(summary["center_magnitude"])
    side_mm = float(summary["sidelobe_peak_z_m"]) * 1e3
    side_mag = float(summary["sidelobe_peak_magnitude"])

    plt.close("all")
    fig, ax = plt.subplots(figsize=(9.6, 4.8), dpi=120)
    ax.plot(
        [-half_mm, -half_mm, half_mm, half_mm],
        [0.0, height, height, 0.0],
        color="#4C72B0",
        ls="--",
        lw=1.15,
        zorder=1,
        label=f"nominal Δz = {_mm(meta['predicted_thickness_m'])} mm",
    )
    ax.plot(z_mm, mag, color="#222222", lw=1.35, zorder=2, label="simulated |Mxy|")
    ax.annotate(
        "sidelobe",
        xy=(side_mm, side_mag),
        xytext=(side_mm + 5.5, side_mag + 0.22),
        fontsize=8,
        color="#333333",
        arrowprops=dict(arrowstyle="->", color="#333333", lw=0.8),
    )
    ax.set_xlim(float(z_mm[0]) - 0.4, float(z_mm[-1]) + 0.4)
    ax.set_ylim(0.0, height * 1.38)
    ax.set_xlabel("z (mm)")
    ax.set_ylabel(r"Simulated $|M_{xy}|$ / $M_0$")
    ax.legend(frameon=False, loc="upper right", fontsize=8)
    ax.text(
        0.02,
        0.96,
        "\n".join(
            [
                f"BW_rf = {meta['bandwidth_hz']:.1f} Hz",
                f"|Gz| = {meta['g_abs_mT_per_m']:.4f} mT/m",
                f"FWHM = {_mm(summary['fwhm_m'])} mm",
            ]
        ),
        transform=ax.transAxes,
        va="top",
        fontsize=8,
        color="#333333",
    )
    fig.suptitle("F2  Slice profile along z", fontsize=12)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    fig.savefig(path, dpi=120)
    plt.close(fig)


def render_f3_thickness(path: Path, wide: dict, narrow: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.close("all")
    fig, ax = plt.subplots(figsize=(9.6, 4.8), dpi=120)
    peak = max(float(wide["summary"]["center_magnitude"]), float(narrow["summary"]["center_magnitude"]))
    panels = (
        (wide, "#4C72B0", "wide"),
        (narrow, "#C44E52", "narrow"),
    )
    for result, color, _name in panels:
        meta = result["meta"]
        half_mm = 0.5 * float(meta["predicted_thickness_m"]) * 1e3
        ax.axvline(half_mm, color=color, ls="--", lw=0.9, zorder=1)
        ax.axvline(-half_mm, color=color, ls="--", lw=0.9, zorder=1)
        fwhm_mm = float(result["summary"]["fwhm_m"]) * 1e3
        g_mt = float(meta["g_abs_mT_per_m"])
        ax.plot(
            np.asarray(result["z_m"]) * 1e3,
            np.asarray(result["magnitude"]),
            color=color,
            lw=1.35,
            zorder=2,
            label=f"|Gz| = {g_mt:.4f} mT/m,  FWHM {fwhm_mm:.2f} mm",
        )
    z_mm = np.asarray(wide["z_m"]) * 1e3
    ax.set_xlim(float(z_mm[0]) - 0.4, float(z_mm[-1]) + 0.4)
    ax.set_ylim(0.0, peak * 1.38)
    ax.set_xlabel("z (mm)")
    ax.set_ylabel(r"Simulated $|M_{xy}|$ / $M_0$")
    ax.legend(frameon=False, loc="upper right", fontsize=8)
    bw = float(wide["meta"]["bandwidth_hz"])
    ax.text(
        0.02,
        0.96,
        f"same sinc,  BW_rf = {bw:.1f} Hz\ndashed lines: ±Δz/2",
        transform=ax.transAxes,
        va="top",
        fontsize=8,
        color="#333333",
    )
    fig.suptitle(
        "F3  Same RF bandwidth, two slice-select gradients\n"
        r"$\Delta z = \mathrm{BW}_{rf}\,/\,((\gamma/2\pi)|G_z|)$",
        fontsize=12,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.86))
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _json_ready(value):
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (np.floating, float)):
        return float(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, str):
        return value
    raise TypeError(f"cannot serialize {type(value)}")


def teaching_document(bundle: dict) -> dict:
    main = bundle["main"]
    thin = bundle["thin"]
    meta = main["meta"]
    return {
        "method": "slice_selection_sinc_isochromat",
        "scope": SCOPE,
        "claim": (
            "Plotted profiles are per-isochromat MRzero isochromat_sim ADC samples "
            "from a pypulseq sinc played with a slice-select gradient. Each isochromat "
            "is read on its own coil. The nominal width Δz is the full width of the "
            "infinite-sinc spectrum and is drawn as a width marker."
        ),
        "title_zh": "层面选择：射频脉冲和层面轮廓",
        "seed": int(main["seed"]),
        "packages": main["versions"],
        "parameters_note": PARAMETERS_NOTE,
        "bw_definition": BW_DEFINITION,
        "thickness_formula": "Delta_z = BW_rf / ((gamma/2pi) |Gz|), |Gz| = plateau amplitude",
        "tolerance_m": FWHM_TOLERANCE_M,
        "sign_convention": SIGN_CONVENTION,
        "simulation": {
            "engine": "MRzeroCore.isochromat_sim",
            "builder": "fid_to_image.sequences.slice_select_excitation",
            "B0_tesla": B0_TESLA,
            "gamma_bar_1H_Hz_per_T": GAMMA_BAR_1H_HZ_PER_T,
            "f0_Hz": F0_HZ,
            "water_ppm": WATER_PPM,
            "mrzero_B0_Hz": 0.0,
            "PD": PD,
            "T2_s": T2_S,
            "T1_s": T1_PLACEHOLDER_S,
            "T2dash_s": T2DASH_S,
            "spin_count": SPIN_COUNT,
            "nyquist_per_m": NYQUIST_PER_M,
            "perfect_spoiling": False,
            "noise": "none",
            "samples_slicesel": int(meta["n_rf"]),
            "samples_onres": 1,
            "samples_offres": 1,
            "exact_trajectories": True,
            "backend": "pulseq_rs",
            "coils": "one coil per isochromat, sensitivity 1 on that isochromat and 0 elsewhere",
            "profile_sample": "first ADC sample",
            "z_max_m": Z_MAX_M,
            "n_z": N_Z,
            "T1_note": "T1=1.0 s is a placeholder; the excitation starts from thermal equilibrium.",
            "chemical_shift": "Every isochromat is water at 4.70 ppm = 0 Hz.",
        },
        "rf": {
            "flip_deg": meta["flip_deg"],
            "duration_s": meta["duration_s"],
            "time_bw_product": meta["time_bw_product"],
            "apodization": meta["apodization"],
            "center_pos": meta["center_pos"],
            "n_rf": meta["n_rf"],
            "rf_raster_s": meta["rf_raster_s"],
            "bandwidth_hz": meta["bandwidth_hz"],
            "rf_delay_s": meta["rf_delay_s"],
            "rf_center_s": meta["rf_center_s"],
            "rf_peak_Hz": meta["rf_peak_Hz"],
            "rf_min_Hz": meta["rf_min_Hz"],
        },
        "gradient": {
            "g_abs_T_per_m": meta["g_abs_T_per_m"],
            "g_abs_mT_per_m": meta["g_abs_mT_per_m"],
            "g_plateau_Hz_per_m": meta["g_plateau_Hz_per_m"],
            "gz_area_per_m": meta["gz_area_per_m"],
            "gz_delay_s": meta["gz_delay_s"],
            "gz_rise_s": meta["gz_rise_s"],
            "gz_flat_s": meta["gz_flat_s"],
            "gz_fall_s": meta["gz_fall_s"],
            "gzr_amplitude_Hz_per_m": meta["gzr_amplitude_Hz_per_m"],
            "gzr_area_per_m": meta["gzr_area_per_m"],
            "gzr_rise_s": meta["gzr_rise_s"],
            "gzr_flat_s": meta["gzr_flat_s"],
            "gzr_fall_s": meta["gzr_fall_s"],
            "rephaser_over_slice_select_area": meta["rephaser_over_slice_select_area"],
            "k_rf_center_per_m": meta["k_rf_center_per_m"],
            "k_adc_per_m": meta["k_adc_per_m"],
            "time_rf_center_to_adc_s": meta["time_rf_center_to_adc_s"],
            "rephaser": (
                "For center_pos=0.5 the rephaser area is -1/2 the slice-select area, "
                "which is the moment from the RF center through the falling ramp. "
                "k_z at the ADC equals k_z at the RF center."
            ),
        },
        "main": {
            "meta": main["meta"],
            "profile": main["summary"],
        },
        "thickness_compare": {
            "note": (
                "Same sinc and the same BW_rf. The second plateau is twice |Gz|, "
                "so the nominal thickness is half. The rephaser area is still "
                "-1/2 the slice-select area; the lobe is longer because the moment is larger."
            ),
            "bandwidth_hz": meta["bandwidth_hz"],
            "g_ratio": thin["meta"]["g_abs_T_per_m"] / meta["g_abs_T_per_m"],
            "predicted_ratio": meta["predicted_thickness_m"] / thin["meta"]["predicted_thickness_m"],
            "fwhm_ratio": main["summary"]["fwhm_m"] / thin["summary"]["fwhm_m"],
            "twice_gz": {
                "meta": thin["meta"],
                "profile": thin["summary"],
            },
        },
        "figures": list(bundle["figure_names"]),
    }


def write_json(path: Path, document: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_ready(document), indent=2) + "\n")


def run_all_figures(*, seed: int = DEMO_SEED, out_dir: Path) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    main = run_slice_profile(seed=seed, slice_thickness_m=SLICE_THICKNESS_M)
    thin = run_slice_profile(seed=seed, slice_thickness_m=SLICE_THICKNESS_THIN_M)
    render_f1_sequence(out_dir / FIGURE_NAMES[0], main)
    render_f2_profile(out_dir / FIGURE_NAMES[1], main)
    render_f3_thickness(out_dir / FIGURE_NAMES[2], main, thin)
    bundle = {"main": main, "thin": thin, "figure_names": list(FIGURE_NAMES)}
    write_json(out_dir / "slice_selection.json", teaching_document(bundle))
    return bundle
