"""Frequency-encoded 1D projection of water rods.

pypulseq builds a 90° hard pulse, a readout prephaser, and a readout plateau.
MRzero-Core ``isochromat_sim`` returns the ADC samples. The projection is a
NumPy FFT of those samples. A sum of discrete rods along the pypulseq
k-space trajectory is a numerical check and is not drawn.

Every rod is water (4.70 ppm = 0 Hz). Positions and PD are prescribed
teaching values.
"""

from __future__ import annotations

import json
import os
import tempfile
import warnings
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Sequence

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
    fft_spectrum,
)
from fid_to_image.sequences import frequency_encode_readout

DEMO_SEED = 42
N_ADC = 128
DWELL_S = 20e-6
FOV_M = 0.16
DWELL_NARROW_S = 40e-6
FOV_NARROW_M = 0.08
# Plateau polarity. MRzero rotates by exp(-i 2π k·x). A negative plateau puts
# the fftfreq peak of a rod at +(γ/2π)|G| x, so x = f_fft / ((γ/2π)|G|)
# without reversing the fftfreq axis. See docs/frequency-encoding.md.
READOUT_SIGN = -1.0
RF_DURATION_S = 200e-6
T1_PLACEHOLDER_S = 1.0
T2_ROD_S = 0.150
T2DASH_S = 1.0e6
DIFFUSION = 0.0
B1 = 1.0
SPIN_COUNT = 1
READOUT_PD_COMPARE = 0.55

SCOPE = (
    "Frequency-encoded 1D projection of water rods. "
    "A readout gradient turns frequency into position. "
    "ADC means sampled signal points, not a diffusion coefficient. "
    "No slice select, no phase encode, no 180°, and no chemical-shift displacement."
)

SIGN_CONVENTION = (
    "MRzero applies the same rotation to gradients as to B0: phase "
    "exp(-i 2π k·x) with k = ∫ (γ/2π) G dt, so the FFT peaks at -(γ/2π) G x. "
    "The readout plateau is Gx = -|G|, with |G| = BW / ((γ/2π) FOV). "
    "A rod at +x then peaks at f = +(γ/2π)|G| x on fftfreq. "
    "Reconstructed position is x = f_fft / ((γ/2π)|G|). fftfreq is not reversed. "
    "Water's chemical shift is 0 Hz, so every rod's MRzero B0 is 0."
)

PARAMETERS_NOTE = "Positions and PD are prescribed teaching values."


@dataclass(frozen=True)
class Rod:
    name: str
    x_m: float
    pd: float
    t2_s: float = T2_ROD_S
    t1_s: float = T1_PLACEHOLDER_S

    @property
    def x_cm(self) -> float:
        return float(self.x_m) * 100.0


# Main object: inside a 16 cm FOV, not on the FOV edge.
MAIN_RODS: tuple[Rod, ...] = (
    Rod("x_-4cm", -0.04, 1.00),
    Rod("x_0cm", 0.00, 0.70),
    Rod("x_+3cm", 0.03, 0.40),
)
# +10 cm is outside ±8 cm and wraps to +10 − 16 = −6 cm.
ALIAS_RODS: tuple[Rod, ...] = MAIN_RODS + (Rod("x_+10cm", 0.10, 0.85),)
# +6 cm is inside a 16 cm FOV and outside ±4 cm, so it wraps when FOV = 8 cm.
FOV_COMPARE_RODS: tuple[Rod, ...] = (
    Rod("x_0cm", 0.00, 0.70),
    Rod("x_+3cm", 0.03, 0.40),
    Rod("x_+6cm", 0.06, READOUT_PD_COMPARE),
)


def _package_versions() -> dict[str, str]:
    return {
        "MRzeroCore": version("MRzeroCore"),
        "pypulseq": version("pypulseq"),
        "numpy": version("numpy"),
        "torch": version("torch"),
    }


def wrap_fov(x_m: float, fov_m: float) -> float:
    """Fold ``x_m`` into [-FOV/2, FOV/2)."""
    fov_m = float(fov_m)
    half = 0.5 * fov_m
    return float((float(x_m) + half) % fov_m - half)


def readout_gradient_tesla(dwell_s: float, fov_m: float) -> float:
    """Positive |G| from FOV = BW / ((γ/2π) |G|), BW = 1/dwell."""
    return (1.0 / float(dwell_s)) / (GAMMA_BAR_1H_HZ_PER_T * float(fov_m))


def discrete_rod_model(
    time_s: np.ndarray,
    k_per_m: np.ndarray,
    rods: Sequence[Rod],
    *,
    flip_rad: float,
) -> np.ndarray:
    """Sum of rods at pypulseq k(t). Check only; not used for the figures.

    ``time_s`` is seconds after the RF center. ``k_per_m`` is the x-moment
    in cycles/m at each ADC sample. The factor exp(-i 2π k x) is MRzero's
    gradient rotation. The π/2 ADC phase is already absorbed, as in
    ``single_isochromat_model``, so a rod at k = 0 is real and positive.
    """
    time_s = np.asarray(time_s, dtype=np.float64)
    k_per_m = np.asarray(k_per_m, dtype=np.float64)
    total = np.zeros(time_s.shape, dtype=np.complex128)
    for rod in rods:
        envelope = float(rod.pd) * np.sin(float(flip_rad)) * np.exp(-time_s / float(rod.t2_s))
        total += envelope * np.exp(-1j * 2.0 * np.pi * k_per_m * float(rod.x_m))
    return total


def _write_seq(seq, seq_path: Path | None) -> Path:
    own = seq_path is None
    if own:
        handle, name = tempfile.mkstemp(prefix="frequency_encoding_", suffix=".seq")
        os.close(handle)
        seq_path = Path(name)
    seq_path = Path(seq_path)
    seq_path.parent.mkdir(parents=True, exist_ok=True)
    seq.write(str(seq_path))
    return seq_path


def _import_mrseq(seq_path: Path):
    return mr0.Sequence.import_file(
        str(seq_path),
        exact_trajectories=True,
        backend="pulseq_rs",
        samples_offres=1,
        samples_slicesel=1,
        samples_onres=1,
    )


def _adc_from_mrseq(mrseq) -> tuple[np.ndarray, float, float]:
    """ADC times after the RF center, the flip, and the peak |gradient moment|."""
    if len(mrseq) != 1:
        raise RuntimeError(f"expected one excitation, got {len(mrseq)} repetitions")
    rep = mrseq[0]
    local = np.cumsum(rep.event_time.detach().cpu().double().numpy())
    adc = rep.adc_usage.detach().cpu().numpy() > 0
    if not adc.any():
        raise RuntimeError("no ADC samples in imported sequence")
    grad_max = float(rep.gradm.abs().max().detach().cpu())
    if grad_max == 0.0:
        raise RuntimeError("imported readout has no gradient moment")
    time_s = np.ascontiguousarray(local[adc], dtype=np.float64)
    flip_rad = float(rep.pulse.angle.detach().cpu())
    return time_s, flip_rad, grad_max


def _build_phantom(rods: Sequence[Rod]) -> mr0.CustomVoxelPhantom:
    # One voxel per rod. B0 is off-resonance in Hz. Water at 4.70 ppm is 0 Hz.
    return mr0.CustomVoxelPhantom(
        pos=[[float(rod.x_m), 0.0, 0.0] for rod in rods],
        PD=[float(rod.pd) for rod in rods],
        T1=[float(rod.t1_s) for rod in rods],
        T2=[float(rod.t2_s) for rod in rods],
        T2dash=T2DASH_S,
        D=DIFFUSION,
        B0=[0.0 for _ in rods],
        B1=B1,
    )


def _simulate(mrseq, rods: Sequence[Rod]) -> np.ndarray:
    phantom = _build_phantom(rods)
    data = phantom.build()
    data.voxel_pos = data.voxel_pos.float()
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
    samples = np.ascontiguousarray(signal.detach().cpu().numpy().reshape(-1))
    return samples.astype(np.complex128, copy=False)


def peak_near(
    x_m: np.ndarray,
    magnitude: np.ndarray,
    x_expected_m: float,
    half_width_m: float,
) -> tuple[float, float]:
    """Return (x, magnitude) of the strongest sample near ``x_expected_m``."""
    x_m = np.asarray(x_m, dtype=np.float64)
    magnitude = np.asarray(magnitude, dtype=np.float64)
    mask = np.abs(x_m - float(x_expected_m)) <= float(half_width_m)
    if not np.any(mask):
        raise RuntimeError(
            f"no reconstruction sample within {half_width_m} m of {x_expected_m} m"
        )
    idx = np.flatnonzero(mask)
    j = int(idx[int(np.argmax(magnitude[idx]))])
    return float(x_m[j]), float(magnitude[j])


def _rod_records(
    rods: Sequence[Rod],
    x_m: np.ndarray,
    magnitude: np.ndarray,
    freq_hz: np.ndarray,
    *,
    fov_m: float,
    delta_x_m: float,
) -> list[dict]:
    rows = []
    half = 0.45 * float(delta_x_m)
    for rod in rods:
        wrapped = wrap_fov(rod.x_m, fov_m)
        x_hat, height = peak_near(x_m, magnitude, wrapped, half)
        # Frequency bin that belongs to the reconstructed sample.
        j = int(np.argmin(np.abs(x_m - x_hat)))
        rows.append(
            {
                "name": rod.name,
                "x_m": float(rod.x_m),
                "x_cm": rod.x_cm,
                "x_wrapped_m": float(wrapped),
                "x_wrapped_cm": float(wrapped) * 100.0,
                "x_reconstructed_m": x_hat,
                "x_reconstructed_cm": x_hat * 100.0,
                "peak_Hz": float(freq_hz[j]),
                "peak_magnitude": height,
                "PD": float(rod.pd),
                "T2_s": float(rod.t2_s),
                "T1_s": float(rod.t1_s),
                "mrzero_B0_Hz": 0.0,
            }
        )
    return rows


def run_frequency_encode(
    *,
    seed: int = DEMO_SEED,
    rods: Sequence[Rod] = MAIN_RODS,
    n_adc: int = N_ADC,
    dwell_s: float = DWELL_S,
    fov_m: float = FOV_M,
    seq_path: Path | None = None,
) -> dict:
    """Simulate one frequency-encoded projection and FFT it onto x."""
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    rods = tuple(rods)
    seq, meta = frequency_encode_readout(
        n_adc=int(n_adc),
        dwell_s=float(dwell_s),
        fov_m=float(fov_m),
        readout_sign=READOUT_SIGN,
        flip_deg=90.0,
        rf_duration=RF_DURATION_S,
        b0_tesla=B0_TESLA,
        gamma_hz_per_t=GAMMA_BAR_1H_HZ_PER_T,
    )
    kspace = seq.calculate_kspace(output_as_dict=True)
    kx_adc = np.asarray(kspace["k_traj_adc"][0], dtype=np.float64).reshape(-1)
    own = seq_path is None
    path = _write_seq(seq, seq_path)
    try:
        mrseq = _import_mrseq(path)
    finally:
        if own:
            path.unlink(missing_ok=True)
    time_s, flip_rad, grad_max = _adc_from_mrseq(mrseq)
    if time_s.size != int(n_adc):
        raise RuntimeError(f"expected {n_adc} ADC samples, got {time_s.size}")
    samples = _simulate(mrseq, rods)
    if samples.shape != (int(n_adc),):
        raise RuntimeError(f"unexpected signal shape {samples.shape}")
    model = discrete_rod_model(time_s, kx_adc, rods, flip_rad=flip_rad)
    max_abs_error = float(np.max(np.abs(samples - model)))
    freq_hz, spectrum = fft_spectrum(samples, time_s)
    g_abs = float(meta["g_abs_T_per_m"])
    x_m = freq_hz / (GAMMA_BAR_1H_HZ_PER_T * g_abs)
    magnitude = np.abs(spectrum)
    measured_dwell = float(np.median(np.diff(time_s)))
    records = _rod_records(
        rods,
        x_m,
        magnitude,
        freq_hz,
        fov_m=float(fov_m),
        delta_x_m=float(meta["delta_x_m"]),
    )
    return {
        "seed": int(seed),
        "sequence": seq,
        "meta": meta,
        "time_s": time_s,
        "signal": samples,
        "freq_hz": freq_hz,
        "spectrum": spectrum,
        "magnitude": magnitude,
        "x_m": x_m,
        "kx_adc_per_m": kx_adc,
        "measured_dwell_s": measured_dwell,
        "flip_rad": flip_rad,
        "gradient_moment_max_abs": grad_max,
        "max_abs_error": max_abs_error,
        "rods": records,
        "versions": _package_versions(),
        "kspace": kspace,
    }


def _mark_fov(ax, fov_cm: float, *, color: str = "#4C72B0") -> None:
    half = 0.5 * float(fov_cm)
    ax.axvspan(-half, half, color=color, alpha=0.08, zorder=0)
    ax.axvline(-half, color=color, ls="--", lw=0.9, zorder=1)
    ax.axvline(half, color=color, ls="--", lw=0.9, zorder=1)


def _cm(x_m: float) -> str:
    cm = float(x_m) * 100.0
    if abs(cm) < 0.05:
        return "0.0"
    return f"{cm:+.1f}".replace("-", "−")


def _hz(freq: float) -> str:
    value = float(freq)
    if abs(value) < 0.05:
        return "0 Hz"
    if abs(value - round(value)) < 0.05:
        text = f"{value:+.0f} Hz"
    else:
        text = f"{value:+.1f} Hz"
    return text.replace("-", "−")


def render_f1_sequence(path: Path, result: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    seq = result["sequence"]
    meta = result["meta"]
    gamma = float(meta["gamma_hz_per_t"])
    wave, _tfp_ex, _tfp_ref, _t_adc, _fp_adc = seq.waveforms_and_times()
    gx = np.asarray(wave[0], dtype=np.float64)
    t_g_ms = gx[0] * 1e3
    g_mt = gx[1] / gamma * 1e3

    kspace = result["kspace"]
    t_k_ms = np.asarray(kspace["t_ktraj"], dtype=np.float64).reshape(-1) * 1e3
    kx = np.asarray(kspace["k_traj"][0], dtype=np.float64).reshape(-1)
    t_adc_ms = np.asarray(kspace["t_adc"], dtype=np.float64).reshape(-1) * 1e3
    kx_adc = np.asarray(kspace["k_traj_adc"][0], dtype=np.float64).reshape(-1)

    keys = list(seq.block_events)
    durations = [float(pp.calc_duration(seq.get_block(key))) for key in keys]
    edges = np.cumsum([0.0, *durations])
    t_end_ms = float(edges[-1]) * 1e3

    plt.close("all")
    fig, axes = plt.subplots(4, 1, figsize=(9.6, 7.8), dpi=120, sharex=True)

    ax = axes[0]
    rf0 = float(meta["rf_delay_s"]) * 1e3
    rf1 = (float(meta["rf_delay_s"]) + float(meta["rf_duration_s"])) * 1e3
    ax.fill_between([rf0, rf1], [0.0, 0.0], [1.0, 1.0], color="#4C72B0", zorder=2)
    ax.plot([rf0, rf0, rf1, rf1], [0.0, 1.0, 1.0, 0.0], color="#4C72B0", lw=1.2)
    ax.set_ylim(-0.15, 1.55)
    ax.set_yticks([0.0, 1.0])
    ax.set_yticklabels(["0", "90°"])
    ax.set_ylabel("RF")
    ax.text(rf1 + 0.08, 1.02, "200 µs", fontsize=8, color="#4C72B0", va="bottom")

    ax = axes[1]
    ax.axhline(0.0, color="#b0b0b0", lw=0.8, zorder=0)
    ax.plot(t_g_ms, g_mt, color="#C44E52", lw=1.5)
    pre_mT = float(meta["prephaser_amplitude_Hz_per_m"]) / gamma * 1e3
    read_mT = float(meta["readout_amplitude_Hz_per_m"]) / gamma * 1e3
    pre_mid = 0.5 * (edges[1] + edges[2]) * 1e3
    read_mid = 0.5 * (edges[2] + edges[3]) * 1e3
    ax.text(pre_mid, pre_mT + 0.55, "prephaser", ha="center", va="bottom", fontsize=8, color="#C44E52")
    ax.text(read_mid, read_mT + 1.15, "readout", ha="center", va="bottom", fontsize=8, color="#C44E52")
    ax.set_ylabel(r"$G_x$ (mT/m)")
    y_pad = max(abs(pre_mT), abs(read_mT)) * 0.35
    ax.set_ylim(min(read_mT, 0.0) - y_pad, max(pre_mT, 0.0) + y_pad)
    ax.text(
        0.01,
        0.04,
        "prephaser area = −½ readout area",
        transform=ax.transAxes,
        fontsize=8,
        color="#333333",
    )

    ax = axes[2]
    ax.vlines(t_adc_ms, 0.0, 1.0, color="#55A868", lw=0.7)
    ax.set_ylim(-0.15, 1.55)
    ax.set_yticks([])
    ax.set_ylabel("ADC")
    dwell_us = float(meta["dwell_s"]) * 1e6
    ax.text(
        0.01,
        0.72,
        f"N = {meta['n_adc']},  dwell = {dwell_us:.0f} µs,  on the plateau",
        transform=ax.transAxes,
        fontsize=8,
        color="#2a7a3a",
    )

    ax = axes[3]
    ax.axhline(0.0, color="#b0b0b0", lw=0.8, zorder=0)
    ax.plot(t_k_ms, kx, color="#222222", lw=1.2, label=r"$k_x(t)$")
    ax.plot(t_adc_ms, kx_adc, color="#55A868", ls="none", marker=".", ms=3.0, label="ADC samples")
    mid_ms = 0.5 * (float(t_adc_ms[len(t_adc_ms) // 2 - 1]) + float(t_adc_ms[len(t_adc_ms) // 2]))
    ax.plot([mid_ms], [0.0], marker="*", color="#222222", ms=11, zorder=4)
    ax.annotate(
        r"echo, $k_x = 0$",
        xy=(mid_ms, 0.0),
        xytext=(mid_ms + 0.25, float(np.max(np.abs(kx_adc))) * 0.45),
        fontsize=8,
        arrowprops=dict(arrowstyle="->", color="#222222", lw=0.8),
    )
    ax.set_ylabel(r"$k_x$ (1/m)")
    ax.set_xlabel("Time from sequence start (ms)")
    ax.legend(frameon=False, loc="lower left", fontsize=8)
    ax.set_xlim(-0.05, t_end_ms + 0.08)

    fig.suptitle("F1  Frequency-encoding readout", fontsize=12)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.97))
    fig.savefig(path, dpi=120)
    plt.close(fig)


def render_f2_frequency_to_position(path: Path, result: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = result["meta"]
    fov_cm = float(meta["fov_m"]) * 100.0
    g_mt = float(meta["g_abs_mT_per_m"])
    x_cm = np.asarray(result["x_m"]) * 100.0
    mag = np.asarray(result["magnitude"])
    rods = result["rods"]

    plt.close("all")
    fig, axes = plt.subplots(2, 1, figsize=(9.4, 6.8), dpi=120, sharex=True)
    ax = axes[0]
    _mark_fov(ax, fov_cm)
    xs = [float(rod["x_cm"]) for rod in rods]
    pds = [float(rod["PD"]) for rod in rods]
    stem = ax.stem(xs, pds, linefmt="#4C72B0", markerfmt="o", basefmt=" ")
    stem.markerline.set_color("#4C72B0")
    stem.stemlines.set_color("#4C72B0")
    for rod, ha, dx in zip(rods, ("right", "left", "left"), (-0.15, 0.15, 0.15)):
        freq = GAMMA_BAR_1H_HZ_PER_T * float(meta["g_abs_T_per_m"]) * float(rod["x_m"])
        ax.text(
            float(rod["x_cm"]) + dx,
            float(rod["PD"]) + 0.06,
            f"{_cm(rod['x_m'])} cm\n{_hz(freq)}",
            ha=ha,
            va="bottom",
            fontsize=8,
            color="#333333",
        )
    ax.set_ylim(0.0, 1.55)
    ax.set_ylabel("Prescribed PD")
    ax.set_title(rf"Object    $f = (\gamma/2\pi)\,|G|\,x$,   $|G| = {g_mt:.4f}$ mT/m")
    ax.text(0.01, 0.92, f"FOV = {fov_cm:.0f} cm", transform=ax.transAxes, fontsize=8, color="#4C72B0")

    ax = axes[1]
    _mark_fov(ax, fov_cm)
    ax.plot(x_cm, mag, color="#222222", lw=1.2)
    ax.set_ylim(0.0, float(np.max(mag)) * 1.28)
    for rod in rods:
        x_hat_cm = float(rod["x_reconstructed_cm"])
        height = float(rod["peak_magnitude"])
        ax.annotate(
            f"{_cm(rod['x_m'])} cm",
            xy=(x_hat_cm, height),
            xytext=(x_hat_cm, height + float(np.max(mag)) * 0.08),
            ha="center",
            va="bottom",
            fontsize=8,
            color="#333333",
            arrowprops=dict(arrowstyle="-", color="#888888", lw=0.6),
        )
    ax.set_xlim(-fov_cm / 2.0 - 1.2, fov_cm / 2.0 + 1.2)
    ax.set_xlabel("Position (cm)")
    ax.set_ylabel("|FFT(simulated ADC)|")
    ax.set_title(f"Reconstructed projection, FOV = {fov_cm:.0f} cm")
    ax.text(
        0.01,
        0.06,
        r"plateau $G_x = -|G|$;  $x = f_{\mathrm{fft}} / ((\gamma/2\pi)|G|)$",
        transform=ax.transAxes,
        fontsize=8,
        color="#333333",
    )
    pixel_hz = float(meta["pixel_bandwidth_hz"])
    ax.text(
        0.99,
        0.90,
        f"pixel bandwidth {pixel_hz:.3f} Hz",
        transform=ax.transAxes,
        ha="right",
        fontsize=8,
        color="#333333",
    )
    fig.suptitle("F2  Frequency becomes position", fontsize=12)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    fig.savefig(path, dpi=120)
    plt.close(fig)


def render_f3_kspace(path: Path, result: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = result["meta"]
    fov_cm = float(meta["fov_m"]) * 100.0
    sig = np.asarray(result["signal"])
    kx = np.asarray(result["kx_adc_per_m"])
    x_cm = np.asarray(result["x_m"]) * 100.0
    mag = np.asarray(result["magnitude"])

    plt.close("all")
    fig, axes = plt.subplots(2, 1, figsize=(9.4, 6.8), dpi=120)
    ax = axes[0]
    ax.axhline(0.0, color="#b0b0b0", lw=0.8, zorder=0)
    ax.axvline(0.0, color="#888888", lw=0.8, ls=":", zorder=0)
    ax.plot(kx, np.real(sig), color="#4C72B0", lw=1.05, label="real")
    ax.plot(kx, np.imag(sig), color="#C44E52", lw=1.05, label="imaginary")
    peak_k = float(np.max(np.abs(sig)))
    ax.set_ylim(-peak_k * 1.25, peak_k * 1.55)
    ax.set_xlabel(r"$k_x$ (1/m)")
    ax.set_ylabel("Simulated ADC")
    ax.set_title(r"1D k-space along the readout  ($k_x = 0$ at mid-ADC)")
    ax.legend(frameon=False, ncol=2, loc="upper right")
    ax.text(
        0.01,
        0.06,
        "prephaser centers the echo",
        transform=ax.transAxes,
        fontsize=8,
        color="#333333",
        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9),
    )

    ax = axes[1]
    _mark_fov(ax, fov_cm)
    ax.plot(x_cm, mag, color="#222222", lw=1.2)
    ax.set_ylim(0.0, float(np.max(mag)) * 1.32)
    offsets = {"x_-4cm": -0.35, "x_0cm": 0.35, "x_+3cm": 0.35}
    has = {"x_-4cm": "right", "x_0cm": "left", "x_+3cm": "left"}
    for rod in result["rods"]:
        ax.annotate(
            f"{_cm(rod['x_m'])} cm",
            xy=(float(rod["x_reconstructed_cm"]), float(rod["peak_magnitude"])),
            xytext=(
                float(rod["x_reconstructed_cm"]) + offsets.get(rod["name"], 0.2),
                float(rod["peak_magnitude"]) + float(np.max(mag)) * 0.10,
            ),
            fontsize=8,
            ha=has.get(rod["name"], "left"),
            va="bottom",
            arrowprops=dict(arrowstyle="->", color="#555555", lw=0.7),
            color="#333333",
        )
    ax.set_xlim(-fov_cm / 2.0 - 1.0, fov_cm / 2.0 + 1.0)
    ax.set_xlabel("Position (cm)")
    ax.set_ylabel("|FFT(simulated ADC)|")
    ax.set_title(f"FFT projection, FOV = {fov_cm:.0f} cm, rods at −4, 0, +3 cm")
    ax.text(
        0.99,
        0.90,
        "no apodization, no zero-fill",
        transform=ax.transAxes,
        ha="right",
        fontsize=8,
        color="#333333",
    )
    fig.suptitle("F3  k-space line and its projection", fontsize=12)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    fig.savefig(path, dpi=120)
    plt.close(fig)


def render_f4_fov(path: Path, wide: dict, narrow: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.close("all")
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.8), dpi=120, sharey=True)
    panels = (
        (axes[0], wide, "dwell 20 µs"),
        (axes[1], narrow, "dwell 40 µs"),
    )
    peak = max(float(np.max(wide["magnitude"])), float(np.max(narrow["magnitude"])))
    for ax, result, dwell_label in panels:
        meta = result["meta"]
        fov_cm = float(meta["fov_m"]) * 100.0
        x_cm = np.asarray(result["x_m"]) * 100.0
        mag = np.asarray(result["magnitude"])
        ax.plot(x_cm, mag, color="#222222", lw=1.15)
        _mark_fov(ax, fov_cm)
        ax.set_xlim(-9.2, 9.2)
        ax.set_ylim(0.0, peak * 1.38)
        pixel_hz = float(meta["pixel_bandwidth_hz"])
        bw_khz = float(meta["bandwidth_hz"]) / 1e3
        ax.set_title(f"{dwell_label}\nFOV = {fov_cm:.0f} cm,  {pixel_hz:.3f} Hz/pixel")
        ax.set_xlabel("Position (cm)")
        ax.text(
            0.02,
            0.95,
            f"BW = {bw_khz:.0f} kHz\nN = {meta['n_adc']}",
            transform=ax.transAxes,
            fontsize=8,
            va="top",
            color="#333333",
        )
        for rod in result["rods"]:
            true_cm = float(rod["x_cm"])
            hat_cm = float(rod["x_reconstructed_cm"])
            height = float(rod["peak_magnitude"])
            outside = abs(true_cm - hat_cm) > 0.2
            if outside:
                ax.axvline(true_cm, color="#C44E52", ls=":", lw=0.9)
                ax.annotate(
                    f"{true_cm:+.1f} cm wraps to\n{hat_cm:+.1f} cm".replace("-", "−"),
                    xy=(hat_cm, height * 0.72),
                    xytext=(-8.6, peak * 0.58),
                    fontsize=8,
                    color="#C44E52",
                    va="center",
                    arrowprops=dict(arrowstyle="->", color="#C44E52", lw=1.0),
                )
            else:
                ax.text(
                    hat_cm,
                    height + peak * 0.04,
                    f"{_cm(hat_cm / 100.0)} cm",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    color="#333333",
                )
        ax.text(
            0.02,
            0.08,
            f"FOV = {fov_cm:.0f} cm",
            transform=ax.transAxes,
            ha="left",
            fontsize=8,
            color="#4C72B0",
        )
    axes[0].set_ylabel("|FFT(simulated ADC)|")
    g_mt = float(wide["meta"]["g_abs_mT_per_m"])
    fig.suptitle(
        rf"F4  Same $|G| = {g_mt:.4f}$ mT/m"
        "\n"
        r"FOV = BW / $((\gamma/2\pi)|G|)$,    pixel bandwidth = BW / N",
        fontsize=12,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.86))
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def render_f5_alias(path: Path, result: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = result["meta"]
    fov_cm = float(meta["fov_m"]) * 100.0
    x_cm = np.asarray(result["x_m"]) * 100.0
    mag = np.asarray(result["magnitude"])
    rods = result["rods"]
    extra = next(rod for rod in rods if rod["name"] == "x_+10cm")
    true_cm = float(extra["x_cm"])
    wrap_cm = float(extra["x_reconstructed_cm"])

    plt.close("all")
    fig, axes = plt.subplots(2, 1, figsize=(9.6, 6.9), dpi=120, sharex=True)
    ax = axes[0]
    _mark_fov(ax, fov_cm)
    xs = [float(rod["x_cm"]) for rod in rods]
    pds = [float(rod["PD"]) for rod in rods]
    stem = ax.stem(xs, pds, linefmt="#4C72B0", markerfmt="o", basefmt=" ")
    stem.markerline.set_color("#4C72B0")
    stem.stemlines.set_color("#4C72B0")
    for rod in rods:
        ax.text(
            float(rod["x_cm"]),
            float(rod["PD"]) + 0.05,
            f"{_cm(rod['x_m'])} cm",
            ha="center",
            va="bottom",
            fontsize=8,
            color="#333333",
        )
    ax.annotate(
        "",
        xy=(wrap_cm, 1.28),
        xytext=(true_cm, 1.28),
        arrowprops=dict(arrowstyle="->", color="#C44E52", lw=1.15),
    )
    ax.text(
        0.5 * (true_cm + wrap_cm),
        1.34,
        f"{_cm(extra['x_m'])} cm wraps to {_cm(extra['x_reconstructed_m'])} cm",
        ha="center",
        va="bottom",
        fontsize=8,
        color="#C44E52",
    )
    ax.set_ylim(0.0, 1.85)
    ax.set_ylabel("Prescribed PD")
    ax.set_title(f"Object, one rod outside the FOV ({fov_cm:.0f} cm)")
    ax.text(0.01, 0.90, f"FOV = {fov_cm:.0f} cm", transform=ax.transAxes, fontsize=8, color="#4C72B0")

    ax = axes[1]
    _mark_fov(ax, fov_cm)
    ax.plot(x_cm, mag, color="#222222", lw=1.2)
    ax.axvline(true_cm, color="#C44E52", ls=":", lw=0.9)
    peak = float(np.max(mag))
    ax.set_ylim(0.0, peak * 1.32)
    for rod in rods:
        hat = float(rod["x_reconstructed_cm"])
        height = float(rod["peak_magnitude"])
        if rod["name"] == "x_+10cm":
            continue
        if rod["name"] == "x_-4cm":
            label_x, label_ha = hat + 0.25, "left"
        else:
            label_x, label_ha = hat, "center"
        ax.text(
            label_x,
            height + peak * 0.045,
            f"{_cm(rod['x_m'])} cm",
            ha=label_ha,
            va="bottom",
            fontsize=8,
            color="#333333",
        )
    ax.text(
        wrap_cm - 0.25,
        float(extra["peak_magnitude"]) + peak * 0.045,
        f"{_cm(extra['x_reconstructed_m'])} cm",
        ha="right",
        va="bottom",
        fontsize=8,
        color="#C44E52",
    )
    ax.text(
        true_cm,
        peak * 0.90,
        f"{_cm(extra['x_m'])} cm",
        ha="center",
        va="top",
        fontsize=8,
        color="#C44E52",
    )
    ax.text(
        6.4,
        peak * 0.52,
        f"{_cm(extra['x_m'])} cm wraps to\n{_cm(extra['x_reconstructed_m'])} cm",
        ha="center",
        va="center",
        fontsize=8,
        color="#C44E52",
    )
    ax.set_xlim(-11.0, 12.0)
    ax.set_xlabel("Position (cm)")
    ax.set_ylabel("|FFT(simulated ADC)|")
    ax.set_title(f"FFT projection, FOV = {fov_cm:.0f} cm")
    fig.suptitle("F5  Spatial aliasing", fontsize=12)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _acquisition_summary(result: dict) -> dict:
    meta = result["meta"]
    return {
        "dwell_s": meta["dwell_s"],
        "measured_dwell_s": result["measured_dwell_s"],
        "n_adc": meta["n_adc"],
        "fov_m": meta["fov_m"],
        "bandwidth_hz": meta["bandwidth_hz"],
        "pixel_bandwidth_hz": meta["pixel_bandwidth_hz"],
        "delta_x_m": meta["delta_x_m"],
        "g_abs_T_per_m": meta["g_abs_T_per_m"],
        "g_abs_mT_per_m": meta["g_abs_mT_per_m"],
        "readout_amplitude_Hz_per_m": meta["readout_amplitude_Hz_per_m"],
        "readout_area_per_m": meta["readout_area_per_m"],
        "prephaser_area_per_m": meta["prephaser_area_per_m"],
        "prephaser_over_readout_area": meta["prephaser_area_per_m"] / meta["readout_area_per_m"],
        "kx_mid_adc_per_m": meta["kx_mid_adc_per_m"],
        "max_abs_model_error": result["max_abs_error"],
        "gradient_moment_max_abs": result["gradient_moment_max_abs"],
        "rods": result["rods"],
    }


def teaching_document(bundle: dict) -> dict:
    main = bundle["main"]
    meta = main["meta"]
    alias = bundle["alias"]
    wide = bundle["fov_wide"]
    narrow = bundle["fov_narrow"]
    extra = next(rod for rod in alias["rods"] if rod["name"] == "x_+10cm")
    outside = next(rod for rod in narrow["rods"] if rod["name"] == "x_+6cm")
    return {
        "method": "frequency_encoding_1d_projection_mrzero_fft",
        "scope": SCOPE,
        "claim": (
            "Plotted projections are NumPy FFTs of MRzero isochromat_sim ADC "
            "samples from a pypulseq frequency-encoding sequence. The discrete-rod "
            "sum along the pypulseq k-space trajectory is a check only and is not drawn."
        ),
        "title_zh": "频率编码：一维投影、视野和空间混叠",
        "seed": int(main["seed"]),
        "packages": main["versions"],
        "parameters_note": PARAMETERS_NOTE,
        "sign_convention": SIGN_CONVENTION,
        "simulation": {
            "engine": "MRzeroCore.isochromat_sim",
            "B0_tesla": B0_TESLA,
            "gamma_bar_1H_Hz_per_T": GAMMA_BAR_1H_HZ_PER_T,
            "f0_Hz": F0_HZ,
            "water_ppm": WATER_PPM,
            "mrzero_B0_Hz": 0.0,
            "spin_count": SPIN_COUNT,
            "T2dash_s": T2DASH_S,
            "perfect_spoiling": False,
            "noise": "none",
            "samples_onres": 1,
            "exact_trajectories": True,
            "backend": "pulseq_rs",
            "readout_sign": READOUT_SIGN,
            "T1_note": "T1=1.0 s is a placeholder; the excitation starts from thermal equilibrium.",
            "chemical_shift": "All rods are water at 4.70 ppm = 0 Hz.",
        },
        "gradient": {
            "formula": "FOV = BW / ((gamma/2pi) |G|), BW = 1/dwell, pixel bandwidth = BW / N",
            "g_abs_T_per_m": meta["g_abs_T_per_m"],
            "g_abs_mT_per_m": meta["g_abs_mT_per_m"],
            "readout_amplitude_Hz_per_m": meta["readout_amplitude_Hz_per_m"],
            "readout_area_per_m": meta["readout_area_per_m"],
            "prephaser_area_per_m": meta["prephaser_area_per_m"],
            "prephaser_amplitude_Hz_per_m": meta["prephaser_amplitude_Hz_per_m"],
            "readout_rise_s": meta["readout_rise_s"],
            "readout_flat_s": meta["readout_flat_s"],
            "readout_fall_s": meta["readout_fall_s"],
            "prephaser_rise_s": meta["prephaser_rise_s"],
            "prephaser_flat_s": meta["prephaser_flat_s"],
            "prephaser_fall_s": meta["prephaser_fall_s"],
            "rf_duration_s": meta["rf_duration_s"],
            "rf_delay_s": meta["rf_delay_s"],
            "rf_flip_deg": meta["rf_flip_deg"],
            "adc_delay_s": meta["adc_delay_s"],
            "kx_adc_first_per_m": meta["kx_adc_first_per_m"],
            "kx_adc_last_per_m": meta["kx_adc_last_per_m"],
            "kx_mid_adc_per_m": meta["kx_mid_adc_per_m"],
        },
        "fft": {
            "apodization": "none",
            "zero_filling": "none",
            "phase_correction": "none",
            "time_origin": "MRzero instantaneous RF center (samples_onres=1)",
            "position_axis": "x = f_fft / ((gamma/2pi) |G|), plateau Gx = -|G|",
            "peak_convention": (
                "FFT peak of exp(-i 2π B0 t) is at -B0 on fftfreq. "
                "Gradient phase uses that same rotation."
            ),
        },
        "main_fov": _acquisition_summary(main),
        "spatial_alias": {
            "true_x_m": extra["x_m"],
            "true_x_cm": extra["x_cm"],
            "fov_m": meta["fov_m"],
            "wrapped_x_m": extra["x_wrapped_m"],
            "wrapped_x_cm": extra["x_wrapped_cm"],
            "reconstructed_x_m": extra["x_reconstructed_m"],
            "wrap_arithmetic": "+10.0 cm - 16 cm = -6.0 cm",
            "acquisition": _acquisition_summary(alias),
        },
        "fov_compare": {
            "g_fixed_T_per_m": meta["g_abs_T_per_m"],
            "formula": "FOV = BW / ((gamma/2pi) |G|), pixel bandwidth = BW / N",
            "dwell_20us": _acquisition_summary(wide),
            "dwell_40us": _acquisition_summary(narrow),
            "narrow_wrap": {
                "true_x_m": outside["x_m"],
                "true_x_cm": outside["x_cm"],
                "wrapped_x_m": outside["x_wrapped_m"],
                "wrapped_x_cm": outside["x_wrapped_cm"],
                "reconstructed_x_m": outside["x_reconstructed_m"],
                "wrap_arithmetic": "+6.0 cm - 8 cm = -2.0 cm",
            },
        },
        "figures": bundle["figure_names"],
    }


def write_json(path: Path, document: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=2) + "\n")


def run_all_figures(*, seed: int = DEMO_SEED, out_dir: Path) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    main = run_frequency_encode(seed=seed, rods=MAIN_RODS, dwell_s=DWELL_S, fov_m=FOV_M)
    render_f1_sequence(out_dir / "frequency_encoding_sequence.png", main)
    render_f2_frequency_to_position(out_dir / "frequency_encoding_freq_to_position.png", main)
    render_f3_kspace(out_dir / "frequency_encoding_kspace.png", main)

    wide = run_frequency_encode(
        seed=seed, rods=FOV_COMPARE_RODS, dwell_s=DWELL_S, fov_m=FOV_M
    )
    narrow = run_frequency_encode(
        seed=seed, rods=FOV_COMPARE_RODS, dwell_s=DWELL_NARROW_S, fov_m=FOV_NARROW_M
    )
    render_f4_fov(out_dir / "frequency_encoding_fov_pixel_bw.png", wide, narrow)

    alias = run_frequency_encode(seed=seed, rods=ALIAS_RODS, dwell_s=DWELL_S, fov_m=FOV_M)
    render_f5_alias(out_dir / "frequency_encoding_spatial_alias.png", alias)

    figure_names = [
        "frequency_encoding_sequence.png",
        "frequency_encoding_freq_to_position.png",
        "frequency_encoding_kspace.png",
        "frequency_encoding_fov_pixel_bw.png",
        "frequency_encoding_spatial_alias.png",
    ]
    bundle = {
        "main": main,
        "fov_wide": wide,
        "fov_narrow": narrow,
        "alias": alias,
        "figure_names": figure_names,
    }
    write_json(out_dir / "frequency_encoding.json", teaching_document(bundle))
    return bundle
