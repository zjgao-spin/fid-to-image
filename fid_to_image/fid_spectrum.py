"""Multi-isochromat pulse-acquire FID and spectrum.

pypulseq builds the sequence; MRzero-Core ``isochromat_sim`` returns the ADC
samples. Spectra are NumPy FFTs of those samples. Analytical singlets are a
check only and are never used to draw the figures.

Cho is omitted at 3 T because Cr and Cho (~3.22 ppm) are only about 24 Hz
apart and would look like a fake clinical brain spectrum. PD and T2 are the
prescribed values in ``TEACHING_PEAKS``.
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
import torch
from matplotlib.patches import FancyBboxPatch

from fid_to_image.model import single_isochromat_model
from fid_to_image.sequences import (
    free_induction_decay,
    pulse_acquire,
    pulse_acquire_spin_echo,
)

DEMO_SEED = 42
B0_TESLA = 3.0
GAMMA_BAR_1H_HZ_PER_T = 42_576_000.0  # γ/(2π); pypulseq 1.5.0.post2 Opts.gamma
WATER_PPM = 4.70
F0_HZ = GAMMA_BAR_1H_HZ_PER_T * B0_TESLA  # 127.728 MHz
RF_DURATION_S = 200e-6
T1_PLACEHOLDER_S = 1.0
T2DASH_S = 1.0e6
DIFFUSION = 0.0
B1 = 1.0
SPIN_COUNT = 1
FRESH_SIGNAL_ATOL = 5e-4

# Set A (default main figures): dwell 0.5 ms, N=512, SW=±1000 Hz, T_acq=256 ms
SET_A_DWELL_S = 0.5e-3
SET_A_N_ADC = 512
SET_A_ADC_DURATION_S = SET_A_DWELL_S * SET_A_N_ADC  # 0.256 s

SW_COMPARE = (
    {"label": "SW = ±1000 Hz", "dwell_s": 0.5e-3, "n_adc": 512, "nyquist_hz": 1000.0},
    {"label": "SW = ±500 Hz", "dwell_s": 1.0e-3, "n_adc": 256, "nyquist_hz": 500.0},
    {"label": "SW = ±250 Hz (aliasing)", "dwell_s": 2.0e-3, "n_adc": 128, "nyquist_hz": 250.0},
)

ACQ_DELAYS_S = (0.5e-3, 5.0e-3, 20.0e-3)
FLIP_ANGLES_DEG = (30.0, 60.0, 90.0)
SPIN_ECHO_TES_S = (20e-3, 40e-3, 80e-3)
SE_N_ADC = 64
SE_ADC_DURATION_S = 8e-3

SCOPE = (
    "Multi-isochromat pulse-acquire FID and FFT spectrum. "
    "ADC means sampled signal points, not a diffusion coefficient. "
    "No spatial encoding, no reconstruction, and no quantitative fit."
)


@dataclass(frozen=True)
class Peak:
    name: str
    ppm: float
    pd: float
    t2_s: float
    t1_s: float = T1_PLACEHOLDER_S

    @property
    def chemical_shift_hz(self) -> float:
        """Signed offset from water (MRS display): (ppm − water_ppm)·f0."""
        return (float(self.ppm) - WATER_PPM) * GAMMA_BAR_1H_HZ_PER_T * B0_TESLA * 1e-6

    @property
    def mrzero_b0_hz(self) -> float:
        """MRzero per-voxel B0 so the FFT peak lands at chemical_shift_hz.

        Repository receiver convention: ``exp(-i 2π B0 t)`` peaks at ``−B0`` on
        the ``fftfreq`` axis. Setting ``B0 = −Δf`` places the line at Δf.
        """
        return -self.chemical_shift_hz


# Locked Sunny table. Cho omitted on purpose (Cr–Cho too close at 3 T).
TEACHING_PEAKS: tuple[Peak, ...] = (
    Peak("water", 4.70, 1.00, 0.150),
    Peak("lipid_CH2", 1.30, 0.25, 0.080),
    Peak("NAA", 2.01, 0.12, 0.200),
    Peak("Cr", 3.03, 0.08, 0.150),
)

CHO_OMISSION_NOTE = (
    "Choline (~3.22 ppm) is omitted: at 3 T, Cr–Cho are too close for a clean "
    "teaching multiplet and would look like a fake clinical brain spectrum."
)


def _package_versions() -> dict[str, str]:
    return {
        "MRzeroCore": version("MRzeroCore"),
        "pypulseq": version("pypulseq"),
        "numpy": version("numpy"),
        "torch": version("torch"),
    }


def _block_counts(seq) -> dict[str, int]:
    events = seq.block_events
    keys = list(events.keys()) if isinstance(events, dict) else list(events)
    n_rf = n_adc = n_grad = 0
    for key in keys:
        block = seq.get_block(key)
        if block.rf is not None:
            n_rf += 1
        if block.adc is not None:
            n_adc += 1
        if block.gx is not None or block.gy is not None or block.gz is not None:
            n_grad += 1
    return {
        "n_blocks": len(keys),
        "n_rf": n_rf,
        "n_adc_blocks": n_adc,
        "n_gradient_blocks": n_grad,
    }


def ppm_to_chemical_shift_hz(ppm: float, *, b0_tesla: float = B0_TESLA, water_ppm: float = WATER_PPM) -> float:
    return (float(ppm) - float(water_ppm)) * GAMMA_BAR_1H_HZ_PER_T * float(b0_tesla) * 1e-6


def fft_spectrum(signal: np.ndarray, time_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """FFT of simulator ADC samples. Peak of exp(-i 2π B0 t) is at −B0 Hz."""
    signal = np.asarray(signal, dtype=np.complex128).reshape(-1)
    time_s = np.asarray(time_s, dtype=np.float64).reshape(-1)
    dwell = float(np.median(np.diff(time_s)))
    freq_hz = np.fft.fftshift(np.fft.fftfreq(signal.size, d=dwell))
    spectrum = np.fft.fftshift(np.fft.fft(signal))
    return freq_hz, spectrum


def multi_isochromat_model(time_s: np.ndarray, peaks: Sequence[Peak], *, flip_rad: float) -> np.ndarray:
    """Sum of ``single_isochromat_model`` over peaks (check only, not for plotting)."""
    time_s = np.asarray(time_s, dtype=np.float64)
    total = np.zeros(time_s.shape, dtype=np.complex128)
    for peak in peaks:
        total += single_isochromat_model(
            time_s,
            pd=peak.pd,
            flip_rad=flip_rad,
            t2_s=peak.t2_s,
            b0_hz=peak.mrzero_b0_hz,
        )
    return total


def _write_seq(seq, seq_path: Path | None) -> Path:
    own = seq_path is None
    if own:
        handle, name = tempfile.mkstemp(prefix="fid_spectrum_", suffix=".seq")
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


def _adc_from_mrseq(mrseq) -> tuple[np.ndarray, float, dict]:
    """Collect ADC times relative to the first RF center and the excitation flip."""
    if len(mrseq) < 1:
        raise RuntimeError("empty MRzero sequence")
    abs_t = 0.0
    time_chunks: list[np.ndarray] = []
    flips: list[float] = []
    grad_max = 0.0
    for rep in mrseq:
        ev = rep.event_time.detach().cpu().double().numpy()
        local = np.cumsum(ev)
        adc = rep.adc_usage.detach().cpu().numpy() > 0
        grad_max = max(grad_max, float(rep.gradm.abs().max().detach().cpu()))
        flips.append(float(rep.pulse.angle.detach().cpu()))
        if adc.any():
            time_chunks.append(abs_t + local[adc])
        abs_t += float(local[-1])
    if not time_chunks:
        raise RuntimeError("no ADC samples in imported sequence")
    if grad_max != 0.0:
        raise RuntimeError("pulse-acquire readout must not carry a gradient moment")
    time_s = np.ascontiguousarray(np.concatenate(time_chunks), dtype=np.float64)
    # Times are already relative to the start of the first MRzero repetition,
    # whose RF is the instantaneous excitation center for samples_onres=1.
    flip_rad = float(flips[0])
    meta = {
        "n_repetitions": len(mrseq),
        "flip_rad": flip_rad,
        "pulse_angles_rad": flips,
        "gradient_moment_max_abs": grad_max,
    }
    return time_s, flip_rad, meta


def _build_phantom(peaks: Sequence[Peak]) -> mr0.CustomVoxelPhantom:
    n = len(peaks)
    # Colocated voxels: one isochromat per chemical-shift singlet.
    pos = [[0.0, 0.0, 0.0] for _ in range(n)]
    return mr0.CustomVoxelPhantom(
        pos=pos,
        PD=[float(p.pd) for p in peaks],
        T1=[float(p.t1_s) for p in peaks],
        T2=[float(p.t2_s) for p in peaks],
        T2dash=T2DASH_S,
        D=DIFFUSION,
        B0=[float(p.mrzero_b0_hz) for p in peaks],
        B1=B1,
    )


def _simulate(mrseq, peaks: Sequence[Peak]) -> np.ndarray:
    phantom = _build_phantom(peaks)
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


def run_pulse_acquire(
    *,
    seed: int = DEMO_SEED,
    flip_deg: float = 90.0,
    n_adc: int = SET_A_N_ADC,
    adc_duration: float = SET_A_ADC_DURATION_S,
    acq_delay: float = 0.0,
    peaks: Sequence[Peak] = TEACHING_PEAKS,
    seq_path: Path | None = None,
    use_free_induction_decay: bool | None = None,
) -> dict:
    """Simulate a multi-peak pulse-acquire FID (no 180°)."""
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    peaks = tuple(peaks)
    if use_free_induction_decay is None:
        use_free_induction_decay = float(acq_delay) == 0.0
    if use_free_induction_decay and float(acq_delay) != 0.0:
        raise ValueError("free_induction_decay path cannot carry an acquisition delay")
    if use_free_induction_decay:
        seq = free_induction_decay(
            flip_deg=float(flip_deg),
            n_adc=int(n_adc),
            adc_duration=float(adc_duration),
            rf_duration=RF_DURATION_S,
        )
        builder = "fid_to_image.sequences.free_induction_decay"
    else:
        seq = pulse_acquire(
            flip_deg=float(flip_deg),
            n_adc=int(n_adc),
            adc_duration=float(adc_duration),
            rf_duration=RF_DURATION_S,
            acq_delay=float(acq_delay),
            b0_tesla=B0_TESLA,
        )
        builder = "fid_to_image.sequences.pulse_acquire"
    timing_ok, timing_errors = seq.check_timing()
    if not timing_ok:
        raise RuntimeError(f"pulse-acquire timing failed: {timing_errors[:3]}")
    counts = _block_counts(seq)
    own = seq_path is None
    path = _write_seq(seq, seq_path)
    try:
        mrseq = _import_mrseq(path)
    finally:
        if own:
            path.unlink(missing_ok=True)
    time_s, flip_rad, meta = _adc_from_mrseq(mrseq)
    if time_s.size != int(n_adc):
        raise RuntimeError(f"expected {n_adc} ADC samples, got {time_s.size}")
    samples = _simulate(mrseq, peaks)
    if samples.shape != (int(n_adc),):
        raise RuntimeError(f"unexpected signal shape {samples.shape}")
    # Model check uses time after RF center. For delayed ADC, MRzero times still
    # start at the excitation center of the first repetition.
    model = multi_isochromat_model(time_s, peaks, flip_rad=flip_rad)
    max_abs_error = float(np.max(np.abs(samples - model)))
    dwell = float(np.median(np.diff(time_s)))
    freq_hz, spectrum = fft_spectrum(samples, time_s)
    return {
        "seed": int(seed),
        "kind": "pulse_acquire",
        "builder": builder,
        "time_s": time_s,
        "signal": samples,
        "freq_hz": freq_hz,
        "spectrum": spectrum,
        "dwell_s": dwell,
        "n_adc": int(n_adc),
        "adc_duration_s": float(adc_duration),
        "acq_delay_s": float(acq_delay),
        "flip_deg": float(flip_deg),
        "flip_rad": flip_rad,
        "peaks": peaks,
        "max_abs_error": max_abs_error,
        "timing_ok": bool(timing_ok),
        "blocks": counts,
        "versions": _package_versions(),
        **meta,
    }


def run_spin_echo(
    *,
    seed: int = DEMO_SEED,
    te_s: float,
    n_adc: int = SE_N_ADC,
    adc_duration: float = SE_ADC_DURATION_S,
    peaks: Sequence[Peak] = TEACHING_PEAKS,
    seq_path: Path | None = None,
) -> dict:
    """Simulate hard-pulse spin echo (TE=2τ)."""
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    peaks = tuple(peaks)
    seq = pulse_acquire_spin_echo(
        te=float(te_s),
        n_adc=int(n_adc),
        adc_duration=float(adc_duration),
        rf_duration=RF_DURATION_S,
        b0_tesla=B0_TESLA,
    )
    timing_ok, timing_errors = seq.check_timing()
    if not timing_ok:
        raise RuntimeError(f"spin-echo timing failed: {timing_errors[:3]}")
    counts = _block_counts(seq)
    own = seq_path is None
    path = _write_seq(seq, seq_path)
    try:
        mrseq = _import_mrseq(path)
    finally:
        if own:
            path.unlink(missing_ok=True)
    time_s, flip_rad, meta = _adc_from_mrseq(mrseq)
    if time_s.size != int(n_adc):
        raise RuntimeError(f"expected {n_adc} ADC samples, got {time_s.size}")
    samples = _simulate(mrseq, peaks)
    dwell = float(np.median(np.diff(time_s)))
    freq_hz, spectrum = fft_spectrum(samples, time_s)
    # Echo magnitude: sample nearest the ADC mid (TE).
    mid_idx = int(n_adc // 2)
    return {
        "seed": int(seed),
        "kind": "spin_echo",
        "builder": "fid_to_image.sequences.pulse_acquire_spin_echo",
        "time_s": time_s,
        "signal": samples,
        "freq_hz": freq_hz,
        "spectrum": spectrum,
        "dwell_s": dwell,
        "n_adc": int(n_adc),
        "adc_duration_s": float(adc_duration),
        "te_s": float(te_s),
        "tau_s": float(te_s) / 2.0,
        "flip_deg": 90.0,
        "flip_rad": flip_rad,
        "peaks": peaks,
        "echo_magnitude": float(np.abs(samples[mid_idx])),
        "timing_ok": bool(timing_ok),
        "blocks": counts,
        "versions": _package_versions(),
        "pypulseq_te_check_s": _pypulseq_te_check(seq),
        **meta,
    }


def _pypulseq_te_check(seq) -> dict:
    out = seq.calculate_kspace(output_as_dict=True)
    t_adc = np.asarray(out["t_adc"], dtype=np.float64)
    t_ex = np.asarray(out["t_excitation"], dtype=np.float64)
    t_ref = np.asarray(out["t_refocusing"], dtype=np.float64)
    mid = 0.5 * (float(t_adc[0]) + float(t_adc[-1]))
    return {
        "t_excitation_s": float(t_ex[0]),
        "t_refocusing_s": float(t_ref[0]),
        "t_adc_mid_s": mid,
        "te_s": mid - float(t_ex[0]),
        "tau_ex_ref_s": float(t_ref[0]) - float(t_ex[0]),
        "tau_ref_adc_s": mid - float(t_ref[0]),
    }


def _peak_markers(
    ax,
    peaks: Sequence[Peak],
    *,
    ypos: float | None = None,
    placements: dict[str, dict] | None = None,
) -> None:
    ymax = ax.get_ylim()[1] if ypos is None else ypos
    default = {"yfrac": 1.0, "ha": "left", "va": "top", "dx": 0.0}
    for peak in peaks:
        f = peak.chemical_shift_hz
        ax.axvline(f, color="#888888", lw=0.7, ls=":", zorder=0)
        place = {**default, **((placements or {}).get(peak.name, {}))}
        ax.text(
            f + float(place["dx"]),
            ymax * float(place["yfrac"]),
            f"{peak.name}\n{f:.1f} Hz",
            fontsize=8,
            ha=place["ha"],
            va=place["va"],
            color="#444444",
        )


def render_f1_time(path: Path, result: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    t_ms = np.asarray(result["time_s"]) * 1e3
    sig = np.asarray(result["signal"])
    plt.close("all")
    fig, ax = plt.subplots(figsize=(9.0, 4.8), dpi=120)
    ax.axhline(0.0, color="#b0b0b0", lw=0.8, zorder=0)
    ax.plot(t_ms, np.real(sig), color="#4C72B0", lw=1.1, label="real")
    ax.plot(t_ms, np.imag(sig), color="#C44E52", lw=1.1, label="imaginary")
    ax.plot(t_ms, np.abs(sig), color="#222222", lw=1.3, ls="--", label="magnitude")
    ax.set_xlim(float(t_ms[0]), float(t_ms[-1]))
    ax.set_xlabel("Time after the RF center (ms)")
    ax.set_ylabel("Simulated ADC signal")
    ax.set_title("F1  Multi-peak FID (set A: dwell 0.5 ms, N=512, SW=±1000 Hz)")
    ax.legend(frameon=False, ncol=3, loc="upper right")
    ax.text(
        0.02,
        0.05,
        "Beat notes from water + lipid + NAA + Cr isochromats",
        transform=ax.transAxes,
        fontsize=8,
        color="#333333",
    )
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def render_f2_spectrum(path: Path, result: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    freq = np.asarray(result["freq_hz"])
    spec = np.asarray(result["spectrum"])
    mag = np.abs(spec)
    plt.close("all")
    fig, ax = plt.subplots(figsize=(9.0, 4.8), dpi=120)
    ax.plot(freq, mag, color="#222222", lw=1.2)
    ax.set_xlim(-1000.0, 1000.0)
    ax.set_xlabel("Frequency (Hz), fftfreq axis (peak of exp(−i 2π B0 t) at −B0)")
    ax.set_ylabel("|FFT(simulated ADC)|")
    ax.set_title("F2  Spectrum of the same FID as F1 (set A)")
    ax.set_ylim(0.0, float(np.max(mag)) * 1.22)
    # Stagger lipid and NAA labels (peaks ~90 Hz apart) so they do not collide.
    _peak_markers(
        ax,
        result["peaks"],
        placements={
            "lipid_CH2": {"yfrac": 0.98, "ha": "right", "va": "top", "dx": -8.0},
            "NAA": {"yfrac": 0.58, "ha": "center", "va": "bottom", "dx": 0.0},
            "Cr": {"yfrac": 0.98, "ha": "left", "va": "top", "dx": 8.0},
            "water": {"yfrac": 0.98, "ha": "left", "va": "top", "dx": 8.0},
        },
    )
    ax.text(
        0.02,
        0.04,
        "No apodization, no zero-fill",
        transform=ax.transAxes,
        fontsize=8,
        color="#333333",
    )
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def render_f3_sw_compare(path: Path, results: Sequence[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lipid = next(p for p in TEACHING_PEAKS if p.name == "lipid_CH2")
    lipid_true = lipid.chemical_shift_hz
    lipid_alias_250 = lipid_true + 2 * 250.0  # −434.3 + 500 ≈ +65.7
    plt.close("all")
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2), dpi=120, sharey=True)
    for ax, result, cfg in zip(axes, results, SW_COMPARE):
        freq = np.asarray(result["freq_hz"])
        mag = np.abs(np.asarray(result["spectrum"]))
        ax.plot(freq, mag, color="#222222", lw=1.1)
        ax.set_xlim(-1000.0, 1000.0)
        ax.set_title(cfg["label"])
        ax.set_xlabel("Frequency (Hz)")
        nyq = cfg["nyquist_hz"]
        ax.axvline(-nyq, color="#4C72B0", ls="--", lw=0.8)
        ax.axvline(+nyq, color="#4C72B0", ls="--", lw=0.8)
        ax.axvline(lipid_true, color="#C44E52", ls=":", lw=0.9)
        if nyq >= abs(lipid_true):
            ax.annotate(
                f"lipid {lipid_true:.1f} Hz",
                xy=(lipid_true, float(np.max(mag)) * 0.55),
                xytext=(lipid_true - 280, float(np.max(mag)) * 0.9),
                fontsize=7,
                arrowprops=dict(arrowstyle="->", color="#C44E52", lw=0.9),
                color="#C44E52",
            )
        else:
            # Mark aliased location near +66 Hz
            ax.annotate(
                f"lipid aliases → {lipid_alias_250:.1f} Hz",
                xy=(lipid_alias_250, float(np.max(mag)) * 0.35),
                xytext=(-650, float(np.max(mag)) * 0.85),
                fontsize=7,
                arrowprops=dict(arrowstyle="->", color="#C44E52", lw=1.0),
                color="#C44E52",
            )
            ax.annotate(
                "",
                xy=(lipid_alias_250, float(np.max(mag)) * 0.2),
                xytext=(lipid_true, float(np.max(mag)) * 0.2),
                arrowprops=dict(arrowstyle="->", color="#C44E52", lw=1.2),
            )
        ax.text(
            0.02,
            0.95,
            f"dwell {cfg['dwell_s']*1e3:.1f} ms\nN={cfg['n_adc']}",
            transform=ax.transAxes,
            fontsize=7,
            va="top",
        )
    axes[0].set_ylabel("|FFT(simulated ADC)|")
    fig.suptitle("F3  Same T_acq=256 ms; three spectral widths (shared ±1000 Hz axis)", y=1.02)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def render_f4_acqdelay(path: Path, results: Sequence[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.close("all")
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 6.4), dpi=120, sharex="row")
    colors = ("#4C72B0", "#C44E52", "#55A868")
    for col, (result, delay, color) in enumerate(zip(results, ACQ_DELAYS_S, colors)):
        freq = np.asarray(result["freq_hz"])
        spec = np.asarray(result["spectrum"])
        ax_re = axes[0, col]
        ax_mag = axes[1, col]
        ax_re.plot(freq, np.real(spec), color=color, lw=1.0, label="real")
        ax_re.plot(freq, np.imag(spec), color="#333333", lw=0.9, alpha=0.85, label="imag")
        ax_mag.plot(freq, np.abs(spec), color="#222222", lw=1.1, label="|S(f)|")
        for ax in (ax_re, ax_mag):
            ax.set_xlim(-1000.0, 1000.0)
            ax.axvline(0.0, color="#bbbbbb", lw=0.6)
        ax_re.set_title(f"acquisition delay = {delay*1e3:.1f} ms")
        ax_re.legend(frameon=False, fontsize=7, loc="upper right")
        ax_mag.set_xlabel("Frequency (Hz)")
        if col == 0:
            ax_re.set_ylabel("Re / Im FFT (unphased)")
            ax_mag.set_ylabel("|FFT|")
        ax_re.text(
            0.02,
            0.05,
            "phase rolls with delay;\nnot called TE (no 180°)",
            transform=ax_re.transAxes,
            fontsize=7,
            color="#444444",
        )
        ax_mag.text(
            0.02,
            0.9,
            "|S(f)| almost unchanged",
            transform=ax_mag.transAxes,
            fontsize=7,
            color="#444444",
        )
    fig.suptitle(
        "F4  Acquisition delay after a 90°-only pulse (not TE)",
        y=1.01,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def render_f5_flipangle(path: Path, results: Sequence[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.close("all")
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4), dpi=120)
    ax_sp, ax_bar = axes
    colors = {30.0: "#4C72B0", 60.0: "#55A868", 90.0: "#C44E52"}
    water_heights = []
    for result in results:
        freq = np.asarray(result["freq_hz"])
        mag = np.abs(np.asarray(result["spectrum"]))
        fa = float(result["flip_deg"])
        ax_sp.plot(freq, mag, color=colors[fa], lw=1.15, label=f"{fa:.0f}°")
        # water peak near 0 Hz
        i0 = int(np.argmin(np.abs(freq - 0.0)))
        water_heights.append((fa, float(mag[i0]), float(np.sin(np.deg2rad(fa)))))
    ax_sp.set_xlim(-1000.0, 1000.0)
    ax_sp.set_xlabel("Frequency (Hz)")
    ax_sp.set_ylabel("|FFT(simulated ADC)|")
    ax_sp.set_title("Spectra vs flip angle (fresh equilibrium each time)")
    ax_sp.legend(frameon=False)
    fas = [h[0] for h in water_heights]
    heights = [h[1] for h in water_heights]
    sins = [h[2] for h in water_heights]
    scale = heights[-1] / max(sins[-1], 1e-12)
    ax_bar.bar([str(int(f)) for f in fas], heights, color=[colors[f] for f in fas], width=0.55)
    ax_bar.plot([str(int(f)) for f in fas], [scale * s for s in sins], "ko--", label="∝ sin α (scaled)")
    ax_bar.set_xlabel("Flip angle (deg)")
    ax_bar.set_ylabel("Water-peak |FFT|")
    ax_bar.set_title("Peak height vs sin α")
    ax_bar.legend(frameon=False, fontsize=8)
    fig.suptitle("F5  Flip-angle series from thermal equilibrium", y=1.02)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def render_f6_spin_echo(path: Path, results: Sequence[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.close("all")
    fig = plt.figure(figsize=(11.5, 6.8), dpi=120)
    ax_seq = fig.add_subplot(2, 1, 1)
    ax_amp = fig.add_subplot(2, 2, 3)
    ax_sp = fig.add_subplot(2, 2, 4)

    # Sequence schematic for TE=40 ms example
    te_ex = 40e-3
    tau = te_ex / 2
    ax_seq.set_xlim(-0.005, te_ex + 0.015)
    ax_seq.set_ylim(0, 3.2)
    ax_seq.axhline(1.0, color="#cccccc", lw=0.8)
    ax_seq.axhline(2.0, color="#cccccc", lw=0.8)
    # 90°
    ax_seq.add_patch(FancyBboxPatch((0 - 0.001, 1.0), 0.002, 1.0, boxstyle="square,pad=0", facecolor="#4C72B0", edgecolor="#4C72B0"))
    ax_seq.text(0, 2.15, "90°", ha="center", fontsize=10, color="#4C72B0")
    # 180°
    ax_seq.add_patch(FancyBboxPatch((tau - 0.0012, 1.0), 0.0024, 1.2, boxstyle="square,pad=0", facecolor="#C44E52", edgecolor="#C44E52"))
    ax_seq.text(tau, 2.35, "180°", ha="center", fontsize=10, color="#C44E52")
    # ADC window
    ax_seq.add_patch(FancyBboxPatch((te_ex - SE_ADC_DURATION_S / 2, 0.55), SE_ADC_DURATION_S, 0.35, boxstyle="square,pad=0", facecolor="#55A868", edgecolor="#55A868", alpha=0.7))
    ax_seq.text(te_ex, 0.35, "ADC", ha="center", fontsize=9, color="#2a7a3a")
    # τ brackets
    ax_seq.annotate("", xy=(tau, 2.8), xytext=(0, 2.8), arrowprops=dict(arrowstyle="<->", color="#333333"))
    ax_seq.text(tau / 2, 2.95, "τ = TE/2", ha="center", fontsize=9)
    ax_seq.annotate("", xy=(te_ex, 2.8), xytext=(tau, 2.8), arrowprops=dict(arrowstyle="<->", color="#333333"))
    ax_seq.text((tau + te_ex) / 2, 2.95, "τ = TE/2", ha="center", fontsize=9)
    ax_seq.plot([te_ex], [1.0], "k*", markersize=10)
    ax_seq.text(te_ex, 1.15, "echo (TE=2τ)", ha="center", fontsize=9)
    ax_seq.set_yticks([1.0, 2.0])
    ax_seq.set_yticklabels(["ADC / echo", "RF"])
    ax_seq.set_xlabel("Time from 90° center (s) — schematic for TE = 40 ms")
    ax_seq.set_title("F6  Spin echo: 90° and 180° must both be present; TE = 2τ")

    tes_ms = []
    echos = []
    colors = ("#4C72B0", "#55A868", "#C44E52")
    for result, color in zip(results, colors):
        te_ms = float(result["te_s"]) * 1e3
        tes_ms.append(te_ms)
        echos.append(float(result["echo_magnitude"]))
        freq = np.asarray(result["freq_hz"])
        mag = np.abs(np.asarray(result["spectrum"]))
        ax_sp.plot(freq, mag, color=color, lw=1.1, label=f"TE={te_ms:.0f} ms")
    ax_amp.plot(tes_ms, echos, "o-", color="#222222", lw=1.3)
    for te_ms, echo, color in zip(tes_ms, echos, colors):
        ax_amp.plot([te_ms], [echo], "o", color=color, markersize=8)
    ax_amp.set_xlabel("TE = 2τ (ms)")
    ax_amp.set_ylabel("Echo |ADC| at mid-window")
    ax_amp.set_title("Echo amplitude vs TE")
    ax_amp.set_xticks(tes_ms)
    ax_sp.set_xlabel("Frequency (Hz)")
    ax_sp.set_ylabel("|FFT|")
    ax_sp.set_title("Spectra near the echo")
    ax_sp.legend(frameon=False, fontsize=8)
    # SE spectral width is 1/(2*dwell); dwell=8ms/64=0.125ms → Nyquist 4000 Hz — zoom to teaching region
    ax_sp.set_xlim(-1000, 1000)
    fig.text(
        0.01,
        0.01,
        "Short ADC window (n_adc=64, adc_duration=8 ms) so TE=20 ms can be centered. "
        "Metabolite peaks are less resolved than set A.",
        fontsize=8,
        ha="left",
        va="bottom",
    )
    fig.tight_layout(rect=(0.0, 0.05, 1.0, 1.0))
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def _peak_records(peaks: Sequence[Peak]) -> list[dict]:
    rows = []
    for peak in peaks:
        rows.append(
            {
                "name": peak.name,
                "ppm": peak.ppm,
                "chemical_shift_hz": peak.chemical_shift_hz,
                "mrzero_B0_Hz": peak.mrzero_b0_hz,
                "fft_peak_hz_expected": -peak.mrzero_b0_hz,
                "PD": peak.pd,
                "T1_s": peak.t1_s,
                "T2_s": peak.t2_s,
                "note": "Prescribed PD and T2.",
            }
        )
    return rows


def teaching_document(bundle: dict) -> dict:
    set_a = bundle["set_a"]
    return {
        "method": "multi_isochromat_pulse_acquire_mrzero_fft",
        "scope": SCOPE,
        "claim": (
            "Plotted time curves are MRzero isochromat_sim ADC samples from a "
            "pypulseq pulse-acquire sequence; plotted spectra are NumPy FFTs of "
            "those samples. Analytical singlets are a check only and are not drawn."
        ),
        "title_zh": "自由感应衰减里的频率：采样、混叠和化学位移",
        "cho_omission": CHO_OMISSION_NOTE,
        "seed": int(set_a["seed"]),
        "packages": set_a["versions"],
        "simulation": {
            "engine": "MRzeroCore.isochromat_sim",
            "B0_tesla": B0_TESLA,
            "gamma_bar_1H_Hz_per_T": GAMMA_BAR_1H_HZ_PER_T,
            "f0_Hz": F0_HZ,
            "water_ppm": WATER_PPM,
            "spin_count": SPIN_COUNT,
            "T2dash_s": T2DASH_S,
            "perfect_spoiling": False,
            "noise": "none",
            "samples_onres": 1,
            "backend": "pulseq_rs",
            "peaks": _peak_records(set_a["peaks"]),
            "T1_note": "T1=1.0 s is a placeholder; each excitation starts from thermal equilibrium (no steady state).",
        },
        "fft": {
            "dwell_s": set_a["dwell_s"],
            "spectral_width_hz": 1.0 / set_a["dwell_s"],
            "nyquist_hz": 0.5 / set_a["dwell_s"],
            "freq_resolution_hz": 1.0 / float(set_a["adc_duration_s"]),
            "time_origin": "MRzero instantaneous RF center (samples_onres=1)",
            "phase_correction": "none",
            "apodization": "none",
            "zero_filling": "none",
            "peak_convention": (
                "FFT peak of exp(-i 2π B0 t) is at -B0_Hz on the fftfreq axis. "
                "MRzero B0 is set to -chemical_shift_hz so the line appears at the "
                "chemical-shift offset from water."
            ),
        },
        "set_a": {
            "builder": set_a["builder"],
            "dwell_s": set_a["dwell_s"],
            "n_adc": set_a["n_adc"],
            "adc_duration_s": set_a["adc_duration_s"],
            "acq_delay_s": set_a["acq_delay_s"],
            "flip_deg": set_a["flip_deg"],
            "max_abs_model_error": set_a["max_abs_error"],
            "blocks": set_a["blocks"],
        },
        "sw_compare": [
            {
                "label": cfg["label"],
                "dwell_s": r["dwell_s"],
                "n_adc": r["n_adc"],
                "nyquist_hz": cfg["nyquist_hz"],
            }
            for cfg, r in zip(SW_COMPARE, bundle["sw_compare"])
        ],
        "acq_delays_s": list(ACQ_DELAYS_S),
        "acq_delay_note": "Acquisition delay after a 90°-only pulse. Not TE.",
        "flip_angles_deg": list(FLIP_ANGLES_DEG),
        "spin_echo": {
            "tes_s": list(SPIN_ECHO_TES_S),
            "tau_definition": "TE=2τ; τ is 90-center→180-center and 180-center→ADC-mid",
            "builder": "pulse_acquire_spin_echo",
            "n_adc": SE_N_ADC,
            "adc_duration_s": SE_ADC_DURATION_S,
            "echo_magnitudes": [float(r["echo_magnitude"]) for r in bundle["spin_echo"]],
            "pypulseq_te_checks": [r["pypulseq_te_check_s"] for r in bundle["spin_echo"]],
        },
        "figures": bundle["figure_names"],
        "parameters_note": "PD and T2 are the prescribed values in the peak table.",
    }


def write_json(path: Path, document: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=2) + "\n")


def run_all_figures(*, seed: int = DEMO_SEED, out_dir: Path) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    set_a = run_pulse_acquire(seed=seed)
    render_f1_time(out_dir / "fid_time_multipeak_setA.png", set_a)
    render_f2_spectrum(out_dir / "fid_spectrum_setA.png", set_a)

    sw_results = []
    for cfg in SW_COMPARE:
        r = run_pulse_acquire(
            seed=seed,
            n_adc=cfg["n_adc"],
            adc_duration=cfg["dwell_s"] * cfg["n_adc"],
        )
        sw_results.append(r)
    render_f3_sw_compare(out_dir / "fid_spectrum_sw_compare.png", sw_results)

    delay_results = []
    for delay in ACQ_DELAYS_S:
        delay_results.append(
            run_pulse_acquire(
                seed=seed,
                acq_delay=delay,
                use_free_induction_decay=False,
            )
        )
    render_f4_acqdelay(out_dir / "fid_spectrum_acqdelay.png", delay_results)

    flip_results = []
    for fa in FLIP_ANGLES_DEG:
        flip_results.append(run_pulse_acquire(seed=seed, flip_deg=fa))
    render_f5_flipangle(out_dir / "fid_spectrum_flipangle.png", flip_results)

    se_results = []
    for te in SPIN_ECHO_TES_S:
        se_results.append(run_spin_echo(seed=seed, te_s=te))
    render_f6_spin_echo(out_dir / "fid_spectrum_spin_echo.png", se_results)

    figure_names = [
        "fid_time_multipeak_setA.png",
        "fid_spectrum_setA.png",
        "fid_spectrum_sw_compare.png",
        "fid_spectrum_acqdelay.png",
        "fid_spectrum_flipangle.png",
        "fid_spectrum_spin_echo.png",
    ]
    bundle = {
        "set_a": set_a,
        "sw_compare": sw_results,
        "acq_delay": delay_results,
        "flip": flip_results,
        "spin_echo": se_results,
        "figure_names": figure_names,
    }
    document = teaching_document(bundle)
    write_json(out_dir / "fid_spectrum.json", document)

    # Keep a representative .seq next to outputs (gitignored).
    seq = free_induction_decay(
        flip_deg=90.0,
        n_adc=SET_A_N_ADC,
        adc_duration=SET_A_ADC_DURATION_S,
        rf_duration=RF_DURATION_S,
    )
    seq.write(str(out_dir / "fid_spectrum_setA.seq"))
    return bundle
