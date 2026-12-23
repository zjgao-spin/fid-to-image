"""Bloch equation: RF flip, T1 recovery, T2 decay, and the FID.

pypulseq builds a hard-pulse pulse-acquire sequence with no gradient.
MRzero-Core ``isochromat_sim`` returns the ADC samples. Those samples are
the transverse magnetization. The same isochromat operators also hold
``Mx``, ``My``, and ``Mz``, which this demo records so the RF rotation and
the T1 recovery can be drawn.

One water isochromat. Teaching T1 and T2. One excitation from equilibrium.
No EPG, no echo train, no stimulated echo, and no steady state.

Analytical Bloch curves are a numerical check. They are drawn only as a
dashed comparison. The solid curves are the simulation.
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
import torch
from matplotlib import font_manager
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyArrowPatch
from MRzeroCore.simulation.isochromat_sim import (
    B0_precess,
    dephase,
    flip,
    grad_precess,
    intravoxel_precess,
    measure,
    relax,
)

from fid_to_image.fid_spectrum import (
    B0_TESLA,
    F0_HZ,
    GAMMA_BAR_1H_HZ_PER_T,
    SET_A_ADC_DURATION_S,
    SET_A_DWELL_S,
    SET_A_N_ADC,
    WATER_PPM,
    fft_spectrum,
)
from fid_to_image.model import single_isochromat_model
from fid_to_image.sequences import pulse_acquire

DEMO_SEED = 42
RF_DURATION_S = 200e-6
PD = 1.0
T1_S = 1.0
T2_S = 0.150
T2DASH_S = 1.0e6
DIFFUSION = 0.0
B1 = 1.0
SPIN_COUNT = 1
FLIP_MAIN_DEG = 90.0
FLIP_OTHER_DEG = 30.0
RF_SAMPLES = 40
RECOVERY_N_ADC = 200
RECOVERY_DURATION_S = 4.0
SAMPLES_ONRES_FID = 1

_RC = {
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 10,
    "axes.linewidth": 0.6,
    "axes.edgecolor": "#3a3a3a",
    "axes.labelcolor": "#1a1a1a",
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "xtick.color": "#3a3a3a",
    "ytick.color": "#3a3a3a",
    "text.color": "#1a1a1a",
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "axes.facecolor": "white",
    "legend.fontsize": 8,
    "axes.titlepad": 6,
}

BLUE = "#4C72B0"
GREEN = "#3E8C57"
RED = "#C44E52"
ORANGE = "#D08A4C"
INK = "#1a1a1a"
MUTED = "#5c5c5c"
PALE = "#f6f4f1"

TITLE_ZH = "Bloch 方程：射频翻转、弛豫和自由感应衰减"
HEADING = "Bloch equation"

SCOPE = (
    "One water isochromat. A hard RF pulse tips the magnetization. T1 returns "
    "Mz toward equilibrium. T2 decays the transverse magnetization. The ADC "
    "samples of that transverse magnetization are the FID. ADC means sampled "
    "signal points, not a diffusion coefficient."
)

PARAMETERS_NOTE = (
    "B0 = 3.0 T, γ/(2π) = 42.576 MHz/T, water 4.70 ppm = 0 Hz. "
    "PD = 1. T1 = 1.0 s and T2 = 150 ms are teaching values, not measured "
    "tissue values. The hard pulse is 200 µs. The FID window is the set-A "
    "ADC: N = 512, dwell 0.5 ms. Seed 42."
)

NOT_THIS_ARTICLE = (
    "This article shows the Bloch steps behind the earlier FID and encoding "
    "demos. It does not refit sampling, aliasing, chemical shift, frequency "
    "encoding, slice selection, phase encoding, reconstruction, or echo time. "
    "It does not use EPG, an echo train, a stimulated echo, or a steady state. "
    "T2′ = 1e6 s and spin_count = 1, so T2* was not simulated. One excitation "
    "starts from equilibrium."
)

FIGURE_NAMES = (
    "bloch_sequence.png",
    "bloch_rf_flip.png",
    "bloch_relaxation.png",
    "bloch_fid_spectrum.png",
)


def _cjk_path() -> str | None:
    """A face that can draw the article title. Axes stay on DejaVu Sans."""
    for path in font_manager.findSystemFonts():
        lower = path.lower()
        if "wqy-microhei" in lower and "mono" not in lower:
            return path
        if "notosanscjk" in lower.replace(" ", "") and "regular" in lower:
            return path
    return None


_CJK_PATH = _cjk_path()


def _cjk(size: float) -> FontProperties | None:
    if _CJK_PATH is None:
        return None
    return FontProperties(fname=_CJK_PATH, size=size)


def _title(ax, chinese: str, english: str, *, size: float = 10, color: str = INK) -> None:
    face = _cjk(size)
    if face is None:
        ax.set_title(english, fontsize=size, color=color)
        return
    ax.set_title(f"{chinese}\n{english}", fontproperties=face, color=color)


def _suptitle(fig, text: str, *, size: float = 13) -> None:
    face = _cjk(size)
    if face is None or _CJK_PATH is None:
        kept = "".join(ch for ch in text if ord(ch) < 256)
        fig.suptitle(kept.strip(), fontsize=size)
        return
    fig.suptitle(text, fontproperties=face)


def _polish(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out")


def _package_versions() -> dict[str, str]:
    return {
        "MRzeroCore": version("MRzeroCore"),
        "pypulseq": version("pypulseq"),
        "numpy": version("numpy"),
        "torch": version("torch"),
    }


def _seed(seed: int) -> None:
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))


def water_phantom() -> mr0.CustomVoxelPhantom:
    """One water isochromat at the origin. Teaching PD, T1, and T2."""
    return mr0.CustomVoxelPhantom(
        pos=[[0.0, 0.0, 0.0]],
        PD=[PD],
        T1=[T1_S],
        T2=[T2_S],
        T2dash=T2DASH_S,
        D=DIFFUSION,
        B0=[0.0],
        B1=B1,
    )


def _phantom_data():
    data = water_phantom().build()
    data.voxel_pos = data.voxel_pos.float()
    return data


def _write_seq(seq, prefix: str) -> Path:
    handle, name = tempfile.mkstemp(prefix=prefix, suffix=".seq")
    os.close(handle)
    path = Path(name)
    seq.write(str(path))
    return path


def _import_mrseq(seq_path: Path, *, samples_onres: int):
    return mr0.Sequence.import_file(
        str(seq_path),
        exact_trajectories=True,
        backend="pulseq_rs",
        samples_offres=1,
        samples_slicesel=1,
        samples_onres=int(samples_onres),
    )


def _import_simulated(seq, prefix: str, *, samples_onres: int):
    path = _write_seq(seq, prefix)
    try:
        return _import_mrseq(path, samples_onres=samples_onres)
    finally:
        path.unlink(missing_ok=True)


def _simulate_adc(mrseq, data) -> np.ndarray:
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


def record_magnetization(mrseq, data) -> dict:
    """Record Mx, My, Mz from the same isochromat operators as isochromat_sim.

    ``isochromat_sim`` returns only the ADC. This recorder follows that loop
    and keeps the magnetization after each RF rotation and at each event.
    The ADC reconstructed here is checked against ``isochromat_sim``.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="To copy construct from a tensor",
            category=UserWarning,
        )
        voxel_size = 0.5 / torch.tensor(data.nyquist, device=data.device)
        if not torch.isfinite(voxel_size).all():
            voxel_size = torch.tensor([0.1, 0.1, 0.1], device=data.device)

    spin_pos = torch.rand(SPIN_COUNT, 3, device=data.device)
    spin_pos = 2 * np.pi * (spin_pos - 0.5) * voxel_size.unsqueeze(0)
    off_res = torch.linspace(-0.5, 0.5, SPIN_COUNT, device=data.device)
    omega = torch.tan(np.pi * 0.999 * off_res)
    omega = omega[torch.randperm(SPIN_COUNT)]
    coil_sensitivity = (
        data.coil_sens.t().to(torch.cfloat) * data.PD.unsqueeze(1) / SPIN_COUNT
    )

    spins = torch.zeros((data.PD.numel(), SPIN_COUNT, 3), device=data.device)
    spins[:, :, 2] = 1.0

    time_s: list[float] = [0.0]
    mx: list[float] = [0.0]
    my: list[float] = [0.0]
    mz: list[float] = [1.0]
    kind: list[str] = ["equilibrium"]
    pulse_angles: list[float] = []
    adc_time: list[float] = []
    adc_from_mag: list[complex] = []

    t_abs = 0.0
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="To copy construct from a tensor",
            category=UserWarning,
        )
        for rep in mrseq:
            angle = float(rep.pulse.angle.detach().cpu())
            pulse_angles.append(angle)
            spins = flip(spins, rep.pulse.angle, rep.pulse.phase, data.B1)
            mag = spins.mean(dim=1)[0].detach().cpu().numpy()
            time_s.append(t_abs)
            mx.append(float(mag[0]))
            my.append(float(mag[1]))
            mz.append(float(mag[2]))
            kind.append("after_rf")

            spins_start = spins
            event_time = rep.event_time.cumsum(0).to(device=data.device)
            gradm = rep.gradm.cumsum(0).to(device=data.device)
            for event in range(int(rep.event_count)):
                spins = spins_start.clone()
                spins = relax(spins, data.T1, data.T2, event_time[event])
                spins = dephase(spins, omega, data.T2dash, event_time[event])
                spins = intravoxel_precess(spins, gradm[event], spin_pos)
                spins = B0_precess(spins, data.B0, event_time[event])
                spins = grad_precess(spins, gradm[event], data.voxel_pos)
                mag = spins.mean(dim=1)[0].detach().cpu().numpy()
                t_event = t_abs + float(event_time[event].detach().cpu())
                time_s.append(t_event)
                mx.append(float(mag[0]))
                my.append(float(mag[1]))
                mz.append(float(mag[2]))
                if float(rep.adc_usage[event]) > 0:
                    adc_rot = torch.exp(1j * rep.adc_phase[event])
                    sample = measure(spins, coil_sensitivity) * adc_rot
                    adc_time.append(t_event)
                    adc_from_mag.append(complex(sample.reshape(-1)[0].detach().cpu()))
                    kind.append("adc")
                else:
                    kind.append("event")
            if int(rep.event_count):
                t_abs += float(event_time[-1].detach().cpu())

    mx_a = np.asarray(mx, dtype=np.float64)
    my_a = np.asarray(my, dtype=np.float64)
    mz_a = np.asarray(mz, dtype=np.float64)
    return {
        "time_s": np.asarray(time_s, dtype=np.float64),
        "mx": mx_a,
        "my": my_a,
        "mz": mz_a,
        "mxy": np.hypot(mx_a, my_a),
        "kind": tuple(kind),
        "pulse_angles_rad": tuple(pulse_angles),
        "adc_time_s": np.asarray(adc_time, dtype=np.float64),
        "adc_from_magnetization": np.asarray(adc_from_mag, dtype=np.complex128),
    }


def _adc_times_after_rf_center(mrseq) -> np.ndarray:
    """ADC times relative to the first RF center, matching the FID demos."""
    abs_t = 0.0
    chunks: list[np.ndarray] = []
    first_center = None
    for rep in mrseq:
        local = np.cumsum(rep.event_time.detach().cpu().double().numpy())
        adc = rep.adc_usage.detach().cpu().numpy() > 0
        if first_center is None:
            first_center = abs_t
        if adc.any():
            chunks.append(abs_t + local[adc])
        abs_t += float(local[-1]) if local.size else 0.0
    if not chunks or first_center is None:
        raise RuntimeError("no ADC samples in imported sequence")
    time_s = np.ascontiguousarray(np.concatenate(chunks), dtype=np.float64)
    return time_s - float(first_center)


def _pulse_acquire(flip_deg: float, n_adc: int, adc_duration: float):
    seq = pulse_acquire(
        flip_deg=float(flip_deg),
        n_adc=int(n_adc),
        adc_duration=float(adc_duration),
        rf_duration=RF_DURATION_S,
        acq_delay=0.0,
        b0_tesla=B0_TESLA,
    )
    timing_ok, timing_errors = seq.check_timing()
    if not timing_ok:
        raise RuntimeError(f"pulse-acquire timing failed: {timing_errors[:3]}")
    return seq


def _rf_waveform(seq) -> dict:
    block = seq.get_block(1)
    rf = block.rf
    delay = float(rf.delay)
    duration = float(rf.shape_dur)
    amplitude_hz = float(np.max(np.abs(np.asarray(rf.signal))))
    t_start = delay
    t_end = delay + duration
    t_center = float(delay + rf.center)
    adc = seq.get_block(2).adc
    adc_delay = float(adc.delay)
    adc_duration = float(adc.num_samples) * float(adc.dwell)
    rf_block = float(seq.block_durations[1])
    adc_start = rf_block + adc_delay
    adc_end = adc_start + adc_duration
    return {
        "delay_s": delay,
        "duration_s": duration,
        "center_s": t_center,
        "amplitude_hz": amplitude_hz,
        "t_start_s": t_start,
        "t_end_s": t_end,
        "adc_start_s": adc_start,
        "adc_end_s": adc_end,
        "adc_dwell_s": float(adc.dwell),
        "n_adc": int(adc.num_samples),
        "sequence_duration_s": float(seq.duration()[0]),
    }


def acquire_rf_path(*, flip_deg: float, seed: int = DEMO_SEED) -> dict:
    """Split the hard pulse into sub-pulses and record the rotation."""
    _seed(seed)
    seq = _pulse_acquire(flip_deg, n_adc=8, adc_duration=0.008)
    mrseq = _import_simulated(seq, "bloch_rf_", samples_onres=RF_SAMPLES)
    data = _phantom_data()
    recorded = record_magnetization(mrseq, data)
    adc = _simulate_adc(mrseq, data)
    rec_adc = recorded["adc_from_magnetization"]
    if rec_adc.shape != adc.shape:
        raise RuntimeError("RF-path ADC length does not match isochromat_sim")
    after = [i for i, name in enumerate(recorded["kind"]) if name == "after_rf"]
    if len(after) != RF_SAMPLES:
        raise RuntimeError(f"expected {RF_SAMPLES} sub-pulses, got {len(after)}")
    flip_rad = np.deg2rad(float(flip_deg))
    frac = (np.arange(RF_SAMPLES) + 1.0) / float(RF_SAMPLES)
    # Equilibrium, then the state after each sub-pulse.
    my = np.concatenate([[0.0], recorded["my"][after]])
    mz = np.concatenate([[1.0], recorded["mz"][after]])
    mx = np.concatenate([[0.0], recorded["mx"][after]])
    mxy = np.hypot(mx, my)
    model_my = -np.sin(frac * flip_rad)
    model_mz = np.cos(frac * flip_rad)
    return {
        "flip_deg": float(flip_deg),
        "n_subpulses": RF_SAMPLES,
        "mx": mx,
        "my": my,
        "mz": mz,
        "mxy": mxy,
        "fraction": np.concatenate([[0.0], frac]),
        "mz_after": float(mz[-1]),
        "mxy_after": float(mxy[-1]),
        "my_after": float(my[-1]),
        "max_abs_path_error": float(
            max(np.max(np.abs(my[1:] - model_my)), np.max(np.abs(mz[1:] - model_mz)))
        ),
        "adc_match_max_abs": float(np.max(np.abs(adc - rec_adc))),
        "first_adc": complex(adc[0]),
    }


def acquire_fid(*, flip_deg: float, seed: int = DEMO_SEED) -> dict:
    """Set-A FID. samples_onres = 1, as in the earlier pulse-acquire demos."""
    _seed(seed)
    seq = _pulse_acquire(flip_deg, SET_A_N_ADC, SET_A_ADC_DURATION_S)
    mrseq = _import_simulated(seq, "bloch_fid_", samples_onres=SAMPLES_ONRES_FID)
    data = _phantom_data()
    recorded = record_magnetization(mrseq, data)
    samples = _simulate_adc(mrseq, data)
    rec_adc = recorded["adc_from_magnetization"]
    time_s = _adc_times_after_rf_center(mrseq)
    if samples.shape != (SET_A_N_ADC,):
        raise RuntimeError(f"unexpected FID shape {samples.shape}")
    flip_rad = float(mrseq[0].pulse.angle.detach().cpu())
    model = single_isochromat_model(
        time_s, pd=PD, flip_rad=flip_rad, t2_s=T2_S, b0_hz=0.0
    )
    freq_hz, spectrum = fft_spectrum(samples, time_s)
    magnitude = np.abs(spectrum)
    peak_i = int(np.argmax(magnitude))
    after = next(i for i, name in enumerate(recorded["kind"]) if name == "after_rf")
    adc_idx = [i for i, name in enumerate(recorded["kind"]) if name == "adc"]
    t2_index = int(np.argmin(np.abs(time_s - T2_S)))
    return {
        "flip_deg": float(flip_deg),
        "flip_rad": flip_rad,
        "builder": "fid_to_image.sequences.pulse_acquire",
        "samples_onres": SAMPLES_ONRES_FID,
        "n_adc": SET_A_N_ADC,
        "dwell_s": float(np.median(np.diff(time_s))),
        "time_s": time_s,
        "signal": samples,
        "freq_hz": freq_hz,
        "spectrum": spectrum,
        "magnitude": magnitude,
        "mx_after_rf": float(recorded["mx"][after]),
        "my_after_rf": float(recorded["my"][after]),
        "mz_after_rf": float(recorded["mz"][after]),
        "mxy_after_rf": float(recorded["mxy"][after]),
        "mz_adc": recorded["mz"][adc_idx],
        "mxy_adc": recorded["mxy"][adc_idx],
        "t_first_s": float(time_s[0]),
        "first_sample_real": float(np.real(samples[0])),
        "first_sample_imag": float(np.imag(samples[0])),
        "peak_hz": float(freq_hz[peak_i]),
        "peak_magnitude": float(magnitude[peak_i]),
        "max_abs_model_error": float(np.max(np.abs(samples - model))),
        "adc_match_max_abs": float(np.max(np.abs(samples - rec_adc))),
        "t2_sample_s": float(time_s[t2_index]),
        "mxy_at_t2": float(np.abs(samples[t2_index])),
        "mxy_at_t2_over_first": float(np.abs(samples[t2_index]) / np.abs(samples[0])),
        "waveform": _rf_waveform(seq),
        "sequence": seq,
    }


def acquire_recovery(*, flip_deg: float, seed: int = DEMO_SEED) -> dict:
    """Long window so T1 recovery of Mz is visible. Same hard pulse."""
    _seed(seed)
    seq = _pulse_acquire(flip_deg, RECOVERY_N_ADC, RECOVERY_DURATION_S)
    mrseq = _import_simulated(seq, "bloch_t1_", samples_onres=SAMPLES_ONRES_FID)
    data = _phantom_data()
    recorded = record_magnetization(mrseq, data)
    samples = _simulate_adc(mrseq, data)
    rec_adc = recorded["adc_from_magnetization"]
    time_s = _adc_times_after_rf_center(mrseq)
    adc_idx = [i for i, name in enumerate(recorded["kind"]) if name == "adc"]
    after = next(i for i, name in enumerate(recorded["kind"]) if name == "after_rf")
    mz = recorded["mz"][adc_idx]
    mxy = recorded["mxy"][adc_idx]
    t1_index = int(np.argmin(np.abs(time_s - T1_S)))
    mz_eq = float(np.cos(np.deg2rad(flip_deg)))
    model_mz = 1.0 - (1.0 - mz_eq) * np.exp(-time_s / T1_S)
    # Instantaneous 90° leaves Mz = 0. The 30° pulse leaves Mz = cos 30°.
    return {
        "flip_deg": float(flip_deg),
        "n_adc": RECOVERY_N_ADC,
        "dwell_s": float(np.median(np.diff(time_s))),
        "duration_s": RECOVERY_DURATION_S,
        "time_s": time_s,
        "signal": samples,
        "mz": mz,
        "mxy": mxy,
        "mz_after_rf": float(recorded["mz"][after]),
        "mxy_after_rf": float(recorded["mxy"][after]),
        "t1_sample_s": float(time_s[t1_index]),
        "mz_at_t1": float(mz[t1_index]),
        "mz_model_at_t1": float(model_mz[t1_index]),
        "max_abs_mz_model_error": float(np.max(np.abs(mz - model_mz))),
        "adc_match_max_abs": float(np.max(np.abs(samples - rec_adc))),
        "mz_end": float(mz[-1]),
    }


def run_bloch(*, seed: int = DEMO_SEED) -> dict:
    rf_90 = acquire_rf_path(flip_deg=FLIP_MAIN_DEG, seed=seed)
    rf_30 = acquire_rf_path(flip_deg=FLIP_OTHER_DEG, seed=seed)
    fid_90 = acquire_fid(flip_deg=FLIP_MAIN_DEG, seed=seed)
    fid_30 = acquire_fid(flip_deg=FLIP_OTHER_DEG, seed=seed)
    rec_90 = acquire_recovery(flip_deg=FLIP_MAIN_DEG, seed=seed)
    rec_30 = acquire_recovery(flip_deg=FLIP_OTHER_DEG, seed=seed)
    return {
        "seed": int(seed),
        "rf_90": rf_90,
        "rf_30": rf_30,
        "fid_90": fid_90,
        "fid_30": fid_30,
        "recovery_90": rec_90,
        "recovery_30": rec_30,
        "versions": _package_versions(),
    }


def render_f1_sequence(path: Path, bundle: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    wave_90 = bundle["fid_90"]["waveform"]
    wave_30 = bundle["fid_30"]["waveform"]
    t_center = float(wave_90["center_s"])

    plt.close("all")
    fig, axes = plt.subplots(
        3,
        1,
        figsize=(10.4, 7.0),
        dpi=160,
        layout="constrained",
        gridspec_kw={"height_ratios": [0.85, 1.15, 0.95]},
    )

    ax = axes[0]
    ax.set_xlim(-40.0, 420.0)
    ax.set_ylim(0.0, 1.15)
    ax.axvspan(
        (wave_90["adc_start_s"] - t_center) * 1e6,
        420.0,
        color=GREEN,
        alpha=0.18,
        zorder=0,
    )
    ax.plot([0.0], [0.55], marker="o", color=BLUE, ms=6, zorder=3)
    ax.annotate(
        "",
        xy=(380.0, 0.55),
        xytext=(8.0, 0.55),
        arrowprops=dict(arrowstyle="-", color=INK, lw=1.05),
    )
    ax.text(8.0, 0.78, "RF center", color=BLUE, fontsize=8, ha="left")
    ax.text(210.0, 0.78, "ADC open, no gradient", color=GREEN, fontsize=8, ha="left")
    ax.set_yticks([])
    ax.set_xlabel("Time after the RF center (µs)")
    ax.set_ylabel("timing")
    _title(ax, "时序", "Hard pulse, then the FID window")
    _polish(ax)

    ax = axes[1]
    for wave, flip, color in (
        (wave_90, FLIP_MAIN_DEG, BLUE),
        (wave_30, FLIP_OTHER_DEG, ORANGE),
    ):
        t0 = (wave["t_start_s"] - t_center) * 1e6
        t1 = (wave["t_end_s"] - t_center) * 1e6
        amp = float(wave["amplitude_hz"])
        ax.plot([t0, t0, t1, t1], [0.0, amp, amp, 0.0], color=color, lw=1.4, label=f"{flip:.0f}°")
        ax.fill_between([t0, t1], [amp, amp], color=color, alpha=0.12)
    ax.axvline(0.0, color=BLUE, lw=0.8, ls="--")
    ax.set_xlim(-140.0, 168.0)
    ax.set_ylim(0.0, 1550.0)
    ax.set_ylabel(r"$B_1/2\pi$ (Hz)")
    _title(ax, "射频", "200 µs hard pulse. 90° is 1250 Hz; 30° is one third.")
    ax.legend(frameon=False, loc="upper right")
    _polish(ax)

    ax = axes[2]
    ax.axvspan(
        (wave_90["adc_start_s"] - t_center) * 1e3,
        (wave_90["adc_end_s"] - t_center) * 1e3,
        color=GREEN,
        alpha=0.18,
        zorder=0,
    )
    ax.plot([0.0], [0.5], marker="o", color=BLUE, ms=6)
    ax.plot(
        [0.0, (wave_90["adc_end_s"] - t_center) * 1e3],
        [0.5, 0.5],
        color=INK,
        lw=1.05,
    )
    ax.text(
        0.5 * (wave_90["adc_start_s"] + wave_90["adc_end_s"] - 2.0 * t_center) * 1e3,
        0.68,
        f"N = {SET_A_N_ADC}, dwell {SET_A_DWELL_S * 1e3:.1f} ms",
        ha="center",
        color=GREEN,
        fontsize=8,
    )
    ax.set_xlim(-8.0, (wave_90["adc_end_s"] - t_center) * 1e3 + 8.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_yticks([])
    ax.set_xlabel("Time after the RF center (ms)")
    ax.set_ylabel("ADC")
    _title(ax, "自由感应衰减窗口", "Set-A window. No readout gradient.")
    _polish(ax)

    _suptitle(fig, f"{TITLE_ZH}\nOne hard pulse. No gradient. The ADC reads the FID.", size=13)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _draw_vector(ax, my: float, mz: float, color: str, label: str) -> None:
    arrow = FancyArrowPatch(
        (0.0, 0.0),
        (my, mz),
        arrowstyle="-|>",
        mutation_scale=12,
        lw=1.4,
        color=color,
        zorder=4,
    )
    ax.add_patch(arrow)
    if label:
        ax.text(my * 1.08, mz * 1.08, label, color=color, fontsize=8, ha="center", va="center")


def render_f2_rf_flip(path: Path, bundle: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rf_90 = bundle["rf_90"]
    rf_30 = bundle["rf_30"]
    theta = np.linspace(0.0, 0.5 * np.pi, 200)

    plt.close("all")
    fig = plt.figure(figsize=(11.6, 6.6), dpi=160, layout="constrained")
    grid = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.0])
    ax = fig.add_subplot(grid[0, 0])
    ax_t = fig.add_subplot(grid[0, 1])

    ax.plot(-np.sin(theta), np.cos(theta), color="#d0d0d0", lw=1.0, zorder=1)
    ax.axhline(0.0, color="#e4e4e4", lw=0.6)
    ax.axvline(0.0, color="#e4e4e4", lw=0.6)
    ax.plot(rf_90["my"], rf_90["mz"], color=BLUE, lw=1.5, label="90° path", zorder=3)
    ax.plot(rf_30["my"], rf_30["mz"], color=ORANGE, lw=1.5, label="30° path", zorder=3)
    ax.plot(rf_90["my"], rf_90["mz"], ls="none", marker="o", ms=2.4, color=BLUE, zorder=3)
    ax.plot(rf_30["my"], rf_30["mz"], ls="none", marker="o", ms=2.4, color=ORANGE, zorder=3)
    _draw_vector(ax, 0.0, 1.0, MUTED, "")
    _draw_vector(ax, float(rf_90["my_after"]), float(rf_90["mz_after"]), BLUE, "")
    _draw_vector(ax, float(rf_30["my_after"]), float(rf_30["mz_after"]), ORANGE, "")
    ax.text(0.08, 1.08, "start", color=MUTED, fontsize=8, ha="left")
    ax.text(-1.02, -0.14, "90°", color=BLUE, fontsize=8, ha="center")
    ax.text(-0.62, 0.92, "30°", color=ORANGE, fontsize=8, ha="left")
    ax.set_xlim(-1.25, 0.45)
    ax.set_ylim(-0.25, 1.25)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(r"$M_y / M_0$")
    ax.set_ylabel(r"$M_z / M_0$")
    _title(ax, "射频翻转", "The pulse rotates M in the My–Mz plane")
    ax.legend(frameon=False, loc="lower left")
    _polish(ax)

    t_us = rf_90["fraction"] * RF_DURATION_S * 1e6
    ax_t.plot(t_us, rf_90["mz"], color=BLUE, lw=1.4, label=r"90°  $M_z$")
    ax_t.plot(t_us, rf_90["mxy"], color=BLUE, lw=1.4, ls="--", label=r"90°  $|M_{xy}|$")
    ax_t.plot(t_us, rf_30["mz"], color=ORANGE, lw=1.4, label=r"30°  $M_z$")
    ax_t.plot(t_us, rf_30["mxy"], color=ORANGE, lw=1.4, ls="--", label=r"30°  $|M_{xy}|$")
    ax_t.set_xlim(0.0, RF_DURATION_S * 1e6)
    ax_t.set_ylim(-0.05, 1.12)
    ax_t.set_xlabel("Time from the start of the hard pulse (µs)")
    ax_t.set_ylabel(r"$M / M_0$")
    _title(ax_t, "翻转过程", "Mz falls as |Mxy| rises")
    ax_t.legend(frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.52, 0.98))
    ax_t.text(
        0.03,
        0.08,
        "40 sub-pulses of the same hard pulse\n"
        f"after 90°: Mz = {rf_90['mz_after']:.4f}, |Mxy| = {rf_90['mxy_after']:.4f}\n"
        f"after 30°: Mz = {rf_30['mz_after']:.4f}, |Mxy| = {rf_30['mxy_after']:.4f}",
        transform=ax_t.transAxes,
        ha="left",
        va="bottom",
        fontsize=8,
        color=MUTED,
    )
    _polish(ax_t)
    _suptitle(fig, TITLE_ZH, size=13)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def render_f3_relaxation(path: Path, bundle: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rec_90 = bundle["recovery_90"]
    rec_30 = bundle["recovery_30"]
    fid_90 = bundle["fid_90"]
    fid_30 = bundle["fid_30"]

    plt.close("all")
    fig, axes = plt.subplots(2, 1, figsize=(10.8, 7.2), dpi=160, layout="constrained")

    ax = axes[0]
    t90 = np.asarray(rec_90["time_s"])
    t30 = np.asarray(rec_30["time_s"])
    mz90_model = 1.0 - np.exp(-t90 / T1_S)
    mz30_eq = float(np.cos(np.deg2rad(FLIP_OTHER_DEG)))
    mz30_model = 1.0 - (1.0 - mz30_eq) * np.exp(-t30 / T1_S)
    ax.plot(t90, rec_90["mz"], color=BLUE, lw=1.4, label="90°, simulation")
    ax.plot(t30, rec_30["mz"], color=ORANGE, lw=1.4, label="30°, simulation")
    ax.plot(t90, mz90_model, color=BLUE, lw=0.9, ls="--", label="90°, analytical check")
    ax.plot(t30, mz30_model, color=ORANGE, lw=0.9, ls="--", label="30°, analytical check")
    ax.axvline(T1_S, color=MUTED, lw=0.8, ls=":")
    ax.set_xlim(0.0, RECOVERY_DURATION_S)
    ax.set_ylim(-0.05, 1.08)
    ax.set_xlabel("Time after the RF center (s)")
    ax.set_ylabel(r"$M_z / M_0$")
    _title(ax, "T1 恢复", "Mz returns toward 1. Teaching T1 = 1.0 s")
    ax.legend(frameon=False, ncol=2, loc="lower right")
    ax.text(
        T1_S + 0.06,
        0.18,
        "t = T1",
        color=MUTED,
        fontsize=8,
    )
    _polish(ax)

    ax = axes[1]
    t90_ms = np.asarray(fid_90["time_s"]) * 1e3
    t30_ms = np.asarray(fid_30["time_s"]) * 1e3
    ax.plot(t90_ms, np.abs(fid_90["signal"]), color=BLUE, lw=1.35, label="90°, |ADC|")
    ax.plot(t30_ms, np.abs(fid_30["signal"]), color=ORANGE, lw=1.35, label="30°, |ADC|")
    t2_ms = T2_S * 1e3
    ax.axvline(t2_ms, color=MUTED, lw=0.8, ls=":")
    ax.set_xlim(0.0, SET_A_ADC_DURATION_S * 1e3)
    ax.set_ylim(0.0, 1.12)
    ax.set_xlabel("Time after the RF center (ms)")
    ax.set_ylabel(r"$|M_{xy}| / M_0$")
    _title(ax, "T2 衰减", "The transverse magnetization is the FID. Teaching T2 = 150 ms")
    ax.legend(frameon=False, loc="upper right")
    ax.text(t2_ms + 4.0, 0.55, "t = T2", color=MUTED, fontsize=8)
    ax.text(
        0.98,
        0.78,
        "30° starts near sin 30° = 0.5\n90° starts near 1",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8,
        color=MUTED,
    )
    _polish(ax)
    _suptitle(fig, TITLE_ZH, size=13)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def render_f4_fid_spectrum(path: Path, bundle: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fid = bundle["fid_90"]
    time_ms = np.asarray(fid["time_s"]) * 1e3
    signal = np.asarray(fid["signal"])
    freq = np.asarray(fid["freq_hz"])
    mag = np.asarray(fid["magnitude"])

    plt.close("all")
    fig = plt.figure(figsize=(11.6, 6.4), dpi=160, layout="constrained")
    grid = fig.add_gridspec(1, 2, width_ratios=[1.15, 1.0])
    ax_t = fig.add_subplot(grid[0, 0])
    ax_f = fig.add_subplot(grid[0, 1])

    ax_t.axhline(0.0, color="#d0d0d0", lw=0.7, zorder=0)
    ax_t.plot(time_ms, np.real(signal), color=BLUE, lw=1.2, label="real")
    ax_t.plot(time_ms, np.imag(signal), color=RED, lw=1.05, label="imaginary")
    ax_t.plot(time_ms, np.abs(signal), color=INK, lw=1.1, ls="--", label="magnitude")
    ax_t.set_xlim(float(time_ms[0]), float(time_ms[-1]))
    ax_t.set_xlabel("Time after the RF center (ms)")
    ax_t.set_ylabel("ADC")
    _title(ax_t, "自由感应衰减", "90° FID. Water at 0 Hz. One real decay.")
    ax_t.legend(frameon=False, loc="upper right")
    _polish(ax_t)

    ax_f.plot(freq, mag, color=INK, lw=1.15)
    ax_f.axvline(0.0, color=BLUE, lw=0.8, ls="--")
    ax_f.set_xlim(-1000.0, 1000.0)
    ax_f.set_ylim(0.0, float(mag.max()) * 1.18)
    ax_f.set_xlabel("Frequency (Hz)")
    ax_f.set_ylabel("|FFT(ADC)|")
    _title(ax_f, "频谱", "The line is at 0 Hz")
    ax_f.text(
        0.98,
        0.95,
        "No apodization\nNo zero-filling\nN = 512, dwell 0.5 ms",
        transform=ax_f.transAxes,
        ha="right",
        va="top",
        fontsize=8,
        color=MUTED,
    )
    _polish(ax_f)
    _suptitle(fig, f"{TITLE_ZH}\nThe FID is the decaying transverse magnetization.", size=13)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _public_rf(rf: dict) -> dict:
    return {
        "flip_deg": rf["flip_deg"],
        "n_subpulses": rf["n_subpulses"],
        "mz_after": rf["mz_after"],
        "mxy_after": rf["mxy_after"],
        "my_after": rf["my_after"],
        "max_abs_path_error": rf["max_abs_path_error"],
        "adc_match_max_abs": rf["adc_match_max_abs"],
        "first_adc_real": float(np.real(rf["first_adc"])),
        "first_adc_imag": float(np.imag(rf["first_adc"])),
    }


def _public_fid(fid: dict) -> dict:
    wave = fid["waveform"]
    return {
        "flip_deg": fid["flip_deg"],
        "builder": fid["builder"],
        "samples_onres": fid["samples_onres"],
        "n_adc": fid["n_adc"],
        "dwell_s": fid["dwell_s"],
        "adc_duration_s": SET_A_ADC_DURATION_S,
        "rf_duration_s": RF_DURATION_S,
        "rf_amplitude_hz": wave["amplitude_hz"],
        "mz_after_rf": fid["mz_after_rf"],
        "mxy_after_rf": fid["mxy_after_rf"],
        "my_after_rf": fid["my_after_rf"],
        "t_first_s": fid["t_first_s"],
        "first_sample_real": fid["first_sample_real"],
        "first_sample_imag": fid["first_sample_imag"],
        "peak_hz": fid["peak_hz"],
        "peak_magnitude": fid["peak_magnitude"],
        "max_abs_model_error": fid["max_abs_model_error"],
        "adc_match_max_abs": fid["adc_match_max_abs"],
        "t2_sample_s": fid["t2_sample_s"],
        "mxy_at_t2": fid["mxy_at_t2"],
        "mxy_at_t2_over_first": fid["mxy_at_t2_over_first"],
        "apodization": "none",
        "zero_filling": "none",
    }


def _public_recovery(rec: dict) -> dict:
    return {
        "flip_deg": rec["flip_deg"],
        "n_adc": rec["n_adc"],
        "dwell_s": rec["dwell_s"],
        "duration_s": rec["duration_s"],
        "mz_after_rf": rec["mz_after_rf"],
        "mxy_after_rf": rec["mxy_after_rf"],
        "t1_sample_s": rec["t1_sample_s"],
        "mz_at_t1": rec["mz_at_t1"],
        "mz_model_at_t1": rec["mz_model_at_t1"],
        "max_abs_mz_model_error": rec["max_abs_mz_model_error"],
        "adc_match_max_abs": rec["adc_match_max_abs"],
        "mz_end": rec["mz_end"],
    }


def teaching_document(bundle: dict) -> dict:
    return {
        "method": "bloch_rf_t1_t2_fid",
        "scope": SCOPE,
        "title_zh": TITLE_ZH,
        "heading": HEADING,
        "seed": int(bundle["seed"]),
        "packages": bundle["versions"],
        "parameters_note": PARAMETERS_NOTE,
        "not_this_article": NOT_THIS_ARTICLE,
        "field": {
            "B0_T": B0_TESLA,
            "gamma_bar_Hz_per_T": GAMMA_BAR_1H_HZ_PER_T,
            "f0_Hz": F0_HZ,
            "water_ppm": WATER_PPM,
            "water_Hz": 0.0,
        },
        "isochromat": {
            "n_isochromats": 1,
            "PD": PD,
            "T1_s": T1_S,
            "T2_s": T2_S,
            "T1_T2_note": "Teaching values, not measured tissue values.",
            "position_m": [0.0, 0.0, 0.0],
            "mrzero_B0_Hz": 0.0,
        },
        "rf_flip": {
            "duration_s": RF_DURATION_S,
            "samples_onres": RF_SAMPLES,
            "flip_90": _public_rf(bundle["rf_90"]),
            "flip_30": _public_rf(bundle["rf_30"]),
            "note": (
                "The FID uses samples_onres = 1, one instantaneous rotation at "
                "the pulse center. The RF figure splits the same hard pulse "
                "into 40 sub-pulses so the rotation can be drawn."
            ),
        },
        "fid_90": _public_fid(bundle["fid_90"]),
        "fid_30": _public_fid(bundle["fid_30"]),
        "recovery_90": _public_recovery(bundle["recovery_90"]),
        "recovery_30": _public_recovery(bundle["recovery_30"]),
        "simulation": {
            "engine": "MRzeroCore.isochromat_sim",
            "magnetization": (
                "Mx, My, and Mz are the isochromat state of the same Bloch "
                "operators that isochromat_sim uses. The plotted FID is the "
                "isochromat_sim ADC."
            ),
            "backend": "pulseq_rs",
            "exact_trajectories": True,
            "samples_onres_fid": SAMPLES_ONRES_FID,
            "samples_onres_rf_figure": RF_SAMPLES,
            "spin_count": SPIN_COUNT,
            "T2dash_s": T2DASH_S,
            "perfect_spoiling": False,
            "noise": "none",
            "gradients": False,
        },
        "analytical_check": (
            "Dashed curves, when drawn, are the analytical Bloch solution. "
            "They are a comparison. The solid curves are the simulation."
        ),
        "limits": [
            "Teaching T1 and T2, not measured tissue values.",
            "T2* was not simulated.",
            "One excitation from equilibrium. No steady state.",
            "No EPG, no echo train, and no stimulated echo.",
            "No spatial encoding.",
            "ADC means the sampled signal points, not an apparent diffusion coefficient.",
        ],
        "figures": list(FIGURE_NAMES),
    }


def write_json(path: Path, document: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=2) + "\n")


def run_all_figures(*, seed: int = DEMO_SEED, out_dir: Path) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(_RC):
        bundle = run_bloch(seed=seed)
        render_f1_sequence(out_dir / FIGURE_NAMES[0], bundle)
        render_f2_rf_flip(out_dir / FIGURE_NAMES[1], bundle)
        render_f3_relaxation(out_dir / FIGURE_NAMES[2], bundle)
        render_f4_fid_spectrum(out_dir / FIGURE_NAMES[3], bundle)
        bundle["figure_names"] = list(FIGURE_NAMES)
        write_json(out_dir / "bloch_equation.json", teaching_document(bundle))
        return bundle
