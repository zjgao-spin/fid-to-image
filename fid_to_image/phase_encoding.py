"""Cartesian phase encoding of water objects.

pypulseq repeats a 90° hard pulse, a phase-encode blip, and the centered
readout. MRzero-Core ``isochromat_sim`` returns the ADC samples. One line is
one ky. A NumPy 2D FFT of those samples, with no apodization and no
zero-filling, puts each object on the prescribed (x, y), or on the coordinate
folded into the phase-encode field of view.

Every object is water (4.70 ppm = 0 Hz). Positions and PD are prescribed
teaching values. The discrete sum along the played k-space trajectory is a
check and is not drawn.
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
from matplotlib.patches import Rectangle

from fid_to_image.fid_spectrum import (
    B0_TESLA,
    F0_HZ,
    GAMMA_BAR_1H_HZ_PER_T,
    WATER_PPM,
)
from fid_to_image.frequency_encoding import READOUT_SIGN, wrap_fov
from fid_to_image.sequences import phase_encode_cartesian, phase_encode_ordinates

DEMO_SEED = 42
N_READ = 32
N_PHASE = 32
DWELL_S = 20e-6
FOV_X_M = 0.16
FOV_Y_M = 0.16
FOV_Y_NARROW_M = 0.08
RECOVERY_S = 15.0
RF_DURATION_S = 200e-6
T1_PLACEHOLDER_S = 1.0
T2_ROD_S = 0.150
T2DASH_S = 1.0e6
DIFFUSION = 0.0
B1 = 1.0
SPIN_COUNT = 1
NYQUIST_PER_M = 1.0e9
POSITION_TOLERANCE_M = 1e-5
MODEL_ERROR_MAX = 1e-4

SCOPE = (
    "Cartesian phase encoding of water objects. A blip before the readout "
    "sets ky, and repeating the readout while stepping that blip fills "
    "k-space one line at a time. ADC means sampled signal points, not a "
    "diffusion coefficient. No slice select, no 180°, and no chemical shift."
)

SIGN_CONVENTION = (
    "MRzero applies exp(-i 2π (kx x + ky y)) with k = ∫ (γ/2π) G dt. "
    "The gradient moment used here is the moment after that line's excitation. "
    "The readout plateau is Gx = -|Gx|, with |Gx| = BW / ((γ/2π) FOV_x) and "
    "BW = 1/dwell, the same rule as the frequency-encoding demo. "
    "ky[n] = (Ny/2 - 1/2 - n) / FOV_y, so the first line is positive ky and "
    "Δky = -1/FOV_y. The first Gy is positive. "
    "The 2D FFT is fftshift(fft2) of the ADC matrix in acquisition order. "
    "x = f_fft / ((γ/2π)|Gx|) and y = ν_y · FOV_y, where ν_y is "
    "fftshift(fftfreq(Ny)) in cycles per line. fftfreq is not reversed. "
    "Water's chemical shift is 0 Hz, so every object's MRzero B0 is 0."
)

FOV_FORMULA = (
    "FOV_x = BW / ((γ/2π) |Gx|), BW = 1/dwell. "
    "FOV_y = 1/|Δky|, Δky = -1/FOV_y. "
    "A y outside [-FOV_y/2, FOV_y/2) folds by whole multiples of FOV_y. x is unchanged."
)

PARAMETERS_NOTE = "Positions and PD are prescribed teaching values."

TITLE_ZH = "相位编码：k 空间怎样从一条线铺成一张面"


@dataclass(frozen=True)
class WaterObject:
    name: str
    x_m: float
    y_m: float
    pd: float
    t2_s: float = T2_ROD_S
    t1_s: float = T1_PLACEHOLDER_S

    @property
    def x_cm(self) -> float:
        return float(self.x_m) * 100.0

    @property
    def y_cm(self) -> float:
        return float(self.y_m) * 100.0


# Inside a 16 cm square, off the axes enough that x and y cannot be swapped.
MAIN_OBJECTS: tuple[WaterObject, ...] = (
    WaterObject("x-4_y-2", -0.04, -0.02, 1.00),
    WaterObject("x0_y0", 0.00, 0.00, 0.70),
    WaterObject("x+3_y+4", 0.03, 0.04, 0.40),
)
# +10 cm is outside ±8 cm and wraps to +10 − 16 = −6 cm. x stays +2 cm.
ALIAS_OBJECTS: tuple[WaterObject, ...] = MAIN_OBJECTS + (
    WaterObject("x+2_y+10", 0.02, 0.10, 0.85),
)
# +6 cm is inside ±8 cm and outside ±4 cm, so it wraps when FOV_y = 8 cm.
FOV_OBJECTS: tuple[WaterObject, ...] = (
    WaterObject("x-4_y-3", -0.04, -0.03, 1.00),
    WaterObject("x0_y+3", 0.00, 0.03, 0.70),
    WaterObject("x+3_y+6", 0.03, 0.06, 0.55),
)

OBJECT_COLOR = {
    "x-4_y-2": "#4C72B0",
    "x0_y0": "#55A868",
    "x+3_y+4": "#C44E52",
    "x+2_y+10": "#DD8452",
    "x-4_y-3": "#4C72B0",
    "x0_y+3": "#55A868",
    "x+3_y+6": "#DD8452",
}


def _package_versions() -> dict[str, str]:
    return {
        "MRzeroCore": version("MRzeroCore"),
        "pypulseq": version("pypulseq"),
        "numpy": version("numpy"),
        "torch": version("torch"),
    }


def reconstruct(
    signal: np.ndarray,
    *,
    dwell_s: float,
    g_abs_t_per_m: float,
    fov_y_m: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """2D FFT of one Cartesian acquisition. No apodization and no zero-fill.

    ``signal`` is ``(n_phase, n_read)`` in acquisition order. Returns
    ``(x_m, y_m, image)`` with ``image`` the same shape as ``signal``.
    """
    signal = np.asarray(signal, dtype=np.complex128)
    if signal.ndim != 2:
        raise ValueError(f"signal must be 2D, got shape {signal.shape}")
    n_phase, n_read = signal.shape
    image = np.fft.fftshift(np.fft.fft2(signal))
    freq_hz = np.fft.fftshift(np.fft.fftfreq(n_read, d=float(dwell_s)))
    x_m = freq_hz / (GAMMA_BAR_1H_HZ_PER_T * float(g_abs_t_per_m))
    y_m = np.fft.fftshift(np.fft.fftfreq(n_phase, d=1.0)) * float(fov_y_m)
    return x_m, y_m, image


def peak_near_2d(
    x_m: np.ndarray,
    y_m: np.ndarray,
    magnitude: np.ndarray,
    x_expected_m: float,
    y_expected_m: float,
    half_x_m: float,
    half_y_m: float,
) -> tuple[float, float, float]:
    """Return (x, y, magnitude) of the strongest bin near the expected point."""
    x_m = np.asarray(x_m, dtype=np.float64)
    y_m = np.asarray(y_m, dtype=np.float64)
    magnitude = np.asarray(magnitude, dtype=np.float64)
    mask = (np.abs(x_m[None, :] - float(x_expected_m)) <= float(half_x_m)) & (
        np.abs(y_m[:, None] - float(y_expected_m)) <= float(half_y_m)
    )
    if not np.any(mask):
        raise RuntimeError(
            f"no FFT bin within ({half_x_m}, {half_y_m}) m of "
            f"({x_expected_m}, {y_expected_m}) m"
        )
    masked = np.where(mask, magnitude, -np.inf)
    iy, ix = np.unravel_index(int(np.argmax(masked)), magnitude.shape)
    return float(x_m[ix]), float(y_m[iy]), float(magnitude[iy, ix])


def one_line_localization(
    signal: np.ndarray,
    x_m: np.ndarray,
    y_m: np.ndarray,
    *,
    x_expected_m: float,
    y_expected_m: float,
    dwell_s: float,
    g_abs_t_per_m: float,
    fov_y_m: float,
) -> dict:
    """Compare a single ky line with the full plane at one object's x column.

    One nonzero ky row has a flat magnitude along y. The full plane peaks at
    the prescribed y.
    """
    signal = np.asarray(signal, dtype=np.complex128)
    one = np.zeros_like(signal)
    one[0] = signal[0]
    _, _, image_one = reconstruct(
        one, dwell_s=dwell_s, g_abs_t_per_m=g_abs_t_per_m, fov_y_m=fov_y_m
    )
    _, _, image_all = reconstruct(
        signal, dwell_s=dwell_s, g_abs_t_per_m=g_abs_t_per_m, fov_y_m=fov_y_m
    )
    ix = int(np.argmin(np.abs(np.asarray(x_m) - float(x_expected_m))))
    iy = int(np.argmin(np.abs(np.asarray(y_m) - float(y_expected_m))))
    column_one = np.abs(image_one[:, ix])
    column_all = np.abs(image_all[:, ix])
    floor = float(np.min(column_one))
    peak = float(column_all[iy])
    others = np.delete(column_all, iy)
    return {
        "name": "x+3_y+4",
        "x_m": float(x_m[ix]),
        "y_m": float(y_m[iy]),
        "one_line_max_over_min": float(np.max(column_one) / floor),
        "full_peak": peak,
        "full_peak_over_next": float(peak / float(np.max(others))),
    }


def _write_seq(seq, seq_path: Path | None) -> Path:
    own = seq_path is None
    if own:
        handle, name = tempfile.mkstemp(prefix="phase_encoding_", suffix=".seq")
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


def _adc_lines(mrseq, n_phase: int, n_read: int):
    if len(mrseq) != int(n_phase):
        raise RuntimeError(f"expected {n_phase} excitations, got {len(mrseq)}")
    times = []
    kx_rows = []
    ky_rows = []
    flips = []
    grad_max = 0.0
    for rep in mrseq:
        gradm = rep.gradm.detach().cpu().double().numpy()
        cumulative = np.cumsum(gradm, axis=0)
        adc = rep.adc_usage.detach().cpu().numpy() > 0
        time_s = np.cumsum(rep.event_time.detach().cpu().double().numpy())[adc]
        if time_s.size != int(n_read):
            raise RuntimeError(f"expected {n_read} ADC samples on a line, got {time_s.size}")
        times.append(np.ascontiguousarray(time_s, dtype=np.float64))
        kx_rows.append(np.ascontiguousarray(cumulative[adc, 0], dtype=np.float64))
        ky_rows.append(np.ascontiguousarray(cumulative[adc, 1], dtype=np.float64))
        flips.append(float(rep.pulse.angle.detach().cpu()))
        grad_max = max(grad_max, float(rep.gradm.abs().max().detach().cpu()))
    time0 = times[0]
    for time_s in times[1:]:
        if float(np.max(np.abs(time_s - time0))) > 1e-8:
            raise RuntimeError("ADC times differ between phase-encode lines")
    if float(np.max(np.abs(np.asarray(flips) - flips[0]))) > 1e-5:
        raise RuntimeError("excitations do not share one flip angle")
    return (
        time0,
        np.stack(kx_rows),
        np.stack(ky_rows),
        float(flips[0]),
        grad_max,
    )


def _build_phantom(objects: Sequence[WaterObject]) -> mr0.CustomVoxelPhantom:
    return mr0.CustomVoxelPhantom(
        pos=[[float(obj.x_m), float(obj.y_m), 0.0] for obj in objects],
        PD=[float(obj.pd) for obj in objects],
        T1=[float(obj.t1_s) for obj in objects],
        T2=[float(obj.t2_s) for obj in objects],
        T2dash=T2DASH_S,
        D=DIFFUSION,
        B0=[0.0 for _ in objects],
        B1=B1,
    )


def _simulate(mrseq, objects: Sequence[WaterObject], n_phase: int, n_read: int) -> np.ndarray:
    phantom = _build_phantom(objects)
    data = phantom.build()
    data.voxel_pos = data.voxel_pos.float()
    data.nyquist = torch.tensor([NYQUIST_PER_M, NYQUIST_PER_M, NYQUIST_PER_M])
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
    samples = np.squeeze(np.asarray(signal.detach().cpu().numpy()))
    if samples.size != int(n_phase) * int(n_read):
        raise RuntimeError(f"unexpected signal size {samples.size}")
    samples = np.ascontiguousarray(samples.reshape(int(n_phase), int(n_read)))
    return samples.astype(np.complex128, copy=False)


def _object_records(
    objects: Sequence[WaterObject],
    x_m: np.ndarray,
    y_m: np.ndarray,
    magnitude: np.ndarray,
    *,
    fov_y_m: float,
    delta_x_m: float,
    delta_y_m: float,
) -> list[dict]:
    rows = []
    half_x = 0.45 * float(delta_x_m)
    half_y = 0.45 * float(delta_y_m)
    for obj in objects:
        wrapped = wrap_fov(obj.y_m, fov_y_m)
        x_hat, y_hat, height = peak_near_2d(
            x_m, y_m, magnitude, obj.x_m, wrapped, half_x, half_y
        )
        rows.append(
            {
                "name": obj.name,
                "x_m": float(obj.x_m),
                "y_m": float(obj.y_m),
                "x_cm": obj.x_cm,
                "y_cm": obj.y_cm,
                "y_wrapped_m": float(wrapped),
                "y_wrapped_cm": float(wrapped) * 100.0,
                "x_reconstructed_m": x_hat,
                "y_reconstructed_m": y_hat,
                "x_reconstructed_cm": x_hat * 100.0,
                "y_reconstructed_cm": y_hat * 100.0,
                "peak_magnitude": height,
                "PD": float(obj.pd),
                "T2_s": float(obj.t2_s),
                "T1_s": float(obj.t1_s),
                "mrzero_B0_Hz": 0.0,
            }
        )
    return rows


def run_phase_encode(
    *,
    seed: int = DEMO_SEED,
    objects: Sequence[WaterObject] = MAIN_OBJECTS,
    n_read: int = N_READ,
    n_phase: int = N_PHASE,
    dwell_s: float = DWELL_S,
    fov_x_m: float = FOV_X_M,
    fov_y_m: float = FOV_Y_M,
    seq_path: Path | None = None,
) -> dict:
    """Simulate one Cartesian phase-encode loop and FFT it onto (x, y)."""
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    objects = tuple(objects)
    seq, meta = phase_encode_cartesian(
        n_read=int(n_read),
        n_phase=int(n_phase),
        dwell_s=float(dwell_s),
        fov_x_m=float(fov_x_m),
        fov_y_m=float(fov_y_m),
        readout_sign=READOUT_SIGN,
        recovery_s=RECOVERY_S,
        flip_deg=90.0,
        rf_duration=RF_DURATION_S,
        b0_tesla=B0_TESLA,
        gamma_hz_per_t=GAMMA_BAR_1H_HZ_PER_T,
    )
    own = seq_path is None
    path = _write_seq(seq, seq_path)
    try:
        mrseq = _import_mrseq(path)
    finally:
        if own:
            path.unlink(missing_ok=True)
    time_s, kx_adc, ky_adc, flip_rad, grad_max = _adc_lines(mrseq, int(n_phase), int(n_read))
    prescribed = np.asarray(phase_encode_ordinates(int(n_phase), float(fov_y_m)))
    ky_line = ky_adc.mean(axis=1)
    if float(np.max(np.abs(ky_adc - ky_line[:, None]))) > 1e-4:
        raise RuntimeError("ky is not constant along a readout")
    # MRzero stores moments in float32. At |ky| ~ 200 1/m the absolute
    # error is a few times 10^-4, far below one ky step.
    if float(np.max(np.abs(ky_line - prescribed))) > 1e-3:
        raise RuntimeError("played ky left the prescribed ordinates")
    if float(np.max(np.abs(kx_adc - kx_adc[0][None, :]))) > 1e-4:
        raise RuntimeError("kx differs between phase-encode lines")
    samples = _simulate(mrseq, objects, int(n_phase), int(n_read))
    model = np.zeros_like(samples)
    for obj in objects:
        envelope = float(obj.pd) * np.sin(flip_rad) * np.exp(-time_s / float(obj.t2_s))
        phase = kx_adc * float(obj.x_m) + ky_adc * float(obj.y_m)
        model += envelope[None, :] * np.exp(-1j * 2.0 * np.pi * phase)
    max_abs_error = float(np.max(np.abs(samples - model)))
    x_m, y_m, image = reconstruct(
        samples,
        dwell_s=float(meta["dwell_s"]),
        g_abs_t_per_m=float(meta["g_abs_T_per_m"]),
        fov_y_m=float(meta["fov_y_m"]),
    )
    if image.shape != samples.shape:
        raise RuntimeError("FFT shape left the acquisition shape")
    magnitude = np.abs(image)
    records = _object_records(
        objects,
        x_m,
        y_m,
        magnitude,
        fov_y_m=float(fov_y_m),
        delta_x_m=float(meta["delta_x_m"]),
        delta_y_m=float(meta["delta_y_m"]),
    )
    return {
        "seed": int(seed),
        "sequence": seq,
        "meta": meta,
        "time_s": time_s,
        "signal": samples,
        "kx_adc_per_m": kx_adc,
        "ky_adc_per_m": ky_adc,
        "ky_line_per_m": ky_line,
        "x_m": x_m,
        "y_m": y_m,
        "image": image,
        "magnitude": magnitude,
        "measured_dwell_s": float(np.median(np.diff(time_s))),
        "flip_rad": flip_rad,
        "gradient_moment_max_abs": grad_max,
        "max_abs_error": max_abs_error,
        "objects": records,
        "versions": _package_versions(),
    }


def _cm(x_m: float) -> str:
    cm = float(x_m) * 100.0
    if abs(cm) < 0.05:
        return "0.0"
    text = f"{cm:+.1f}"
    return text.replace("-", "−")


def _bin_edges(centers: np.ndarray) -> tuple[float, float]:
    centers = np.asarray(centers, dtype=np.float64)
    step = float(centers[1] - centers[0])
    first = float(centers[0] - 0.5 * step)
    last = float(centers[-1] + 0.5 * step)
    return min(first, last), max(first, last)


def _integrate_vertices(time_s: np.ndarray, gradient_hz_per_m: np.ndarray) -> np.ndarray:
    time_s = np.asarray(time_s, dtype=np.float64)
    gradient_hz_per_m = np.asarray(gradient_hz_per_m, dtype=np.float64)
    moment = 0.5 * (gradient_hz_per_m[:-1] + gradient_hz_per_m[1:]) * np.diff(time_s)
    return np.concatenate([[0.0], np.cumsum(moment)])


def _trap_vertices(t0: float, amplitude: float, rise: float, flat: float, fall: float):
    t0 = float(t0)
    rise = float(rise)
    flat = float(flat)
    fall = float(fall)
    times = [t0, t0 + rise]
    values = [0.0, float(amplitude)]
    if flat > 0.0:
        times.append(t0 + rise + flat)
        values.append(float(amplitude))
    times.append(t0 + rise + flat + fall)
    values.append(0.0)
    return np.asarray(times), np.asarray(values)


def _draw_fov(ax, fov_x_cm: float, fov_y_cm: float) -> None:
    half_x = 0.5 * float(fov_x_cm)
    half_y = 0.5 * float(fov_y_cm)
    ax.add_patch(
        Rectangle(
            (-half_x, -half_y),
            float(fov_x_cm),
            float(fov_y_cm),
            fill=False,
            ls="--",
            lw=0.9,
            ec="#4C72B0",
            zorder=4,
        )
    )


def _label_offsets(name: str) -> tuple[float, float, str, str]:
    table = {
        "x-4_y-2": (-0.35, -0.55, "right", "top"),
        "x0_y0": (0.30, 0.35, "left", "bottom"),
        "x+3_y+4": (0.30, 0.30, "left", "bottom"),
        "x+2_y+10": (0.35, 0.15, "left", "bottom"),
        "x-4_y-3": (-0.30, -0.45, "right", "top"),
        "x0_y+3": (0.30, 0.30, "left", "bottom"),
        "x+3_y+6": (0.35, 0.25, "left", "bottom"),
    }
    return table[name]


def render_f1_sequence(path: Path, result: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    seq = result["sequence"]
    meta = result["meta"]
    gamma = float(meta["gamma_hz_per_t"])
    durations = [float(value) for value in meta["block_durations_s"]]
    edges = np.cumsum([0.0, *durations])
    t_end_s = float(edges[4])

    wave, _tfp_ex, _tfp_ref, t_adc, _fp_adc = seq.waveforms_and_times()
    gx = np.asarray(wave[0], dtype=np.float64)
    t_g = gx[0]
    g_hz = gx[1]
    keep = t_g <= t_end_s + 1e-9
    t_g = t_g[keep]
    g_hz = g_hz[keep]
    if t_g.size == 0 or t_g[0] > 0.0:
        t_g = np.concatenate([[0.0], t_g])
        g_hz = np.concatenate([[0.0], g_hz])
    if t_g[-1] < t_end_s:
        t_g = np.concatenate([t_g, [t_end_s]])
        g_hz = np.concatenate([g_hz, [0.0]])
    t_adc = np.asarray(t_adc, dtype=np.float64).reshape(-1)
    t_adc = t_adc[t_adc <= t_end_s + 1e-9]
    kx = _integrate_vertices(t_g, g_hz)

    gy_start = float(edges[1])
    highlight = {0, int(meta["n_phase"]) // 2 - 1, int(meta["n_phase"]) - 1}
    plt.close("all")
    fig, axes = plt.subplots(5, 1, figsize=(9.6, 9.4), dpi=120, sharex=True)

    ax = axes[0]
    rf0 = float(meta["rf_delay_s"]) * 1e3
    rf1 = (float(meta["rf_delay_s"]) + float(meta["rf_duration_s"])) * 1e3
    ax.fill_between([rf0, rf1], [0.0, 0.0], [1.0, 1.0], color="#4C72B0", zorder=2)
    ax.plot([rf0, rf0, rf1, rf1], [0.0, 1.0, 1.0, 0.0], color="#4C72B0", lw=1.2)
    ax.set_ylim(-0.15, 1.45)
    ax.set_yticks([0.0, 1.0])
    ax.set_yticklabels(["0", "90°"])
    ax.set_ylabel("RF")
    ax.text(rf1 + 0.05, 1.02, "200 µs, repeated", fontsize=8, color="#4C72B0", va="bottom")
    ax.text(
        0.98,
        0.12,
        "15 s wait between excitations is not shown",
        transform=ax.transAxes,
        ha="right",
        fontsize=8,
        color="#333333",
    )

    ax = axes[1]
    ax.axhline(0.0, color="#b0b0b0", lw=0.8, zorder=0)
    ax.axvspan(float(t_adc[0]) * 1e3, float(t_adc[-1]) * 1e3, color="#55A868", alpha=0.12, zorder=0)
    for index, step in enumerate(meta["gy_steps"]):
        times, values = _trap_vertices(
            gy_start,
            float(step["amplitude_Hz_per_m"]),
            float(step["rise_s"]),
            float(step["flat_s"]),
            float(step["fall_s"]),
        )
        values_mt = values / gamma * 1e3
        if index in highlight:
            ax.plot(times * 1e3, values_mt, color="#8172B3", lw=1.5, zorder=3)
        else:
            ax.plot(times * 1e3, values_mt, color="#8172B3", lw=0.8, alpha=0.45, zorder=2)
    first = meta["gy_steps"][0]
    last = meta["gy_steps"][-1]
    central = meta["gy_steps"][int(meta["n_phase"]) // 2 - 1]
    label_x = float(edges[2]) * 1e3 + 0.06
    for step, va in ((first, "bottom"), (central, "bottom"), (last, "top")):
        ax.text(
            label_x,
            float(step["amplitude_mT_per_m"]),
            f"{float(step['ky_per_m']):+.3f} 1/m".replace("-", "−"),
            fontsize=7,
            color="#5c4d82",
            va=va,
        )
    ax.set_ylabel(r"$G_y$ (mT/m)")
    peak_mt = max(abs(float(first["amplitude_mT_per_m"])), abs(float(last["amplitude_mT_per_m"])))
    ax.set_ylim(-peak_mt * 1.45, peak_mt * 1.55)
    ax.text(
        0.62,
        0.90,
        "off during the ADC",
        transform=ax.transAxes,
        fontsize=8,
        color="#2a7a3a",
    )

    ax = axes[2]
    ax.axhline(0.0, color="#b0b0b0", lw=0.8, zorder=0)
    ax.axvspan(float(t_adc[0]) * 1e3, float(t_adc[-1]) * 1e3, color="#55A868", alpha=0.12, zorder=0)
    ax.plot(t_g * 1e3, g_hz / gamma * 1e3, color="#C44E52", lw=1.5)
    ax.set_ylabel(r"$G_x$ (mT/m)")
    g_read = float(meta["readout_amplitude_Hz_per_m"]) / gamma * 1e3
    g_pre = float(meta["prephaser_amplitude_Hz_per_m"]) / gamma * 1e3
    y_pad = max(abs(g_read), abs(g_pre)) * 0.45
    ax.set_ylim(min(g_read, 0.0) - y_pad, max(g_pre, 0.0) + y_pad)
    pre_mid = 0.5 * (edges[2] + edges[3]) * 1e3
    read_mid = 0.5 * (edges[3] + edges[4]) * 1e3
    ax.text(pre_mid, g_pre * 0.55, "prephaser", ha="center", va="bottom", fontsize=8, color="#C44E52")
    ax.text(read_mid, g_read - y_pad * 0.15, "readout", ha="center", va="top", fontsize=8, color="#C44E52")

    ax = axes[3]
    ax.vlines(t_adc * 1e3, 0.0, 1.0, color="#55A868", lw=0.7)
    ax.set_ylim(-0.15, 1.45)
    ax.set_yticks([])
    ax.set_ylabel("ADC")
    ax.text(
        0.01,
        0.62,
        f"N = {meta['n_read']} per line,  dwell = {float(meta['dwell_s']) * 1e6:.0f} µs,  on the plateau",
        transform=ax.transAxes,
        fontsize=8,
        color="#2a7a3a",
    )

    ax = axes[4]
    ax.axhline(0.0, color="#b0b0b0", lw=0.8, zorder=0)
    ax.plot(t_g * 1e3, kx, color="#C44E52", lw=1.4, label=r"$k_x$")
    labeled_ky = False
    for index in sorted(highlight):
        step = meta["gy_steps"][index]
        times, values = _trap_vertices(
            gy_start,
            float(step["amplitude_Hz_per_m"]),
            float(step["rise_s"]),
            float(step["flat_s"]),
            float(step["fall_s"]),
        )
        if times[-1] < t_end_s:
            times = np.concatenate([times, [t_end_s]])
            values = np.concatenate([values, [0.0]])
        ky = _integrate_vertices(times, values)
        ax.plot(
            times * 1e3,
            ky,
            color="#8172B3",
            lw=1.2,
            label=r"$k_y$" if not labeled_ky else None,
        )
        labeled_ky = True
    # kx crosses 0 inside the ADC. Mark that sample pair's midpoint.
    mid = 0.5 * (float(t_adc[len(t_adc) // 2 - 1]) + float(t_adc[len(t_adc) // 2]))
    ax.plot([mid * 1e3], [0.0], marker="*", color="#222222", ms=11, zorder=4)
    ax.annotate(
        r"$k_x = 0$",
        xy=(mid * 1e3, 0.0),
        xytext=(mid * 1e3 + 0.12, float(np.max(np.abs(kx))) * 0.55),
        fontsize=8,
        arrowprops=dict(arrowstyle="->", color="#222222", lw=0.8),
    )
    ax.set_ylabel("k (1/m)")
    ax.set_xlabel("Time from sequence start (ms)")
    ax.legend(frameon=False, loc="upper left", fontsize=8)
    ax.set_xlim(-0.02, t_end_s * 1e3 + 0.05)

    fig.suptitle("F1  Phase-encode step, then the readout", fontsize=12)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.97))
    fig.savefig(path, dpi=120)
    plt.close(fig)


def render_f2_kspace_lines(path: Path, result: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    signal = np.asarray(result["signal"])
    kx = np.asarray(result["kx_adc_per_m"][0])
    ky = np.asarray(result["ky_line_per_m"])
    magnitude = np.abs(signal)
    kx_low, kx_high = _bin_edges(kx)
    ky_low, ky_high = _bin_edges(ky)
    extent = [kx_low, kx_high, ky_low, ky_high]
    n_phase = int(signal.shape[0])
    counts = (1, max(2, n_phase // 4), n_phase)
    cmap = plt.cm.magma.copy()
    cmap.set_bad("#f3f3f3")
    vmax = float(np.max(magnitude))

    plt.close("all")
    fig, axes = plt.subplots(
        1, 3, figsize=(12.6, 4.9), dpi=120, sharex=True, sharey=True, layout="constrained"
    )
    image_artist = None
    for ax, count in zip(axes, counts):
        shown = np.array(magnitude, dtype=np.float64)
        shown[int(count) :] = np.nan
        # Acquisition order is +ky first and +kx first. Flip so +k is up/right.
        shown = shown[::-1, ::-1]
        image_artist = ax.imshow(
            shown,
            origin="lower",
            extent=extent,
            cmap=cmap,
            vmin=0.0,
            vmax=vmax,
            interpolation="nearest",
            aspect="equal",
        )
        ax.set_title(f"{count} / {n_phase} lines")
        ax.set_xlabel(r"$k_x$ (1/m)")
    axes[0].set_ylabel(r"$k_y$ (1/m)")
    delta_ky = float(result["meta"]["delta_ky_per_m"])
    axes[0].text(
        0.04,
        0.08,
        "acquired row is +ky",
        transform=axes[0].transAxes,
        va="bottom",
        fontsize=8,
        color="#222222",
        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.92),
    )
    axes[2].text(
        0.04,
        0.04,
        f"Δky = {delta_ky:+.2f} 1/m".replace("-", "−"),
        transform=axes[2].transAxes,
        fontsize=8,
        color="#222222",
        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.88),
    )
    fig.colorbar(image_artist, ax=axes.ravel().tolist(), fraction=0.046, pad=0.02, label="|simulated ADC|")
    fig.suptitle(
        "F2  From one line to the k-space plane\nlines are added from +ky toward −ky",
        fontsize=12,
    )
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _show_image(ax, result: dict, *, vmax: float):
    meta = result["meta"]
    magnitude = np.asarray(result["magnitude"])
    x_cm = np.asarray(result["x_m"]) * 100.0
    y_cm = np.asarray(result["y_m"]) * 100.0
    x_low, x_high = _bin_edges(x_cm)
    y_low, y_high = _bin_edges(y_cm)
    artist = ax.imshow(
        magnitude,
        origin="lower",
        extent=[x_low, x_high, y_low, y_high],
        cmap="magma",
        vmin=0.0,
        vmax=vmax,
        interpolation="nearest",
        aspect="equal",
        zorder=1,
    )
    _draw_fov(ax, float(meta["fov_x_m"]) * 100.0, float(meta["fov_y_m"]) * 100.0)
    return artist


def _mark_object(ax, rod: dict, *, wrapped: bool) -> None:
    color = OBJECT_COLOR[rod["name"]]
    x_hat = float(rod["x_reconstructed_cm"])
    y_hat = float(rod["y_reconstructed_cm"])
    ax.plot(x_hat, y_hat, marker="+", color="white", ms=7, mew=1.1, zorder=5)
    if not wrapped:
        dx, dy, ha, va = _label_offsets(rod["name"])
        ax.text(
            x_hat + dx,
            y_hat + dy,
            f"({_cm(rod['x_m'])}, {_cm(rod['y_m'])}) cm",
            color=color,
            fontsize=7.5,
            ha=ha,
            va=va,
            zorder=6,
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.88),
        )


def render_f3_fov(path: Path, wide: dict, narrow: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    vmax = max(float(np.max(wide["magnitude"])), float(np.max(narrow["magnitude"])))
    plt.close("all")
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.7), dpi=120, layout="constrained")
    panels = (
        (axes[0], wide, "FOV$_y$ = 16 cm"),
        (axes[1], narrow, "FOV$_y$ = 8 cm"),
    )
    artist = None
    for ax, result, title in panels:
        artist = _show_image(ax, result, vmax=vmax)
        meta = result["meta"]
        delta_ky = float(meta["delta_ky_per_m"])
        ax.set_title(f"{title}\nΔky = {delta_ky:+.2f} 1/m".replace("-", "−"))
        ax.set_xlabel("x (cm), frequency encode")
        ax.set_xlim(-9.2, 9.2)
        ax.set_ylim(-9.2, 9.2)
        wrap = next(rod for rod in result["objects"] if rod["name"] == "x+3_y+6")
        outside = abs(float(wrap["y_cm"]) - float(wrap["y_reconstructed_cm"])) > 0.2
        for rod in result["objects"]:
            if rod["name"] == "x+3_y+6" and outside:
                continue
            _mark_object(ax, rod, wrapped=False)
        if outside:
            ax.plot(
                float(wrap["x_cm"]),
                float(wrap["y_cm"]),
                marker="x",
                color="#DD8452",
                ms=8,
                mew=1.4,
                zorder=5,
            )
            ax.annotate(
                "",
                xy=(float(wrap["x_reconstructed_cm"]), float(wrap["y_reconstructed_cm"])),
                xytext=(float(wrap["x_cm"]), float(wrap["y_cm"])),
                arrowprops=dict(arrowstyle="->", color="#DD8452", lw=1.2),
                zorder=5,
            )
            ax.text(
                float(wrap["x_cm"]) + 0.35,
                7.4,
                f"+6.0 cm wraps to {_cm(wrap['y_reconstructed_m'])} cm\nx stays {_cm(wrap['x_m'])} cm",
                color="#DD8452",
                fontsize=8,
                va="top",
            )
            _mark_object(ax, wrap, wrapped=True)
        else:
            ax.text(
                -7.4,
                6.2,
                "+6.0 cm stays at +6.0 cm",
                fontsize=8,
                color="#333333",
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.92),
            )
    axes[0].set_ylabel("y (cm), phase encode")
    fig.colorbar(artist, ax=axes.ravel().tolist(), fraction=0.046, pad=0.02, label="|FFT|")
    fig.suptitle(
        "F3  Phase-encode field of view\n"
        r"FOV$_y$ = 1/|Δ$k_y$|.  FOV$_x$ stays 16 cm.  No apodization, no zero-fill.",
        fontsize=12,
    )
    fig.savefig(path, dpi=120)
    plt.close(fig)


def render_f4_alias(path: Path, result: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = result["meta"]
    extra = next(rod for rod in result["objects"] if rod["name"] == "x+2_y+10")
    plt.close("all")
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.8), dpi=120, layout="constrained")

    ax = axes[0]
    _draw_fov(ax, float(meta["fov_x_m"]) * 100.0, float(meta["fov_y_m"]) * 100.0)
    for rod in result["objects"]:
        color = OBJECT_COLOR[rod["name"]]
        ax.scatter(
            [float(rod["x_cm"])],
            [float(rod["y_cm"])],
            s=36,
            color=color,
            zorder=3,
        )
        dx, dy, ha, va = _label_offsets(rod["name"])
        ax.text(
            float(rod["x_cm"]) + dx,
            float(rod["y_cm"]) + dy,
            f"({_cm(rod['x_m'])}, {_cm(rod['y_m'])}) cm",
            color=color,
            fontsize=7.5,
            ha=ha,
            va=va,
        )
    ax.annotate(
        "",
        xy=(float(extra["x_cm"]), float(extra["y_wrapped_cm"])),
        xytext=(float(extra["x_cm"]), float(extra["y_cm"])),
        arrowprops=dict(arrowstyle="->", color="#DD8452", lw=1.15),
    )
    ax.plot(
        float(extra["x_cm"]),
        float(extra["y_wrapped_cm"]),
        marker="o",
        mfc="none",
        mec="#DD8452",
        ms=8,
        zorder=4,
    )
    ax.text(
        float(extra["x_cm"]) + 0.4,
        2.0,
        "+10.0 cm wraps to −6.0 cm\nx stays +2.0 cm",
        color="#DD8452",
        fontsize=8,
        va="center",
    )
    ax.set_xlim(-9.0, 9.5)
    ax.set_ylim(-9.0, 12.0)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x (cm), frequency encode")
    ax.set_ylabel("y (cm), phase encode")
    ax.set_title(f"Prescribed positions, FOV = {float(meta['fov_y_m']) * 100:.0f} cm")
    ax.text(-7.3, -6.4, "dashed box is the FOV", fontsize=8, color="#4C72B0")

    ax = axes[1]
    artist = _show_image(ax, result, vmax=float(np.max(result["magnitude"])))
    for rod in result["objects"]:
        moved = abs(float(rod["y_cm"]) - float(rod["y_reconstructed_cm"])) > 0.2
        if moved:
            continue
        _mark_object(ax, rod, wrapped=False)
    ax.plot(
        float(extra["x_cm"]),
        float(extra["y_cm"]),
        marker="x",
        color="#DD8452",
        ms=8,
        mew=1.4,
        zorder=5,
    )
    ax.annotate(
        "",
        xy=(float(extra["x_reconstructed_cm"]), float(extra["y_reconstructed_cm"])),
        xytext=(float(extra["x_cm"]), float(extra["y_cm"])),
        arrowprops=dict(arrowstyle="->", color="#DD8452", lw=1.15),
        zorder=5,
    )
    ax.text(
        float(extra["x_reconstructed_cm"]) + 0.35,
        float(extra["y_reconstructed_cm"]) - 0.15,
        f"{_cm(extra['y_reconstructed_m'])} cm",
        color="#DD8452",
        fontsize=8,
        va="top",
        bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.9),
    )
    ax.set_xlim(-9.0, 9.5)
    ax.set_ylim(-9.0, 12.0)
    ax.set_xlabel("x (cm), frequency encode")
    ax.set_ylabel("y (cm), phase encode")
    ax.set_title("|FFT| of the Cartesian samples")
    ax.text(
        -7.3,
        6.2,
        "no apodization, no zero-fill",
        fontsize=8,
        color="#333333",
        bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.92),
    )
    fig.colorbar(artist, ax=ax, fraction=0.046, pad=0.02, label="|FFT|")
    fig.suptitle(
        "F4  Aliasing along phase encode\n+10.0 cm along y appears at −6.0 cm; x stays +2.0 cm",
        fontsize=12,
    )
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _acquisition_summary(result: dict) -> dict:
    meta = result["meta"]
    return {
        "dwell_s": meta["dwell_s"],
        "measured_dwell_s": result["measured_dwell_s"],
        "n_read": meta["n_read"],
        "n_phase": meta["n_phase"],
        "fov_x_m": meta["fov_x_m"],
        "fov_y_m": meta["fov_y_m"],
        "bandwidth_hz": meta["bandwidth_hz"],
        "pixel_bandwidth_hz": meta["pixel_bandwidth_hz"],
        "delta_x_m": meta["delta_x_m"],
        "delta_y_m": meta["delta_y_m"],
        "delta_ky_per_m": meta["delta_ky_per_m"],
        "g_abs_T_per_m": meta["g_abs_T_per_m"],
        "g_abs_mT_per_m": meta["g_abs_mT_per_m"],
        "readout_amplitude_Hz_per_m": meta["readout_amplitude_Hz_per_m"],
        "ky_first_per_m": meta["ky_first_per_m"],
        "ky_last_per_m": meta["ky_last_per_m"],
        "gy_first_mT_per_m": meta["gy_steps"][0]["amplitude_mT_per_m"],
        "gy_last_mT_per_m": meta["gy_steps"][-1]["amplitude_mT_per_m"],
        "gy_duration_s": meta["gy_duration_s"],
        "kx_mid_adc_per_m": meta["kx_mid_adc_per_m"],
        "recovery_s": meta["recovery_s"],
        "tr_s": meta["tr_s"],
        "max_abs_model_error": result["max_abs_error"],
        "gradient_moment_max_abs": result["gradient_moment_max_abs"],
        "objects": result["objects"],
    }


def teaching_document(bundle: dict) -> dict:
    main = bundle["main"]
    meta = main["meta"]
    wide = bundle["fov_wide"]
    narrow = bundle["fov_narrow"]
    alias = bundle["alias"]
    extra = next(rod for rod in alias["objects"] if rod["name"] == "x+2_y+10")
    outside = next(rod for rod in narrow["objects"] if rod["name"] == "x+3_y+6")
    stayed = next(rod for rod in wide["objects"] if rod["name"] == "x+3_y+6")
    anchor = next(obj for obj in MAIN_OBJECTS if obj.name == "x+3_y+4")
    localization = one_line_localization(
        main["signal"],
        main["x_m"],
        main["y_m"],
        x_expected_m=anchor.x_m,
        y_expected_m=anchor.y_m,
        dwell_s=float(meta["dwell_s"]),
        g_abs_t_per_m=float(meta["g_abs_T_per_m"]),
        fov_y_m=float(meta["fov_y_m"]),
    )
    return {
        "method": "phase_encoding_cartesian_lines_mrzero_fft",
        "scope": SCOPE,
        "claim": (
            "The k-space figures are MRzero isochromat_sim ADC samples from a "
            "pypulseq phase-encode loop. The position figures are the magnitude "
            "of a NumPy 2D FFT of those samples, with no apodization and no "
            "zero-filling. The discrete-object sum along the played trajectory "
            "is a check only and is not drawn."
        ),
        "title_zh": TITLE_ZH,
        "seed": int(main["seed"]),
        "packages": main["versions"],
        "parameters_note": PARAMETERS_NOTE,
        "sign_convention": SIGN_CONVENTION,
        "fov_formula": FOV_FORMULA,
        "simulation": {
            "engine": "MRzeroCore.isochromat_sim",
            "builder": "fid_to_image.sequences.phase_encode_cartesian",
            "B0_tesla": B0_TESLA,
            "gamma_bar_1H_Hz_per_T": GAMMA_BAR_1H_HZ_PER_T,
            "f0_Hz": F0_HZ,
            "water_ppm": WATER_PPM,
            "mrzero_B0_Hz": 0.0,
            "spin_count": SPIN_COUNT,
            "T2dash_s": T2DASH_S,
            "nyquist_per_m": NYQUIST_PER_M,
            "perfect_spoiling": False,
            "noise": "none",
            "samples_onres": 1,
            "exact_trajectories": True,
            "backend": "pulseq_rs",
            "readout_sign": READOUT_SIGN,
            "recovery_s": RECOVERY_S,
            "T1_note": (
                "T1=1.0 s is a placeholder. A 15 s wait after each readout "
                "returns the next excitation to equilibrium."
            ),
            "chemical_shift": "All objects are water at 4.70 ppm = 0 Hz.",
        },
        "gradient": {
            "readout_formula": "FOV_x = BW / ((gamma/2pi) |Gx|), BW = 1/dwell",
            "phase_formula": "ky[n] = (Ny/2 - 1/2 - n) / FOV_y, FOV_y = 1/|delta_ky|",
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
            "delta_ky_per_m": meta["delta_ky_per_m"],
            "ky_per_m": meta["ky_per_m"],
            "ky_first_per_m": meta["ky_first_per_m"],
            "ky_last_per_m": meta["ky_last_per_m"],
            "gy_first_mT_per_m": meta["gy_steps"][0]["amplitude_mT_per_m"],
            "gy_last_mT_per_m": meta["gy_steps"][-1]["amplitude_mT_per_m"],
            "gy_first_area_per_m": meta["gy_steps"][0]["area_per_m"],
            "gy_duration_s": meta["gy_duration_s"],
            "recovery_s": meta["recovery_s"],
            "tr_s": meta["tr_s"],
        },
        "fft": {
            "apodization": "none",
            "zero_filling": "none",
            "phase_correction": "none",
            "signal_shape": [int(meta["n_phase"]), int(meta["n_read"])],
            "image_shape": [int(main["image"].shape[0]), int(main["image"].shape[1])],
            "x_axis": "x = f_fft / ((gamma/2pi) |Gx|), plateau Gx = -|Gx|",
            "y_axis": "y = nu_y * FOV_y, nu_y = fftshift(fftfreq(Ny))",
        },
        "main": _acquisition_summary(main),
        "one_line": localization,
        "fov_compare": {
            "g_readout_T_per_m": meta["g_abs_T_per_m"],
            "formula": "FOV_y = 1/|delta_ky|; doubling |delta_ky| halves FOV_y",
            "fov_y_16cm": _acquisition_summary(wide),
            "fov_y_8cm": _acquisition_summary(narrow),
            "wide_y": {
                "true_y_m": stayed["y_m"],
                "true_y_cm": stayed["y_cm"],
                "reconstructed_y_m": stayed["y_reconstructed_m"],
                "reconstructed_x_m": stayed["x_reconstructed_m"],
            },
            "narrow_wrap": {
                "true_y_m": outside["y_m"],
                "true_y_cm": outside["y_cm"],
                "wrapped_y_m": outside["y_wrapped_m"],
                "wrapped_y_cm": outside["y_wrapped_cm"],
                "reconstructed_y_m": outside["y_reconstructed_m"],
                "reconstructed_x_m": outside["x_reconstructed_m"],
                "true_x_m": outside["x_m"],
                "wrap_arithmetic": "+6.0 cm - 8 cm = -2.0 cm",
            },
        },
        "phase_alias": {
            "true_y_m": extra["y_m"],
            "true_y_cm": extra["y_cm"],
            "true_x_m": extra["x_m"],
            "true_x_cm": extra["x_cm"],
            "fov_y_m": meta["fov_y_m"],
            "wrapped_y_m": extra["y_wrapped_m"],
            "wrapped_y_cm": extra["y_wrapped_cm"],
            "reconstructed_y_m": extra["y_reconstructed_m"],
            "reconstructed_x_m": extra["x_reconstructed_m"],
            "wrap_arithmetic": "+10.0 cm - 16 cm = -6.0 cm",
            "acquisition": _acquisition_summary(alias),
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

    main = run_phase_encode(seed=seed, objects=MAIN_OBJECTS, fov_y_m=FOV_Y_M)
    render_f1_sequence(out_dir / "phase_encoding_sequence.png", main)
    render_f2_kspace_lines(out_dir / "phase_encoding_kspace_lines.png", main)

    wide = run_phase_encode(seed=seed, objects=FOV_OBJECTS, fov_y_m=FOV_Y_M)
    narrow = run_phase_encode(seed=seed, objects=FOV_OBJECTS, fov_y_m=FOV_Y_NARROW_M)
    render_f3_fov(out_dir / "phase_encoding_fov_wrap.png", wide, narrow)

    alias = run_phase_encode(seed=seed, objects=ALIAS_OBJECTS, fov_y_m=FOV_Y_M)
    render_f4_alias(out_dir / "phase_encoding_alias.png", alias)

    figure_names = [
        "phase_encoding_sequence.png",
        "phase_encoding_kspace_lines.png",
        "phase_encoding_fov_wrap.png",
        "phase_encoding_alias.png",
    ]
    bundle = {
        "main": main,
        "fov_wide": wide,
        "fov_narrow": narrow,
        "alias": alias,
        "figure_names": figure_names,
    }
    write_json(out_dir / "phase_encoding.json", teaching_document(bundle))
    return bundle
