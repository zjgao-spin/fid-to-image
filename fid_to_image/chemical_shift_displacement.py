"""Chemical-shift displacement along a frequency-encoding readout.

pypulseq builds the same 90° hard pulse, readout prephaser, and readout
plateau as the frequency-encoding demo. MRzero-Core ``isochromat_sim`` returns
the ADC samples. The projection is a NumPy FFT of those samples. A sum of
discrete isochromats along the pypulseq k-space trajectory, each with its
chemical-shift offset, is a numerical check and is not drawn.

Water and lipid –CH₂ share a prescribed position. Lipid appears shifted
along the reconstructed axis. PD and T2 are the prescribed FID-spectrum values.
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
    TEACHING_PEAKS,
    WATER_PPM,
    Peak,
    fft_spectrum,
)
from fid_to_image.frequency_encoding import (
    B1,
    DIFFUSION,
    READOUT_SIGN,
    SPIN_COUNT,
    T2DASH_S,
    peak_near,
)
from fid_to_image.sequences import frequency_encode_readout

DEMO_SEED = 42
N_ADC = 128
N_ADC_FINE = 256
# Multiple of the 10 µs gradient raster. With N = 128, lipid Δf sits 0.00285
# pixel from an FFT sample, so the bin and Δf/((γ/2π)|G|) differ by 3.6 µm
# on a 16 cm FOV. See docs/chemical-shift-displacement.md.
DWELL_S = 90e-6
FOV_M = 0.16
RF_DURATION_S = 200e-6
SHIFT_TOLERANCE_M = 1e-5
SITE_X_M = (0.0, 0.03)

SCOPE = (
    "Chemical-shift displacement of water and lipid along a frequency-encoding "
    "readout. ADC means sampled signal points, not a diffusion coefficient. "
    "No slice select, no phase encode, and no 180°."
)

SIGN_CONVENTION = (
    "MRzero applies the same rotation to gradients as to B0: phase "
    "exp(-i 2π k·x) with k = ∫ (γ/2π) G dt, and exp(-i 2π B0 t) for the "
    "chemical shift. The FFT peaks at -(γ/2π) G x - B0. The readout plateau "
    "is Gx = -|G|, with |G| = BW / ((γ/2π) FOV). Each isochromat's MRzero B0 "
    "is -Δf, the same assignment as the FID spectrum demo, so the FFT peak is "
    "at Δf + (γ/2π)|G| x. Reconstructed position is "
    "x = f_fft / ((γ/2π)|G|) = x_true + Δf / ((γ/2π)|G|). fftfreq is not reversed. "
    "Lipid Δf is negative, so the lipid peak moves toward -x."
)

PARAMETERS_NOTE = (
    "Positions, PD, and T2 are prescribed teaching values. "
    "PD and T2 are the FID spectrum table."
)


@dataclass(frozen=True)
class ShiftedRod:
    name: str
    peak_name: str
    x_m: float

    @property
    def peak(self) -> Peak:
        return _peak(self.peak_name)

    @property
    def x_cm(self) -> float:
        return float(self.x_m) * 100.0


def _peak(name: str) -> Peak:
    for peak in TEACHING_PEAKS:
        if peak.name == name:
            return peak
    raise KeyError(name)


def teaching_rods(sites_m: Sequence[float] = SITE_X_M) -> tuple[ShiftedRod, ...]:
    """Water and lipid –CH₂ at each prescribed x."""
    rods: list[ShiftedRod] = []
    for x_m in sites_m:
        cm = float(x_m) * 100.0
        tag = "0cm" if abs(cm) < 0.05 else f"{cm:+.0f}cm"
        rods.append(ShiftedRod(f"water_{tag}", "water", float(x_m)))
        rods.append(ShiftedRod(f"lipid_{tag}", "lipid_CH2", float(x_m)))
    return tuple(rods)


def shift_m(delta_f_hz: float, g_abs_t_per_m: float) -> float:
    """Δx = Δf / ((γ/2π) |G|), in metres. Negative Δf moves toward −x."""
    return float(delta_f_hz) / (GAMMA_BAR_1H_HZ_PER_T * float(g_abs_t_per_m))


def shift_px(delta_f_hz: float, pixel_bandwidth_hz: float) -> float:
    """Shift in pixels: Δf / pixel bandwidth."""
    return float(delta_f_hz) / float(pixel_bandwidth_hz)


def _package_versions() -> dict[str, str]:
    return {
        "MRzeroCore": version("MRzeroCore"),
        "pypulseq": version("pypulseq"),
        "numpy": version("numpy"),
        "torch": version("torch"),
    }


def discrete_species_model(
    time_s: np.ndarray,
    k_per_m: np.ndarray,
    rods: Sequence[ShiftedRod],
    *,
    flip_rad: float,
) -> np.ndarray:
    """Sum of isochromats at pypulseq k(t), with chemical shift. Check only.

    ``time_s`` is seconds after the RF center. ``k_per_m`` is the x-moment
    in cycles/m at each ADC sample. Gradient phase is exp(-i 2π k x).
    Chemical-shift phase is exp(-i 2π B0 t) with B0 = −Δf. The π/2 ADC phase
    is already absorbed, as in ``discrete_rod_model``.
    """
    time_s = np.asarray(time_s, dtype=np.float64)
    k_per_m = np.asarray(k_per_m, dtype=np.float64)
    total = np.zeros(time_s.shape, dtype=np.complex128)
    for rod in rods:
        peak = rod.peak
        envelope = float(peak.pd) * np.sin(float(flip_rad)) * np.exp(-time_s / float(peak.t2_s))
        spatial = np.exp(-1j * 2.0 * np.pi * k_per_m * float(rod.x_m))
        chemical = np.exp(-1j * 2.0 * np.pi * float(peak.mrzero_b0_hz) * time_s)
        total += envelope * spatial * chemical
    return total


def _write_seq(seq, seq_path: Path | None) -> Path:
    own = seq_path is None
    if own:
        handle, name = tempfile.mkstemp(prefix="chemical_shift_", suffix=".seq")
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


def _build_phantom(rods: Sequence[ShiftedRod]) -> mr0.CustomVoxelPhantom:
    # One isochromat per species per site. Colocated species share x.
    # B0 is off-resonance in Hz. Water at 4.70 ppm is 0 Hz; lipid uses −Δf.
    return mr0.CustomVoxelPhantom(
        pos=[[float(rod.x_m), 0.0, 0.0] for rod in rods],
        PD=[float(rod.peak.pd) for rod in rods],
        T1=[float(rod.peak.t1_s) for rod in rods],
        T2=[float(rod.peak.t2_s) for rod in rods],
        T2dash=T2DASH_S,
        D=DIFFUSION,
        B0=[float(rod.peak.mrzero_b0_hz) for rod in rods],
        B1=B1,
    )


def _simulate(mrseq, rods: Sequence[ShiftedRod]) -> np.ndarray:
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


def _species_records(
    rods: Sequence[ShiftedRod],
    x_m: np.ndarray,
    magnitude: np.ndarray,
    freq_hz: np.ndarray,
    *,
    g_abs_t_per_m: float,
    pixel_bandwidth_hz: float,
    delta_x_m: float,
) -> list[dict]:
    rows = []
    half = 0.45 * float(delta_x_m)
    for rod in rods:
        peak = rod.peak
        delta_f = float(peak.chemical_shift_hz)
        predicted = shift_m(delta_f, g_abs_t_per_m)
        predicted_px = shift_px(delta_f, pixel_bandwidth_hz)
        x_hat = float(rod.x_m) + predicted
        x_obs, height = peak_near(x_m, magnitude, x_hat, half)
        j = int(np.argmin(np.abs(x_m - x_obs)))
        observed = x_obs - float(rod.x_m)
        rows.append(
            {
                "name": rod.name,
                "species": peak.name,
                "ppm": float(peak.ppm),
                "x_m": float(rod.x_m),
                "x_cm": rod.x_cm,
                "chemical_shift_hz": delta_f,
                "mrzero_B0_Hz": float(peak.mrzero_b0_hz),
                "PD": float(peak.pd),
                "T2_s": float(peak.t2_s),
                "T1_s": float(peak.t1_s),
                "predicted_shift_m": predicted,
                "predicted_shift_cm": predicted * 100.0,
                "predicted_shift_px": predicted_px,
                "predicted_x_m": x_hat,
                "predicted_x_cm": x_hat * 100.0,
                "observed_x_m": x_obs,
                "observed_x_cm": x_obs * 100.0,
                "observed_shift_m": observed,
                "observed_shift_cm": observed * 100.0,
                "observed_shift_px": observed / float(delta_x_m),
                "shift_error_m": observed - predicted,
                "peak_Hz": float(freq_hz[j]),
                "peak_magnitude": height,
            }
        )
    return rows


def run_displacement(
    *,
    seed: int = DEMO_SEED,
    rods: Sequence[ShiftedRod] | None = None,
    n_adc: int = N_ADC,
    dwell_s: float = DWELL_S,
    fov_m: float = FOV_M,
    seq_path: Path | None = None,
) -> dict:
    """Simulate one readout and FFT it onto x, with chemical shift in B0."""
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    rods = tuple(teaching_rods() if rods is None else rods)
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
    model = discrete_species_model(time_s, kx_adc, rods, flip_rad=flip_rad)
    max_abs_error = float(np.max(np.abs(samples - model)))
    freq_hz, spectrum = fft_spectrum(samples, time_s)
    g_abs = float(meta["g_abs_T_per_m"])
    x_axis = freq_hz / (GAMMA_BAR_1H_HZ_PER_T * g_abs)
    magnitude = np.abs(spectrum)
    records = _species_records(
        rods,
        x_axis,
        magnitude,
        freq_hz,
        g_abs_t_per_m=g_abs,
        pixel_bandwidth_hz=float(meta["pixel_bandwidth_hz"]),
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
        "x_m": x_axis,
        "kx_adc_per_m": kx_adc,
        "measured_dwell_s": float(np.median(np.diff(time_s))),
        "flip_rad": flip_rad,
        "gradient_moment_max_abs": grad_max,
        "max_abs_error": max_abs_error,
        "rods": records,
        "versions": _package_versions(),
        "kspace": kspace,
    }


def _minus(text: str) -> str:
    return str(text).replace("-", "−")


def _cm(x_m: float, digits: int = 3) -> str:
    cm = float(x_m) * 100.0
    if abs(cm) < 0.5 * 10.0 ** (-digits):
        return "0"
    return _minus(f"{cm:+.{digits}f}")


def _mark_prescribed(ax, x_cm: Sequence[float]) -> None:
    for x in x_cm:
        ax.axvline(float(x), color="#4C72B0", ls="--", lw=0.8, zorder=1)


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
    ax.text(rf1 + 0.15, 1.02, "200 µs", fontsize=8, color="#4C72B0", va="bottom")

    ax = axes[1]
    ax.axhline(0.0, color="#b0b0b0", lw=0.8, zorder=0)
    ax.plot(t_g_ms, g_mt, color="#C44E52", lw=1.5)
    pre_mT = float(meta["prephaser_amplitude_Hz_per_m"]) / gamma * 1e3
    read_mT = float(meta["readout_amplitude_Hz_per_m"]) / gamma * 1e3
    pre_mid = 0.5 * (edges[1] + edges[2]) * 1e3
    read_mid = 0.5 * (edges[2] + edges[3]) * 1e3
    ax.text(pre_mid, pre_mT + 0.22, "prephaser", ha="center", va="bottom", fontsize=8, color="#C44E52")
    ax.text(read_mid, read_mT - 0.28, "readout", ha="center", va="top", fontsize=8, color="#C44E52")
    ax.set_ylabel(r"$G_x$ (mT/m)")
    y_pad = max(abs(pre_mT), abs(read_mT)) * 0.55
    ax.set_ylim(min(read_mT, 0.0) - y_pad, max(pre_mT, 0.0) + y_pad)
    g_abs_mt = float(meta["g_abs_mT_per_m"])
    ax.text(
        0.99,
        0.96,
        _minus(f"|G| = {g_abs_mt:.4f} mT/m"),
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8,
        color="#333333",
    )
    ax.text(
        0.99,
        0.80,
        "prephaser area = −½ readout area",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8,
        color="#333333",
    )

    ax = axes[2]
    ax.vlines(t_adc_ms, 0.0, 1.0, color="#55A868", lw=0.45)
    ax.set_ylim(-0.15, 1.55)
    ax.set_yticks([])
    ax.set_ylabel("ADC")
    dwell_us = float(meta["dwell_s"]) * 1e6
    pixel_hz = float(meta["pixel_bandwidth_hz"])
    ax.text(
        0.01,
        0.72,
        _minus(
            f"N = {meta['n_adc']},  dwell = {dwell_us:.0f} µs,  "
            f"pixel bandwidth {pixel_hz:.3f} Hz,  on the plateau"
        ),
        transform=ax.transAxes,
        fontsize=8,
        color="#2a7a3a",
    )

    ax = axes[3]
    ax.axhline(0.0, color="#b0b0b0", lw=0.8, zorder=0)
    ax.plot(t_k_ms, kx, color="#222222", lw=1.2, label=r"$k_x(t)$")
    step = max(1, len(t_adc_ms) // 64)
    ax.plot(
        t_adc_ms[::step],
        kx_adc[::step],
        color="#55A868",
        ls="none",
        marker=".",
        ms=3.0,
        label="ADC samples",
    )
    mid_ms = 0.5 * (float(t_adc_ms[len(t_adc_ms) // 2 - 1]) + float(t_adc_ms[len(t_adc_ms) // 2]))
    ax.plot([mid_ms], [0.0], marker="*", color="#222222", ms=11, zorder=4)
    ax.annotate(
        r"$k_x = 0$",
        xy=(mid_ms, 0.0),
        xytext=(mid_ms, float(np.max(np.abs(kx_adc))) * 0.42),
        ha="center",
        va="bottom",
        fontsize=8,
        arrowprops=dict(arrowstyle="->", color="#222222", lw=0.8),
    )
    ax.set_ylabel(r"$k_x$ (1/m)")
    ax.set_xlabel("Time from sequence start (ms)")
    ax.legend(frameon=False, loc="upper right", fontsize=8)
    ax.set_xlim(-0.15, t_end_ms + 0.2)

    fig.suptitle("F1  Frequency-encoding readout for chemical shift", fontsize=12)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.97))
    fig.savefig(path, dpi=120)
    plt.close(fig)


def render_f2_colocated(path: Path, result: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = result["meta"]
    x_cm = np.asarray(result["x_m"]) * 100.0
    mag = np.asarray(result["magnitude"])
    rods = result["rods"]
    waters = [rod for rod in rods if rod["species"] == "water"]
    lipids = [rod for rod in rods if rod["species"] == "lipid_CH2"]
    prescribed = [float(rod["x_cm"]) for rod in waters]
    peak = float(np.max(mag))
    g_mt = float(meta["g_abs_mT_per_m"])
    pixel_hz = float(meta["pixel_bandwidth_hz"])
    lipid0 = next(rod for rod in lipids if rod["name"] == "lipid_0cm")

    plt.close("all")
    fig, axes = plt.subplots(2, 1, figsize=(9.6, 7.2), dpi=120, sharex=True)

    ax = axes[0]
    _mark_prescribed(ax, prescribed)
    for rod, color in (
        *[(rod, "#4C72B0") for rod in waters],
        *[(rod, "#C44E52") for rod in lipids],
    ):
        ax.plot(
            [rod["x_cm"], rod["x_cm"]],
            [0.0, rod["PD"]],
            color=color,
            lw=2.0,
            solid_capstyle="butt",
            zorder=2,
        )
        ax.plot([rod["x_cm"]], [rod["PD"]], marker="o", color=color, ms=6, zorder=3)
    ax.plot([], [], color="#4C72B0", lw=2, marker="o", label="water")
    ax.plot([], [], color="#C44E52", lw=2, marker="o", label=r"lipid –CH$_2$")
    for x in prescribed:
        ax.text(x, 1.36, _cm(x / 100.0, 1) + " cm", ha="center", va="bottom", fontsize=8, color="#333333")
        ax.text(x, 1.18, "same x", ha="center", va="bottom", fontsize=8, color="#666666")
    ax.set_ylim(0.0, 1.72)
    ax.text(
        0.02,
        0.06,
        r"$G_x=-|G|$"
        "\n"
        r"$x=x_{\mathrm{true}}+\Delta f/((\gamma/2\pi)|G|)$"
        "\n"
        + _minus("lipid Δf = −434.3 Hz"),
        transform=ax.transAxes,
        fontsize=8,
        color="#333333",
        va="bottom",
    )
    ax.set_ylabel("Prescribed PD")
    ax.set_title(rf"Object    water and lipid at the same $x$,   $|G| = {g_mt:.4f}$ mT/m")
    ax.legend(frameon=False, loc="upper right")
    ax.text(0.01, 0.90, "FOV = 16 cm", transform=ax.transAxes, fontsize=8, color="#4C72B0")

    ax = axes[1]
    _mark_prescribed(ax, prescribed)
    ax.plot(x_cm, mag, color="#222222", lw=1.2, zorder=2)
    ax.set_ylim(0.0, peak * 1.48)
    for rod in waters:
        ax.plot([rod["observed_x_cm"]], [rod["peak_magnitude"]], marker="o", color="#4C72B0", ms=5, zorder=3)
        ax.text(
            rod["observed_x_cm"],
            rod["peak_magnitude"] + peak * 0.03,
            "water",
            ha="center",
            va="bottom",
            fontsize=8,
            color="#4C72B0",
        )
    for rod in lipids:
        ax.plot([rod["observed_x_cm"]], [rod["peak_magnitude"]], marker="o", color="#C44E52", ms=5, zorder=3)
        # Sit the label in the open space to the left of each narrow lipid peak.
        ax.text(
            float(rod["observed_x_cm"]) - 0.12,
            float(rod["peak_magnitude"]) + peak * 0.14,
            r"lipid –CH$_2$",
            ha="right",
            va="bottom",
            fontsize=8,
            color="#C44E52",
        )
    arrow_y = peak * 1.28
    for water, lipid in zip(waters, lipids):
        x_w = float(water["observed_x_cm"])
        x_l = float(lipid["observed_x_cm"])
        ax.annotate(
            "",
            xy=(x_l, arrow_y),
            xytext=(x_w, arrow_y),
            arrowprops=dict(arrowstyle="<->", color="#C44E52", lw=1.15),
        )
        n_px = int(np.round(lipid["observed_shift_px"]))
        ax.text(
            0.5 * (x_w + x_l),
            arrow_y + peak * 0.035,
            _minus(f"{n_px:+d} pixels"),
            ha="center",
            va="bottom",
            fontsize=8,
            color="#C44E52",
        )
    ax.set_xlim(-2.0, 4.6)
    ax.set_xlabel("Reconstructed position (cm)")
    ax.set_ylabel("|FFT(simulated ADC)|")
    ax.set_title(r"Reconstructed projection    $x=x_{\mathrm{true}}+\Delta f/((\gamma/2\pi)|G|)$")
    ax.text(
        0.01,
        0.03,
        "dashed: prescribed x",
        transform=ax.transAxes,
        fontsize=8,
        color="#4C72B0",
        va="bottom",
    )
    ax.text(
        0.99,
        0.93,
        _minus(f"Δx = {lipid0['observed_shift_cm']:+.3f} cm"),
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8,
        color="#C44E52",
    )
    ax.text(
        0.99,
        0.84,
        _minus(f"Δf = −434.3 Hz\n{pixel_hz:.3f} Hz/pixel"),
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8,
        color="#333333",
    )
    fig.suptitle("F2  Same physical position, water and lipid", fontsize=12)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    fig.savefig(path, dpi=120)
    plt.close(fig)


def render_f3_pixel_bandwidth(path: Path, coarse: dict, fine: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.close("all")
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.0), dpi=120)
    panels = (
        (axes[0], coarse, "N = 128"),
        (axes[1], fine, "N = 256"),
    )
    for ax, result, n_label in panels:
        meta = result["meta"]
        x_cm = np.asarray(result["x_m"]) * 100.0
        mag = np.asarray(result["magnitude"])
        lipid = next(rod for rod in result["rods"] if rod["name"] == "lipid_0cm")
        water = next(rod for rod in result["rods"] if rod["name"] == "water_0cm")
        peak = max(float(water["peak_magnitude"]), float(lipid["peak_magnitude"]))
        ax.plot(x_cm, mag, color="#222222", lw=1.15, zorder=2)
        ax.axvline(0.0, color="#4C72B0", ls="--", lw=0.8, zorder=1)
        x_w = float(water["observed_x_cm"])
        x_l = float(lipid["observed_x_cm"])
        ax.plot([x_w], [water["peak_magnitude"]], marker="o", color="#4C72B0", ms=5, zorder=3)
        ax.plot([x_l], [lipid["peak_magnitude"]], marker="o", color="#C44E52", ms=5, zorder=3)
        ax.set_xlim(-1.7, 1.15)
        ax.set_ylim(0.0, peak * 1.55)
        n_px = int(np.round(lipid["observed_shift_px"]))
        arrow_y = peak * 1.22
        ax.annotate(
            "",
            xy=(x_l, arrow_y),
            xytext=(x_w, arrow_y),
            arrowprops=dict(arrowstyle="<->", color="#C44E52", lw=1.2),
        )
        ax.text(
            0.5 * (x_w + x_l),
            arrow_y + peak * 0.04,
            _minus(f"{n_px:+d} pixels"),
            ha="center",
            va="bottom",
            fontsize=11,
            color="#C44E52",
        )
        ax.text(
            0.5 * (x_w + x_l),
            arrow_y - peak * 0.08,
            _minus(f"{lipid['observed_shift_cm']:+.3f} cm"),
            ha="center",
            va="top",
            fontsize=8,
            color="#333333",
        )
        pixel_hz = float(meta["pixel_bandwidth_hz"])
        pixel_cm = float(meta["delta_x_m"]) * 100.0
        ax.set_title(f"{n_label}\n{pixel_hz:.3f} Hz/pixel")
        ax.set_xlabel("Reconstructed position (cm)")
        ax.text(
            0.02,
            0.95,
            _minus(f"dwell {float(meta['dwell_s']) * 1e6:.0f} µs\nFOV = {float(meta['fov_m']) * 100:.0f} cm"),
            transform=ax.transAxes,
            fontsize=8,
            va="top",
            color="#333333",
        )
        bar_y = peak * 0.08
        bar_x0 = -1.45
        ax.plot([bar_x0, bar_x0 + pixel_cm], [bar_y, bar_y], color="#4C72B0", lw=2.0, solid_capstyle="butt")
        ax.plot([bar_x0, bar_x0], [bar_y - peak * 0.03, bar_y + peak * 0.03], color="#4C72B0", lw=1.2)
        ax.plot(
            [bar_x0 + pixel_cm, bar_x0 + pixel_cm],
            [bar_y - peak * 0.03, bar_y + peak * 0.03],
            color="#4C72B0",
            lw=1.2,
        )
        ax.text(bar_x0, bar_y + peak * 0.05, "1 pixel", ha="left", va="bottom", fontsize=8, color="#4C72B0")
        ax.text(
            x_w + 0.06,
            water["peak_magnitude"] + peak * 0.02,
            "water",
            ha="left",
            va="bottom",
            fontsize=8,
            color="#4C72B0",
        )
        ax.text(
            x_l - 0.08,
            float(lipid["peak_magnitude"]) + peak * 0.10,
            r"lipid –CH$_2$",
            ha="right",
            va="bottom",
            fontsize=8,
            color="#C44E52",
        )
    axes[0].set_ylabel("|FFT(simulated ADC)|")
    g_mt = float(coarse["meta"]["g_abs_mT_per_m"])
    fig.suptitle(
        _minus(rf"F3  Same $|G| = {g_mt:.4f}$ mT/m, same FOV, same dwell")
        + "\n"
        + r"$\Delta x$ in cm stays put; pixels $= \Delta f$ / pixel bandwidth",
        fontsize=12,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.86))
    fig.savefig(path, dpi=120, bbox_inches="tight")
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


def _formula_row(peak: Peak, meta: dict) -> dict:
    delta_f = float(peak.chemical_shift_hz)
    g_abs = float(meta["g_abs_T_per_m"])
    pixel_bw = float(meta["pixel_bandwidth_hz"])
    predicted = shift_m(delta_f, g_abs)
    return {
        "name": peak.name,
        "ppm": float(peak.ppm),
        "chemical_shift_hz": delta_f,
        "mrzero_B0_Hz": float(peak.mrzero_b0_hz),
        "PD": float(peak.pd),
        "T2_s": float(peak.t2_s),
        "predicted_shift_m": predicted,
        "predicted_shift_cm": predicted * 100.0,
        "predicted_shift_px": shift_px(delta_f, pixel_bw),
        "drawn": peak.name in ("water", "lipid_CH2"),
    }


def teaching_document(bundle: dict) -> dict:
    main = bundle["main"]
    fine = bundle["fine"]
    meta = main["meta"]
    return {
        "method": "chemical_shift_displacement_readout_mrzero_fft",
        "scope": SCOPE,
        "claim": (
            "Plotted projections are NumPy FFTs of MRzero isochromat_sim ADC "
            "samples from a pypulseq frequency-encoding sequence. Water and "
            "lipid share a prescribed x. The discrete-isochromat sum is a check "
            "only and is not drawn."
        ),
        "title_zh": "化学位移在图像上会沿频率编码方向错位",
        "seed": int(main["seed"]),
        "packages": main["versions"],
        "parameters_note": PARAMETERS_NOTE,
        "sign_convention": SIGN_CONVENTION,
        "tolerance_m": SHIFT_TOLERANCE_M,
        "tolerance_note": (
            "The reconstructed peak is the nearest FFT sample. No apodization "
            "and no zero-filling. At dwell 90 µs and N = 128, lipid Δf is "
            "0.00285 pixel from that sample, 3.6 µm on the 16 cm FOV. "
            "The check is |observed shift − predicted shift| < 1e-5 m."
        ),
        "simulation": {
            "engine": "MRzeroCore.isochromat_sim",
            "builder": "fid_to_image.sequences.frequency_encode_readout",
            "B0_tesla": B0_TESLA,
            "gamma_bar_1H_Hz_per_T": GAMMA_BAR_1H_HZ_PER_T,
            "f0_Hz": F0_HZ,
            "water_ppm": WATER_PPM,
            "spin_count": SPIN_COUNT,
            "T2dash_s": T2DASH_S,
            "perfect_spoiling": False,
            "noise": "none",
            "samples_onres": 1,
            "exact_trajectories": True,
            "backend": "pulseq_rs",
            "readout_sign": READOUT_SIGN,
            "T1_note": "T1=1.0 s is a placeholder; the excitation starts from thermal equilibrium.",
            "chemical_shift": (
                "MRzero B0 = -Δf, with water at 4.70 ppm = 0 Hz and "
                "lipid –CH2 at 1.30 ppm."
            ),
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
            "position_axis": (
                "x = f_fft / ((gamma/2pi) |G|) = x_true + delta_f / ((gamma/2pi) |G|), "
                "plateau Gx = -|G|"
            ),
            "peak_convention": (
                "FFT peak of exp(-i 2π B0 t) is at -B0 on fftfreq. "
                "Gradient phase uses that same rotation."
            ),
        },
        "displacement": {
            "formula_m": "delta_x = delta_f / ((gamma/2pi) |G|)",
            "formula_px": "delta_pixels = delta_f / pixel_bandwidth",
            "equivalent_m": "delta_x = delta_f * dwell * FOV",
            "direction": (
                "Lipid delta_f is negative and the plateau is Gx = -|G|, "
                "so the reconstructed lipid peak lies toward -x from the prescribed position."
            ),
        },
        "predicted_at_main_gradient": [_formula_row(peak, meta) for peak in TEACHING_PEAKS],
        "main": _acquisition_summary(main),
        "pixel_bandwidth_compare": {
            "g_fixed_T_per_m": meta["g_abs_T_per_m"],
            "dwell_s": meta["dwell_s"],
            "fov_m": meta["fov_m"],
            "note": (
                "N doubles at fixed dwell and fixed FOV, so |G| is unchanged and "
                "the shift in m is unchanged. Pixel bandwidth halves, so the "
                "shift in pixels doubles. Doubling the dwell and halving the FOV, "
                "as in the frequency-encoding comparison, keeps |G| fixed in the same way."
            ),
            "n_128": _acquisition_summary(main),
            "n_256": _acquisition_summary(fine),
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
    rods = teaching_rods()
    main = run_displacement(seed=seed, rods=rods, n_adc=N_ADC, dwell_s=DWELL_S, fov_m=FOV_M)
    render_f1_sequence(out_dir / "chemical_shift_sequence.png", main)
    render_f2_colocated(out_dir / "chemical_shift_projection.png", main)
    fine = run_displacement(
        seed=seed, rods=rods, n_adc=N_ADC_FINE, dwell_s=DWELL_S, fov_m=FOV_M
    )
    render_f3_pixel_bandwidth(out_dir / "chemical_shift_pixel_bw.png", main, fine)
    figure_names = [
        "chemical_shift_sequence.png",
        "chemical_shift_projection.png",
        "chemical_shift_pixel_bw.png",
    ]
    bundle = {"main": main, "fine": fine, "figure_names": figure_names}
    write_json(out_dir / "chemical_shift_displacement.json", teaching_document(bundle))
    return bundle
