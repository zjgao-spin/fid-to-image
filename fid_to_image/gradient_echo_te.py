"""Readout prephaser, gradient-echo time, and a spin echo at the same TE.

The timing figure is one frequency-encoded line of the three water regions.
A prephaser makes kx return to 0 at a designed echo time. The same ADC start
with no prephaser is only a delay: kx does not come back, and the signal does
not form an echo.

The images are 32×32 gradient echoes at three echo times. Each region keeps
the shape and the PD of the phase-encoding phantom and is assigned its own
teaching T2. A spin-echo image at the middle echo time uses a 180° pulse at
TE/2 and the same kx = 0 instant. Every isochromat is on resonance.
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
from matplotlib.patches import Circle, Ellipse, Rectangle

from fid_to_image.fid_spectrum import (
    B0_TESLA,
    F0_HZ,
    GAMMA_BAR_1H_HZ_PER_T,
    WATER_PPM,
)
from fid_to_image.frequency_encoding import READOUT_SIGN
from fid_to_image.phase_encoding import (
    FOV_X_M,
    FOV_Y_M,
    Isochromat,
    MAIN_REGIONS,
    RECOVERY_S,
    REGION_COLOR,
    SAMPLE_SPACING_M,
    T1_PLACEHOLDER_S,
    T2_S,
    WaterRegion,
    half_extents_m,
    magnitude_com,
    reconstruct,
    region_isochromats,
)
from fid_to_image.sequences import (
    gradient_echo_cartesian,
    gradient_echo_line,
    spin_echo_cartesian,
)

DEMO_SEED = 42
N_ECHO = 48
N_READ = 32
N_PHASE = 32
DWELL_S = 20e-6
RF_DURATION_S = 200e-6
ECHO_FRACTION_CENTER = 0.5
ECHO_FRACTION_EARLY = 0.25
TE_LINE_S = 20e-3
TE_IMAGES_S = (20e-3, 50e-3, 80e-3)
TE_COMPARE_S = 50e-3
# The 2.5 mm lattice rephases when k is a multiple of 1/0.0025 m.
LATTICE_REPLICA_PER_M = 1.0 / SAMPLE_SPACING_M
T2DASH_S = 1.0e6
DIFFUSION = 0.0
B1 = 1.0
SPIN_COUNT = 1
NYQUIST_PER_M = 1.0e9
MODEL_REL_ERROR_MAX = 1e-4
CONTRAST_T2_S = {"disk": 0.040, "ellipse": 0.080, "bar": 0.200}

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
    "axes.titlepad": 7,
}
BLUE = "#4C72B0"
ORANGE = "#D08A4C"
RED = "#C44E52"
GREEN = "#3E8C57"
INK = "#1a1a1a"

SCOPE = (
    "Gradient-echo time on a frequency-encoded line and on a 32×32 image. "
    "The readout prephaser places kx = 0 at TE. A delay with no prephaser "
    "does not. Image contrast follows teaching T2 values. A 180° pulse forms "
    "a spin echo at the same TE. ADC means sampled signal points, not a "
    "diffusion coefficient."
)

SIGN_CONVENTION = (
    "MRzero applies exp(-i 2π (kx x + ky y)) with k = ∫ (γ/2π) G dt. "
    "The readout plateau is Gx = -|Gx|, with |Gx| = BW / ((γ/2π) FOV_x) and "
    "BW = 1/dwell. The prephaser has the opposite sign. Its area cancels the "
    "readout moment halfway along the plateau, so kx = 0 lies between the two "
    "central ADC samples. TE is the time from the RF center to that crossing. "
    "The 2D FFT is fftshift(fft2) of the ADC matrix. fftfreq is not reversed. "
    "Water's chemical shift is 0 Hz, so every isochromat's MRzero B0 is 0."
)

RELAXATION_NOTE = (
    "Transverse decay is T2 from the excitation center. T2′ = 1e6 s and "
    "spin_count = 1, so there is no intravoxel frequency spread. Diffusion "
    "is 0. No field map and no susceptibility shift are applied. T1 = 1.0 s "
    "is a placeholder; the 15 s wait returns each line to equilibrium, so "
    "the images are not T1-weighted."
)

PARAMETERS_NOTE = (
    "Region centers, sizes, and PD match the phase-encoding phantom. "
    "T2 values used for the contrast images are prescribed teaching values, "
    "not measured tissue T2. The echo-timing line keeps every region at "
    "T2 = 150 ms."
)

TITLE_ZH = "预相位和梯度回波：图像里的回波时间"

CASE_STYLE = {
    "centered": {"color": BLUE, "label": "centered prephaser"},
    "early": {"color": ORANGE, "label": "shorter prephaser"},
    "delay": {"color": RED, "label": "delay, no prephaser"},
}


def _with_t2(region: WaterRegion, t2_s: float) -> WaterRegion:
    return WaterRegion(
        region.name,
        region.kind,
        region.x_m,
        region.y_m,
        region.pd,
        radius_m=region.radius_m,
        semi_x_m=region.semi_x_m,
        semi_y_m=region.semi_y_m,
        width_m=region.width_m,
        height_m=region.height_m,
        t2_s=float(t2_s),
        t1_s=region.t1_s,
    )


CONTRAST_REGIONS: tuple[WaterRegion, ...] = tuple(
    _with_t2(region, CONTRAST_T2_S[region.name]) for region in MAIN_REGIONS
)


def _package_versions() -> dict[str, str]:
    return {
        "MRzeroCore": version("MRzeroCore"),
        "pypulseq": version("pypulseq"),
        "numpy": version("numpy"),
        "torch": version("torch"),
    }


def _write_seq(seq, seq_path: Path | None, prefix: str) -> Path:
    own = seq_path is None
    if own:
        handle, name = tempfile.mkstemp(prefix=prefix, suffix=".seq")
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


def _spins(regions: tuple[WaterRegion, ...]):
    return tuple(spin for region in regions for spin in region_isochromats(region))


def _build_phantom(spins) -> mr0.CustomVoxelPhantom:
    return mr0.CustomVoxelPhantom(
        pos=[[float(spin.x_m), float(spin.y_m), 0.0] for spin in spins],
        PD=[float(spin.pd) for spin in spins],
        T1=[float(spin.t1_s) for spin in spins],
        T2=[float(spin.t2_s) for spin in spins],
        T2dash=T2DASH_S,
        D=DIFFUSION,
        B0=[0.0 for _ in spins],
        B1=B1,
    )


def _simulate(mrseq, spins) -> np.ndarray:
    phantom = _build_phantom(spins)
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
    array = np.asarray(signal.detach().cpu().numpy())
    return np.ascontiguousarray(np.squeeze(array))


def _adc_lines(mrseq, n_lines: int, n_read: int):
    times = []
    kx_rows = []
    ky_rows = []
    flips = []
    for rep in mrseq:
        adc = rep.adc_usage.detach().cpu().numpy() > 0
        if not np.any(adc):
            continue
        time_s = np.cumsum(rep.event_time.detach().cpu().double().numpy())[adc]
        gradm = np.cumsum(rep.gradm.detach().cpu().double().numpy(), axis=0)
        if time_s.size != int(n_read):
            raise RuntimeError(f"expected {n_read} ADC samples on a line, got {time_s.size}")
        times.append(np.ascontiguousarray(time_s, dtype=np.float64))
        kx_rows.append(np.ascontiguousarray(gradm[adc, 0], dtype=np.float64))
        ky_rows.append(np.ascontiguousarray(gradm[adc, 1], dtype=np.float64))
        flips.append(float(rep.pulse.angle.detach().cpu()))
    if len(times) != int(n_lines):
        raise RuntimeError(f"expected {n_lines} ADC lines, got {len(times)}")
    time0 = times[0]
    for time_s in times[1:]:
        if float(np.max(np.abs(time_s - time0))) > 1e-8:
            raise RuntimeError("ADC times differ between lines")
    return time0, np.stack(kx_rows), np.stack(ky_rows), flips


def _analytic_signal(spins, time_s, kx, ky, flip_rad: float) -> np.ndarray:
    """Sum of on-resonance isochromats. Time is seconds after the 90° center."""
    model = np.zeros(np.broadcast(time_s, kx).shape, dtype=np.complex128)
    time_s = np.asarray(time_s, dtype=np.float64)
    kx = np.asarray(kx, dtype=np.float64)
    ky = np.asarray(ky, dtype=np.float64)
    for spin in spins:
        envelope = (
            float(spin.pd)
            * np.sin(float(flip_rad))
            * np.exp(-time_s / float(spin.t2_s))
        )
        phase = kx * float(spin.x_m) + ky * float(spin.y_m)
        model = model + envelope * np.exp(-1j * 2.0 * np.pi * phase)
    return model


def _rel_error(samples: np.ndarray, model: np.ndarray) -> float:
    peak = float(np.max(np.abs(samples)))
    if peak <= 0.0:
        raise RuntimeError("simulated signal is zero")
    return float(np.max(np.abs(samples - model)) / peak)


def _zero_crossing(time_s: np.ndarray, kx: np.ndarray) -> float | None:
    time_s = np.asarray(time_s, dtype=np.float64).reshape(-1)
    kx = np.asarray(kx, dtype=np.float64).reshape(-1)
    hits = np.flatnonzero(kx[:-1] * kx[1:] <= 0.0)
    if hits.size == 0:
        return None
    index = int(hits[0])
    span = float(kx[index + 1] - kx[index])
    if abs(span) < 1e-18:
        return float(time_s[index])
    frac = float(-kx[index] / span)
    return float(time_s[index] + frac * (time_s[index + 1] - time_s[index]))


def _echo_record(name: str, result: dict) -> dict:
    signal = np.asarray(result["signal"])
    magnitude = np.abs(signal)
    peak = int(np.argmax(magnitude))
    time_s = np.asarray(result["time_from_excitation_s"])
    kx = np.asarray(result["kx_per_m"])
    crossing = result["t_k0_from_excitation_s"]
    outside = np.ones(magnitude.shape, dtype=bool)
    if crossing is None:
        near = []
    else:
        distances = np.abs(time_s - crossing)
        neighbors = np.argsort(distances)[:2]
        outside[neighbors] = False
        near = [int(index) for index in neighbors]
    return {
        "name": name,
        "prephaser": bool(result["meta"]["prephaser"]),
        "echo_fraction": result["meta"]["echo_fraction"],
        "te_s": result["meta"]["te_s"],
        "adc_start_after_excitation_s": float(result["meta"]["adc_start_after_excitation_s"]),
        "t_k0_from_excitation_s": None if crossing is None else float(crossing),
        "kx_at_k0_per_m": None
        if crossing is None
        else float(np.interp(crossing, time_s, kx)),
        "peak_index": peak,
        "peak_time_after_excitation_s": float(time_s[peak]),
        "peak_magnitude": float(magnitude[peak]),
        "first_sample_magnitude": float(magnitude[0]),
        "kx_first_per_m": float(kx[0]),
        "kx_last_per_m": float(kx[-1]),
        "kx_at_peak_per_m": float(kx[peak]),
        "max_abs_kx_per_m": float(np.max(np.abs(kx))),
        "kx_crosses_zero": crossing is not None,
        "samples_nearest_k0": near,
        "max_magnitude_away_from_k0": None
        if crossing is None
        else float(np.max(magnitude[outside])),
        "n_adc": int(signal.size),
        "max_rel_error": float(result["max_rel_error"]),
        "n_isochromats": int(result["n_isochromats"]),
    }


def run_echo_line(
    *,
    seed: int = DEMO_SEED,
    echo_fraction: float | None = ECHO_FRACTION_CENTER,
    te_s: float | None = TE_LINE_S,
    adc_start_s: float | None = None,
    regions: tuple[WaterRegion, ...] = MAIN_REGIONS,
) -> dict:
    """One frequency-encoded line. No phase-encode and no 180°."""
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    spins = _spins(tuple(regions))
    seq, meta = gradient_echo_line(
        n_adc=N_ECHO,
        dwell_s=DWELL_S,
        fov_m=FOV_X_M,
        readout_sign=READOUT_SIGN,
        echo_fraction=echo_fraction,
        te_s=te_s,
        adc_start_s=adc_start_s,
        flip_deg=90.0,
        rf_duration=RF_DURATION_S,
        b0_tesla=B0_TESLA,
        gamma_hz_per_t=GAMMA_BAR_1H_HZ_PER_T,
    )
    path = _write_seq(seq, None, "gradient_echo_line_")
    try:
        mrseq = _import_mrseq(path)
    finally:
        path.unlink(missing_ok=True)
    if len(mrseq) != 1:
        raise RuntimeError(f"expected one excitation, got {len(mrseq)}")
    time_s, kx_rows, ky_rows, flips = _adc_lines(mrseq, 1, N_ECHO)
    samples = _simulate(mrseq, spins)
    if samples.shape != (N_ECHO,):
        raise RuntimeError(f"unexpected line shape {samples.shape}")
    model = _analytic_signal(spins, time_s, kx_rows[0], ky_rows[0], flips[0])
    t_ex = float(meta["t_excitation_s"])
    t_adc0 = float(meta["t_adc_first_s"])
    # MRzero's clock on this repetition starts at the RF center.
    if abs(float(time_s[0]) - (t_adc0 - t_ex)) > 2e-6:
        raise RuntimeError(
            f"MRzero ADC time {time_s[0]} s left the pypulseq offset {t_adc0 - t_ex} s"
        )
    crossing = None if meta["t_k0_s"] is None else float(meta["te_s"])
    return {
        "seed": int(seed),
        "sequence": seq,
        "meta": meta,
        "signal": samples.astype(np.complex128, copy=False),
        "time_from_excitation_s": np.ascontiguousarray(time_s, dtype=np.float64),
        "kx_per_m": np.ascontiguousarray(kx_rows[0], dtype=np.float64),
        "t_excitation_s": t_ex,
        "t_k0_from_excitation_s": crossing,
        "flip_rad": float(flips[0]),
        "max_rel_error": _rel_error(samples, model),
        "n_isochromats": len(spins),
        "versions": _package_versions(),
    }


def run_echo_window(*, seed: int = DEMO_SEED) -> dict:
    """Centered echo, an earlier echo, and the same ADC start with no prephaser."""
    centered = run_echo_line(seed=seed, echo_fraction=ECHO_FRACTION_CENTER, te_s=TE_LINE_S)
    early_te = float(centered["meta"]["te_s"]) - ECHO_FRACTION_EARLY * float(
        centered["meta"]["readout_flat_s"]
    )
    early = run_echo_line(seed=seed, echo_fraction=ECHO_FRACTION_EARLY, te_s=early_te)
    delay = run_echo_line(
        seed=seed,
        echo_fraction=None,
        te_s=None,
        adc_start_s=float(centered["meta"]["adc_start_after_excitation_s"]),
    )
    start_err = max(
        abs(
            float(early["meta"]["adc_start_after_excitation_s"])
            - float(centered["meta"]["adc_start_after_excitation_s"])
        ),
        abs(
            float(delay["meta"]["adc_start_after_excitation_s"])
            - float(centered["meta"]["adc_start_after_excitation_s"])
        ),
    )
    if start_err > 1e-9:
        raise RuntimeError(f"ADC windows are not aligned (Δt = {start_err} s)")
    cases = {"centered": centered, "early": early, "delay": delay}
    return {
        "cases": cases,
        "records": {name: _echo_record(name, result) for name, result in cases.items()},
    }


def _image_from_signal(samples: np.ndarray, meta: dict) -> dict:
    image_signal = np.asarray(samples, dtype=np.complex128).reshape(int(meta["n_phase"]), int(meta["n_read"]))
    x_m, y_m, image = reconstruct(
        image_signal,
        dwell_s=float(meta["dwell_s"]),
        g_abs_t_per_m=float(meta["g_abs_T_per_m"]),
        fov_y_m=float(meta["fov_y_m"]),
    )
    return {
        "signal": image_signal,
        "x_m": x_m,
        "y_m": y_m,
        "image": image,
        "magnitude": np.abs(image),
    }


def _region_measure(result: dict, region: WaterRegion) -> dict:
    hx, hy = half_extents_m(region)
    x_hat, y_hat, _total = magnitude_com(
        result["x_m"],
        result["y_m"],
        result["magnitude"],
        region.x_m,
        region.y_m,
        hx,
        hy,
    )
    mask = (np.abs(result["x_m"][None, :] - region.x_m) <= hx) & (
        np.abs(result["y_m"][:, None] - region.y_m) <= hy
    )
    values = np.asarray(result["magnitude"])[mask]
    return {
        "name": region.name,
        "kind": region.kind,
        "x_m": float(region.x_m),
        "y_m": float(region.y_m),
        "x_cm": region.x_cm,
        "y_cm": region.y_cm,
        "PD": float(region.pd),
        "T2_s": float(region.t2_s),
        "T1_s": float(region.t1_s),
        "n_isochromats": len(region_isochromats(region)),
        "mean_magnitude": float(values.mean()),
        "n_pixels": int(values.size),
        "x_reconstructed_m": float(x_hat),
        "y_reconstructed_m": float(y_hat),
        "mrzero_B0_Hz": 0.0,
        "T2dash_s": T2DASH_S,
    }


def _acquire_cartesian(seq, meta, spins, *, kind: str) -> dict:
    path = _write_seq(seq, None, f"{kind}_")
    try:
        mrseq = _import_mrseq(path)
    finally:
        path.unlink(missing_ok=True)
    n_phase = int(meta["n_phase"])
    n_read = int(meta["n_read"])
    time_s, kx, ky, flips = _adc_lines(mrseq, n_phase, n_read)
    samples = _simulate(mrseq, spins)
    if samples.size != n_phase * n_read:
        raise RuntimeError(f"unexpected signal size {samples.size}")
    samples = samples.reshape(n_phase, n_read)
    image = _image_from_signal(samples, meta)
    if kind == "gradient_echo":
        model = _analytic_signal(spins, time_s, kx, ky, flips[0])
        rel = _rel_error(samples, model)
        refocus_flip = None
    else:
        # The ADC repetition begins at the 180°. T2 is still dated from the 90°.
        rel = None
        refocus_flip = float(flips[0])
    return {
        "meta": meta,
        "sequence": seq,
        "time_from_pulse_s": time_s,
        "kx_adc_per_m": kx,
        "ky_adc_per_m": ky,
        "flip_rad": float(flips[0]),
        "refocus_flip_rad": refocus_flip,
        "max_rel_error": rel,
        "n_isochromats": len(spins),
        **image,
    }


def run_gradient_echo_image(
    *,
    seed: int = DEMO_SEED,
    te_s: float,
    regions: tuple[WaterRegion, ...] = CONTRAST_REGIONS,
) -> dict:
    """32×32 gradient echo of ``regions`` with the echo at ``te_s``."""
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    spins = _spins(tuple(regions))
    seq, meta = gradient_echo_cartesian(
        n_read=N_READ,
        n_phase=N_PHASE,
        dwell_s=DWELL_S,
        fov_x_m=FOV_X_M,
        fov_y_m=FOV_Y_M,
        te_s=float(te_s),
        readout_sign=READOUT_SIGN,
        recovery_s=RECOVERY_S,
        flip_deg=90.0,
        rf_duration=RF_DURATION_S,
        b0_tesla=B0_TESLA,
        gamma_hz_per_t=GAMMA_BAR_1H_HZ_PER_T,
    )
    result = _acquire_cartesian(seq, meta, spins, kind="gradient_echo")
    result["seed"] = int(seed)
    result["regions"] = [_region_measure(result, region) for region in regions]
    result["versions"] = _package_versions()
    return result


def run_spin_echo_image(
    *,
    seed: int = DEMO_SEED,
    te_s: float = TE_COMPARE_S,
    regions: tuple[WaterRegion, ...] = CONTRAST_REGIONS,
) -> dict:
    """32×32 spin echo. The 180° is at TE/2 and kx = 0 is at TE."""
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    spins = _spins(tuple(regions))
    seq, meta = spin_echo_cartesian(
        n_read=N_READ,
        n_phase=N_PHASE,
        dwell_s=DWELL_S,
        fov_x_m=FOV_X_M,
        fov_y_m=FOV_Y_M,
        te_s=float(te_s),
        readout_sign=READOUT_SIGN,
        recovery_s=RECOVERY_S,
        rf_duration=RF_DURATION_S,
        b0_tesla=B0_TESLA,
        gamma_hz_per_t=GAMMA_BAR_1H_HZ_PER_T,
    )
    result = _acquire_cartesian(seq, meta, spins, kind="spin_echo")
    result["seed"] = int(seed)
    result["regions"] = [_region_measure(result, region) for region in regions]
    result["versions"] = _package_versions()
    return result


def run_reference_isochromat(*, seed: int = DEMO_SEED, te_s: float = TE_COMPARE_S) -> dict:
    """One on-resonance water isochromat at the origin, GRE and SE at one TE.

    x = y = 0, so the gradients add no phase. What remains is T2 decay and
    the sign the 180° gives the transverse magnetization.
    """
    spins = (Isochromat(0.0, 0.0, 1.0, T2_S, T1_PLACEHOLDER_S),)
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    gre_seq, gre_meta = gradient_echo_cartesian(
        n_read=N_READ,
        n_phase=2,
        dwell_s=DWELL_S,
        fov_x_m=FOV_X_M,
        fov_y_m=FOV_Y_M,
        te_s=float(te_s),
        readout_sign=READOUT_SIGN,
        recovery_s=RECOVERY_S,
        rf_duration=RF_DURATION_S,
        b0_tesla=B0_TESLA,
        gamma_hz_per_t=GAMMA_BAR_1H_HZ_PER_T,
    )
    se_seq, se_meta = spin_echo_cartesian(
        n_read=N_READ,
        n_phase=2,
        dwell_s=DWELL_S,
        fov_x_m=FOV_X_M,
        fov_y_m=FOV_Y_M,
        te_s=float(te_s),
        readout_sign=READOUT_SIGN,
        recovery_s=RECOVERY_S,
        rf_duration=RF_DURATION_S,
        b0_tesla=B0_TESLA,
        gamma_hz_per_t=GAMMA_BAR_1H_HZ_PER_T,
    )
    gre = _acquire_cartesian(gre_seq, gre_meta, spins, kind="gradient_echo")
    se = _acquire_cartesian(se_seq, se_meta, spins, kind="spin_echo")
    mid = N_READ // 2
    gre_pair = gre["signal"][0, mid - 1 : mid + 1]
    se_pair = se["signal"][0, mid - 1 : mid + 1]
    predicted = float(np.exp(-float(te_s) / T2_S))
    return {
        "te_s": float(te_s),
        "T2_s": T2_S,
        "x_m": 0.0,
        "y_m": 0.0,
        "mrzero_B0_Hz": 0.0,
        "T2dash_s": T2DASH_S,
        "predicted_magnitude": predicted,
        "gre_central_samples": [complex(value) for value in gre_pair],
        "se_central_samples": [complex(value) for value in se_pair],
        "gre_mean_magnitude": float(np.mean(np.abs(gre_pair))),
        "se_mean_magnitude": float(np.mean(np.abs(se_pair))),
        "gre_phase_rad": float(np.angle(np.mean(gre_pair))),
        "se_phase_rad": float(np.angle(np.mean(se_pair))),
        "max_rel_error_gre": float(gre["max_rel_error"]),
    }


def _contrast_rows(images: dict[float, dict]) -> list[dict]:
    echoes = tuple(sorted(images))
    rows = []
    for region in CONTRAST_REGIONS:
        by_te = {}
        baseline = None
        for te in echoes:
            measure = next(item for item in images[te]["regions"] if item["name"] == region.name)
            if baseline is None:
                baseline = float(measure["mean_magnitude"])
            ratio = float(measure["mean_magnitude"]) / baseline
            predicted = float(np.exp(-(te - echoes[0]) / float(region.t2_s)))
            by_te[f"{te:.3f}"] = {
                "te_s": float(te),
                "mean_magnitude": float(measure["mean_magnitude"]),
                "ratio_to_first_te": ratio,
                "predicted_ratio": predicted,
                "ratio_minus_predicted": ratio - predicted,
                "x_reconstructed_m": float(measure["x_reconstructed_m"]),
                "y_reconstructed_m": float(measure["y_reconstructed_m"]),
                "n_pixels": int(measure["n_pixels"]),
            }
        rows.append(
            {
                "name": region.name,
                "PD": float(region.pd),
                "T2_s": float(region.t2_s),
                "n_isochromats": len(region_isochromats(region)),
                "teaching_T2": True,
                "echoes": by_te,
            }
        )
    return rows


def _spin_echo_comparison(gre: dict, se: dict) -> dict:
    peak = float(np.max(np.abs(gre["signal"])))
    signed = float(np.max(np.abs(se["signal"] + gre["signal"])) / peak)
    rows = []
    for region in CONTRAST_REGIONS:
        gre_row = next(item for item in gre["regions"] if item["name"] == region.name)
        se_row = next(item for item in se["regions"] if item["name"] == region.name)
        rows.append(
            {
                "name": region.name,
                "T2_s": float(region.t2_s),
                "gre_mean_magnitude": float(gre_row["mean_magnitude"]),
                "se_mean_magnitude": float(se_row["mean_magnitude"]),
                "se_over_gre": float(se_row["mean_magnitude"] / gre_row["mean_magnitude"]),
                "gre_x_reconstructed_m": float(gre_row["x_reconstructed_m"]),
                "se_x_reconstructed_m": float(se_row["x_reconstructed_m"]),
                "gre_y_reconstructed_m": float(gre_row["y_reconstructed_m"]),
                "se_y_reconstructed_m": float(se_row["y_reconstructed_m"]),
            }
        )
    return {
        "te_s": float(gre["meta"]["te_s"]),
        "tau_s": float(se["meta"]["tau_s"]),
        "complex_sign_flip_max_rel_error": signed,
        "regions": rows,
    }


def _polish(ax) -> None:
    for spine in ax.spines.values():
        spine.set_linewidth(0.6)
        spine.set_color("#3a3a3a")
    ax.tick_params(width=0.5, length=3.0, color="#3a3a3a", labelsize=8)


def _show_bins(ax, values, extent, *, vmin: float, vmax: float):
    values = np.asarray(values, dtype=np.float64)
    ny, nx = values.shape
    x0, x1, y0, y1 = extent
    xe = np.linspace(x0, x1, nx + 1)
    ye = np.linspace(y0, y1, ny + 1)
    return ax.pcolormesh(
        xe,
        ye,
        values,
        cmap="magma",
        vmin=float(vmin),
        vmax=float(vmax),
        shading="flat",
        linewidth=0.0,
        antialiased=False,
        rasterized=True,
    )


def _shape_patch(region: WaterRegion, **kwargs):
    x_cm = region.x_cm
    y_cm = region.y_cm
    if region.kind == "disk":
        return Circle((x_cm, y_cm), region.radius_m * 100.0, **kwargs)
    if region.kind == "ellipse":
        return Ellipse(
            (x_cm, y_cm),
            region.semi_x_m * 200.0,
            region.semi_y_m * 200.0,
            **kwargs,
        )
    width_cm = region.width_m * 100.0
    height_cm = region.height_m * 100.0
    return Rectangle(
        (x_cm - 0.5 * width_cm, y_cm - 0.5 * height_cm),
        width_cm,
        height_cm,
        **kwargs,
    )


def _draw_image(ax, result: dict, *, vmax: float, regions: tuple[WaterRegion, ...]):
    x_cm = np.asarray(result["x_m"]) * 100.0
    y_cm = np.asarray(result["y_m"]) * 100.0
    step_x = float(np.median(np.diff(x_cm)))
    step_y = float(np.median(np.diff(y_cm)))
    extent = (
        float(x_cm[0] - 0.5 * step_x),
        float(x_cm[-1] + 0.5 * step_x),
        float(y_cm[0] - 0.5 * step_y),
        float(y_cm[-1] + 0.5 * step_y),
    )
    artist = _show_bins(ax, result["magnitude"], extent, vmin=0.0, vmax=vmax)
    fov = float(result["meta"]["fov_x_m"]) * 100.0
    ax.add_patch(
        Rectangle(
            (-0.5 * fov, -0.5 * fov),
            fov,
            fov,
            fill=False,
            ls="--",
            lw=0.8,
            ec=BLUE,
            zorder=4,
        )
    )
    for region in regions:
        ax.add_patch(_shape_patch(region, fill=False, ec=INK, lw=0.8, zorder=5))
        label = f"{region.t2_s * 1e3:.0f} ms"
        ax.text(
            region.x_cm,
            region.y_cm,
            label,
            color=INK,
            fontsize=7.5,
            ha="center",
            va="center",
            zorder=6,
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="#e2e2e2", lw=0.4, alpha=0.92),
        )
    half = 0.5 * fov
    ax.set_xlim(-half, half)
    ax.set_ylim(-half, half)
    ax.set_aspect("equal", adjustable="box")
    _polish(ax)
    return artist


def _gx_vertices(meta: dict, t0: float):
    amplitude = float(meta["readout_amplitude_Hz_per_m"])
    rise = float(meta["readout_rise_s"])
    flat = float(meta["readout_flat_s"])
    fall = float(meta["readout_fall_s"])
    times = [t0, t0 + rise, t0 + rise + flat, t0 + rise + flat + fall]
    values = [0.0, amplitude, amplitude, 0.0]
    return np.asarray(times), np.asarray(values)


def _pre_vertices(meta: dict, t0: float):
    if not meta["prephaser"]:
        return np.asarray([t0, t0]), np.asarray([0.0, 0.0])
    amplitude = float(meta["prephaser_amplitude_Hz_per_m"])
    rise = float(meta["prephaser_rise_s"])
    flat = float(meta["prephaser_flat_s"])
    fall = float(meta["prephaser_fall_s"])
    times = [t0, t0 + rise]
    values = [0.0, amplitude]
    if flat > 0.0:
        times.append(t0 + rise + flat)
        values.append(amplitude)
    times.append(t0 + rise + flat + fall)
    values.append(0.0)
    return np.asarray(times, dtype=np.float64), np.asarray(values, dtype=np.float64)


def _integrate(times: np.ndarray, values: np.ndarray) -> np.ndarray:
    moment = 0.5 * (values[:-1] + values[1:]) * np.diff(times)
    return np.concatenate([[0.0], np.cumsum(moment)])


def render_f1_sequence(path: Path, centered: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = centered["meta"]
    gamma = float(meta["gamma_hz_per_t"])
    t_ex = float(meta["t_excitation_s"])
    te = float(meta["te_s"])
    # Block order: RF, delay, prephaser, readout.
    pre_start = float(pp_block_end(centered["sequence"], 1))
    read_start = float(pp_block_end(centered["sequence"], 2))
    pre_t, pre_g = _pre_vertices(meta, pre_start)
    read_t, read_g = _gx_vertices(meta, read_start)
    times = np.concatenate([pre_t, read_t]) - t_ex
    grads = np.concatenate([pre_g, read_g])
    # kx from the start of the gradients. It is 0 from the RF through the delay.
    kx = _integrate(times + t_ex, grads)
    t_adc0 = float(meta["adc_start_after_excitation_s"])
    t_adc1 = float(meta["t_adc_last_s"] - t_ex)
    t_end = float(read_t[-1] - t_ex)
    te_ms = te * 1e3

    plt.close("all")
    fig, axes = plt.subplots(
        3,
        1,
        figsize=(9.4, 7.2),
        dpi=160,
        layout="constrained",
        gridspec_kw={"height_ratios": [0.7, 1.05, 1.2]},
    )
    ax = axes[0]
    ax.axvspan(t_adc0 * 1e3, t_adc1 * 1e3, color=GREEN, alpha=0.35, zorder=0)
    ax.plot([0.0, te_ms], [0.55, 0.55], color=INK, lw=1.05, zorder=2)
    ax.plot([0.0], [0.55], marker="o", color=BLUE, ms=5, zorder=3)
    ax.plot([te_ms], [0.55], marker="*", color=INK, ms=11, zorder=3)
    ax.text(0.15, 0.78, "90°", ha="left", color=BLUE, fontsize=9)
    ax.text(0.5 * te_ms, 0.66, f"TE = {te_ms:.3f} ms", ha="center", va="bottom", color=INK, fontsize=9)
    ax.set_xlim(-0.6, t_end * 1e3 + 0.45)
    ax.set_ylim(0.0, 1.05)
    ax.set_yticks([])
    ax.set_ylabel("timing")
    ax.set_title("From the RF center to kx = 0. The ADC is already open.")
    _polish(ax)

    zoom0 = (pre_start - t_ex - 0.12e-3) * 1e3
    zoom1 = (t_end + 0.08e-3) * 1e3
    ax = axes[1]
    ax.axhline(0.0, color="#c8c8c8", lw=0.6, zorder=0)
    ax.axvspan(t_adc0 * 1e3, t_adc1 * 1e3, color=GREEN, alpha=0.12, zorder=0)
    ax.plot(times * 1e3, grads / gamma * 1e3, color=RED, lw=1.3)
    ax.set_xlim(zoom0, zoom1)
    ax.set_ylabel(r"$G_x$ (mT/m)")
    g_pre = float(meta["prephaser_amplitude_Hz_per_m"]) / gamma * 1e3
    g_read = float(meta["readout_amplitude_Hz_per_m"]) / gamma * 1e3
    ax.text(
        float(np.mean(pre_t) - t_ex) * 1e3,
        g_pre * 0.55,
        "prephaser",
        color=RED,
        ha="center",
        fontsize=8,
    )
    ax.text(
        float(read_t[1] - t_ex + 0.25 * meta["readout_flat_s"]) * 1e3,
        g_read * 0.45,
        "readout",
        color=RED,
        ha="center",
        fontsize=8,
    )
    _polish(ax)

    ax = axes[2]
    ax.axhline(0.0, color="#c8c8c8", lw=0.6, zorder=0)
    ax.axvspan(t_adc0 * 1e3, t_adc1 * 1e3, color=GREEN, alpha=0.12, zorder=0)
    ax.plot(times * 1e3, kx, color=RED, lw=1.3)
    ax.plot([te_ms], [0.0], marker="*", color=INK, ms=11, zorder=4)
    ax.axvline(t_adc0 * 1e3, color=GREEN, lw=0.9, ls=(0, (2.2, 1.4)))
    ax.text(
        te_ms + 0.025,
        22.0,
        f"kx = 0 at {te_ms:.3f} ms",
        fontsize=8,
        color=INK,
        ha="left",
        va="bottom",
    )
    ax.text(
        t_adc0 * 1e3 + 0.02,
        float(np.min(kx)) * 0.55,
        "ADC start\nis not TE",
        color=GREEN,
        fontsize=8,
        ha="left",
        va="center",
    )
    ax.set_xlim(zoom0, zoom1)
    ax.set_xlabel("Time after the RF center (ms)")
    ax.set_ylabel(r"$k_x$ (1/m)")
    _polish(ax)
    fig.suptitle(
        "F1  The readout prephaser forms the gradient echo at TE\n"
        f"N = {N_ECHO},  dwell = {DWELL_S * 1e6:.0f} µs,  "
        f"|Gx| = {meta['g_abs_mT_per_m']:.4f} mT/m,  FOV = 16 cm",
        fontsize=12,
    )
    fig.savefig(path, dpi=160)
    plt.close(fig)


def pp_block_end(seq, index: int) -> float:
    import pypulseq as pp

    keys = list(seq.block_events)
    total = 0.0
    for key in keys[: index + 1]:
        total += float(pp.calc_duration(seq.get_block(key)))
    return total


def render_f2_echo_vs_delay(path: Path, window: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    order = ("centered", "early", "delay")
    plt.close("all")
    fig, axes = plt.subplots(
        2,
        1,
        figsize=(9.6, 6.8),
        dpi=160,
        sharex=True,
        layout="constrained",
        gridspec_kw={"height_ratios": [1.0, 1.15]},
    )
    ax = axes[0]
    ax.axhline(0.0, color="#c8c8c8", lw=0.6, zorder=0)
    for name in order:
        result = window["cases"][name]
        style = CASE_STYLE[name]
        time_ms = np.asarray(result["time_from_excitation_s"]) * 1e3
        ax.plot(
            time_ms,
            result["kx_per_m"],
            color=style["color"],
            lw=1.35,
            label=style["label"],
        )
        crossing = result["t_k0_from_excitation_s"]
        if crossing is not None:
            ax.axvline(crossing * 1e3, color=style["color"], lw=0.7, ls=(0, (2.0, 1.6)), zorder=1)
            ax.plot([crossing * 1e3], [0.0], marker="*", color=style["color"], ms=10, zorder=4)
    ax.set_ylabel(r"$k_x$ (1/m)")
    ax.legend(frameon=False, ncol=3, loc="upper right")
    ax.set_title("Same ADC samples. Only the prephaser changes where kx crosses 0.")
    _polish(ax)

    ax = axes[1]
    for name in order:
        result = window["cases"][name]
        style = CASE_STYLE[name]
        time_ms = np.asarray(result["time_from_excitation_s"]) * 1e3
        magnitude = np.abs(result["signal"])
        ax.plot(time_ms, magnitude, color=style["color"], lw=1.45, label=style["label"])
        peak = int(np.argmax(magnitude))
        ax.plot([time_ms[peak]], [magnitude[peak]], marker="o", color=style["color"], ms=4.5, zorder=4)
        crossing = result["t_k0_from_excitation_s"]
        if crossing is not None:
            ax.axvline(crossing * 1e3, color=style["color"], lw=0.7, ls=(0, (2.0, 1.6)), zorder=1)
    delay = window["records"]["delay"]
    ax.text(
        delay["adc_start_after_excitation_s"] * 1e3 + 0.03,
        delay["peak_magnitude"] - 8.0,
        "no echo",
        color=RED,
        fontsize=8,
        ha="left",
        va="top",
    )
    ax.set_xlabel("Time after the RF center (ms)")
    ax.set_ylabel("|signal|")
    ax.set_title("On-resonance water. The peak sits on the echo, not on the first sample.")
    _polish(ax)
    fig.suptitle(
        "F2  Moving the prephaser moves the echo. A delay with no prephaser does not make one.\n"
        "Disk, ellipse, and bar, every isochromat T2 = 150 ms.  "
        f"|k| stays below the lattice replica at {LATTICE_REPLICA_PER_M:.0f} 1/m.",
        fontsize=12,
    )
    fig.savefig(path, dpi=160)
    plt.close(fig)


def render_f3_contrast(path: Path, images: dict[float, dict], rows: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    echoes = tuple(sorted(images))
    vmax = max(float(np.max(images[te]["magnitude"])) for te in echoes)
    plt.close("all")
    fig = plt.figure(figsize=(11.4, 7.8), dpi=160, layout="constrained")
    grid = fig.add_gridspec(2, 3, height_ratios=[1.3, 0.9])
    image_axes = [fig.add_subplot(grid[0, index]) for index in range(3)]
    curve = fig.add_subplot(grid[1, :])
    artist = None
    for ax, te in zip(image_axes, echoes):
        artist = _draw_image(ax, images[te], vmax=vmax, regions=CONTRAST_REGIONS)
        ax.set_title(f"TE = {te * 1e3:.0f} ms")
        ax.set_xlabel("x (cm)")
    image_axes[0].set_ylabel("y (cm)")
    fig.colorbar(artist, ax=image_axes, fraction=0.046, pad=0.02, label="|image|, shared scale")

    te_ms = np.linspace(echoes[0], echoes[-1], 200) * 1e3
    markers = {"disk": "o", "ellipse": "s", "bar": "D"}
    for row in rows:
        color = REGION_COLOR[row["name"]]
        measured_te = []
        measured = []
        for payload in row["echoes"].values():
            measured_te.append(payload["te_s"] * 1e3)
            measured.append(payload["ratio_to_first_te"])
        predicted = [
            float(np.exp(-(t * 1e-3 - echoes[0]) / row["T2_s"])) for t in te_ms
        ]
        curve.plot(
            te_ms,
            predicted,
            color=color,
            lw=1.2,
            label=f"{row['name']}  T2 = {row['T2_s'] * 1e3:.0f} ms",
        )
        curve.plot(
            measured_te,
            measured,
            linestyle="none",
            marker=markers[row["name"]],
            ms=5.5,
            color=color,
            markerfacecolor="white",
            markeredgewidth=1.2,
            zorder=3,
        )
    curve.set_xlabel("TE (ms)")
    curve.set_ylabel("region mean / mean at 20 ms")
    curve.set_xlim(16, 84)
    curve.set_ylim(0.0, 1.08)
    curve.legend(frameon=False, ncol=3, loc="lower left")
    curve.set_title("Open markers are the images. Curves are exp(−ΔTE / T2).")
    _polish(curve)
    fig.suptitle(
        "F3  TE enters the contrast through T2\n"
        "Teaching T2, not measured tissue T2.  No T2′, no field map.\n"
        "Shared magnitude scale.  The checkerboard is the 2.5 mm lattice on the 5 mm pixel.",
        fontsize=12,
    )
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _first_line_waveform(result: dict) -> tuple[np.ndarray, np.ndarray, float]:
    """Gx waveform of the first line, in Hz/m, and the time at which that line ends."""
    import pypulseq as pp

    seq = result["sequence"]
    meta = result["meta"]
    keys = list(seq.block_events)
    # Stop before the recovery delay, which is the last block of the line.
    n_keep = 6 if meta["kind"] == "gradient_echo_cartesian" else 8
    t_end = 0.0
    for key in keys[: n_keep - 1]:
        t_end += float(pp.calc_duration(seq.get_block(key)))
    wave, _ex, _ref, _adc, _fp = seq.waveforms_and_times()
    gx = np.asarray(wave[0])
    if gx.size == 0:
        raise RuntimeError("sequence has no Gx waveform")
    times = np.real(np.asarray(gx[0], dtype=np.complex128)).astype(np.float64)
    values = np.real(np.asarray(gx[1], dtype=np.complex128)).astype(np.float64)
    keep = times <= t_end + 1e-9
    times = times[keep]
    values = values[keep]
    if times.size == 0 or times[0] > 0.0:
        times = np.concatenate([[0.0], times])
        values = np.concatenate([[0.0], values])
    if times[-1] < t_end:
        times = np.concatenate([times, [t_end]])
        values = np.concatenate([values, [0.0]])
    return times, values, t_end


def render_f4_spin_echo(path: Path, gre: dict, se: dict, comparison: dict, reference: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    vmax = float(np.max(gre["magnitude"]))
    plt.close("all")
    fig = plt.figure(figsize=(11.2, 8.0), dpi=160, layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=[0.85, 1.15])
    ax_time = fig.add_subplot(grid[0, 0])
    ax_k = fig.add_subplot(grid[0, 1])
    ax_gre = fig.add_subplot(grid[1, 0])
    ax_se = fig.add_subplot(grid[1, 1])

    te_ms = float(gre["meta"]["te_s"]) * 1e3
    tau_ms = float(se["meta"]["tau_s"]) * 1e3
    ax_time.plot([0.0, te_ms], [1.0, 1.0], color=BLUE, lw=1.3)
    ax_time.plot([0.0, tau_ms, te_ms], [0.35, 0.35, 0.35], color=RED, lw=1.3)
    ax_time.plot([0.0], [1.0], marker="o", color=BLUE, ms=6)
    ax_time.plot([0.0], [0.35], marker="o", color=RED, ms=6)
    ax_time.plot([tau_ms], [0.35], marker="s", color=RED, ms=6)
    ax_time.plot([te_ms], [1.0], marker="*", color=BLUE, ms=12)
    ax_time.plot([te_ms], [0.35], marker="*", color=RED, ms=12)
    ax_time.text(0.4, 1.12, "90°", color=BLUE, fontsize=8)
    ax_time.text(0.4, 0.47, "90°", color=RED, fontsize=8)
    ax_time.text(tau_ms, 0.48, "180°", color=RED, ha="center", fontsize=8)
    ax_time.text(te_ms, 1.16, "kx = 0", color=BLUE, ha="center", fontsize=8)
    ax_time.text(0.5 * te_ms, 1.22, f"TE = {te_ms:.0f} ms", color=BLUE, ha="center", fontsize=8)
    ax_time.text(0.5 * tau_ms, 0.12, "τ", color=RED, ha="center", fontsize=8)
    ax_time.text(1.5 * tau_ms, 0.12, "τ", color=RED, ha="center", fontsize=8)
    ax_time.set_xlim(-2.0, te_ms + 4.0)
    ax_time.set_ylim(0.0, 1.45)
    ax_time.set_yticks([0.35, 1.0])
    ax_time.set_yticklabels(["spin echo", "gradient echo"])
    ax_time.set_xlabel("Time after the RF center (ms)")
    ax_time.set_title("The 180° is at TE/2. Both echoes are at TE.")
    _polish(ax_time)

    for result, color, name, style in (
        (gre, BLUE, "gradient echo", (0, (3.2, 1.5))),
        (se, RED, "spin echo", "solid"),
    ):
        times, grads, _t_end = _first_line_waveform(result)
        t_ex = float(result["meta"]["t_excitation_s"])
        kx = _integrate(times, grads)
        ax_k.plot((times - t_ex) * 1e3, kx, color=color, lw=1.35, ls=style, label=name)
    te_ms = float(gre["meta"]["te_s"]) * 1e3
    ax_k.axhline(0.0, color="#c8c8c8", lw=0.6, zorder=0)
    ax_k.plot([te_ms], [0.0], marker="*", color=INK, ms=11, zorder=4)
    ax_k.set_xlim(te_ms - 1.05, te_ms + 0.7)
    ax_k.set_xlabel("Time after the RF center (ms)")
    ax_k.set_ylabel(r"$k_x$ (1/m)")
    ax_k.legend(frameon=False, loc="upper right")
    ax_k.set_title("First line, zoomed on the readout. kx = 0 is the star.")
    _polish(ax_k)

    _draw_image(ax_gre, gre, vmax=vmax, regions=CONTRAST_REGIONS)
    _draw_image(ax_se, se, vmax=vmax, regions=CONTRAST_REGIONS)
    ax_gre.set_title("Gradient echo")
    ax_se.set_title("Spin echo")
    ax_gre.set_xlabel("x (cm)")
    ax_se.set_xlabel("x (cm)")
    ax_gre.set_ylabel("y (cm)")
    ratio = float(np.mean([row["se_over_gre"] for row in comparison["regions"]]))
    ax_se.text(
        0.03,
        0.04,
        "same scale as the gradient echo\n"
        f"SE / GRE = {ratio:.6f}\n"
        "origin phase = −π",
        transform=ax_se.transAxes,
        fontsize=7.5,
        color=INK,
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#e2e2e2", lw=0.4, alpha=0.94),
    )
    fig.suptitle(
        "F4  Spin echo and gradient echo at the same TE\n"
        "On resonance, B0 = 0 Hz, T2′ = 1e6 s. The 180° flips the sign. It does not restore T2.",
        fontsize=12,
    )
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _jsonable_reference(reference: dict) -> dict:
    def _pair(values):
        return [
            {"real": float(np.real(value)), "imag": float(np.imag(value)), "magnitude": float(np.abs(value)), "phase_rad": float(np.angle(value))}
            for value in values
        ]

    payload = dict(reference)
    payload["gre_central_samples"] = _pair(reference["gre_central_samples"])
    payload["se_central_samples"] = _pair(reference["se_central_samples"])
    return payload


def teaching_document(bundle: dict) -> dict:
    centered = bundle["window"]["records"]["centered"]
    meta = bundle["images"][TE_IMAGES_S[0]]["meta"]
    return {
        "method": "gradient_echo_prephaser_and_spin_echo_image",
        "scope": SCOPE,
        "claim": (
            "The plotted traces and images are MRzero isochromat_sim ADC samples "
            "from pypulseq sequences. kx = 0 is the time the prephaser is cancelled "
            "by the readout, and that time is TE. The signal peak of the on-resonance "
            "phantom sits on that crossing, not on the first ADC sample. The same ADC "
            "start with no prephaser has no kx = 0 crossing and no echo. Region means "
            "at three echo times follow exp(-ΔTE/T2). The spin echo uses a 180° at "
            "TE/2 and the same kx = 0 time. Every MRzero B0 is 0 Hz and T2′ = 1e6 s, "
            "so the 180° does not undo off-resonance dephasing. The magnitudes match "
            "the gradient echo; the echo changes sign."
        ),
        "title_zh": TITLE_ZH,
        "seed": int(bundle["seed"]),
        "packages": bundle["versions"],
        "parameters_note": PARAMETERS_NOTE,
        "sign_convention": SIGN_CONVENTION,
        "relaxation": RELAXATION_NOTE,
        "field": {
            "B0_tesla": B0_TESLA,
            "gamma_bar_1H_Hz_per_T": GAMMA_BAR_1H_HZ_PER_T,
            "f0_Hz": F0_HZ,
            "water_ppm": WATER_PPM,
            "mrzero_B0_Hz": 0.0,
            "readout_sign": READOUT_SIGN,
        },
        "echo_window": {
            "n_adc": N_ECHO,
            "dwell_s": DWELL_S,
            "fov_m": FOV_X_M,
            "g_abs_mT_per_m": float(bundle["window"]["cases"]["centered"]["meta"]["g_abs_mT_per_m"]),
            "phantom": "MAIN_REGIONS, every T2 = 150 ms",
            "lattice_replica_per_m": LATTICE_REPLICA_PER_M,
            "cases": bundle["window"]["records"],
        },
        "images": {
            "matrix": [N_PHASE, N_READ],
            "fov_m": [FOV_Y_M, FOV_X_M],
            "dwell_s": DWELL_S,
            "g_abs_T_per_m": float(meta["g_abs_T_per_m"]),
            "g_abs_mT_per_m": float(meta["g_abs_mT_per_m"]),
            "pixel_m": float(meta["delta_x_m"]),
            "pixel_bandwidth_hz": float(meta["pixel_bandwidth_hz"]),
            "recovery_s": RECOVERY_S,
            "T1_s": T1_PLACEHOLDER_S,
            "T2dash_s": T2DASH_S,
            "spin_count": SPIN_COUNT,
            "apodization": "none",
            "zero_filling": "none",
            "fft": "numpy.fft.fftshift(numpy.fft.fft2)",
            "contrast": _contrast_rows(bundle["images"]),
            "gradient_echo_max_rel_error": {
                f"{te:.3f}": float(bundle["images"][te]["max_rel_error"]) for te in TE_IMAGES_S
            },
        },
        "spin_echo": {
            "comparison": bundle["comparison"],
            "reference_isochromat": _jsonable_reference(bundle["reference"]),
            "what_was_simulated": (
                "A non-selective 180° hard pulse at TE/2, then the phase-encode "
                "blip and the readout prephaser. No crushers, no slice select, "
                "no off-resonance, no finite T2′."
            ),
        },
        "limits": [
            "T2 is included. T2′ is 1e6 s and spin_count is 1, so T2* was not simulated.",
            "No field map and no susceptibility shift. Do not describe local-field dephasing.",
            "The spin echo does not recover dephasing that was never present. Magnitudes match the gradient echo at the same TE. The 180° reverses the sign.",
            "T2 on the contrast phantom is a teaching assignment, not a measured tissue T2.",
            "The delay with no prephaser is an acquisition delay. It is not TE.",
            "The 2.5 mm lattice would rephase at 400 1/m. The echo-timing readout stays below that, so the peak is not a lattice replica.",
            "Hard pulses are imported as one instantaneous rotation. There is no slice profile and no crusher.",
            "ADC means the sampled signal points, not an apparent diffusion coefficient.",
        ],
        "figures": bundle["figure_names"],
    }


def write_json(path: Path, document: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=2) + "\n")


def run_all_figures(*, seed: int = DEMO_SEED, out_dir: Path) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(_RC):
        return _run_all_figures(seed=seed, out_dir=out_dir)


def _run_all_figures(*, seed: int, out_dir: Path) -> dict:
    window = run_echo_window(seed=seed)
    images = {te: run_gradient_echo_image(seed=seed, te_s=te) for te in TE_IMAGES_S}
    gre = images[TE_COMPARE_S]
    se = run_spin_echo_image(seed=seed, te_s=TE_COMPARE_S)
    reference = run_reference_isochromat(seed=seed, te_s=TE_COMPARE_S)
    comparison = _spin_echo_comparison(gre, se)
    rows = _contrast_rows(images)
    figure_names = [
        "gradient_echo_te_sequence.png",
        "gradient_echo_te_echo_vs_delay.png",
        "gradient_echo_te_contrast.png",
        "gradient_echo_te_spin_echo.png",
    ]
    render_f1_sequence(out_dir / figure_names[0], window["cases"]["centered"])
    render_f2_echo_vs_delay(out_dir / figure_names[1], window)
    render_f3_contrast(out_dir / figure_names[2], images, rows)
    render_f4_spin_echo(out_dir / figure_names[3], gre, se, comparison, reference)
    bundle = {
        "seed": int(seed),
        "versions": _package_versions(),
        "window": window,
        "images": images,
        "spin_echo": se,
        "reference": reference,
        "comparison": comparison,
        "figure_names": figure_names,
    }
    write_json(out_dir / "gradient_echo_te.json", teaching_document(bundle))
    return bundle


__all__ = [
    "CONTRAST_REGIONS",
    "DEMO_SEED",
    "ECHO_FRACTION_EARLY",
    "LATTICE_REPLICA_PER_M",
    "MODEL_REL_ERROR_MAX",
    "TE_COMPARE_S",
    "TE_IMAGES_S",
    "TE_LINE_S",
    "TITLE_ZH",
    "run_all_figures",
    "run_echo_line",
    "run_echo_window",
    "run_gradient_echo_image",
    "run_reference_isochromat",
    "run_spin_echo_image",
]
