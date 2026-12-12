"""Cartesian phase encoding of a small water phantom.

pypulseq repeats a 90° hard pulse, a phase-encode blip, and the centered
readout. MRzero-Core ``isochromat_sim`` returns the ADC samples. One line is
one ky. A NumPy 2D FFT of those samples, with no apodization and no
zero-filling, is the magnitude image used to read positions.

The phantom is a disk, an ellipse, and a rectangle of water, plus a second
disk placed outside the phase-encode field of view. Isochromats sit on a
2.5 mm lattice inside each region. The sum of those isochromats along the
played trajectory is a check and is not drawn.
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
from matplotlib.patches import Circle, Ellipse, Rectangle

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
T2_S = 0.150
T2DASH_S = 1.0e6
DIFFUSION = 0.0
B1 = 1.0
SPIN_COUNT = 1
NYQUIST_PER_M = 1.0e9
SAMPLE_SPACING_M = 0.0025
COM_MARGIN_M = 0.004
POSITION_TOLERANCE_M = 5e-4
MODEL_REL_ERROR_MAX = 1e-4

SCOPE = (
    "Cartesian phase encoding of water regions. A blip before the readout "
    "sets ky, and repeating the readout while stepping that blip fills "
    "k-space one line at a time. ADC means sampled signal points, not a "
    "diffusion coefficient. No slice select, no 180°, and no chemical shift."
)

SIGN_CONVENTION = (
    "MRzero applies exp(-i 2π (kx x + ky y)) with k = ∫ (γ/2π) G dt. "
    "ky = (γ/2π) ∫ Gy dt, evaluated after that line's excitation, and that "
    "equals the blip area. The readout plateau is Gx = -|Gx|, with "
    "|Gx| = BW / ((γ/2π) FOV_x) and BW = 1/dwell, the same rule as the "
    "frequency-encoding demo. ky[n] = (Ny/2 - 1/2 - n) / FOV_y, so the first "
    "line is positive ky and Δky = -1/FOV_y. The first Gy is positive. "
    "The phase of a spin is -2π (kx x + ky y). At x = 0 that is -2π ky y. "
    "The 2D FFT is fftshift(fft2) of the ADC matrix in acquisition order. "
    "x = f_fft / ((γ/2π)|Gx|) and y = ν_y · FOV_y, where ν_y is "
    "fftshift(fftfreq(Ny)) in cycles per line. fftfreq is not reversed. "
    "Water's chemical shift is 0 Hz, so every isochromat's MRzero B0 is 0."
)

FOV_FORMULA = (
    "FOV_x = BW / ((γ/2π) |Gx|), BW = 1/dwell. "
    "FOV_y = 1/|Δky|, Δky = -1/FOV_y. "
    "Δy = FOV_y / Ny and Δx = FOV_x / Nx. "
    "A y outside [-FOV_y/2, FOV_y/2) folds by whole multiples of FOV_y. x is unchanged."
)

PARAMETERS_NOTE = (
    "Region centers, sizes, and PD are prescribed teaching values. "
    "Each isochromat carries its region's PD. The lattice spacing is 2.5 mm."
)

TITLE_ZH = "相位编码：k 空间怎样从一条线铺成一张面"

REGION_COLOR = {
    "disk": "#4C72B0",
    "ellipse": "#55A868",
    "bar": "#C44E52",
    "alias_disk": "#DD8452",
}


@dataclass(frozen=True)
class WaterRegion:
    """Axis-aligned water region. Centers and sizes are metres."""

    name: str
    kind: str
    x_m: float
    y_m: float
    pd: float
    radius_m: float = 0.0
    semi_x_m: float = 0.0
    semi_y_m: float = 0.0
    width_m: float = 0.0
    height_m: float = 0.0
    t2_s: float = T2_S
    t1_s: float = T1_PLACEHOLDER_S

    @property
    def x_cm(self) -> float:
        return float(self.x_m) * 100.0

    @property
    def y_cm(self) -> float:
        return float(self.y_m) * 100.0


@dataclass(frozen=True)
class Isochromat:
    x_m: float
    y_m: float
    pd: float
    t2_s: float = T2_S
    t1_s: float = T1_PLACEHOLDER_S


# Disk and ellipse sit inside both 16 cm and 8 cm. The bar is inside 16 cm
# and outside 8 cm, so halving FOV_y wraps it. The alias disk is outside 16 cm.
MAIN_REGIONS: tuple[WaterRegion, ...] = (
    WaterRegion("disk", "disk", -0.050, -0.020, 1.00, radius_m=0.0125),
    WaterRegion("ellipse", "ellipse", 0.040, 0.015, 0.55, semi_x_m=0.012, semi_y_m=0.0175),
    WaterRegion("bar", "rectangle", 0.005, 0.060, 0.80, width_m=0.040, height_m=0.015),
)
ALIAS_DISK = WaterRegion("alias_disk", "disk", 0.065, 0.100, 0.70, radius_m=0.010)
ALIAS_REGIONS: tuple[WaterRegion, ...] = MAIN_REGIONS + (ALIAS_DISK,)
# Single water isochromats used only to read phase versus ky. x = 0, so the
# readout moment does not add phase.
PHASE_PROBES: tuple[tuple[str, float, float], ...] = (
    ("probe_y+4", 0.0, 0.040),
    ("probe_y-2.5", 0.0, -0.025),
)


def _package_versions() -> dict[str, str]:
    return {
        "MRzeroCore": version("MRzeroCore"),
        "pypulseq": version("pypulseq"),
        "numpy": version("numpy"),
        "torch": version("torch"),
    }


def half_extents_m(region: WaterRegion) -> tuple[float, float]:
    if region.kind == "disk":
        return float(region.radius_m), float(region.radius_m)
    if region.kind == "ellipse":
        return float(region.semi_x_m), float(region.semi_y_m)
    if region.kind == "rectangle":
        return 0.5 * float(region.width_m), 0.5 * float(region.height_m)
    raise ValueError(f"unknown region kind {region.kind}")


def region_isochromats(
    region: WaterRegion,
    spacing_m: float = SAMPLE_SPACING_M,
) -> tuple[Isochromat, ...]:
    """Lattice points inside ``region``. The grid is centered on the region."""
    spacing_m = float(spacing_m)
    if spacing_m <= 0:
        raise ValueError(f"spacing_m must be positive, got {spacing_m}")
    hx, hy = half_extents_m(region)
    if region.kind == "rectangle":
        nx = int(np.floor(hx / spacing_m + 1e-9))
        ny = int(np.floor(hy / spacing_m + 1e-9))
        xs = float(region.x_m) + np.arange(-nx, nx + 1, dtype=np.float64) * spacing_m
        ys = float(region.y_m) + np.arange(-ny, ny + 1, dtype=np.float64) * spacing_m
        xx, yy = np.meshgrid(xs, ys, indexing="xy")
        keep = np.ones(xx.shape, dtype=bool)
    else:
        reach = max(hx, hy)
        n = int(np.floor(reach / spacing_m + 1e-9))
        offsets = np.arange(-n, n + 1, dtype=np.float64) * spacing_m
        xx, yy = np.meshgrid(
            float(region.x_m) + offsets,
            float(region.y_m) + offsets,
            indexing="xy",
        )
        dx = xx - float(region.x_m)
        dy = yy - float(region.y_m)
        if region.kind == "disk":
            keep = dx * dx + dy * dy <= float(region.radius_m) ** 2 + 1e-12
        elif region.kind == "ellipse":
            keep = (dx / float(region.semi_x_m)) ** 2 + (dy / float(region.semi_y_m)) ** 2 <= 1.0 + 1e-12
        else:
            raise ValueError(f"unknown region kind {region.kind}")
    xs = xx[keep].reshape(-1)
    ys = yy[keep].reshape(-1)
    if xs.size == 0:
        raise RuntimeError(f"{region.name} contains no isochromats at spacing {spacing_m} m")
    return tuple(
        Isochromat(float(x_m), float(y_m), float(region.pd), float(region.t2_s), float(region.t1_s))
        for x_m, y_m in zip(xs, ys)
    )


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


def _window_mask(
    x_m: np.ndarray,
    y_m: np.ndarray,
    cx_m: float,
    cy_m: float,
    hx_m: float,
    hy_m: float,
) -> np.ndarray:
    return (np.abs(x_m[None, :] - float(cx_m)) <= float(hx_m)) & (
        np.abs(y_m[:, None] - float(cy_m)) <= float(hy_m)
    )


def magnitude_com(
    x_m: np.ndarray,
    y_m: np.ndarray,
    magnitude: np.ndarray,
    cx_m: float,
    cy_m: float,
    hx_m: float,
    hy_m: float,
) -> tuple[float, float, float]:
    """Magnitude-weighted center of mass inside an axis-aligned window."""
    mask = _window_mask(x_m, y_m, cx_m, cy_m, hx_m, hy_m)
    weights = np.where(mask, np.asarray(magnitude, dtype=np.float64), 0.0)
    total = float(weights.sum())
    if total <= 0.0:
        raise RuntimeError(f"empty COM window at ({cx_m}, {cy_m}) m")
    x_hat = float((weights * np.asarray(x_m)[None, :]).sum() / total)
    y_hat = float((weights * np.asarray(y_m)[:, None]).sum() / total)
    return x_hat, y_hat, total


def bright_pixel_count(
    x_m: np.ndarray,
    y_m: np.ndarray,
    magnitude: np.ndarray,
    cx_m: float,
    cy_m: float,
    hx_m: float,
    hy_m: float,
    fraction: float = 0.5,
) -> int:
    """Pixels in the window at least ``fraction`` of that window's maximum."""
    mask = _window_mask(x_m, y_m, cx_m, cy_m, hx_m, hy_m)
    values = np.asarray(magnitude, dtype=np.float64)[mask]
    if values.size == 0:
        return 0
    return int(np.sum(values >= float(fraction) * float(values.max())))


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
    name: str,
) -> dict:
    """One ky row is flat along y. The full plane peaks near the prescribed y."""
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
    column_one = np.abs(image_one[:, ix])
    column_all = np.abs(image_all[:, ix])
    iy = int(np.argmax(column_all))
    floor = float(np.min(column_all))
    full_ratio = float(np.max(column_all) / floor) if floor > 0.0 else float("inf")
    return {
        "name": name,
        "x_m": float(np.asarray(x_m)[ix]),
        "y_expected_m": float(y_expected_m),
        "y_at_max_m": float(np.asarray(y_m)[iy]),
        "one_line_max_over_min": float(np.max(column_one) / float(np.min(column_one))),
        "full_max_over_min": full_ratio,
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


def _build_phantom(spins: Sequence[Isochromat]) -> mr0.CustomVoxelPhantom:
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


def _simulate(mrseq, spins: Sequence[Isochromat], n_phase: int, n_read: int) -> np.ndarray:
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
    samples = np.squeeze(np.asarray(signal.detach().cpu().numpy()))
    if samples.size != int(n_phase) * int(n_read):
        raise RuntimeError(f"unexpected signal size {samples.size}")
    samples = np.ascontiguousarray(samples.reshape(int(n_phase), int(n_read)))
    return samples.astype(np.complex128, copy=False)


def _discrete_model(spins: Sequence[Isochromat], time_s, kx_adc, ky_adc, flip_rad: float) -> np.ndarray:
    model = np.zeros((kx_adc.shape[0], kx_adc.shape[1]), dtype=np.complex128)
    for spin in spins:
        envelope = float(spin.pd) * np.sin(flip_rad) * np.exp(-time_s / float(spin.t2_s))
        phase = kx_adc * float(spin.x_m) + ky_adc * float(spin.y_m)
        model += envelope[None, :] * np.exp(-1j * 2.0 * np.pi * phase)
    return model


def _region_records(
    regions: Sequence[WaterRegion],
    x_m: np.ndarray,
    y_m: np.ndarray,
    magnitude: np.ndarray,
    *,
    fov_y_m: float,
) -> list[dict]:
    rows = []
    for region in regions:
        spins = region_isochromats(region)
        sample_x = np.array([spin.x_m for spin in spins], dtype=np.float64)
        sample_y = np.array([spin.y_m for spin in spins], dtype=np.float64)
        hx, hy = half_extents_m(region)
        wrapped = wrap_fov(region.y_m, fov_y_m)
        x_hat, y_hat, total = magnitude_com(
            x_m,
            y_m,
            magnitude,
            region.x_m,
            wrapped,
            hx + COM_MARGIN_M,
            hy + COM_MARGIN_M,
        )
        mask = _window_mask(
            x_m,
            y_m,
            region.x_m,
            wrapped,
            hx + COM_MARGIN_M,
            hy + COM_MARGIN_M,
        )
        rows.append(
            {
                "name": region.name,
                "kind": region.kind,
                "x_m": float(region.x_m),
                "y_m": float(region.y_m),
                "x_cm": region.x_cm,
                "y_cm": region.y_cm,
                "radius_m": float(region.radius_m),
                "semi_x_m": float(region.semi_x_m),
                "semi_y_m": float(region.semi_y_m),
                "width_m": float(region.width_m),
                "height_m": float(region.height_m),
                "y_wrapped_m": float(wrapped),
                "y_wrapped_cm": float(wrapped) * 100.0,
                "x_reconstructed_m": x_hat,
                "y_reconstructed_m": y_hat,
                "x_reconstructed_cm": x_hat * 100.0,
                "y_reconstructed_cm": y_hat * 100.0,
                "window_mean_magnitude": float(total / np.count_nonzero(mask)),
                "n_isochromats": int(len(spins)),
                "sample_spacing_m": SAMPLE_SPACING_M,
                "sample_com_x_m": float(sample_x.mean()),
                "sample_com_y_m": float(sample_y.mean()),
                "PD": float(region.pd),
                "T2_s": float(region.t2_s),
                "T1_s": float(region.t1_s),
                "mrzero_B0_Hz": 0.0,
            }
        )
    return rows


def _acquire(
    spins: Sequence[Isochromat],
    *,
    seed: int,
    n_read: int,
    n_phase: int,
    dwell_s: float,
    fov_x_m: float,
    fov_y_m: float,
    seq_path: Path | None,
) -> dict:
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    spins = tuple(spins)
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
    areas = np.array([float(step["area_per_m"]) for step in meta["gy_steps"]], dtype=np.float64)
    samples = _simulate(mrseq, spins, int(n_phase), int(n_read))
    model = _discrete_model(spins, time_s, kx_adc, ky_adc, flip_rad)
    max_abs_error = float(np.max(np.abs(samples - model)))
    peak_signal = float(np.max(np.abs(samples)))
    x_m, y_m, image = reconstruct(
        samples,
        dwell_s=float(meta["dwell_s"]),
        g_abs_t_per_m=float(meta["g_abs_T_per_m"]),
        fov_y_m=float(meta["fov_y_m"]),
    )
    if image.shape != samples.shape:
        raise RuntimeError("FFT shape left the acquisition shape")
    return {
        "seed": int(seed),
        "sequence": seq,
        "meta": meta,
        "time_s": time_s,
        "signal": samples,
        "kx_adc_per_m": kx_adc,
        "ky_adc_per_m": ky_adc,
        "ky_line_per_m": ky_line,
        "ky_area_per_m": areas,
        "ky_area_max_abs_error": float(np.max(np.abs(ky_line - areas))),
        "x_m": x_m,
        "y_m": y_m,
        "image": image,
        "magnitude": np.abs(image),
        "measured_dwell_s": float(np.median(np.diff(time_s))),
        "flip_rad": flip_rad,
        "gradient_moment_max_abs": grad_max,
        "max_abs_error": max_abs_error,
        "max_rel_error": max_abs_error / peak_signal,
        "n_isochromats": len(spins),
        "versions": _package_versions(),
    }


def run_phase_encode(
    *,
    seed: int = DEMO_SEED,
    regions: Sequence[WaterRegion] = MAIN_REGIONS,
    n_read: int = N_READ,
    n_phase: int = N_PHASE,
    dwell_s: float = DWELL_S,
    fov_x_m: float = FOV_X_M,
    fov_y_m: float = FOV_Y_M,
    seq_path: Path | None = None,
) -> dict:
    """Simulate one Cartesian phase-encode loop of ``regions`` and FFT it."""
    regions = tuple(regions)
    spins = tuple(spin for region in regions for spin in region_isochromats(region))
    result = _acquire(
        spins,
        seed=seed,
        n_read=n_read,
        n_phase=n_phase,
        dwell_s=dwell_s,
        fov_x_m=fov_x_m,
        fov_y_m=fov_y_m,
        seq_path=seq_path,
    )
    result["regions"] = _region_records(
        regions,
        result["x_m"],
        result["y_m"],
        result["magnitude"],
        fov_y_m=float(fov_y_m),
    )
    return result


def phase_of_isochromat(result: dict, *, name: str, x_m: float, y_m: float) -> dict:
    """Phase of one spin versus ky, compared with −2π (kx x + ky y)."""
    mid = int(np.argmin(np.abs(result["kx_adc_per_m"][0])))
    kx = np.asarray(result["kx_adc_per_m"][:, mid], dtype=np.float64)
    ky = np.asarray(result["ky_line_per_m"], dtype=np.float64)
    predicted = -2.0 * np.pi * (kx * float(x_m) + ky * float(y_m))
    measured = np.angle(np.asarray(result["signal"][:, mid]))
    # Wrapped residual. A multiple of 2π is the same phase.
    residual = np.angle(np.exp(1j * (measured - predicted)))
    aligned = predicted + residual
    slope = float(np.polyfit(ky, aligned, 1)[0])
    return {
        "name": name,
        "x_m": float(x_m),
        "y_m": float(y_m),
        "kx_sample_per_m": float(result["kx_adc_per_m"][0, mid]),
        "max_abs_phase_error_rad": float(np.max(np.abs(residual))),
        "slope_rad_m": slope,
        "expected_slope_rad_m": float(-2.0 * np.pi * float(y_m)),
        "ky_per_m": ky,
        "phase_rad": aligned,
        "predicted_phase_rad": predicted,
    }


def run_reference_spin(
    *,
    name: str,
    x_m: float,
    y_m: float,
    seed: int = DEMO_SEED,
    fov_y_m: float = FOV_Y_M,
) -> dict:
    """One water isochromat, used to read the phase carried by ky."""
    result = _acquire(
        (Isochromat(float(x_m), float(y_m), 1.0),),
        seed=seed,
        n_read=N_READ,
        n_phase=N_PHASE,
        dwell_s=DWELL_S,
        fov_x_m=FOV_X_M,
        fov_y_m=float(fov_y_m),
        seq_path=None,
    )
    result["phase"] = phase_of_isochromat(result, name=name, x_m=float(x_m), y_m=float(y_m))
    return result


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


def _shape_patch(record: dict, y_m: float, **kwargs):
    x_cm = float(record["x_m"]) * 100.0
    y_cm = float(y_m) * 100.0
    kind = record["kind"]
    if kind == "disk":
        return Circle((x_cm, y_cm), float(record["radius_m"]) * 100.0, **kwargs)
    if kind == "ellipse":
        return Ellipse(
            (x_cm, y_cm),
            float(record["semi_x_m"]) * 200.0,
            float(record["semi_y_m"]) * 200.0,
            **kwargs,
        )
    if kind == "rectangle":
        width_cm = float(record["width_m"]) * 100.0
        height_cm = float(record["height_m"]) * 100.0
        return Rectangle(
            (x_cm - 0.5 * width_cm, y_cm - 0.5 * height_cm),
            width_cm,
            height_cm,
            **kwargs,
        )
    raise ValueError(f"unknown region kind {kind}")


def _outline(ax, record: dict, y_m: float) -> None:
    ax.add_patch(_shape_patch(record, y_m, fill=False, ec="#111111", lw=2.2, zorder=5))
    ax.add_patch(_shape_patch(record, y_m, fill=False, ec="white", lw=1.15, zorder=6))


def _label(ax, x_cm: float, y_cm: float, text: str, color: str, *, ha: str = "center", va: str = "center") -> None:
    ax.text(
        x_cm,
        y_cm,
        text,
        color=color,
        fontsize=7.5,
        ha=ha,
        va=va,
        zorder=7,
        bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.92),
    )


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
    ax.text(
        0.02,
        0.08,
        r"$k_y = (\gamma/2\pi)\int G_y\,dt$",
        transform=ax.transAxes,
        fontsize=8,
        color="#5c4d82",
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
    plt.close("all")
    fig, axes = plt.subplots(
        1, 3, figsize=(12.6, 4.9), dpi=120, sharex=True, sharey=True, layout="constrained"
    )
    for ax, count in zip(axes, counts):
        shown = np.array(magnitude, dtype=np.float64)
        shown[int(count) :] = np.nan
        # Acquisition order is +ky first and +kx first. Flip so +k is up/right.
        shown = shown[::-1, ::-1]
        panel_max = float(np.max(magnitude[: int(count)]))
        ax.imshow(
            shown,
            origin="lower",
            extent=extent,
            cmap=cmap,
            vmin=0.0,
            vmax=panel_max,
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
    fig.suptitle(
        "F2  From one line to the k-space plane\n"
        "lines are added from +ky toward −ky. Each panel is scaled to its own maximum.",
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


def render_f3_fov(path: Path, wide: dict, narrow: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    vmax = max(float(np.max(wide["magnitude"])), float(np.max(narrow["magnitude"])))
    plt.close("all")
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.8), dpi=120, layout="constrained")
    artist = None
    for ax, result, title in (
        (axes[0], wide, "FOV$_y$ = 16 cm"),
        (axes[1], narrow, "FOV$_y$ = 8 cm"),
    ):
        artist = _show_image(ax, result, vmax=vmax)
        meta = result["meta"]
        delta_ky = float(meta["delta_ky_per_m"])
        delta_y_mm = float(meta["delta_y_m"]) * 1e3
        ax.set_title(
            f"{title}\nΔky = {delta_ky:+.2f} 1/m,  Δy = {delta_y_mm:.1f} mm".replace("-", "−")
        )
        ax.set_xlabel("x (cm), frequency encode")
        ax.set_xlim(-9.2, 9.2)
        ax.set_ylim(-9.2, 9.2)
        bar = next(region for region in result["regions"] if region["name"] == "bar")
        wrapped = abs(float(bar["y_m"]) - float(bar["y_wrapped_m"])) > 1e-6
        for region in result["regions"]:
            y_draw = float(region["y_wrapped_m"]) if region["name"] == "bar" else float(region["y_m"])
            _outline(ax, region, y_draw)
        _label(ax, -5.0, -4.2, "disk (−5.0, −2.0) cm", REGION_COLOR["disk"])
        _label(ax, 6.5, 1.5, "ellipse", REGION_COLOR["ellipse"], ha="left")
        if wrapped:
            ax.plot(float(bar["x_cm"]), float(bar["y_cm"]), marker="x", color="#C44E52", ms=8, mew=1.4, zorder=6)
            ax.annotate(
                "",
                xy=(float(bar["x_cm"]), float(bar["y_wrapped_cm"])),
                xytext=(float(bar["x_cm"]), float(bar["y_cm"])),
                arrowprops=dict(arrowstyle="->", color="#C44E52", lw=1.2),
                zorder=6,
            )
            _label(
                ax,
                -7.2,
                6.6,
                f"+6.0 cm wraps to {_cm(bar['y_reconstructed_m'])} cm\nx stays {_cm(bar['x_m'])} cm",
                "#C44E52",
                ha="left",
            )
        else:
            _label(ax, 0.5, 7.7, "bar stays at y = +6.0 cm", REGION_COLOR["bar"])
    axes[0].set_ylabel("y (cm), phase encode")
    fig.colorbar(artist, ax=axes.ravel().tolist(), fraction=0.046, pad=0.02, label="|FFT|")
    fig.suptitle(
        "F3  Phase-encode field of view\n"
        r"FOV$_y$ = 1/|Δ$k_y$|.  Δy = FOV$_y$ / $N_y$.  Δx stays 5.0 mm.  No apodization, no zero-fill.",
        fontsize=12,
    )
    fig.savefig(path, dpi=120)
    plt.close(fig)


def render_f4_alias(path: Path, result: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = result["meta"]
    extra = next(region for region in result["regions"] if region["name"] == "alias_disk")
    plt.close("all")
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.9), dpi=120, layout="constrained")

    ax = axes[0]
    _draw_fov(ax, float(meta["fov_x_m"]) * 100.0, float(meta["fov_y_m"]) * 100.0)
    for region in result["regions"]:
        color = REGION_COLOR[region["name"]]
        ax.add_patch(
            _shape_patch(
                region,
                float(region["y_m"]),
                facecolor=color,
                edgecolor=color,
                alpha=0.9,
                lw=0.6,
                zorder=3,
            )
        )
    ax.add_patch(
        _shape_patch(
            extra,
            float(extra["y_wrapped_m"]),
            fill=False,
            ec="#DD8452",
            lw=1.2,
            zorder=5,
        )
    )
    ax.annotate(
        "",
        xy=(float(extra["x_cm"]), float(extra["y_wrapped_cm"])),
        xytext=(float(extra["x_cm"]), float(extra["y_cm"])),
        arrowprops=dict(arrowstyle="->", color="#DD8452", lw=1.15),
    )
    _label(ax, -5.0, -4.3, "disk", REGION_COLOR["disk"])
    _label(ax, 4.0, 4.0, "ellipse", REGION_COLOR["ellipse"])
    _label(ax, 0.5, 7.6, "bar", REGION_COLOR["bar"])
    _label(ax, 4.6, 10.6, "disk at y = +10.0 cm", REGION_COLOR["alias_disk"], ha="right")
    _label(
        ax,
        2.2,
        8.2,
        "+10.0 cm wraps to −6.0 cm\nx stays +6.5 cm",
        "#DD8452",
        ha="left",
    )
    ax.set_xlim(-9.0, 9.5)
    ax.set_ylim(-9.0, 12.2)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x (cm), frequency encode")
    ax.set_ylabel("y (cm), phase encode")
    ax.set_title(f"Prescribed water regions, FOV = {float(meta['fov_y_m']) * 100:.0f} cm")
    ax.text(-7.6, -7.6, "dashed box is the FOV", fontsize=8, color="#4C72B0")

    ax = axes[1]
    artist = _show_image(ax, result, vmax=float(np.max(result["magnitude"])))
    for region in result["regions"]:
        _outline(ax, region, float(region["y_wrapped_m"]))
    ax.plot(float(extra["x_cm"]), float(extra["y_cm"]), marker="x", color="#DD8452", ms=8, mew=1.4, zorder=6)
    ax.annotate(
        "",
        xy=(float(extra["x_cm"]), float(extra["y_wrapped_cm"]) + 1.15),
        xytext=(float(extra["x_cm"]), min(float(extra["y_cm"]), 11.4)),
        arrowprops=dict(arrowstyle="->", color="#DD8452", lw=1.15),
        zorder=6,
    )
    _label(ax, -5.0, -4.3, "disk", REGION_COLOR["disk"])
    _label(ax, 4.0, 3.9, "ellipse", REGION_COLOR["ellipse"])
    _label(ax, 0.5, 7.6, "bar", REGION_COLOR["bar"])
    _label(ax, 6.5, -7.7, "−6.0 cm", "#DD8452")
    ax.set_xlim(-9.0, 9.5)
    ax.set_ylim(-9.0, 12.2)
    ax.set_xlabel("x (cm), frequency encode")
    ax.set_ylabel("y (cm), phase encode")
    ax.set_title("|FFT| of the Cartesian samples")
    ax.text(
        0.03,
        0.97,
        "no apodization, no zero-fill",
        transform=ax.transAxes,
        fontsize=8,
        color="#222222",
        va="top",
        bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.92),
    )
    fig.colorbar(artist, ax=ax, fraction=0.046, pad=0.02, label="|FFT|")
    fig.suptitle(
        "F4  Aliasing along phase encode\n"
        "+10.0 cm along y appears at −6.0 cm; x stays +6.5 cm",
        fontsize=12,
    )
    fig.savefig(path, dpi=120)
    plt.close(fig)


def render_f5_phase(path: Path, probes: Sequence[dict], wide: dict, narrow: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    colors = ("#4C72B0", "#C44E52")
    plt.close("all")
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.2), dpi=120, layout="constrained")

    ax = axes[0]
    for probe, color in zip(probes, colors):
        phase = probe["phase"]
        y_cm = float(phase["y_m"]) * 100.0
        label = f"y = {y_cm:+.1f} cm".replace("-", "−")
        ax.plot(phase["ky_per_m"], phase["predicted_phase_rad"], color=color, lw=1.3, label=label)
        ax.plot(
            phase["ky_per_m"],
            phase["phase_rad"],
            linestyle="none",
            marker="o",
            mfc="none",
            mec=color,
            ms=4.5,
            mew=1.0,
        )
    ax.axhline(0.0, color="#b0b0b0", lw=0.8, zorder=0)
    ax.axvline(0.0, color="#b0b0b0", lw=0.8, zorder=0)
    ax.set_xlabel(r"$k_y$ (1/m)")
    ax.set_ylabel("phase (rad)")
    ax.legend(frameon=False, fontsize=8, title="one water isochromat, x = 0")
    ax.set_title(r"phase $= -2\pi k_y y$")
    ax.text(
        0.03,
        0.04,
        "open circles: simulated ADC\nline: −2π ky y",
        transform=ax.transAxes,
        fontsize=8,
        color="#333333",
        va="bottom",
    )

    ax = axes[1]
    limit = 210.0
    ax.plot([-limit, limit], [-limit, limit], ls="--", color="#888888", lw=1.0, zorder=0)
    ax.plot(
        wide["ky_area_per_m"],
        wide["ky_line_per_m"],
        linestyle="none",
        marker="o",
        mfc="none",
        mec="#4C72B0",
        ms=5,
        label="FOV$_y$ = 16 cm",
    )
    ax.plot(
        narrow["ky_area_per_m"],
        narrow["ky_line_per_m"],
        linestyle="none",
        marker="s",
        mfc="none",
        mec="#C44E52",
        ms=4,
        label="FOV$_y$ = 8 cm",
    )
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(r"$(\gamma/2\pi)\int G_y\,dt$ (1/m)")
    ax.set_ylabel(r"played $k_y$ (1/m)")
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("blip area sets ky")
    ax.text(
        0.04,
        0.96,
        "8 cm FOV reaches twice |ky|",
        transform=ax.transAxes,
        fontsize=8,
        color="#333333",
        va="top",
    )
    fig.suptitle(
        "F5  Phase follows ky · y, and ky is the gradient area\n"
        r"Δy = FOV$_y$ / $N_y$: 5.0 mm at 16 cm, 2.5 mm at 8 cm",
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
        "max_rel_model_error": result["max_rel_error"],
        "ky_area_max_abs_error": result["ky_area_max_abs_error"],
        "n_isochromats": result["n_isochromats"],
        "gradient_moment_max_abs": result["gradient_moment_max_abs"],
        "regions": result["regions"],
    }


def _phase_summary(probe: dict) -> dict:
    phase = probe["phase"]
    return {
        "name": phase["name"],
        "x_m": phase["x_m"],
        "y_m": phase["y_m"],
        "kx_sample_per_m": phase["kx_sample_per_m"],
        "max_abs_phase_error_rad": phase["max_abs_phase_error_rad"],
        "slope_rad_m": phase["slope_rad_m"],
        "expected_slope_rad_m": phase["expected_slope_rad_m"],
        "max_rel_model_error": probe["max_rel_error"],
    }


def _phantom_summary(regions: Sequence[WaterRegion]) -> list[dict]:
    rows = []
    for region in regions:
        spins = region_isochromats(region)
        rows.append(
            {
                "name": region.name,
                "kind": region.kind,
                "x_m": float(region.x_m),
                "y_m": float(region.y_m),
                "x_cm": region.x_cm,
                "y_cm": region.y_cm,
                "radius_m": float(region.radius_m),
                "semi_x_m": float(region.semi_x_m),
                "semi_y_m": float(region.semi_y_m),
                "width_m": float(region.width_m),
                "height_m": float(region.height_m),
                "PD": float(region.pd),
                "T2_s": float(region.t2_s),
                "n_isochromats": len(spins),
                "sample_com_x_m": float(np.mean([spin.x_m for spin in spins])),
                "sample_com_y_m": float(np.mean([spin.y_m for spin in spins])),
            }
        )
    return rows


def teaching_document(bundle: dict) -> dict:
    main = bundle["main"]
    meta = main["meta"]
    narrow = bundle["fov_narrow"]
    alias = bundle["alias"]
    extra = next(region for region in alias["regions"] if region["name"] == "alias_disk")
    outside = next(region for region in narrow["regions"] if region["name"] == "bar")
    stayed = next(region for region in main["regions"] if region["name"] == "bar")
    disk = next(region for region in MAIN_REGIONS if region.name == "disk")
    localization = one_line_localization(
        main["signal"],
        main["x_m"],
        main["y_m"],
        x_expected_m=disk.x_m,
        y_expected_m=disk.y_m,
        dwell_s=float(meta["dwell_s"]),
        g_abs_t_per_m=float(meta["g_abs_T_per_m"]),
        fov_y_m=float(meta["fov_y_m"]),
        name=disk.name,
    )
    return {
        "method": "phase_encoding_cartesian_lines_mrzero_fft",
        "scope": SCOPE,
        "claim": (
            "The k-space figures are MRzero isochromat_sim ADC samples from a "
            "pypulseq phase-encode loop. The position figures are the magnitude "
            "of a NumPy 2D FFT of those samples, with no apodization and no "
            "zero-filling. ky is the phase-encode blip area. The phase of one "
            "water isochromat at x = 0 is -2π ky y. The discrete-isochromat sum "
            "along the played trajectory is a check only and is not drawn."
        ),
        "title_zh": TITLE_ZH,
        "seed": int(main["seed"]),
        "packages": main["versions"],
        "parameters_note": PARAMETERS_NOTE,
        "sign_convention": SIGN_CONVENTION,
        "fov_formula": FOV_FORMULA,
        "phantom": {
            "sample_spacing_m": SAMPLE_SPACING_M,
            "sample_rule": (
                "Cartesian lattice centered on each region. A point is kept "
                "when it lies inside the disk, the ellipse, or the rectangle."
            ),
            "regions": _phantom_summary(ALIAS_REGIONS),
        },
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
            "chemical_shift": "All regions are water at 4.70 ppm = 0 Hz.",
        },
        "gradient": {
            "readout_formula": "FOV_x = BW / ((gamma/2pi) |Gx|), BW = 1/dwell",
            "phase_formula": "ky = (gamma/2pi) * integral Gy dt = (Ny/2 - 1/2 - n) / FOV_y",
            "pixel_formula": "delta_y = FOV_y / Ny",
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
            "ky_area_max_abs_error_per_m": main["ky_area_max_abs_error"],
            "narrow_ky_area_max_abs_error_per_m": narrow["ky_area_max_abs_error"],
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
            "delta_y_formula": "delta_y = FOV_y / Ny",
            "delta_y_16cm_m": float(meta["delta_y_m"]),
            "delta_y_8cm_m": float(narrow["meta"]["delta_y_m"]),
            "delta_x_m": float(meta["delta_x_m"]),
        },
        "main": _acquisition_summary(main),
        "one_line": localization,
        "phase_probes": [_phase_summary(probe) for probe in bundle["probes"]],
        "fov_compare": {
            "g_readout_T_per_m": meta["g_abs_T_per_m"],
            "formula": "FOV_y = 1/|delta_ky|; doubling |delta_ky| halves FOV_y and halves delta_y",
            "fov_y_16cm": _acquisition_summary(main),
            "fov_y_8cm": _acquisition_summary(narrow),
            "wide_y": {
                "name": stayed["name"],
                "true_y_m": stayed["y_m"],
                "true_y_cm": stayed["y_cm"],
                "true_x_m": stayed["x_m"],
                "reconstructed_y_m": stayed["y_reconstructed_m"],
                "reconstructed_x_m": stayed["x_reconstructed_m"],
            },
            "narrow_wrap": {
                "name": outside["name"],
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
            "name": extra["name"],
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

    main = run_phase_encode(seed=seed, regions=MAIN_REGIONS, fov_y_m=FOV_Y_M)
    render_f1_sequence(out_dir / "phase_encoding_sequence.png", main)
    render_f2_kspace_lines(out_dir / "phase_encoding_kspace_lines.png", main)

    narrow = run_phase_encode(seed=seed, regions=MAIN_REGIONS, fov_y_m=FOV_Y_NARROW_M)
    render_f3_fov(out_dir / "phase_encoding_fov_wrap.png", main, narrow)

    alias = run_phase_encode(seed=seed, regions=ALIAS_REGIONS, fov_y_m=FOV_Y_M)
    render_f4_alias(out_dir / "phase_encoding_alias.png", alias)

    probes = [
        run_reference_spin(name=name, x_m=x_m, y_m=y_m, seed=seed)
        for name, x_m, y_m in PHASE_PROBES
    ]
    render_f5_phase(out_dir / "phase_encoding_phase.png", probes, main, narrow)

    figure_names = [
        "phase_encoding_sequence.png",
        "phase_encoding_kspace_lines.png",
        "phase_encoding_fov_wrap.png",
        "phase_encoding_alias.png",
        "phase_encoding_phase.png",
    ]
    bundle = {
        "main": main,
        "fov_narrow": narrow,
        "alias": alias,
        "probes": probes,
        "figure_names": figure_names,
    }
    write_json(out_dir / "phase_encoding.json", teaching_document(bundle))
    return bundle
