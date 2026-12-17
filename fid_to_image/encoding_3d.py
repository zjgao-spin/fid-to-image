"""Second phase-encode direction: a Cartesian k-space volume.

The phase-encoding demo fills one kx–ky plane. The 2D reconstruction demo
turns that plane into an image. This demo adds a Gz blip. Stepping kz stacks
those planes into a volume, and a 3D FFT puts each shape on its own partition.

The phantom is the same disk, ellipse, and bar, each copied onto one z. A ky
loop with no Gz blip is the kz = 0 plane: its 2D FFT still shows every shape.
Partition spacing Δz = FOV_z / Nz is the Fourier pixel along z. It is not a
slice thickness. There is no slice gap, and aliasing along z is not measured.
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
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, Rectangle

from fid_to_image.fid_spectrum import (
    B0_TESLA,
    F0_HZ,
    GAMMA_BAR_1H_HZ_PER_T,
    WATER_PPM,
)
from fid_to_image.frequency_encoding import READOUT_SIGN
from fid_to_image.phase_encoding import (
    COM_MARGIN_M,
    MAIN_REGIONS,
    SAMPLE_SPACING_M,
    T1_PLACEHOLDER_S,
    T2_S,
    WaterRegion,
    half_extents_m,
    magnitude_com,
    reconstruct,
    region_isochromats,
)
from fid_to_image.sequences import phase_encode_cartesian, phase_encode_ordinates, phase_encode_volume

DEMO_SEED = 42
N_READ = 32
N_PHASE = 32
N_PARTITION = 8
DWELL_S = 20e-6
FOV_X_M = 0.16
FOV_Y_M = 0.16
FOV_Z_M = 0.16
RECOVERY_S = 15.0
RF_DURATION_S = 200e-6
T2DASH_S = 1.0e6
DIFFUSION = 0.0
B1 = 1.0
SPIN_COUNT = 1
NYQUIST_PER_M = 1.0e9
POSITION_TOLERANCE_M = 5e-4
MODEL_REL_ERROR_MAX = 1e-4

# The 2D shapes, each on one partition of a 16 cm field of view with Nz = 8.
# z = m · FOV_z / Nz, so each shape sits on one Fourier bin.
SLAB_Z_M = {
    "disk": -0.04,
    "ellipse": 0.0,
    "bar": 0.04,
}
PROBES: tuple[tuple[str, float], ...] = (
    ("probe_z-4", -0.04),
    ("probe_z+4", 0.04),
)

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
PURPLE = "#6C5B8A"
TEAL = "#0F7C82"
INK = "#1a1a1a"
MUTED = "#5c5c5c"
PALE = "#f6f4f1"

REGION_COLOR = {
    "disk": "#4C72B0",
    "ellipse": "#3E8C57",
    "bar": "#C44E52",
}

SCOPE = (
    "Cartesian 3D encoding of the disk, ellipse, and bar. Each shape keeps "
    "its x and y and sits at one z. A ky loop with no Gz blip fills one "
    "kx–ky plane; its 2D FFT does not resolve z. A second phase-encode blip "
    "steps kz, the planes form a volume, and a 3D FFT separates the shapes. "
    "ADC means sampled signal points, not a diffusion coefficient. No "
    "slice-select gradient, no 180°, and no chemical shift."
)

SIGN_CONVENTION = (
    "MRzero applies exp(-i 2π (kx x + ky y + kz z)) with "
    "k = ∫ (γ/2π) G dt. ky and kz are the blip areas after that excitation. "
    "The readout plateau is Gx = -|Gx|, the same rule as the phase-encoding "
    "demo. Ordinates are (N/2 - 1/2 - n) / FOV, first sample most positive, "
    "Δk = -1/FOV. The 3D FFT is fftshift(fftn) of the ADC array in "
    "acquisition order (kz, ky, kx). fftfreq is not reversed. "
    "Water's chemical shift is 0 Hz, so every isochromat's MRzero B0 is 0."
)

FOV_FORMULA = (
    "FOV_x = BW / ((γ/2π) |Gx|), BW = 1/dwell. "
    "FOV_y = 1/|Δky| and FOV_z = 1/|Δkz|. "
    "Δx = FOV_x / Nx, Δy = FOV_y / Ny, Δz = FOV_z / Nz. "
    "Δz is the Fourier pixel along z. It is not a slice-select thickness."
)

PARAMETERS_NOTE = (
    "Centers, sizes, PD, and the three z values are prescribed teaching "
    "values. Each isochromat carries its region's PD. The in-plane lattice "
    "is 2.5 mm, the same lattice as the phase-encoding phantom. Every "
    "isochromat of a shape shares that shape's z."
)

TITLE_ZH = "三维编码：两个相位编码方向上的体积"

NOT_THIS_ARTICLE = (
    "Δz = FOV_z / Nz is the Fourier pixel of this acquisition. The shapes "
    "have no thickness. No slice-select gradient is played, so Δz is not a "
    "slice thickness. The partitions are adjacent samples of one 3D Fourier "
    "transform. There is no slice gap: an empty image is a z where the "
    "phantom has no water. Every shape lies inside FOV_z. Aliasing along z "
    "is not measured, and this is not a stack of slice-selective 2D slices. "
    "Resolution and aliasing along the third direction, and the comparison "
    "with multislice 2D, belong to the following article "
    "「第三方向上的分辨和混叠：多层二维与三维容积」."
)


@dataclass(frozen=True)
class Spin:
    x_m: float
    y_m: float
    z_m: float
    pd: float
    t2_s: float = T2_S
    t1_s: float = T1_PLACEHOLDER_S


def _package_versions() -> dict[str, str]:
    return {
        "MRzeroCore": version("MRzeroCore"),
        "pypulseq": version("pypulseq"),
        "numpy": version("numpy"),
        "torch": version("torch"),
    }


def volume_regions() -> tuple[WaterRegion, ...]:
    """Disk, ellipse, and bar, in the phase-encoding order."""
    names = [region.name for region in MAIN_REGIONS]
    if set(names) != set(SLAB_Z_M):
        raise RuntimeError(f"slab z does not match the 2D regions: {names}")
    return tuple(MAIN_REGIONS)


def volume_spins(regions: Sequence[WaterRegion] | None = None) -> tuple[Spin, ...]:
    regions = volume_regions() if regions is None else tuple(regions)
    spins: list[Spin] = []
    for region in regions:
        z_m = float(SLAB_Z_M[region.name])
        for spin in region_isochromats(region):
            spins.append(
                Spin(
                    float(spin.x_m),
                    float(spin.y_m),
                    z_m,
                    float(spin.pd),
                    float(spin.t2_s),
                    float(spin.t1_s),
                )
            )
    if not spins:
        raise RuntimeError("the 3D phantom has no isochromats")
    return tuple(spins)


def partition_axis(n_partition: int = N_PARTITION, fov_z_m: float = FOV_Z_M) -> np.ndarray:
    """Reconstructed z coordinates, negative to positive, in metres."""
    return np.fft.fftshift(np.fft.fftfreq(int(n_partition), d=1.0)) * float(fov_z_m)


def reconstruct_volume(
    signal: np.ndarray,
    *,
    dwell_s: float,
    g_abs_t_per_m: float,
    fov_y_m: float,
    fov_z_m: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """3D FFT of one Cartesian volume. No apodization and no zero-fill.

    ``signal`` is ``(n_partition, n_phase, n_read)`` in acquisition order.
    Returns ``(x_m, y_m, z_m, image)`` with ``image`` the same shape.
    """
    signal = np.asarray(signal, dtype=np.complex128)
    if signal.ndim != 3:
        raise ValueError(f"signal must be 3D, got shape {signal.shape}")
    n_partition, n_phase, n_read = signal.shape
    image = np.fft.fftshift(np.fft.fftn(signal))
    freq_hz = np.fft.fftshift(np.fft.fftfreq(n_read, d=float(dwell_s)))
    x_m = freq_hz / (GAMMA_BAR_1H_HZ_PER_T * float(g_abs_t_per_m))
    y_m = np.fft.fftshift(np.fft.fftfreq(n_phase, d=1.0)) * float(fov_y_m)
    z_m = np.fft.fftshift(np.fft.fftfreq(n_partition, d=1.0)) * float(fov_z_m)
    return x_m, y_m, z_m, image


def _window(x_m: np.ndarray, y_m: np.ndarray, cx: float, cy: float, hx: float, hy: float) -> np.ndarray:
    return (np.abs(np.asarray(x_m)[None, :] - float(cx)) <= float(hx)) & (
        np.abs(np.asarray(y_m)[:, None] - float(cy)) <= float(hy)
    )


def _write_seq(seq, seq_path: Path | None, prefix: str) -> Path:
    if seq_path is None:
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


def _build_phantom(spins: Sequence[Spin]) -> mr0.CustomVoxelPhantom:
    return mr0.CustomVoxelPhantom(
        pos=[[float(spin.x_m), float(spin.y_m), float(spin.z_m)] for spin in spins],
        PD=[float(spin.pd) for spin in spins],
        T1=[float(spin.t1_s) for spin in spins],
        T2=[float(spin.t2_s) for spin in spins],
        T2dash=T2DASH_S,
        D=DIFFUSION,
        B0=[0.0 for _ in spins],
        B1=B1,
    )


def _simulate(mrseq, spins: Sequence[Spin]) -> np.ndarray:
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
    array = np.squeeze(np.asarray(signal.detach().cpu().numpy()))
    return np.ascontiguousarray(array)


def _line_moments(mrseq, n_lines: int, n_read: int):
    """Played k during each ADC line, and the time base of the first line."""
    times = []
    rows = []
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
        rows.append(np.ascontiguousarray(gradm[adc], dtype=np.float64))
        flips.append(float(rep.pulse.angle.detach().cpu()))
    if len(times) != int(n_lines):
        raise RuntimeError(f"expected {n_lines} ADC lines, got {len(times)}")
    time0 = times[0]
    for time_s in times[1:]:
        if float(np.max(np.abs(time_s - time0))) > 1e-8:
            raise RuntimeError("ADC times differ between lines")
    if float(np.max(np.abs(np.asarray(flips) - flips[0]))) > 1e-5:
        raise RuntimeError("excitations do not share one flip angle")
    stacked = np.stack(rows)
    return time0, stacked, float(flips[0])


def _model_signal(spins: Sequence[Spin], time_s, kx, ky, kz, flip_rad: float) -> np.ndarray:
    """Sum of on-resonance isochromats along the played trajectory."""
    model = np.zeros(np.shape(kx), dtype=np.complex128)
    envelope = np.sin(float(flip_rad)) * np.exp(-np.asarray(time_s, dtype=np.float64) / T2_S)
    # T2 is the same for every spin in this phantom. PD differs.
    for spin in spins:
        if abs(float(spin.t2_s) - T2_S) > 1e-15:
            envelope_spin = (
                float(spin.pd)
                * np.sin(float(flip_rad))
                * np.exp(-np.asarray(time_s, dtype=np.float64) / float(spin.t2_s))
            )
        else:
            envelope_spin = float(spin.pd) * envelope
        phase = (
            np.asarray(kx) * float(spin.x_m)
            + np.asarray(ky) * float(spin.y_m)
            + np.asarray(kz) * float(spin.z_m)
        )
        model = model + envelope_spin.reshape(time_s.shape) * np.exp(-1j * 2.0 * np.pi * phase)
    return model


def _rel_error(samples: np.ndarray, model: np.ndarray) -> float:
    peak = float(np.max(np.abs(samples)))
    if peak <= 0.0:
        raise RuntimeError("simulated signal is zero")
    return float(np.max(np.abs(samples - model)) / peak)


def _region_xy(
    region: WaterRegion,
    x_m: np.ndarray,
    y_m: np.ndarray,
    magnitude: np.ndarray,
) -> dict:
    hx, hy = half_extents_m(region)
    x_hat, y_hat, total = magnitude_com(
        x_m,
        y_m,
        magnitude,
        region.x_m,
        region.y_m,
        hx + COM_MARGIN_M,
        hy + COM_MARGIN_M,
    )
    mask = _window(x_m, y_m, region.x_m, region.y_m, hx + COM_MARGIN_M, hy + COM_MARGIN_M)
    count = int(np.count_nonzero(mask))
    return {
        "x_reconstructed_m": float(x_hat),
        "y_reconstructed_m": float(y_hat),
        "window_mean_magnitude": float(total / count),
        "window_sum_magnitude": float(total),
    }


def run_volume(
    *,
    seed: int = DEMO_SEED,
    seq_path: Path | None = None,
) -> dict:
    """Simulate the kx–ky–kz volume and reconstruct it with a 3D FFT."""
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    spins = volume_spins()
    seq, meta = phase_encode_volume(
        n_read=N_READ,
        n_phase=N_PHASE,
        n_partition=N_PARTITION,
        dwell_s=DWELL_S,
        fov_x_m=FOV_X_M,
        fov_y_m=FOV_Y_M,
        fov_z_m=FOV_Z_M,
        readout_sign=READOUT_SIGN,
        recovery_s=RECOVERY_S,
        flip_deg=90.0,
        rf_duration=RF_DURATION_S,
        b0_tesla=B0_TESLA,
        gamma_hz_per_t=GAMMA_BAR_1H_HZ_PER_T,
    )
    own = seq_path is None
    path = _write_seq(seq, seq_path, "encoding_3d_")
    try:
        mrseq = _import_mrseq(path)
    finally:
        if own:
            path.unlink(missing_ok=True)
    n_lines = N_PARTITION * N_PHASE
    time_s, moments, flip_rad = _line_moments(mrseq, n_lines, N_READ)
    kx = moments[:, :, 0].reshape(N_PARTITION, N_PHASE, N_READ)
    ky = moments[:, :, 1].reshape(N_PARTITION, N_PHASE, N_READ)
    kz = moments[:, :, 2].reshape(N_PARTITION, N_PHASE, N_READ)
    ky_line = ky.mean(axis=2)
    kz_line = kz.mean(axis=2)
    prescribed_ky = np.asarray(phase_encode_ordinates(N_PHASE, FOV_Y_M))
    prescribed_kz = np.asarray(phase_encode_ordinates(N_PARTITION, FOV_Z_M))
    if float(np.max(np.abs(ky - ky_line[:, :, None]))) > 1e-4:
        raise RuntimeError("ky is not constant along a readout")
    if float(np.max(np.abs(kz - kz_line[:, :, None]))) > 1e-4:
        raise RuntimeError("kz is not constant along a readout")
    samples = _simulate(mrseq, spins).reshape(N_PARTITION, N_PHASE, N_READ)
    # Broadcast the first line's time across the readout axis.
    time_grid = np.broadcast_to(time_s.reshape(1, 1, N_READ), samples.shape)
    model = _model_signal(spins, time_grid, kx, ky, kz, flip_rad)
    x_m, y_m, z_m, image = reconstruct_volume(
        samples,
        dwell_s=float(meta["dwell_s"]),
        g_abs_t_per_m=float(meta["g_abs_T_per_m"]),
        fov_y_m=float(meta["fov_y_m"]),
        fov_z_m=float(meta["fov_z_m"]),
    )
    return {
        "seed": int(seed),
        "sequence": seq,
        "meta": meta,
        "spins": spins,
        "time_s": time_s,
        "signal": samples.astype(np.complex128, copy=False),
        "kx_adc_per_m": kx,
        "ky_adc_per_m": ky,
        "kz_adc_per_m": kz,
        "ky_line_per_m": ky_line,
        "kz_line_per_m": kz_line,
        "ky_area_max_abs_error": float(np.max(np.abs(ky_line - prescribed_ky[None, :]))),
        "kz_area_max_abs_error": float(np.max(np.abs(kz_line - prescribed_kz[:, None]))),
        "x_m": x_m,
        "y_m": y_m,
        "z_m": z_m,
        "image": image,
        "magnitude": np.abs(image),
        "flip_rad": flip_rad,
        "max_rel_error": _rel_error(samples, model),
        "n_isochromats": len(spins),
        "versions": _package_versions(),
        "regions": _partition_records(x_m, y_m, z_m, np.abs(image)),
        "within_volume": plane_magnitude_span(samples),
        "dft_scale": dft_scale(samples),
    }


def run_plane(*, seed: int = DEMO_SEED, seq_path: Path | None = None) -> dict:
    """The ky loop only. kz = 0. This is the plane the 2D chain reconstructs."""
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    spins = volume_spins()
    seq, meta = phase_encode_cartesian(
        n_read=N_READ,
        n_phase=N_PHASE,
        dwell_s=DWELL_S,
        fov_x_m=FOV_X_M,
        fov_y_m=FOV_Y_M,
        readout_sign=READOUT_SIGN,
        recovery_s=RECOVERY_S,
        flip_deg=90.0,
        rf_duration=RF_DURATION_S,
        b0_tesla=B0_TESLA,
        gamma_hz_per_t=GAMMA_BAR_1H_HZ_PER_T,
    )
    own = seq_path is None
    path = _write_seq(seq, seq_path, "encoding_3d_plane_")
    try:
        mrseq = _import_mrseq(path)
    finally:
        if own:
            path.unlink(missing_ok=True)
    time_s, moments, flip_rad = _line_moments(mrseq, N_PHASE, N_READ)
    kx = moments[:, :, 0]
    ky = moments[:, :, 1]
    kz = moments[:, :, 2]
    if float(np.max(np.abs(kz))) > 1e-6:
        raise RuntimeError("the kz = 0 plane has a played kz")
    samples = _simulate(mrseq, spins).reshape(N_PHASE, N_READ)
    model = _model_signal(spins, np.broadcast_to(time_s, samples.shape), kx, ky, kz, flip_rad)
    x_m, y_m, image = reconstruct(
        samples,
        dwell_s=float(meta["dwell_s"]),
        g_abs_t_per_m=float(meta["g_abs_T_per_m"]),
        fov_y_m=float(meta["fov_y_m"]),
    )
    regions = []
    for region in volume_regions():
        record = _region_xy(region, x_m, y_m, np.abs(image))
        record["name"] = region.name
        record["z_m"] = float(SLAB_Z_M[region.name])
        regions.append(record)
    return {
        "seed": int(seed),
        "sequence": seq,
        "meta": meta,
        "signal": samples.astype(np.complex128, copy=False),
        "kx_adc_per_m": kx,
        "ky_line_per_m": ky.mean(axis=1),
        "x_m": x_m,
        "y_m": y_m,
        "image": image,
        "magnitude": np.abs(image),
        "max_rel_error": _rel_error(samples, model),
        "n_isochromats": len(spins),
        "regions": regions,
        "block_durations_s": [float(value) for value in meta["block_durations_s"]],
    }


def run_probe(*, name: str, z_m: float, seed: int = DEMO_SEED) -> dict:
    """One water isochromat at x = y = 0, used to read phase versus kz."""
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    spins = (Spin(0.0, 0.0, float(z_m), 1.0),)
    seq, meta = phase_encode_volume(
        n_read=N_READ,
        n_phase=N_PHASE,
        n_partition=N_PARTITION,
        dwell_s=DWELL_S,
        fov_x_m=FOV_X_M,
        fov_y_m=FOV_Y_M,
        fov_z_m=FOV_Z_M,
        readout_sign=READOUT_SIGN,
        recovery_s=RECOVERY_S,
        flip_deg=90.0,
        rf_duration=RF_DURATION_S,
        b0_tesla=B0_TESLA,
        gamma_hz_per_t=GAMMA_BAR_1H_HZ_PER_T,
    )
    path = _write_seq(seq, None, "encoding_3d_probe_")
    try:
        mrseq = _import_mrseq(path)
    finally:
        path.unlink(missing_ok=True)
    time_s, moments, flip_rad = _line_moments(mrseq, N_PARTITION * N_PHASE, N_READ)
    kx = moments[:, :, 0].reshape(N_PARTITION, N_PHASE, N_READ)
    ky = moments[:, :, 1].reshape(N_PARTITION, N_PHASE, N_READ)
    kz = moments[:, :, 2].reshape(N_PARTITION, N_PHASE, N_READ)
    samples = _simulate(mrseq, spins).reshape(N_PARTITION, N_PHASE, N_READ)
    model = _model_signal(
        spins, np.broadcast_to(time_s.reshape(1, 1, N_READ), samples.shape), kx, ky, kz, flip_rad
    )
    ix = int(np.argmin(np.abs(kx[0, 0])))
    kz_line = np.asarray(phase_encode_ordinates(N_PARTITION, FOV_Z_M))
    predicted = -2.0 * np.pi * kz_line[:, None] * float(z_m)
    measured = np.angle(samples[:, :, ix])
    residual = np.angle(np.exp(1j * (measured - predicted)))
    slope = float(np.polyfit(np.repeat(kz_line, N_PHASE), (predicted + residual).reshape(-1), 1)[0])
    return {
        "name": name,
        "z_m": float(z_m),
        "kx_sample_per_m": float(kx[0, 0, ix]),
        "max_abs_phase_error_rad": float(np.max(np.abs(residual))),
        "ky_phase_span_rad": float(
            np.max(np.max(residual, axis=1) - np.min(residual, axis=1))
        ),
        "slope_rad_m": slope,
        "expected_slope_rad_m": float(-2.0 * np.pi * float(z_m)),
        "max_rel_error": _rel_error(samples, model),
        "meta_kz_first_per_m": float(meta["kz_first_per_m"]),
    }


def _partition_records(x_m, y_m, z_m, magnitude: np.ndarray) -> list[dict]:
    rows = []
    for region in volume_regions():
        spins = region_isochromats(region)
        hx, hy = half_extents_m(region)
        mask = _window(
            x_m, y_m, region.x_m, region.y_m, hx + COM_MARGIN_M, hy + COM_MARGIN_M
        )
        sums = np.array([float(magnitude[index][mask].sum()) for index in range(magnitude.shape[0])])
        total = float(sums.sum())
        index = int(np.argmax(sums))
        expected = int(np.argmin(np.abs(np.asarray(z_m) - float(SLAB_Z_M[region.name]))))
        placed = _region_xy(region, x_m, y_m, magnitude[index])
        others = []
        for other in volume_regions():
            if other.name == region.name:
                continue
            ohx, ohy = half_extents_m(other)
            omask = _window(x_m, y_m, other.x_m, other.y_m, ohx + COM_MARGIN_M, ohy + COM_MARGIN_M)
            others.append(float(np.mean(magnitude[index][omask])))
        own_mean = float(np.mean(magnitude[index][mask]))
        rows.append(
            {
                "name": region.name,
                "kind": region.kind,
                "x_m": float(region.x_m),
                "y_m": float(region.y_m),
                "z_m": float(SLAB_Z_M[region.name]),
                "z_cm": float(SLAB_Z_M[region.name]) * 100.0,
                "x_cm": float(region.x_m) * 100.0,
                "y_cm": float(region.y_m) * 100.0,
                "PD": float(region.pd),
                "T2_s": float(region.t2_s),
                "n_isochromats": len(spins),
                "partition_index": index,
                "expected_partition_index": expected,
                "partition_z_m": float(z_m[index]),
                "x_reconstructed_m": placed["x_reconstructed_m"],
                "y_reconstructed_m": placed["y_reconstructed_m"],
                "energy_fraction_on_partition": float(sums[index] / total) if total > 0.0 else 0.0,
                "window_mean_magnitude": own_mean,
                "other_window_mean_over_own": float(max(others) / own_mean) if own_mean > 0.0 else 0.0,
                "radius_m": float(region.radius_m),
                "semi_x_m": float(region.semi_x_m),
                "semi_y_m": float(region.semi_y_m),
                "width_m": float(region.width_m),
                "height_m": float(region.height_m),
            }
        )
    return rows


def plane_magnitude_span(signal: np.ndarray) -> dict:
    """|2D FFT| of every kz plane.

    Each shape has one z, so a kz blip multiplies that whole shape by
    exp(−i 2π kz z). Inside a shape the magnitude barely moves. Where the
    unapodized sidelobes overlap, the relative phase does change the
    magnitude. A 2D FFT of one plane still shows every shape.
    """
    signal = np.asarray(signal)
    magnitudes = [np.abs(np.fft.fftshift(np.fft.fft2(signal[index]))) for index in range(signal.shape[0])]
    peak = float(max(np.max(plane) for plane in magnitudes))
    n_phase, n_read = signal.shape[1], signal.shape[2]
    g_abs = (1.0 / DWELL_S) / (GAMMA_BAR_1H_HZ_PER_T * FOV_X_M)
    x_m = np.fft.fftshift(np.fft.fftfreq(n_read, d=DWELL_S)) / (GAMMA_BAR_1H_HZ_PER_T * g_abs)
    y_m = np.fft.fftshift(np.fft.fftfreq(n_phase, d=1.0)) * FOV_Y_M
    worst = 0.0
    worst_index = 0
    worst_xy = (0, 0)
    reference = magnitudes[0]
    for index, plane in enumerate(magnitudes[1:], start=1):
        diff = np.abs(plane - reference)
        flat = int(np.argmax(diff))
        iy, ix = divmod(flat, diff.shape[1])
        rel = float(diff[iy, ix] / peak)
        if rel >= worst:
            worst = rel
            worst_index = index
            worst_xy = (iy, ix)
    inside = {}
    for region in volume_regions():
        hx, hy = half_extents_m(region)
        mask = _window(x_m, y_m, region.x_m, region.y_m, hx, hy)
        own = float(reference[mask].max())
        inside[region.name] = float(
            max(np.max(np.abs(plane - reference)[mask]) for plane in magnitudes[1:]) / own
        )
    iy, ix = worst_xy
    return {
        "n_planes": int(signal.shape[0]),
        "max_rel_magnitude_difference": worst,
        "worst_plane_index": int(worst_index),
        "worst_x_m": float(x_m[ix]),
        "worst_y_m": float(y_m[iy]),
        "outer_planes_max_rel_difference": float(np.max(np.abs(magnitudes[0] - magnitudes[-1])) / peak),
        "max_rel_inside_shape": inside,
        "peak_abs_fft2": peak,
    }


def dft_scale(signal: np.ndarray) -> dict:
    """Peak |3D FFT| divided by the peak |2D FFT| of one kz plane.

    For a set of unit-magnitude phase ramps on the Fourier grid, the
    unnormalized FFT along kz multiplies that peak by Nz.
    """
    signal = np.asarray(signal)
    image = np.abs(np.fft.fftshift(np.fft.fftn(signal)))
    plane = np.abs(np.fft.fftshift(np.fft.fft2(signal[0])))
    n_partition = int(signal.shape[0])
    return {
        "n_partition": n_partition,
        "peak_3d": float(np.max(image)),
        "peak_plane": float(np.max(plane)),
        "peak_ratio": float(np.max(image) / np.max(plane)),
        "ratio_minus_nz": float(np.max(image) / np.max(plane) - n_partition),
    }


def plane_vs_volume_magnitude(plane: dict, volume: dict) -> dict:
    """|2D FFT| of the kz = 0 acquisition against one plane of the volume."""
    kz0 = np.abs(plane["image"])
    other = np.abs(np.fft.fftshift(np.fft.fft2(volume["signal"][0])))
    peak = float(max(np.max(kz0), np.max(other)))
    return {
        "max_rel_difference": float(np.max(np.abs(kz0 - other)) / peak),
        "plane_max_rel_error": float(plane["max_rel_error"]),
        "volume_max_rel_error": float(volume["max_rel_error"]),
    }


def _minus(text: str) -> str:
    return text.replace("-", "−")


def _cm(z_m: float) -> str:
    cm = float(z_m) * 100.0
    if abs(cm) < 0.05:
        return "0"
    return _minus(f"{cm:+.0f}")


def _polish(ax) -> None:
    for spine in ax.spines.values():
        spine.set_linewidth(0.6)
        spine.set_color("#3a3a3a")
    ax.tick_params(width=0.5, length=3.0, color="#3a3a3a", labelsize=8)


def _integrate(time_s: np.ndarray, gradient_hz_per_m: np.ndarray) -> np.ndarray:
    moment = 0.5 * (gradient_hz_per_m[:-1] + gradient_hz_per_m[1:]) * np.diff(time_s)
    return np.concatenate([[0.0], np.cumsum(moment)])


def _trap(t0: float, amplitude: float, rise: float, flat: float, fall: float):
    times = [float(t0), float(t0) + float(rise)]
    values = [0.0, float(amplitude)]
    if flat > 0.0:
        times.append(float(t0) + float(rise) + float(flat))
        values.append(float(amplitude))
    times.append(float(t0) + float(rise) + float(flat) + float(fall))
    values.append(0.0)
    return np.asarray(times), np.asarray(values)


def _bin_edges(centers: np.ndarray) -> tuple[float, float]:
    centers = np.asarray(centers, dtype=np.float64)
    step = float(centers[1] - centers[0])
    first = float(centers[0] - 0.5 * step)
    last = float(centers[-1] + 0.5 * step)
    return min(first, last), max(first, last)


def _show_bins(ax, values, extent, *, cmap, vmin, vmax):
    values = np.asarray(values, dtype=np.float64)
    ny, nx = values.shape
    x0, x1, y0, y1 = extent
    xe = np.linspace(x0, x1, nx + 1)
    ye = np.linspace(y0, y1, ny + 1)
    return ax.pcolormesh(
        xe,
        ye,
        np.ma.masked_invalid(values),
        cmap=cmap,
        vmin=float(vmin),
        vmax=float(vmax),
        shading="flat",
        linewidth=0.0,
        antialiased=False,
        rasterized=True,
        zorder=1,
    )


def _kspace_display(plane: np.ndarray, kx: np.ndarray, ky: np.ndarray):
    """Sqrt magnitude, +k toward the top and the right."""
    display = np.sqrt(np.abs(np.asarray(plane, dtype=np.complex128)))
    shown = display[::-1, ::-1]
    extent = [*_bin_edges(np.asarray(kx)), *_bin_edges(np.asarray(ky))]
    # _bin_edges returns (low, high) for x then we pass y next.
    # Callers pass kx samples and ky samples. Extent is [x0, x1, y0, y1].
    return shown, [extent[0], extent[1], extent[2], extent[3]]


def _image_panel(ax, magnitude, x_m, y_m, *, vmin, vmax, fov_x_cm, fov_y_cm, draw_fov: bool):
    x_cm = np.asarray(x_m) * 100.0
    y_cm = np.asarray(y_m) * 100.0
    extent = [*_bin_edges(x_cm), *_bin_edges(y_cm)]
    artist = _show_bins(ax, magnitude, extent, cmap="magma", vmin=vmin, vmax=vmax)
    if draw_fov:
        half_x = 0.5 * float(fov_x_cm)
        half_y = 0.5 * float(fov_y_cm)
        ax.add_patch(
            Rectangle(
                (-half_x, -half_y),
                float(fov_x_cm),
                float(fov_y_cm),
                fill=False,
                ls="--",
                lw=0.8,
                ec="#d0d0d0",
                zorder=4,
            )
        )
    ax.set_aspect("equal", adjustable="box")
    return artist


def _outline(ax, record: dict, color: str) -> None:
    x_cm = float(record["x_m"]) * 100.0
    y_cm = float(record["y_m"]) * 100.0
    kind = record["kind"]
    kwargs = dict(fill=False, ec=color, lw=0.9, zorder=5)
    if kind == "disk":
        patch = Circle((x_cm, y_cm), float(record["radius_m"]) * 100.0, **kwargs)
    elif kind == "ellipse":
        patch = Ellipse(
            (x_cm, y_cm),
            float(record["semi_x_m"]) * 200.0,
            float(record["semi_y_m"]) * 200.0,
            **kwargs,
        )
    elif kind == "rectangle":
        width = float(record["width_m"]) * 100.0
        height = float(record["height_m"]) * 100.0
        patch = Rectangle((x_cm - 0.5 * width, y_cm - 0.5 * height), width, height, **kwargs)
    else:
        raise ValueError(f"unknown region kind {kind}")
    ax.add_patch(patch)


def _draw_story(ax) -> None:
    """Line, then plane, then volume. One axes, so the titles stay with the drawings."""
    ax.set_xlim(0.0, 10.0)
    ax.set_ylim(0.0, 15.4)
    ax.axis("off")

    def iso(x, y, z, origin, scale):
        return (
            origin[0] + scale * (x + 0.50 * y),
            origin[1] + scale * (z + 0.36 * y),
        )

    def segment(p0, p1, origin, scale, **kwargs):
        a = iso(*p0, origin, scale)
        b = iso(*p1, origin, scale)
        ax.plot([a[0], b[0]], [a[1], b[1]], solid_capstyle="round", **kwargs)

    def arrow(p0, p1, origin, scale, color, lw=1.35):
        a = iso(*p0, origin, scale)
        b = iso(*p1, origin, scale)
        ax.add_patch(
            FancyArrowPatch(
                a,
                b,
                arrowstyle="-|>",
                mutation_scale=8,
                lw=lw,
                color=color,
                shrinkA=0,
                shrinkB=0,
                zorder=5,
            )
        )

    def sheet(z, origin, scale, color, lw, fill=0.0):
        corners = [(0.0, 0.0, z), (1.0, 0.0, z), (1.0, 1.0, z), (0.0, 1.0, z)]
        pts = [iso(*corner, origin, scale) for corner in corners]
        if fill:
            ax.fill([p[0] for p in pts], [p[1] for p in pts], color=color, alpha=fill, lw=0, zorder=1)
        closed = pts + [pts[0]]
        ax.plot(
            [p[0] for p in closed],
            [p[1] for p in closed],
            color=color,
            lw=lw,
            solid_capstyle="round",
            zorder=3,
        )

    ax.text(0.15, 14.85, "1   Readout", fontsize=10.5, color=INK, va="top")
    arrow((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.7, 13.15), 3.4, RED, lw=2.0)
    ax.text(4.4, 13.15, "one kx line", color=RED, fontsize=8.5, va="center")

    ax.plot([0.15, 9.7], [12.35, 12.35], color="#e6e6e6", lw=0.6)
    ax.text(0.15, 12.05, "2   First phase encode", fontsize=10.5, color=INK, va="top")
    ax.text(6.55, 11.55, "the 2D chain", color=MUTED, fontsize=8, style="italic", va="center")
    origin = (0.55, 8.55)
    scale = 3.15
    sheet(0.0, origin, scale, PURPLE, 1.45, fill=0.14)
    for frac in (0.22, 0.44, 0.66, 0.88):
        segment((0.0, frac, 0.0), (1.0, frac, 0.0), origin, scale, color=RED, lw=0.85, alpha=0.9, zorder=2)
    ax.text(0.55, 8.15, "ky fills one kx–ky plane", color=PURPLE, fontsize=8.5, va="top")

    ax.plot([0.15, 9.7], [7.55, 7.55], color="#e6e6e6", lw=0.6)
    ax.text(0.15, 7.25, "3   Second phase encode", fontsize=10.5, color=INK, va="top")
    ax.text(6.85, 6.75, "this article", color=MUTED, fontsize=8, style="italic", va="center")
    origin = (0.45, 1.35)
    scale = 2.35
    sheet(0.0, origin, scale, PURPLE, 1.35, fill=0.16)
    for frac in (0.35, 0.7):
        segment((0.0, frac, 0.0), (1.0, frac, 0.0), origin, scale, color=RED, lw=0.7, alpha=0.75, zorder=2)
    for z_value in np.linspace(0.16, 1.12, 7):
        sheet(float(z_value), origin, scale, TEAL, 0.95)
    arrow((1.32, 0.08, 0.0), (1.32, 0.08, 1.12), origin, scale, TEAL, lw=1.25)
    tip = iso(1.48, 0.08, 0.58, origin, scale)
    ax.text(tip[0], tip[1], r"$k_z$", color=TEAL, fontsize=9, va="center")
    ax.text(0.45, 0.85, "kz stacks those planes", color=TEAL, fontsize=8.5, va="top")


def render_f1_sequence(path: Path, volume: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    seq = volume["sequence"]
    meta = volume["meta"]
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
    kx = _integrate(t_g, g_hz)
    gy_start = float(edges[1])
    shown_y = (0, N_PHASE // 2 - 1, N_PHASE - 1)
    shown_z = (0, N_PARTITION // 2 - 1, N_PARTITION - 1)
    styles = ("-", (0, (3.2, 1.3)), (0, (0.8, 1.2)))

    plt.close("all")
    fig = plt.figure(figsize=(12.4, 8.15), dpi=160, layout="constrained")
    grid = fig.add_gridspec(1, 2, width_ratios=[1.18, 0.92])
    left = grid[0].subgridspec(6, 1, height_ratios=[0.50, 1.05, 0.92, 0.95, 0.34, 1.22])
    axes = [fig.add_subplot(left[index, 0]) for index in range(6)]
    for panel in axes[1:]:
        panel.sharex(axes[0])
    story = fig.add_subplot(grid[0, 1])

    adc0 = float(t_adc[0]) * 1e3
    adc1 = float(t_adc[-1]) * 1e3

    ax = axes[0]
    rf0 = float(meta["rf_delay_s"]) * 1e3
    rf1 = (float(meta["rf_delay_s"]) + float(meta["rf_duration_s"])) * 1e3
    ax.fill_between([rf0, rf1], [0.0, 0.0], [1.0, 1.0], color=BLUE, alpha=0.22, lw=0, zorder=2)
    ax.plot([rf0, rf0, rf1, rf1], [0.0, 1.0, 1.0, 0.0], color=BLUE, lw=1.15, zorder=3)
    ax.set_ylim(-0.08, 1.35)
    ax.set_yticks([0.0, 1.0])
    ax.set_yticklabels(["0", "90°"])
    ax.set_ylabel("RF")
    ax.text(
        rf1 + 0.06,
        0.55,
        "200 µs, non-selective\n"
        f"{meta['n_excitations']} excitations. The 15 s wait is not shown.",
        fontsize=8,
        color=INK,
        va="center",
    )

    def _family(ax, steps, shown, color, ylabel):
        ax.axhline(0.0, color="#d0d0d0", lw=0.6, zorder=0)
        ax.axvspan(adc0, adc1, color=GREEN, alpha=0.12, zorder=0)
        peak = max(abs(float(step["amplitude_mT_per_m"])) for step in steps)
        for index, step in enumerate(steps):
            if index in shown:
                continue
            times, values = _trap(
                gy_start,
                float(step["amplitude_Hz_per_m"]),
                float(step["rise_s"]),
                float(step["flat_s"]),
                float(step["fall_s"]),
            )
            ax.plot(times * 1e3, values / gamma * 1e3, color=color, lw=0.4, alpha=0.10, zorder=1)
        for index, style in zip(shown, styles):
            step = steps[index]
            times, values = _trap(
                gy_start,
                float(step["amplitude_Hz_per_m"]),
                float(step["rise_s"]),
                float(step["flat_s"]),
                float(step["fall_s"]),
            )
            ax.plot(times * 1e3, values / gamma * 1e3, color=color, lw=1.45, ls=style, zorder=3)
        ax.set_ylabel(ylabel)
        ax.set_ylim(-peak * 1.45, peak * 1.55)
        return peak

    ax = axes[1]
    _family(ax, meta["gy_steps"], shown_y, PURPLE, r"$G_y$ (mT/m)")
    ax.text(
        0.98,
        0.08,
        "32 ky steps\noff during the ADC",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8,
        color=PURPLE,
    )

    ax = axes[2]
    _family(ax, meta["gz_steps"], shown_z, TEAL, r"$G_z$ (mT/m)")
    ax.text(
        0.98,
        0.08,
        "8 kz steps, same 280 µs\nso the readout does not move",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8,
        color=TEAL,
    )

    ax = axes[3]
    ax.axhline(0.0, color="#d0d0d0", lw=0.6, zorder=0)
    ax.axvspan(adc0, adc1, color=GREEN, alpha=0.12, zorder=0)
    ax.plot(t_g * 1e3, g_hz / gamma * 1e3, color=RED, lw=1.3, zorder=3)
    ax.set_ylabel(r"$G_x$ (mT/m)")
    g_read = float(meta["readout_amplitude_Hz_per_m"]) / gamma * 1e3
    g_pre = float(meta["prephaser_amplitude_Hz_per_m"]) / gamma * 1e3
    pad = max(abs(g_read), abs(g_pre)) * 0.42
    ax.set_ylim(min(g_read, 0.0) - pad, max(g_pre, 0.0) + pad)
    ax.text(0.5 * (edges[2] + edges[3]) * 1e3, g_pre * 0.55, "prephaser", color=RED, fontsize=8, ha="center")
    ax.text(0.5 * (edges[3] + edges[4]) * 1e3, g_read * 0.55, "readout", color=RED, fontsize=8, ha="center")

    ax = axes[4]
    ax.vlines(t_adc * 1e3, 0.0, 1.0, color=GREEN, lw=0.45)
    ax.set_ylim(-0.08, 1.25)
    ax.set_yticks([])
    ax.set_ylabel("ADC")
    ax.text(
        0.01,
        0.55,
        f"N = {meta['n_read']}  ·  dwell {float(meta['dwell_s']) * 1e6:.0f} µs  ·  on the plateau",
        transform=ax.transAxes,
        fontsize=8,
        color=GREEN,
        va="center",
    )

    ax = axes[5]
    ax.axhline(0.0, color="#d0d0d0", lw=0.6, zorder=0)
    ax.plot(t_g * 1e3, kx, color=RED, lw=1.45, zorder=3)
    k_traces = (
        (meta["gy_steps"][0], PURPLE, "-", r"$k_y$"),
        (meta["gy_steps"][-1], PURPLE, (0, (0.8, 1.15)), r"$k_y$"),
        (meta["gz_steps"][0], TEAL, "-", r"$k_z$"),
        (meta["gz_steps"][-1], TEAL, (0, (0.8, 1.15)), r"$k_z$"),
    )
    for step, color, style, symbol in k_traces:
        ordinate = float(step.get("ky_per_m", step.get("kz_per_m")))
        times, values = _trap(
            gy_start,
            float(step["amplitude_Hz_per_m"]),
            float(step["rise_s"]),
            float(step["flat_s"]),
            float(step["fall_s"]),
        )
        if times[-1] < t_end_s:
            times = np.concatenate([times, [t_end_s]])
            values = np.concatenate([values, [0.0]])
        trace = _integrate(times, values)
        ax.plot(times * 1e3, trace, color=color, lw=1.2, ls=style, zorder=3)
        label = _minus(f"{symbol} = {ordinate:+.3f}")
        # The negative ky line meets kx at the right edge. Label that one
        # where the blip has finished and kx is still near zero.
        if ordinate < -50.0:
            ax.text(
                float(edges[2]) * 1e3 + 0.03,
                float(trace[-1]) - 3.0,
                label,
                color=color,
                fontsize=7.4,
                ha="left",
                va="top",
            )
        else:
            ax.text(
                t_end_s * 1e3 - 0.02,
                float(trace[-1]) + 5.0,
                label,
                color=color,
                fontsize=7.4,
                ha="right",
                va="bottom",
            )
    peak_index = int(np.argmax(kx))
    ax.text(
        float(t_g[peak_index]) * 1e3 + 0.03,
        float(kx[peak_index]) + 11.0,
        r"$k_x$",
        color=RED,
        fontsize=8,
        ha="left",
        va="bottom",
    )
    mid = 0.5 * (float(t_adc[len(t_adc) // 2 - 1]) + float(t_adc[len(t_adc) // 2]))
    ax.plot([mid * 1e3], [0.0], marker="*", color=INK, ms=9, zorder=5)
    ax.annotate(
        r"$k_x = 0$",
        xy=(mid * 1e3, 0.0),
        xytext=(mid * 1e3 - 0.22, -52.0),
        fontsize=8,
        color=INK,
        arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.7, mutation_scale=7),
    )
    ax.set_ylabel("k (1/m)")
    ax.set_xlabel("Time from the start of one excitation (ms)")
    ax.set_xlim(-0.02, t_end_s * 1e3 + 0.06)
    ax.set_ylim(-125.0, 140.0)
    for panel in axes:
        _polish(panel)
        panel.tick_params(labelbottom=False)
    axes[-1].tick_params(labelbottom=True)
    _draw_story(story)

    fig.suptitle(
        "F1   Two phase-encode directions, then the readout\n"
        r"One excitation writes one $k_x$ line at one $(k_y, k_z)$.  "
        r"$k_y = (\gamma/2\pi)\int G_y\,dt$,  $k_z = (\gamma/2\pi)\int G_z\,dt$.",
        fontsize=12,
    )
    fig.savefig(path, dpi=160)
    plt.close(fig)


def render_f2_kspace(path: Path, plane: dict, volume: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    planes = []
    labels = []
    kx = volume["kx_adc_per_m"][0, 0]
    ky = volume["ky_line_per_m"][0]
    for index, kz_value in enumerate(volume["meta"]["kz_per_m"]):
        shown, extent = _kspace_display(volume["signal"][index], kx, ky)
        planes.append(shown)
        labels.append(kz_value)
    kz0, kz0_extent = _kspace_display(plane["signal"], plane["kx_adc_per_m"][0], plane["ky_line_per_m"])
    shared = max(float(np.max(kz0)), max(float(np.max(panel)) for panel in planes))
    cmap = plt.cm.magma.copy()

    plt.close("all")
    fig = plt.figure(figsize=(12.8, 6.7), dpi=160, layout="constrained")
    grid = fig.add_gridspec(2, 5, width_ratios=[1.45, 1, 1, 1, 1])
    main = fig.add_subplot(grid[:, 0])
    tiles = [fig.add_subplot(grid[row, 1 + col]) for row in range(2) for col in range(4)]
    main.set_facecolor(PALE)
    artist = _show_bins(main, kz0, kz0_extent, cmap=cmap, vmin=0.0, vmax=shared)
    main.set_title("kz = 0    ky only\nthis is the plane the 2D chain reconstructs", fontsize=10)
    main.set_xlabel(r"$k_x$ (1/m)")
    main.set_ylabel(r"$k_y$ (1/m)")
    main.set_aspect("equal", adjustable="box")
    _polish(main)
    for ax, shown, kz_value, slot in zip(tiles, planes, labels, range(8)):
        ax.set_facecolor(PALE)
        _show_bins(ax, shown, extent, cmap=cmap, vmin=0.0, vmax=shared)
        ax.set_title(_minus(f"kz = {kz_value:+.3f}"), fontsize=8, color=TEAL)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks([-100, 0, 100])
        ax.set_yticks([-100, 0, 100])
        if slot % 4 != 0:
            ax.tick_params(labelleft=False)
        else:
            ax.set_ylabel(r"$k_y$")
        if slot < 4:
            ax.tick_params(labelbottom=False)
        else:
            ax.set_xlabel(r"$k_x$")
        _polish(ax)
    fig.colorbar(artist, ax=[main, *tiles], fraction=0.03, pad=0.012, label=r"|ADC|$^{1/2}$")
    fig.suptitle(
        "F2   The second phase-encode direction stacks planes into a volume\n"
        r"Δ$k_z$ = −6.25 1/m.  Eight kx–ky planes, from +kz to −kz.  One square-root scale.",
        fontsize=12,
    )
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _shape_lookup(volume: dict) -> dict[str, dict]:
    return {record["name"]: record for record in volume["regions"]}


def render_f3_slices(path: Path, plane: dict, volume: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    scale = float(volume["meta"]["n_partition"])
    projection = np.asarray(plane["magnitude"])
    slices = np.asarray(volume["magnitude"]) / scale
    vmax = float(max(np.max(projection), np.max(slices)))
    by_name = _shape_lookup(volume)
    z_m = np.asarray(volume["z_m"])

    plt.close("all")
    fig = plt.figure(figsize=(12.8, 8.5), dpi=160, layout="constrained")
    grid = fig.add_gridspec(2, 1, height_ratios=[1.15, 1.0])
    top = grid[0].subgridspec(1, 2, width_ratios=[1.05, 0.95])
    bottom = grid[1].subgridspec(1, N_PARTITION)
    ax_image = fig.add_subplot(top[0, 0])
    ax_stem = fig.add_subplot(top[0, 1])
    ax_image.set_facecolor(PALE)
    artist = _image_panel(
        ax_image,
        projection,
        plane["x_m"],
        plane["y_m"],
        vmin=0.0,
        vmax=vmax,
        fov_x_cm=float(plane["meta"]["fov_x_m"]) * 100.0,
        fov_y_cm=float(plane["meta"]["fov_y_m"]) * 100.0,
        draw_fov=True,
    )
    for record in volume["regions"]:
        _outline(ax_image, record, "white")
        _outline(ax_image, record, INK)
    ax_image.text(-5.0, -4.7, "disk", color=REGION_COLOR["disk"], fontsize=8, ha="center",
                  bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9))
    ax_image.text(6.3, 1.5, "ellipse", color=REGION_COLOR["ellipse"], fontsize=8, ha="left", va="center",
                  bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9))
    ax_image.text(3.3, 6.0, "bar", color=REGION_COLOR["bar"], fontsize=8, ha="left", va="center",
                  bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9))
    ax_image.set_xlim(-8.6, 8.6)
    ax_image.set_ylim(-8.6, 8.6)
    ax_image.set_xlabel("x (cm), frequency encode")
    ax_image.set_ylabel("y (cm), phase encode")
    ax_image.set_title("2D FFT of the kz = 0 plane\nz is not resolved", fontsize=10)
    _polish(ax_image)

    peaks = [float(np.max(slices[index])) for index in range(N_PARTITION)]
    occupied = {int(record["partition_index"]): record for record in volume["regions"]}
    ax_stem.axhline(0.0, color="#d5d5d5", lw=0.6, zorder=0)
    ax_stem.plot(
        np.asarray(z_m) * 100.0,
        np.zeros(N_PARTITION),
        ls="none",
        marker="o",
        ms=3.4,
        color="#b4b4b4",
        zorder=1,
    )
    for index, (z_value, peak) in enumerate(zip(z_m, peaks)):
        record = occupied.get(index)
        color = REGION_COLOR[record["name"]] if record else "#b4b4b4"
        lw = 2.0 if record else 1.1
        ax_stem.plot([z_value * 100.0, z_value * 100.0], [0.0, peak], color=color, lw=lw, zorder=2)
        ax_stem.plot([z_value * 100.0], [peak], marker="o", ms=5.5 if record else 3.5, color=color, zorder=3)
        if record:
            ax_stem.text(
                z_value * 100.0,
                peak + 0.04 * vmax,
                record["name"],
                color=color,
                fontsize=8,
                ha="center",
                va="bottom",
            )
    ax_stem.set_xlim(-9.0, 8.0)
    ax_stem.set_ylim(0.0, vmax * 1.28)
    ax_stem.set_xticks([float(value) * 100.0 for value in z_m])
    ax_stem.set_xticklabels([_cm(float(value)) for value in z_m])
    ax_stem.set_xlabel("z (cm)")
    ax_stem.set_ylabel(r"|3D FFT| / $N_z$")
    ax_stem.set_title("Partition maximum\nΔz = 2.0 cm, the Fourier pixel", fontsize=10)
    ax_stem.text(
        0.98,
        0.04,
        "Empty z has no water.\nThere is no slice gap.",
        transform=ax_stem.transAxes,
        ha="right",
        va="bottom",
        fontsize=8,
        color=MUTED,
    )
    _polish(ax_stem)

    for index in range(N_PARTITION):
        ax = fig.add_subplot(bottom[0, index])
        ax.set_facecolor(PALE)
        _image_panel(
            ax,
            slices[index],
            volume["x_m"],
            volume["y_m"],
            vmin=0.0,
            vmax=vmax,
            fov_x_cm=16.0,
            fov_y_cm=16.0,
            draw_fov=False,
        )
        record = occupied.get(index)
        z_label = _cm(float(z_m[index]))
        if record:
            _outline(ax, record, REGION_COLOR[record["name"]])
            ax.set_title(f"{z_label} cm\n{record['name']}", fontsize=8, color=REGION_COLOR[record["name"]])
        else:
            ax.set_title(f"{z_label} cm", fontsize=8, color=MUTED)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color(REGION_COLOR[record["name"]] if record else "#d5d5d5")
            spine.set_linewidth(1.2 if record else 0.4)
    fig.colorbar(
        artist,
        ax=ax_image,
        fraction=0.046,
        pad=0.02,
        label=r"|FFT|    (partitions / $N_z$)",
    )
    fig.suptitle(
        "F3   A 3D Fourier transform separates the three shapes along z\n"
        "The kz = 0 image contains the disk, the ellipse, and the bar.  "
        "Each occupied partition contains one of them.",
        fontsize=12,
    )
    fig.savefig(path, dpi=160)
    plt.close(fig)


def render_f4_not_a_slice(path: Path, volume: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    signal = np.asarray(volume["signal"])
    scale = float(signal.shape[0])
    first = np.abs(np.fft.fftshift(np.fft.fft2(signal[0])))
    last = np.abs(np.fft.fftshift(np.fft.fft2(signal[-1])))
    difference = np.abs(first - last)
    peak = float(max(np.max(first), np.max(last)))
    rel = float(np.max(difference) / peak)
    by_name = _shape_lookup(volume)
    order = ("disk", "ellipse", "bar")
    slices = [np.asarray(volume["magnitude"][by_name[name]["partition_index"]]) / scale for name in order]

    plt.close("all")
    fig, axes = plt.subplots(2, 3, figsize=(12.2, 7.7), dpi=160, layout="constrained")
    kz_values = volume["meta"]["kz_per_m"]
    top_images = (first, last, difference)
    top_titles = (
        _minus(f"2D FFT of kz = {kz_values[0]:+.3f} 1/m"),
        _minus(f"2D FFT of kz = {kz_values[-1]:+.3f} 1/m"),
        _minus(f"|difference| / peak = {rel:.1e}"),
    )
    artist = None
    for ax, image, title in zip(axes[0], top_images, top_titles):
        ax.set_facecolor(PALE)
        artist = _image_panel(
            ax, image, volume["x_m"], volume["y_m"], vmin=0.0, vmax=peak, fov_x_cm=16, fov_y_cm=16, draw_fov=False
        )
        for record in volume["regions"]:
            _outline(ax, record, "white")
        ax.set_title(title, fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    axes[0, 0].set_ylabel("one kz plane\nstill every shape", fontsize=9)
    for ax, image, name in zip(axes[1], slices, order):
        record = by_name[name]
        ax.set_facecolor(PALE)
        _image_panel(
            ax, image, volume["x_m"], volume["y_m"], vmin=0.0, vmax=peak, fov_x_cm=16, fov_y_cm=16, draw_fov=False
        )
        _outline(ax, record, REGION_COLOR[name])
        ax.set_title(
            _minus(f"3D FFT at z = {record['z_cm']:+.0f} cm"),
            fontsize=9,
            color=REGION_COLOR[name],
        )
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color(REGION_COLOR[name])
            spine.set_linewidth(1.2)
    axes[1, 0].set_ylabel("one partition\none shape", fontsize=9)
    fig.colorbar(artist, ax=axes.ravel().tolist(), fraction=0.03, pad=0.012, label=r"|FFT|    (partitions divided by $N_z$)")
    fig.suptitle(
        "F4   A 2D Fourier transform of one plane does not resolve z\n"
        r"A kz blip multiplies each shape by exp(−i 2π kz z).  "
        "The magnitudes stay.  The third Fourier transform separates z.",
        fontsize=12,
    )
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return rel


def _phantom_summary() -> list[dict]:
    rows = []
    for region in volume_regions():
        spins = region_isochromats(region)
        rows.append(
            {
                "name": region.name,
                "kind": region.kind,
                "x_m": float(region.x_m),
                "y_m": float(region.y_m),
                "z_m": float(SLAB_Z_M[region.name]),
                "x_cm": float(region.x_m) * 100.0,
                "y_cm": float(region.y_m) * 100.0,
                "z_cm": float(SLAB_Z_M[region.name]) * 100.0,
                "PD": float(region.pd),
                "T2_s": float(region.t2_s),
                "n_isochromats": len(spins),
                "radius_m": float(region.radius_m),
                "semi_x_m": float(region.semi_x_m),
                "semi_y_m": float(region.semi_y_m),
                "width_m": float(region.width_m),
                "height_m": float(region.height_m),
            }
        )
    return rows


def _region_public(record: dict) -> dict:
    keys = (
        "name",
        "kind",
        "x_m",
        "y_m",
        "z_m",
        "x_cm",
        "y_cm",
        "z_cm",
        "PD",
        "n_isochromats",
        "partition_index",
        "partition_z_m",
        "x_reconstructed_m",
        "y_reconstructed_m",
        "energy_fraction_on_partition",
        "other_window_mean_over_own",
    )
    return {key: record[key] for key in keys}


def teaching_document(bundle: dict) -> dict:
    volume = bundle["volume"]
    plane = bundle["plane"]
    meta = volume["meta"]
    agreement = bundle["agreement"]
    return {
        "method": "phase_encode_volume_mrzero_fft3",
        "scope": SCOPE,
        "claim": (
            "The k-space figures are MRzero isochromat_sim ADC samples. "
            "The kz = 0 image is fftshift(fft2) of the ky loop with no Gz blip. "
            "The partitions are fftshift(fftn) of the kx–ky–kz volume, with no "
            "apodization and no zero-filling. ky and kz are the blip areas. "
            "The phase of one water isochromat at x = y = 0 is -2π kz z. "
            "The discrete-isochromat sum along the played trajectory is a check "
            "and is not drawn."
        ),
        "title_zh": TITLE_ZH,
        "seed": int(volume["seed"]),
        "packages": volume["versions"],
        "parameters_note": PARAMETERS_NOTE,
        "sign_convention": SIGN_CONVENTION,
        "fov_formula": FOV_FORMULA,
        "not_this_article": NOT_THIS_ARTICLE,
        "phantom": {
            "sample_spacing_m": SAMPLE_SPACING_M,
            "sample_rule": (
                "The in-plane lattice is the phase-encoding lattice. "
                "Every isochromat of a shape is given that shape's z. "
                "The shape has no thickness along z."
            ),
            "regions": _phantom_summary(),
        },
        "simulation": {
            "engine": "MRzeroCore.isochromat_sim",
            "builder_volume": "fid_to_image.sequences.phase_encode_volume",
            "builder_plane": "fid_to_image.sequences.phase_encode_cartesian",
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
            "chemical_shift": "All regions are water at 4.70 ppm = 0 Hz.",
            "slice_select": False,
        },
        "gradient": {
            "readout_formula": "FOV_x = BW / ((gamma/2pi) |Gx|), BW = 1/dwell",
            "ky_formula": "ky = (Ny/2 - 1/2 - n) / FOV_y",
            "kz_formula": "kz = (Nz/2 - 1/2 - p) / FOV_z",
            "pixel_formula": "delta_z = FOV_z / Nz",
            "g_abs_T_per_m": meta["g_abs_T_per_m"],
            "g_abs_mT_per_m": meta["g_abs_mT_per_m"],
            "pixel_bandwidth_hz": meta["pixel_bandwidth_hz"],
            "delta_x_m": meta["delta_x_m"],
            "delta_y_m": meta["delta_y_m"],
            "delta_z_m": meta["delta_z_m"],
            "delta_ky_per_m": meta["delta_ky_per_m"],
            "delta_kz_per_m": meta["delta_kz_per_m"],
            "ky_first_per_m": meta["ky_first_per_m"],
            "ky_last_per_m": meta["ky_last_per_m"],
            "kz_per_m": meta["kz_per_m"],
            "kz_first_per_m": meta["kz_first_per_m"],
            "kz_last_per_m": meta["kz_last_per_m"],
            "gy_first_mT_per_m": meta["gy_steps"][0]["amplitude_mT_per_m"],
            "gz_first_mT_per_m": meta["gz_steps"][0]["amplitude_mT_per_m"],
            "gz_first_area_per_m": meta["gz_steps"][0]["area_per_m"],
            "gy_first_rise_s": meta["gy_steps"][0]["rise_s"],
            "gy_first_flat_s": meta["gy_steps"][0]["flat_s"],
            "gy_first_fall_s": meta["gy_steps"][0]["fall_s"],
            "gz_first_rise_s": meta["gz_steps"][0]["rise_s"],
            "gz_first_flat_s": meta["gz_steps"][0]["flat_s"],
            "gz_first_fall_s": meta["gz_steps"][0]["fall_s"],
            "blip_duration_s": meta["blip_duration_s"],
            "gy_duration_natural_s": meta["gy_duration_natural_s"],
            "gz_duration_natural_s": meta["gz_duration_natural_s"],
            "kx_mid_adc_per_m": meta["kx_mid_adc_per_m"],
            "ky_area_max_abs_error_per_m": volume["ky_area_max_abs_error"],
            "kz_area_max_abs_error_per_m": volume["kz_area_max_abs_error"],
            "n_excitations": meta["n_excitations"],
            "loop_order": meta["loop_order"],
            "plane_block_durations_s": plane["block_durations_s"],
            "volume_block_durations_s": meta["block_durations_s"],
            "readout_does_not_move": plane["block_durations_s"] == meta["block_durations_s"],
        },
        "fft": {
            "apodization": "none",
            "zero_filling": "none",
            "plane": "fftshift(fft2) of the kz = 0 acquisition",
            "volume": "fftshift(fftn) of the (kz, ky, kx) ADC array",
            "display_scale": "partition magnitude is divided by Nz so a shape matches the kz = 0 image",
            "signal_shape": [N_PARTITION, N_PHASE, N_READ],
            "image_shape": [int(value) for value in volume["image"].shape],
            "z_m": [float(value) for value in volume["z_m"]],
            "dft_scale": volume["dft_scale"],
            "within_volume_plane_magnitudes": volume["within_volume"],
            "kz0_vs_one_volume_plane": agreement,
        },
        "plane_regions": [
            {
                "name": record["name"],
                "z_m": record["z_m"],
                "x_reconstructed_m": record["x_reconstructed_m"],
                "y_reconstructed_m": record["y_reconstructed_m"],
            }
            for record in plane["regions"]
        ],
        "volume_regions": [_region_public(record) for record in volume["regions"]],
        "phase_probes": [
            {
                "name": probe["name"],
                "z_m": probe["z_m"],
                "kx_sample_per_m": probe["kx_sample_per_m"],
                "max_abs_phase_error_rad": probe["max_abs_phase_error_rad"],
                "ky_phase_span_rad": probe["ky_phase_span_rad"],
                "slope_rad_m": probe["slope_rad_m"],
                "expected_slope_rad_m": probe["expected_slope_rad_m"],
                "max_rel_model_error": probe["max_rel_error"],
            }
            for probe in bundle["probes"]
        ],
        "errors": {
            "volume_max_rel_model_error": volume["max_rel_error"],
            "plane_max_rel_model_error": plane["max_rel_error"],
        },
        "figures": bundle["figure_names"],
    }


def write_json(path: Path, document: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=2) + "\n")


def run_encoding(*, seed: int = DEMO_SEED) -> dict:
    """Volume, the kz = 0 plane, and two phase probes."""
    volume = run_volume(seed=seed)
    plane = run_plane(seed=seed)
    probes = [run_probe(name=name, z_m=z_m, seed=seed) for name, z_m in PROBES]
    return {
        "volume": volume,
        "plane": plane,
        "probes": probes,
        "agreement": plane_vs_volume_magnitude(plane, volume),
    }


def run_all_figures(*, seed: int = DEMO_SEED, out_dir: Path) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(_RC):
        bundle = run_encoding(seed=seed)
        names = [
            "encoding_3d_sequence.png",
            "encoding_3d_kspace.png",
            "encoding_3d_slices.png",
            "encoding_3d_plane_is_not_a_slice.png",
        ]
        render_f1_sequence(out_dir / names[0], bundle["volume"])
        render_f2_kspace(out_dir / names[1], bundle["plane"], bundle["volume"])
        render_f3_slices(out_dir / names[2], bundle["plane"], bundle["volume"])
        render_f4_not_a_slice(out_dir / names[3], bundle["volume"])
        bundle["figure_names"] = names
        write_json(out_dir / "encoding_3d.json", teaching_document(bundle))
        return bundle
