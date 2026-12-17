"""Slice thickness and gap versus the Fourier pixel, and aliasing along z.

The previous demo stacked kx–ky planes with a second phase-encode blip and
separated three zero-thickness shapes with a 3D FFT. This demo does not
repeat that separation. The disk, the ellipse, and the bar now have a
prescribed extent along z. Multislice 2D excites three shifted copies of the
slice-selection sinc. The gap between nominal slices is spacing minus
thickness. The bar sits in that gap, so an ideal rectangle would not excite
it; the simulated sidelobes do. The 3D acquisition is a non-selective hard
pulse and a kz blip. Its pixel is Δz = FOV_z / Nz. That number is 10 mm in
this prescription, the same as the nominal slice thickness, and it is not
that thickness. A disk at z = −50 mm lies outside FOV_z and wraps to +30 mm.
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
    region_isochromats,
)
from fid_to_image.sequences import (
    phase_encode_ordinates,
    phase_encode_volume,
    slice_select_excitation,
    slice_selective_cartesian,
)
from fid_to_image.slice_selection import (
    FLIP_DEG,
    N_ADC,
    RF_DURATION_S as SINC_DURATION_S,
    TIME_BW_PRODUCT,
    summarize_profile,
)

DEMO_SEED = 42
N_READ = 32
N_PHASE = 32
N_PARTITION = 8
DWELL_S = 20e-6
FOV_X_M = 0.16
FOV_Y_M = 0.16
FOV_Z_M = 0.080
RECOVERY_S = 15.0
HARD_RF_S = 200e-6
SLICE_THICKNESS_M = 0.010
SLICE_SPACING_M = 0.020
SLICE_CENTERS_M = (-0.020, 0.0, 0.020)
PLANE_OFFSETS_M = (-0.0025, 0.0, 0.0025)
Z_PROFILE_MAX_M = 0.060
Z_PROFILE_STEP_M = 0.00025
T2DASH_S = 1.0e6
DIFFUSION = 0.0
B1 = 1.0
SPIN_COUNT = 1
NYQUIST_PER_M = 1.0e9
PD_PROFILE = 1.0
POSITION_TOLERANCE_M = 5e-4
MODEL_REL_ERROR_MAX = 1e-4

DISK, ELLIPSE, BAR = MAIN_REGIONS
OUTSIDE_DISK = WaterRegion(
    "outside_disk", "disk", 0.060, -0.050, 0.70, radius_m=0.010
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
ORANGE = "#DD8452"
INK = "#1a1a1a"
MUTED = "#5c5c5c"
PALE = "#f6f4f1"
SLICE_TINT = "#d7e3f4"
GAP_TINT = "#f3e0d4"

REGION_COLOR = {
    "disk": BLUE,
    "ellipse": GREEN,
    "bar": RED,
    "outside_disk": ORANGE,
}

TITLE_ZH = "第三方向上的分辨和混叠：多层二维与三维容积"
PREVIOUS_TITLE_ZH = "三维编码：两个相位编码方向上的体积"

PULSE_NOTE = (
    "90° truncated sinc, time–bandwidth product 4, duration 2.56 ms, "
    "apodization 0, center_pos 0.5. The envelope is "
    "numpy.sinc(BW_rf * (t − T/2)), and numpy.sinc(x) = sin(π x)/(π x). "
    "BW_rf = 4 / 2.56 ms = 1562.5 Hz is the full width of the rectangular "
    "spectrum of that infinite sinc. The plateau is Gz = +|Gz| with "
    "|Gz| = BW_rf / Δz_slice, so the nominal thickness is "
    "Δz_slice = BW_rf / ((γ/2π)|Gz|). The rephaser area is −½ the "
    "slice-select area. A slice at z_s sets rf.freq_offset = Gz · z_s. "
    "The phase offset stays 0."
)

PROFILE_METHOD = (
    "Each profile is the first ADC sample of slice_select_excitation, after "
    "the rephaser. One coil reads each isochromat. samples_slicesel and "
    "samples_offres are both 256, the number of RF samples. MRzero's "
    "pulseq_rs importer uses samples_offres when the RF frequency offset is "
    "not zero, and that phase ramp is what moves the slice. The plotted "
    "profile is |Mxy|. Later samples in the short ADC differ by T2 over a "
    "few hundred microseconds, with the gradients off."
)

SCOPE = (
    "Multislice 2D and a non-selective 3D volume of the same water phantom, "
    "compared along z. The disk, ellipse, and bar keep their x, y, and PD "
    "and gain a prescribed extent along z. A fourth disk lies outside FOV_z. "
    "ADC means sampled signal points, not a diffusion coefficient. No 180° "
    "and no chemical shift."
)

SIGN_CONVENTION = (
    "MRzero applies exp(−i 2π (kx x + ky y + kz z)) with "
    "k = ∫ (γ/2π) G dt. The readout plateau is Gx = −|Gx|. ky and kz use "
    "(N/2 − 1/2 − n) / FOV, first sample most positive, Δk = −1/FOV. "
    "Multislice images are fftshift(fft2) of each slice. The volume is "
    "fftshift(fftn) of the ADC array in order (kz, ky, kx). fftfreq is not "
    "reversed. Water is 0 Hz, so every isochromat's MRzero B0 is 0. "
    "Displayed 3D partitions are divided by Nz."
)

FOV_FORMULA = (
    "Nominal slice thickness Δz_slice = BW_rf / ((γ/2π)|Gz|). "
    "Slice spacing is the distance between slice centers. "
    "Slice gap = spacing − Δz_slice, the interval between nominal edges. "
    "Fourier pixel Δz = FOV_z / Nz, with FOV_z = 1/|Δkz|. "
    "In this prescription both lengths are 10.0 mm. They are not the same quantity."
)

PARAMETERS_NOTE = (
    "Centers, sizes, PD, slice centers, the 5.0 mm extent, and the outside "
    "disk's z are prescribed teaching values. The in-plane lattice is 2.5 mm, "
    "the same lattice as the phase-encoding phantom. Along z the disk, the "
    "ellipse, and the bar are three planes at the center and at ±2.5 mm. "
    "The outside disk is one plane."
)

LIMITS = (
    "Δz = FOV_z / Nz and the nominal slice thickness are both 10.0 mm here. "
    "That equality is the prescription, not an identity. The Fourier pixel "
    "is the sample spacing of one 3D FFT. The slice thickness is the nominal "
    "width of the sinc profile, BW_rf / ((γ/2π)|Gz|). A slice gap is the "
    "unprescribed interval between those nominal widths. It is not an empty "
    "partition: the partition at z = +10 mm sits inside the gap and holds "
    "the bar. Aliasing along z wraps a spin by an integer multiple of FOV_z. "
    "Signal on a neighboring partition from a slab whose planes are not "
    "exactly on a bin is the Fourier kernel of those planes, not a wrap. "
    "A small multislice signal from the outside disk is the tail of the "
    "slice profile, not a replica. The 3D excitation is a non-selective 90° "
    "hard pulse, the same pulse as the previous article. No slab-selective "
    "pulse is played. The 15 s wait returns each excitation to equilibrium, "
    "so T1 saturation from a neighbor slice is not included. The planes are "
    "the object. They are not a filled continuum. This is not a scanner "
    "measurement."
)


@dataclass(frozen=True)
class Spin:
    name: str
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


def fourier_pixel_m(n_partition: int = N_PARTITION, fov_z_m: float = FOV_Z_M) -> float:
    return float(fov_z_m) / int(n_partition)


def slice_gap_m(
    spacing_m: float = SLICE_SPACING_M,
    thickness_m: float = SLICE_THICKNESS_M,
) -> float:
    gap = float(spacing_m) - float(thickness_m)
    if gap <= 0.0:
        raise ValueError("slice gap must be positive in this prescription")
    return gap


def nominal_interval(center_m: float, thickness_m: float = SLICE_THICKNESS_M) -> tuple[float, float]:
    half = 0.5 * float(thickness_m)
    return float(center_m) - half, float(center_m) + half


def gap_intervals(
    centers_m: Sequence[float] = SLICE_CENTERS_M,
    thickness_m: float = SLICE_THICKNESS_M,
) -> tuple[tuple[float, float], ...]:
    intervals = []
    ordered = [float(value) for value in centers_m]
    for left, right in zip(ordered, ordered[1:]):
        _, left_edge = nominal_interval(left, thickness_m)
        right_edge, _ = nominal_interval(right, thickness_m)
        if right_edge <= left_edge:
            raise ValueError("nominal slices overlap, so there is no gap")
        intervals.append((left_edge, right_edge))
    return tuple(intervals)


def partition_axis(n_partition: int = N_PARTITION, fov_z_m: float = FOV_Z_M) -> np.ndarray:
    """Reconstructed z coordinates, negative to positive, in metres."""
    return np.fft.fftshift(np.fft.fftfreq(int(n_partition), d=1.0)) * float(fov_z_m)


def wrap_z(z_m: float, fov_z_m: float = FOV_Z_M, n_partition: int = N_PARTITION) -> tuple[float, int]:
    """Fold z into the partition grid by whole multiples of FOV_z.

    The represented centers run from −FOV_z/2 in steps of Δz. A coordinate
    one field of view outside that set lands on the center shifted by FOV_z.
    """
    centers = partition_axis(n_partition, fov_z_m)
    z0 = float(centers[0])
    fov = float(fov_z_m)
    turns = np.floor((float(z_m) - z0) / fov)
    wrapped = float(z_m) - fov * float(turns)
    index = int(np.argmin(np.abs(centers - wrapped)))
    if abs(float(centers[index]) - wrapped) > 1e-9:
        raise RuntimeError(
            f"wrapped z {wrapped} m is not a partition center of this grid"
        )
    return wrapped, index


def slab_table() -> tuple[dict, ...]:
    """Prescribed shapes. Roles are part of the prescription, not a result."""
    rows = (
        {"region": DISK, "z_m": -0.020, "offsets": PLANE_OFFSETS_M, "role": "nominal_slice"},
        {"region": ELLIPSE, "z_m": 0.0, "offsets": PLANE_OFFSETS_M, "role": "nominal_slice"},
        {"region": BAR, "z_m": 0.010, "offsets": PLANE_OFFSETS_M, "role": "slice_gap"},
        {"region": OUTSIDE_DISK, "z_m": -0.050, "offsets": (0.0,), "role": "outside_fov_z"},
    )
    table = []
    for row in rows:
        region = row["region"]
        offsets = tuple(float(value) for value in row["offsets"])
        planes = tuple(float(row["z_m"]) + offset for offset in offsets)
        table.append(
            {
                "name": region.name,
                "region": region,
                "kind": region.kind,
                "x_m": float(region.x_m),
                "y_m": float(region.y_m),
                "pd": float(region.pd),
                "z_m": float(row["z_m"]),
                "offsets_m": offsets,
                "planes_m": planes,
                "extent_m": float(planes[-1] - planes[0]),
                "role": row["role"],
                "n_inplane": len(region_isochromats(region)),
            }
        )
    return tuple(table)


def _in_interval(z_m: float, interval: tuple[float, float], *, closed: bool) -> bool:
    left, right = interval
    if closed:
        return left - 1e-12 <= float(z_m) <= right + 1e-12
    return left + 1e-12 < float(z_m) < right - 1e-12


def assert_prescription() -> dict:
    """Raise if the teaching geometry is not the one this article states."""
    gap = slice_gap_m()
    pixel = fourier_pixel_m()
    if abs(pixel - SLICE_THICKNESS_M) > 1e-12:
        raise RuntimeError("this prescription sets the Fourier pixel equal to the nominal thickness")
    if abs(gap - SLICE_SPACING_M + SLICE_THICKNESS_M) > 1e-15:
        raise RuntimeError("slice gap is spacing minus nominal thickness")
    centers = partition_axis()
    gaps = gap_intervals()
    nominals = tuple(nominal_interval(center) for center in SLICE_CENTERS_M)
    if abs(gap - (gaps[0][1] - gaps[0][0])) > 1e-12:
        raise RuntimeError("gap interval width left the formula")
    table = slab_table()
    by_name = {row["name"]: row for row in table}
    if abs(by_name["bar"]["z_m"] - 0.010) > 1e-15:
        raise RuntimeError("the bar is prescribed at the partition inside the gap")
    if not _in_interval(0.010, gaps[1], closed=False):
        raise RuntimeError("the +10 mm partition is not inside a slice gap")
    for name, center in (("disk", -0.020), ("ellipse", 0.0)):
        if not any(abs(center - float(value)) < 1e-15 for value in SLICE_CENTERS_M):
            raise RuntimeError(f"{name} is not on a slice center")
        if not any(abs(center - float(value)) < 1e-15 for value in centers):
            raise RuntimeError(f"{name} is not on a partition center")
        for plane in by_name[name]["planes_m"]:
            if not any(_in_interval(plane, interval, closed=True) for interval in nominals):
                raise RuntimeError(f"{name} plane {plane} left its nominal slice")
            if any(_in_interval(plane, interval, closed=False) for interval in gaps):
                raise RuntimeError(f"{name} plane {plane} falls in a gap")
    for plane in by_name["bar"]["planes_m"]:
        if any(_in_interval(plane, interval, closed=True) for interval in nominals):
            raise RuntimeError(f"bar plane {plane} is inside a nominal slice")
        if not any(_in_interval(plane, interval, closed=False) for interval in gaps):
            raise RuntimeError(f"bar plane {plane} is not inside a gap")
    outside_z = float(by_name["outside_disk"]["z_m"])
    if abs(outside_z) <= 0.5 * FOV_Z_M:
        raise RuntimeError("the outside disk is inside FOV_z/2")
    wrapped, wrap_index = wrap_z(outside_z)
    if abs(wrapped - outside_z) < 1e-12:
        raise RuntimeError("the outside disk does not move under a FOV_z shift")
    occupied = {row["z_m"] for row in table if row["role"] != "outside_fov_z"}
    if any(abs(wrapped - value) < 1e-12 for value in occupied):
        raise RuntimeError("the wrap lands on a prescribed slab")
    kz = phase_encode_ordinates(N_PARTITION, FOV_Z_M)
    factor = np.exp(-1j * 2.0 * np.pi * kz * FOV_Z_M)
    if float(np.max(np.abs(factor + 1.0))) > 1e-12:
        raise RuntimeError("a one-FOV shift is not a global minus on this kz grid")
    return {
        "slice_thickness_m": SLICE_THICKNESS_M,
        "slice_spacing_m": SLICE_SPACING_M,
        "slice_gap_m": gap,
        "slice_centers_m": list(SLICE_CENTERS_M),
        "nominal_intervals_m": [list(interval) for interval in nominals],
        "gap_intervals_m": [list(interval) for interval in gaps],
        "fov_z_m": FOV_Z_M,
        "n_partition": N_PARTITION,
        "fourier_pixel_m": pixel,
        "partition_z_m": [float(value) for value in centers],
        "lengths_equal_m": True,
        "lengths_are_different_quantities": True,
        "outside_z_m": outside_z,
        "wrapped_z_m": wrapped,
        "wrapped_partition_index": wrap_index,
        "fov_shift_phase": -1.0,
    }


def phantom_spins() -> tuple[Spin, ...]:
    spins: list[Spin] = []
    for row in slab_table():
        region = row["region"]
        for iso in region_isochromats(region):
            for z_m in row["planes_m"]:
                spins.append(
                    Spin(
                        region.name,
                        float(iso.x_m),
                        float(iso.y_m),
                        float(z_m),
                        float(iso.pd),
                        float(iso.t2_s),
                        float(iso.t1_s),
                    )
                )
    if not spins:
        raise RuntimeError("the phantom has no isochromats")
    return tuple(spins)


def profile_axis() -> np.ndarray:
    n_step = int(round(2.0 * Z_PROFILE_MAX_M / Z_PROFILE_STEP_M))
    if abs(n_step * Z_PROFILE_STEP_M - 2.0 * Z_PROFILE_MAX_M) > 1e-12:
        raise RuntimeError("profile step does not land on the endpoints")
    axis = np.linspace(-Z_PROFILE_MAX_M, Z_PROFILE_MAX_M, n_step + 1, dtype=np.float64)
    if abs(float(axis[np.argmin(np.abs(axis))])) > 1e-12:
        raise RuntimeError("profile grid missed z = 0")
    return axis


def _write_seq(seq, prefix: str) -> Path:
    handle, name = tempfile.mkstemp(prefix=prefix, suffix=".seq")
    os.close(handle)
    path = Path(name)
    seq.write(str(path))
    return path


def _import_mrseq(path: Path, *, samples_slicesel: int, samples_offres: int, samples_onres: int = 1):
    return mr0.Sequence.import_file(
        str(path),
        exact_trajectories=True,
        backend="pulseq_rs",
        samples_offres=int(samples_offres),
        samples_slicesel=int(samples_slicesel),
        samples_onres=int(samples_onres),
    )


def _simulate_sum(mrseq, spins: Sequence[Spin], *, seed: int) -> np.ndarray:
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    phantom = mr0.CustomVoxelPhantom(
        pos=[[float(spin.x_m), float(spin.y_m), float(spin.z_m)] for spin in spins],
        PD=[float(spin.pd) for spin in spins],
        T1=[float(spin.t1_s) for spin in spins],
        T2=[float(spin.t2_s) for spin in spins],
        T2dash=T2DASH_S,
        D=DIFFUSION,
        B0=[0.0 for _ in spins],
        B1=B1,
    )
    data = phantom.build()
    data.voxel_pos = data.voxel_pos.float()
    data.nyquist = torch.tensor([NYQUIST_PER_M, NYQUIST_PER_M, NYQUIST_PER_M])
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="To copy construct from a tensor", category=UserWarning)
        signal = mr0.isochromat_sim(
            mrseq,
            data,
            spin_count=SPIN_COUNT,
            perfect_spoiling=False,
            print_progress=False,
        )
    return np.squeeze(np.asarray(signal.detach().cpu().numpy()))


def _acquire_profile(mrseq, z_m: np.ndarray, *, seed: int) -> np.ndarray:
    z_m = np.asarray(z_m, dtype=np.float64).reshape(-1)
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    phantom = mr0.CustomVoxelPhantom(
        pos=[[0.0, 0.0, float(z)] for z in z_m],
        PD=PD_PROFILE,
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
        warnings.filterwarnings("ignore", message="To copy construct from a tensor", category=UserWarning)
        signal = mr0.isochromat_sim(
            mrseq,
            data,
            spin_count=SPIN_COUNT,
            perfect_spoiling=False,
            print_progress=False,
        )
    samples = np.asarray(signal.detach().cpu().numpy())
    if samples.ndim != 2 or samples.shape[1] != z_m.size:
        raise RuntimeError(f"unexpected profile shape {samples.shape}")
    return np.ascontiguousarray(samples[0]).astype(np.complex128, copy=False)


def _adc_moments(mrseq, n_lines: int, n_read: int) -> np.ndarray:
    rows = []
    for rep in mrseq:
        adc = rep.adc_usage.detach().cpu().numpy() > 0
        if not np.any(adc):
            continue
        gradm = np.cumsum(rep.gradm.detach().cpu().double().numpy(), axis=0)
        samples = np.ascontiguousarray(gradm[adc], dtype=np.float64)
        if samples.shape[0] != int(n_read):
            raise RuntimeError(f"expected {n_read} ADC samples, got {samples.shape[0]}")
        rows.append(samples)
    if len(rows) != int(n_lines):
        raise RuntimeError(f"expected {n_lines} ADC lines, got {len(rows)}")
    return np.stack(rows)


def run_profiles(*, seed: int = DEMO_SEED) -> dict:
    """One simulated |Mxy|(z) for every prescribed slice center."""
    z_m = profile_axis()
    profiles = []
    n_rf = None
    for offset in SLICE_CENTERS_M:
        seq, meta = slice_select_excitation(
            flip_deg=FLIP_DEG,
            duration_s=SINC_DURATION_S,
            time_bw_product=TIME_BW_PRODUCT,
            slice_thickness_m=SLICE_THICKNESS_M,
            slice_offset_m=float(offset),
            n_adc=N_ADC,
            dwell_s=DWELL_S,
            b0_tesla=B0_TESLA,
            gamma_hz_per_t=GAMMA_BAR_1H_HZ_PER_T,
        )
        n_rf = int(meta["n_rf"])
        path = _write_seq(seq, "third_direction_profile_")
        try:
            mrseq = _import_mrseq(path, samples_slicesel=n_rf, samples_offres=n_rf)
        finally:
            path.unlink(missing_ok=True)
        samples = _acquire_profile(mrseq, z_m, seed=seed)
        profiles.append({"offset_m": float(offset), "meta": meta, "samples": samples})
    centered = profiles[1]
    if abs(centered["offset_m"]) > 1e-15:
        raise RuntimeError("the middle slice is not at z = 0")
    summary = summarize_profile(
        z_m,
        centered["samples"],
        predicted_thickness_m=float(centered["meta"]["predicted_thickness_m"]),
        time_rf_center_to_adc_s=float(centered["meta"]["time_rf_center_to_adc_s"]),
        t2_s=T2_S,
        subpulse_moment_per_m=float(centered["meta"]["g_plateau_Hz_per_m"]) * float(centered["meta"]["rf_raster_s"]),
    )
    shift_error = 0.0
    for row in profiles:
        shifted = np.interp(
            z_m,
            z_m + float(row["offset_m"]),
            np.abs(centered["samples"]),
            left=np.nan,
            right=np.nan,
        )
        mask = np.isfinite(shifted)
        shift_error = max(shift_error, float(np.max(np.abs(np.abs(row["samples"][mask]) - shifted[mask]))))
    return {
        "z_m": z_m,
        "profiles": profiles,
        "summary": summary,
        "n_rf": int(n_rf),
        "shift_max_abs": shift_error,
        "adc_first_s": float(centered["meta"]["adc_first_s"]),
    }


def _profile_value(z_grid: np.ndarray, samples: np.ndarray, z_m: float) -> complex:
    step = float(z_grid[1] - z_grid[0])
    index = int(np.rint((float(z_m) - float(z_grid[0])) / step))
    if index < 0 or index >= z_grid.size or abs(float(z_grid[index]) - float(z_m)) > 1e-9:
        real = float(np.interp(z_m, z_grid, np.real(samples)))
        imag = float(np.interp(z_m, z_grid, np.imag(samples)))
        return real + 1j * imag
    return complex(samples[index])


def _model_multislice(spins, profiles, z_grid, time_s, kx, ky) -> np.ndarray:
    """Profile weight at each spin, then the played kx and ky.

    The complex profile is the transverse magnetization at the profile ADC.
    ``time_s`` is the extra time from that sample to each imaging sample.
    kx and ky are the moments at the imaging ADC. Both are zero at the
    profile ADC, and Gz is off after the rephaser, so they are the added phase.
    """
    model = np.zeros(kx.shape, dtype=np.complex128)
    decay = np.exp(-np.asarray(time_s, dtype=np.float64) / T2_S)
    for spin in spins:
        for index, row in enumerate(profiles):
            weight = _profile_value(z_grid, row["samples"], spin.z_m)
            phase = kx[index] * float(spin.x_m) + ky[index] * float(spin.y_m)
            model[index] = model[index] + float(spin.pd) * weight * decay * np.exp(-1j * 2.0 * np.pi * phase)
    return model


def _model_volume(spins, time_s, kx, ky, kz, flip_rad: float) -> np.ndarray:
    model = np.zeros(np.shape(kx), dtype=np.complex128)
    envelope = np.sin(float(flip_rad)) * np.exp(-np.asarray(time_s, dtype=np.float64) / T2_S)
    for spin in spins:
        phase = (
            np.asarray(kx) * float(spin.x_m)
            + np.asarray(ky) * float(spin.y_m)
            + np.asarray(kz) * float(spin.z_m)
        )
        model = model + float(spin.pd) * envelope.reshape(time_s.shape) * np.exp(-1j * 2.0 * np.pi * phase)
    return model


def _rel_error(samples: np.ndarray, model: np.ndarray) -> float:
    peak = float(np.max(np.abs(samples)))
    if peak <= 0.0:
        raise RuntimeError("simulated signal is zero")
    return float(np.max(np.abs(samples - model)) / peak)


def _window(x_m: np.ndarray, y_m: np.ndarray, region: WaterRegion) -> np.ndarray:
    hx, hy = half_extents_m(region)
    return (np.abs(np.asarray(x_m)[None, :] - float(region.x_m)) <= hx + COM_MARGIN_M) & (
        np.abs(np.asarray(y_m)[:, None] - float(region.y_m)) <= hy + COM_MARGIN_M
    )


def _reconstruct_2d(signal: np.ndarray, *, dwell_s: float, g_abs_t_per_m: float, fov_y_m: float):
    image = np.fft.fftshift(np.fft.fft2(np.asarray(signal, dtype=np.complex128), axes=(-2, -1)), axes=(-2, -1))
    n_read = signal.shape[-1]
    n_phase = signal.shape[-2]
    freq = np.fft.fftshift(np.fft.fftfreq(n_read, d=float(dwell_s)))
    x_m = freq / (GAMMA_BAR_1H_HZ_PER_T * float(g_abs_t_per_m))
    y_m = np.fft.fftshift(np.fft.fftfreq(n_phase, d=1.0)) * float(fov_y_m)
    return x_m, y_m, image


def run_multislice(profiles: dict, spins: Sequence[Spin], *, seed: int = DEMO_SEED) -> dict:
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    seq, meta = slice_selective_cartesian(
        slice_offsets_m=SLICE_CENTERS_M,
        n_read=N_READ,
        n_phase=N_PHASE,
        dwell_s=DWELL_S,
        fov_x_m=FOV_X_M,
        fov_y_m=FOV_Y_M,
        slice_thickness_m=SLICE_THICKNESS_M,
        rf_duration_s=SINC_DURATION_S,
        time_bw_product=TIME_BW_PRODUCT,
        readout_sign=READOUT_SIGN,
        recovery_s=RECOVERY_S,
        flip_deg=90.0,
        b0_tesla=B0_TESLA,
        gamma_hz_per_t=GAMMA_BAR_1H_HZ_PER_T,
    )
    path = _write_seq(seq, "third_direction_slice_")
    try:
        mrseq = _import_mrseq(path, samples_slicesel=int(meta["n_rf"]), samples_offres=int(meta["n_rf"]))
    finally:
        path.unlink(missing_ok=True)
    n_lines = int(meta["n_excitations"])
    moments = _adc_moments(mrseq, n_lines, N_READ)
    samples = _simulate_sum(mrseq, spins, seed=seed).reshape(len(SLICE_CENTERS_M), N_PHASE, N_READ)
    kx = moments[:, :, 0].reshape(samples.shape)
    ky = moments[:, :, 1].reshape(samples.shape)
    time_s = np.asarray(meta["adc_sample_s"], dtype=np.float64) - float(profiles["adc_first_s"])
    if float(np.min(time_s)) <= 0.0:
        raise RuntimeError("imaging ADC is not after the profile sample")
    model = _model_multislice(spins, profiles["profiles"], profiles["z_m"], time_s, kx, ky)
    x_m, y_m, image = _reconstruct_2d(
        samples,
        dwell_s=DWELL_S,
        g_abs_t_per_m=float(meta["g_abs_T_per_m"]),
        fov_y_m=FOV_Y_M,
    )
    return {
        "sequence": seq,
        "meta": meta,
        "signal": samples,
        "image": image,
        "magnitude": np.abs(image),
        "x_m": x_m,
        "y_m": y_m,
        "max_rel_error": _rel_error(samples, model),
        "profile_to_adc_s": [float(value) for value in time_s],
    }


def _volume_line_times(mrseq, n_lines: int, n_read: int):
    times = []
    flips = []
    for rep in mrseq:
        adc = rep.adc_usage.detach().cpu().numpy() > 0
        if not np.any(adc):
            continue
        time_s = np.cumsum(rep.event_time.detach().cpu().double().numpy())[adc]
        if time_s.size != int(n_read):
            raise RuntimeError(f"expected {n_read} volume samples, got {time_s.size}")
        times.append(np.ascontiguousarray(time_s, dtype=np.float64))
        flips.append(float(rep.pulse.angle.detach().cpu()))
    if len(times) != int(n_lines):
        raise RuntimeError(f"expected {n_lines} volume lines, got {len(times)}")
    if float(np.max(np.abs(np.asarray(flips) - flips[0]))) > 1e-5:
        raise RuntimeError("volume excitations do not share one flip")
    return times[0], float(flips[0])


def run_volume(spins: Sequence[Spin], *, seed: int = DEMO_SEED) -> dict:
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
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
        rf_duration=HARD_RF_S,
        b0_tesla=B0_TESLA,
        gamma_hz_per_t=GAMMA_BAR_1H_HZ_PER_T,
    )
    if meta["slice_select"]:
        raise RuntimeError("the volume excitation must stay non-selective")
    path = _write_seq(seq, "third_direction_volume_")
    try:
        mrseq = _import_mrseq(path, samples_slicesel=1, samples_offres=1, samples_onres=1)
    finally:
        path.unlink(missing_ok=True)
    n_lines = int(meta["n_excitations"])
    moments = _adc_moments(mrseq, n_lines, N_READ)
    time_s, flip_rad = _volume_line_times(mrseq, n_lines, N_READ)
    samples = _simulate_sum(mrseq, spins, seed=seed).reshape(N_PARTITION, N_PHASE, N_READ)
    kx = moments[:, :, 0].reshape(samples.shape)
    ky = moments[:, :, 1].reshape(samples.shape)
    kz = moments[:, :, 2].reshape(samples.shape)
    time_grid = np.broadcast_to(time_s.reshape(1, 1, N_READ), samples.shape)
    model = _model_volume(spins, time_grid, kx, ky, kz, flip_rad)
    image = np.fft.fftshift(np.fft.fftn(samples))
    freq = np.fft.fftshift(np.fft.fftfreq(N_READ, d=DWELL_S))
    x_m = freq / (GAMMA_BAR_1H_HZ_PER_T * float(meta["g_abs_T_per_m"]))
    y_m = np.fft.fftshift(np.fft.fftfreq(N_PHASE, d=1.0)) * FOV_Y_M
    z_m = partition_axis()
    return {
        "sequence": seq,
        "meta": meta,
        "signal": samples,
        "image": image,
        "magnitude": np.abs(image),
        "x_m": x_m,
        "y_m": y_m,
        "z_m": z_m,
        "max_rel_error": _rel_error(samples, model),
        "flip_rad": flip_rad,
    }


def _mean_abs(z_grid: np.ndarray, samples: np.ndarray, planes: Sequence[float]) -> float:
    values = [abs(_profile_value(z_grid, samples, plane)) for plane in planes]
    return float(np.mean(values))


def _window_metrics(magnitude: np.ndarray, x_m: np.ndarray, y_m: np.ndarray, region: WaterRegion) -> dict:
    mask = _window(x_m, y_m, region)
    count = int(np.count_nonzero(mask))
    if count < 1:
        raise RuntimeError(f"empty window for {region.name}")
    total = float(np.sum(magnitude[mask]))
    hx, hy = half_extents_m(region)
    if total > 0.0:
        x_hat, y_hat, _sum = magnitude_com(
            x_m, y_m, magnitude, region.x_m, region.y_m, hx + COM_MARGIN_M, hy + COM_MARGIN_M
        )
    else:
        x_hat, y_hat = float("nan"), float("nan")
    return {
        "window_sum": total,
        "window_mean": total / count,
        "n_pixels": count,
        "x_reconstructed_m": float(x_hat),
        "y_reconstructed_m": float(y_hat),
    }


def _shape_records(bundle_magnitude, x_m, y_m, z_values, scale: float) -> list[dict]:
    rows = []
    magnitude = np.asarray(bundle_magnitude) / float(scale)
    for row in slab_table():
        sums = []
        details = []
        for index in range(magnitude.shape[0]):
            metrics = _window_metrics(magnitude[index], x_m, y_m, row["region"])
            sums.append(metrics["window_sum"])
            details.append(metrics)
        sums_arr = np.asarray(sums, dtype=np.float64)
        total = float(sums_arr.sum())
        peak = int(np.argmax(sums_arr))
        peak_metrics = details[peak]
        rows.append(
            {
                "name": row["name"],
                "role": row["role"],
                "z_m": row["z_m"],
                "planes_m": list(row["planes_m"]),
                "extent_m": row["extent_m"],
                "pd": row["pd"],
                "n_isochromats": row["n_inplane"] * len(row["planes_m"]),
                "n_inplane": row["n_inplane"],
                "window_sum": [float(value) for value in sums_arr],
                "window_sum_total": total,
                "peak_index": peak,
                "peak_z_m": float(z_values[peak]),
                "peak_fraction": float(sums_arr[peak] / total) if total > 0.0 else 0.0,
                "x_reconstructed_m": peak_metrics["x_reconstructed_m"],
                "y_reconstructed_m": peak_metrics["y_reconstructed_m"],
                "efficiency": float(sums_arr[peak] / (row["pd"] * row["n_inplane"] * len(row["planes_m"]))),
            }
        )
    return rows


def profile_leakage(profiles: dict) -> dict:
    z_grid = profiles["z_m"]
    center = next(row for row in profiles["profiles"] if abs(row["offset_m"]) < 1e-15)
    magnitude = np.abs(center["samples"])
    half = 0.5 * SLICE_THICKNESS_M
    step = float(z_grid[1] - z_grid[0])
    nominal = (z_grid >= -half) & (z_grid <= half)
    gaps = gap_intervals()
    # Gaps of the centered slice are the two neighboring open intervals.
    gap_mask = np.zeros(z_grid.shape, dtype=bool)
    for left, right in gaps:
        # Shift the stack so the middle slice is the reference. The gaps are
        # already absolute, and the middle slice is at 0, so they apply as is.
        gap_mask |= (z_grid > left) & (z_grid < right)
    integral = float(np.trapezoid(magnitude, dx=step))
    nominal_integral = float(np.trapezoid(magnitude[nominal], dx=step))
    gap_integral = 0.0
    for left, right in gaps:
        piece = (z_grid > left) & (z_grid < right)
        gap_integral += float(np.trapezoid(magnitude[piece], dx=step))
    by_shape = []
    for row in slab_table():
        per_slice = []
        for profile in profiles["profiles"]:
            mean_abs = _mean_abs(z_grid, profile["samples"], row["planes_m"])
            center_abs = float(np.max(np.abs(profile["samples"])))
            per_slice.append(
                {
                    "slice_z_m": float(profile["offset_m"]),
                    "mean_abs": mean_abs,
                    "mean_over_center": mean_abs / center_abs,
                }
            )
        by_shape.append({"name": row["name"], "role": row["role"], "slices": per_slice})
    return {
        "center_magnitude": float(np.max(magnitude)),
        "nominal_integral_fraction": nominal_integral / integral,
        "adjacent_gap_integral_fraction": gap_integral / integral,
        "nominal_mean": float(np.mean(magnitude[nominal])),
        "gap_mean": float(np.mean(magnitude[gap_mask])),
        "shapes": by_shape,
        "fwhm_m": float(profiles["summary"]["fwhm_m"]),
        "sidelobe_peak_z_m": float(profiles["summary"]["sidelobe_peak_z_m"]),
        "sidelobe_peak_relative": float(profiles["summary"]["sidelobe_peak_relative"]),
        "shift_max_abs": float(profiles["shift_max_abs"]),
    }


def assemble_metrics(profiles: dict, multislice: dict, volume: dict) -> dict:
    leakage = profile_leakage(profiles)
    slice_rows = _shape_records(
        multislice["magnitude"],
        multislice["x_m"],
        multislice["y_m"],
        SLICE_CENTERS_M,
        scale=1.0,
    )
    partition_rows = _shape_records(
        volume["magnitude"],
        volume["x_m"],
        volume["y_m"],
        volume["z_m"],
        scale=float(N_PARTITION),
    )
    return {"profile": leakage, "multislice": slice_rows, "volume": partition_rows}


def _mm(z_m: float) -> str:
    text = f"{float(z_m) * 1e3:+.1f}".replace("-", "−")
    if text.endswith(".0"):
        text = text[:-2]
    return text


def _polish(ax) -> None:
    for spine in ax.spines.values():
        spine.set_linewidth(0.6)
        spine.set_color("#3a3a3a")
    ax.tick_params(width=0.5, length=3.0, color="#3a3a3a", labelsize=8)


def _trap(t0: float, amplitude: float, rise: float, flat: float, fall: float):
    times = [float(t0), float(t0) + float(rise)]
    values = [0.0, float(amplitude)]
    if flat > 0.0:
        times.append(float(t0) + float(rise) + float(flat))
        values.append(float(amplitude))
    times.append(float(t0) + float(rise) + float(flat) + float(fall))
    values.append(0.0)
    return np.asarray(times), np.asarray(values)


def _integrate(time_s: np.ndarray, gradient_hz_per_m: np.ndarray) -> np.ndarray:
    moment = 0.5 * (gradient_hz_per_m[:-1] + gradient_hz_per_m[1:]) * np.diff(time_s)
    return np.concatenate([[0.0], np.cumsum(moment)])


def _bin_edges(centers: np.ndarray) -> tuple[float, float]:
    centers = np.asarray(centers, dtype=np.float64)
    step = float(centers[1] - centers[0])
    first = float(centers[0] - 0.5 * step)
    last = float(centers[-1] + 0.5 * step)
    return min(first, last), max(first, last)


def _show_bins(ax, values, extent, *, vmin, vmax):
    values = np.asarray(values, dtype=np.float64)
    ny, nx = values.shape
    x0, x1, y0, y1 = extent
    xe = np.linspace(x0, x1, nx + 1)
    ye = np.linspace(y0, y1, ny + 1)
    return ax.pcolormesh(
        xe,
        ye,
        np.ma.masked_invalid(values),
        cmap="magma",
        vmin=float(vmin),
        vmax=float(vmax),
        shading="flat",
        linewidth=0.0,
        antialiased=False,
        rasterized=True,
        zorder=1,
    )


def _image_panel(ax, magnitude, x_m, y_m, *, vmin, vmax):
    x_cm = np.asarray(x_m) * 100.0
    y_cm = np.asarray(y_m) * 100.0
    extent = [*_bin_edges(x_cm), *_bin_edges(y_cm)]
    artist = _show_bins(ax, magnitude, extent, vmin=vmin, vmax=vmax)
    ax.set_aspect("equal", adjustable="box")
    return artist


def _outline(ax, row: dict, color: str, *, lw: float = 0.9) -> None:
    x_cm = float(row["x_m"]) * 100.0
    y_cm = float(row["y_m"]) * 100.0
    region = row["region"]
    kwargs = dict(fill=False, ec=color, lw=lw, zorder=5)
    if region.kind == "disk":
        patch = Circle((x_cm, y_cm), float(region.radius_m) * 100.0, **kwargs)
    elif region.kind == "ellipse":
        patch = Ellipse(
            (x_cm, y_cm),
            float(region.semi_x_m) * 200.0,
            float(region.semi_y_m) * 200.0,
            **kwargs,
        )
    else:
        patch = Rectangle(
            (x_cm - 50.0 * float(region.width_m), y_cm - 50.0 * float(region.height_m)),
            float(region.width_m) * 100.0,
            float(region.height_m) * 100.0,
            **kwargs,
        )
    ax.add_patch(patch)


def _style_image(ax, title: str, color: str) -> None:
    ax.set_xlim(-8.6, 8.6)
    ax.set_ylim(-8.6, 8.6)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=8.5, color=color)
    for spine in ax.spines.values():
        spine.set_color(color)
        spine.set_linewidth(1.15)
    ax.set_facecolor(PALE)


def _shade_nominal(ax, *, z_scale: float) -> None:
    for center in SLICE_CENTERS_M:
        left, right = nominal_interval(center)
        ax.axvspan(left * z_scale, right * z_scale, color=SLICE_TINT, zorder=0)
    for left, right in gap_intervals():
        ax.axvspan(left * z_scale, right * z_scale, color=GAP_TINT, zorder=0)


def render_f1_sequence(path: Path, multislice: dict, volume: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    gamma = GAMMA_BAR_1H_HZ_PER_T
    ms = multislice["meta"]
    vol = volume["meta"]
    plt.close("all")
    fig = plt.figure(figsize=(12.6, 9.15), dpi=160, layout="constrained")
    grid = fig.add_gridspec(2, 1, height_ratios=[1.55, 0.72])
    columns = grid[0].subgridspec(1, 2, wspace=0.08)
    left = columns[0].subgridspec(5, 1, height_ratios=[0.85, 0.95, 0.7, 0.7, 0.95])
    right = columns[1].subgridspec(5, 1, height_ratios=[0.55, 0.7, 0.7, 0.7, 0.95])
    axes_l = [fig.add_subplot(left[index, 0]) for index in range(5)]
    axes_r = [fig.add_subplot(right[index, 0]) for index in range(5)]
    for panel in axes_l[1:]:
        panel.sharex(axes_l[0])
    for panel in axes_r[1:]:
        panel.sharex(axes_r[0])

    durs = [float(value) for value in ms["block_durations_s"]]
    edges = np.cumsum([0.0, *durs[:5]])
    t_end = float(edges[-1])
    adc0 = float(ms["adc_first_s"]) * 1e3
    adc1 = (float(ms["adc_sample_s"][-1])) * 1e3

    ax = axes_l[0]
    block = multislice["sequence"].get_block(list(multislice["sequence"].block_events)[0])
    rf = block.rf
    t_rf = (np.asarray(rf.t, dtype=np.float64) + float(rf.delay)) * 1e3
    envelope = np.real(np.asarray(rf.signal))
    ax.axhline(0.0, color="#d0d0d0", lw=0.6, zorder=0)
    ax.plot(t_rf, envelope, color=BLUE, lw=1.15, zorder=3)
    ax.set_ylabel(r"$B_1$ (Hz)")
    ax.set_ylim(-160.0, 560.0)
    ax.text(
        0.99,
        0.92,
        "same sinc at each slice\n"
        r"freq. offset $= G_z z_s$",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8,
        color=BLUE,
    )
    _polish(ax)

    ax = axes_l[1]
    ax.axhline(0.0, color="#d0d0d0", lw=0.6, zorder=0)
    ax.axvspan(adc0, adc1, color=GREEN, alpha=0.12, zorder=0)
    gz_t, gz_v = _trap(
        float(ms["gz_delay_s"]),
        float(ms["g_slice_Hz_per_m"]),
        float(ms["gz_rise_s"]),
        float(ms["gz_flat_s"]),
        float(ms["gz_fall_s"]),
    )
    # Trapezoid area is amplitude * (rise/2 + flat + fall/2).
    gzr_amp = float(ms["gzr_area_per_m"]) / (0.5 * (float(ms["gzr_rise_s"]) + 2.0 * float(ms["gzr_flat_s"]) + float(ms["gzr_fall_s"])))
    gzr_t, gzr_v = _trap(float(edges[1]), gzr_amp, float(ms["gzr_rise_s"]), float(ms["gzr_flat_s"]), float(ms["gzr_fall_s"]))
    ax.plot(gz_t * 1e3, gz_v / gamma * 1e3, color=TEAL, lw=1.35, zorder=3)
    ax.plot(gzr_t * 1e3, gzr_v / gamma * 1e3, color=TEAL, lw=1.35, zorder=3)
    ax.set_ylabel("slice $G_z$\n(mT/m)")
    mid = float(np.mean(gzr_t)) * 1e3
    ax.text(mid, float(np.min(gzr_v)) / gamma * 1e3 * 0.42, "rephaser\n−½ area", color=TEAL, fontsize=7.5, ha="center", va="center")
    ax.text(0.99, 0.08, "no kz blip", transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color=TEAL)
    _polish(ax)

    ax = axes_l[2]
    ax.axhline(0.0, color="#d0d0d0", lw=0.6, zorder=0)
    ax.axvspan(adc0, adc1, color=GREEN, alpha=0.12, zorder=0)
    shown = (0, N_PHASE // 2 - 1, N_PHASE - 1)
    styles = ("-", (0, (3.2, 1.3)), (0, (0.8, 1.2)))
    for index, step in enumerate(ms["gy_steps"]):
        times, values = _trap(
            float(edges[2]),
            float(step["amplitude_Hz_per_m"]),
            float(step["rise_s"]),
            float(step["flat_s"]),
            float(step["fall_s"]),
        )
        if index in shown:
            continue
        ax.plot(times * 1e3, values / gamma * 1e3, color=PURPLE, lw=0.4, alpha=0.12, zorder=1)
    for index, style in zip(shown, styles):
        step = ms["gy_steps"][index]
        times, values = _trap(
            float(edges[2]),
            float(step["amplitude_Hz_per_m"]),
            float(step["rise_s"]),
            float(step["flat_s"]),
            float(step["fall_s"]),
        )
        ax.plot(times * 1e3, values / gamma * 1e3, color=PURPLE, lw=1.35, ls=style, zorder=3)
    ax.set_ylabel("$G_y$\n(mT/m)")
    _polish(ax)

    ax = axes_l[3]
    ax.axhline(0.0, color="#d0d0d0", lw=0.6, zorder=0)
    ax.axvspan(adc0, adc1, color=GREEN, alpha=0.12, zorder=0)
    pre_t, pre_v = _trap(
        float(edges[3]),
        float(ms["prephaser_amplitude_Hz_per_m"]),
        float(ms["prephaser_rise_s"]),
        float(ms["prephaser_flat_s"]),
        float(ms["prephaser_fall_s"]),
    )
    gx_t, gx_v = _trap(
        float(edges[4]),
        float(ms["readout_amplitude_Hz_per_m"]),
        float(ms["readout_rise_s"]),
        float(ms["readout_flat_s"]),
        float(ms["readout_fall_s"]),
    )
    ax.plot(pre_t * 1e3, pre_v / gamma * 1e3, color=RED, lw=1.3, zorder=3)
    ax.plot(gx_t * 1e3, gx_v / gamma * 1e3, color=RED, lw=1.3, zorder=3)
    ax.set_ylabel("$G_x$\n(mT/m)")
    _polish(ax)

    ax = axes_l[4]
    ax.axhline(0.0, color="#d0d0d0", lw=0.6, zorder=0)
    ax.vlines(np.asarray(ms["adc_sample_s"]) * 1e3, 0.0, 1.0, color=GREEN, lw=0.4)
    ax.set_ylim(-0.15, 1.35)
    ax.set_yticks([])
    ax.set_ylabel("ADC")
    ax.set_xlabel("Time from one excitation (ms)")
    ax.set_xlim(-0.05, t_end * 1e3 + 0.15)
    ax.text(
        0.01,
        0.55,
        f"3 slices × {N_PHASE} ky lines.  15 s wait not shown.\n"
        r"$\Delta z_{\mathrm{slice}} = \mathrm{BW_{rf}}/((\gamma/2\pi)|G_z|) = 10.0$ mm",
        transform=ax.transAxes,
        fontsize=8,
        color=INK,
        va="center",
    )
    _polish(ax)
    for panel in axes_l[:-1]:
        panel.tick_params(labelbottom=False)

    v_durs = [float(value) for value in vol["block_durations_s"]]
    v_edges = np.cumsum([0.0, *v_durs[:4]])
    v_end = float(v_edges[-1] + float(vol["readout_flat_s"]) + float(vol["readout_fall_s"]))
    # ADC sits on the plateau, which starts one rise into the readout block.
    v_adc0 = (float(v_edges[3]) + float(vol["readout_rise_s"])) * 1e3
    v_adc1 = v_adc0 + (N_READ - 1) * DWELL_S * 1e3

    ax = axes_r[0]
    rf0 = float(vol["rf_delay_s"]) * 1e3
    rf1 = (float(vol["rf_delay_s"]) + float(vol["rf_duration_s"])) * 1e3
    ax.fill_between([rf0, rf1], [0.0, 0.0], [1.0, 1.0], color=BLUE, alpha=0.22, lw=0)
    ax.plot([rf0, rf0, rf1, rf1], [0.0, 1.0, 1.0, 0.0], color=BLUE, lw=1.15)
    ax.set_ylim(-0.08, 1.45)
    ax.set_yticks([0.0, 1.0])
    ax.set_yticklabels(["0", "90°"])
    ax.set_ylabel("RF")
    ax.text(0.99, 0.72, "hard pulse\nno slice select", transform=ax.transAxes, ha="right", va="top", fontsize=8, color=BLUE)
    _polish(ax)

    ax = axes_r[1]
    ax.axhline(0.0, color="#d0d0d0", lw=0.6, zorder=0)
    ax.axvspan(v_adc0, v_adc1, color=GREEN, alpha=0.12, zorder=0)
    shown_z = (0, N_PARTITION // 2 - 1, N_PARTITION - 1)
    for index, step in enumerate(vol["gz_steps"]):
        times, values = _trap(
            float(v_edges[1]),
            float(step["amplitude_Hz_per_m"]),
            float(step["rise_s"]),
            float(step["flat_s"]),
            float(step["fall_s"]),
        )
        if index in shown_z:
            continue
        ax.plot(times * 1e3, values / gamma * 1e3, color=TEAL, lw=0.4, alpha=0.18, zorder=1)
    for index, style in zip(shown_z, styles):
        step = vol["gz_steps"][index]
        times, values = _trap(
            float(v_edges[1]),
            float(step["amplitude_Hz_per_m"]),
            float(step["rise_s"]),
            float(step["flat_s"]),
            float(step["fall_s"]),
        )
        ax.plot(times * 1e3, values / gamma * 1e3, color=TEAL, lw=1.35, ls=style, zorder=3)
    ax.set_ylabel("phase $G_z$\n(mT/m)")
    ax.text(0.99, 0.08, "kz blip, not a slice", transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color=TEAL)
    _polish(ax)

    ax = axes_r[2]
    ax.axhline(0.0, color="#d0d0d0", lw=0.6, zorder=0)
    ax.axvspan(v_adc0, v_adc1, color=GREEN, alpha=0.12, zorder=0)
    for index, step in enumerate(vol["gy_steps"]):
        times, values = _trap(
            float(v_edges[1]),
            float(step["amplitude_Hz_per_m"]),
            float(step["rise_s"]),
            float(step["flat_s"]),
            float(step["fall_s"]),
        )
        if index in shown:
            continue
        ax.plot(times * 1e3, values / gamma * 1e3, color=PURPLE, lw=0.4, alpha=0.12, zorder=1)
    for index, style in zip(shown, styles):
        step = vol["gy_steps"][index]
        times, values = _trap(
            float(v_edges[1]),
            float(step["amplitude_Hz_per_m"]),
            float(step["rise_s"]),
            float(step["flat_s"]),
            float(step["fall_s"]),
        )
        ax.plot(times * 1e3, values / gamma * 1e3, color=PURPLE, lw=1.35, ls=style, zorder=3)
    ax.set_ylabel("$G_y$\n(mT/m)")
    _polish(ax)

    ax = axes_r[3]
    ax.axhline(0.0, color="#d0d0d0", lw=0.6, zorder=0)
    ax.axvspan(v_adc0, v_adc1, color=GREEN, alpha=0.12, zorder=0)
    pre_t, pre_v = _trap(
        float(v_edges[2]),
        float(vol["prephaser_amplitude_Hz_per_m"]),
        float(vol["prephaser_rise_s"]),
        float(vol["prephaser_flat_s"]),
        float(vol["prephaser_fall_s"]),
    )
    gx_t, gx_v = _trap(
        float(v_edges[3]),
        float(vol["readout_amplitude_Hz_per_m"]),
        float(vol["readout_rise_s"]),
        float(vol["readout_flat_s"]),
        float(vol["readout_fall_s"]),
    )
    ax.plot(pre_t * 1e3, pre_v / gamma * 1e3, color=RED, lw=1.3)
    ax.plot(gx_t * 1e3, gx_v / gamma * 1e3, color=RED, lw=1.3)
    ax.set_ylabel("$G_x$\n(mT/m)")
    _polish(ax)

    ax = axes_r[4]
    v_adc = v_adc0 + np.arange(N_READ) * DWELL_S * 1e3
    ax.vlines(v_adc, 0.0, 1.0, color=GREEN, lw=0.4)
    ax.set_ylim(-0.15, 1.35)
    ax.set_yticks([])
    ax.set_ylabel("ADC")
    ax.set_xlabel("Time from one excitation (ms)")
    ax.set_xlim(-0.02, max(v_end * 1e3, float(v_adc[-1])) + 0.08)
    ax.text(
        0.01,
        0.55,
        f"{N_PARTITION} kz × {N_PHASE} ky.  15 s wait not shown.\n"
        r"Fourier pixel $\Delta z = \mathrm{FOV}_z/N_z = 10.0$ mm",
        transform=ax.transAxes,
        fontsize=8,
        color=INK,
        va="center",
    )
    _polish(ax)
    for panel in axes_r[:-1]:
        panel.tick_params(labelbottom=False)

    ax = fig.add_subplot(grid[1])
    _shade_nominal(ax, z_scale=1e3)
    z_part = partition_axis()
    ax.plot(z_part * 1e3, np.zeros(z_part.size), ls="none", marker="|", ms=14, color=TEAL, mew=1.4, zorder=3)
    for row in slab_table():
        planes = np.asarray(row["planes_m"]) * 1e3
        ax.plot(planes, np.full(planes.shape, 0.55 if row["name"] != "outside_disk" else -0.55), ls="none", marker="o", ms=5.5, color=REGION_COLOR[row["name"]], zorder=4)
        if row["extent_m"] > 0.0:
            ax.plot([planes[0], planes[-1]], [0.55, 0.55], color=REGION_COLOR[row["name"]], lw=2.0, zorder=3)
            ax.text(float(np.mean(planes)), 0.78, row["name"].replace("_", " "), color=REGION_COLOR[row["name"]], fontsize=8, ha="center")
        else:
            wrapped, _index = wrap_z(row["z_m"])
            ax.plot([planes[0], planes[0]], [-0.55, -0.95], color=ORANGE, lw=0.8, zorder=3)
            ax.annotate(
                "",
                xy=(wrapped * 1e3, -0.95),
                xytext=(planes[0], -0.95),
                arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=1.05),
                zorder=3,
            )
            ax.plot([wrapped * 1e3, wrapped * 1e3], [-0.95, 0.12], color=ORANGE, lw=0.8, ls=(0, (2.2, 1.3)), zorder=3)
            ax.text(
                0.5 * (planes[0] + wrapped * 1e3),
                -1.28,
                "outside disk wraps by one FOV$_z$:  −50 mm → +30 mm",
                color=ORANGE,
                fontsize=8,
                ha="center",
            )
    ax.set_xlim(-68.0, 68.0)
    ax.set_ylim(-1.7, 1.2)
    ax.set_yticks([])
    ax.set_xlabel("z (mm)")
    ax.set_title(
        "Blue: nominal slice, 10.0 mm.  Peach: slice gap, 10.0 mm.  "
        "Teal ticks: 3D partitions, Δz = 10.0 mm.  Same millimetres, different quantities.",
        fontsize=9,
        color=INK,
    )
    _polish(ax)
    ax.spines["left"].set_visible(False)
    fig.suptitle(
        "F1   Multislice 2D excites a sinc.  The 3D volume phase-encodes z.\n"
        "Slice thickness is BW_rf / ((γ/2π)|Gz|).  The Fourier pixel is FOV_z / Nz.",
        fontsize=12,
    )
    fig.savefig(path, dpi=160)
    plt.close(fig)


def render_f2_profile(path: Path, profiles: dict, leakage: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    z_mm = profiles["z_m"] * 1e3
    colors = (BLUE, GREEN, PURPLE)
    plt.close("all")
    fig = plt.figure(figsize=(12.4, 7.4), dpi=160, layout="constrained")
    grid = fig.add_gridspec(1, 2, width_ratios=[1.25, 0.85])
    ax = fig.add_subplot(grid[0, 0])
    _shade_nominal(ax, z_scale=1e3)
    center_mag = float(leakage["center_magnitude"])
    for row, color in zip(profiles["profiles"], colors):
        ax.plot(
            z_mm,
            np.abs(row["samples"]) / center_mag,
            color=color,
            lw=1.45,
            zorder=3,
            label=f"slice {_mm(row['offset_m'])} mm",
        )
    for row in slab_table():
        if row["name"] == "outside_disk":
            continue
        for plane in row["planes_m"]:
            ax.axvline(plane * 1e3, color=REGION_COLOR[row["name"]], lw=0.6, ls=(0, (1.2, 1.2)), zorder=2)
    bar = next(row for row in slab_table() if row["name"] == "bar")
    ax.plot(np.asarray(bar["planes_m"]) * 1e3, np.full(3, 0.08), ls="none", marker="o", color=RED, ms=5, zorder=4)
    ax.text(10.0, 0.14, "bar planes\nin the gap", color=RED, fontsize=8, ha="center")
    ax.set_xlim(-45.0, 45.0)
    ax.set_ylim(-0.02, 1.18)
    ax.set_xlabel("z (mm)")
    ax.set_ylabel(r"|Mxy| / center of the z = 0 profile")
    ax.set_title("Truncated sinc, TBW 4, 2.56 ms, no apodization", fontsize=10)
    ax.legend(frameon=False, loc="upper right")
    ax.text(
        0.02,
        0.04,
        "Blue bands: nominal 10.0 mm.\nPeach bands: gap 10.0 mm.\nAn ideal rectangle would be 0 in the gap.",
        transform=ax.transAxes,
        fontsize=8,
        color=MUTED,
        va="bottom",
    )
    _polish(ax)

    ax = fig.add_subplot(grid[0, 1])
    names = ["disk", "ellipse", "bar", "outside_disk"]
    labels = ["disk\n−20 mm", "ellipse\n0", "bar\n+10 mm\ngap", "outside\n−50 mm"]
    width = 0.24
    offsets = (-width, 0.0, width)
    for index, (profile, color, shift) in enumerate(zip(leakage["shapes"][0]["slices"], colors, offsets)):
        # leakage['shapes'][shape]['slices'][slice]
        heights = []
        for name in names:
            shape = next(row for row in leakage["shapes"] if row["name"] == name)
            heights.append(shape["slices"][index]["mean_over_center"])
        xpos = np.arange(len(names)) + shift
        ax.bar(xpos, heights, width=width, color=color, label=f"slice {_mm(profile['slice_z_m'])} mm")
    ax.set_xticks(np.arange(len(names)))
    ax.set_xticklabels(labels)
    ax.set_ylabel(r"mean |Mxy| on the planes / center")
    ax.set_ylim(0.0, 1.15)
    ax.set_title("Excitation at the prescribed planes", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    ax.axhline(0.0, color="#d0d0d0", lw=0.6)
    _polish(ax)
    fig.suptitle(
        "F2   Slice gap is spacing minus nominal thickness.  The profile is not a rectangle.\n"
        "Profile: first ADC sample after the rephaser, one coil per isochromat.  Sidelobes reach the bar.",
        fontsize=12,
    )
    fig.savefig(path, dpi=160)
    plt.close(fig)


def render_f3_compare(path: Path, multislice: dict, volume: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    slices = np.asarray(multislice["magnitude"])
    parts = np.asarray(volume["magnitude"]) / float(N_PARTITION)
    show_z = (-0.020, 0.0, 0.010)
    part_index = [int(np.argmin(np.abs(volume["z_m"] - z_m))) for z_m in show_z]
    vmax = float(max(np.max(slices), np.max(parts[part_index])))
    rows = slab_table()
    plt.close("all")
    fig = plt.figure(figsize=(12.6, 8.35), dpi=160, layout="constrained")
    grid = fig.add_gridspec(2, 3)
    titles_s = (
        "slice −20 mm\nnominal disk",
        "slice 0\nnominal ellipse",
        "slice +20 mm\nno prescribed slab",
    )
    titles_p = (
        "partition −20 mm\nFourier pixel",
        "partition 0\nFourier pixel",
        "partition +10 mm\ninside the gap",
    )
    artist = None
    for index, title in enumerate(titles_s):
        ax = fig.add_subplot(grid[0, index])
        artist = _image_panel(ax, slices[index], multislice["x_m"], multislice["y_m"], vmin=0.0, vmax=vmax)
        for row in rows:
            _outline(ax, row, REGION_COLOR[row["name"]])
        _style_image(ax, title, BLUE if index < 2 else MUTED)
        if index == 0:
            ax.set_ylabel("multislice  |FFT|", fontsize=9)
    for index, title in enumerate(titles_p):
        ax = fig.add_subplot(grid[1, index])
        _image_panel(ax, parts[part_index[index]], volume["x_m"], volume["y_m"], vmin=0.0, vmax=vmax)
        for row in rows:
            _outline(ax, row, REGION_COLOR[row["name"]])
        _style_image(ax, title, TEAL)
        if index == 0:
            ax.set_ylabel(r"3D  |FFT| / $N_z$", fontsize=9)
    fig.colorbar(artist, ax=fig.axes, fraction=0.02, pad=0.012, label="shared scale")
    fig.suptitle(
        "F3   The bar has no slice.  It does have a Fourier pixel.\n"
        "Both widths are 10.0 mm.  Δz = FOV_z / Nz is not the slice thickness.  "
        "The gap is not an empty partition.",
        fontsize=12,
    )
    fig.savefig(path, dpi=160)
    plt.close(fig)


def render_f4_alias(path: Path, multislice: dict, volume: dict, metrics: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    vol_rows = {row["name"]: row for row in metrics["volume"]}
    sl_rows = {row["name"]: row for row in metrics["multislice"]}
    outside = vol_rows["outside_disk"]
    index = int(outside["peak_index"])
    parts = np.asarray(volume["magnitude"]) / float(N_PARTITION)
    panel = parts[index]
    vmax = float(np.max(panel))
    plt.close("all")
    fig = plt.figure(figsize=(12.6, 7.5), dpi=160, layout="constrained")
    grid = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.0])
    ax = fig.add_subplot(grid[0, 0])
    artist = _image_panel(ax, panel, volume["x_m"], volume["y_m"], vmin=0.0, vmax=vmax)
    for row in slab_table():
        _outline(ax, row, REGION_COLOR[row["name"]], lw=1.15 if row["name"] == "outside_disk" else 0.7)
    ax.set_xlim(-8.6, 8.6)
    ax.set_ylim(-8.6, 8.6)
    ax.set_xlabel("x (cm), frequency encode")
    ax.set_ylabel("y (cm), phase encode")
    ax.set_title(
        f"3D partition {_mm(volume['z_m'][index])} mm\n"
        f"prescribed z = {_mm(outside['z_m'])} mm wraps here",
        fontsize=10,
    )
    ax.set_facecolor(PALE)
    _polish(ax)
    fig.colorbar(artist, ax=ax, fraction=0.046, pad=0.02, label=r"|3D FFT| / $N_z$")

    ax = fig.add_subplot(grid[0, 1])
    z_cm_mm = np.asarray(volume["z_m"]) * 1e3
    vol_sum = np.asarray(outside["window_sum"], dtype=np.float64)
    ax.axhline(0.0, color="#d0d0d0", lw=0.6)
    ax.plot(z_cm_mm, vol_sum, color=ORANGE, lw=1.4, marker="o", ms=5.5, label="3D window sum, |FFT|/Nz")
    sl_sum = np.asarray(sl_rows["outside_disk"]["window_sum"], dtype=np.float64)
    ax.plot(
        np.asarray(SLICE_CENTERS_M) * 1e3,
        sl_sum,
        ls="none",
        marker="s",
        ms=7,
        color=BLUE,
        label="multislice window sum",
    )
    ax.set_xlabel("reconstructed z (mm)")
    ax.set_ylabel("outside-disk window sum")
    ax.set_title("Wrap is a shift by FOV_z.\nA profile tail is not a wrap.", fontsize=10)
    ax.legend(frameon=False, loc="upper left")
    ax.text(
        0.98,
        0.05,
        "Squares sit on the slice centers.\n"
        "They are not samples of the 3D grid.\n"
        f"FOV_z = {FOV_Z_M * 1e3:.0f} mm.",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8,
        color=MUTED,
    )
    _polish(ax)
    fig.suptitle(
        "F4   The outside disk is at z = −50 mm, one FOV_z below +30 mm.\n"
        "The 3D magnitude appears at +30 mm.  x and y stay put.  Multislice does not wrap it.",
        fontsize=12,
    )
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _public_shape(row: dict) -> dict:
    return {
        "name": row["name"],
        "role": row["role"],
        "z_m": row["z_m"],
        "planes_m": list(row["planes_m"]),
        "extent_m": row["extent_m"],
        "pd": row["pd"],
        "n_isochromats": row["n_isochromats"],
        "window_sum": [float(value) for value in row["window_sum"]],
        "peak_index": int(row["peak_index"]),
        "peak_z_m": row["peak_z_m"],
        "peak_fraction": row["peak_fraction"],
        "x_reconstructed_m": row["x_reconstructed_m"],
        "y_reconstructed_m": row["y_reconstructed_m"],
        "efficiency": row["efficiency"],
    }


def teaching_document(bundle: dict) -> dict:
    prescription = bundle["prescription"]
    leakage = bundle["metrics"]["profile"]
    multi = bundle["multislice"]["meta"]
    vol = bundle["volume"]["meta"]
    summary = bundle["profiles"]["summary"]
    return {
        "method": "multislice_sinc_versus_3d_fourier_pixel",
        "scope": SCOPE,
        "claim": (
            "Multislice profiles and images are MRzero isochromat_sim ADC samples "
            "of the TBW-4 sinc. The profile is the first ADC sample, one coil per "
            "isochromat. The images weight nothing by hand: each ky line plays the "
            "sinc, the rephaser, and the readout. The 3D volume is a non-selective "
            "hard pulse and a kz blip, reconstructed with fftshift(fftn). "
            "Δz = FOV_z / Nz is the Fourier pixel. It is not the slice thickness. "
            "The slice gap is not an empty partition. The disk at z = −50 mm wraps "
            "by one FOV_z."
        ),
        "title_zh": TITLE_ZH,
        "previous_title_zh": PREVIOUS_TITLE_ZH,
        "seed": int(bundle["seed"]),
        "packages": _package_versions(),
        "parameters_note": PARAMETERS_NOTE,
        "pulse": PULSE_NOTE,
        "profile_method": PROFILE_METHOD,
        "sign_convention": SIGN_CONVENTION,
        "fov_formula": FOV_FORMULA,
        "limits": LIMITS,
        "prescription": prescription,
        "phantom": [
            {
                "name": row["name"],
                "kind": row["kind"],
                "role": row["role"],
                "x_m": row["x_m"],
                "y_m": row["y_m"],
                "z_m": row["z_m"],
                "pd": row["pd"],
                "planes_m": list(row["planes_m"]),
                "extent_m": row["extent_m"],
                "n_inplane": row["n_inplane"],
                "n_isochromats": row["n_inplane"] * len(row["planes_m"]),
            }
            for row in slab_table()
        ],
        "simulation": {
            "engine": "MRzeroCore.isochromat_sim",
            "builder_multislice": "fid_to_image.sequences.slice_selective_cartesian",
            "builder_profile": "fid_to_image.sequences.slice_select_excitation",
            "builder_volume": "fid_to_image.sequences.phase_encode_volume",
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
            "samples_slicesel": int(bundle["profiles"]["n_rf"]),
            "samples_offres": int(bundle["profiles"]["n_rf"]),
            "samples_onres_volume": 1,
            "exact_trajectories": True,
            "backend": "pulseq_rs",
            "readout_sign": READOUT_SIGN,
            "recovery_s": RECOVERY_S,
            "chemical_shift": "All regions are water at 4.70 ppm = 0 Hz.",
            "volume_slice_select": False,
            "multislice_kz_blip": False,
        },
        "gradient": {
            "g_slice_mT_per_m": float(multi["g_slice_mT_per_m"]),
            "rf_bandwidth_hz": float(multi["rf_bandwidth_hz"]),
            "g_readout_mT_per_m": float(multi["g_abs_mT_per_m"]),
            "pixel_bandwidth_hz": float(multi["pixel_bandwidth_hz"]),
            "delta_x_m": float(multi["delta_x_m"]),
            "delta_y_m": float(multi["delta_y_m"]),
            "gy_first_mT_per_m": float(multi["gy_first_mT_per_m"]),
            "gz_phase_first_mT_per_m": float(vol["gz_steps"][0]["amplitude_mT_per_m"]),
            "delta_kz_per_m": float(vol["delta_kz_per_m"]),
            "kz_first_per_m": float(vol["kz_first_per_m"]),
            "n_multislice_excitations": int(multi["n_excitations"]),
            "n_volume_excitations": int(vol["n_excitations"]),
        },
        "profile": {
            "fwhm_m": float(summary["fwhm_m"]),
            "fwhm_error_m": float(summary["fwhm_error_m"]),
            "center_magnitude": float(summary["center_magnitude"]),
            "sidelobe_peak_z_m": float(summary["sidelobe_peak_z_m"]),
            "sidelobe_peak_relative": float(summary["sidelobe_peak_relative"]),
            "shift_max_abs": float(leakage["shift_max_abs"]),
            "nominal_integral_fraction": float(leakage["nominal_integral_fraction"]),
            "adjacent_gap_integral_fraction": float(leakage["adjacent_gap_integral_fraction"]),
            "nominal_mean": float(leakage["nominal_mean"]),
            "gap_mean": float(leakage["gap_mean"]),
            "shapes": leakage["shapes"],
        },
        "errors": {
            "multislice_max_rel_model_error": float(bundle["multislice"]["max_rel_error"]),
            "volume_max_rel_model_error": float(bundle["volume"]["max_rel_error"]),
        },
        "multislice_shapes": [_public_shape(row) for row in bundle["metrics"]["multislice"]],
        "volume_shapes": [_public_shape(row) for row in bundle["metrics"]["volume"]],
        "figures": list(bundle["figure_names"]),
    }


def write_json(path: Path, document: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=2) + "\n")


def run_comparison(*, seed: int = DEMO_SEED) -> dict:
    prescription = assert_prescription()
    spins = phantom_spins()
    profiles = run_profiles(seed=seed)
    multislice = run_multislice(profiles, spins, seed=seed)
    volume = run_volume(spins, seed=seed)
    metrics = assemble_metrics(profiles, multislice, volume)
    return {
        "seed": int(seed),
        "prescription": prescription,
        "spins": spins,
        "profiles": profiles,
        "multislice": multislice,
        "volume": volume,
        "metrics": metrics,
        "n_isochromats": len(spins),
    }


def run_all_figures(*, seed: int = DEMO_SEED, out_dir: Path) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    names = (
        "third_direction_sequence.png",
        "third_direction_profile_gap.png",
        "third_direction_slices_vs_partitions.png",
        "third_direction_alias_z.png",
    )
    with plt.rc_context(_RC):
        bundle = run_comparison(seed=seed)
        render_f1_sequence(out_dir / names[0], bundle["multislice"], bundle["volume"])
        render_f2_profile(out_dir / names[1], bundle["profiles"], bundle["metrics"]["profile"])
        render_f3_compare(out_dir / names[2], bundle["multislice"], bundle["volume"])
        render_f4_alias(out_dir / names[3], bundle["multislice"], bundle["volume"], bundle["metrics"])
        bundle["figure_names"] = names
        write_json(out_dir / "third_direction.json", teaching_document(bundle))
        return bundle
