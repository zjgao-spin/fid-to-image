"""One water phantom, shown as a spectrum, a projection, and two images.

The spins are the disk, the ellipse, and the bar from the phase-encoding
phantom. Each shape keeps the z it has in the 3D encoding demo. Every
isochromat is water at 4.70 ppm = 0 Hz. The spectrum, the 1D projection,
the 2D image, and the 3D partitions are four acquisitions of that one list.

The spectrum uses the FID set-A window and no gradient, so the shared
chemical shift is visible. The projection, the plane, and the volume share
the imaging readout. This article does not refit aliasing, chemical-shift
displacement, the point-spread function, zero-filling, a slice gap, or
echo-time contrast.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib import font_manager
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Circle, Ellipse, FancyBboxPatch, Rectangle

from fid_to_image.encoding_3d import (
    N_PARTITION,
    N_PHASE,
    N_READ,
    SLAB_Z_M,
    _image_panel,
    _line_moments,
    _model_signal,
    _outline,
    _partition_records,
    _polish,
    _region_xy,
    _rel_error,
    _simulate,
    reconstruct_volume,
    volume_regions,
    volume_spins,
)
from fid_to_image.fid_spectrum import (
    B0_TESLA,
    F0_HZ,
    GAMMA_BAR_1H_HZ_PER_T,
    SET_A_ADC_DURATION_S,
    SET_A_DWELL_S,
    SET_A_N_ADC,
    WATER_PPM,
    _adc_from_mrseq,
    fft_spectrum,
    ppm_to_chemical_shift_hz,
)
from fid_to_image.frequency_encoding import READOUT_SIGN
from fid_to_image.model import single_isochromat_model
from fid_to_image.phase_encoding import (
    SAMPLE_SPACING_M,
    T1_PLACEHOLDER_S,
    T2_S,
    WaterRegion,
    half_extents_m,
    reconstruct,
)
from fid_to_image.sequences import (
    frequency_encode_readout,
    phase_encode_cartesian,
    phase_encode_volume,
    pulse_acquire,
)

DEMO_SEED = 42
DWELL_S = 20e-6
FOV_M = 0.16
RF_DURATION_S = 200e-6
RECOVERY_S = 15.0
# Lipid –CH₂ would sit here. This phantom has no lipid. The bin is a check
# that the spectrum is one water line.
QUIET_HZ = ppm_to_chemical_shift_hz(1.30)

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
INK = "#1a1a1a"
MUTED = "#5c5c5c"
PALE = "#f6f4f1"
REGION_COLOR = {"disk": BLUE, "ellipse": GREEN, "bar": RED}

TITLE_ZH = "同一组自旋：从频谱、投影到图像"
VIEW_SPECTRUM = "频谱"
VIEW_PROJECTION = "一维投影"
VIEW_IMAGE_2D = "二维图像"
VIEW_PARTITIONS = "三维分区"

SCOPE = (
    "One list of water isochromats, acquired four ways: a spectrum with no "
    "gradient, a 1D frequency-encoded projection, a 2D image, and 3D "
    "partitions. ADC means sampled signal points, not a diffusion coefficient. "
    "The spins, the field, the chemical shift, PD, and T2 do not change."
)

PARAMETERS_NOTE = (
    "The disk, ellipse, and bar are the phase-encoding phantom on the same "
    "2.5 mm lattice. Every isochromat of a shape sits at that shape's z from "
    "the 3D encoding demo. PD and T2 are those teaching values. The spectrum "
    "window is the FID set-A ADC. The projection, the 2D image, and the 3D "
    "partitions share one readout."
)

NOT_THIS_ARTICLE = (
    "This is not a tour of the earlier articles and it does not refit them. "
    "Spectral aliasing, acquisition delay, flip angle, spatial wrap, pixel "
    "bandwidth, chemical-shift displacement, the point-spread function, "
    "zero-filling, slice selection, the slice gap, aliasing along z, and "
    "echo-time contrast stay where they were measured. The prephaser centers "
    "kx. It is not an echo time. The 15 s wait between lines is a recovery. "
    "It is not an echo time. The spectrum dwell is not the imaging dwell. "
    "Δz = FOV_z / Nz labels the partitions. It is not a slice thickness."
)

FIGURE_NAMES = (
    "same_spins_four_views.png",
    "same_spins_object.png",
    "same_spins_spectrum.png",
    "same_spins_projection.png",
    "same_spins_images.png",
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
        # Drop CJK characters if this machine has no face for them.
        kept = "".join(ch for ch in text if ord(ch) < 256)
        fig.suptitle(kept.strip(), fontsize=size)
        return
    fig.suptitle(text, fontproperties=face)


def _package_versions() -> dict[str, str]:
    from importlib.metadata import version

    return {
        "MRzeroCore": version("MRzeroCore"),
        "pypulseq": version("pypulseq"),
        "numpy": version("numpy"),
        "torch": version("torch"),
    }


def _fingerprint(spins: Sequence) -> str:
    rows = np.array(
        [[spin.x_m, spin.y_m, spin.z_m, spin.pd, spin.t2_s, spin.t1_s] for spin in spins],
        dtype=np.float64,
    )
    return hashlib.sha256(rows.tobytes()).hexdigest()


def _pd_sum(spins: Sequence) -> float:
    return float(sum(float(spin.pd) for spin in spins))


def shared_spins():
    """The one list used by every view."""
    spins = volume_spins()
    t2 = {float(spin.t2_s) for spin in spins}
    t1 = {float(spin.t1_s) for spin in spins}
    if t2 != {T2_S}:
        raise RuntimeError(f"shared spins do not share T2 = {T2_S} s: {t2}")
    if t1 != {T1_PLACEHOLDER_S}:
        raise RuntimeError(f"shared spins do not share T1 = {T1_PLACEHOLDER_S} s: {t1}")
    if max(abs(float(spin.x_m)) for spin in spins) < 1e-6:
        raise RuntimeError("shared spins have no x extent")
    by_z: dict[float, int] = {}
    for spin in spins:
        by_z[float(spin.z_m)] = by_z.get(float(spin.z_m), 0) + 1
    if by_z != {-0.04: 81, 0.0: 103, 0.04: 119}:
        raise RuntimeError(f"unexpected z counts: {by_z}")
    return spins


def readout_x_axis(n_read: int = N_READ, dwell_s: float = DWELL_S, fov_m: float = FOV_M) -> np.ndarray:
    """x samples of the shared imaging readout, in metres."""
    freq_hz = np.fft.fftshift(np.fft.fftfreq(int(n_read), d=float(dwell_s)))
    g_abs = (1.0 / float(dwell_s)) / (GAMMA_BAR_1H_HZ_PER_T * float(fov_m))
    return freq_hz / (GAMMA_BAR_1H_HZ_PER_T * g_abs)


def projection_windows(x_m: np.ndarray) -> dict[str, np.ndarray]:
    """x-sample masks for the three shapes. The masks do not share a sample."""
    x_m = np.asarray(x_m, dtype=np.float64)
    masks = {}
    for region in volume_regions():
        hx, _hy = half_extents_m(region)
        masks[region.name] = np.abs(x_m - float(region.x_m)) <= float(hx) + 1e-12
        if not np.any(masks[region.name]):
            raise RuntimeError(f"{region.name} covers no x sample")
    names = list(masks)
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            if np.any(masks[left] & masks[right]):
                raise RuntimeError(f"{left} and {right} share an x sample")
    return masks


def _write_seq(seq, prefix: str) -> Path:
    handle, name = tempfile.mkstemp(prefix=prefix, suffix=".seq")
    os.close(handle)
    path = Path(name)
    seq.write(str(path))
    return path


def _import_mrseq(seq_path: Path):
    import MRzeroCore as mr0

    return mr0.Sequence.import_file(
        str(seq_path),
        exact_trajectories=True,
        backend="pulseq_rs",
        samples_offres=1,
        samples_slicesel=1,
        samples_onres=1,
    )


def _import_simulated(seq, prefix: str):
    path = _write_seq(seq, prefix)
    try:
        return _import_mrseq(path)
    finally:
        path.unlink(missing_ok=True)


def _seed(seed: int) -> None:
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))


def _imaging_kwargs() -> dict:
    return {
        "n_read": N_READ,
        "n_phase": N_PHASE,
        "dwell_s": DWELL_S,
        "fov_x_m": FOV_M,
        "fov_y_m": FOV_M,
        "readout_sign": READOUT_SIGN,
        "recovery_s": RECOVERY_S,
        "flip_deg": 90.0,
        "rf_duration": RF_DURATION_S,
        "b0_tesla": B0_TESLA,
        "gamma_hz_per_t": GAMMA_BAR_1H_HZ_PER_T,
    }


def acquire_spectrum(spins: Sequence, *, seed: int = DEMO_SEED) -> dict:
    """Pulse-acquire of these spins. No gradient. Set-A ADC, B0 = 3.0 T."""
    _seed(seed)
    seq = pulse_acquire(
        flip_deg=90.0,
        n_adc=SET_A_N_ADC,
        adc_duration=SET_A_ADC_DURATION_S,
        rf_duration=RF_DURATION_S,
        acq_delay=0.0,
        b0_tesla=B0_TESLA,
    )
    timing_ok, timing_errors = seq.check_timing()
    if not timing_ok:
        raise RuntimeError(f"spectrum timing failed: {timing_errors[:3]}")
    mrseq = _import_simulated(seq, "same_spins_spectrum_")
    time_s, flip_rad, adc_meta = _adc_from_mrseq(mrseq)
    if float(adc_meta["gradient_moment_max_abs"]) != 0.0:
        raise RuntimeError("the spectrum ADC carries a gradient moment")
    if time_s.size != SET_A_N_ADC:
        raise RuntimeError(f"expected {SET_A_N_ADC} spectrum samples, got {time_s.size}")
    samples = np.asarray(_simulate(mrseq, spins), dtype=np.complex128).reshape(-1)
    if samples.shape != (SET_A_N_ADC,):
        raise RuntimeError(f"unexpected spectrum shape {samples.shape}")
    pd_sum = _pd_sum(spins)
    model = single_isochromat_model(
        time_s, pd=pd_sum, flip_rad=flip_rad, t2_s=T2_S, b0_hz=0.0
    )
    peak_time = float(np.max(np.abs(samples)))
    freq_hz, spectrum = fft_spectrum(samples, time_s)
    magnitude = np.abs(spectrum)
    peak_i = int(np.argmax(magnitude))
    dwell_s = float(np.median(np.diff(time_s)))
    above = np.flatnonzero(magnitude >= 0.01 * float(magnitude[peak_i]))
    quiet_i = int(np.argmin(np.abs(freq_hz - QUIET_HZ)))
    neighbor = max(float(magnitude[peak_i - 1]), float(magnitude[peak_i + 1]))
    return {
        "seed": int(seed),
        "builder": "fid_to_image.sequences.pulse_acquire",
        "fingerprint": _fingerprint(spins),
        "b0_tesla": B0_TESLA,
        "gradients": False,
        "n_adc": SET_A_N_ADC,
        "dwell_s": dwell_s,
        "adc_duration_s": float(time_s[-1] - time_s[0] + dwell_s),
        "resolution_hz": 1.0 / SET_A_ADC_DURATION_S,
        "time_s": time_s,
        "signal": samples,
        "freq_hz": freq_hz,
        "spectrum": spectrum,
        "magnitude": magnitude,
        "flip_rad": float(flip_rad),
        "pd_sum": pd_sum,
        "t_first_s": float(time_s[0]),
        "first_sample_real": float(np.real(samples[0])),
        "first_sample_imag": float(np.imag(samples[0])),
        "max_abs_imag_over_abs_peak": float(np.max(np.abs(np.imag(samples))) / peak_time),
        "max_rel_error": float(np.max(np.abs(samples - model)) / peak_time),
        "peak_hz": float(freq_hz[peak_i]),
        "peak_magnitude": float(magnitude[peak_i]),
        "neighbor_over_peak": neighbor / float(magnitude[peak_i]),
        "n_bins_above_1_percent": int(above.size),
        "above_1_percent_min_hz": float(freq_hz[above].min()),
        "above_1_percent_max_hz": float(freq_hz[above].max()),
        "quiet_hz": float(freq_hz[quiet_i]),
        "quiet_over_peak": float(magnitude[quiet_i] / magnitude[peak_i]),
        "gradient_moment_max_abs": float(adc_meta["gradient_moment_max_abs"]),
    }


def _projection_rows(x_m: np.ndarray, magnitude: np.ndarray) -> list[dict]:
    masks = projection_windows(x_m)
    rows = []
    for region in volume_regions():
        mask = masks[region.name]
        weights = np.where(mask, np.asarray(magnitude, dtype=np.float64), 0.0)
        total = float(weights.sum())
        if total <= 0.0:
            raise RuntimeError(f"{region.name} projection window is empty")
        x_hat = float((weights * np.asarray(x_m)).sum() / total)
        j = int(np.argmax(np.where(mask, magnitude, -np.inf)))
        rows.append(
            {
                "name": region.name,
                "x_m": float(region.x_m),
                "y_m": float(region.y_m),
                "z_m": float(SLAB_Z_M[region.name]),
                "PD": float(region.pd),
                "x_com_m": x_hat,
                "x_offset_m": x_hat - float(region.x_m),
                "x_at_max_m": float(x_m[j]),
                "peak_magnitude": float(magnitude[j]),
                "window_sum": total,
            }
        )
    return rows


def acquire_projection(spins: Sequence, *, seed: int = DEMO_SEED) -> dict:
    """Frequency encoding only, on the imaging readout. ky = kz = 0."""
    _seed(seed)
    seq, meta = frequency_encode_readout(
        n_adc=N_READ,
        dwell_s=DWELL_S,
        fov_m=FOV_M,
        readout_sign=READOUT_SIGN,
        flip_deg=90.0,
        rf_duration=RF_DURATION_S,
        b0_tesla=B0_TESLA,
        gamma_hz_per_t=GAMMA_BAR_1H_HZ_PER_T,
    )
    mrseq = _import_simulated(seq, "same_spins_projection_")
    time_s, moments, flip_rad = _line_moments(mrseq, 1, N_READ)
    kx = moments[0, :, 0]
    ky = moments[0, :, 1]
    kz = moments[0, :, 2]
    samples = np.asarray(_simulate(mrseq, spins), dtype=np.complex128).reshape(N_READ)
    model = _model_signal(spins, time_s, kx, ky, kz, flip_rad)
    freq_hz = np.fft.fftshift(np.fft.fftfreq(N_READ, d=float(meta["dwell_s"])))
    spectrum = np.fft.fftshift(np.fft.fft(samples))
    x_m = freq_hz / (GAMMA_BAR_1H_HZ_PER_T * float(meta["g_abs_T_per_m"]))
    magnitude = np.abs(spectrum)
    return {
        "seed": int(seed),
        "builder": "fid_to_image.sequences.frequency_encode_readout",
        "fingerprint": _fingerprint(spins),
        "meta": meta,
        "time_s": time_s,
        "signal": samples,
        "freq_hz": freq_hz,
        "spectrum": spectrum,
        "magnitude": magnitude,
        "x_m": x_m,
        "ky_max_abs_per_m": float(np.max(np.abs(ky))),
        "kz_max_abs_per_m": float(np.max(np.abs(kz))),
        "max_rel_error": _rel_error(samples, model),
        "regions": _projection_rows(x_m, magnitude),
    }


def acquire_plane(spins: Sequence, *, seed: int = DEMO_SEED) -> dict:
    """ky loop, no kz. The 2D image of these spins."""
    _seed(seed)
    seq, meta = phase_encode_cartesian(**_imaging_kwargs())
    mrseq = _import_simulated(seq, "same_spins_plane_")
    time_s, moments, flip_rad = _line_moments(mrseq, N_PHASE, N_READ)
    kx = moments[:, :, 0]
    ky = moments[:, :, 1]
    kz = moments[:, :, 2]
    if float(np.max(np.abs(kz))) > 1e-6:
        raise RuntimeError("the 2D acquisition has a played kz")
    samples = np.asarray(_simulate(mrseq, spins), dtype=np.complex128).reshape(N_PHASE, N_READ)
    model = _model_signal(spins, np.broadcast_to(time_s, samples.shape), kx, ky, kz, flip_rad)
    x_m, y_m, image = reconstruct(
        samples,
        dwell_s=float(meta["dwell_s"]),
        g_abs_t_per_m=float(meta["g_abs_T_per_m"]),
        fov_y_m=float(meta["fov_y_m"]),
    )
    magnitude = np.abs(image)
    regions = []
    for region in volume_regions():
        placed = _region_xy(region, x_m, y_m, magnitude)
        regions.append(
            {
                "name": region.name,
                "x_m": float(region.x_m),
                "y_m": float(region.y_m),
                "z_m": float(SLAB_Z_M[region.name]),
                "x_reconstructed_m": placed["x_reconstructed_m"],
                "y_reconstructed_m": placed["y_reconstructed_m"],
                "x_offset_m": placed["x_reconstructed_m"] - float(region.x_m),
                "y_offset_m": placed["y_reconstructed_m"] - float(region.y_m),
            }
        )
    return {
        "seed": int(seed),
        "builder": "fid_to_image.sequences.phase_encode_cartesian",
        "fingerprint": _fingerprint(spins),
        "meta": meta,
        "signal": samples,
        "x_m": x_m,
        "y_m": y_m,
        "image": image,
        "magnitude": magnitude,
        "max_rel_error": _rel_error(samples, model),
        "regions": regions,
        "flip_unused": float(flip_rad),
    }


def acquire_volume(spins: Sequence, *, seed: int = DEMO_SEED) -> dict:
    """ky and kz. The 3D partitions of these spins."""
    _seed(seed)
    seq, meta = phase_encode_volume(
        n_partition=N_PARTITION,
        fov_z_m=FOV_M,
        **_imaging_kwargs(),
    )
    mrseq = _import_simulated(seq, "same_spins_volume_")
    n_lines = N_PARTITION * N_PHASE
    time_s, moments, flip_rad = _line_moments(mrseq, n_lines, N_READ)
    kx = moments[:, :, 0].reshape(N_PARTITION, N_PHASE, N_READ)
    ky = moments[:, :, 1].reshape(N_PARTITION, N_PHASE, N_READ)
    kz = moments[:, :, 2].reshape(N_PARTITION, N_PHASE, N_READ)
    samples = np.asarray(_simulate(mrseq, spins), dtype=np.complex128).reshape(
        N_PARTITION, N_PHASE, N_READ
    )
    time_grid = np.broadcast_to(time_s.reshape(1, 1, N_READ), samples.shape)
    model = _model_signal(spins, time_grid, kx, ky, kz, flip_rad)
    x_m, y_m, z_m, image = reconstruct_volume(
        samples,
        dwell_s=float(meta["dwell_s"]),
        g_abs_t_per_m=float(meta["g_abs_T_per_m"]),
        fov_y_m=float(meta["fov_y_m"]),
        fov_z_m=float(meta["fov_z_m"]),
    )
    magnitude = np.abs(image)
    return {
        "seed": int(seed),
        "builder": "fid_to_image.sequences.phase_encode_volume",
        "fingerprint": _fingerprint(spins),
        "meta": meta,
        "signal": samples,
        "x_m": x_m,
        "y_m": y_m,
        "z_m": z_m,
        "image": image,
        "magnitude": magnitude,
        "max_rel_error": _rel_error(samples, model),
        "regions": _partition_records(x_m, y_m, z_m, magnitude),
        "flip_unused": float(flip_rad),
    }


def _agreement(projection: dict, plane: dict) -> list[dict]:
    by_plane = {row["name"]: row for row in plane["regions"]}
    rows = []
    for row in projection["regions"]:
        other = by_plane[row["name"]]
        rows.append(
            {
                "name": row["name"],
                "x_prescribed_m": row["x_m"],
                "projection_x_com_m": row["x_com_m"],
                "projection_x_at_max_m": row["x_at_max_m"],
                "image_2d_x_m": other["x_reconstructed_m"],
                "image_2d_y_m": other["y_reconstructed_m"],
                "projection_minus_prescribed_m": row["x_offset_m"],
                "image_2d_minus_prescribed_x_m": other["x_offset_m"],
                "image_2d_minus_prescribed_y_m": other["y_offset_m"],
                "projection_minus_image_2d_x_m": row["x_com_m"] - other["x_reconstructed_m"],
            }
        )
    return rows


def run_views(*, seed: int = DEMO_SEED) -> dict:
    """Spectrum, projection, 2D image, and 3D partitions of one spin list."""
    spins = shared_spins()
    spectrum = acquire_spectrum(spins, seed=seed)
    projection = acquire_projection(spins, seed=seed)
    plane = acquire_plane(spins, seed=seed)
    volume = acquire_volume(spins, seed=seed)
    fingerprints = {
        spectrum["fingerprint"],
        projection["fingerprint"],
        plane["fingerprint"],
        volume["fingerprint"],
    }
    if fingerprints != {_fingerprint(spins)}:
        raise RuntimeError("the four views did not keep one spin list")
    return {
        "seed": int(seed),
        "spins_fingerprint": _fingerprint(spins),
        "n_isochromats": len(spins),
        "pd_sum": _pd_sum(spins),
        "spectrum": spectrum,
        "projection": projection,
        "plane": plane,
        "volume": volume,
        "agreement": _agreement(projection, plane),
        "versions": _package_versions(),
    }


def _minus(text: str) -> str:
    return text.replace("-", "−")


def _cm(value_m: float) -> str:
    cm = float(value_m) * 100.0
    if abs(cm) < 0.05:
        return "0"
    return _minus(f"{cm:+.1f}")


def _shape_patch(region: WaterRegion, **kwargs):
    x_cm = float(region.x_m) * 100.0
    y_cm = float(region.y_m) * 100.0
    if region.kind == "disk":
        return Circle((x_cm, y_cm), float(region.radius_m) * 100.0, **kwargs)
    if region.kind == "ellipse":
        return Ellipse(
            (x_cm, y_cm),
            float(region.semi_x_m) * 200.0,
            float(region.semi_y_m) * 200.0,
            **kwargs,
        )
    width = float(region.width_m) * 100.0
    height = float(region.height_m) * 100.0
    return Rectangle((x_cm - 0.5 * width, y_cm - 0.5 * height), width, height, **kwargs)


def _draw_fov(ax) -> None:
    ax.add_patch(
        Rectangle(
            (-8.0, -8.0),
            16.0,
            16.0,
            fill=False,
            ls="--",
            lw=0.7,
            ec="#bdbdbd",
            zorder=2,
        )
    )


def _occupied(volume: dict) -> list[dict]:
    order = ("disk", "ellipse", "bar")
    by_name = {row["name"]: row for row in volume["regions"]}
    return [by_name[name] for name in order]


def render_f1_four_views(path: Path, bundle: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    spectrum = bundle["spectrum"]
    projection = bundle["projection"]
    plane = bundle["plane"]
    volume = bundle["volume"]
    scale = float(N_PARTITION)
    vmax = float(max(np.max(plane["magnitude"]), np.max(volume["magnitude"]) / scale))
    occupied = _occupied(volume)

    plt.close("all")
    fig = plt.figure(figsize=(12.6, 8.5), dpi=160, layout="constrained")
    grid = fig.add_gridspec(2, 2)
    ax_s = fig.add_subplot(grid[0, 0])
    ax_p = fig.add_subplot(grid[0, 1])
    ax_i = fig.add_subplot(grid[1, 0])
    right = grid[1, 1].subgridspec(1, 3, wspace=0.12)

    freq = np.asarray(spectrum["freq_hz"])
    mag = np.asarray(spectrum["magnitude"])
    ax_s.plot(freq, mag, color=INK, lw=1.05)
    ax_s.axvline(0.0, color=BLUE, lw=0.8, ls="--")
    ax_s.set_xlim(-1000.0, 1000.0)
    ax_s.set_ylim(0.0, float(mag.max()) * 1.18)
    ax_s.set_xlabel("Frequency (Hz)")
    ax_s.set_ylabel("|FFT(ADC)|")
    _title(ax_s, VIEW_SPECTRUM, "Spectrum, no gradient")
    ax_s.text(
        0.03,
        0.95,
        "one line at 0 Hz\n303 water spins",
        transform=ax_s.transAxes,
        ha="left",
        va="top",
        fontsize=8,
        color=MUTED,
    )
    _polish(ax_s)

    x_cm = np.asarray(projection["x_m"]) * 100.0
    proj_mag = np.asarray(projection["magnitude"])
    ax_p.plot(x_cm, proj_mag, color=INK, lw=1.15)
    ax_p.plot(x_cm, proj_mag, ls="none", marker="o", ms=2.4, color=INK)
    ymax_p = float(np.max(proj_mag))
    for row in projection["regions"]:
        color = REGION_COLOR[row["name"]]
        hx, _hy = half_extents_m(next(region for region in volume_regions() if region.name == row["name"]))
        ax_p.axvspan(
            (row["x_m"] - hx) * 100.0,
            (row["x_m"] + hx) * 100.0,
            color=color,
            alpha=0.12,
            zorder=0,
        )
        ax_p.axvline(row["x_m"] * 100.0, color=color, lw=1.0, ls="--")
        ax_p.text(
            row["x_m"] * 100.0,
            ymax_p * 1.02,
            row["name"],
            color=color,
            fontsize=8,
            ha="center",
            va="bottom",
        )
    ax_p.set_xlim(-8.0, 8.0)
    ax_p.set_ylim(0.0, ymax_p * 1.28)
    ax_p.set_xlabel("x (cm), frequency encode")
    ax_p.set_ylabel("|FFT(ADC)|")
    _title(ax_p, VIEW_PROJECTION, "1D projection, Gx only")
    _polish(ax_p)

    ax_i.set_facecolor(PALE)
    _image_panel(
        ax_i,
        plane["magnitude"],
        plane["x_m"],
        plane["y_m"],
        vmin=0.0,
        vmax=vmax,
        fov_x_cm=16.0,
        fov_y_cm=16.0,
        draw_fov=True,
    )
    for record in occupied:
        _outline(ax_i, record, REGION_COLOR[record["name"]])
    ax_i.text(-5.0, -4.8, "disk", color=REGION_COLOR["disk"], fontsize=8, ha="center",
              bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.92))
    ax_i.text(6.6, 1.5, "ellipse", color=REGION_COLOR["ellipse"], fontsize=8, ha="left", va="center",
              bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.92))
    ax_i.text(-2.8, 6.0, "bar", color=REGION_COLOR["bar"], fontsize=8, ha="right", va="center",
              bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.92))
    ax_i.set_xlim(-8.6, 8.6)
    ax_i.set_ylim(-8.6, 8.6)
    ax_i.set_xlabel("x (cm)")
    ax_i.set_ylabel("y (cm)")
    _title(ax_i, VIEW_IMAGE_2D, "2D image, z is not resolved")
    _polish(ax_i)

    for index, record in enumerate(occupied):
        ax = fig.add_subplot(right[0, index])
        ax.set_facecolor(PALE)
        _image_panel(
            ax,
            volume["magnitude"][int(record["partition_index"])] / scale,
            volume["x_m"],
            volume["y_m"],
            vmin=0.0,
            vmax=vmax,
            fov_x_cm=16.0,
            fov_y_cm=16.0,
            draw_fov=False,
        )
        _outline(ax, record, REGION_COLOR[record["name"]])
        z_label = _cm(float(record["partition_z_m"]))
        _title(
            ax,
            VIEW_PARTITIONS,
            f"{record['name']}, {z_label} cm",
            size=8,
            color=REGION_COLOR[record["name"]],
        )
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color(REGION_COLOR[record["name"]])
            spine.set_linewidth(1.1)
    _suptitle(
        fig,
        f"{TITLE_ZH}\nOne list of spins. Four acquisitions. The colors mark the same three shapes.",
        size=13,
    )
    fig.savefig(path, dpi=160)
    plt.close(fig)


def render_f2_object(path: Path, bundle: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    spins = shared_spins()
    g_mt = float(bundle["projection"]["meta"]["g_abs_mT_per_m"])

    plt.close("all")
    fig = plt.figure(figsize=(12.2, 6.5), dpi=160, layout="constrained")
    grid = fig.add_gridspec(1, 2, width_ratios=[1.15, 0.95])
    ax = fig.add_subplot(grid[0, 0])
    note = fig.add_subplot(grid[0, 1])
    ax.set_facecolor(PALE)
    _draw_fov(ax)
    for region in volume_regions():
        color = REGION_COLOR[region.name]
        ax.add_patch(_shape_patch(region, facecolor=color, edgecolor=color, alpha=0.18, lw=1.2, zorder=3))
    for spin in spins:
        color = REGION_COLOR[
            "disk" if abs(spin.z_m + 0.04) < 1e-12 else "ellipse" if abs(spin.z_m) < 1e-12 else "bar"
        ]
        ax.plot(spin.x_m * 100.0, spin.y_m * 100.0, ls="none", marker="o", ms=2.6, color=color, zorder=4)
    labels = {
        "disk": (-5.0, -4.6, "disk\nz = −4.0 cm"),
        "ellipse": (6.55, 1.5, "ellipse\nz = 0"),
        "bar": (3.55, 6.0, "bar\nz = +4.0 cm"),
    }
    for name, (x_cm, y_cm, text) in labels.items():
        ax.text(
            x_cm,
            y_cm,
            text,
            color=REGION_COLOR[name],
            fontsize=8,
            ha="left" if name != "disk" else "center",
            va="center",
            zorder=5,
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.94),
        )
    ax.set_xlim(-9.2, 9.6)
    ax.set_ylim(-9.0, 9.0)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x (cm)")
    ax.set_ylabel("y (cm)")
    _title(ax, "物体", "The object, 303 isochromats")
    _polish(ax)

    note.set_xlim(0.0, 1.0)
    note.set_ylim(0.0, 1.0)
    note.axis("off")
    note.add_patch(
        FancyBboxPatch(
            (0.02, 0.03),
            0.96,
            0.94,
            boxstyle="round,pad=0.012,rounding_size=0.02",
            facecolor=PALE,
            edgecolor="#e4e0da",
            lw=0.8,
            mutation_aspect=0.8,
            transform=note.transAxes,
        )
    )
    pd_sum = bundle["pd_sum"]
    text = (
        "Held fixed\n"
        f"{bundle['n_isochromats']} isochromats,  PD sum {pd_sum:.2f}\n"
        "B0 = 3.0 T\n"
        "γ/(2π) = 42.576 MHz/T\n"
        "water 4.70 ppm = 0 Hz\n"
        "T2 = 150 ms,  90° flip,  seed 42\n"
        "\n"
        f"{VIEW_SPECTRUM}\n"
        "no gradient\n"
        "N = 512,  dwell 0.5 ms,  SW ±1000 Hz\n"
        "\n"
        f"{VIEW_PROJECTION}   {VIEW_IMAGE_2D}   {VIEW_PARTITIONS}\n"
        "one readout\n"
        f"|Gx| = {g_mt:.4f} mT/m\n"
        "N = 32,  dwell 20 µs,  FOV 16 cm\n"
        "pixel 5.0 mm\n"
        "2D adds ky.  3D adds ky and kz.\n"
        "\n"
        "ADC means sampled signal points."
    )
    face = _cjk(9) or FontProperties(family="DejaVu Sans", size=9)
    note.text(0.07, 0.94, text, ha="left", va="top", color=INK, linespacing=1.45, fontproperties=face)
    _suptitle(fig, TITLE_ZH, size=13)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def render_f3_spectrum(path: Path, bundle: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    spectrum = bundle["spectrum"]
    time_ms = np.asarray(spectrum["time_s"]) * 1e3
    signal = np.asarray(spectrum["signal"])
    freq = np.asarray(spectrum["freq_hz"])
    mag = np.asarray(spectrum["magnitude"])

    plt.close("all")
    fig = plt.figure(figsize=(11.6, 7.0), dpi=160, layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=[1.05, 0.9])
    ax_t = fig.add_subplot(grid[:, 0])
    ax_f = fig.add_subplot(grid[0, 1])
    ax_z = fig.add_subplot(grid[1, 1])
    ax_t.axhline(0.0, color="#d0d0d0", lw=0.7, zorder=0)
    ax_t.plot(time_ms, np.real(signal), color=BLUE, lw=1.15, label="real")
    ax_t.plot(time_ms, np.imag(signal), color=RED, lw=1.0, label="imaginary")
    ax_t.plot(time_ms, np.abs(signal), color=INK, lw=1.05, ls="--", label="magnitude")
    ax_t.set_xlim(float(time_ms[0]), float(time_ms[-1]))
    ax_t.set_xlabel("Time after the RF center (ms)")
    ax_t.set_ylabel("ADC")
    _title(ax_t, VIEW_SPECTRUM, "No gradient. One real decay.")
    ax_t.legend(frameon=False, ncol=1, loc="upper right")
    _polish(ax_t)

    ax_f.plot(freq, mag, color=INK, lw=1.1)
    ax_f.axvline(0.0, color=BLUE, lw=0.8, ls="--")
    ax_f.set_xlim(-1000.0, 1000.0)
    ax_f.set_ylim(0.0, float(mag.max()) * 1.22)
    ax_f.set_xlabel("Frequency (Hz)")
    ax_f.set_ylabel("|FFT(ADC)|")
    _title(ax_f, VIEW_SPECTRUM, "The line is at 0 Hz")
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

    lo = float(spectrum["above_1_percent_min_hz"])
    hi = float(spectrum["above_1_percent_max_hz"])
    ax_z.axvspan(lo, hi, color=BLUE, alpha=0.10, zorder=0)
    ax_z.plot(freq, mag, color=INK, lw=1.15)
    ax_z.axvline(0.0, color=BLUE, lw=0.8, ls="--")
    ax_z.set_xlim(-180.0, 180.0)
    ax_z.set_ylim(0.0, float(mag.max()) * 1.12)
    ax_z.set_xlabel("Frequency (Hz)")
    ax_z.set_ylabel("|FFT(ADC)|")
    ax_z.set_title("Skirts of that one line", fontsize=10)
    ax_z.text(
        0.03,
        0.95,
        "shaded: bins above 1% of the peak",
        transform=ax_z.transAxes,
        ha="left",
        va="top",
        fontsize=8,
        color=MUTED,
    )
    _polish(ax_z)
    _suptitle(fig, f"{VIEW_SPECTRUM}\nSame spins, gradients off", size=12)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def render_f4_projection(path: Path, bundle: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    projection = bundle["projection"]
    x_cm = np.asarray(projection["x_m"]) * 100.0
    magnitude = np.asarray(projection["magnitude"])

    plt.close("all")
    fig, ax = plt.subplots(figsize=(11.2, 5.0), dpi=160, layout="constrained")
    ax.plot(x_cm, magnitude, color=INK, lw=1.25, zorder=3, label="projection")
    ax.plot(x_cm, magnitude, ls="none", marker="o", ms=3.2, color=INK, zorder=4)
    ymax = float(magnitude.max())
    for row in projection["regions"]:
        region = next(item for item in volume_regions() if item.name == row["name"])
        color = REGION_COLOR[row["name"]]
        hx, _hy = half_extents_m(region)
        ax.axvspan((row["x_m"] - hx) * 100.0, (row["x_m"] + hx) * 100.0, color=color, alpha=0.14, zorder=0)
        ax.axvline(row["x_m"] * 100.0, color=color, lw=1.05, ls="--", zorder=2)
        ax.text(
            row["x_m"] * 100.0,
            ymax * 1.04,
            f"{row['name']}\n{_cm(row['x_m'])} cm",
            color=color,
            fontsize=8,
            ha="center",
            va="bottom",
        )
    ax.set_xlim(-8.0, 8.0)
    ax.set_ylim(0.0, ymax * 1.32)
    ax.set_xlabel("x (cm)")
    ax.set_ylabel("|FFT(ADC)|")
    _title(ax, VIEW_PROJECTION, "Gx only. Dashed lines are the prescribed x centers.")
    _polish(ax)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def render_f5_images(path: Path, bundle: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    plane = bundle["plane"]
    volume = bundle["volume"]
    scale = float(N_PARTITION)
    vmax = float(max(np.max(plane["magnitude"]), np.max(volume["magnitude"]) / scale))
    by_index = {int(row["partition_index"]): row for row in volume["regions"]}
    z_m = np.asarray(volume["z_m"])

    plt.close("all")
    fig = plt.figure(figsize=(12.8, 8.4), dpi=160, layout="constrained")
    grid = fig.add_gridspec(2, 1, height_ratios=[1.2, 1.0])
    top = grid[0].subgridspec(1, 2, width_ratios=[1.15, 0.85])
    ax = fig.add_subplot(top[0, 0])
    note = fig.add_subplot(top[0, 1])
    bottom = grid[1].subgridspec(1, N_PARTITION)
    ax.set_facecolor(PALE)
    artist = _image_panel(
        ax,
        plane["magnitude"],
        plane["x_m"],
        plane["y_m"],
        vmin=0.0,
        vmax=vmax,
        fov_x_cm=16.0,
        fov_y_cm=16.0,
        draw_fov=True,
    )
    for record in _occupied(volume):
        _outline(ax, record, "white")
        _outline(ax, record, REGION_COLOR[record["name"]])
    ax.text(-5.0, -4.7, "disk", color=REGION_COLOR["disk"], fontsize=8, ha="center",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.92))
    ax.text(6.7, 1.5, "ellipse", color=REGION_COLOR["ellipse"], fontsize=8, ha="left", va="center",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.92))
    ax.text(-2.8, 6.0, "bar", color=REGION_COLOR["bar"], fontsize=8, ha="right", va="center",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.92))
    ax.set_xlim(-8.6, 8.6)
    ax.set_ylim(-8.6, 8.6)
    ax.set_xlabel("x (cm), frequency encode")
    ax.set_ylabel("y (cm), phase encode")
    _title(ax, VIEW_IMAGE_2D, "ky is on. z is not resolved.")
    _polish(ax)
    fig.colorbar(artist, ax=ax, fraction=0.046, pad=0.02, label=r"|FFT|    (partitions / $N_z$)")
    note.set_xlim(0.0, 1.0)
    note.set_ylim(0.0, 1.0)
    note.axis("off")
    lines = [f"{VIEW_PARTITIONS}", "Δz = 2.0 cm", ""]
    for record in _occupied(volume):
        lines.append(f"{record['name']}    {_cm(float(record['partition_z_m']))} cm")
    lines.extend(["", "Empty panels have no water.", "Displayed magnitude / Nz"])
    face = _cjk(11) or FontProperties(family="DejaVu Sans", size=11)
    note.text(0.08, 0.72, "\n".join(lines), ha="left", va="center", color=INK, linespacing=1.55, fontproperties=face)

    for index in range(N_PARTITION):
        panel = fig.add_subplot(bottom[0, index])
        panel.set_facecolor(PALE)
        _image_panel(
            panel,
            volume["magnitude"][index] / scale,
            volume["x_m"],
            volume["y_m"],
            vmin=0.0,
            vmax=vmax,
            fov_x_cm=16.0,
            fov_y_cm=16.0,
            draw_fov=False,
        )
        record = by_index.get(index)
        z_label = _cm(float(z_m[index]))
        if record:
            _outline(panel, record, REGION_COLOR[record["name"]])
            panel.set_title(
                f"{z_label} cm\n{record['name']}",
                fontsize=8,
                color=REGION_COLOR[record["name"]],
            )
        else:
            panel.set_title(f"{z_label} cm", fontsize=8, color=MUTED)
        panel.set_xticks([])
        panel.set_yticks([])
        for spine in panel.spines.values():
            spine.set_color(REGION_COLOR[record["name"]] if record else "#d9d9d9")
            spine.set_linewidth(1.15 if record else 0.4)
    _suptitle(fig, f"{VIEW_IMAGE_2D}    {VIEW_PARTITIONS}", size=13)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _region_public(region: WaterRegion) -> dict:
    z_m = float(SLAB_Z_M[region.name])
    return {
        "name": region.name,
        "kind": region.kind,
        "x_m": float(region.x_m),
        "y_m": float(region.y_m),
        "z_m": z_m,
        "x_cm": float(region.x_m) * 100.0,
        "y_cm": float(region.y_m) * 100.0,
        "z_cm": z_m * 100.0,
        "PD": float(region.pd),
        "T2_s": float(region.t2_s),
        "T1_s": float(region.t1_s),
        "n_isochromats": len(
            [spin for spin in shared_spins() if abs(float(spin.z_m) - z_m) < 1e-12]
        ),
        "radius_m": float(region.radius_m),
        "semi_x_m": float(region.semi_x_m),
        "semi_y_m": float(region.semi_y_m),
        "width_m": float(region.width_m),
        "height_m": float(region.height_m),
    }


def teaching_document(bundle: dict) -> dict:
    spectrum = bundle["spectrum"]
    projection = bundle["projection"]
    plane = bundle["plane"]
    volume = bundle["volume"]
    meta = projection["meta"]
    return {
        "method": "shared_water_spins_spectrum_projection_image",
        "scope": SCOPE,
        "title_zh": TITLE_ZH,
        "seed": int(bundle["seed"]),
        "packages": bundle["versions"],
        "parameters_note": PARAMETERS_NOTE,
        "not_this_article": NOT_THIS_ARTICLE,
        "views": [VIEW_SPECTRUM, VIEW_PROJECTION, VIEW_IMAGE_2D, VIEW_PARTITIONS],
        "phantom": {
            "n_isochromats": int(bundle["n_isochromats"]),
            "pd_sum": float(bundle["pd_sum"]),
            "spins_sha256": bundle["spins_fingerprint"],
            "sample_spacing_m": SAMPLE_SPACING_M,
            "water_ppm": WATER_PPM,
            "water_Hz": 0.0,
            "T2_s": T2_S,
            "T1_s": T1_PLACEHOLDER_S,
            "regions": [_region_public(region) for region in volume_regions()],
        },
        "field": {
            "B0_T": B0_TESLA,
            "gamma_bar_Hz_per_T": GAMMA_BAR_1H_HZ_PER_T,
            "f0_Hz": F0_HZ,
            "water_ppm": WATER_PPM,
        },
        "same_across_views": {
            "spins": "one list, passed to all four simulations",
            "B0_T": B0_TESLA,
            "gamma_bar_Hz_per_T": GAMMA_BAR_1H_HZ_PER_T,
            "chemical_shift_Hz": 0.0,
            "flip_deg": 90.0,
            "T2_s": T2_S,
            "seed": int(bundle["seed"]),
        },
        "readout_shared_by_projection_2d_3d": {
            "dwell_s": DWELL_S,
            "fov_m": FOV_M,
            "n_read": N_READ,
            "g_abs_T_per_m": float(meta["g_abs_T_per_m"]),
            "g_abs_mT_per_m": float(meta["g_abs_mT_per_m"]),
            "pixel_bandwidth_hz": float(meta["pixel_bandwidth_hz"]),
            "delta_x_m": float(meta["delta_x_m"]),
            "readout_sign": READOUT_SIGN,
            "projection_g_abs_mT_per_m": float(projection["meta"]["g_abs_mT_per_m"]),
            "plane_g_abs_mT_per_m": float(plane["meta"]["g_abs_mT_per_m"]),
            "volume_g_abs_mT_per_m": float(volume["meta"]["g_abs_mT_per_m"]),
        },
        "spectrum": {
            "builder": spectrum["builder"],
            "gradients": False,
            "n_adc": spectrum["n_adc"],
            "dwell_s": spectrum["dwell_s"],
            "adc_duration_s": SET_A_ADC_DURATION_S,
            "resolution_hz": spectrum["resolution_hz"],
            "sw_hz": 0.5 / SET_A_DWELL_S,
            "peak_hz": spectrum["peak_hz"],
            "peak_magnitude": spectrum["peak_magnitude"],
            "neighbor_over_peak": spectrum["neighbor_over_peak"],
            "n_bins_above_1_percent": spectrum["n_bins_above_1_percent"],
            "above_1_percent_min_hz": spectrum["above_1_percent_min_hz"],
            "above_1_percent_max_hz": spectrum["above_1_percent_max_hz"],
            "quiet_hz": spectrum["quiet_hz"],
            "quiet_over_peak": spectrum["quiet_over_peak"],
            "pd_sum": spectrum["pd_sum"],
            "t_first_s": spectrum["t_first_s"],
            "first_sample_real": spectrum["first_sample_real"],
            "first_sample_imag": spectrum["first_sample_imag"],
            "max_abs_imag_over_abs_peak": spectrum["max_abs_imag_over_abs_peak"],
            "max_rel_error": spectrum["max_rel_error"],
            "apodization": "none",
            "zero_filling": "none",
        },
        "projection": {
            "builder": projection["builder"],
            "n_adc": N_READ,
            "ky_max_abs_per_m": projection["ky_max_abs_per_m"],
            "kz_max_abs_per_m": projection["kz_max_abs_per_m"],
            "max_rel_error": projection["max_rel_error"],
            "regions": projection["regions"],
        },
        "image_2d": {
            "builder": plane["builder"],
            "signal_shape": [N_PHASE, N_READ],
            "max_rel_error": plane["max_rel_error"],
            "delta_y_m": float(plane["meta"]["delta_y_m"]),
            "regions": plane["regions"],
            "apodization": "none",
            "zero_filling": "none",
        },
        "image_3d": {
            "builder": volume["builder"],
            "signal_shape": [N_PARTITION, N_PHASE, N_READ],
            "delta_z_m": float(volume["meta"]["delta_z_m"]),
            "n_excitations": int(volume["meta"]["n_excitations"]),
            "max_rel_error": volume["max_rel_error"],
            "z_m": [float(value) for value in volume["z_m"]],
            "regions": [
                {
                    "name": row["name"],
                    "partition_index": int(row["partition_index"]),
                    "expected_partition_index": int(row["expected_partition_index"]),
                    "partition_z_m": float(row["partition_z_m"]),
                    "x_reconstructed_m": float(row["x_reconstructed_m"]),
                    "y_reconstructed_m": float(row["y_reconstructed_m"]),
                    "energy_fraction_on_partition": float(row["energy_fraction_on_partition"]),
                }
                for row in volume["regions"]
            ],
            "apodization": "none",
            "zero_filling": "none",
            "display_scale": "partition magnitude in the figures is divided by Nz",
        },
        "x_agreement": bundle["agreement"],
        "simulation": {
            "engine": "MRzeroCore.isochromat_sim",
            "backend": "pulseq_rs",
            "exact_trajectories": True,
            "samples_onres": 1,
            "mrzero_B0_Hz": 0.0,
            "noise": "none",
            "chemical_shift": "Every isochromat is water at 4.70 ppm = 0 Hz.",
            "slice_select": False,
        },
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
        bundle = run_views(seed=seed)
        render_f1_four_views(out_dir / FIGURE_NAMES[0], bundle)
        render_f2_object(out_dir / FIGURE_NAMES[1], bundle)
        render_f3_spectrum(out_dir / FIGURE_NAMES[2], bundle)
        render_f4_projection(out_dir / FIGURE_NAMES[3], bundle)
        render_f5_images(out_dir / FIGURE_NAMES[4], bundle)
        bundle["figure_names"] = list(FIGURE_NAMES)
        write_json(out_dir / "same_spins.json", teaching_document(bundle))
        return bundle
