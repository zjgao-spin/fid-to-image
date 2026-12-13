"""Two-dimensional reconstruction of a Cartesian k-space plane.

The acquisition is the phase-encoding loop already used for that plane:
a 90° hard pulse, a ky blip, and the centered readout, repeated. MRzero-Core
``isochromat_sim`` returns the ADC matrix. The image is ``fftshift(fft2)``
of that matrix. The default has no apodization and no zero-filling, so the
image has the same shape as the acquisition.

A second and a third acquisition keep the field of view and the dwell, and
change the matrix. The pixel size is FOV/N. The unapodized point-spread
function is the Dirichlet kernel of the acquired samples. Its first null
lies one acquired pixel from the peak.

Zero-filling appends zeros and evaluates the same transform on a finer
grid. The complex value at every original pixel is unchanged. The
displayed pixel size shrinks. The null does not move, and the width of
the kernel does not become the width of a larger acquisition.
"""

from __future__ import annotations

import json
from importlib.metadata import version
from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from fid_to_image.fid_spectrum import B0_TESLA, F0_HZ, GAMMA_BAR_1H_HZ_PER_T, WATER_PPM
from fid_to_image.frequency_encoding import READOUT_SIGN
from fid_to_image.phase_encoding import (
    BLUE,
    DEMO_SEED,
    DWELL_S,
    FOV_X_M,
    FOV_Y_M,
    INK,
    MAIN_REGIONS,
    MODEL_REL_ERROR_MAX,
    RED,
    REGION_COLOR,
    T2_S,
    WaterRegion,
    _RC,
    _bin_edges,
    _draw_fov,
    _label,
    _outline,
    _polish,
    _show_bins,
    reconstruct,
    region_isochromats,
    run_phase_encode,
)

# Matrices at one field of view. 32×32 is the plane from the phase-encoding
# article. 16×16 and 64×64 change how far the acquisition reaches in k.
MATRIX_COARSE = 16
MATRIX_MAIN = 32
MATRIX_FINE = 64
# Zero-fill of the 32×32 plane onto a 64×64 display grid. The displayed
# pixel then matches the 64×64 acquisition, and the kernel does not.
ZERO_FILL_DISPLAY_FACTOR = 2
# The half-maximum of the kernel lies between acquired samples. Measure it
# on a grid finer than 0.05 mm so linear interpolation does not move it.
KERNEL_STEP_M = 5.0e-5

POINT = WaterRegion("point", "disk", 0.0, 0.0, 1.0, radius_m=1.0e-4)

SCOPE = (
    "Two-dimensional Fourier reconstruction of a Cartesian k-space plane. "
    "The plane is the phase-encoding acquisition of the water phantom "
    "(disk, ellipse, bar). The default image is the 2D FFT of that matrix, "
    "with no apodization and no zero-filling. Changing the matrix at fixed "
    "field of view changes the acquired k-space extent, the pixel size, and "
    "the point-spread function. Zero-filling only interpolates the display "
    "grid. ADC means sampled signal points, not a diffusion coefficient. "
    "No slice select, no 180°, and no chemical shift."
)

SIGN_CONVENTION = (
    "The acquisition and the FFT are those of the phase-encoding demo. "
    "MRzero applies exp(-i 2π (kx x + ky y)). The matrix is stored in "
    "acquisition order, +k first. The image is fftshift(fft2) of that "
    "matrix. x = f_fft / ((γ/2π)|Gx|) and y = ν_y · FOV_y, with ν_y = "
    "fftshift(fftfreq(Ny)). fftfreq is not reversed. No apodization."
)

RESOLUTION_FORMULA = (
    "FOV = 1/|Δk|. Acquired pixel size Δ = FOV/N_acquired. "
    "With no apodization the point-spread function is the Dirichlet "
    "kernel of the N acquired samples, and its first null is one acquired "
    "pixel from the peak. Displayed pixel size after zero-filling is "
    "FOV/N_display. Zero-filling does not move the null."
)

TITLE_ZH = "二维重建：k 空间平面怎样变成图像"

PARAMETERS_NOTE = (
    "The shape phantom, the lattice, and the 32×32 acquisition are the "
    "phase-encoding demo. The 16×16 and 64×64 acquisitions keep that "
    "field of view and that dwell, and change the matrix. The point is "
    "one extra water isochromat at the origin, used only for the "
    "point-spread function."
)


def _package_versions() -> dict[str, str]:
    return {
        "MRzeroCore": version("MRzeroCore"),
        "pypulseq": version("pypulseq"),
        "numpy": version("numpy"),
        "torch": version("torch"),
    }


def zero_fill(signal: np.ndarray, factor: int) -> np.ndarray:
    """Append zeros and leave the acquired samples in place.

    ``factor`` is an integer ≥ 1. The acquired matrix stays at the start
    of the longer array, in acquisition order. ``fftshift(fft2)`` of the
    result agrees in the complex value with ``fftshift(fft2)`` of
    ``signal`` at every original pixel. Samples between those pixels are
    the interpolated display grid.

    Placing the same acquired samples in the center of a longer
    +k-to-−k array, with zeros outside them, has the same magnitude.
    Neither operation adds a measured k-space sample.
    """
    signal = np.asarray(signal)
    if signal.ndim != 2:
        raise ValueError(f"signal must be 2D, got shape {signal.shape}")
    factor = int(factor)
    if factor < 1:
        raise ValueError(f"factor must be an integer >= 1, got {factor}")
    if factor == 1:
        return np.array(signal, copy=True)
    out = np.zeros((signal.shape[0] * factor, signal.shape[1] * factor), dtype=np.complex128)
    out[: signal.shape[0], : signal.shape[1]] = signal
    return out


def centered_k_embed(signal: np.ndarray, factor: int) -> np.ndarray:
    """Acquired +k-to-−k samples in the center, zeros at higher |k|.

    The magnitude of ``fftshift(fft2)`` matches ``zero_fill``. The complex
    phase does not: the reconstruction used for figures and for the
    interpolation check is ``zero_fill``.
    """
    signal = np.asarray(signal)
    factor = int(factor)
    if factor < 1:
        raise ValueError(f"factor must be an integer >= 1, got {factor}")
    out = np.zeros((signal.shape[0] * factor, signal.shape[1] * factor), dtype=np.complex128)
    py = (out.shape[0] - signal.shape[0]) // 2
    px = (out.shape[1] - signal.shape[1]) // 2
    out[py : py + signal.shape[0], px : px + signal.shape[1]] = signal
    return out


def dirichlet_kernel(x_m: np.ndarray, n: int, fov_m: float) -> np.ndarray:
    """Dirichlet kernel of ``n`` unapodized samples spaced by 1/``fov_m``.

    D(x) = sin(π N x / FOV) / (N sin(π x / FOV)), with D(0) = 1.
    The first null is at x = FOV/N.
    """
    n = int(n)
    fov_m = float(fov_m)
    if n < 2 or fov_m <= 0:
        raise ValueError(f"n and fov_m must be positive, got n={n}, fov={fov_m}")
    u = np.asarray(x_m, dtype=np.float64) / fov_m
    out = np.ones(u.shape, dtype=np.float64)
    nonzero = np.abs(u) > 1e-15
    uu = u[nonzero]
    denom = np.sin(np.pi * uu)
    vals = np.zeros(uu.shape, dtype=np.float64)
    ok = np.abs(denom) > 1e-14
    vals[ok] = np.sin(np.pi * n * uu[ok]) / (n * denom[ok])
    out[nonzero] = vals
    return out


def dirichlet_fwhm_m(n: int, fov_m: float) -> float:
    """Full width at half maximum of ``dirichlet_kernel``, in metres."""
    pixel_m = float(fov_m) / int(n)
    x_m = np.linspace(0.0, 0.8 * pixel_m, 20001)
    values = np.abs(dirichlet_kernel(x_m, n, fov_m))
    below = np.flatnonzero(values < 0.5)
    if below.size == 0 or below[0] == 0:
        raise RuntimeError("Dirichlet kernel did not cross half maximum")
    i = int(below[0])
    t = (0.5 - values[i - 1]) / (values[i] - values[i - 1])
    return float(2.0 * (x_m[i - 1] + t * (x_m[i] - x_m[i - 1])))


def _axis_step(axis_m: np.ndarray) -> float:
    step = np.diff(np.asarray(axis_m, dtype=np.float64))
    if step.size == 0 or float(np.max(np.abs(step - step[0]))) > 1e-9:
        raise RuntimeError("reconstruction axis is not uniform")
    return float(step[0])


def _half_crossing(axis_m: np.ndarray, profile: np.ndarray, i0: int, step: int) -> float:
    half = 0.5 * float(profile[i0])
    i = int(i0)
    while 0 <= i + step < len(profile):
        a = float(profile[i])
        b = float(profile[i + step])
        if (a - half) * (b - half) <= 0.0 and a != b:
            t = (half - a) / (b - a)
            return float(axis_m[i] + t * (axis_m[i + step] - axis_m[i]))
        i += step
    raise RuntimeError("half-maximum crossing not found")


def _minimum_near(axis_m: np.ndarray, profile: np.ndarray, i0: int, pixel_m: float, side: float) -> tuple[float, float]:
    """Location and relative level of the first null on one side of the peak."""
    axis_m = np.asarray(axis_m, dtype=np.float64)
    profile = np.asarray(profile, dtype=np.float64)
    dist = side * (axis_m - float(axis_m[i0]))
    window = (dist > 0.25 * float(pixel_m)) & (dist < 1.75 * float(pixel_m))
    if not np.any(window):
        raise RuntimeError("no samples in the first-null window")
    index = np.flatnonzero(window)[int(np.argmin(profile[window]))]
    return float(axis_m[index]), float(profile[index] / profile[i0])


def lobe_metrics(axis_m: np.ndarray, profile: np.ndarray, *, pixel_m: float) -> dict:
    """FWHM and first-null locations of a magnitude line through the peak."""
    axis_m = np.asarray(axis_m, dtype=np.float64)
    profile = np.abs(np.asarray(profile, dtype=np.float64))
    i0 = int(np.argmax(profile))
    if profile[i0] <= 0.0:
        raise RuntimeError("profile peak is zero")
    left = _half_crossing(axis_m, profile, i0, -1)
    right = _half_crossing(axis_m, profile, i0, +1)
    null_neg, level_neg = _minimum_near(axis_m, profile, i0, pixel_m, -1.0)
    null_pos, level_pos = _minimum_near(axis_m, profile, i0, pixel_m, +1.0)
    return {
        "peak_m": float(axis_m[i0]),
        "fwhm_m": float(right - left),
        "null_neg_m": null_neg,
        "null_pos_m": null_pos,
        "null_neg_level": level_neg,
        "null_pos_level": level_pos,
    }


def _reconstruct_filled(result: dict, factor: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    meta = result["meta"]
    filled = zero_fill(result["signal"], factor)
    return reconstruct(
        filled,
        dwell_s=float(meta["dwell_s"]),
        g_abs_t_per_m=float(meta["g_abs_T_per_m"]),
        fov_y_m=float(meta["fov_y_m"]),
    )


def interpolation_error(result: dict, factor: int) -> dict:
    """Complex and magnitude disagreement at the original pixel centers."""
    x_m, y_m, image = _reconstruct_filled(result, factor)
    native = np.asarray(result["image"])
    sampled = image[::factor, ::factor]
    if sampled.shape != native.shape:
        raise RuntimeError(f"zero-fill stride shape {sampled.shape} left {native.shape}")
    peak = float(np.max(np.abs(native)))
    # The fine axis must land on the native axis. Stride 0 is the same corner.
    if abs(float(x_m[0]) - float(result["x_m"][0])) > 1e-9:
        raise RuntimeError("zero-fill x axis does not start on the native axis")
    if abs(float(y_m[0]) - float(result["y_m"][0])) > 1e-9:
        raise RuntimeError("zero-fill y axis does not start on the native axis")
    return {
        "factor": int(factor),
        "display_matrix": [int(image.shape[0]), int(image.shape[1])],
        "display_pixel_m": _axis_step(x_m),
        "complex_max_rel_error": float(np.max(np.abs(sampled - native)) / peak),
        "magnitude_max_rel_error": float(np.max(np.abs(np.abs(sampled) - np.abs(native))) / peak),
    }


def kernel_profile(result: dict, factor: int) -> dict:
    """Fine profile of one acquisition through the peak, along x and along y."""
    x_m, y_m, image = _reconstruct_filled(result, factor)
    magnitude = np.abs(image)
    iy, ix = np.unravel_index(int(np.argmax(magnitude)), magnitude.shape)
    pixel_m = float(result["meta"]["delta_y_m"])
    along_y = lobe_metrics(y_m, magnitude[:, ix], pixel_m=pixel_m)
    along_x = lobe_metrics(x_m, magnitude[iy, :], pixel_m=float(result["meta"]["delta_x_m"]))
    return {
        "factor": int(factor),
        "x_m": x_m,
        "y_m": y_m,
        "image": image,
        "magnitude": magnitude,
        "peak_index": (int(iy), int(ix)),
        "y": along_y,
        "x": along_x,
        "profile_y": magnitude[:, ix],
        "profile_x": magnitude[iy, :],
    }


def _acquire(n: int, regions: Sequence[WaterRegion], seed: int) -> dict:
    result = run_phase_encode(
        seed=int(seed),
        regions=tuple(regions),
        n_read=int(n),
        n_phase=int(n),
        dwell_s=DWELL_S,
        fov_x_m=FOV_X_M,
        fov_y_m=FOV_Y_M,
    )
    if result["max_rel_error"] > MODEL_REL_ERROR_MAX:
        raise RuntimeError(
            f"N={n} model relative error {result['max_rel_error']} exceeds {MODEL_REL_ERROR_MAX}"
        )
    return result


def _measured_k_step(result: dict) -> dict:
    kx = np.asarray(result["kx_adc_per_m"][0], dtype=np.float64)
    ky = np.asarray(result["ky_line_per_m"], dtype=np.float64)
    return {
        "delta_kx_per_m": float(np.mean(np.diff(kx))),
        "delta_ky_per_m": float(np.mean(np.diff(ky))),
        "kx_first_per_m": float(kx[0]),
        "kx_last_per_m": float(kx[-1]),
        "ky_first_per_m": float(ky[0]),
        "ky_last_per_m": float(ky[-1]),
    }


def _matrix_record(result: dict) -> dict:
    meta = result["meta"]
    n = int(meta["n_read"])
    k_step = _measured_k_step(result)
    return {
        "n_read": n,
        "n_phase": int(meta["n_phase"]),
        "fov_x_m": float(meta["fov_x_m"]),
        "fov_y_m": float(meta["fov_y_m"]),
        "dwell_s": float(meta["dwell_s"]),
        "bandwidth_hz": float(meta["bandwidth_hz"]),
        "pixel_bandwidth_hz": float(meta["pixel_bandwidth_hz"]),
        "delta_x_m": float(meta["delta_x_m"]),
        "delta_y_m": float(meta["delta_y_m"]),
        "reconstructed_pixel_x_m": _axis_step(result["x_m"]),
        "reconstructed_pixel_y_m": _axis_step(result["y_m"]),
        "g_abs_T_per_m": float(meta["g_abs_T_per_m"]),
        "g_abs_mT_per_m": float(meta["g_abs_mT_per_m"]),
        "image_shape": [int(result["image"].shape[0]), int(result["image"].shape[1])],
        "signal_shape": [int(result["signal"].shape[0]), int(result["signal"].shape[1])],
        "apodization": "none",
        "zero_filling": "none",
        "k_coverage_per_m": float(n) / float(meta["fov_x_m"]),
        "ky_first_per_m": float(meta["ky_first_per_m"]),
        "ky_last_per_m": float(meta["ky_last_per_m"]),
        "played_delta_kx_per_m": k_step["delta_kx_per_m"],
        "played_delta_ky_per_m": k_step["delta_ky_per_m"],
        "played_ky_first_per_m": k_step["ky_first_per_m"],
        "played_kx_first_per_m": k_step["kx_first_per_m"],
        "max_rel_model_error": float(result["max_rel_error"]),
        "n_isochromats": int(result["n_isochromats"]),
        "regions": result["regions"],
    }


def _lobe_record(lobe: dict) -> dict:
    return {
        "peak_m": lobe["peak_m"],
        "fwhm_m": lobe["fwhm_m"],
        "null_neg_m": lobe["null_neg_m"],
        "null_pos_m": lobe["null_pos_m"],
        "null_neg_level": lobe["null_neg_level"],
        "null_pos_level": lobe["null_pos_level"],
    }


def kernel_factor(n: int) -> int:
    """Zero-fill factor that samples the kernel at about ``KERNEL_STEP_M``."""
    pixel_m = FOV_Y_M / int(n)
    factor = int(np.ceil(pixel_m / KERNEL_STEP_M))
    power = 1
    while power < factor:
        power *= 2
    return power


def _point_record(result: dict) -> dict:
    n = int(result["meta"]["n_read"])
    fine_factor = kernel_factor(n)
    fine = kernel_profile(result, fine_factor)
    identity = interpolation_error(result, fine_factor)
    predicted = dirichlet_fwhm_m(n, float(result["meta"]["fov_y_m"]))
    y_m = fine["y_m"]
    profile = np.abs(fine["profile_y"])
    profile = profile / profile[int(np.argmax(profile))]
    predicted_profile = np.abs(dirichlet_kernel(y_m, n, float(result["meta"]["fov_y_m"])))
    record = {
        "n": n,
        "n_isochromats": int(result["n_isochromats"]),
        "acquired_pixel_m": float(result["meta"]["delta_y_m"]),
        "k_coverage_per_m": float(n) / float(result["meta"]["fov_y_m"]),
        "ky_first_per_m": float(result["meta"]["ky_first_per_m"]),
        "predicted_fwhm_m": predicted,
        "dirichlet_max_abs_error_y": float(np.max(np.abs(profile - predicted_profile))),
        "kernel_factor": fine_factor,
        "y": _lobe_record(fine["y"]),
        "x": _lobe_record(fine["x"]),
        "interpolation": identity,
    }
    if n == MATRIX_MAIN:
        shown = kernel_profile(result, ZERO_FILL_DISPLAY_FACTOR)
        record["display_factor"] = ZERO_FILL_DISPLAY_FACTOR
        record["display_interpolation"] = interpolation_error(result, ZERO_FILL_DISPLAY_FACTOR)
        record["display_pixel_m"] = _axis_step(shown["x_m"])
        # The factor-2 grid still has a sample at the acquired-pixel null.
        # Its linearly interpolated half-maximum is not the kernel width:
        # that width is the fine-grid FWHM already stored on ``y``.
        record["display_null_pos_m"] = shown["y"]["null_pos_m"]
        record["display_null_pos_level"] = shown["y"]["null_pos_level"]
        # Amplitude of the wide kernel halfway to its null, where the
        # 64-sample kernel already has its null.
        half_pixel = 0.5 * float(result["meta"]["delta_y_m"])
        index = int(np.argmin(np.abs(shown["y_m"] - half_pixel)))
        peak = float(shown["magnitude"][shown["peak_index"]])
        record["display_level_at_half_pixel"] = float(shown["profile_y"][index] / peak)
        record["display_level_position_m"] = float(shown["y_m"][index])
    return record


def _minus(text: str) -> str:
    return str(text).replace("-", "−")


def _mm(x_m: float, digits: int = 1) -> str:
    return f"{float(x_m) * 1e3:.{digits}f}"


def render_f1_transform(path: Path, result: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    signal = np.asarray(result["signal"])
    meta = result["meta"]
    kx = np.asarray(result["kx_adc_per_m"][0], dtype=np.float64)
    ky = np.asarray(result["ky_line_per_m"], dtype=np.float64)
    hybrid = np.fft.fftshift(np.fft.fft(signal, axis=1), axes=1)
    image = np.fft.fftshift(np.fft.fft2(signal))
    if not np.allclose(image, result["image"]):
        raise RuntimeError("figure FFT left the reconstruction used for the numbers")

    kx_low, kx_high = _bin_edges(kx)
    ky_low, ky_high = _bin_edges(ky)
    x_cm = np.asarray(result["x_m"]) * 100.0
    y_cm = np.asarray(result["y_m"]) * 100.0
    x_low, x_high = _bin_edges(x_cm)
    y_low, y_high = _bin_edges(y_cm)
    delta_mm = float(meta["delta_x_m"]) * 1e3
    delta_k = float(meta["delta_ky_per_m"])

    k_display = np.sqrt(np.abs(signal))[::-1, ::-1]
    hybrid_display = np.abs(hybrid)[::-1, :]
    cmap = plt.cm.magma.copy()
    plt.close("all")
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 4.7), dpi=160, layout="constrained")

    ax = axes[0]
    ax.set_facecolor("#f6f6f4")
    artist = _show_bins(
        ax,
        k_display,
        [kx_low, kx_high, ky_low, ky_high],
        cmap=cmap,
        vmin=0.0,
        vmax=float(np.max(k_display)),
    )
    ax.set_xlim(kx_low, kx_high)
    ax.set_ylim(ky_low, ky_high)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(r"$k_x$ (1/m)")
    ax.set_ylabel(r"$k_y$ (1/m)")
    ax.set_title("k-space")
    ax.text(
        0.04,
        0.04,
        _minus(f"Δk = {delta_k:+.2f} 1/m\n32×32 samples\nsquare-root scale, display only"),
        transform=ax.transAxes,
        fontsize=8,
        color=INK,
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#e2e2e2", lw=0.4, alpha=0.96),
    )
    fig.colorbar(artist, ax=ax, fraction=0.046, pad=0.03, label=r"|ADC|$^{1/2}$")
    _polish(ax)

    ax = axes[1]
    ax.set_facecolor("#f6f6f4")
    artist = _show_bins(
        ax,
        hybrid_display,
        [x_low, x_high, ky_low, ky_high],
        cmap=cmap,
        vmin=0.0,
        vmax=float(np.max(hybrid_display)),
    )
    ax.set_xlim(x_low, x_high)
    ax.set_ylim(ky_low, ky_high)
    ax.set_box_aspect(1)
    ax.set_xlabel("x (cm)")
    ax.set_ylabel(r"$k_y$ (1/m)")
    ax.set_title("FFT along the readout")
    ax.text(
        0.04,
        0.04,
        "x is position\nky is still the line",
        transform=ax.transAxes,
        fontsize=8,
        color=INK,
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#e2e2e2", lw=0.4, alpha=0.96),
    )
    fig.colorbar(artist, ax=ax, fraction=0.046, pad=0.03, label="|FFT along x|")
    _polish(ax)

    ax = axes[2]
    ax.set_facecolor("#f4f4f2")
    artist = _show_bins(
        ax,
        result["magnitude"],
        [x_low, x_high, y_low, y_high],
        cmap=cmap,
        vmin=0.0,
        vmax=float(np.max(result["magnitude"])),
    )
    _draw_fov(ax, float(meta["fov_x_m"]) * 100.0, float(meta["fov_y_m"]) * 100.0)
    for region in result["regions"]:
        _outline(ax, region, float(region["y_m"]))
    _label(ax, -5.0, -4.7, "disk", REGION_COLOR["disk"])
    _label(ax, 4.0, 4.15, "ellipse", REGION_COLOR["ellipse"])
    _label(ax, 3.7, 6.0, "bar", REGION_COLOR["bar"], ha="left")
    ax.set_xlim(-8.7, 8.7)
    ax.set_ylim(-8.7, 8.7)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x (cm)")
    ax.set_ylabel("y (cm)")
    ax.set_title("FFT along both axes")
    ax.text(
        0.04,
        0.04,
        f"32×32 image\nΔx = Δy = {delta_mm:.1f} mm\nno apodization, no zero-fill",
        transform=ax.transAxes,
        fontsize=8,
        color=INK,
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#e2e2e2", lw=0.4, alpha=0.96),
    )
    fig.colorbar(artist, ax=ax, fraction=0.046, pad=0.03, label="|FFT|")
    _polish(ax)

    fig.suptitle(
        "F1  The k-space plane becomes an image\n"
        "image = fftshift(fft2) of the 32×32 ADC matrix.  No apodization.  No zero-fill.",
        fontsize=12,
    )
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _show_acquired_kspace(ax, result: dict, vmin: float, vmax: float):
    kx = np.asarray(result["kx_adc_per_m"][0], dtype=np.float64)
    ky = np.asarray(result["ky_line_per_m"], dtype=np.float64)
    shown = np.sqrt(np.abs(result["signal"]))[::-1, ::-1]
    kx_low, kx_high = _bin_edges(kx)
    ky_low, ky_high = _bin_edges(ky)
    ax.set_facecolor("#f6f6f4")
    artist = _show_bins(
        ax,
        shown,
        [kx_low, kx_high, ky_low, ky_high],
        cmap="magma",
        vmin=vmin,
        vmax=vmax,
    )
    ax.add_patch(
        Rectangle(
            (kx_low, ky_low),
            kx_high - kx_low,
            ky_high - ky_low,
            fill=False,
            ec=INK,
            lw=0.7,
            zorder=4,
        )
    )
    pad_x = 0.08 * (kx_high - kx_low)
    pad_y = 0.08 * (ky_high - ky_low)
    ax.set_xlim(kx_low - pad_x, kx_high + pad_x)
    ax.set_ylim(ky_low - pad_y, ky_high + pad_y)
    ax.set_aspect("equal", adjustable="box")
    return artist


def _pixel_bracket(ax, delta_cm: float) -> None:
    x0, y0 = -7.15, -7.35
    ax.plot([x0, x0 + delta_cm], [y0, y0], color=INK, lw=1.15, solid_capstyle="butt", zorder=6)
    ax.plot([x0, x0], [y0 - 0.18, y0 + 0.18], color=INK, lw=1.0, zorder=6)
    ax.plot(
        [x0 + delta_cm, x0 + delta_cm],
        [y0 - 0.18, y0 + 0.18],
        color=INK,
        lw=1.0,
        zorder=6,
    )
    ax.text(
        x0 + delta_cm + 0.18,
        y0,
        f"{delta_cm * 10:.1f} mm",
        color=INK,
        fontsize=7.5,
        ha="left",
        va="center",
        zorder=7,
        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="#e2e2e2", lw=0.4, alpha=0.96),
    )


def render_f2_matrix(path: Path, runs: Sequence[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    k_max = max(float(np.max(np.sqrt(np.abs(result["signal"])))) for result in runs)
    image_max = max(float(np.max(result["magnitude"])) for result in runs)
    plt.close("all")
    fig, axes = plt.subplots(
        2,
        3,
        figsize=(12.5, 8.15),
        dpi=160,
        layout="constrained",
        gridspec_kw={"height_ratios": [1.0, 1.12]},
    )
    k_artist = None
    image_artist = None
    for ax_k, ax_i, result in zip(axes[0], axes[1], runs):
        meta = result["meta"]
        n = int(meta["n_read"])
        delta_mm = float(meta["delta_x_m"]) * 1e3
        ky_first = float(meta["ky_first_per_m"])
        k_artist = _show_acquired_kspace(ax_k, result, 0.0, k_max)
        ax_k.set_title(f"{n}×{n}   |k| to {ky_first:.3f} 1/m")
        ax_k.set_xlabel(r"$k_x$ (1/m)")
        _polish(ax_k)

        x_cm = np.asarray(result["x_m"]) * 100.0
        y_cm = np.asarray(result["y_m"]) * 100.0
        x_low, x_high = _bin_edges(x_cm)
        y_low, y_high = _bin_edges(y_cm)
        ax_i.set_facecolor("#f4f4f2")
        image_artist = _show_bins(
            ax_i,
            result["magnitude"],
            [x_low, x_high, y_low, y_high],
            cmap="magma",
            vmin=0.0,
            vmax=image_max,
        )
        _draw_fov(ax_i, float(meta["fov_x_m"]) * 100.0, float(meta["fov_y_m"]) * 100.0)
        for region in result["regions"]:
            _outline(ax_i, region, float(region["y_m"]))
        _pixel_bracket(ax_i, float(meta["delta_x_m"]) * 100.0)
        _label(ax_i, -5.0, -4.7, "disk", REGION_COLOR["disk"])
        _label(ax_i, 4.0, 4.15, "ellipse", REGION_COLOR["ellipse"])
        _label(ax_i, 3.7, 6.0, "bar", REGION_COLOR["bar"], ha="left")
        ax_i.set_xlim(-8.7, 8.7)
        ax_i.set_ylim(-8.7, 8.7)
        ax_i.set_aspect("equal", adjustable="box")
        ax_i.set_title(f"Δx = Δy = {delta_mm:.1f} mm")
        ax_i.set_xlabel("x (cm)")
        _polish(ax_i)
    axes[0, 0].set_ylabel(r"$k_y$ (1/m)")
    axes[1, 0].set_ylabel("y (cm)")
    fig.colorbar(k_artist, ax=axes[0].tolist(), fraction=0.046, pad=0.02, label=r"|ADC|$^{1/2}$")
    fig.colorbar(image_artist, ax=axes[1].tolist(), fraction=0.046, pad=0.02, label="|FFT|")
    fig.suptitle(
        "F2  Matrix size at one field of view\n"
        r"FOV = 16 cm,  |Δk| = 6.25 1/m,  same |G$_x$|.   Δ = FOV/N.   No apodization, no zero-fill.",
        fontsize=12,
    )
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _psf_panel(ax, x_m, y_m, magnitude, peak, title: str, note: str):
    mag = np.abs(magnitude) / float(peak)
    x_mm = np.asarray(x_m) * 1e3
    y_mm = np.asarray(y_m) * 1e3
    x_low, x_high = _bin_edges(x_mm)
    y_low, y_high = _bin_edges(y_mm)
    ax.set_facecolor("#f4f4f2")
    artist = _show_bins(ax, mag, [x_low, x_high, y_low, y_high], cmap="magma", vmin=0.0, vmax=1.0)
    ax.set_xlim(-16.0, 16.0)
    ax.set_ylim(-16.0, 16.0)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(title)
    ax.text(
        0.04,
        0.04,
        note,
        transform=ax.transAxes,
        fontsize=7.5,
        color=INK,
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#e2e2e2", lw=0.4, alpha=0.96),
    )
    _polish(ax)
    return artist


def render_f3_zerofill(path: Path, point32: dict, point64: dict, spread: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    shown = kernel_profile(point32, ZERO_FILL_DISPLAY_FACTOR)
    fine32 = kernel_profile(point32, kernel_factor(MATRIX_MAIN))
    fine64 = kernel_profile(point64, kernel_factor(MATRIX_FINE))
    peak32 = float(point32["magnitude"].max())
    peak_shown = float(shown["magnitude"].max())
    peak64 = float(point64["magnitude"].max())
    fwhm32 = float(fine32["y"]["fwhm_m"])
    fwhm64 = float(fine64["y"]["fwhm_m"])
    pixel32 = float(point32["meta"]["delta_y_m"])
    pixel64 = float(point64["meta"]["delta_y_m"])

    plt.close("all")
    fig = plt.figure(figsize=(12.5, 7.7), dpi=160, layout="constrained")
    grid = fig.add_gridspec(2, 3, height_ratios=[1.15, 0.92])
    top = [fig.add_subplot(grid[0, index]) for index in range(3)]
    ax = fig.add_subplot(grid[1, :])
    artist = _psf_panel(
        top[0],
        point32["x_m"],
        point32["y_m"],
        point32["magnitude"],
        peak32,
        "acquired 32×32",
        f"pixel {_mm(pixel32)} mm\nnull at {_mm(pixel32)} mm",
    )
    _psf_panel(
        top[1],
        shown["x_m"],
        shown["y_m"],
        shown["magnitude"],
        peak_shown,
        "zero-filled to 64×64",
        f"display pixel {_mm(pixel64)} mm\nnull still at {_mm(pixel32)} mm",
    )
    _psf_panel(
        top[2],
        point64["x_m"],
        point64["y_m"],
        point64["magnitude"],
        peak64,
        "acquired 64×64",
        f"pixel {_mm(pixel64)} mm\nnull at {_mm(pixel64)} mm\nsidelobes fall between pixels",
    )
    for panel in top:
        panel.set_xlabel("x (mm)")
    top[0].set_ylabel("y (mm)")
    fig.colorbar(artist, ax=top, fraction=0.046, pad=0.02, label="|FFT| / peak")

    y32 = np.asarray(fine32["y_m"]) * 1e3
    p32 = np.abs(fine32["profile_y"])
    p32 = p32 / p32.max()
    y64 = np.asarray(fine64["y_m"]) * 1e3
    p64 = np.abs(fine64["profile_y"])
    p64 = p64 / p64.max()
    ix = int(np.argmin(np.abs(point32["x_m"])))
    samples_y = np.asarray(point32["y_m"]) * 1e3
    samples = np.abs(point32["magnitude"][:, ix])
    samples = samples / samples.max()
    ix64 = int(np.argmin(np.abs(point64["x_m"])))
    samples64_y = np.asarray(point64["y_m"]) * 1e3
    samples64 = np.abs(point64["magnitude"][:, ix64])
    samples64 = samples64 / samples64.max()
    ax.axhline(0.5, color="#c8c8c8", lw=0.7, zorder=0)
    ax.axvline(0.0, color="#e6e6e6", lw=0.6, zorder=0)
    for position, color in ((-pixel32 * 1e3, BLUE), (pixel32 * 1e3, BLUE), (-pixel64 * 1e3, RED), (pixel64 * 1e3, RED)):
        ax.axvline(position, color=color, lw=0.6, ls=(0, (2.2, 2.0)), zorder=1)
    ax.plot(y32, p32, color=BLUE, lw=1.35, zorder=2, label=f"32×32 kernel,  FWHM {_mm(fwhm32, 3)} mm")
    ax.plot(y64, p64, color=RED, lw=1.35, zorder=2, label=f"64×64 kernel,  FWHM {_mm(fwhm64, 3)} mm")
    ax.plot(
        samples_y,
        samples,
        linestyle="none",
        marker="o",
        mfc="white",
        mec=BLUE,
        ms=5.0,
        mew=1.0,
        zorder=3,
        label="32×32 acquired samples",
    )
    ax.plot(
        samples64_y,
        samples64,
        linestyle="none",
        marker="s",
        mfc="white",
        mec=RED,
        ms=3.6,
        mew=0.8,
        zorder=3,
        label="64×64 acquired samples",
    )
    level = float(spread["display_level_at_half_pixel"])
    ax.annotate(
        f"at 2.5 mm the 32-sample kernel is {level:.2f}\nthe 64-sample kernel is at its null",
        xy=(pixel64 * 1e3, level),
        xytext=(6.4, 0.78),
        fontsize=8,
        color=INK,
        ha="left",
        arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.7, mutation_scale=7),
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#e2e2e2", lw=0.4),
    )
    ax.set_xlim(-16.0, 16.0)
    ax.set_ylim(-0.05, 1.18)
    ax.set_xlabel("y (mm)")
    ax.set_ylabel("|FFT| / peak")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_title("The curve through the 32 samples stays wide. The 64-sample acquisition is a narrower kernel.")
    _polish(ax)
    fig.suptitle(
        "F3  Zero-filling interpolates the grid. It does not narrow the kernel.\n"
        "One water isochromat at the origin.  No apodization.  Zoom is ±16 mm of the 16 cm field of view.",
        fontsize=12,
    )
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _phantom_summary() -> list[dict]:
    rows = []
    for region in MAIN_REGIONS:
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
            }
        )
    return rows


def teaching_document(bundle: dict) -> dict:
    main = bundle["phantom"][MATRIX_MAIN]
    meta = main["meta"]
    points = {int(record["n"]): record for record in bundle["point_records"]}
    return {
        "method": "cartesian_2d_fft_reconstruction",
        "scope": SCOPE,
        "claim": (
            "The default image is fftshift(fft2) of the 32×32 Cartesian ADC "
            "matrix from the phase-encoding acquisition, with no apodization "
            "and no zero-filling. Pixel size is FOV/N. The unapodized "
            "point-spread function is the Dirichlet kernel of the acquired "
            "samples; its first null is one acquired pixel from the peak. "
            "Zero-filling evaluates that same transform on a finer grid. The "
            "complex values at the original pixels match, the displayed pixel "
            "shrinks, and the null does not move. A 64×64 acquisition at the "
            "same field of view extends k-space and halves the null distance."
        ),
        "title_zh": TITLE_ZH,
        "seed": int(bundle["seed"]),
        "packages": bundle["versions"],
        "parameters_note": PARAMETERS_NOTE,
        "sign_convention": SIGN_CONVENTION,
        "resolution_formula": RESOLUTION_FORMULA,
        "phantom": {
            "same_as": "phase_encoding MAIN_REGIONS",
            "sample_spacing_m": 0.0025,
            "regions": _phantom_summary(),
            "point": {
                "name": POINT.name,
                "x_m": POINT.x_m,
                "y_m": POINT.y_m,
                "PD": POINT.pd,
                "T2_s": T2_S,
                "n_isochromats": 1,
                "role": "point-spread function only; not part of the shape phantom",
            },
        },
        "simulation": {
            "engine": "MRzeroCore.isochromat_sim",
            "builder": "fid_to_image.sequences.phase_encode_cartesian",
            "acquisition": "same loop as the phase-encoding demo",
            "B0_tesla": B0_TESLA,
            "gamma_bar_1H_Hz_per_T": GAMMA_BAR_1H_HZ_PER_T,
            "f0_Hz": F0_HZ,
            "water_ppm": WATER_PPM,
            "mrzero_B0_Hz": 0.0,
            "readout_sign": READOUT_SIGN,
            "dwell_s": DWELL_S,
            "fov_x_m": FOV_X_M,
            "fov_y_m": FOV_Y_M,
            "g_abs_T_per_m": float(meta["g_abs_T_per_m"]),
            "g_abs_mT_per_m": float(meta["g_abs_mT_per_m"]),
            "delta_k_per_m": -1.0 / FOV_Y_M,
            "chemical_shift": "All isochromats are water at 4.70 ppm = 0 Hz.",
            "noise": "none",
        },
        "fft": {
            "transform": "numpy.fft.fftshift(numpy.fft.fft2)",
            "apodization": "none",
            "zero_filling_default": "none",
            "default_matrix": [MATRIX_MAIN, MATRIX_MAIN],
            "phase_correction": "none",
        },
        "matrices": {str(n): _matrix_record(bundle["phantom"][n]) for n in (MATRIX_COARSE, MATRIX_MAIN, MATRIX_FINE)},
        "point_spread": {str(n): points[n] for n in (MATRIX_COARSE, MATRIX_MAIN, MATRIX_FINE)},
        "zero_fill": {
            "source": "32×32 point and the same rule on the 32×32 phantom",
            "operation": (
                "Zeros are appended after the acquired samples. "
                "fftshift(fft2) of the longer matrix matches the native "
                "complex image at every original pixel. A centered embedding "
                "of those samples, zeros at higher |k|, has the same magnitude."
            ),
            "apodization": "none",
            "does_not": "Zero-filling does not increase spatial resolution.",
            "display_factor": ZERO_FILL_DISPLAY_FACTOR,
            "acquired_matrix": [MATRIX_MAIN, MATRIX_MAIN],
            "display_matrix": [MATRIX_MAIN * ZERO_FILL_DISPLAY_FACTOR, MATRIX_MAIN * ZERO_FILL_DISPLAY_FACTOR],
            "acquired_pixel_m": points[MATRIX_MAIN]["acquired_pixel_m"],
            "display_pixel_m": points[MATRIX_MAIN]["display_pixel_m"],
            "first_null_m": points[MATRIX_MAIN]["y"]["null_pos_m"],
            "display_grid_null_m": points[MATRIX_MAIN]["display_null_pos_m"],
            "fwhm_m": points[MATRIX_MAIN]["y"]["fwhm_m"],
            "fwhm_acquired_64_m": points[MATRIX_FINE]["y"]["fwhm_m"],
            "level_at_2_5_mm": points[MATRIX_MAIN]["display_level_at_half_pixel"],
            "complex_match_max_rel_error": points[MATRIX_MAIN]["display_interpolation"]["complex_max_rel_error"],
            "magnitude_match_max_rel_error": points[MATRIX_MAIN]["display_interpolation"]["magnitude_max_rel_error"],
            "phantom_complex_match_max_rel_error": bundle["phantom_interpolation"]["complex_max_rel_error"],
            "phantom_magnitude_match_max_rel_error": bundle["phantom_interpolation"]["magnitude_max_rel_error"],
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
    with plt.rc_context(_RC):
        return _run_all_figures(seed=seed, out_dir=out_dir)


def _run_all_figures(*, seed: int, out_dir: Path) -> dict:
    phantom = {n: _acquire(n, MAIN_REGIONS, seed) for n in (MATRIX_COARSE, MATRIX_MAIN, MATRIX_FINE)}
    points = {n: _acquire(n, (POINT,), seed) for n in (MATRIX_COARSE, MATRIX_MAIN, MATRIX_FINE)}
    for result in points.values():
        if result["n_isochromats"] != 1:
            raise RuntimeError(f"point phantom has {result['n_isochromats']} isochromats")
    point_records = [_point_record(points[n]) for n in (MATRIX_COARSE, MATRIX_MAIN, MATRIX_FINE)]
    by_n = {int(record["n"]): record for record in point_records}
    phantom_interpolation = interpolation_error(phantom[MATRIX_MAIN], ZERO_FILL_DISPLAY_FACTOR)

    figure_names = [
        "reconstruction_2d_transform.png",
        "reconstruction_2d_matrix.png",
        "reconstruction_2d_zerofill.png",
    ]
    render_f1_transform(out_dir / figure_names[0], phantom[MATRIX_MAIN])
    render_f2_matrix(
        out_dir / figure_names[1],
        (phantom[MATRIX_COARSE], phantom[MATRIX_MAIN], phantom[MATRIX_FINE]),
    )
    render_f3_zerofill(out_dir / figure_names[2], points[MATRIX_MAIN], points[MATRIX_FINE], by_n[MATRIX_MAIN])

    bundle = {
        "seed": int(seed),
        "versions": _package_versions(),
        "phantom": phantom,
        "points": points,
        "point_records": point_records,
        "phantom_interpolation": phantom_interpolation,
        "figure_names": figure_names,
    }
    write_json(out_dir / "reconstruction_2d.json", teaching_document(bundle))
    return bundle


# Re-exported names used by the tests and the script.
__all__ = [
    "DEMO_SEED",
    "MATRIX_COARSE",
    "MATRIX_FINE",
    "MATRIX_MAIN",
    "POINT",
    "TITLE_ZH",
    "ZERO_FILL_DISPLAY_FACTOR",
    "centered_k_embed",
    "dirichlet_fwhm_m",
    "dirichlet_kernel",
    "run_all_figures",
    "zero_fill",
]
