"""Cartesian k-space artifacts on one BrainWeb slice.

The object is an educational digital phantom: BrainWeb subject 04, axial
slice 182, in-plane subsample 2. The proton-density map is the sum of the
white-matter, gray-matter, and CSF channels in that file.

A pypulseq phase-encode loop defines the Cartesian grid. The brain samples
are the discrete Fourier transform of the proton-density map on that grid.
They are not a simulated ADC. One on-resonance water isochromat is
simulated with MRzero-Core only to check the sequence against
``exp(-i 2π (kx x + ky y))``. That trace is not the brain image.

The default picture is ``fftshift(fft2)`` of the samples. No apodization.
No zero-filling. No phase correction. Skipped phase-encode lines in the
replica figure and in the irregular mask are absent samples, left as zeros
at those ky locations. A Hamming window and a partial-Fourier fill are the
exceptions, and each states the reconstruction it uses.
"""

from __future__ import annotations

import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pypulseq as pp
from matplotlib.patches import Rectangle

from fid_to_image.fid_spectrum import B0_TESLA, F0_HZ, GAMMA_BAR_1H_HZ_PER_T, WATER_PPM
from fid_to_image.frequency_encoding import READOUT_SIGN
from fid_to_image.phase_encoding import (
    BLUE,
    GREEN,
    INK,
    RED,
    _RC,
    _bin_edges,
    _polish,
    _show_bins,
    Isochromat,
    _adc_lines,
    _discrete_model,
    _import_mrseq,
    _simulate,
    _write_seq,
)

DEMO_SEED = 42
PIXEL_M = 1.0e-3
DWELL_S = 20e-6
RECOVERY_S = 15.0
RF_DURATION_S = 200e-6
# npz axis 0 is left–right (181) and axis 1 is posterior–anterior (217).
# The acquisition stores rows as phase encode (anterior–posterior) and
# columns as readout (left–right), which is the transpose of the file.
PROFILE_Y_INDEX = 134
PROFILE_X_INDEX = 92
TRUNCATION_MILD = (109, 91)
TRUNCATION_STRONG = (55, 45)
DIRECTIONAL_KY = (55, 181)
DIRECTIONAL_KX = (217, 45)
ALIAS_MATRIX = (217, 121)
REPLICA_STRIDE = 2
# 136/217 is the integer nearest 5/8. The dropped lines are the high positive ky.
PARTIAL_FOURIER_KEEP = 136
# Hamming window on the same 109×91 block used for the mild Gibbs truncation.
WINDOW_MATRIX = TRUNCATION_MILD
# FOV_y = 15.1 cm at a 1 mm pixel. The head extends past both ends of this window.
PHASE_WRAP_MATRIX = (151, 181)
INCOHERENT_CENTRAL_HALF = 15
INCOHERENT_P_SCALE = 0.55
INCOHERENT_P_POWER = 1.2
INCOHERENT_P_FLOOR = 0.12
MOTION_AMPLITUDE_M = 0.006
MOTION_PERIOD_LINES = 7
SPIKE_INDEX = (7, 5)
SPIKE_AMPLITUDE = 0.16
ZIPPER_X_M = 0.040
ZIPPER_AMPLITUDE = 2.0e-4
EDGE_WINDOW_M = 0.012
DATA_PATH = Path(__file__).resolve().parent / "data" / "brainweb_subj04_slice182_sub2.npz"
SOURCE_URL = (
    "https://github.com/zjgao-spin/auto-qMRI-Agent/blob/main/data/brainweb/"
    "brainweb_subj04_slice182_sub2.npz"
)
RAW_URL = (
    "https://raw.githubusercontent.com/zjgao-spin/auto-qMRI-Agent/main/data/brainweb/"
    "brainweb_subj04_slice182_sub2.npz"
)

SCOPE = (
    "Cartesian k-space coverage and k-space corruptions on one axial slice "
    "of an educational digital brain phantom. The samples are the discrete "
    "Fourier transform of the proton-density map on the grid of a pypulseq "
    "phase-encode loop. They are not a simulated ADC. The default image is "
    "fftshift(fft2) of those samples, with no apodization, no zero-filling, "
    "and no phase correction. Outer-k truncation, one-axis truncation, a "
    "readout field of view smaller than the head, and every-other-line phase "
    "encoding are unchanged. Partial Fourier, a Hamming window on the mild "
    "truncation, a phase-encode field of view smaller than the head, an "
    "irregular ky mask, periodic readout motion, one corrupted sample, and "
    "narrowband readout interference are added. The window and the "
    "partial-Fourier fill each state the reconstruction they use."
)

CLAIM = (
    "The brain images are Fourier samples of the proton-density map, not "
    "a simulated ADC. fftshift(fft2) of the fully sampled plane returns "
    "that map. Keeping only the central k-space blurs tissue boundaries "
    "and rings. A Hamming window on that block lowers the ripple and widens "
    "the edge. Keeping a full set of samples along only one axis blurs the "
    "other axis. A larger k-space step wraps tissue that sits outside the "
    "smaller field of view, along the readout or along the phase encode. "
    "Skipping every other ky line superimposes a second copy about half a "
    "field of view away. An irregular ky mask leaves noise-like aliasing "
    "instead of that copy. Partial-Fourier zero-fill widens a phase-encode "
    "edge; conjugate fill and homodyne restore this real-valued map. "
    "Periodic translation along the readout puts ghosts along y. One bad "
    "k-space sample makes diagonal stripes. Interference at one readout "
    "frequency, with a phase that changes across ky, makes a line along y."
)

SIGN_CONVENTION = (
    "The sequence plays ky from +(N/2 − 1/2)/FOV down to the opposite "
    "sign, and the readout plateau is Gx = −|Gx|, the same rule as the "
    "phase-encoding demo. This odd matrix includes k = 0. Fourier samples "
    "are stored so that fftshift(fft2) returns the image: index 0 is k = 0, "
    "which is ifftshift of the played order. The figures draw each sample "
    "at its played (kx, ky). MRzero applies exp(−i 2π (kx x + ky y)). "
    "Water is on resonance, so the one-spin check uses MRzero B0 = 0 Hz."
)

TITLE_ZH = "k 空间伪影：截断、部分傅里叶、加窗、卷褶、鬼影、尖峰和拉链"

FIGURE_NAMES = (
    "brain_kspace_reference.png",
    "brain_kspace_truncation.png",
    "brain_kspace_directional.png",
    "brain_kspace_aliasing.png",
    "brain_kspace_replicas.png",
    "brain_kspace_partial_fourier.png",
    "brain_kspace_window.png",
    "brain_kspace_phase_wrap.png",
    "brain_kspace_incoherent.png",
    "brain_kspace_motion.png",
    "brain_kspace_spike.png",
    "brain_kspace_zipper.png",
)

PARAMETERS_NOTE = (
    "BrainWeb subject 04, axial slice 182, in-plane subsample 2. "
    "The export note cites Collins et al., NeuroImage 1998. The "
    "anatomical phantom is described in Collins et al., IEEE Transactions "
    "on Medical Imaging 17:463–468, 1998. Pixel size is 1 mm because the "
    "source grid is 0.5 mm and the in-plane subsample is 2. The object is "
    "the sum of the white-matter, gray-matter, and CSF channels. It is an "
    "educational digital phantom, not scanner data."
)


def _package_versions() -> dict[str, str]:
    return {
        "MRzeroCore": version("MRzeroCore"),
        "pypulseq": version("pypulseq"),
        "numpy": version("numpy"),
        "torch": version("torch"),
    }


def file_sha256(path: Path = DATA_PATH) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_phantom(path: Path = DATA_PATH) -> dict:
    """Load the slice and orient it as (phase encode, readout)."""
    path = Path(path)
    with np.load(path) as archive:
        wm = np.asarray(archive["pd_wm"], dtype=np.float64)
        gm = np.asarray(archive["pd_gm"], dtype=np.float64)
        csf = np.asarray(archive["pd_csf"], dtype=np.float64)
        meta = {
            "slice_idx": int(archive["slice_idx"]),
            "subsample": int(archive["subsample"]),
            "source": str(archive["source"]),
            "original_size": [float(v) for v in np.asarray(archive["original_size"]).reshape(-1)],
            "plane": str(archive["plane"]),
            "axis": str(archive["axis"]),
            "display": str(archive["display"]),
        }
    if wm.shape != (181, 217) or gm.shape != wm.shape or csf.shape != wm.shape:
        raise RuntimeError(f"expected pd channels shaped (181, 217), got {wm.shape}")
    pd = wm + gm + csf
    # File (X, Y) = (left–right, posterior–anterior). Acquisition (y, x).
    channels = {
        "pd_wm": np.ascontiguousarray(wm.T),
        "pd_gm": np.ascontiguousarray(gm.T),
        "pd_csf": np.ascontiguousarray(csf.T),
    }
    image = np.ascontiguousarray(pd.T)
    n_phase, n_read = image.shape
    if (n_phase, n_read) != (217, 181):
        raise RuntimeError(f"oriented phantom is {image.shape}, expected (217, 181)")
    return {
        "image": image,
        "channels": channels,
        "meta": meta,
        "sha256": file_sha256(path),
        "path": str(path),
        "npz_shape": [181, 217],
        "n_phase": n_phase,
        "n_read": n_read,
        "fov_y_m": n_phase * PIXEL_M,
        "fov_x_m": n_read * PIXEL_M,
    }


def played_ordinates(n: int, fov_m: float) -> np.ndarray:
    """Acquisition order, cycles/m. First sample is the most positive k.

    ``k[n] = (N/2 − 1/2 − n) / FOV``. For odd N this set includes k = 0.
    """
    n = int(n)
    fov_m = float(fov_m)
    if n < 2 or fov_m <= 0:
        raise ValueError(f"n and fov must be positive, got n={n}, fov={fov_m}")
    index = np.arange(n, dtype=np.float64)
    return (n / 2.0 - 0.5 - index) / fov_m


def pixel_centers(n: int, fov_m: float) -> np.ndarray:
    """Pixel centers in metres, negative edge first. Matches ``fftshift(fftfreq)``."""
    return np.fft.fftshift(np.fft.fftfreq(int(n), d=1.0)) * float(fov_m)


def fourier_samples(image: np.ndarray) -> np.ndarray:
    """Samples whose ``fftshift(fft2)`` equals ``image``.

    Index ``(0, 0)`` is k = 0. This is ``ifftshift`` of the played order,
    divided by the number of pixels, of the sum of
    ``PD exp(−i 2π (kx x + ky y))``. It is a Fourier sample, not an ADC.
    """
    image = np.asarray(image, dtype=np.float64)
    if image.ndim != 2:
        raise ValueError(f"image must be 2D, got shape {image.shape}")
    if image.shape[0] % 2 != 1 or image.shape[1] % 2 != 1:
        raise ValueError(f"this grid includes k = 0, so both sizes must be odd, got {image.shape}")
    return np.fft.ifft2(np.fft.ifftshift(image))


def reconstruct(samples: np.ndarray) -> np.ndarray:
    """``fftshift(fft2)`` with no apodization and no zero-filling."""
    samples = np.asarray(samples, dtype=np.complex128)
    if samples.ndim != 2:
        raise ValueError(f"samples must be 2D, got shape {samples.shape}")
    return np.fft.fftshift(np.fft.fft2(samples))


def explicit_sample(
    image: np.ndarray,
    y_m: np.ndarray,
    x_m: np.ndarray,
    ky: float,
    kx: float,
) -> complex:
    """One Fourier sample, ``sum PD exp(−i 2π k·r) / N``."""
    phase = np.exp(-1j * 2.0 * np.pi * (float(ky) * y_m[:, None] + float(kx) * x_m[None, :]))
    return complex(np.sum(np.asarray(image, dtype=np.float64) * phase) / image.size)


def truncate_samples(samples: np.ndarray, n_phase: int, n_read: int) -> np.ndarray:
    """Central block of k-space. Same Δk, smaller outer |k|, k = 0 kept."""
    samples = np.asarray(samples)
    n_phase = int(n_phase)
    n_read = int(n_read)
    if n_phase % 2 != 1 or n_read % 2 != 1:
        raise ValueError("truncation keeps k = 0, so the block must be odd")
    if n_phase > samples.shape[0] or n_read > samples.shape[1]:
        raise ValueError("truncation cannot be larger than the sampled plane")
    centered = np.fft.fftshift(samples)
    y0 = (samples.shape[0] - n_phase) // 2
    x0 = (samples.shape[1] - n_read) // 2
    return np.fft.ifftshift(centered[y0 : y0 + n_phase, x0 : x0 + n_read])


def fold_fov(image: np.ndarray, n_phase: int, n_read: int) -> np.ndarray:
    """Sum voxels that land on the same pixel of a smaller field of view.

    Pixel size is unchanged. Coordinates wrap by whole multiples of the
    smaller field of view, measured from the center of the original grid.
    """
    image = np.asarray(image, dtype=np.float64)
    n_phase = int(n_phase)
    n_read = int(n_read)
    if n_phase % 2 != 1 or n_read % 2 != 1:
        raise ValueError("the smaller field of view keeps a centered pixel, so N must be odd")
    if n_phase > image.shape[0] or n_read > image.shape[1]:
        raise ValueError("the folded field of view is smaller than the original")
    y_off = np.arange(image.shape[0]) - (image.shape[0] // 2)
    x_off = np.arange(image.shape[1]) - (image.shape[1] // 2)
    y_index = np.mod(y_off + (n_phase // 2), n_phase)
    x_index = np.mod(x_off + (n_read // 2), n_read)
    flat = (y_index[:, None] * n_read + x_index[None, :]).ravel()
    folded = np.bincount(flat, weights=image.ravel(), minlength=n_phase * n_read)
    return folded.reshape(n_phase, n_read)


def undersample_phase(samples: np.ndarray, stride: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Keep every ``stride``-th ky line of the centered grid, including k = 0.

    Unacquired lines are zeros. Those zeros are skipped phase-encode steps
    in the matrix passed to ``fftshift(fft2)``. They are not a zero-fill
    that interpolates a fully sampled plane onto a finer grid.
    """
    stride = int(stride)
    if stride < 2:
        raise ValueError(f"stride must be >= 2, got {stride}")
    centered = np.fft.fftshift(np.asarray(samples))
    mask = np.zeros(centered.shape, dtype=bool)
    mask[::stride, :] = True
    kept = np.zeros_like(centered)
    kept[mask] = centered[mask]
    return np.fft.ifftshift(kept), np.fft.ifftshift(mask)


def stored_ordinates(n: int, fov_m: float) -> np.ndarray:
    """k at each stored index. Index 0 is k = 0, then the negative side."""
    return np.fft.ifftshift(played_ordinates(n, fov_m))


def hamming_weights(n: int) -> np.ndarray:
    """Length-n Hamming window, 0.54 − 0.46 cos(2π i / (n − 1)).

    For odd n the peak is 1 at the center sample, which is k = 0 after
    ``fftshift``. The two endpoints are 0.08.
    """
    n = int(n)
    if n < 3 or n % 2 != 1:
        raise ValueError(f"Hamming window is applied to an odd block, got n={n}")
    i = np.arange(n, dtype=np.float64)
    return 0.54 - 0.46 * np.cos(2.0 * np.pi * i / (n - 1))


def apply_hamming(samples: np.ndarray) -> np.ndarray:
    """Separable Hamming window on a stored block, peak at k = 0."""
    samples = np.asarray(samples)
    centered = np.fft.fftshift(samples)
    window = hamming_weights(centered.shape[0])[:, None] * hamming_weights(centered.shape[1])[None, :]
    return np.fft.ifftshift(centered * window)


def _partner_index(index: int, n: int) -> int:
    """Stored index of the sample at the opposite k. k = 0 partners with itself."""
    played = (int(index) + n // 2) % n
    opposite = n - 1 - played
    return (opposite - n // 2) % n


def partial_fourier_acquire(samples: np.ndarray, n_keep: int) -> tuple[np.ndarray, np.ndarray, dict]:
    """Keep a contiguous ky block that includes ky = 0 and all negative ky.

    Acquisition order is most-positive ky first. The dropped lines are the
    leading (high positive ky) lines. Unacquired lines are zeros. ``mask``
    is True on acquired samples, in the same storage order as the samples.
    """
    samples = np.asarray(samples)
    n_phase, n_read = samples.shape
    n_keep = int(n_keep)
    if n_keep <= n_phase // 2 or n_keep >= n_phase:
        raise ValueError(f"partial Fourier keep count must be between half and N, got {n_keep}")
    start = n_phase - n_keep
    acquired_rows = np.zeros(n_phase, dtype=bool)
    acquired_rows[start:] = True
    acq = np.fft.fftshift(samples, axes=0).copy()
    acq[~acquired_rows, :] = 0
    stored = np.fft.ifftshift(acq, axes=0)
    mask = np.fft.ifftshift(np.repeat(acquired_rows[:, None], n_read, axis=1), axes=0)
    return stored, mask, {"start": start, "acquired_rows": acquired_rows}


def conjugate_fill(acquired: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Fill unacquired samples from Hermitian symmetry of a real object.

    ``S(ky, kx) = conj(S(−ky, −kx))``. Only acquired partners are read.
    """
    acquired = np.asarray(acquired)
    mask = np.asarray(mask, dtype=bool)
    filled = np.array(acquired, copy=True)
    n_phase, n_read = filled.shape
    missing_rows = np.flatnonzero(~mask[:, 0])
    for iy in missing_rows:
        iy2 = _partner_index(int(iy), n_phase)
        if not bool(mask[iy2, 0]):
            raise RuntimeError("the conjugate partner of a missing ky line was not acquired")
        for ix in range(n_read):
            ix2 = _partner_index(ix, n_read)
            filled[iy, ix] = np.conj(acquired[iy2, ix2])
    return filled


def homodyne_reconstruct(acquired: np.ndarray, *, fov_y_m: float, ky_cut_per_m: float) -> tuple[np.ndarray, np.ndarray]:
    """Step-weighted homodyne of an asymmetric ky block, then the real part.

    Lines with ky above the kept maximum stay zero. Lines below −ky_cut,
    which have no acquired partner, are weighted by 2. The symmetric band
    |ky| ≤ ky_cut is weighted by 1, so each Hermitian pair sums to 2.
    The low-resolution phase is the angle of the symmetric band alone.
    """
    acquired = np.asarray(acquired)
    n_phase = acquired.shape[0]
    played_ky = played_ordinates(n_phase, fov_y_m)
    weights = np.ones(n_phase, dtype=np.float64)
    weights[played_ky > float(ky_cut_per_m) + 1e-9] = 0.0
    weights[played_ky < -float(ky_cut_per_m) - 1e-9] = 2.0
    acq = np.fft.fftshift(acquired, axes=0)
    weighted = np.fft.ifftshift(acq * weights[:, None], axes=0)
    image = reconstruct(weighted)
    low = np.array(acq, copy=True)
    low[np.abs(played_ky) > float(ky_cut_per_m) + 1e-9, :] = 0
    phase = np.exp(-1j * np.angle(reconstruct(np.fft.ifftshift(low, axes=0))))
    return np.real(image * phase), weights


def variable_density_keep(n_phase: int, *, seed: int) -> np.ndarray:
    """Centered ky lines to keep. True on a variable-density random subset.

    The central ``2 * INCOHERENT_CENTRAL_HALF + 1`` lines, including ky = 0,
    are always kept. Each remaining line is kept with probability
    ``0.55 (1 − |ky|/ky_max)^1.2 + 0.12``, drawn from ``Generator(seed)``
    in centered-index order. This is not a regular stride.
    """
    n_phase = int(n_phase)
    center = n_phase // 2
    keep = np.zeros(n_phase, dtype=bool)
    half = int(INCOHERENT_CENTRAL_HALF)
    keep[center - half : center + half + 1] = True
    rng = np.random.default_rng(int(seed))
    ky_max = float(center)
    for i in range(n_phase):
        if keep[i]:
            continue
        frac = abs(i - center) / ky_max
        probability = INCOHERENT_P_SCALE * (1.0 - frac) ** INCOHERENT_P_POWER + INCOHERENT_P_FLOOR
        keep[i] = bool(rng.random() < probability)
    if not keep[center]:
        raise RuntimeError("ky = 0 was not kept")
    return keep


def undersample_kept_lines(samples: np.ndarray, keep_centered: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Zero the ky lines whose centered index is not in ``keep_centered``."""
    samples = np.asarray(samples)
    keep_centered = np.asarray(keep_centered, dtype=bool)
    if keep_centered.shape != (samples.shape[0],):
        raise ValueError("keep mask must have one entry per ky line")
    centered = np.fft.fftshift(samples, axes=0)
    kept = np.zeros_like(centered)
    kept[keep_centered, :] = centered[keep_centered, :]
    mask = np.repeat(keep_centered[:, None], samples.shape[1], axis=1)
    return np.fft.ifftshift(kept, axes=0), np.fft.ifftshift(mask, axes=0)


def apply_readout_motion(
    samples: np.ndarray,
    kx_per_m: np.ndarray,
    *,
    amplitude_m: float,
    period_lines: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Translate the object along x by a cosine across phase-encode steps.

    Step ``n`` (acquisition order, most positive ky first) shifts the object
    by ``A cos(2π n / period)``. The shift theorem multiplies that ky line by
    ``exp(−i 2π kx dx)``. The magnitude of every sample is unchanged.
    Returns the modulated samples and the applied phase in storage order.
    """
    samples = np.asarray(samples)
    kx_per_m = np.asarray(kx_per_m, dtype=np.float64)
    n_phase = samples.shape[0]
    period = int(period_lines)
    if period < 2:
        raise ValueError(f"motion period must be at least 2 lines, got {period}")
    acq = np.fft.fftshift(samples, axes=0).copy()
    phase_acq = np.zeros(acq.shape, dtype=np.float64)
    n = np.arange(n_phase, dtype=np.float64)
    shift = float(amplitude_m) * np.cos(2.0 * np.pi * n / period)
    phase_acq[:] = -2.0 * np.pi * shift[:, None] * kx_per_m[None, :]
    acq *= np.exp(1j * phase_acq)
    return np.fft.ifftshift(acq, axes=0), np.fft.ifftshift(phase_acq, axes=0)


def ghost_lag(reference: np.ndarray, motion: np.ndarray) -> dict:
    """Y lag of the strongest ghost in the difference from the still image.

    Circular cross-correlation of the still image with (motion − still).
    At each phase-encode lag the best readout lag is kept. The search uses
    positive lags, ``1 … N//2``.
    """
    reference = np.real(np.asarray(reference))
    diff = np.real(np.asarray(motion)) - reference
    a = reference - reference.mean()
    b = diff - diff.mean()
    corr = np.fft.ifft2(np.fft.fft2(a) * np.conj(np.fft.fft2(b))).real
    score = corr.max(axis=1)
    x_at = corr.argmax(axis=1)
    positive = score[1 : reference.shape[0] // 2 + 1]
    lag = int(np.argmax(positive)) + 1
    return {
        "lag_samples": lag,
        "lag_m": lag * PIXEL_M,
        "correlation": float(score[lag]),
        "readout_lag_samples": int(x_at[lag]),
    }


def add_spike(samples: np.ndarray, index: tuple[int, int], amplitude: float) -> np.ndarray:
    """Add a real constant to one stored sample."""
    out = np.array(samples, copy=True)
    iy, ix = int(index[0]), int(index[1])
    out[iy, ix] = out[iy, ix] + float(amplitude)
    return out


def stripe_spacing(values: np.ndarray, coord_m: np.ndarray) -> float:
    """Median spacing of positive peaks, with a parabolic vertex."""
    values = np.asarray(values, dtype=np.float64)
    coord_m = np.asarray(coord_m, dtype=np.float64)
    step = float(coord_m[1] - coord_m[0])
    peaks = []
    for i in range(1, len(values) - 1):
        if values[i] >= values[i - 1] and values[i] > values[i + 1] and values[i] > 0.0:
            denom = float(values[i - 1] - 2.0 * values[i] + values[i + 1])
            shift = 0.0 if denom == 0.0 else 0.5 * float(values[i - 1] - values[i + 1]) / denom
            peaks.append(float(coord_m[i]) + shift * step)
    if len(peaks) < 3:
        raise RuntimeError("stripe profile does not have enough peaks to measure a period")
    return float(np.median(np.diff(peaks)))


def add_zipper(
    samples: np.ndarray,
    kx_per_m: np.ndarray,
    *,
    x_m: float,
    amplitude: float,
    phase_rad: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Add one readout frequency, with a separate phase on each ky line.

    The added term is ``A exp(−i 2π kx x) exp(i φ(ky))``. A linear phase
    along kx is a line at that x. A phase that changes with ky spreads the
    line along y.
    """
    samples = np.asarray(samples)
    kx_per_m = np.asarray(kx_per_m, dtype=np.float64)
    phase_rad = np.asarray(phase_rad, dtype=np.float64)
    if phase_rad.shape != (samples.shape[0],):
        raise ValueError("zipper phase must have one value per ky line")
    added = (
        float(amplitude)
        * np.exp(-1j * 2.0 * np.pi * kx_per_m[None, :] * float(x_m))
        * np.exp(1j * phase_rad[:, None])
    )
    return samples + added, added


def display_plane(samples: np.ndarray) -> np.ndarray:
    """Samples arranged from −k to +k on both axes, for ``pcolormesh``."""
    return np.fft.fftshift(np.asarray(samples))[::-1, ::-1]


def increasing_k(n: int, fov_m: float) -> np.ndarray:
    """Played ordinates reversed, so the first entry is the most negative k."""
    return played_ordinates(n, fov_m)[::-1]


def outer_k(n: int, fov_m: float) -> float:
    """|k| of the outermost sample. For odd N that is (N//2)/FOV."""
    return float(abs(played_ordinates(n, fov_m)[0]))


def _nearest_crossing(x_m: np.ndarray, values: np.ndarray, level: float, edge_x: float) -> float:
    """Linear crossing of ``level`` closest to ``edge_x``."""
    x_m = np.asarray(x_m, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    best = None
    for i in range(len(values) - 1):
        a = float(values[i])
        b = float(values[i + 1])
        if (a - level) * (b - level) > 0.0 or a == b:
            continue
        t = (level - a) / (b - a)
        x = float(x_m[i] + t * (x_m[i + 1] - x_m[i]))
        dist = abs(x - float(edge_x))
        if best is None or dist < best[0]:
            best = (dist, x)
    if best is None:
        raise RuntimeError("profile did not cross the requested level")
    return float(best[1])


def _rising_edge(x_m: np.ndarray, phantom: np.ndarray) -> tuple[float, float, float]:
    """Edge location, background, and tissue plateau on a full-resolution line."""
    x_m = np.asarray(x_m, dtype=np.float64)
    phantom = np.asarray(phantom, dtype=np.float64)
    start = int(np.argmax(phantom > 0.25))
    if phantom[start] <= 0.25 or start == 0:
        raise RuntimeError("no rising tissue edge on this profile")
    background = phantom[max(0, start - 8) : start]
    inside = phantom[start + 2 : start + 12]
    if background.size == 0 or inside.size == 0:
        raise RuntimeError("edge window fell off the profile")
    plateau = float(np.median(inside))
    background_level = float(np.median(background))
    step = plateau - background_level
    if step <= 0:
        raise RuntimeError("tissue plateau is not above the background")
    threshold = background_level + 0.5 * step
    edge_x = _nearest_crossing(x_m, phantom, threshold, float(x_m[start]))
    return float(edge_x), background_level, plateau


def edge_metrics(
    phantom_x: np.ndarray,
    phantom: np.ndarray,
    recon_x: np.ndarray,
    reconstructed: np.ndarray,
) -> dict:
    """Undershoot, tissue-side peak, and 10–90% width about one rising boundary.

    The edge and the plateau come from the full-resolution phantom line.
    The ringing numbers are samples of the reconstruction within 12 mm of
    that edge.
    """
    phantom_x = np.asarray(phantom_x, dtype=np.float64)
    recon_x = np.asarray(recon_x, dtype=np.float64)
    reconstructed = np.real(np.asarray(reconstructed, dtype=np.float64))
    edge_x, background_level, plateau = _rising_edge(phantom_x, phantom)
    step = plateau - background_level
    near_bg = (recon_x < edge_x) & (np.abs(recon_x - edge_x) <= EDGE_WINDOW_M)
    near_tissue = (recon_x > edge_x) & (np.abs(recon_x - edge_x) <= EDGE_WINDOW_M)
    if not np.any(near_bg) or not np.any(near_tissue):
        raise RuntimeError("reconstruction has no sample in the edge window")
    under_i = int(np.flatnonzero(near_bg)[int(np.argmin(reconstructed[near_bg]))])
    peak_i = int(np.flatnonzero(near_tissue)[int(np.argmax(reconstructed[near_tissue]))])
    tissue_values = reconstructed[near_tissue]
    low_level = background_level + 0.1 * step
    high_level = background_level + 0.9 * step
    x10 = _nearest_crossing(recon_x, reconstructed, low_level, edge_x)
    x90 = _nearest_crossing(recon_x, reconstructed, high_level, edge_x)
    return {
        "edge_x_m": float(edge_x),
        "plateau": plateau,
        "background": background_level,
        "step": float(step),
        "undershoot_value": float(reconstructed[under_i]),
        "undershoot_x_m": float(recon_x[under_i]),
        "tissue_peak_value": float(reconstructed[peak_i]),
        "tissue_peak_x_m": float(recon_x[peak_i]),
        "tissue_window_min": float(np.min(tissue_values)),
        "ripple": float(np.max(tissue_values) - np.min(tissue_values)),
        "overshoot_fraction": float((reconstructed[peak_i] - plateau) / step),
        "undershoot_fraction": float((background_level - reconstructed[under_i]) / step),
        "rise_10_90_m": float(abs(x90 - x10)),
    }


def _line(image: np.ndarray, y_m: np.ndarray, x_m: np.ndarray, *, y_target: float | None, x_target: float | None):
    if y_target is not None:
        index = int(np.argmin(np.abs(y_m - float(y_target))))
        return {
            "index": index,
            "coordinate_m": float(y_m[index]),
            "axis_m": np.asarray(x_m, dtype=np.float64),
            "values": np.real(np.asarray(image)[index, :]),
        }
    index = int(np.argmin(np.abs(x_m - float(x_target))))
    return {
        "index": index,
        "coordinate_m": float(x_m[index]),
        "axis_m": np.asarray(y_m, dtype=np.float64),
        "values": np.real(np.asarray(image)[:, index]),
    }


def replica_lag(reference: np.ndarray, replica: np.ndarray) -> dict:
    """Circular shift along y that best matches the second copy."""
    reference = np.real(np.asarray(reference)).astype(np.float64, copy=False)
    replica = np.real(np.asarray(replica)).astype(np.float64, copy=False)
    a = reference - reference.mean()
    b = replica - replica.mean()
    corr = np.fft.ifft(np.fft.fft(a, axis=0) * np.conj(np.fft.fft(b, axis=0)), axis=0).real.sum(axis=1)
    primary = float(corr[0])
    guard = max(8, reference.shape[0] // 10)
    masked = np.array(corr, copy=True)
    masked[:guard] = -np.inf
    masked[-guard + 1 :] = -np.inf
    lag = int(np.argmax(masked))
    return {
        "lag_samples": lag,
        "lag_m": lag * PIXEL_M,
        "primary_correlation": primary,
        "replica_correlation": float(corr[lag]),
        "correlation_ratio": float(corr[lag] / primary),
    }


def _extent(values: np.ndarray, level: float) -> dict:
    mask = np.asarray(values) > float(level)
    ys, xs = np.nonzero(mask)
    return {
        "level": float(level),
        "y_index_min": int(ys.min()),
        "y_index_max": int(ys.max()),
        "x_index_min": int(xs.min()),
        "x_index_max": int(xs.max()),
        "y_min_m": float((int(ys.min()) - (values.shape[0] // 2)) * PIXEL_M),
        "y_max_m": float((int(ys.max()) - (values.shape[0] // 2)) * PIXEL_M),
        "x_min_m": float((int(xs.min()) - (values.shape[1] // 2)) * PIXEL_M),
        "x_max_m": float((int(xs.max()) - (values.shape[1] // 2)) * PIXEL_M),
        "n_voxels": int(mask.sum()),
    }


def cartesian_sequence(
    *,
    n_read: int,
    n_phase: int,
    fov_x_m: float,
    fov_y_m: float,
    dwell_s: float = DWELL_S,
    readout_sign: float = READOUT_SIGN,
    recovery_s: float = RECOVERY_S,
    flip_deg: float = 90.0,
    rf_duration: float = RF_DURATION_S,
    b0_tesla: float = B0_TESLA,
    gamma_hz_per_t: float = GAMMA_BAR_1H_HZ_PER_T,
):
    """90° hard pulse, a ky blip, then the centered readout, repeated.

    Odd N is allowed. The ky areas are ``played_ordinates``. The readout
    is ``Gx = readout_sign · |Gx|`` with ``|Gx| = (1/dwell) / ((γ/2π) FOV_x)``.
    The prephaser has the opposite sign and half the plateau area, so kx = 0
    on the middle sample when N is odd, and midway between the two central
    samples when N is even. ``recovery_s`` is a wait, not an echo time.
    """
    n_read = int(n_read)
    n_phase = int(n_phase)
    dwell_s = float(dwell_s)
    fov_x_m = float(fov_x_m)
    fov_y_m = float(fov_y_m)
    gamma_hz_per_t = float(gamma_hz_per_t)
    if n_read < 3 or n_phase < 3:
        raise ValueError(f"n_read and n_phase must be >= 3, got {n_read}, {n_phase}")
    if dwell_s <= 0 or fov_x_m <= 0 or fov_y_m <= 0:
        raise ValueError("dwell and both fields of view must be positive")
    if abs(abs(float(readout_sign)) - 1.0) > 1e-12:
        raise ValueError(f"readout_sign must be +1 or −1, got {readout_sign}")
    ky = played_ordinates(n_phase, fov_y_m)
    system = pp.Opts(
        max_grad=30,
        grad_unit="mT/m",
        max_slew=130,
        slew_unit="T/m/s",
        rf_dead_time=100e-6,
        adc_dead_time=20e-6,
        rf_raster_time=10e-6,
        grad_raster_time=10e-6,
        B0=float(b0_tesla),
    )
    if abs(float(system.gamma) - gamma_hz_per_t) > 1e-6:
        raise RuntimeError(f"pypulseq gamma {system.gamma} left γ/(2π) = {gamma_hz_per_t}")
    bandwidth_hz = 1.0 / dwell_s
    g_abs = bandwidth_hz / (gamma_hz_per_t * fov_x_m)
    amplitude = float(readout_sign) * gamma_hz_per_t * g_abs
    if abs(amplitude) >= float(system.max_grad):
        raise RuntimeError(f"readout amplitude {amplitude} Hz/m exceeds max_grad {system.max_grad}")
    gx = pp.make_trapezoid(
        channel="x",
        amplitude=amplitude,
        flat_time=dwell_s * n_read,
        system=system,
    )
    if abs(float(gx.flat_time) - dwell_s * n_read) > 1e-12:
        raise RuntimeError("readout flat time left N·dwell")
    raster = float(system.grad_raster_time)
    flat_pre = round((0.5 * float(gx.flat_time) - 0.5 * float(gx.rise_time)) / raster) * raster
    if flat_pre < raster:
        gx_pre = pp.make_trapezoid(channel="x", area=-float(gx.area) / 2.0, system=system)
    else:
        gx_pre = pp.make_trapezoid(
            channel="x",
            amplitude=-float(gx.amplitude),
            flat_time=flat_pre,
            system=system,
        )
    if abs(float(gx_pre.area) + 0.5 * float(gx.area)) > 1e-6 * abs(float(gx.area)):
        gx_pre = pp.make_trapezoid(channel="x", area=-float(gx.area) / 2.0, system=system)
    if abs(float(gx_pre.area) + 0.5 * float(gx.area)) > 1e-6 * abs(float(gx.area)):
        raise RuntimeError("prephaser area is not half the readout area")
    if float(gx_pre.amplitude) * float(gx.amplitude) >= 0:
        raise RuntimeError("prephaser and readout must have opposite signs")
    adc = pp.make_adc(
        num_samples=n_read,
        dwell=dwell_s,
        delay=float(gx.rise_time),
        system=system,
    )
    gy_duration = float(pp.calc_duration(pp.make_trapezoid(channel="y", area=float(ky[0]), system=system)))
    rf = pp.make_block_pulse(
        np.deg2rad(float(flip_deg)),
        system=system,
        duration=float(rf_duration),
        delay=system.rf_dead_time,
        use="excitation",
    )
    recovery = pp.make_delay(float(recovery_s))
    seq = pp.Sequence(system)
    for value in ky:
        gy = pp.make_trapezoid(channel="y", area=float(value), duration=gy_duration, system=system)
        if abs(float(gy.amplitude)) >= float(system.max_grad):
            raise RuntimeError(f"phase-encode amplitude {gy.amplitude} Hz/m exceeds max_grad")
        seq.add_block(rf)
        seq.add_block(gy)
        seq.add_block(gx_pre)
        seq.add_block(gx, adc)
        seq.add_block(recovery)
    timing_ok, timing_errors = seq.check_timing()
    if not timing_ok:
        raise RuntimeError(f"Cartesian timing failed: {timing_errors[:3]}")
    kspace = seq.calculate_kspace(output_as_dict=True)
    kx_adc = np.asarray(kspace["k_traj_adc"][0], dtype=np.float64).reshape(n_phase, n_read)
    ky_adc = np.asarray(kspace["k_traj_adc"][1], dtype=np.float64).reshape(n_phase, n_read)
    if n_read % 2 == 1:
        kx_center = float(kx_adc[0, n_read // 2])
    else:
        kx_center = 0.5 * (float(kx_adc[0, n_read // 2 - 1]) + float(kx_adc[0, n_read // 2]))
    if abs(kx_center) > 1e-3:
        raise RuntimeError(f"kx is not centered in the ADC window (kx = {kx_center} 1/m)")
    ky_line = ky_adc.mean(axis=1)
    ky_error = float(np.max(np.abs(ky_line - ky)))
    if ky_error > 1e-3:
        raise RuntimeError(f"played ky left the prescribed ordinates by {ky_error} 1/m")
    meta = {
        "n_read": n_read,
        "n_phase": n_phase,
        "dwell_s": dwell_s,
        "fov_x_m": fov_x_m,
        "fov_y_m": fov_y_m,
        "bandwidth_hz": bandwidth_hz,
        "pixel_bandwidth_hz": bandwidth_hz / n_read,
        "delta_x_m": fov_x_m / n_read,
        "delta_y_m": fov_y_m / n_phase,
        "delta_kx_per_m": -1.0 / fov_x_m,
        "delta_ky_per_m": -1.0 / fov_y_m,
        "g_abs_T_per_m": g_abs,
        "g_abs_mT_per_m": g_abs * 1e3,
        "readout_sign": float(readout_sign),
        "kx_first_per_m": float(kx_adc[0, 0]),
        "kx_center_per_m": kx_center,
        "kx_last_per_m": float(kx_adc[0, -1]),
        "ky_first_per_m": float(ky[0]),
        "ky_last_per_m": float(ky[-1]),
        "played_ky_max_abs_error_per_m": ky_error,
        "played_kx_line_max_abs_error_per_m": float(np.max(np.abs(kx_adc - kx_adc[0]))),
        "outer_kx_per_m": float(abs(ky[0] * 0 + kx_adc[0, 0])),
        "outer_ky_per_m": float(abs(ky[0])),
        "recovery_s": float(recovery_s),
        "rf_flip_deg": float(flip_deg),
        "b0_tesla": float(b0_tesla),
        "timing_ok": True,
    }
    return seq, meta, kx_adc, ky_adc


def one_spin_check(seq, kx_adc: np.ndarray, ky_adc: np.ndarray, *, seed: int) -> dict:
    """Simulated ADC of one water isochromat, compared with the phase model.

    This is the only simulated ADC in the demo. It is not the brain image.
    """
    np.random.seed(int(seed))
    import torch

    torch.manual_seed(int(seed))
    spin = Isochromat(0.020, -0.015, 1.0)
    path = _write_seq(seq, None)
    try:
        mrseq = _import_mrseq(path)
        time_s, kx_m, ky_m, flip_rad, _grad = _adc_lines(mrseq, kx_adc.shape[0], kx_adc.shape[1])
        samples = _simulate(mrseq, (spin,), kx_adc.shape[0], kx_adc.shape[1])
    finally:
        path.unlink(missing_ok=True)
    model = _discrete_model((spin,), time_s, kx_m, ky_m, flip_rad)
    peak = float(np.max(np.abs(samples)))
    rel = float(np.max(np.abs(samples - model)) / peak)
    return {
        "kind": "simulated_adc",
        "role": (
            "One on-resonance water isochromat checks the sequence. "
            "The brain images are not this trace."
        ),
        "x_m": spin.x_m,
        "y_m": spin.y_m,
        "PD": spin.pd,
        "T2_s": spin.t2_s,
        "T1_s": spin.t1_s,
        "mrzero_B0_Hz": 0.0,
        "n_isochromats": 1,
        "flip_rad": float(flip_rad),
        "max_rel_error": rel,
        "played_ky_max_abs_error_per_m": float(np.max(np.abs(ky_m.mean(axis=1) - ky_adc.mean(axis=1)))),
        "mrzero_ky_first_per_m": float(ky_m[0, 0]),
        "mrzero_kx_first_per_m": float(kx_m[0, 0]),
    }


def _coverage_record(n_phase: int, n_read: int, fov_y_m: float, fov_x_m: float) -> dict:
    return {
        "n_phase": int(n_phase),
        "n_read": int(n_read),
        "fov_y_m": float(fov_y_m),
        "fov_x_m": float(fov_x_m),
        "delta_y_m": float(fov_y_m) / int(n_phase),
        "delta_x_m": float(fov_x_m) / int(n_read),
        "delta_ky_per_m": -1.0 / float(fov_y_m),
        "delta_kx_per_m": -1.0 / float(fov_x_m),
        "outer_ky_per_m": outer_k(n_phase, fov_y_m),
        "outer_kx_per_m": outer_k(n_read, fov_x_m),
        "pixel_bandwidth_hz": (1.0 / DWELL_S) / int(n_read),
        "g_abs_T_per_m": (1.0 / DWELL_S) / (GAMMA_BAR_1H_HZ_PER_T * float(fov_x_m)),
        "g_abs_mT_per_m": (1.0 / DWELL_S) / (GAMMA_BAR_1H_HZ_PER_T * float(fov_x_m)) * 1e3,
        "apodization": "none",
        "zero_filling": "none",
    }


def _profile_record(level_name: str, image: np.ndarray, fov_y: float, fov_x: float, phantom_line: dict, *, along_x: bool) -> dict:
    n_phase, n_read = image.shape
    y_m = pixel_centers(n_phase, fov_y)
    x_m = pixel_centers(n_read, fov_x)
    if along_x:
        line = _line(image, y_m, x_m, y_target=phantom_line["coordinate_m"], x_target=None)
    else:
        line = _line(image, y_m, x_m, y_target=None, x_target=phantom_line["coordinate_m"])
    metrics = edge_metrics(phantom_line["axis_m"], phantom_line["values"], line["axis_m"], line["values"])
    return {
        "name": level_name,
        "sample_coordinate_m": line["coordinate_m"],
        "axis_m": [float(v) for v in line["axis_m"]],
        "values": [float(v) for v in line["values"]],
        **metrics,
    }


def _phantom_profile(image: np.ndarray, fov_y: float, fov_x: float, *, along_x: bool) -> dict:
    y_m = pixel_centers(image.shape[0], fov_y)
    x_m = pixel_centers(image.shape[1], fov_x)
    if along_x:
        line = _line(image, y_m, x_m, y_target=float(y_m[PROFILE_Y_INDEX]), x_target=None)
    else:
        line = _line(image, y_m, x_m, y_target=None, x_target=float(x_m[PROFILE_X_INDEX]))
    return line


def compute(*, seed: int = DEMO_SEED, with_sequence: bool = True) -> dict:
    np.random.seed(int(seed))
    phantom = load_phantom()
    image = phantom["image"]
    fov_y = float(phantom["fov_y_m"])
    fov_x = float(phantom["fov_x_m"])
    samples = fourier_samples(image)
    full = reconstruct(samples)
    if np.max(np.abs(full - image)) > 1e-8:
        raise RuntimeError("full-plane FFT did not return the proton-density map")
    if np.max(np.abs(np.imag(full))) > 1e-8:
        raise RuntimeError("full-plane image is not real")

    y_m = pixel_centers(image.shape[0], fov_y)
    x_m = pixel_centers(image.shape[1], fov_x)
    profile_x = _phantom_profile(image, fov_y, fov_x, along_x=True)
    profile_y = _phantom_profile(image, fov_y, fov_x, along_x=False)

    truncations = {}
    for n_phase, n_read in (TRUNCATION_MILD, TRUNCATION_STRONG):
        block = truncate_samples(samples, n_phase, n_read)
        recon = reconstruct(block)
        truncations[(n_phase, n_read)] = {
            "samples": block,
            "image": recon,
            "coverage": _coverage_record(n_phase, n_read, fov_y, fov_x),
            "profile": _profile_record(
                f"{n_phase}x{n_read}",
                recon,
                fov_y,
                fov_x,
                profile_x,
                along_x=True,
            ),
        }

    directional = {}
    for key, (n_phase, n_read) in (("ky", DIRECTIONAL_KY), ("kx", DIRECTIONAL_KX)):
        block = truncate_samples(samples, n_phase, n_read)
        recon = reconstruct(block)
        along_x = key == "kx"
        phantom_line = profile_x if along_x else profile_y
        directional[key] = {
            "samples": block,
            "image": recon,
            "coverage": _coverage_record(n_phase, n_read, fov_y, fov_x),
            "profile": _profile_record(key, recon, fov_y, fov_x, phantom_line, along_x=along_x),
            "full_profile": _profile_record(
                f"full_{key}",
                full,
                fov_y,
                fov_x,
                phantom_line,
                along_x=along_x,
            ),
        }

    n_alias_y, n_alias_x = ALIAS_MATRIX
    folded = fold_fov(image, n_alias_y, n_alias_x)
    alias_samples = fourier_samples(folded)
    alias_image = reconstruct(alias_samples)
    if np.max(np.abs(np.real(alias_image) - folded)) > 1e-8:
        raise RuntimeError("small-FOV FFT did not return the folded map")
    # Leftmost voxel above PD 0.5. It sits outside the 12.1 cm field of view.
    bright = np.argwhere(image > 0.5)
    left = bright[int(np.argmin(bright[:, 1]))]
    source_y = float(y_m[int(left[0])])
    source_x = float(x_m[int(left[1])])
    fov_alias_x = n_alias_x * PIXEL_M
    fov_alias_y = n_alias_y * PIXEL_M
    wrapped_x = (source_x + 0.5 * fov_alias_x) % fov_alias_x - 0.5 * fov_alias_x
    wrapped_y = (source_y + 0.5 * fov_alias_y) % fov_alias_y - 0.5 * fov_alias_y
    alias_y = pixel_centers(n_alias_y, fov_alias_y)
    alias_x = pixel_centers(n_alias_x, fov_alias_x)
    iy = int(np.argmin(np.abs(alias_y - wrapped_y)))
    ix = int(np.argmin(np.abs(alias_x - wrapped_x)))
    source_value = float(image[int(left[0]), int(left[1])])

    replica_samples, replica_mask = undersample_phase(samples, REPLICA_STRIDE)
    replica = reconstruct(replica_samples)
    lag = replica_lag(image, replica)

    stored_ky = stored_ordinates(image.shape[0], fov_y)
    stored_kx = stored_ordinates(image.shape[1], fov_x)
    partial_samples, partial_mask, partial_meta = partial_fourier_acquire(samples, PARTIAL_FOURIER_KEEP)
    partial_zero = reconstruct(partial_samples)
    partial_conj = reconstruct(conjugate_fill(partial_samples, partial_mask))
    played_ky = played_ordinates(image.shape[0], fov_y)
    ky_cut = float(played_ky[partial_meta["start"]])
    partial_homodyne, homodyne_weights = homodyne_reconstruct(
        partial_samples,
        fov_y_m=fov_y,
        ky_cut_per_m=ky_cut,
    )
    partial_profile = _profile_record(
        "partial_fourier_zero_fill",
        np.real(partial_zero),
        fov_y,
        fov_x,
        profile_y,
        along_x=False,
    )
    full_y_profile = _profile_record("full_y", full, fov_y, fov_x, profile_y, along_x=False)
    near_edge = np.abs(y_m - partial_profile["edge_x_m"]) <= EDGE_WINDOW_M
    imag_column = np.imag(partial_zero[:, profile_y["index"]])
    imag_local = imag_column[near_edge]
    imag_pick = int(np.argmax(np.abs(imag_local)))
    if np.max(np.abs(partial_conj - image)) > 1e-9:
        raise RuntimeError("conjugate fill of this real map did not return the proton density")
    if np.max(np.abs(partial_homodyne - image)) > 1e-8:
        raise RuntimeError("homodyne of this real map did not return the proton density")
    if partial_profile["rise_10_90_m"] <= full_y_profile["rise_10_90_m"]:
        raise RuntimeError("partial-Fourier zero-fill did not widen the phase-encode edge")

    mild_block = truncations[TRUNCATION_MILD]
    window_samples = apply_hamming(mild_block["samples"])
    window_image = reconstruct(window_samples)
    window_profile = _profile_record(
        "hamming",
        np.real(window_image),
        fov_y,
        fov_x,
        profile_x,
        along_x=True,
    )
    if window_profile["ripple"] >= mild_block["profile"]["ripple"]:
        raise RuntimeError("Hamming window did not reduce the truncation ripple")
    if window_profile["rise_10_90_m"] <= mild_block["profile"]["rise_10_90_m"]:
        raise RuntimeError("Hamming window did not widen the truncated edge")

    n_wrap_y, n_wrap_x = PHASE_WRAP_MATRIX
    fov_wrap_y = n_wrap_y * PIXEL_M
    fov_wrap_x = n_wrap_x * PIXEL_M
    wrapped_object = fold_fov(image, n_wrap_y, n_wrap_x)
    wrap_samples = fourier_samples(wrapped_object)
    wrap_image = reconstruct(wrap_samples)
    if np.max(np.abs(np.real(wrap_image) - wrapped_object)) > 1e-8:
        raise RuntimeError("phase-encode wrap FFT did not return the folded map")
    anterior = bright[int(np.argmax(bright[:, 0]))]
    wrap_source_y = float(y_m[int(anterior[0])])
    wrap_source_x = float(x_m[int(anterior[1])])
    half_wrap_y = 0.5 * fov_wrap_y
    half_wrap_x = 0.5 * fov_wrap_x
    land_y = (wrap_source_y + half_wrap_y) % fov_wrap_y - half_wrap_y
    land_x = (wrap_source_x + half_wrap_x) % fov_wrap_x - half_wrap_x
    wrap_y = pixel_centers(n_wrap_y, fov_wrap_y)
    wrap_x = pixel_centers(n_wrap_x, fov_wrap_x)
    wrap_iy = int(np.argmin(np.abs(wrap_y - land_y)))
    wrap_ix = int(np.argmin(np.abs(wrap_x - land_x)))
    if abs(wrap_source_y) <= half_wrap_y:
        raise RuntimeError("the marked voxel is inside the reduced phase-encode field of view")

    keep_lines = variable_density_keep(image.shape[0], seed=seed)
    incoh_samples, incoh_mask = undersample_kept_lines(samples, keep_lines)
    incoh_image = reconstruct(incoh_samples)
    incoh_diff = np.real(incoh_image) - image
    tissue = image > 0.2
    background = image < 0.05
    centered_gaps = np.diff(np.flatnonzero(keep_lines))
    if len(np.unique(centered_gaps)) < 3:
        raise RuntimeError("variable-density mask collapsed to a regular stride")

    motion_samples, motion_phase = apply_readout_motion(
        samples,
        stored_kx,
        amplitude_m=MOTION_AMPLITUDE_M,
        period_lines=MOTION_PERIOD_LINES,
    )
    motion_image = reconstruct(motion_samples)
    motion_shifts = MOTION_AMPLITUDE_M * np.cos(
        2.0 * np.pi * np.arange(image.shape[0], dtype=np.float64) / MOTION_PERIOD_LINES
    )
    ghosts = ghost_lag(image, motion_image)
    if ghosts["lag_samples"] * MOTION_PERIOD_LINES != image.shape[0]:
        raise RuntimeError(
            f"measured ghost lag {ghosts['lag_samples']} is not FOV_y / period in pixels"
        )

    spike_samples = add_spike(samples, SPIKE_INDEX, SPIKE_AMPLITUDE)
    spike_image = reconstruct(spike_samples)
    spike_diff = np.real(spike_image - full)
    spike_ky = float(stored_ky[SPIKE_INDEX[0]])
    spike_kx = float(stored_kx[SPIKE_INDEX[1]])
    period_x = stripe_spacing(spike_diff[image.shape[0] // 2, :], x_m)
    period_y = stripe_spacing(spike_diff[:, image.shape[1] // 2], y_m)

    zipper_phase = np.random.default_rng(int(seed)).uniform(0.0, 2.0 * np.pi, size=image.shape[0])
    zipper_samples, zipper_added = add_zipper(
        samples,
        stored_kx,
        x_m=ZIPPER_X_M,
        amplitude=ZIPPER_AMPLITUDE,
        phase_rad=zipper_phase,
    )
    zipper_image = reconstruct(zipper_samples)
    zipper_diff = np.real(zipper_image) - image
    zipper_rms = np.sqrt(np.mean(zipper_diff**2, axis=0))
    zipper_ix = int(np.argmax(zipper_rms))
    g_abs = (1.0 / DWELL_S) / (GAMMA_BAR_1H_HZ_PER_T * fov_x)
    zipper_df = GAMMA_BAR_1H_HZ_PER_T * float(READOUT_SIGN) * g_abs * float(ZIPPER_X_M)

    # A few explicit sums, to show the stored plane is the Fourier transform.
    checks = []
    for ky, kx in ((0.0, 0.0), (float(played_ordinates(image.shape[0], fov_y)[0]), 0.0), (0.0, float(played_ordinates(image.shape[1], fov_x)[0]))):
        predicted = explicit_sample(image, y_m, x_m, ky, kx)
        stored_ky = np.fft.ifftshift(played_ordinates(image.shape[0], fov_y))
        stored_kx = np.fft.ifftshift(played_ordinates(image.shape[1], fov_x))
        iy_k = int(np.argmin(np.abs(stored_ky - ky)))
        ix_k = int(np.argmin(np.abs(stored_kx - kx)))
        checks.append(
            {
                "ky_per_m": ky,
                "kx_per_m": kx,
                "explicit": [float(np.real(predicted)), float(np.imag(predicted))],
                "stored": [float(np.real(samples[iy_k, ix_k])), float(np.imag(samples[iy_k, ix_k]))],
                "abs_error": float(abs(samples[iy_k, ix_k] - predicted)),
            }
        )

    sequence = None
    if with_sequence:
        seq, meta, kx_adc, ky_adc = cartesian_sequence(
            n_read=image.shape[1],
            n_phase=image.shape[0],
            fov_x_m=fov_x,
            fov_y_m=fov_y,
        )
        spin = one_spin_check(seq, kx_adc, ky_adc, seed=seed)
        alias_seq, alias_meta, _, _ = cartesian_sequence(
            n_read=n_alias_x,
            n_phase=n_alias_y,
            fov_x_m=fov_alias_x,
            fov_y_m=fov_alias_y,
        )
        del alias_seq
        mild_n = TRUNCATION_MILD
        mild_seq, mild_meta, _, _ = cartesian_sequence(
            n_read=mild_n[1],
            n_phase=mild_n[0],
            fov_x_m=fov_x,
            fov_y_m=fov_y,
        )
        del mild_seq
        sequence = {
            "reference": meta,
            "alias": alias_meta,
            "truncation_mild": mild_meta,
            "one_spin": spin,
        }

    return {
        "seed": int(seed),
        "versions": _package_versions(),
        "phantom": phantom,
        "samples": samples,
        "image": full,
        "y_m": y_m,
        "x_m": x_m,
        "profile_x": profile_x,
        "profile_y": profile_y,
        "truncations": truncations,
        "directional": directional,
        "alias": {
            "samples": alias_samples,
            "image": alias_image,
            "folded": folded,
            "coverage": _coverage_record(n_alias_y, n_alias_x, fov_alias_y, fov_alias_x),
            "source_index": [int(left[0]), int(left[1])],
            "source_y_m": source_y,
            "source_x_m": source_x,
            "source_pd": source_value,
            "wrapped_y_m": float(wrapped_y),
            "wrapped_x_m": float(wrapped_x),
            "wrapped_index": [iy, ix],
            "wrapped_pd": float(np.real(alias_image[iy, ix])),
            "wrap_distance_x_m": float(wrapped_x - source_x),
            "wrap_distance_y_m": float(wrapped_y - source_y),
        },
        "replica": {
            "samples": replica_samples,
            "mask": replica_mask,
            "image": replica,
            "lag": lag,
            "n_lines": int(np.count_nonzero(np.fft.fftshift(replica_mask)[:, 0])),
        },
        "partial_fourier": {
            "samples": partial_samples,
            "mask": partial_mask,
            "zero_fill": partial_zero,
            "conjugate": partial_conj,
            "homodyne": partial_homodyne,
            "weights": homodyne_weights,
            "n_keep": PARTIAL_FOURIER_KEEP,
            "start": int(partial_meta["start"]),
            "ky_cut_per_m": ky_cut,
            "ky_missing_max_per_m": float(played_ky[0]),
            "ky_missing_min_per_m": float(played_ky[partial_meta["start"] - 1]),
            "profile": partial_profile,
            "full_profile": full_y_profile,
            "imag_peak": float(imag_local[imag_pick]),
            "imag_peak_y_m": float(y_m[near_edge][imag_pick]),
            "profile_x_m": float(profile_y["coordinate_m"]),
            "conjugate_max_abs_error": float(np.max(np.abs(partial_conj - image))),
            "homodyne_max_abs_error": float(np.max(np.abs(partial_homodyne - image))),
        },
        "window": {
            "samples": window_samples,
            "image": window_image,
            "profile": window_profile,
            "weights_y": hamming_weights(WINDOW_MATRIX[0]),
            "weights_x": hamming_weights(WINDOW_MATRIX[1]),
        },
        "phase_wrap": {
            "samples": wrap_samples,
            "image": wrap_image,
            "folded": wrapped_object,
            "coverage": _coverage_record(n_wrap_y, n_wrap_x, fov_wrap_y, fov_wrap_x),
            "source_index": [int(anterior[0]), int(anterior[1])],
            "source_y_m": wrap_source_y,
            "source_x_m": wrap_source_x,
            "source_pd": float(image[int(anterior[0]), int(anterior[1])]),
            "wrapped_y_m": float(land_y),
            "wrapped_x_m": float(land_x),
            "wrapped_index": [wrap_iy, wrap_ix],
            "wrapped_pd": float(np.real(wrap_image[wrap_iy, wrap_ix])),
            "wrap_distance_y_m": float(land_y - wrap_source_y),
            "wrap_distance_x_m": float(land_x - wrap_source_x),
        },
        "incoherent": {
            "samples": incoh_samples,
            "mask": incoh_mask,
            "image": incoh_image,
            "keep_centered": keep_lines,
            "n_lines": int(keep_lines.sum()),
            "central_lines": int(2 * INCOHERENT_CENTRAL_HALF + 1),
            "rms_tissue": float(np.sqrt(np.mean(incoh_diff[tissue] ** 2))),
            "rms_background": float(np.sqrt(np.mean(incoh_diff[background] ** 2))),
            "max_abs_diff": float(np.max(np.abs(incoh_diff))),
            "gap_values": [int(v) for v in np.unique(centered_gaps)],
        },
        "motion": {
            "samples": motion_samples,
            "phase": motion_phase,
            "image": motion_image,
            "shifts_m": motion_shifts,
            "ghost": ghosts,
        },
        "spike": {
            "samples": spike_samples,
            "image": spike_image,
            "difference": spike_diff,
            "ky_per_m": spike_ky,
            "kx_per_m": spike_kx,
            "original": complex(samples[SPIKE_INDEX]),
            "period_x_m": period_x,
            "period_y_m": period_y,
        },
        "zipper": {
            "samples": zipper_samples,
            "added": zipper_added,
            "image": zipper_image,
            "phase_rad": zipper_phase,
            "column": zipper_ix,
            "x_m": float(x_m[zipper_ix]),
            "rms_by_x": zipper_rms,
            "rms_line": float(zipper_rms[zipper_ix]),
            "rms_neighbor": float(max(zipper_rms[zipper_ix - 1], zipper_rms[zipper_ix + 1])),
            "delta_f_Hz": float(zipper_df),
        },
        "fourier_checks": checks,
        "sequence": sequence,
        "extent": _extent(image, 0.05),
    }


def _minus(text: str) -> str:
    return str(text).replace("-", "−")


def _k_limits(fov_y: float, fov_x: float, n_phase: int, n_read: int, pad: float = 1.08) -> tuple[float, float]:
    ky = outer_k(n_phase, fov_y) * pad
    kx = outer_k(n_read, fov_x) * pad
    return ky, kx


def k_display(samples: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """log10 |sample| / peak, for display only. Unacquired cells stay masked."""
    mag = np.abs(display_plane(samples))
    if mask is not None:
        mag = np.where(mask, mag, np.nan)
    peak = float(np.nanmax(mag))
    if peak <= 0:
        raise RuntimeError("k-space display peak is zero")
    shown = np.log10(np.maximum(mag / peak, 1e-4))
    if mask is not None:
        shown = np.where(mask, shown, np.nan)
    return shown


def _draw_k(
    ax,
    samples: np.ndarray,
    fov_y: float,
    fov_x: float,
    *,
    ky_lim: float,
    kx_lim: float,
    full_n_phase: int | None = None,
    full_n_read: int | None = None,
    full_fov_y: float | None = None,
    full_fov_x: float | None = None,
    mask: np.ndarray | None = None,
):
    shown = k_display(samples, None if mask is None else display_plane(mask.astype(float)) > 0.5)
    n_phase, n_read = samples.shape
    ky = increasing_k(n_phase, fov_y)
    kx = increasing_k(n_read, fov_x)
    ky0, ky1 = _bin_edges(ky)
    kx0, kx1 = _bin_edges(kx)
    ax.set_facecolor("#f6f6f4")
    artist = _show_bins(ax, shown, [kx0, kx1, ky0, ky1], cmap="magma", vmin=-4.0, vmax=0.0)
    ax.add_patch(
        Rectangle((kx0, ky0), kx1 - kx0, ky1 - ky0, fill=False, ec="white", lw=0.6, zorder=4)
    )
    if full_n_phase is not None:
        full_ky = outer_k(full_n_phase, full_fov_y)
        full_kx = outer_k(full_n_read, full_fov_x)
        # Outer edge of the full grid, half a step past the outer sample.
        full_dx = 0.5 / full_fov_x
        full_dy = 0.5 / full_fov_y
        ax.add_patch(
            Rectangle(
                (-full_kx - full_dx, -full_ky - full_dy),
                2 * (full_kx + full_dx),
                2 * (full_ky + full_dy),
                fill=False,
                ec=INK,
                lw=0.7,
                ls=(0, (2.4, 1.8)),
                zorder=5,
            )
        )
    ax.set_xlim(-kx_lim, kx_lim)
    ax.set_ylim(-ky_lim, ky_lim)
    ax.set_aspect("equal", adjustable="box")
    _polish(ax)
    return artist


def _cell_inset(ax, samples: np.ndarray, fov_y: float, fov_x: float) -> None:
    """Zoomed cells so the larger kx step is a wider sample, not only a number."""
    shown = k_display(samples)
    n_phase, n_read = samples.shape
    ky = increasing_k(n_phase, fov_y)
    kx = increasing_k(n_read, fov_x)
    ky0, ky1 = _bin_edges(ky)
    kx0, kx1 = _bin_edges(kx)
    kx_lo, kx_hi = -270.0, -150.0
    ky_lo, ky_hi = 150.0, 270.0
    inset = ax.inset_axes([0.55, 0.54, 0.42, 0.42])
    inset.set_facecolor("#1a1a1a")
    _show_bins(inset, shown, [kx0, kx1, ky0, ky1], cmap="magma", vmin=-4.0, vmax=0.0)
    xe = np.linspace(kx0, kx1, n_read + 1)
    ye = np.linspace(ky0, ky1, n_phase + 1)
    for x in xe[(xe >= kx_lo) & (xe <= kx_hi)]:
        inset.plot([x, x], [ky_lo, ky_hi], color="white", lw=0.45, solid_capstyle="butt", zorder=3)
    for y in ye[(ye >= ky_lo) & (ye <= ky_hi)]:
        inset.plot([kx_lo, kx_hi], [y, y], color="white", lw=0.45, solid_capstyle="butt", zorder=3)
    inset.set_xlim(kx_lo, kx_hi)
    inset.set_ylim(ky_lo, ky_hi)
    inset.set_xticks([])
    inset.set_yticks([])
    for spine in inset.spines.values():
        spine.set_color("white")
        spine.set_linewidth(0.9)
    n_kx = int(np.sum((kx > kx_lo) & (kx < kx_hi)))
    inset.text(
        0.5,
        0.06,
        f"{n_kx} kx samples",
        transform=inset.transAxes,
        ha="center",
        va="bottom",
        fontsize=7.5,
        color=INK,
        zorder=7,
        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.92),
    )
    ax.add_patch(
        Rectangle(
            (kx_lo, ky_lo),
            kx_hi - kx_lo,
            ky_hi - ky_lo,
            fill=False,
            ec="white",
            lw=0.8,
            zorder=6,
        )
    )


def _ky_step_inset(ax, samples: np.ndarray, fov_y: float, fov_x: float) -> None:
    """Zoomed cells so the larger ky step is a taller sample."""
    shown = k_display(samples)
    n_phase, n_read = samples.shape
    ky = increasing_k(n_phase, fov_y)
    kx = increasing_k(n_read, fov_x)
    ky0, ky1 = _bin_edges(ky)
    kx0, kx1 = _bin_edges(kx)
    kx_lo, kx_hi = -210.0, -140.0
    ky_lo, ky_hi = 175.0, 245.0
    inset = ax.inset_axes([0.55, 0.54, 0.42, 0.42])
    inset.set_facecolor("#1a1a1a")
    _show_bins(inset, shown, [kx0, kx1, ky0, ky1], cmap="magma", vmin=-4.0, vmax=0.0)
    xe = np.linspace(kx0, kx1, n_read + 1)
    ye = np.linspace(ky0, ky1, n_phase + 1)
    for x in xe[(xe >= kx_lo) & (xe <= kx_hi)]:
        inset.plot([x, x], [ky_lo, ky_hi], color="white", lw=0.45, solid_capstyle="butt", zorder=3)
    for y in ye[(ye >= ky_lo) & (ye <= ky_hi)]:
        inset.plot([kx_lo, kx_hi], [y, y], color="white", lw=0.45, solid_capstyle="butt", zorder=3)
    inset.set_xlim(kx_lo, kx_hi)
    inset.set_ylim(ky_lo, ky_hi)
    inset.set_xticks([])
    inset.set_yticks([])
    for spine in inset.spines.values():
        spine.set_color("white")
        spine.set_linewidth(0.9)
    n_ky = int(np.sum((ky > ky_lo) & (ky < ky_hi)))
    inset.text(
        0.5,
        0.06,
        f"{n_ky} ky samples",
        transform=inset.transAxes,
        ha="center",
        va="bottom",
        fontsize=7.5,
        color=INK,
        zorder=7,
        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.92),
    )
    ax.add_patch(
        Rectangle(
            (kx_lo, ky_lo),
            kx_hi - kx_lo,
            ky_hi - ky_lo,
            fill=False,
            ec="white",
            lw=0.8,
            zorder=6,
        )
    )


def _draw_scalar_k(ax, values: np.ndarray, fov_y: float, fov_x: float, *, ky_lim: float, kx_lim: float, cmap: str, vmin: float, vmax: float):
    """One cell per stored sample, arranged from −k to +k. ``values`` is real."""
    shown = display_plane(np.asarray(values, dtype=np.float64))
    n_phase, n_read = values.shape
    ky = increasing_k(n_phase, fov_y)
    kx = increasing_k(n_read, fov_x)
    ky0, ky1 = _bin_edges(ky)
    kx0, kx1 = _bin_edges(kx)
    ax.set_facecolor("#f6f6f4")
    artist = _show_bins(ax, shown, [kx0, kx1, ky0, ky1], cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_xlim(-kx_lim, kx_lim)
    ax.set_ylim(-ky_lim, ky_lim)
    ax.set_aspect("equal", adjustable="box")
    _polish(ax)
    return artist


def _draw_image(ax, image: np.ndarray, fov_y: float, fov_x: float, *, vmin: float, vmax: float, cmap: str = "gray"):
    shown = np.real(np.asarray(image))
    y_m = pixel_centers(shown.shape[0], fov_y) * 100.0
    x_m = pixel_centers(shown.shape[1], fov_x) * 100.0
    y0, y1 = _bin_edges(y_m)
    x0, x1 = _bin_edges(x_m)
    ax.set_facecolor("#111111")
    artist = _show_bins(ax, shown, [x0, x1, y0, y1], cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal", adjustable="box")
    _polish(ax)
    return artist


def _box(ax, text: str, loc: str = "lower left") -> None:
    positions = {
        "lower left": (0.03, 0.03, "left", "bottom"),
        "upper left": (0.03, 0.97, "left", "top"),
        "lower right": (0.97, 0.03, "right", "bottom"),
        "upper right": (0.97, 0.97, "right", "top"),
    }
    x, y, ha, va = positions[loc]
    ax.text(
        x,
        y,
        text,
        transform=ax.transAxes,
        ha=ha,
        va=va,
        fontsize=7.5,
        color=INK,
        zorder=6,
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#e2e2e2", lw=0.4, alpha=0.94),
    )


def _scale_bar(ax, length_cm: float = 2.0) -> None:
    """Lower-right bar, clear of the lower-left annotation."""
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    y = y0 + 0.07 * (y1 - y0)
    x = x1 - 0.05 * (x1 - x0) - length_cm
    ax.plot([x, x + length_cm], [y, y], color="white", lw=2.4, solid_capstyle="butt", zorder=6)
    ax.plot([x, x + length_cm], [y, y], color=INK, lw=1.15, solid_capstyle="butt", zorder=7)
    ax.text(
        x + 0.5 * length_cm,
        y + 0.028 * (y1 - y0),
        f"{length_cm:.0f} cm",
        color=INK,
        fontsize=7.5,
        ha="center",
        va="bottom",
        zorder=7,
        bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.92),
    )


def _fmt_k(value: float) -> str:
    return f"{value:.1f}"


def _fmt_mm(value_m: float) -> str:
    return f"{value_m * 1e3:.2f}"


def render_f1_reference(path: Path, bundle: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    phantom = bundle["phantom"]
    image = phantom["image"]
    samples = bundle["samples"]
    fov_y = float(phantom["fov_y_m"])
    fov_x = float(phantom["fov_x_m"])
    coverage = _coverage_record(image.shape[0], image.shape[1], fov_y, fov_x)
    ky_lim, kx_lim = _k_limits(fov_y, fov_x, image.shape[0], image.shape[1])

    plt.close("all")
    fig = plt.figure(figsize=(12.6, 8.15), dpi=170, layout="constrained")
    grid = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.18])
    channel_axes = [fig.add_subplot(grid[0, i]) for i in range(3)]
    names = (
        ("pd_wm", "White matter", "nominal peak 0.70"),
        ("pd_gm", "Gray matter", "nominal peak 0.80"),
        ("pd_csf", "CSF", "nominal peak 1.00"),
    )
    channel_artist = None
    for ax, (key, title, note) in zip(channel_axes, names):
        channel = phantom["channels"][key]
        channel_artist = _draw_image(ax, channel, fov_y, fov_x, vmin=0.0, vmax=1.0)
        ax.set_title(title)
        _box(ax, _minus(f"{note}\nmax {channel.max():.2f}"))
        ax.set_xlabel("x (cm)")
    channel_axes[0].set_ylabel("y (cm)")
    fig.colorbar(channel_artist, ax=channel_axes, fraction=0.046, pad=0.02, label="channel PD")

    bottom = [fig.add_subplot(grid[1, i]) for i in range(3)]
    pd_artist = _draw_image(bottom[0], image, fov_y, fov_x, vmin=0.0, vmax=1.0)
    bottom[0].set_title("Proton density  WM + GM + CSF")
    _box(
        bottom[0],
        _minus(
            f"object,  {image.shape[0]}×{image.shape[1]}\n"
            f"FOV {fov_y * 100:.1f} × {fov_x * 100:.1f} cm\n"
            f"pixel {_fmt_mm(PIXEL_M)} mm"
        ),
    )
    _scale_bar(bottom[0])
    bottom[0].set_xlabel("x (cm)")
    bottom[0].set_ylabel("y (cm)")
    fig.colorbar(pd_artist, ax=bottom[0], fraction=0.046, pad=0.03, label="PD")

    k_artist = _draw_k(
        bottom[1],
        samples,
        fov_y,
        fov_x,
        ky_lim=ky_lim,
        kx_lim=kx_lim,
    )
    bottom[1].set_title("Fully sampled k-space")
    bottom[1].set_xlabel(r"$k_x$ (1/m)")
    bottom[1].set_ylabel(r"$k_y$ (1/m)")
    _box(
        bottom[1],
        _minus(
            f"|ky| to {_fmt_k(coverage['outer_ky_per_m'])} 1/m\n"
            f"|kx| to {_fmt_k(coverage['outer_kx_per_m'])} 1/m\n"
            f"Δk = {abs(coverage['delta_ky_per_m']):.2f}, {abs(coverage['delta_kx_per_m']):.2f}\n"
            "log scale, display only"
        ),
    )
    fig.colorbar(k_artist, ax=bottom[1], fraction=0.046, pad=0.03, label=r"log$_{10}$ |sample| / peak")

    recon_artist = _draw_image(bottom[2], bundle["image"], fov_y, fov_x, vmin=0.0, vmax=1.0)
    bottom[2].set_title("fftshift(fft2)")
    bottom[2].set_xlabel("x (cm)")
    err = float(np.max(np.abs(bundle["image"] - image)))
    _box(
        bottom[2],
        _minus(
            f"matches the PD map\n"
            f"max |error| {err:.1e}\n"
            "no apodization\n"
            "no zero-fill"
        ),
    )
    _scale_bar(bottom[2])
    fig.colorbar(recon_artist, ax=bottom[2], fraction=0.046, pad=0.03, label="real part")
    fig.suptitle(
        "F1  Fully sampled plane of the digital phantom\n"
        "Fourier samples of the proton-density map.  Not a simulated ADC.  "
        "image = fftshift(fft2).  No apodization.",
        fontsize=12,
    )
    fig.savefig(path)
    plt.close(fig)


def render_f2_truncation(path: Path, bundle: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    phantom = bundle["phantom"]
    fov_y = float(phantom["fov_y_m"])
    fov_x = float(phantom["fov_x_m"])
    n_phase, n_read = phantom["image"].shape
    ky_lim, kx_lim = _k_limits(fov_y, fov_x, n_phase, n_read)
    levels = [bundle["truncations"][TRUNCATION_MILD], bundle["truncations"][TRUNCATION_STRONG]]
    real_min = min(float(np.min(np.real(level["image"]))) for level in levels)
    real_max = max(float(np.max(np.real(level["image"]))) for level in levels)
    vmin = min(-0.12, real_min)
    vmax = max(1.05, real_max)

    plt.close("all")
    fig = plt.figure(figsize=(12.4, 9.3), dpi=170, layout="constrained")
    grid = fig.add_gridspec(3, 2, height_ratios=[1.05, 1.15, 0.95])
    k_artist = None
    image_artist = None
    for column, level in enumerate(levels):
        coverage = level["coverage"]
        ax_k = fig.add_subplot(grid[0, column])
        k_artist = _draw_k(
            ax_k,
            level["samples"],
            fov_y,
            fov_x,
            ky_lim=ky_lim,
            kx_lim=kx_lim,
            full_n_phase=n_phase,
            full_n_read=n_read,
            full_fov_y=fov_y,
            full_fov_x=fov_x,
        )
        ax_k.set_title(
            f"{coverage['n_phase']}×{coverage['n_read']}   "
            f"|k| to {_fmt_k(coverage['outer_ky_per_m'])} 1/m"
        )
        ax_k.set_xlabel(r"$k_x$ (1/m)")
        _box(
            ax_k,
            _minus(
                f"central block, same Δk\n"
                f"pixel {_fmt_mm(coverage['delta_x_m'])} × {_fmt_mm(coverage['delta_y_m'])} mm\n"
                "dashed frame is the full plane"
            ),
        )
        ax_i = fig.add_subplot(grid[1, column])
        image_artist = _draw_image(ax_i, level["image"], fov_y, fov_x, vmin=vmin, vmax=vmax)
        ax_i.set_title(
            f"real part,  Δx = {_fmt_mm(coverage['delta_x_m'])} mm,  "
            f"Δy = {_fmt_mm(coverage['delta_y_m'])} mm"
        )
        ax_i.set_xlabel("x (cm)")
        profile = level["profile"]
        _box(
            ax_i,
            _minus(
                f"undershoot {profile['undershoot_value']:+.3f}\n"
                f"10–90% {_fmt_mm(profile['rise_10_90_m'])} mm"
            ),
        )
        _scale_bar(ax_i)
        if column == 0:
            ax_k.set_ylabel(r"$k_y$ (1/m)")
            ax_i.set_ylabel("y (cm)")
            k_axes = [ax_k]
            image_axes = [ax_i]
        else:
            k_axes.append(ax_k)
            image_axes.append(ax_i)
    fig.colorbar(k_artist, ax=k_axes, fraction=0.046, pad=0.02, label=r"log$_{10}$ |sample| / peak")
    fig.colorbar(image_artist, ax=image_axes, fraction=0.046, pad=0.02, label="real part")

    ax = fig.add_subplot(grid[2, :])
    phantom_line = bundle["profile_x"]
    y_cm = phantom_line["coordinate_m"] * 100.0
    colors = (BLUE, RED)
    labels = ("109×91", "55×45")
    ax.axhline(0.0, color="#d0d0d0", lw=0.6, zorder=0)
    ax.plot(
        phantom_line["axis_m"] * 100.0,
        phantom_line["values"],
        color=INK,
        lw=1.15,
        zorder=2,
        label="phantom PD",
    )
    for level, color, label in zip(levels, colors, labels):
        profile = level["profile"]
        ax.plot(
            np.asarray(profile["axis_m"]) * 100.0,
            profile["values"],
            color=color,
            lw=1.25,
            marker="o",
            ms=3.2,
            mfc="white",
            mew=0.8,
            zorder=3,
            label=label,
        )
        ax.plot(
            profile["undershoot_x_m"] * 100.0,
            profile["undershoot_value"],
            marker="o",
            ms=5.5,
            color=color,
            zorder=4,
        )
        ax.plot(
            profile["tissue_peak_x_m"] * 100.0,
            profile["tissue_peak_value"],
            marker="o",
            ms=5.5,
            color=color,
            zorder=4,
        )
    edge_cm = levels[0]["profile"]["edge_x_m"] * 100.0
    ax.axvline(edge_cm, color="#b0b0b0", lw=0.7, ls=(0, (2.0, 1.6)))
    mild = levels[0]["profile"]
    strong = levels[1]["profile"]
    ax.text(
        0.02,
        0.97,
        _minus(
            f"109×91   undershoot {mild['undershoot_value']:+.3f}"
            f"   ({mild['undershoot_fraction'] * 100:.1f}% of the step)\n"
            f"         edge peak {mild['tissue_peak_value']:.3f}"
            f"   ({mild['overshoot_fraction'] * 100:+.1f}%)\n"
            f"55×45   undershoot {strong['undershoot_value']:+.3f}"
            f"   ({strong['undershoot_fraction'] * 100:.1f}% of the step)\n"
            f"         ripple {strong['ripple']:.3f} over the first 12 mm inside"
        ),
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8,
        color=INK,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#e2e2e2", lw=0.4),
    )
    ax.set_xlim(edge_cm - 2.4, edge_cm + 4.6)
    ax.set_ylim(-0.28, 1.25)
    ax.set_xlabel("x (cm)")
    ax.set_ylabel("real part")
    ax.set_title(
        _minus(
            f"Profile at y = {y_cm:+.1f} cm, zoomed on the left tissue boundary.  "
            "Open circles are the reconstructed samples."
        )
    )
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    _polish(ax)
    fig.suptitle(
        "F2  Truncating the outer k-space blurs the boundary and rings\n"
        "Same field of view, same Δk, fewer samples.  Real part of fftshift(fft2).  No apodization.  No zero-fill.",
        fontsize=12,
    )
    fig.savefig(path)
    plt.close(fig)


def render_f3_directional(path: Path, bundle: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    phantom = bundle["phantom"]
    fov_y = float(phantom["fov_y_m"])
    fov_x = float(phantom["fov_x_m"])
    n_phase, n_read = phantom["image"].shape
    ky_lim, kx_lim = _k_limits(fov_y, fov_x, n_phase, n_read)
    panels = (
        ("ky", "Phase encode only", bundle["directional"]["ky"], bundle["profile_y"], "y (cm)"),
        ("kx", "Readout only", bundle["directional"]["kx"], bundle["profile_x"], "x (cm)"),
    )
    real_min = min(float(np.min(np.real(item[2]["image"]))) for item in panels)
    real_max = max(float(np.max(np.real(item[2]["image"]))) for item in panels)
    vmin = min(-0.12, real_min)
    vmax = max(1.05, real_max)

    plt.close("all")
    fig = plt.figure(figsize=(12.2, 9.4), dpi=170, layout="constrained")
    grid = fig.add_gridspec(3, 2, height_ratios=[1.02, 1.12, 0.92])
    k_artist = None
    image_artist = None
    for column, (key, title, level, phantom_line, axis_name) in enumerate(panels):
        coverage = level["coverage"]
        ax_k = fig.add_subplot(grid[0, column])
        k_artist = _draw_k(
            ax_k,
            level["samples"],
            fov_y,
            fov_x,
            ky_lim=ky_lim,
            kx_lim=kx_lim,
            full_n_phase=n_phase,
            full_n_read=n_read,
            full_fov_y=fov_y,
            full_fov_x=fov_x,
        )
        ax_k.set_title(title)
        ax_k.set_xlabel(r"$k_x$ (1/m)")
        kept = "ky" if key == "ky" else "kx"
        other = "kx" if key == "ky" else "ky"
        _box(
            ax_k,
            _minus(
                f"{kept} cut to |k| {_fmt_k(coverage['outer_ky_per_m'] if key == 'ky' else coverage['outer_kx_per_m'])} 1/m\n"
                f"{other} stays at the full outer sample\n"
                f"matrix {coverage['n_phase']}×{coverage['n_read']}"
            ),
        )
        ax_i = fig.add_subplot(grid[1, column])
        image_artist = _draw_image(ax_i, level["image"], fov_y, fov_x, vmin=vmin, vmax=vmax)
        ax_i.set_title(
            f"Δ{kept[1]} = {_fmt_mm(coverage['delta_y_m'] if key == 'ky' else coverage['delta_x_m'])} mm,  "
            f"other axis stays 1.00 mm"
        )
        ax_i.set_xlabel("x (cm)")
        cut = level["profile"]
        full = level["full_profile"]
        _box(
            ax_i,
            _minus(
                f"10–90% along {kept[1]}: {_fmt_mm(cut['rise_10_90_m'])} mm\n"
                f"full sampling: {_fmt_mm(full['rise_10_90_m'])} mm"
            ),
        )
        _scale_bar(ax_i)
        ax_p = fig.add_subplot(grid[2, column])
        ax_p.axhline(0.0, color="#d0d0d0", lw=0.6, zorder=0)
        ax_p.plot(
            phantom_line["axis_m"] * 100.0,
            phantom_line["values"],
            color=INK,
            lw=1.05,
            label="phantom",
        )
        ax_p.plot(
            np.asarray(full["axis_m"]) * 100.0,
            full["values"],
            color=GREEN,
            lw=1.05,
            label="full plane",
        )
        ax_p.plot(
            np.asarray(cut["axis_m"]) * 100.0,
            cut["values"],
            color=RED,
            lw=1.25,
            marker="o",
            ms=2.8,
            mfc="white",
            mew=0.7,
            label=f"{kept} truncated",
        )
        edge_cm = cut["edge_x_m"] * 100.0
        ax_p.set_xlim(edge_cm - 2.2, edge_cm + 3.6)
        ax_p.set_ylim(-0.25, 1.28)
        ax_p.set_xlabel(axis_name)
        ax_p.set_title(
            _minus(f"Boundary along {axis_name[0]},  at the orthogonal coordinate {phantom_line['coordinate_m'] * 100:+.1f} cm")
        )
        ax_p.legend(frameon=False, fontsize=7.5, loc="upper right")
        _polish(ax_p)
        if column == 0:
            ax_k.set_ylabel(r"$k_y$ (1/m)")
            ax_i.set_ylabel("y (cm)")
            ax_p.set_ylabel("real part")
            k_axes = [ax_k]
            image_axes = [ax_i]
        else:
            k_axes.append(ax_k)
            image_axes.append(ax_i)
    fig.colorbar(k_artist, ax=k_axes, fraction=0.046, pad=0.02, label=r"log$_{10}$ |sample| / peak")
    fig.colorbar(image_artist, ax=image_axes, fraction=0.046, pad=0.02, label="real part")
    fig.suptitle(
        "F3  Truncation along one axis blurs that axis\n"
        "The other axis keeps every sample of the full plane.  Real part.  No apodization.  No zero-fill.",
        fontsize=12,
    )
    fig.savefig(path)
    plt.close(fig)


def render_f4_alias(path: Path, bundle: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    phantom = bundle["phantom"]
    alias = bundle["alias"]
    fov_y = float(phantom["fov_y_m"])
    fov_x = float(phantom["fov_x_m"])
    n_phase, n_read = phantom["image"].shape
    coverage = alias["coverage"]
    ky_lim, kx_lim = _k_limits(fov_y, fov_x, n_phase, n_read)
    vmax = max(1.05, float(np.max(np.real(alias["image"]))))

    plt.close("all")
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 5.15), dpi=170, layout="constrained")
    _draw_image(axes[0], phantom["image"], fov_y, fov_x, vmin=0.0, vmax=1.0)
    half_x = 0.5 * coverage["fov_x_m"] * 100.0
    half_y = 0.5 * coverage["fov_y_m"] * 100.0
    axes[0].add_patch(
        Rectangle(
            (-half_x, -half_y),
            2 * half_x,
            2 * half_y,
            fill=False,
            ec=RED,
            lw=1.0,
            zorder=5,
        )
    )
    axes[0].plot(alias["source_x_m"] * 100.0, alias["source_y_m"] * 100.0, marker="o", ms=5, color=RED, zorder=6)
    axes[0].set_title("Head wider than the field of view")
    axes[0].set_xlabel("x (cm)")
    axes[0].set_ylabel("y (cm)")
    _box(
        axes[0],
        _minus(
            f"red frame {coverage['fov_x_m'] * 100:.1f} cm in x\n"
            f"head reaches {bundle['extent']['x_min_m'] * 100:.1f} cm\n"
            f"marked voxel x = {alias['source_x_m'] * 100:.1f} cm"
        ),
    )
    _scale_bar(axes[0])

    _draw_k(
        axes[1],
        alias["samples"],
        coverage["fov_y_m"],
        coverage["fov_x_m"],
        ky_lim=ky_lim,
        kx_lim=kx_lim,
        full_n_phase=n_phase,
        full_n_read=n_read,
        full_fov_y=fov_y,
        full_fov_x=fov_x,
    )
    axes[1].set_title("Larger kx step, same pixel")
    axes[1].set_xlabel(r"$k_x$ (1/m)")
    axes[1].set_ylabel(r"$k_y$ (1/m)")
    full_dk = 1.0 / fov_x
    _box(
        axes[1],
        _minus(
            f"Δkx = {abs(coverage['delta_kx_per_m']):.2f} 1/m\n"
            f"full plane Δkx = {full_dk:.2f} 1/m\n"
            f"|kx| to {_fmt_k(coverage['outer_kx_per_m'])} 1/m\n"
            f"|Gx| = {coverage['g_abs_mT_per_m']:.2f} mT/m"
        ),
    )
    _cell_inset(axes[1], alias["samples"], coverage["fov_y_m"], coverage["fov_x_m"])

    image_artist = _draw_image(
        axes[2],
        alias["image"],
        coverage["fov_y_m"],
        coverage["fov_x_m"],
        vmin=0.0,
        vmax=vmax,
    )
    axes[2].plot(alias["wrapped_x_m"] * 100.0, alias["wrapped_y_m"] * 100.0, marker="o", ms=5, color=RED, zorder=6)
    axes[2].set_title("Tissue from outside wraps in")
    axes[2].set_xlabel("x (cm)")
    wrap_cm = alias["wrap_distance_x_m"] * 100.0
    _box(
        axes[2],
        _minus(
            f"marked voxel lands at\n"
            f"x = {alias['wrapped_x_m'] * 100:.1f} cm\n"
            f"shift {wrap_cm:+.1f} cm = one FOV\n"
            f"value there {alias['wrapped_pd']:.2f}"
        ),
    )
    _scale_bar(axes[2])
    fig.colorbar(image_artist, ax=axes[2], fraction=0.046, pad=0.03, label="real part")
    fig.suptitle(
        "F4  A larger k-space step wraps tissue that does not fit in the field of view\n"
        "FOV_x = 12.1 cm, pixel still 1.00 mm.  Fully sampled on that grid.  No apodization.  No zero-fill.",
        fontsize=12,
    )
    fig.savefig(path)
    plt.close(fig)


def render_f5_replicas(path: Path, bundle: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    phantom = bundle["phantom"]
    replica = bundle["replica"]
    fov_y = float(phantom["fov_y_m"])
    fov_x = float(phantom["fov_x_m"])
    n_phase, n_read = phantom["image"].shape
    ky_lim, kx_lim = _k_limits(fov_y, fov_x, n_phase, n_read)
    mask = display_plane(replica["mask"].astype(np.float64)) > 0.5
    displayed = k_display(replica["samples"], mask)
    ky = increasing_k(n_phase, fov_y)
    kx = increasing_k(n_read, fov_x)
    ky0, ky1 = _bin_edges(ky)
    kx0, kx1 = _bin_edges(kx)
    lag = replica["lag"]
    vmax = max(1.05, float(np.max(np.real(replica["image"]))))

    plt.close("all")
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.5), dpi=170, layout="constrained")
    axes[0].set_facecolor("#f6f6f4")
    artist = _show_bins(
        axes[0],
        displayed,
        [kx0, kx1, ky0, ky1],
        cmap="magma",
        vmin=-4.0,
        vmax=0.0,
    )
    axes[0].set_xlim(-kx_lim, kx_lim)
    axes[0].set_ylim(-ky_lim, ky_lim)
    axes[0].set_aspect("equal", adjustable="box")
    axes[0].set_xlabel(r"$k_x$ (1/m)")
    axes[0].set_ylabel(r"$k_y$ (1/m)")
    axes[0].set_title("Every other ky line, including ky = 0")
    _box(
        axes[0],
        _minus(
            f"{replica['n_lines']} of {n_phase} ky lines\n"
            f"gap  {2.0 / fov_y:.2f} 1/m\n"
            f"|ky| still {_fmt_k(outer_k(n_phase, fov_y))} 1/m\n"
            "blank lines were not acquired"
        ),
    )
    _polish(axes[0])
    fig.colorbar(artist, ax=axes[0], fraction=0.046, pad=0.03, label=r"log$_{10}$ |sample| / peak")

    _draw_image(axes[1], replica["image"], fov_y, fov_x, vmin=0.0, vmax=vmax)
    # A vertical bracket of the measured lag, in the background at the left.
    y_a = -4.0
    y_b = y_a + lag["lag_m"] * 100.0
    x_b = -8.2
    axes[1].annotate(
        "",
        xy=(x_b, y_b),
        xytext=(x_b, y_a),
        arrowprops=dict(arrowstyle="<->", color=RED, lw=1.0),
    )
    axes[1].text(
        x_b + 0.25,
        0.5 * (y_a + y_b),
        _minus(f"{lag['lag_m'] * 100:.1f} cm"),
        color=RED,
        fontsize=8,
        va="center",
        ha="left",
        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="#e2e2e2", lw=0.4),
    )
    axes[1].set_title("A second copy, shifted along y")
    axes[1].set_xlabel("x (cm)")
    axes[1].set_ylabel("y (cm)")
    _box(
        axes[1],
        _minus(
            f"correlation lag {lag['lag_samples']} pixels\n"
            f"= {lag['lag_m'] * 100:.1f} cm\n"
            f"FOV_y/2 = {0.5 * fov_y * 100:.2f} cm\n"
            f"replica/primary corr {lag['correlation_ratio']:.3f}"
        ),
    )
    fig.suptitle(
        "F5  Skipping every other phase-encode line makes a coherent replica\n"
        "Unacquired ky lines are zeros in the FFT matrix.  That is not a resolution zero-fill.  No apodization.",
        fontsize=12,
    )
    fig.savefig(path)
    plt.close(fig)


def render_f6_partial_fourier(path: Path, bundle: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    phantom = bundle["phantom"]
    partial = bundle["partial_fourier"]
    fov_y = float(phantom["fov_y_m"])
    fov_x = float(phantom["fov_x_m"])
    n_phase, n_read = phantom["image"].shape
    ky_lim, kx_lim = _k_limits(fov_y, fov_x, n_phase, n_read)
    profile = partial["profile"]
    full = partial["full_profile"]
    fraction = partial["n_keep"] / n_phase

    plt.close("all")
    fig = plt.figure(figsize=(12.8, 8.5), dpi=170, layout="constrained")
    grid = fig.add_gridspec(2, 3, height_ratios=[1.15, 0.82])
    ax_k = fig.add_subplot(grid[0, 0])
    _draw_k(
        ax_k,
        partial["samples"],
        fov_y,
        fov_x,
        ky_lim=ky_lim,
        kx_lim=kx_lim,
        mask=partial["mask"],
    )
    ax_k.set_title("Asymmetric ky block")
    ax_k.set_xlabel(r"$k_x$ (1/m)")
    ax_k.set_ylabel(r"$k_y$ (1/m)")
    _box(
        ax_k,
        _minus(
            f"{partial['n_keep']} of {n_phase} lines  ({fraction:.3f})\n"
            f"about 5/8, ky = 0 kept\n"
            f"missing ky > {partial['ky_cut_per_m']:.1f} 1/m\n"
            "blank lines were not acquired"
        ),
    )
    zero = np.real(partial["zero_fill"])
    ax_z = fig.add_subplot(grid[0, 1])
    _draw_image(ax_z, zero, fov_y, fov_x, vmin=-0.15, vmax=1.15)
    ax_z.set_title("Zero-filled real part")
    ax_z.set_xlabel("x (cm)")
    ax_z.set_ylabel("y (cm)")
    _box(
        ax_z,
        _minus(
            f"10–90% {_fmt_mm(profile['rise_10_90_m'])} mm\n"
            f"full plane {_fmt_mm(full['rise_10_90_m'])} mm\n"
            f"imaginary peak {partial['imag_peak']:+.3f}"
        ),
        loc="upper left",
    )
    _scale_bar(ax_z)
    ax_h = fig.add_subplot(grid[0, 2])
    _draw_image(ax_h, partial["homodyne"], fov_y, fov_x, vmin=0.0, vmax=1.0)
    ax_h.set_title("Homodyne real part")
    ax_h.set_xlabel("x (cm)")
    _box(
        ax_h,
        _minus(
            f"weights 2 / 1 / 0\n"
            f"max |error| {partial['homodyne_max_abs_error']:.1e}\n"
            f"conjugate fill {partial['conjugate_max_abs_error']:.1e}"
        ),
        loc="upper left",
    )
    _scale_bar(ax_h)

    ax = fig.add_subplot(grid[1, :])
    edge_cm = profile["edge_x_m"] * 100.0
    x_cm = partial["profile_x_m"] * 100.0
    ax.axhline(0.0, color="#d0d0d0", lw=0.6, zorder=0)
    ax.plot(
        bundle["profile_y"]["axis_m"] * 100.0,
        bundle["profile_y"]["values"],
        color=INK,
        lw=1.15,
        label="phantom PD",
    )
    ax.plot(
        np.asarray(full["axis_m"]) * 100.0,
        full["values"],
        color=GREEN,
        lw=1.15,
        label="full plane and homodyne",
    )
    ax.plot(
        np.asarray(profile["axis_m"]) * 100.0,
        profile["values"],
        color=RED,
        lw=1.25,
        label="zero-fill, real part",
    )
    ax.axvline(edge_cm, color="#b0b0b0", lw=0.7, ls=(0, (2.0, 1.6)))
    ax.set_xlim(edge_cm - 2.2, edge_cm + 3.8)
    ax.set_ylim(-0.28, 1.25)
    ax.set_xlabel("y (cm)")
    ax.set_ylabel("real part")
    ax.set_title(
        _minus(
            f"Posterior edge at x = {x_cm:+.1f} cm.  "
            f"Zero-fill 10–90% is {_fmt_mm(profile['rise_10_90_m'])} mm, "
            f"full sampling {_fmt_mm(full['rise_10_90_m'])} mm."
        )
    )
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    _polish(ax)
    fig.suptitle(
        "F6  Partial Fourier along ky.  Zero-fill blurs the edge; homodyne restores this real map\n"
        "Unacquired lines are zeros in the 217×181 matrix.  Homodyne uses step weights and the symmetric-band phase.",
        fontsize=12,
    )
    fig.savefig(path)
    plt.close(fig)


def render_f7_window(path: Path, bundle: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    phantom = bundle["phantom"]
    fov_y = float(phantom["fov_y_m"])
    fov_x = float(phantom["fov_x_m"])
    n_phase, n_read = phantom["image"].shape
    ky_lim, kx_lim = _k_limits(fov_y, fov_x, n_phase, n_read)
    mild = bundle["truncations"][TRUNCATION_MILD]
    window = bundle["window"]
    bare = mild["profile"]
    apod = window["profile"]
    panels = (
        (mild["samples"], mild["image"], "109×91, no window", bare, "no apodization"),
        (window["samples"], window["image"], "109×91, Hamming window", apod, "Hamming, peak 1 at k = 0"),
    )
    real_min = min(float(np.min(np.real(item[1]))) for item in panels)
    real_max = max(float(np.max(np.real(item[1]))) for item in panels)
    vmin = min(-0.15, real_min)
    vmax = max(1.1, real_max)

    plt.close("all")
    fig = plt.figure(figsize=(12.4, 9.2), dpi=170, layout="constrained")
    grid = fig.add_gridspec(3, 2, height_ratios=[1.02, 1.12, 0.92])
    k_artist = None
    image_artist = None
    k_axes = []
    image_axes = []
    for column, (samples, image, title, profile, note) in enumerate(panels):
        ax_k = fig.add_subplot(grid[0, column])
        k_artist = _draw_k(
            ax_k,
            samples,
            fov_y,
            fov_x,
            ky_lim=ky_lim,
            kx_lim=kx_lim,
            full_n_phase=n_phase,
            full_n_read=n_read,
            full_fov_y=fov_y,
            full_fov_x=fov_x,
        )
        ax_k.set_title(title)
        ax_k.set_xlabel(r"$k_x$ (1/m)")
        _box(ax_k, _minus(f"{note}\nsame 109×91 samples\ndashed frame is the full plane"))
        ax_i = fig.add_subplot(grid[1, column])
        image_artist = _draw_image(ax_i, image, fov_y, fov_x, vmin=vmin, vmax=vmax)
        ax_i.set_title(f"ripple {profile['ripple']:.3f}    10–90% {_fmt_mm(profile['rise_10_90_m'])} mm")
        ax_i.set_xlabel("x (cm)")
        _box(
            ax_i,
            _minus(
                f"undershoot {profile['undershoot_value']:+.3f}\n"
                f"10–90% {_fmt_mm(profile['rise_10_90_m'])} mm"
            ),
            loc="upper left",
        )
        _scale_bar(ax_i)
        k_axes.append(ax_k)
        image_axes.append(ax_i)
        if column == 0:
            ax_k.set_ylabel(r"$k_y$ (1/m)")
            ax_i.set_ylabel("y (cm)")
    fig.colorbar(k_artist, ax=k_axes, fraction=0.046, pad=0.02, label=r"log$_{10}$ |sample| / peak")
    fig.colorbar(image_artist, ax=image_axes, fraction=0.046, pad=0.02, label="real part")

    ax = fig.add_subplot(grid[2, :])
    phantom_line = bundle["profile_x"]
    y_cm = phantom_line["coordinate_m"] * 100.0
    edge_cm = bare["edge_x_m"] * 100.0
    ax.axhline(0.0, color="#d0d0d0", lw=0.6, zorder=0)
    ax.plot(phantom_line["axis_m"] * 100.0, phantom_line["values"], color=INK, lw=1.15, label="phantom PD")
    ax.plot(
        np.asarray(bare["axis_m"]) * 100.0,
        bare["values"],
        color=BLUE,
        lw=1.25,
        marker="o",
        ms=3.2,
        mfc="white",
        mew=0.8,
        label="no window",
    )
    ax.plot(
        np.asarray(apod["axis_m"]) * 100.0,
        apod["values"],
        color=GREEN,
        lw=1.25,
        marker="o",
        ms=3.2,
        mfc="white",
        mew=0.8,
        label="Hamming",
    )
    ax.axvline(edge_cm, color="#b0b0b0", lw=0.7, ls=(0, (2.0, 1.6)))
    ax.text(
        0.02,
        0.97,
        _minus(
            f"no window   ripple {bare['ripple']:.3f}    10–90% {_fmt_mm(bare['rise_10_90_m'])} mm\n"
            f"Hamming     ripple {apod['ripple']:.3f}    10–90% {_fmt_mm(apod['rise_10_90_m'])} mm"
        ),
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8,
        color=INK,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#e2e2e2", lw=0.4),
    )
    ax.set_xlim(edge_cm - 2.4, edge_cm + 4.6)
    ax.set_ylim(-0.28, 1.25)
    ax.set_xlabel("x (cm)")
    ax.set_ylabel("real part")
    ax.set_title(
        _minus(f"Same y = {y_cm:+.1f} cm boundary as the truncation figure.  Open circles are the reconstructed samples.")
    )
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    _polish(ax)
    fig.suptitle(
        "F7  Hamming window on the 109×91 block.  Less ringing, wider tissue edge\n"
        "The FFT is of the windowed block alone.  No zero-fill.  The window is the apodization.",
        fontsize=12,
    )
    fig.savefig(path)
    plt.close(fig)


def render_f8_phase_wrap(path: Path, bundle: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    phantom = bundle["phantom"]
    wrap = bundle["phase_wrap"]
    fov_y = float(phantom["fov_y_m"])
    fov_x = float(phantom["fov_x_m"])
    n_phase, n_read = phantom["image"].shape
    coverage = wrap["coverage"]
    ky_lim, kx_lim = _k_limits(fov_y, fov_x, n_phase, n_read)
    vmax = max(1.05, float(np.max(np.real(wrap["image"]))))

    plt.close("all")
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 5.15), dpi=170, layout="constrained")
    _draw_image(axes[0], phantom["image"], fov_y, fov_x, vmin=0.0, vmax=1.0)
    half_x = 0.5 * coverage["fov_x_m"] * 100.0
    half_y = 0.5 * coverage["fov_y_m"] * 100.0
    axes[0].add_patch(
        Rectangle((-half_x, -half_y), 2 * half_x, 2 * half_y, fill=False, ec=RED, lw=1.0, zorder=5)
    )
    axes[0].plot(wrap["source_x_m"] * 100.0, wrap["source_y_m"] * 100.0, marker="o", ms=5, color=RED, zorder=6)
    axes[0].set_title("Head longer than the phase-encode window")
    axes[0].set_xlabel("x (cm)")
    axes[0].set_ylabel("y (cm)")
    _box(
        axes[0],
        _minus(
            f"red frame {coverage['fov_y_m'] * 100:.1f} cm in y\n"
            f"head reaches {bundle['extent']['y_max_m'] * 100:.1f} cm\n"
            f"marked voxel y = {wrap['source_y_m'] * 100:.1f} cm"
        ),
    )
    _scale_bar(axes[0])

    _draw_k(
        axes[1],
        wrap["samples"],
        coverage["fov_y_m"],
        coverage["fov_x_m"],
        ky_lim=ky_lim,
        kx_lim=kx_lim,
        full_n_phase=n_phase,
        full_n_read=n_read,
        full_fov_y=fov_y,
        full_fov_x=fov_x,
    )
    axes[1].set_title("Larger ky step, same pixel")
    axes[1].set_xlabel(r"$k_x$ (1/m)")
    axes[1].set_ylabel(r"$k_y$ (1/m)")
    _box(
        axes[1],
        _minus(
            f"Δky = {abs(coverage['delta_ky_per_m']):.2f} 1/m\n"
            f"full plane Δky = {1.0 / fov_y:.2f} 1/m\n"
            f"pixel {_fmt_mm(coverage['delta_y_m'])} mm\n"
            f"{coverage['n_phase']} ky lines"
        ),
    )
    _ky_step_inset(axes[1], wrap["samples"], coverage["fov_y_m"], coverage["fov_x_m"])

    image_artist = _draw_image(
        axes[2],
        wrap["image"],
        coverage["fov_y_m"],
        coverage["fov_x_m"],
        vmin=0.0,
        vmax=vmax,
    )
    axes[2].plot(wrap["wrapped_x_m"] * 100.0, wrap["wrapped_y_m"] * 100.0, marker="o", ms=5, color=RED, zorder=6)
    axes[2].set_title("Tissue from outside wraps along y")
    axes[2].set_xlabel("x (cm)")
    _box(
        axes[2],
        _minus(
            f"marked voxel lands at\n"
            f"y = {wrap['wrapped_y_m'] * 100:.1f} cm\n"
            f"shift {wrap['wrap_distance_y_m'] * 100:+.1f} cm = one FOV\n"
            f"value there {wrap['wrapped_pd']:.2f}"
        ),
        loc="upper left",
    )
    _scale_bar(axes[2])
    fig.colorbar(image_artist, ax=axes[2], fraction=0.046, pad=0.03, label="real part")
    fig.suptitle(
        "F8  A larger ky step wraps tissue that does not fit in the phase-encode field of view\n"
        "FOV_y = 15.1 cm, pixel still 1.00 mm.  Fully sampled on that grid.  No apodization.  No zero-fill.",
        fontsize=12,
    )
    fig.savefig(path)
    plt.close(fig)


def render_f9_incoherent(path: Path, bundle: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    phantom = bundle["phantom"]
    incoh = bundle["incoherent"]
    fov_y = float(phantom["fov_y_m"])
    fov_x = float(phantom["fov_x_m"])
    n_phase, n_read = phantom["image"].shape
    ky_lim, kx_lim = _k_limits(fov_y, fov_x, n_phase, n_read)

    plt.close("all")
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.55), dpi=170, layout="constrained")
    _draw_k(
        axes[0],
        incoh["samples"],
        fov_y,
        fov_x,
        ky_lim=ky_lim,
        kx_lim=kx_lim,
        mask=incoh["mask"],
    )
    axes[0].set_title("Variable-density ky mask")
    axes[0].set_xlabel(r"$k_x$ (1/m)")
    axes[0].set_ylabel(r"$k_y$ (1/m)")
    _box(
        axes[0],
        _minus(
            f"{incoh['n_lines']} of {n_phase} ky lines\n"
            f"central {incoh['central_lines']} lines kept\n"
            "probability falls with |ky|\n"
            "blank lines were not acquired"
        ),
    )
    _draw_image(axes[1], incoh["image"], fov_y, fov_x, vmin=-0.2, vmax=1.15)
    axes[1].set_title("Noise-like aliasing on the tissue")
    axes[1].set_xlabel("x (cm)")
    axes[1].set_ylabel("y (cm)")
    _box(
        axes[1],
        _minus(
            f"RMS in tissue {incoh['rms_tissue']:.3f}\n"
            f"RMS in background {incoh['rms_background']:.3f}\n"
            "unacquired ky lines are zeros\n"
            "no apodization"
        ),
    )
    _scale_bar(axes[1])
    fig.suptitle(
        "F9  An irregular ky mask leaves noise-like aliasing on the tissue\n"
        "Seed 42.  Unacquired lines are zeros in the 217×181 matrix passed to fftshift(fft2).",
        fontsize=12,
    )
    fig.savefig(path)
    plt.close(fig)


def render_f10_motion(path: Path, bundle: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    phantom = bundle["phantom"]
    motion = bundle["motion"]
    fov_y = float(phantom["fov_y_m"])
    fov_x = float(phantom["fov_x_m"])
    n_phase, n_read = phantom["image"].shape
    ky_lim, kx_lim = _k_limits(fov_y, fov_x, n_phase, n_read)
    ghost = motion["ghost"]
    shifts = np.asarray(motion["shifts_m"])

    plt.close("all")
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.55), dpi=170, layout="constrained")
    artist = _draw_scalar_k(
        axes[0],
        motion["phase"],
        fov_y,
        fov_x,
        ky_lim=ky_lim,
        kx_lim=kx_lim,
        cmap="twilight",
        vmin=-np.pi,
        vmax=np.pi,
    )
    axes[0].set_title("Phase added to each ky line")
    axes[0].set_xlabel(r"$k_x$ (1/m)")
    axes[0].set_ylabel(r"$k_y$ (1/m)")
    _box(
        axes[0],
        _minus(
            f"dx = {MOTION_AMPLITUDE_M * 1e3:.1f} mm · cos(2π n / {MOTION_PERIOD_LINES})\n"
            f"shifts {shifts.min() * 1e3:.2f} to {shifts.max() * 1e3:.2f} mm\n"
            "|sample| is unchanged\n"
            "phase = −2π kx dx"
        ),
    )
    fig.colorbar(artist, ax=axes[0], fraction=0.046, pad=0.03, label="added phase (rad)")

    _draw_image(axes[1], motion["image"], fov_y, fov_x, vmin=-0.25, vmax=1.3)
    y_a = -2.0
    y_b = y_a + ghost["lag_m"] * 100.0
    x_b = -8.2
    axes[1].annotate(
        "",
        xy=(x_b, y_b),
        xytext=(x_b, y_a),
        arrowprops=dict(arrowstyle="<->", color=RED, lw=1.0),
    )
    axes[1].text(
        x_b + 0.25,
        0.5 * (y_a + y_b),
        _minus(f"{ghost['lag_m'] * 100:.1f} cm"),
        color=RED,
        fontsize=8,
        va="center",
        ha="left",
        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="#e2e2e2", lw=0.4),
    )
    axes[1].set_title("Ghosts stacked along the phase encode")
    axes[1].set_xlabel("x (cm)")
    axes[1].set_ylabel("y (cm)")
    _box(
        axes[1],
        _minus(
            f"period {MOTION_PERIOD_LINES} line spacings\n"
            f"measured lag {ghost['lag_samples']} pixels\n"
            f"= {ghost['lag_m'] * 100:.2f} cm\n"
            f"FOV_y / {MOTION_PERIOD_LINES} = {fov_y / MOTION_PERIOD_LINES * 100:.2f} cm"
        ),
    )
    _scale_bar(axes[1])
    fig.suptitle(
        "F10  Periodic translation along the readout leaves ghosts along y\n"
        "Each phase-encode step multiplies its ky line by exp(−i 2π kx dx).  fftshift(fft2), no apodization.",
        fontsize=12,
    )
    fig.savefig(path)
    plt.close(fig)


def render_f11_spike(path: Path, bundle: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    phantom = bundle["phantom"]
    spike = bundle["spike"]
    fov_y = float(phantom["fov_y_m"])
    fov_x = float(phantom["fov_x_m"])
    n_phase, n_read = phantom["image"].shape
    ky_lim, kx_lim = _k_limits(fov_y, fov_x, n_phase, n_read)
    row = spike["difference"][n_phase // 2, :]

    plt.close("all")
    fig = plt.figure(figsize=(12.4, 8.3), dpi=170, layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=[1.2, 0.72])
    ax_k = fig.add_subplot(grid[0, 0])
    _draw_k(ax_k, spike["samples"], fov_y, fov_x, ky_lim=ky_lim, kx_lim=kx_lim)
    ax_k.plot(
        spike["kx_per_m"],
        spike["ky_per_m"],
        marker="o",
        ms=11,
        mfc="none",
        mec="white",
        mew=1.4,
        zorder=6,
    )
    ax_k.set_title("One sample increased by 0.16")
    ax_k.set_xlabel(r"$k_x$ (1/m)")
    ax_k.set_ylabel(r"$k_y$ (1/m)")
    _box(
        ax_k,
        _minus(
            f"ky = {spike['ky_per_m']:.2f} 1/m\n"
            f"kx = {spike['kx_per_m']:.2f} 1/m\n"
            f"stored index {SPIKE_INDEX[0]}, {SPIKE_INDEX[1]}\n"
            "white circle marks the spike"
        ),
    )
    ax_i = fig.add_subplot(grid[0, 1])
    _draw_image(ax_i, spike["image"], fov_y, fov_x, vmin=-0.22, vmax=1.22)
    ax_i.set_title("Diagonal stripes across the slice")
    ax_i.set_xlabel("x (cm)")
    ax_i.set_ylabel("y (cm)")
    _box(
        ax_i,
        _minus(
            f"period along x {_fmt_mm(spike['period_x_m'])} mm\n"
            f"period along y {_fmt_mm(spike['period_y_m'])} mm\n"
            "added amplitude 0.16"
        ),
    )
    _scale_bar(ax_i)

    ax = fig.add_subplot(grid[1, :])
    ax.axhline(0.0, color="#d0d0d0", lw=0.6, zorder=0)
    ax.plot(bundle["x_m"] * 100.0, row, color=RED, lw=1.15)
    ax.set_xlim(float(bundle["x_m"][0]) * 100.0, float(bundle["x_m"][-1]) * 100.0)
    ax.set_ylim(-0.22, 0.22)
    ax.set_xlabel("x (cm)")
    ax.set_ylabel("difference")
    ax.set_title(
        _minus(
            f"Central row of the spike minus the fully sampled image.  "
            f"Peak spacing {_fmt_mm(spike['period_x_m'])} mm = 1/|kx|."
        )
    )
    _polish(ax)
    fig.suptitle(
        "F11  Corrupting one k-space sample paints diagonal stripes on the tissue\n"
        "The reconstruction is fftshift(fft2) of the corrupted plane.  No apodization.  No zero-fill.",
        fontsize=12,
    )
    fig.savefig(path)
    plt.close(fig)


def render_f12_zipper(path: Path, bundle: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    phantom = bundle["phantom"]
    zipper = bundle["zipper"]
    fov_y = float(phantom["fov_y_m"])
    fov_x = float(phantom["fov_x_m"])
    n_phase, n_read = phantom["image"].shape
    ky_lim, kx_lim = _k_limits(fov_y, fov_x, n_phase, n_read)
    amp = ZIPPER_AMPLITUDE

    plt.close("all")
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.55), dpi=170, layout="constrained")
    artist = _draw_scalar_k(
        axes[0],
        np.real(zipper["added"]),
        fov_y,
        fov_x,
        ky_lim=ky_lim,
        kx_lim=kx_lim,
        cmap="coolwarm",
        vmin=-amp,
        vmax=amp,
    )
    axes[0].set_title("Interference added at one readout frequency")
    axes[0].set_xlabel(r"$k_x$ (1/m)")
    axes[0].set_ylabel(r"$k_y$ (1/m)")
    _box(
        axes[0],
        _minus(
            f"A = {amp:.1e} on every sample\n"
            f"Δf = {zipper['delta_f_Hz']:.1f} Hz\n"
            f"x0 = {ZIPPER_X_M * 100:.1f} cm\n"
            "phase changes with ky"
        ),
    )
    fig.colorbar(artist, ax=axes[0], fraction=0.046, pad=0.03, label="real part of the added term")

    _draw_image(axes[1], zipper["image"], fov_y, fov_x, vmin=-0.55, vmax=1.35)
    x_cm = zipper["x_m"] * 100.0
    axes[1].set_title("A line along the phase encode")
    axes[1].set_xlabel("x (cm)")
    axes[1].set_ylabel("y (cm)")
    _box(
        axes[1],
        _minus(
            f"line at x = {x_cm:+.2f} cm\n"
            f"RMS on that column {zipper['rms_line']:.3f}\n"
            f"neighbor RMS {zipper['rms_neighbor']:.1e}\n"
            "no apodization, no zero-fill"
        ),
    )
    _scale_bar(axes[1])
    fig.suptitle(
        "F12  Narrowband readout interference, with a ky-dependent phase, makes a zipper\n"
        "The added term is A exp(−i 2π kx x0) exp(i φ(ky)).  The image is fftshift(fft2) of the sum.",
        fontsize=12,
    )
    fig.savefig(path)
    plt.close(fig)


def _json_profile(profile: dict) -> dict:
    skip = {"axis_m", "values"}
    out = {key: value for key, value in profile.items() if key not in skip}
    # Keep the measured samples. They are the profile the figure draws.
    out["axis_m"] = profile["axis_m"]
    out["values"] = profile["values"]
    return out


def _partial_fourier_record(bundle: dict) -> dict:
    partial = bundle["partial_fourier"]
    weights = np.asarray(partial["weights"])
    n_phase = int(bundle["phantom"]["image"].shape[0])
    return {
        "rule": (
            "A contiguous ky block that includes ky = 0 and every negative ky "
            "line. The high positive ky lines are not acquired. The kept count "
            "is the integer nearest to 5/8 of 217."
        ),
        "n_lines_acquired": int(partial["n_keep"]),
        "n_lines_full": n_phase,
        "fraction": float(partial["n_keep"]) / n_phase,
        "missing_side": "positive ky",
        "ky_kept_max_per_m": float(partial["ky_cut_per_m"]),
        "ky_missing_min_per_m": float(partial["ky_missing_min_per_m"]),
        "ky_missing_max_per_m": float(partial["ky_missing_max_per_m"]),
        "profile_x_m": float(partial["profile_x_m"]),
        "zero_fill": {
            "reconstruction": (
                "fftshift(fft2) of the 217×181 matrix with the unacquired ky "
                "lines set to zero. No apodization. No phase correction. "
                "These zeros are absent samples in the acquired matrix. They "
                "are not a zero-fill that interpolates a fully sampled plane "
                "onto a finer grid."
            ),
            "apodization": "none",
            "phase_correction": "none",
            "displayed_part": "real part",
            "profile": _json_profile(partial["profile"]),
            "full_rise_10_90_m": float(partial["full_profile"]["rise_10_90_m"]),
            "imag_peak": float(partial["imag_peak"]),
            "imag_peak_y_m": float(partial["imag_peak_y_m"]),
        },
        "conjugate_fill": {
            "reconstruction": (
                "Each missing sample is replaced by the conjugate of the "
                "sample at the opposite (ky, kx), then fftshift(fft2). "
                "The proton-density map is real, so this symmetry holds."
            ),
            "max_abs_error": float(partial["conjugate_max_abs_error"]),
        },
        "homodyne": {
            "reconstruction": (
                "Step weights: 2 on the acquired ky lines that have no "
                "partner, 1 on the symmetric band |ky| at or below the kept "
                "maximum, 0 on the missing lines. The low-resolution phase "
                "is the angle of that symmetric band. The image is the real "
                "part after multiplying by exp(−i phase)."
            ),
            "weight_counts": {
                "0": int(np.sum(np.isclose(weights, 0.0))),
                "1": int(np.sum(np.isclose(weights, 1.0))),
                "2": int(np.sum(np.isclose(weights, 2.0))),
            },
            "max_abs_error": float(partial["homodyne_max_abs_error"]),
        },
    }


def _window_record(bundle: dict) -> dict:
    window = bundle["window"]
    bare = bundle["truncations"][TRUNCATION_MILD]["profile"]
    apod = window["profile"]
    return {
        "rule": (
            "Separable Hamming window on the same 109×91 block used for the "
            "mild truncation. The window is 0.54 − 0.46 cos(2π i / (N − 1)), "
            "so the center sample, k = 0, has weight 1 and each endpoint has "
            "weight 0.08."
        ),
        "window": "hamming",
        "matrix": [int(WINDOW_MATRIX[0]), int(WINDOW_MATRIX[1])],
        "reconstruction": (
            "fftshift(fft2) of the windowed 109×91 block alone. The field of "
            "view is unchanged. No zero-fill. The Hamming window is the apodization."
        ),
        "center_weight": float(window["weights_y"][len(window["weights_y"]) // 2]),
        "edge_weight": float(window["weights_y"][0]),
        "profile_y_m": float(bundle["profile_x"]["coordinate_m"]),
        "unwindowed_ripple": float(bare["ripple"]),
        "windowed_ripple": float(apod["ripple"]),
        "unwindowed_rise_10_90_m": float(bare["rise_10_90_m"]),
        "windowed_rise_10_90_m": float(apod["rise_10_90_m"]),
        "unwindowed_undershoot": float(bare["undershoot_value"]),
        "windowed_undershoot": float(apod["undershoot_value"]),
        "profile": _json_profile(apod),
    }


def _phase_wrap_record(bundle: dict) -> dict:
    wrap = bundle["phase_wrap"]
    return {
        "rule": (
            "FOV_y shrinks, the pixel stays 1 mm, and |Δky| grows. The "
            "samples are the DFT of the head after it has been folded into "
            "that field of view. FOV_x is unchanged."
        ),
        "coverage": wrap["coverage"],
        "source_y_m": wrap["source_y_m"],
        "source_x_m": wrap["source_x_m"],
        "source_pd": wrap["source_pd"],
        "wrapped_y_m": wrap["wrapped_y_m"],
        "wrapped_x_m": wrap["wrapped_x_m"],
        "wrapped_pd": wrap["wrapped_pd"],
        "wrap_distance_y_m": wrap["wrap_distance_y_m"],
        "wrap_distance_x_m": wrap["wrap_distance_x_m"],
        "head_y_min_m": bundle["extent"]["y_min_m"],
        "head_y_max_m": bundle["extent"]["y_max_m"],
        "apodization": "none",
        "zero_filling": "none",
    }


def _incoherent_record(bundle: dict) -> dict:
    incoh = bundle["incoherent"]
    n_phase = int(bundle["phantom"]["image"].shape[0])
    return {
        "rule": (
            "Variable-density random ky mask, seed 42. The central 31 lines, "
            "including ky = 0, are kept. Each other line is kept with "
            "probability 0.55 (1 − |ky|/ky_max)^1.2 + 0.12. Unacquired lines "
            "are zeros in the 217×181 matrix passed to fftshift(fft2). "
            "This is not the regular every-other-line mask."
        ),
        "seed": int(bundle["seed"]),
        "n_lines_acquired": int(incoh["n_lines"]),
        "n_lines_full": n_phase,
        "fraction": float(incoh["n_lines"]) / n_phase,
        "central_lines": int(incoh["central_lines"]),
        "probability": "0.55 * (1 - |ky|/ky_max)**1.2 + 0.12",
        "gap_values_samples": incoh["gap_values"],
        "rms_tissue_pd_above_0.2": float(incoh["rms_tissue"]),
        "rms_background_pd_below_0.05": float(incoh["rms_background"]),
        "max_abs_difference": float(incoh["max_abs_diff"]),
        "apodization": "none",
        "zero_filling": "none",
        "not_simulated_adc": True,
    }


def _motion_record(bundle: dict) -> dict:
    motion = bundle["motion"]
    shifts = np.asarray(motion["shifts_m"])
    ghost = motion["ghost"]
    fov_y = float(bundle["phantom"]["fov_y_m"])
    return {
        "rule": (
            "Between phase-encode steps the object is translated along the "
            "readout by A cos(2π n / period). The shift is a line-dependent "
            "phase exp(−i 2π kx dx). Ghosts lie along y. |sample| is unchanged. "
            "The picture is fftshift(fft2), with no apodization and no zero-fill."
        ),
        "amplitude_m": MOTION_AMPLITUDE_M,
        "period_lines": MOTION_PERIOD_LINES,
        "shift_min_m": float(shifts.min()),
        "shift_max_m": float(shifts.max()),
        "predicted_spacing_m": fov_y / MOTION_PERIOD_LINES,
        "measured_lag_samples": int(ghost["lag_samples"]),
        "measured_lag_m": float(ghost["lag_m"]),
        "readout_lag_samples": int(ghost["readout_lag_samples"]),
        "difference_correlation": float(ghost["correlation"]),
        "measurement": (
            "Positive phase-encode lag that maximizes the circular "
            "cross-correlation of the still image with (motion − still). "
            "At each y lag the best readout lag is used."
        ),
        "apodization": "none",
        "zero_filling": "none",
        "not_simulated_adc": True,
    }


def _spike_record(bundle: dict) -> dict:
    spike = bundle["spike"]
    original = spike["original"]
    return {
        "rule": (
            "One stored sample is increased by a real constant. The picture "
            "is fftshift(fft2) of that plane, with no apodization and no zero-fill. "
            "The stripe periods are the median spacing of positive peaks on the "
            "central row and the central column of the difference from the "
            "fully sampled image."
        ),
        "index_ky_kx": [int(SPIKE_INDEX[0]), int(SPIKE_INDEX[1])],
        "ky_per_m": float(spike["ky_per_m"]),
        "kx_per_m": float(spike["kx_per_m"]),
        "amplitude_added": SPIKE_AMPLITUDE,
        "original_real": float(np.real(original)),
        "original_imag": float(np.imag(original)),
        "period_x_m": float(spike["period_x_m"]),
        "period_y_m": float(spike["period_y_m"]),
        "expected_period_x_m": 1.0 / abs(float(spike["kx_per_m"])),
        "expected_period_y_m": 1.0 / abs(float(spike["ky_per_m"])),
        "apodization": "none",
        "zero_filling": "none",
        "not_simulated_adc": True,
    }


def _zipper_record(bundle: dict) -> dict:
    zipper = bundle["zipper"]
    return {
        "rule": (
            "A narrowband term A exp(−i 2π kx x0) exp(i φ(ky)) is added to "
            "every sample. φ is drawn independently for each ky line from "
            "Generator(seed), uniform on [0, 2π). The picture is fftshift(fft2) "
            "of the sum, with no apodization and no zero-fill."
        ),
        "amplitude": ZIPPER_AMPLITUDE,
        "x0_m": ZIPPER_X_M,
        "delta_f_Hz": float(zipper["delta_f_Hz"]),
        "line_x_m": float(zipper["x_m"]),
        "line_column": int(zipper["column"]),
        "rms_on_line": float(zipper["rms_line"]),
        "rms_neighbor": float(zipper["rms_neighbor"]),
        "phase": "uniform on [0, 2π) per ky line, numpy Generator seed 42",
        "seed": int(bundle["seed"]),
        "apodization": "none",
        "zero_filling": "none",
        "not_simulated_adc": True,
    }


def teaching_document(bundle: dict) -> dict:
    phantom = bundle["phantom"]
    image = phantom["image"]
    fov_y = float(phantom["fov_y_m"])
    fov_x = float(phantom["fov_x_m"])
    meta = phantom["meta"]
    channels = {
        name: {
            "max": float(array.max()),
            "sum": float(array.sum()),
            "nonzero": int(np.count_nonzero(array)),
        }
        for name, array in phantom["channels"].items()
    }
    mild = bundle["truncations"][TRUNCATION_MILD]
    strong = bundle["truncations"][TRUNCATION_STRONG]
    sequence = bundle["sequence"]
    return {
        "method": "brain_cartesian_fourier_samples",
        "scope": SCOPE,
        "claim": CLAIM,
        "title_zh": TITLE_ZH,
        "seed": int(bundle["seed"]),
        "packages": bundle["versions"],
        "parameters_note": PARAMETERS_NOTE,
        "sign_convention": SIGN_CONVENTION,
        "phantom": {
            "name": "BrainWeb subject 04",
            "kind": "educational digital phantom",
            "not_scanner_data": True,
            "citation_as_used_by_the_slice_export": "Collins et al., NeuroImage 1998",
            "phantom_paper": (
                "Collins DL, Zijdenbos AP, Kollokian V, Sled JG, Kabani NJ, "
                "Holmes CJ, Evans AC. Design and construction of a realistic "
                "digital brain phantom. IEEE Transactions on Medical Imaging. "
                "1998;17(3):463–468. doi:10.1109/42.712135"
            ),
            "brainweb_paper": (
                "Cocosco CA, Kollokian V, Kwan RKS, Evans AC. BrainWeb: Online "
                "Interface to a 3D MRI Simulated Brain Database. NeuroImage. "
                "1997;5(4):S425."
            ),
            "file": "fid_to_image/data/brainweb_subj04_slice182_sub2.npz",
            "sha256": phantom["sha256"],
            "source_url": SOURCE_URL,
            "raw_url": RAW_URL,
            "source_note": meta["source"],
            "slice_idx": meta["slice_idx"],
            "subsample": meta["subsample"],
            "original_size": meta["original_size"],
            "plane": meta["plane"],
            "axis": meta["axis"],
            "display": meta["display"],
            "pixel_m": PIXEL_M,
            "pixel_note": (
                "The export describes a 0.5 mm grid (original size 362 × 434 × 362) "
                "and an in-plane subsample of 2, so the stored pixel is 1 mm."
            ),
            "npz_shape_xy": phantom["npz_shape"],
            "acquisition_shape_yx": [int(image.shape[0]), int(image.shape[1])],
            "orientation": (
                "The file is (X, Y) = (left–right, posterior–anterior). "
                "The acquisition image is the transpose: rows are phase encode "
                "(posterior–anterior, +y anterior) and columns are readout (left–right)."
            ),
            "channels": channels,
            "pd_definition": "pd_wm + pd_gm + pd_csf",
            "pd_max": float(image.max()),
            "pd_sum": float(image.sum()),
            "nominal_peak_pd": {"wm": 0.70, "gm": 0.80, "csf": 1.00},
            "extent_pd_above_0.05": bundle["extent"],
            "omitted_tissues": (
                "The file has white matter, gray matter, and CSF only. "
                "Skull, scalp, and fat are not in this slice."
            ),
        },
        "samples": {
            "kind": "discrete_fourier_transform",
            "not_simulated_adc": True,
            "formula": "S(kx, ky) = sum_r PD(r) exp(-i 2π (kx x + ky y)) / N",
            "storage": (
                "Index (0, 0) is k = 0, so fftshift(fft2(S)) equals the image. "
                "Played order, +k first, is fftshift of this array."
            ),
            "relaxation": "not included",
            "noise": "none",
            "chemical_shift": "Water is on resonance. No chemical shift is applied.",
            "apodization": "none",
            "zero_filling": "none",
            "roundtrip_max_abs_error": float(np.max(np.abs(bundle["image"] - image))),
            "imag_max_abs": float(np.max(np.abs(np.imag(bundle["image"])))),
            "explicit_checks": bundle["fourier_checks"],
        },
        "reconstruction": {
            "transform": "numpy.fft.fftshift(numpy.fft.fft2)",
            "apodization": "none",
            "zero_filling": "none",
            "displayed_part": "real part. The imaginary part is roundoff.",
        },
        "field": {
            "B0_tesla": B0_TESLA,
            "gamma_bar_1H_Hz_per_T": GAMMA_BAR_1H_HZ_PER_T,
            "f0_Hz": F0_HZ,
            "water_ppm": WATER_PPM,
            "water_on_resonance_Hz": 0.0,
            "dwell_s": DWELL_S,
            "readout_sign": READOUT_SIGN,
        },
        "reference": _coverage_record(image.shape[0], image.shape[1], fov_y, fov_x),
        "truncation": {
            "rule": (
                "Central odd block of the full plane. Δk is unchanged, so the "
                "field of view is unchanged and the pixel grows as FOV/N. "
                "k = 0 stays in the block. The FFT is of that block alone."
            ),
            "profile_y_m": float(bundle["profile_x"]["coordinate_m"]),
            "profile_y_index": PROFILE_Y_INDEX,
            "mild": {
                "coverage": mild["coverage"],
                "profile": _json_profile(mild["profile"]),
            },
            "strong": {
                "coverage": strong["coverage"],
                "profile": _json_profile(strong["profile"]),
            },
        },
        "directional": {
            "rule": (
                "One axis keeps every sample of the full plane. The other axis "
                "keeps only its central samples. The blur follows the truncated axis."
            ),
            "ky": {
                "coverage": bundle["directional"]["ky"]["coverage"],
                "profile": _json_profile(bundle["directional"]["ky"]["profile"]),
                "full_profile_rise_10_90_m": bundle["directional"]["ky"]["full_profile"]["rise_10_90_m"],
            },
            "kx": {
                "coverage": bundle["directional"]["kx"]["coverage"],
                "profile": _json_profile(bundle["directional"]["kx"]["profile"]),
                "full_profile_rise_10_90_m": bundle["directional"]["kx"]["full_profile"]["rise_10_90_m"],
            },
        },
        "aliasing": {
            "rule": (
                "FOV_x shrinks, the pixel stays 1 mm, and Δkx grows. "
                "The samples are the DFT of the head after it has been folded "
                "into that field of view, which is the Fourier transform of the "
                "original map at the coarser kx grid."
            ),
            "coverage": bundle["alias"]["coverage"],
            "source_y_m": bundle["alias"]["source_y_m"],
            "source_x_m": bundle["alias"]["source_x_m"],
            "source_pd": bundle["alias"]["source_pd"],
            "wrapped_y_m": bundle["alias"]["wrapped_y_m"],
            "wrapped_x_m": bundle["alias"]["wrapped_x_m"],
            "wrapped_pd": bundle["alias"]["wrapped_pd"],
            "wrap_distance_x_m": bundle["alias"]["wrap_distance_x_m"],
            "wrap_distance_y_m": bundle["alias"]["wrap_distance_y_m"],
            "head_x_min_m": bundle["extent"]["x_min_m"],
            "head_x_max_m": bundle["extent"]["x_max_m"],
        },
        "replicas": {
            "rule": (
                "Every other centered ky line is kept, including ky = 0. "
                "The outer |ky| is the full-plane outer sample. Unacquired "
                "lines are zeros in the matrix passed to fftshift(fft2). "
                "Those zeros are skipped phase-encode steps. They are not "
                "the zero-fill used to interpolate a fully sampled plane."
            ),
            "stride": REPLICA_STRIDE,
            "n_lines_acquired": bundle["replica"]["n_lines"],
            "n_lines_full": int(image.shape[0]),
            "delta_ky_acquired_per_m": -2.0 / fov_y,
            "outer_ky_per_m": outer_k(image.shape[0], fov_y),
            "lag_samples": bundle["replica"]["lag"]["lag_samples"],
            "lag_m": bundle["replica"]["lag"]["lag_m"],
            "fov_y_over_2_m": 0.5 * fov_y,
            "primary_correlation": bundle["replica"]["lag"]["primary_correlation"],
            "replica_correlation": bundle["replica"]["lag"]["replica_correlation"],
            "correlation_ratio": bundle["replica"]["lag"]["correlation_ratio"],
            "apodization": "none",
            "zero_filling": "none",
        },
        "partial_fourier": _partial_fourier_record(bundle),
        "window": _window_record(bundle),
        "phase_wrap": _phase_wrap_record(bundle),
        "incoherent": _incoherent_record(bundle),
        "motion": _motion_record(bundle),
        "spike": _spike_record(bundle),
        "zipper": _zipper_record(bundle),
        "omitted": (
            "Chemical shift, opposed-phase cancellation, and susceptibility "
            "are not computed. This slice has no fat and no field map."
        ),
        "sequence": None
        if sequence is None
        else {
            "builder": "fid_to_image.brain_kspace_artifacts.cartesian_sequence",
            "reference": sequence["reference"],
            "alias_played_ky_max_abs_error_per_m": sequence["alias"]["played_ky_max_abs_error_per_m"],
            "alias_kx_center_per_m": sequence["alias"]["kx_center_per_m"],
            "alias_g_abs_mT_per_m": sequence["alias"]["g_abs_mT_per_m"],
            "truncation_mild_played_ky_max_abs_error_per_m": sequence["truncation_mild"][
                "played_ky_max_abs_error_per_m"
            ],
            "one_spin": sequence["one_spin"],
            "note": (
                "The reference, the 12.1 cm field of view, and the 109×91 "
                "truncation are pypulseq sequences. calculate_kspace is "
                "compared with played_ordinates. The one-spin trace is a "
                "simulated ADC. The brain samples are not."
            ),
        },
        "figures": list(FIGURE_NAMES),
    }


def write_json(path: Path, document: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=2) + "\n")


def run_all_figures(*, seed: int = DEMO_SEED, out_dir: Path, with_sequence: bool = True) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle = compute(seed=seed, with_sequence=with_sequence)
    names = list(FIGURE_NAMES)
    with plt.rc_context(_RC):
        render_f1_reference(out_dir / names[0], bundle)
        render_f2_truncation(out_dir / names[1], bundle)
        render_f3_directional(out_dir / names[2], bundle)
        render_f4_alias(out_dir / names[3], bundle)
        render_f5_replicas(out_dir / names[4], bundle)
        render_f6_partial_fourier(out_dir / names[5], bundle)
        render_f7_window(out_dir / names[6], bundle)
        render_f8_phase_wrap(out_dir / names[7], bundle)
        render_f9_incoherent(out_dir / names[8], bundle)
        render_f10_motion(out_dir / names[9], bundle)
        render_f11_spike(out_dir / names[10], bundle)
        render_f12_zipper(out_dir / names[11], bundle)
    document = teaching_document(bundle)
    write_json(out_dir / "brain_kspace_artifacts.json", document)
    bundle["figure_names"] = names
    bundle["document"] = document
    return bundle


__all__ = [
    "ALIAS_MATRIX",
    "CLAIM",
    "DATA_PATH",
    "DEMO_SEED",
    "DIRECTIONAL_KX",
    "DIRECTIONAL_KY",
    "TITLE_ZH",
    "TRUNCATION_MILD",
    "TRUNCATION_STRONG",
    "cartesian_sequence",
    "compute",
    "fourier_samples",
    "load_phantom",
    "reconstruct",
    "run_all_figures",
]
