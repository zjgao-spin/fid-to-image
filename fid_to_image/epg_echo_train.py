"""Extended phase graphs: stimulated echoes, CPMG trains, and T1 storage.

A matrix EPG follows Weigel 2015: states F+, F−, and Z, an RF rotation,
a gradient shift of the dephasing order, and T1/T2 relaxation. Echo
amplitudes are checked against a multi-isochromat Bloch ensemble simulated
with pypulseq and MRzero-Core ``isochromat_sim``.

Teaching T1 and T2. One spoiler cycle per interval. No B1+ map, no slice
profile, no diffusion, and no measured-tissue claim.

Analytical exp(−t/T2) is a comparison for the 180° train. The solid curves
are the EPG. Bloch points are the independent check.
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
import pypulseq as pp
import torch
from matplotlib import font_manager
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from fid_to_image.fid_spectrum import (
    B0_TESLA,
    F0_HZ,
    GAMMA_BAR_1H_HZ_PER_T,
    WATER_PPM,
)

DEMO_SEED = 42
PD = 1.0
T1_S = 1.0
T2_S = 0.150
T1_COMPARE_S = 0.400
T2DASH_S = 1.0e6
DIFFUSION = 0.0
B1 = 1.0
SPIN_COUNT = 1
RF_DURATION_S = 200e-6
N_ISOCHROMATS = 64
FOV_M = 0.16
SPOILER_AREA_PER_M = 1.0 / FOV_M
SPOILER_DURATION_S = 1.0e-3
NYQUIST_PER_M = 1.0e6
ESP_S = 0.020
N_ECHOES = 16
TAU_S = 0.020
TM_MAIN_S = 0.200
TM_SWEEP_S = (0.050, 0.100, 0.200, 0.400, 0.800)
FLIP_EXC_DEG = 90.0
FLIP_REF_DEG = (180.0, 120.0, 90.0)
CPMG_EXC_PHASE = 0.0
CPMG_REF_PHASE = 0.5 * np.pi
HEATMAP_FLIP_DEG = 120.0
N_MAX_DEFAULT = 48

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
PURPLE = "#7B6BA8"
INK = "#1a1a1a"
MUTED = "#5c5c5c"
PALE = "#f6f4f1"

TITLE_ZH = "扩展相位图：受激回波、回波链和纵向存储"
HEADING = "Extended phase graphs"

SCOPE = (
    "A matrix EPG tracks F+, F−, and Z through RF mixing, gradient shifts, "
    "and relaxation. A three-pulse train forms a spin echo and a stimulated "
    "echo. A CPMG train with 180°, 120°, and 90° refocusing shows pure T2 "
    "decay and stimulated-echo pathways stored in Z. Echo amplitudes are "
    "checked against a dephased Bloch ensemble."
)

PARAMETERS_NOTE = (
    "B0 = 3.0 T, γ/(2π) = 42.576 MHz/T, water 4.70 ppm = 0 Hz. "
    "PD = 1. T1 = 1.0 s and T2 = 150 ms are teaching values, not measured "
    "tissue values. Starts from equilibrium, Mz = 1. Seed 42. "
    "The verification ensemble is 64 water isochromats over 16 cm. "
    "Each interval plays one spoiler cycle."
)

NOT_THIS_ARTICLE = (
    "This article follows the Bloch steps with dephasing, echoes, and an "
    "echo train. It does not refit the FID, sampling, or encoding. It does "
    "not use a B1+ map, a slice profile, diffusion, or a steady-state fit. "
    "T2′ = 1e6 s. Teaching T1 and T2 are not measured tissue values."
)

FIGURE_NAMES = (
    "epg_diagram_states.png",
    "epg_stimulated_echo.png",
    "epg_cpmg_echo_train.png",
    "epg_state_heatmap.png",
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


def rf_matrix(flip_rad: float, phase_rad: float = 0.0) -> np.ndarray:
    """Weigel 2015 RF operator on (F+, F−, Z)."""
    alpha = float(flip_rad)
    phi = float(phase_rad)
    ca2 = np.cos(alpha / 2.0) ** 2
    sa2 = np.sin(alpha / 2.0) ** 2
    sa = np.sin(alpha)
    ep = np.exp(1j * phi)
    em = np.exp(-1j * phi)
    return np.array(
        [
            [ca2, (ep**2) * sa2, -1j * ep * sa],
            [(em**2) * sa2, ca2, 1j * em * sa],
            [-0.5j * em * sa, 0.5j * ep * sa, np.cos(alpha)],
        ],
        dtype=np.complex128,
    )


class EPG:
    """Configuration states F+_k, F−_k, and Z_k for k = 0 … n_max."""

    def __init__(
        self,
        *,
        n_max: int = N_MAX_DEFAULT,
        t1_s: float = T1_S,
        t2_s: float = T2_S,
        m0: float = PD,
    ):
        self.n_max = int(n_max)
        self.t1_s = float(t1_s)
        self.t2_s = float(t2_s)
        self.m0 = float(m0)
        self.fp = np.zeros(self.n_max + 1, dtype=np.complex128)
        self.fm = np.zeros(self.n_max + 1, dtype=np.complex128)
        self.z = np.zeros(self.n_max + 1, dtype=np.complex128)
        self.z[0] = self.m0

    def copy(self) -> "EPG":
        other = EPG(n_max=self.n_max, t1_s=self.t1_s, t2_s=self.t2_s, m0=self.m0)
        other.fp = self.fp.copy()
        other.fm = self.fm.copy()
        other.z = self.z.copy()
        return other

    def apply_rf(self, flip_rad: float, phase_rad: float = 0.0) -> None:
        operator = rf_matrix(flip_rad, phase_rad)
        for k in range(self.n_max + 1):
            mixed = operator @ np.array([self.fp[k], self.fm[k], self.z[k]])
            self.fp[k], self.fm[k], self.z[k] = mixed
        self.fm[0] = np.conjugate(self.fp[0])

    def apply_relax(self, tau_s: float) -> None:
        tau = float(tau_s)
        e2 = np.exp(-tau / self.t2_s)
        e1 = np.exp(-tau / self.t1_s)
        self.fp *= e2
        self.fm *= e2
        self.z[1:] *= e1
        self.z[0] = self.z[0] * e1 + self.m0 * (1.0 - e1)

    def apply_shift(self, dk: int = 1) -> None:
        """Shift F+ up and F− down by ``dk`` cycles. Z does not shift."""
        step = int(dk)
        if step < 0:
            raise ValueError(f"shift dk must be >= 0, got {dk}")
        if step == 0:
            return
        for _ in range(step):
            fp_old = self.fp.copy()
            fm_old = self.fm.copy()
            self.fp[1:] = fp_old[:-1]
            self.fp[0] = np.conjugate(fm_old[1]) if self.n_max >= 1 else 0.0
            self.fm[:-1] = fm_old[1:]
            self.fm[-1] = 0.0
            self.fm[0] = np.conjugate(self.fp[0])

    def apply_interval(self, tau_s: float, dk: int = 1) -> None:
        self.apply_relax(tau_s)
        self.apply_shift(dk)

    def echo(self) -> complex:
        return complex(self.fp[0])

    def echo_abs(self) -> float:
        return float(np.abs(self.fp[0]))

    def snapshot(self) -> dict[str, np.ndarray]:
        return {
            "fp": self.fp.copy(),
            "fm": self.fm.copy(),
            "z": self.z.copy(),
            "fp_abs": np.abs(self.fp),
            "fm_abs": np.abs(self.fm),
            "z_abs": np.abs(self.z),
        }


def simulate_cpmg_epg(
    refocus_deg: float,
    *,
    n_echoes: int = N_ECHOES,
    esp_s: float = ESP_S,
    t1_s: float = T1_S,
    t2_s: float = T2_S,
    record_states: bool = False,
) -> dict:
    """90° excitation, then ``n_echoes`` CPMG refocusing pulses."""
    epg = EPG(n_max=max(N_MAX_DEFAULT, 3 * int(n_echoes)), t1_s=t1_s, t2_s=t2_s)
    epg.apply_rf(np.deg2rad(FLIP_EXC_DEG), CPMG_EXC_PHASE)
    echoes = []
    states = []
    half = 0.5 * float(esp_s)
    for _ in range(int(n_echoes)):
        epg.apply_interval(half, dk=1)
        epg.apply_rf(np.deg2rad(float(refocus_deg)), CPMG_REF_PHASE)
        epg.apply_interval(half, dk=1)
        echoes.append(epg.echo())
        if record_states:
            states.append(epg.snapshot())
    echo_c = np.asarray(echoes, dtype=np.complex128)
    times = float(esp_s) * np.arange(1, int(n_echoes) + 1, dtype=np.float64)
    return {
        "refocus_deg": float(refocus_deg),
        "n_echoes": int(n_echoes),
        "esp_s": float(esp_s),
        "time_s": times,
        "echo": echo_c,
        "echo_abs": np.abs(echo_c),
        "states": states,
        "t2_curve": np.exp(-times / float(t2_s)),
    }


def simulate_stimulated_epg(
    *,
    tau_s: float = TAU_S,
    tm_s: float = TM_MAIN_S,
    t1_s: float = T1_S,
    t2_s: float = T2_S,
) -> dict:
    """90°–τ–90°–TM–90°–τ. Spin echo at 2τ, stimulated echo at 2τ+TM."""
    tau = float(tau_s)
    tm = float(tm_s)
    if tm <= tau:
        raise ValueError(f"mixing time must exceed tau, got TM={tm} tau={tau}")
    epg = EPG(t1_s=t1_s, t2_s=t2_s)
    epg.apply_rf(np.deg2rad(FLIP_EXC_DEG), 0.0)
    epg.apply_interval(tau, dk=1)
    epg.apply_rf(np.deg2rad(FLIP_EXC_DEG), 0.0)
    after_second = epg.snapshot()
    epg.apply_interval(tau, dk=1)
    spin_echo = epg.echo()
    epg.apply_relax(tm - tau)
    # The remaining mixing time still carries one spoiler cycle in the
    # Bloch sequence. Apply that shift after the spin-echo sample.
    epg.apply_shift(1)
    before_third = epg.snapshot()
    z1_tm = abs(before_third["z"][1])
    f1_tm = abs(before_third["fp"][1])
    epg.apply_rf(np.deg2rad(FLIP_EXC_DEG), 0.0)
    epg.apply_interval(tau, dk=1)
    stimulated = epg.echo()
    return {
        "tau_s": tau,
        "tm_s": tm,
        "t1_s": float(t1_s),
        "t2_s": float(t2_s),
        "spin_echo": spin_echo,
        "spin_echo_abs": float(np.abs(spin_echo)),
        "stimulated_echo": stimulated,
        "stimulated_echo_abs": float(np.abs(stimulated)),
        "z1_after_second": float(np.abs(after_second["z"][1])),
        "z1_before_third": float(z1_tm),
        "f1_before_third": float(f1_tm),
        "z1_t1_model": float(np.abs(after_second["z"][1]) * np.exp(-tm / float(t1_s))),
        "f1_t2_model": float(np.abs(after_second["fp"][1]) * np.exp(-tm / float(t2_s))),
    }


def mixing_curves_epg(
    *,
    tm_s: np.ndarray | None = None,
    t1_s: float = T1_S,
    t2_s: float = T2_S,
    tau_s: float = TAU_S,
) -> dict:
    """|Z1| and |F+1| across the mixing time, plus the stimulated-echo amplitude."""
    if tm_s is None:
        tm_s = np.linspace(TAU_S + 0.005, 0.80, 76)
    tm_s = np.asarray(tm_s, dtype=np.float64)
    z1 = []
    f1 = []
    ste = []
    z1_model = []
    f1_model = []
    for tm in tm_s:
        run = simulate_stimulated_epg(tau_s=tau_s, tm_s=float(tm), t1_s=t1_s, t2_s=t2_s)
        z1.append(run["z1_before_third"])
        f1.append(run["f1_before_third"])
        ste.append(run["stimulated_echo_abs"])
        z1_model.append(run["z1_t1_model"])
        f1_model.append(run["f1_t2_model"])
    return {
        "tm_s": tm_s,
        "z1": np.asarray(z1, dtype=np.float64),
        "f1": np.asarray(f1, dtype=np.float64),
        "stimulated_echo_abs": np.asarray(ste, dtype=np.float64),
        "z1_t1_model": np.asarray(z1_model, dtype=np.float64),
        "f1_t2_model": np.asarray(f1_model, dtype=np.float64),
        "t1_s": float(t1_s),
        "t2_s": float(t2_s),
    }


def _system() -> pp.Opts:
    return pp.Opts(
        max_grad=30,
        grad_unit="mT/m",
        max_slew=130,
        slew_unit="T/m/s",
        rf_dead_time=100e-6,
        adc_dead_time=20e-6,
        rf_raster_time=10e-6,
        grad_raster_time=10e-6,
        B0=B0_TESLA,
    )


class _SeqClock:
    """Place RF centers, spoilers, and ADC samples on a running clock."""

    def __init__(self):
        self.system = _system()
        self.seq = pp.Sequence(self.system)
        self.t = 0.0
        self.rf_block = float(self.system.rf_dead_time) + RF_DURATION_S
        self.rf_center = float(self.system.rf_dead_time) + 0.5 * RF_DURATION_S
        self.raster = float(self.system.grad_raster_time)

    def delay_until(self, t_target: float) -> None:
        dt = float(t_target) - self.t
        if dt < -1e-9:
            raise RuntimeError(f"negative delay {dt} s at t={self.t}")
        if dt <= 1e-15:
            return
        dt_r = round(dt / self.raster) * self.raster
        if dt_r <= 0:
            return
        self.seq.add_block(pp.make_delay(dt_r))
        self.t += dt_r

    def add_rf(self, flip_deg: float, phase_rad: float, t_center: float, use: str) -> None:
        self.delay_until(float(t_center) - self.rf_center)
        rf = pp.make_block_pulse(
            np.deg2rad(float(flip_deg)),
            system=self.system,
            duration=RF_DURATION_S,
            delay=self.system.rf_dead_time,
            phase_offset=float(phase_rad),
            use=use,
        )
        self.seq.add_block(rf)
        self.t += self.rf_block

    def add_spoiler(self, t_start: float) -> None:
        self.delay_until(t_start)
        spoil = pp.make_trapezoid(
            channel="x",
            area=SPOILER_AREA_PER_M,
            duration=SPOILER_DURATION_S,
            system=self.system,
        )
        self.seq.add_block(spoil)
        self.t += float(pp.calc_duration(spoil))

    def add_adc_sample(self, t_sample: float) -> None:
        dwell = 10e-6
        delay = float(self.system.adc_dead_time)
        self.delay_until(float(t_sample) - (delay + 0.5 * dwell))
        adc = pp.make_adc(
            num_samples=1,
            dwell=dwell,
            delay=delay,
            system=self.system,
        )
        self.seq.add_block(adc)
        self.t += float(pp.calc_duration(adc))

    def finish(self):
        ok, errors = self.seq.check_timing()
        if not ok:
            raise RuntimeError(f"sequence timing failed: {errors[:3]}")
        return self.seq


def build_cpmg_sequence(
    refocus_deg: float,
    *,
    n_echoes: int = N_ECHOES,
    esp_s: float = ESP_S,
):
    clock = _SeqClock()
    t_exc = clock.rf_center
    clock.add_rf(FLIP_EXC_DEG, CPMG_EXC_PHASE, t_exc, "excitation")
    for index in range(int(n_echoes)):
        t_ref = t_exc + (index + 0.5) * float(esp_s)
        t_echo = t_exc + (index + 1.0) * float(esp_s)
        clock.add_spoiler(clock.t + 0.4e-3)
        clock.add_rf(float(refocus_deg), CPMG_REF_PHASE, t_ref, "refocusing")
        clock.add_spoiler(clock.t + 0.4e-3)
        clock.add_adc_sample(t_echo)
    return clock.finish()


def build_stimulated_sequence(*, tau_s: float = TAU_S, tm_s: float = TM_MAIN_S):
    clock = _SeqClock()
    t1 = clock.rf_center
    t2 = t1 + float(tau_s)
    t3 = t2 + float(tm_s)
    t_se = t1 + 2.0 * float(tau_s)
    t_ste = t_se + float(tm_s)
    clock.add_rf(FLIP_EXC_DEG, 0.0, t1, "excitation")
    clock.add_spoiler(clock.t + 0.4e-3)
    clock.add_rf(FLIP_EXC_DEG, 0.0, t2, "excitation")
    clock.add_spoiler(clock.t + 0.4e-3)
    clock.add_adc_sample(t_se)
    clock.add_spoiler(clock.t + 0.4e-3)
    clock.add_rf(FLIP_EXC_DEG, 0.0, t3, "excitation")
    clock.add_spoiler(clock.t + 0.4e-3)
    clock.add_adc_sample(t_ste)
    return clock.finish()


def isochromat_positions() -> np.ndarray:
    """Uniform x over one field of view. Spacing FOV/N, one spoiler cycle."""
    index = np.arange(N_ISOCHROMATS, dtype=np.float64)
    return (index + 0.5) / float(N_ISOCHROMATS) * FOV_M - 0.5 * FOV_M


def ensemble_phantom(*, t1_s: float = T1_S, t2_s: float = T2_S) -> mr0.CustomVoxelPhantom:
    xs = isochromat_positions()
    pd = PD / float(N_ISOCHROMATS)
    return mr0.CustomVoxelPhantom(
        pos=[[float(x), 0.0, 0.0] for x in xs],
        PD=[pd] * N_ISOCHROMATS,
        T1=[float(t1_s)] * N_ISOCHROMATS,
        T2=[float(t2_s)] * N_ISOCHROMATS,
        T2dash=T2DASH_S,
        D=DIFFUSION,
        B0=[0.0] * N_ISOCHROMATS,
        B1=B1,
    )


def _write_seq(seq, prefix: str) -> Path:
    handle, name = tempfile.mkstemp(prefix=prefix, suffix=".seq")
    os.close(handle)
    path = Path(name)
    seq.write(str(path))
    return path


def simulate_ensemble(seq, *, seed: int, t1_s: float = T1_S, t2_s: float = T2_S) -> np.ndarray:
    """ADC samples of the dephased ensemble. samples_onres = 1."""
    _seed(seed)
    path = _write_seq(seq, "epg_ens_")
    try:
        mrseq = mr0.Sequence.import_file(
            str(path),
            exact_trajectories=True,
            backend="pulseq_rs",
            samples_offres=1,
            samples_slicesel=1,
            samples_onres=1,
        )
    finally:
        path.unlink(missing_ok=True)
    data = ensemble_phantom(t1_s=t1_s, t2_s=t2_s).build()
    data.voxel_pos = data.voxel_pos.float()
    # Custom phantoms report infinite Nyquist. A large Nyquist makes the
    # fallback voxel tiny, so intra-voxel dephasing does not smear the
    # prescribed one-cycle ensemble.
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
    samples = np.ascontiguousarray(signal.detach().cpu().numpy().reshape(-1))
    return samples.astype(np.complex128, copy=False)


def acquire_cpmg_bloch(
    refocus_deg: float,
    *,
    seed: int = DEMO_SEED,
    n_echoes: int = N_ECHOES,
    esp_s: float = ESP_S,
    t1_s: float = T1_S,
    t2_s: float = T2_S,
) -> dict:
    seq = build_cpmg_sequence(refocus_deg, n_echoes=n_echoes, esp_s=esp_s)
    samples = simulate_ensemble(seq, seed=seed, t1_s=t1_s, t2_s=t2_s)
    if samples.shape != (int(n_echoes),):
        raise RuntimeError(f"expected {n_echoes} CPMG samples, got {samples.shape}")
    times = float(esp_s) * np.arange(1, int(n_echoes) + 1, dtype=np.float64)
    return {
        "refocus_deg": float(refocus_deg),
        "time_s": times,
        "signal": samples,
        "echo_abs": np.abs(samples),
    }


def acquire_stimulated_bloch(
    *,
    seed: int = DEMO_SEED,
    tau_s: float = TAU_S,
    tm_s: float = TM_MAIN_S,
    t1_s: float = T1_S,
    t2_s: float = T2_S,
) -> dict:
    seq = build_stimulated_sequence(tau_s=tau_s, tm_s=tm_s)
    samples = simulate_ensemble(seq, seed=seed, t1_s=t1_s, t2_s=t2_s)
    if samples.shape != (2,):
        raise RuntimeError(f"expected spin echo and stimulated echo, got {samples.shape}")
    return {
        "tau_s": float(tau_s),
        "tm_s": float(tm_s),
        "t1_s": float(t1_s),
        "spin_echo": complex(samples[0]),
        "stimulated_echo": complex(samples[1]),
        "spin_echo_abs": float(np.abs(samples[0])),
        "stimulated_echo_abs": float(np.abs(samples[1])),
    }


def _max_abs_diff(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.max(np.abs(np.asarray(left) - np.asarray(right))))


def run_epg(*, seed: int = DEMO_SEED) -> dict:
    _seed(seed)
    stimulated_epg = simulate_stimulated_epg()
    stimulated_bloch = acquire_stimulated_bloch(seed=seed)
    stimulated_t1 = acquire_stimulated_bloch(seed=seed, t1_s=T1_COMPARE_S)
    stimulated_epg_t1 = simulate_stimulated_epg(t1_s=T1_COMPARE_S)
    mixing_main = mixing_curves_epg(t1_s=T1_S)
    mixing_compare = mixing_curves_epg(t1_s=T1_COMPARE_S)
    tm_sweep_epg = []
    tm_sweep_bloch = []
    tm_sweep_bloch_t1 = []
    for tm in TM_SWEEP_S:
        tm_sweep_epg.append(simulate_stimulated_epg(tm_s=tm))
        tm_sweep_bloch.append(acquire_stimulated_bloch(seed=seed, tm_s=tm))
        tm_sweep_bloch_t1.append(
            acquire_stimulated_bloch(seed=seed, tm_s=tm, t1_s=T1_COMPARE_S)
        )

    cpmg_epg = {}
    cpmg_bloch = {}
    cpmg_diff = {}
    for flip in FLIP_REF_DEG:
        epg_train = simulate_cpmg_epg(flip, record_states=(flip == HEATMAP_FLIP_DEG))
        bloch_train = acquire_cpmg_bloch(flip, seed=seed)
        cpmg_epg[flip] = epg_train
        cpmg_bloch[flip] = bloch_train
        cpmg_diff[flip] = _max_abs_diff(epg_train["echo_abs"], bloch_train["echo_abs"])

    ste_diff = abs(
        stimulated_epg["stimulated_echo_abs"] - stimulated_bloch["stimulated_echo_abs"]
    )
    se_diff = abs(stimulated_epg["spin_echo_abs"] - stimulated_bloch["spin_echo_abs"])
    sweep_diff = _max_abs_diff(
        [row["stimulated_echo_abs"] for row in tm_sweep_epg],
        [row["stimulated_echo_abs"] for row in tm_sweep_bloch],
    )
    t2_diff = _max_abs_diff(cpmg_epg[180.0]["echo_abs"], cpmg_epg[180.0]["t2_curve"])
    return {
        "seed": int(seed),
        "stimulated_epg": stimulated_epg,
        "stimulated_bloch": stimulated_bloch,
        "stimulated_bloch_t1_compare": stimulated_t1,
        "stimulated_epg_t1_compare": stimulated_epg_t1,
        "mixing_main": mixing_main,
        "mixing_compare": mixing_compare,
        "tm_sweep_epg": tm_sweep_epg,
        "tm_sweep_bloch": tm_sweep_bloch,
        "tm_sweep_bloch_t1_compare": tm_sweep_bloch_t1,
        "cpmg_epg": cpmg_epg,
        "cpmg_bloch": cpmg_bloch,
        "cpmg_max_abs_diff": cpmg_diff,
        "stimulated_spin_echo_max_abs_diff": float(se_diff),
        "stimulated_echo_max_abs_diff": float(ste_diff),
        "tm_sweep_max_abs_diff": float(sweep_diff),
        "cpmg_180_t2_max_abs_diff": float(t2_diff),
        "versions": _package_versions(),
    }


def _box(ax, xy, w, h, text, facecolor, edgecolor=INK) -> None:
    patch = FancyBboxPatch(
        xy,
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.02",
        facecolor=facecolor,
        edgecolor=edgecolor,
        lw=0.8,
        mutation_aspect=0.6,
    )
    ax.add_patch(patch)
    ax.text(
        xy[0] + 0.5 * w,
        xy[1] + 0.5 * h,
        text,
        ha="center",
        va="center",
        fontsize=8,
        color=INK,
    )


def _arrow(ax, start, end, color=INK) -> None:
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=10,
            lw=1.0,
            color=color,
        )
    )


def render_f1_diagram(path: Path, bundle: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.close("all")
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(12.6, 7.2),
        dpi=160,
        layout="constrained",
        gridspec_kw={"width_ratios": [1.00, 0.98, 1.22]},
    )

    ax = axes[0]
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")
    _box(ax, (0.34, 0.78), 0.32, 0.12, r"$Z_0 = 1$", PALE)
    _box(ax, (0.08, 0.48), 0.24, 0.12, r"$F^+_0$", "#d9e4f2", BLUE)
    _box(ax, (0.38, 0.48), 0.24, 0.12, r"$F^-_0$", "#f3ddd4", RED)
    _box(ax, (0.68, 0.48), 0.24, 0.12, r"$Z_0$", PALE)
    _arrow(ax, (0.46, 0.78), (0.20, 0.60), BLUE)
    _arrow(ax, (0.50, 0.78), (0.50, 0.60), RED)
    _arrow(ax, (0.54, 0.78), (0.80, 0.60), MUTED)
    ax.text(0.50, 0.93, "90° RF", ha="center", va="center", fontsize=8, color=INK)
    ax.text(
        0.50,
        0.28,
        "One RF pulse mixes F+, F−, and Z\nat the same dephasing order k.",
        ha="center",
        va="center",
        fontsize=8,
        color=MUTED,
    )
    ax.text(
        0.50,
        0.12,
        r"90° from equilibrium: $F^+_0 = -i$",
        ha="center",
        va="center",
        fontsize=8,
        color=INK,
    )
    _title(ax, "射频拆分", "RF splits one state into F+, F−, and Z")

    ax = axes[1]
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")
    _box(ax, (0.08, 0.74), 0.30, 0.12, r"$F^+_k$", "#d9e4f2", BLUE)
    _box(ax, (0.62, 0.74), 0.30, 0.12, r"$F^+_{k+1}$", "#d9e4f2", BLUE)
    _box(ax, (0.62, 0.50), 0.30, 0.12, r"$F^-_k$", "#f3ddd4", RED)
    _box(ax, (0.08, 0.50), 0.30, 0.12, r"$F^-_{k-1}$", "#f3ddd4", RED)
    _box(ax, (0.35, 0.26), 0.30, 0.12, r"$Z_k \rightarrow Z_k$", PALE)
    _arrow(ax, (0.38, 0.80), (0.62, 0.80), BLUE)
    _arrow(ax, (0.62, 0.56), (0.38, 0.56), RED)
    ax.text(0.50, 0.90, "one spoiler cycle", ha="center", fontsize=8, color=MUTED)
    ax.text(
        0.50,
        0.10,
        "A gradient changes the dephasing order.\nZ stays at the same k.",
        ha="center",
        va="center",
        fontsize=8,
        color=MUTED,
    )
    _title(ax, "梯度移位", "One cycle shifts F+ up and F− down")

    ax = axes[2]
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")
    # Each arrow carries the operation that connects the two states.
    # RF keeps the dephasing order. A spoiler changes the order. TM decays Z1.
    states = (
        (0.86, r"$Z_0$", PALE, MUTED),
        (0.72, r"$F^+_0$", "#d9e4f2", BLUE),
        (0.58, r"$F^+_1$", "#d9e4f2", BLUE),
        (0.44, r"$Z_1$", "#dceadf", GREEN),
        (0.30, r"$Z_1$", "#dceadf", GREEN),
        (0.16, r"$F^-_1$", "#f3ddd4", RED),
        (0.02, r"$F^+_0$ echo", "#f3ddd4", RED),
    )
    operations = (
        "90°",
        "spoiler cycle",
        "90° store",
        "TM, T1",
        "90° recall",
        "spoiler cycle",
    )
    box_x = 0.06
    box_w = 0.28
    box_h = 0.09
    arrow_x = box_x + 0.5 * box_w
    for y, label, face, edge in states:
        _box(ax, (box_x, y), box_w, box_h, label, face, edge)
    for index, operation in enumerate(operations):
        y_from = states[index][0]
        y_to = states[index + 1][0] + box_h
        _arrow(ax, (arrow_x, y_from), (arrow_x, y_to), MUTED)
        ax.text(
            box_x + box_w + 0.06,
            0.5 * (y_from + y_to),
            operation,
            ha="left",
            va="center",
            fontsize=8,
            color=INK,
        )
    _title(ax, "受激回波通路", "Each arrow is the operation between two states")

    _suptitle(fig, f"{TITLE_ZH}\nRF mixing, gradient shifts, and a stored pathway.", size=13)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def render_f2_stimulated(path: Path, bundle: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    mixing = bundle["mixing_main"]
    mixing_t1 = bundle["mixing_compare"]
    se = bundle["stimulated_epg"]
    bloch = bundle["stimulated_bloch"]
    sweep_b = bundle["tm_sweep_bloch"]
    sweep_t1 = bundle["tm_sweep_bloch_t1_compare"]

    plt.close("all")
    fig, axes = plt.subplots(2, 1, figsize=(10.8, 7.4), dpi=160, layout="constrained")

    ax = axes[0]
    tm_ms = np.asarray(mixing["tm_s"]) * 1e3
    ax.plot(tm_ms, mixing["z1"], color=GREEN, lw=1.5, label=r"$|Z_1|$, EPG, T1 = 1.0 s")
    ax.plot(
        tm_ms,
        mixing["z1_t1_model"],
        color=GREEN,
        lw=0.9,
        ls="--",
        label=r"$|Z_1|(0)\,e^{-\mathrm{TM}/T1}$",
    )
    ax.plot(tm_ms, mixing["f1"], color=BLUE, lw=1.5, label=r"$|F^+_1|$, EPG, T2 = 150 ms")
    ax.plot(
        tm_ms,
        mixing["f1_t2_model"],
        color=BLUE,
        lw=0.9,
        ls="--",
        label=r"$|F^+_1|(0)\,e^{-\mathrm{TM}/T2}$",
    )
    ax.plot(
        tm_ms,
        mixing_t1["z1"],
        color=ORANGE,
        lw=1.3,
        label=r"$|Z_1|$, T1 = 0.4 s comparison",
    )
    ax.set_xlim(float(tm_ms[0]), float(tm_ms[-1]))
    ax.set_ylim(0.0, 0.62)
    ax.set_xlabel("Mixing time TM (ms)")
    ax.set_ylabel("State amplitude")
    _title(ax, "混合时间里的存储", "Z1 follows T1. Transverse F1 follows T2.")
    ax.legend(frameon=False, loc="upper right", ncol=2, borderaxespad=0.2)
    _polish(ax)

    ax = axes[1]
    tm_sweep = np.asarray(TM_SWEEP_S) * 1e3
    ax.plot(
        np.asarray(mixing["tm_s"]) * 1e3,
        mixing["stimulated_echo_abs"],
        color=GREEN,
        lw=1.4,
        label="STE, EPG, T1 = 1.0 s",
    )
    ax.plot(
        np.asarray(mixing_t1["tm_s"]) * 1e3,
        mixing_t1["stimulated_echo_abs"],
        color=ORANGE,
        lw=1.4,
        label="STE, EPG, T1 = 0.4 s",
    )
    ax.plot(
        tm_sweep,
        [row["stimulated_echo_abs"] for row in sweep_b],
        ls="none",
        marker="o",
        ms=5.5,
        color=INK,
        label="STE, Bloch, T1 = 1.0 s",
    )
    ax.plot(
        tm_sweep,
        [row["stimulated_echo_abs"] for row in sweep_t1],
        ls="none",
        marker="s",
        ms=5.0,
        color=RED,
        label="STE, Bloch, T1 = 0.4 s",
    )
    ax.axhline(se["spin_echo_abs"], color=BLUE, lw=0.9, ls=":", label="spin echo, EPG")
    ax.set_xlim(40.0, 820.0)
    ax.set_ylim(0.0, 0.58)
    ax.set_xlabel("Mixing time TM (ms)")
    ax.set_ylabel("Echo amplitude")
    _title(
        ax,
        "自旋回波和受激回波",
        "The spin echo stays with 2τ. The stimulated echo rises, then falls.",
    )
    ax.legend(frameon=False, loc="upper right", ncol=2, borderaxespad=0.2)
    ax.text(
        0.02,
        0.08,
        f"τ = {TAU_S * 1e3:.0f} ms, TM = {TM_MAIN_S * 1e3:.0f} ms\n"
        f"SE EPG {se['spin_echo_abs']:.6f}, Bloch {bloch['spin_echo_abs']:.6f}\n"
        f"STE EPG {se['stimulated_echo_abs']:.6f}, Bloch {bloch['stimulated_echo_abs']:.6f}",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=8,
        color=MUTED,
    )
    _polish(ax)
    _suptitle(fig, TITLE_ZH, size=13)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def render_f3_cpmg(path: Path, bundle: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    colors = {180.0: BLUE, 120.0: ORANGE, 90.0: GREEN}
    plt.close("all")
    fig, ax = plt.subplots(figsize=(10.8, 6.4), dpi=160, layout="constrained")
    t_ms = bundle["cpmg_epg"][180.0]["time_s"] * 1e3
    ax.plot(
        t_ms,
        bundle["cpmg_epg"][180.0]["t2_curve"],
        color=INK,
        lw=1.0,
        ls="--",
        label=r"$\exp(-t/T2)$, T2 = 150 ms",
    )
    for flip in FLIP_REF_DEG:
        epg = bundle["cpmg_epg"][flip]
        bloch = bundle["cpmg_bloch"][flip]
        ax.plot(
            epg["time_s"] * 1e3,
            epg["echo_abs"],
            color=colors[flip],
            lw=1.45,
            label=f"{flip:.0f}° EPG",
        )
        ax.plot(
            bloch["time_s"] * 1e3,
            bloch["echo_abs"],
            ls="none",
            marker="o",
            ms=4.4,
            color=colors[flip],
            markerfacecolor="white",
            markeredgewidth=1.1,
            label=f"{flip:.0f}° Bloch",
        )
    ax.set_xlim(10.0, 330.0)
    ax.set_ylim(0.0, 1.28)
    ax.set_xlabel("Time of the echo after excitation (ms)")
    ax.set_ylabel("Echo amplitude")
    _title(ax, "CPMG 回波链", "180° follows T2. 120° and 90° keep stimulated-echo pathways.")
    ax.legend(
        frameon=False,
        loc="upper right",
        ncol=2,
        borderaxespad=0.15,
    )
    ax.text(
        0.02,
        0.06,
        "ESP = 20 ms, N = 16, CPMG phase\n"
        "Early 120° and 90° echoes oscillate,\n"
        "then the train decays slower than T2.",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=8,
        color=MUTED,
    )
    _polish(ax)
    _suptitle(fig, f"{TITLE_ZH}\nEPG curves and multi-isochromat Bloch points.", size=13)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def render_f4_heatmap(path: Path, bundle: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    states = bundle["cpmg_epg"][HEATMAP_FLIP_DEG]["states"]
    k_max = 12
    n_echo = len(states)
    f_map = np.zeros((k_max + 1, n_echo), dtype=np.float64)
    z_map = np.zeros((k_max + 1, n_echo), dtype=np.float64)
    for index, snap in enumerate(states):
        f_map[:, index] = snap["fp_abs"][: k_max + 1]
        z_map[:, index] = snap["z_abs"][: k_max + 1]

    plt.close("all")
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 6.2), dpi=160, layout="constrained")
    extent = (0.5, n_echo + 0.5, -0.5, k_max + 0.5)
    im0 = axes[0].imshow(
        f_map,
        origin="lower",
        aspect="auto",
        cmap="Blues",
        extent=extent,
        vmin=0.0,
        vmax=max(0.2, float(f_map.max())),
    )
    im1 = axes[1].imshow(
        z_map,
        origin="lower",
        aspect="auto",
        cmap="Greens",
        extent=extent,
        vmin=0.0,
        vmax=max(0.2, float(z_map.max())),
    )
    for ax, title_zh, title_en, image in (
        (axes[0], "横向态 |F+|", "Transverse states at each echo", im0),
        (axes[1], "纵向态 |Z|", "Longitudinal stores at each echo", im1),
    ):
        ax.set_xlabel("Echo index")
        ax.set_ylabel("Dephasing order k")
        ax.set_xticks(range(1, n_echo + 1, 2))
        ax.set_yticks(range(0, k_max + 1, 2))
        _title(ax, title_zh, title_en)
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
        _polish(ax)
    _suptitle(
        fig,
        f"{TITLE_ZH}\n120° CPMG. Echo order 0 is the measured echo.",
        size=13,
    )
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _public_cpmg(epg: dict, bloch: dict, max_abs_diff: float) -> dict:
    return {
        "refocus_deg": epg["refocus_deg"],
        "n_echoes": epg["n_echoes"],
        "esp_s": epg["esp_s"],
        "time_s": [float(v) for v in epg["time_s"]],
        "epg_echo_abs": [float(v) for v in epg["echo_abs"]],
        "bloch_echo_abs": [float(v) for v in bloch["echo_abs"]],
        "t2_curve": [float(v) for v in epg["t2_curve"]],
        "max_abs_diff": float(max_abs_diff),
        "first_echo_epg": float(epg["echo_abs"][0]),
        "last_echo_epg": float(epg["echo_abs"][-1]),
        "first_echo_bloch": float(bloch["echo_abs"][0]),
        "last_echo_bloch": float(bloch["echo_abs"][-1]),
    }


def teaching_document(bundle: dict) -> dict:
    se = bundle["stimulated_epg"]
    bloch = bundle["stimulated_bloch"]
    return {
        "method": "epg_stimulated_echo_cpmg",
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
        "teaching": {
            "PD": PD,
            "T1_s": T1_S,
            "T2_s": T2_S,
            "T1_compare_s": T1_COMPARE_S,
            "T1_T2_note": "Teaching values, not measured tissue values.",
            "start": "equilibrium, Mz = 1",
        },
        "epg": {
            "convention": "Weigel 2015 JMRI: F+, F−, Z",
            "rf": "3×3 rotation on each dephasing order",
            "gradient": "one spoiler cycle shifts F+ up and F− down",
            "relaxation": "F decays with T2; Z_k for k>0 decays with T1; Z0 recovers",
            "echo": "F+_0 after an integer number of spoiler cycles",
        },
        "ensemble": {
            "engine": "MRzeroCore.isochromat_sim",
            "n_isochromats": N_ISOCHROMATS,
            "fov_m": FOV_M,
            "pd_each": PD / float(N_ISOCHROMATS),
            "spoiler_area_per_m": SPOILER_AREA_PER_M,
            "spoiler_cycles_per_interval": 1,
            "spoiler_duration_s": SPOILER_DURATION_S,
            "spin_count": SPIN_COUNT,
            "nyquist_per_m": NYQUIST_PER_M,
            "samples_onres": 1,
            "perfect_spoiling": False,
            "note": (
                "64 water isochromats sit uniformly on 16 cm. Each interval "
                "plays a spoiler of area 1/FOV, one cycle across that field. "
                "PD of each isochromat is 1/64, so the ensemble PD is 1. "
                "Nyquist is set high so intra-voxel dephasing stays negligible."
            ),
        },
        "stimulated_echo": {
            "pulses_deg": [90.0, 90.0, 90.0],
            "tau_s": TAU_S,
            "tm_s": TM_MAIN_S,
            "spin_echo_epg": se["spin_echo_abs"],
            "spin_echo_bloch": bloch["spin_echo_abs"],
            "stimulated_echo_epg": se["stimulated_echo_abs"],
            "stimulated_echo_bloch": bloch["stimulated_echo_abs"],
            "spin_echo_max_abs_diff": bundle["stimulated_spin_echo_max_abs_diff"],
            "stimulated_echo_max_abs_diff": bundle["stimulated_echo_max_abs_diff"],
            "z1_after_second": se["z1_after_second"],
            "z1_before_third": se["z1_before_third"],
            "z1_t1_model": se["z1_t1_model"],
            "f1_before_third": se["f1_before_third"],
            "f1_t2_model": se["f1_t2_model"],
            "tm_sweep_s": list(TM_SWEEP_S),
            "tm_sweep_ste_epg": [row["stimulated_echo_abs"] for row in bundle["tm_sweep_epg"]],
            "tm_sweep_ste_bloch": [
                row["stimulated_echo_abs"] for row in bundle["tm_sweep_bloch"]
            ],
            "tm_sweep_ste_bloch_t1_compare": [
                row["stimulated_echo_abs"] for row in bundle["tm_sweep_bloch_t1_compare"]
            ],
            "tm_sweep_max_abs_diff": bundle["tm_sweep_max_abs_diff"],
            "t1_compare_ste_epg": bundle["stimulated_epg_t1_compare"]["stimulated_echo_abs"],
            "t1_compare_ste_bloch": bundle["stimulated_bloch_t1_compare"][
                "stimulated_echo_abs"
            ],
        },
        "cpmg": {
            "exc_deg": FLIP_EXC_DEG,
            "exc_phase_rad": CPMG_EXC_PHASE,
            "ref_phase_rad": float(CPMG_REF_PHASE),
            "n_echoes": N_ECHOES,
            "esp_s": ESP_S,
            "flip_180": _public_cpmg(
                bundle["cpmg_epg"][180.0],
                bundle["cpmg_bloch"][180.0],
                bundle["cpmg_max_abs_diff"][180.0],
            ),
            "flip_120": _public_cpmg(
                bundle["cpmg_epg"][120.0],
                bundle["cpmg_bloch"][120.0],
                bundle["cpmg_max_abs_diff"][120.0],
            ),
            "flip_90": _public_cpmg(
                bundle["cpmg_epg"][90.0],
                bundle["cpmg_bloch"][90.0],
                bundle["cpmg_max_abs_diff"][90.0],
            ),
            "cpmg_180_t2_max_abs_diff": bundle["cpmg_180_t2_max_abs_diff"],
        },
        "heatmap": {
            "refocus_deg": HEATMAP_FLIP_DEG,
            "k_max_drawn": 12,
            "quantity": "|F+_k| and |Z_k| at each echo",
        },
        "limits": [
            "Teaching T1 and T2, not measured tissue values.",
            "No B1+ map.",
            "No slice profile.",
            "No diffusion.",
            "Hard pulses, instantaneous at the RF center in the Bloch import.",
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
        bundle = run_epg(seed=seed)
        render_f1_diagram(out_dir / FIGURE_NAMES[0], bundle)
        render_f2_stimulated(out_dir / FIGURE_NAMES[1], bundle)
        render_f3_cpmg(out_dir / FIGURE_NAMES[2], bundle)
        render_f4_heatmap(out_dir / FIGURE_NAMES[3], bundle)
        bundle["figure_names"] = list(FIGURE_NAMES)
        write_json(out_dir / "epg_echo_train.json", teaching_document(bundle))
        return bundle
