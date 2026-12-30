"""Static off-resonance: the same isochromats in gradient and spin echoes.

Pulseq supplies actual RF/gradient/ADC timing; MRzero supplies the plotted
samples. A deterministic, weighted frequency grid approximates a Lorentzian.
Its characteristic function and the ideal exponential are independent checks.
Every TE is a separate excitation from equilibrium, not an echo train.
"""

from __future__ import annotations

import json
import os
import tempfile
import warnings
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path

import matplotlib.pyplot as plt
import MRzeroCore as mr0
import numpy as np
import pypulseq as pp
import torch
from matplotlib import font_manager
from matplotlib.patches import Circle
from MRzeroCore.simulation.isochromat_sim import B0_precess, flip, relax

DEMO_SEED = 42
TITLE_ZH = "自旋回波和梯度回波：T2 和 T2*"
HEADING = "Spin echoes and gradient echoes: T2 and T2*"
T1_S = 1.0
T2_S = 0.080
HWHM_HZ = 4.0
T2_PRIME_S = 1 / (2 * np.pi * HWHM_HZ)
T2_STAR_S = 1 / (1 / T2_S + 1 / T2_PRIME_S)
FREQUENCY_CUTOFF_HZ = 2000.0
FREQUENCY_STEP_HZ = 1.0
N_POSITIONS = 9
WIDTH_M = 0.004
TE_MAIN_S = 0.060
TE_SWEEP_S = (0.010, 0.020, 0.040, 0.060, 0.080, 0.100, 0.120)
RF_DURATION_S = 200e-6
READOUT_FLAT_S = 8e-3
READOUT_DWELL_S = 40e-6
READOUT_N_ADC = 151
# Explicit B0 values carry ALL intended static dispersion. Disable MRzero's
# extra intravoxel T2' and random spatial offsets, rather than double counting.
ENGINE_T2DASH_S = float("inf")
FIGURE_NAMES = (
    "spin_echo_t2_t2star_sequence_magnetization.png",
    "spin_echo_t2_t2star_phase_refocusing.png",
    "spin_echo_t2_t2star_echo_amplitudes.png",
)
BLUE, GREEN, ORANGE = "#2468b4", "#168060", "#cf7930"
INK, GRAY, PALE = "#263244", "#798591", "#f1f4f7"


@contextmanager
def _cpu_run(seed):
    """Small tensor operations are faster on one CPU thread; restore on exit."""
    threads = torch.get_num_threads()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed))
        torch.set_num_threads(1)
        try:
            yield
        finally:
            torch.set_num_threads(threads)


def frequency_grid(*, cutoff_hz=FREQUENCY_CUTOFF_HZ, step_hz=FREQUENCY_STEP_HZ):
    """Normalized trapezoidal weights, including half-weight endpoints."""
    if not np.isfinite(cutoff_hz) or not np.isfinite(step_hz) or step_hz <= 0 or cutoff_hz < step_hz:
        raise ValueError("cutoff and step must be finite, with cutoff >= step > 0")
    count = round(2 * cutoff_hz / step_hz)
    if abs(count * step_hz - 2 * cutoff_hz) > 1e-8:
        raise ValueError("frequency interval must contain an integer number of steps")
    frequency = np.linspace(-cutoff_hz, cutoff_hz, count + 1)
    weight = HWHM_HZ / (np.pi * (frequency**2 + HWHM_HZ**2)) * step_hz
    weight[[0, -1]] *= 0.5
    return frequency, weight / weight.sum()


def characteristic(time_s, *, cutoff_hz=FREQUENCY_CUTOFF_HZ, step_hz=FREQUENCY_STEP_HZ):
    """Direct weighted finite-ensemble sum, not the exponential formula."""
    frequency, weight = frequency_grid(cutoff_hz=cutoff_hz, step_hz=step_hz)
    time = np.asarray(time_s, dtype=float)
    values = [weight @ np.exp(-2j * np.pi * frequency * t) for t in time.ravel()]
    return np.asarray(values).reshape(time.shape)


def ensemble(*, dispersed: bool):
    """Same tensor-product positions/PD; only B0 changes in the control."""
    frequency, weight = frequency_grid()
    x = ((np.arange(N_POSITIONS) + 0.5) / N_POSITIONS - 0.5) * WIDTH_M
    positions = np.repeat(x, len(frequency))
    b0 = np.tile(frequency, N_POSITIONS) if dispersed else np.zeros(positions.size)
    pd = np.tile(weight / N_POSITIONS, N_POSITIONS)
    return positions, b0, pd


def _data(*, dispersed):
    x, b0, pd = ensemble(dispersed=dispersed)
    data = mr0.CustomVoxelPhantom(
        pos=np.column_stack((x, x * 0, x * 0)).tolist(), PD=pd.tolist(),
        T1=T1_S, T2=T2_S, T2dash=ENGINE_T2DASH_S, D=0.0,
        B0=b0.tolist(), B1=1.0,
    ).build()
    data.voxel_pos = data.voxel_pos.float()
    data.nyquist = torch.full((3,), float("inf"))
    return data


def build_sequence(*, kind: str, te_s: float, dense_adc: bool = False):
    """One GRE or Hahn SE from equilibrium, with a sample exactly at TE.

    GRE has a balanced spatial moment at TE. SE needs no spatial gradient:
    the RF refocuses the static B0 distribution itself. At TE both have zero
    spatial phase. The same positions, PD, T1, T2, B1 and B0 are used in both.
    The plotted RF pulses are ideal rotations at their imported centers.
    """
    if kind not in ("gre", "se"):
        raise ValueError("kind must be 'gre' or 'se'")
    if not np.isfinite(te_s) or te_s < 0.010:
        raise ValueError("TE must be finite and at least 10 ms")
    if abs(te_s / 20e-6 - round(te_s / 20e-6)) > 1e-7:
        raise ValueError("TE/2 must lie on the 10 us gradient raster")
    system = pp.Opts(
        max_grad=30, grad_unit="mT/m", max_slew=130, slew_unit="T/m/s",
        rf_dead_time=100e-6, adc_dead_time=20e-6, rf_raster_time=10e-6,
        grad_raster_time=10e-6, B0=3.0,
    )
    seq = pp.Sequence(system)
    rf90 = pp.make_block_pulse(
        np.pi / 2, duration=RF_DURATION_S, delay=system.rf_dead_time,
        phase_offset=np.pi / 2, use="excitation", system=system,
    )
    rf180 = pp.make_block_pulse(
        np.pi, duration=RF_DURATION_S, delay=system.rf_dead_time,
        phase_offset=0, use="refocusing", system=system,
    )
    origin = float(rf90.delay + rf90.center)
    elapsed = 0.0

    def add(*events):
        nonlocal elapsed
        seq.add_block(*events)
        elapsed += float(pp.calc_duration(*events))

    def until(target):
        duration = target - elapsed
        if duration < -1e-9:
            raise ValueError("TE too short for the pulse/readout layout")
        if duration > 1e-9:
            events = [pp.make_delay(duration)]
            if dense_adc and duration >= 1e-3:
                n = int(np.floor((duration - 2 * system.adc_dead_time) / 0.5e-3))
                events.append(pp.make_adc(n, dwell=0.5e-3, delay=system.adc_dead_time, system=system))
            add(*events)

    add(rf90)
    if kind == "gre":
        readout = pp.make_trapezoid(
            "x", amplitude=4 / WIDTH_M / READOUT_FLAT_S,
            flat_time=READOUT_FLAT_S, system=system,
        )
        pre = pp.make_trapezoid("x", area=-readout.area / 2, duration=1e-3, system=system)
        until(origin + 0.5e-3)
        add(pre)
        anchor = readout.rise_time + READOUT_FLAT_S / 2
    else:
        until(origin + te_s / 2 - float(rf180.delay + rf180.center))
        add(rf180)
        readout = None
        anchor = READOUT_FLAT_S / 2
    readout_start = origin + te_s - anchor
    until(readout_start)
    n = READOUT_N_ADC if dense_adc else 1
    adc = pp.make_adc(
        n, dwell=READOUT_DWELL_S, delay=anchor - n * READOUT_DWELL_S / 2,
        system=system,
    )
    if readout is None:
        add(pp.make_delay(READOUT_FLAT_S), adc)
    else:
        add(readout, adc)
    until(origin + te_s + 0.012)
    ok, errors = seq.check_timing()
    if not ok:
        raise RuntimeError(f"Pulseq timing failed: {errors[:3]}")
    return seq


def _import_sequence(seq):
    handle, name = tempfile.mkstemp(prefix="spin_echo_t2_", suffix=".seq")
    os.close(handle)
    path = Path(name)
    try:
        seq.write(str(path))
        return mr0.Sequence.import_file(
            str(path), exact_trajectories=True, backend="pulseq_rs",
            samples_offres=1, samples_slicesel=1, samples_onres=1,
        )
    finally:
        path.unlink(missing_ok=True)


def _imported_samples(mrseq):
    absolute, time, moment, rf, receiver_phase = 0.0, [], [], [], []
    cumulative = np.zeros(3)
    for rep in mrseq:
        angle = float(rep.pulse.angle)
        if abs(angle) > 1e-6:
            rf.append((absolute, angle))
        if abs(angle - np.pi) < 1e-5:
            cumulative *= -1
        local = rep.event_time.double().cumsum(0).numpy()
        g = rep.gradm.double().cumsum(0).numpy()
        adc = rep.adc_usage.numpy() > 0
        time.extend(absolute + local[adc])
        moment.extend(cumulative + g[adc])
        receiver_phase.extend(rep.adc_phase.numpy()[adc])
        if len(local):
            absolute += float(local[-1])
            cumulative += g[-1]
    origin = rf[0][0]
    return (np.asarray(time) - origin, np.asarray(moment),
            np.asarray(rf)[:, 0] - origin, np.asarray(receiver_phase))


def acquire(*, kind, te_s, dispersed, seed=DEMO_SEED, dense_adc=False, data=None):
    seq = build_sequence(kind=kind, te_s=te_s, dense_adc=dense_adc)
    mrseq = _import_sequence(seq)
    time, moment, rf_time, receiver_phase = _imported_samples(mrseq)
    if data is None:
        data = _data(dispersed=dispersed)
    with _cpu_run(seed), torch.no_grad(), warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="To copy construct from a tensor")
        signal = mr0.isochromat_sim(
            mrseq, data, spin_count=1, perfect_spoiling=False, print_progress=False,
        ).detach().cpu().numpy().reshape(-1).astype(np.complex128)
    echo_index = int(np.argmin(abs(time - te_s)))
    effective_time = np.where(time < te_s / 2, time, time - te_s) if kind == "se" else time
    frequency_factor = characteristic(effective_time) if dispersed else np.ones(time.size)
    x = ((np.arange(N_POSITIONS) + 0.5) / N_POSITIONS - 0.5) * WIDTH_M
    spatial_factor = np.exp(-2j * np.pi * moment[:, :1] * x).mean(axis=1)
    initial_phase = float(mrseq[0].pulse.phase) - np.pi / 2
    magnetization_phase = np.where(time < te_s / 2, initial_phase, -initial_phase) if kind == "se" else initial_phase
    model = (np.exp(-time / T2_S) * frequency_factor * spatial_factor
             * np.exp(1j * (magnetization_phase + receiver_phase)))
    # 90_y yields +Mx; 180_x conjugates the transverse magnetization.
    # Include the importer's ADC receiver rotation in the complex comparison.
    check = np.exp(-te_s / (T2_STAR_S if kind == "gre" and dispersed else T2_S))
    wave = seq.waveforms()[0]
    first_rf = seq.get_block(1).rf
    gradient_time = wave[0] - float(first_rf.delay + first_rf.center) if wave.size else np.array([])
    gradient_amplitude = wave[1] if wave.size else np.array([])
    return {
        "kind": kind, "te_s": float(te_s), "dispersed": bool(dispersed),
        "time_s": time, "signal": signal, "echo_index": echo_index,
        "echo_abs": float(abs(signal[echo_index])),
        "echo_complex": signal[echo_index], "rf_time_s": rf_time,
        "gradient_time_s": gradient_time, "gradient_Hz_per_m": gradient_amplitude,
        "checks": {
            "pulseq_timing_ok": True,
            "echo_time_error_s": float(time[echo_index] - te_s),
            "echo_spatial_moment_per_m": float(np.max(abs(moment[echo_index]))),
            "complex_finite_ensemble_max_abs_error": float(np.max(abs(signal - model))),
            "continuous_distribution_echo_abs": float(check),
            "continuous_distribution_echo_abs_error": float(abs(abs(signal[echo_index]) - check)),
        },
    }


def phase_snapshots():
    """Record actual MRzero rotations for nine existing frequencies at x=0.

    Arrows are representatives, not equally weighted replacements for the
    Lorentzian. The bold net arrow uses ALL frequency weights at x=0.
    """
    frequency, weights = frequency_grid()
    chosen = np.array([-20, -12, -8, -4, 0, 4, 8, 12, 20])
    selected = np.searchsorted(frequency, chosen)
    b0 = torch.tensor(frequency, dtype=torch.float32)
    t1, t2, b1 = (torch.full_like(b0, value) for value in (T1_S, T2_S, 1.0))
    times = np.array([0, TE_MAIN_S / 2, TE_MAIN_S / 2, TE_MAIN_S * 0.75, TE_MAIN_S])
    result = {"time_s": times, "selected_frequency_hz": chosen, "frequency_hz": frequency}
    with _cpu_run(DEMO_SEED), torch.no_grad():
        for kind in ("gre", "se"):
            state = torch.zeros((len(frequency), 1, 3))
            state[:, :, 2] = 1
            state = flip(state, torch.tensor(np.pi / 2), torch.tensor(np.pi / 2), b1)
            representatives, net, coherence, mean_length = [], [], [], []
            previous = 0.0
            for index, t in enumerate(times):
                state = relax(state, t1, t2, float(t - previous))
                state = B0_precess(state, b0, float(t - previous))
                if kind == "se" and index == 2:
                    state = flip(state, torch.tensor(np.pi), torch.tensor(0.0), b1)
                xy = state[:, 0, 0].numpy() + 1j * state[:, 0, 1].numpy()
                representatives.append(xy[selected].copy())
                net.append(weights @ xy)
                length = float(weights @ abs(xy))
                mean_length.append(length)
                coherence.append(float(abs(weights @ xy) / length))
                previous = t
            result[kind] = {
                "representative_xy": np.asarray(representatives), "net_xy": np.asarray(net),
                "coherence": np.asarray(coherence), "individual_mean_length": np.asarray(mean_length),
            }
    return result


def distribution_check():
    time = np.linspace(0, 0.160, 321)
    finite = characteristic(time)
    exact = np.exp(-2 * np.pi * HWHM_HZ * time)
    refined = characteristic(time, cutoff_hz=2 * FREQUENCY_CUTOFF_HZ, step_hz=FREQUENCY_STEP_HZ / 2)
    return {
        "time_s": time, "finite_characteristic_real": finite.real,
        "continuous_characteristic": exact,
        "max_abs_characteristic_error": float(np.max(abs(finite - exact))),
        "refined_max_abs_characteristic_error": float(np.max(abs(refined - exact))),
        "refined_vs_default_max_abs_diff": float(np.max(abs(refined - finite))),
        "omitted_continuous_tail_probability": float(1 - 2 / np.pi * np.arctan(FREQUENCY_CUTOFF_HZ / HWHM_HZ)),
        "max_imaginary_residual": float(np.max(abs(finite.imag))),
        "refined_cutoff_hz": 2 * FREQUENCY_CUTOFF_HZ,
        "refined_step_hz": FREQUENCY_STEP_HZ / 2,
    }


def _fit_decay(te, amplitude):
    slope, intercept = np.polyfit(te, np.log(amplitude), 1)
    return {"time_constant_s": float(-1 / slope), "fitted_amplitude_at_zero": float(np.exp(intercept))}


def run_experiment(*, seed=DEMO_SEED):
    traces, sweeps = [], []
    with _cpu_run(seed):
        for dispersed in (False, True):
            data = _data(dispersed=dispersed)
            for kind in ("gre", "se"):
                trace = acquire(kind=kind, te_s=TE_MAIN_S, dispersed=dispersed,
                                seed=seed, dense_adc=True, data=data)
                traces.append(trace)
                records = []
                for te in TE_SWEEP_S:
                    records.append(trace if te == TE_MAIN_S else acquire(
                        kind=kind, te_s=te, dispersed=dispersed, seed=seed, data=data,
                    ))
                amplitudes = np.array([row["echo_abs"] for row in records])
                sweeps.append({
                    "kind": kind, "dispersed": dispersed, "te_s": np.asarray(TE_SWEEP_S),
                    "echo_abs": amplitudes, "fit": _fit_decay(TE_SWEEP_S, amplitudes),
                    "checks": [row["checks"] for row in records],
                })
    return {"seed": int(seed), "traces": traces, "sweeps": sweeps,
            "phase": phase_snapshots(), "distribution_check": distribution_check()}


def _cjk_font():
    paths = sorted(font_manager.findSystemFonts())
    for name in ("msyh.ttc", "notosanssc", "notosanscjk", "simhei.ttf", "wqy-microhei"):
        for path in paths:
            if name in path.lower().replace(" ", ""):
                return path
    raise RuntimeError("Chinese labels require Microsoft YaHei or Noto Sans CJK/SC")


def _axes(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e3e8ed", lw=0.7)
    ax.set_axisbelow(True)


def _save(fig, path):
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)


def _trace(bundle, kind, dispersed):
    return next(row for row in bundle["traces"] if row["kind"] == kind and row["dispersed"] == dispersed)


def render_sequence(path, bundle):
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.2), sharex="col",
                             gridspec_kw={"height_ratios": [1.05, 2.1]})
    fig.subplots_adjust(left=0.08, right=0.97, bottom=0.16, top=0.83, wspace=0.23, hspace=0.16)
    fig.suptitle("同一批自旋：静态频差散开的相位，180° 能收回来", fontsize=21, y=0.97)
    fig.text(0.08, 0.91, "先看脉冲和回波，再看公式。两列共用时间、磁化尺度；实线有静态频率分散，灰虚线是无分散控制。", fontsize=12)
    for col, (kind, color, name) in enumerate((("gre", BLUE, "梯度回波"), ("se", GREEN, "自旋回波"))):
        row = _trace(bundle, kind, True)
        control = _trace(bundle, kind, False)
        ax = axes[0, col]
        ax.set_title(name, loc="left", fontsize=16, color=color, pad=15)
        ax.axhline(1.0, color=GRAY, lw=0.7)
        ax.axhline(0, color=GRAY, lw=0.7)
        for i, t in enumerate(row["rf_time_s"] * 1000):
            ax.plot([t, t], [1, 1.65], color=ORANGE, lw=4)
            ax.text(t + 1.6, 1.68, "90° 射频脉冲" if i == 0 else "180° 射频脉冲", color=ORANGE, fontsize=11)
        if kind == "gre":
            gx = row["gradient_Hz_per_m"]
            ax.plot(row["gradient_time_s"] * 1000, gx / max(abs(gx)) * 0.5, color=color, lw=1.6)
            ax.text(12, 0.12, "梯度改变位置相位", fontsize=11, color=color)
        else:
            ax.text(8, 0.12, "无梯度：观察静态频差的重聚", fontsize=11, color=color)
        ax.annotate("", xy=(0, 2.12), xytext=(60, 2.12), arrowprops={"arrowstyle": "<->", "color": INK})
        ax.text(30, 2.22, "TE = 60 ms", ha="center", fontsize=12)
        ax.scatter([60], [-0.65], color=color, s=55)
        ax.text(47, -0.99, "回波中心采集", color=color, fontsize=11)
        ax.set_yticks([0, 1], ["梯度", "射频"])
        ax.set_ylim(-1.15, 2.65)
        ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
        ax.tick_params(length=0, labelbottom=False)
        ax = axes[1, col]
        ax.plot(control["time_s"] * 1000, abs(control["signal"]), "--", color=GRAY, lw=2, label="无频率分散")
        ax.plot(row["time_s"] * 1000, abs(row["signal"]), color=color, lw=2.7, label="有静态频率分散")
        ax.axvline(60, color=INK, ls=":", lw=1)
        if kind == "se":
            ax.axvline(30, color=ORANGE, ls=":", lw=1.2)
            ax.text(30, 0.93, "180°", ha="center", color=ORANGE, fontsize=12)
            label, target = "看绿色回波：相位收回\n幅度仍受 T2 衰减", (60, row["echo_abs"])
            text_at = (34, 0.72)
            ax.text(11, 0.42, "相位散开", color=color, fontsize=12)
            ax.text(39, 0.24, "逐渐收回", color=color, fontsize=12)
        else:
            label, target = "看蓝色回波：空间相位回到零\n静态频差造成的失相仍在", (60, row["echo_abs"])
            text_at = (12, 0.29)
            ax.text(15, 0.74, "灰色控制：回波更高", color=GRAY, fontsize=12)
        ax.scatter([60], [row["echo_abs"]], color=color, s=70, zorder=5)
        ax.annotate(label, xy=target, xytext=text_at, color=color, fontsize=12,
                    arrowprops={"arrowstyle": "->", "color": color}, linespacing=1.6)
        ax.set_xlim(-2, 73)
        ax.set_ylim(-0.03, 1.04)
        ax.set_xticks([0, 15, 30, 45, 60])
        ax.set_xlabel("90° 射频中心之后的时间 / ms", fontsize=12)
        ax.set_ylabel("合磁化幅度 / 初始横向磁化", fontsize=12)
        ax.legend(loc="upper right", fontsize=10, frameon=False)
        _axes(ax)
    fig.text(0.08, 0.07, "两列在 TE 都没有位置相位。主对照仅打开静态频率分散；T1 = 1 s、T2 = 80 ms 为教学值。", fontsize=12)
    fig.text(0.08, 0.025, "理想射频中心旋转 · 静止等色团 · 无噪声 · 教学仿真，非扫描测量", fontsize=11, color=GRAY)
    _save(fig, path)


def render_phase(path, bundle):
    phase = bundle["phase"]
    colors = plt.get_cmap("coolwarm")(np.linspace(0.05, 0.95, 9))
    fig, axes = plt.subplots(2, 5, figsize=(15.5, 8.5))
    fig.subplots_adjust(left=0.07, right=0.98, top=0.74, bottom=0.19, hspace=0.36, wspace=0.22)
    fig.suptitle("180° 翻转相位队形，频率快慢没有交换", fontsize=22, y=0.97)
    fig.text(0.07, 0.90, "同一位置 x = 0：彩色细箭头是同一批中的 9 个频率示例，颜色始终跟着同一个自旋。", fontsize=12)
    fig.text(0.07, 0.85, "粗箭头为全部频率按权重求和；箭头长度保留 T2 损失。灰圆为初始长度，180° 之后也不会变长。", fontsize=12)
    fig.text(0.07, 0.80, "频率偏移 / Hz：", fontsize=11)
    for i, (frequency, color) in enumerate(zip(phase["selected_frequency_hz"], colors)):
        x = 0.25 + i * 0.078
        fig.text(x, 0.80, "●", color=color, fontsize=11)
        fig.text(x + 0.012, 0.80, f"{frequency:+d}", color=INK, fontsize=11)
    titles = ["刚激发：0 ms", "散开：30 ms，脉冲前", "30 ms，脉冲后", "继续进动：45 ms", "回波时刻：60 ms"]
    for r, (kind, color, name) in enumerate((("gre", BLUE, "梯度回波"), ("se", GREEN, "自旋回波"))):
        for col, title in enumerate(titles):
            ax = axes[r, col]
            if r == 0:
                ax.set_title(title, fontsize=11, pad=12)
            ax.add_patch(Circle((0, 0), 1, fill=False, color="#ccd3da", lw=1))
            ax.axhline(0, color="#e6eaee", lw=0.7)
            ax.axvline(0, color="#e6eaee", lw=0.7)
            for xy, c in zip(phase[kind]["representative_xy"][col], colors):
                ax.arrow(0, 0, xy.real, xy.imag, color=c, width=0.007,
                         head_width=0.065, length_includes_head=True, alpha=0.85)
                ax.scatter([xy.real], [xy.imag], s=12, color=c)
            net = phase[kind]["net_xy"][col]
            ax.arrow(0, 0, net.real, net.imag, color=INK, width=0.020,
                     head_width=0.10, length_includes_head=True, zorder=6)
            note = ("不打 180°" if kind == "gre" else "180°：上下镜像") if col == 2 else ""
            if col == 4:
                note = "仍然散开" if kind == "gre" else "方向重合，长度未恢复"
            if note:
                ax.text(0, -1.32, note, ha="center", fontsize=11, color=color)
            ax.set(xlim=(-1.18, 1.18), ylim=(-1.18, 1.18), aspect="equal")
            ax.axis("off")
            if col == 0:
                ax.text(-1.55, 0, name, rotation=90, ha="center", va="center", fontsize=14, color=color)
    fig.text(0.07, 0.10, "射频后，快的仍快、慢的仍慢。自旋回波中它们从镜像相位继续转，到 TE 才重新同相。", fontsize=13)
    fig.text(0.07, 0.05, "此图只隔离静态频差相位；GRE 的空间编码不画在这些 x = 0 箭头里。9 个示例不代表等权频率分布。", fontsize=11, color=GRAY)
    fig.text(0.07, 0.018, "横向平面：向右为 +Mx，向上为 +My；正频偏顺时针进动。", fontsize=10, color=GRAY)
    _save(fig, path)


def render_amplitudes(path, bundle):
    fig, axes = plt.subplots(1, 2, figsize=(14, 7.6), sharey=True)
    fig.subplots_adjust(left=0.08, right=0.97, top=0.79, bottom=0.22, wspace=0.15)
    fig.suptitle("把回波顶点连起来：自旋回波跟着 T2，梯度回波跟着 T2*", fontsize=20, y=0.96)
    fig.text(0.08, 0.88, "每个 TE 都重新从平衡态激发；这里是多次独立实验，不是一串连续回波。点来自 MRzero，虚线是解析核对。", fontsize=12)
    t = np.linspace(0, max(TE_SWEEP_S), 500)
    for col, dispersed in enumerate((False, True)):
        ax = axes[col]
        ax.set_title("控制组：无频率分散" if not dispersed else "只增加静态频率分散", fontsize=15, loc="left", pad=15)
        for kind, color, marker, label in (("gre", BLUE, "o", "梯度回波顶点"), ("se", GREEN, "D", "自旋回波顶点")):
            row = next(r for r in bundle["sweeps"] if r["kind"] == kind and r["dispersed"] == dispersed)
            ax.plot(row["te_s"] * 1000, row["echo_abs"], color=color, marker=marker,
                    lw=1.7, ms=7 if kind == "se" else 8, mfc="white" if kind == "se" else color,
                    mew=1.7, label=label, zorder=4)
        ax.plot(t * 1000, np.exp(-t / T2_S), "--", color=GRAY, lw=1.7, label="T2 解析核对")
        if dispersed:
            ax.plot(t * 1000, np.exp(-t / T2_STAR_S), ":", color=INK, lw=1.9, label="T2* 解析核对")
            ax.text(70, 0.50, "看绿色：T2 = 80 ms", color=GREEN, fontsize=12)
            ax.annotate("看蓝色：T2* 约 27 ms", xy=(60, np.exp(-0.060 / T2_STAR_S)),
                        xytext=(38, 0.27), fontsize=12, color=BLUE,
                        arrowprops={"arrowstyle": "->", "color": BLUE})
        else:
            ax.text(32, 0.34, "两组顶点重合\n都跟着 T2 衰减", fontsize=13, color=GREEN, linespacing=1.6)
        ax.set(xlim=(0, 125), ylim=(0, 1.02), xlabel="回波时间 TE / ms")
        ax.set_xticks([0, 20, 40, 60, 80, 100, 120])
        ax.legend(frameon=False, fontsize=10, loc="upper right")
        _axes(ax)
    axes[0].set_ylabel("回波幅度 / 初始横向磁化", fontsize=12)
    fig.text(0.08, 0.125, "读图后再写符号：1/T2* = 1/T2 + 2π × 频率半高半宽（Hz）；本例半高半宽为 4 Hz。", fontsize=12)
    fig.text(0.08, 0.07, "该指数关系来自本例的洛伦兹型静态频率分布；任意频率分布未必产生单指数包络。核对数字见旁边 JSON。", fontsize=11)
    fig.text(0.08, 0.025, "T1、T2 和频宽均为教学设定，非实测组织参数；180° 不能逆转 T2 损失。", fontsize=11, color=GRAY)
    _save(fig, path)


def _json_value(value):
    if isinstance(value, dict):
        return {key: _json_value(val) for key, val in value.items()}
    if isinstance(value, np.ndarray):
        return _json_value(value.tolist())
    if isinstance(value, (list, tuple)):
        return [_json_value(val) for val in value]
    if isinstance(value, (complex, np.complexfloating)):
        return {"real": float(value.real), "imag": float(value.imag)}
    if isinstance(value, np.generic):
        return value.item()
    return value


def teaching_document(bundle):
    frequency, weight = frequency_grid()
    return _json_value({
        "seed": bundle["seed"], "title": TITLE_ZH, "figures": FIGURE_NAMES,
        "teaching": {"T1_s": T1_S, "T2_s": T2_S, "T2_prime_s": T2_PRIME_S,
                     "T2_star_s": T2_STAR_S, "note": "Teaching values, not measured tissue values."},
        "distribution": {
            "name": "Lorentzian (Cauchy), centered at 0 Hz", "hwhm_hz": HWHM_HZ,
            "fwhm_hz": 2 * HWHM_HZ, "cutoff_hz": FREQUENCY_CUTOFF_HZ, "step_hz": FREQUENCY_STEP_HZ,
            "grid_rephasing_period_s": 1 / FREQUENCY_STEP_HZ,
            "density": "p(f) = h / (pi * (f^2 + h^2)), f in Hz, h = HWHM",
            "characteristic": "integral p(f) exp(-i 2*pi*f*t) df = exp(-2*pi*h*abs(t))",
            "relation": "1/T2_star = 1/T2 + 2*pi*h; T2_prime = 1/(2*pi*h)",
            "finite_ensemble": "Trapezoidal weights on a symmetric grid, renormalized after truncation; not random sampling.",
            "frequency_hz": frequency, "normalized_weight": weight,
        },
        "simulation": {
            "engine": "pypulseq -> pulseq_rs -> MRzeroCore.isochromat_sim, CPU",
            "versions": {p: version(p) for p in ("MRzeroCore", "pypulseq", "torch", "numpy", "matplotlib", "scipy")},
            "isochromat_count": N_POSITIONS * len(frequency), "position_count": N_POSITIONS,
            "spatial_width_m": WIDTH_M, "PD_sum": 1.0, "B1": 1.0, "D": 0.0,
            "spin_count_per_custom_voxel": 1, "internal_T2dash": "infinity (disabled)",
            "internal_spatial_offsets": "zero (nyquist=infinity)", "perfect_spoiling": False,
            "rf": "200 us hard pulses, imported as ideal instantaneous center rotations; 90_y then optional 180_x",
            "B0_convention": "MRzero B0 in Hz, exp(-i 2*pi*B0*t); positive frequency rotates clockwise in x-y. Complex ADC checks include the importer's receiver phase rotation.",
            "control": "Identical positions, PD weights, T1, T2, B1 and sequence; only set every explicit B0 to zero.",
            "gre_vs_se": "Same ensemble. GRE spatial gradient moment is zero at TE; SE uses no gradient. Compare echo centers, both with zero spatial phase.",
            "experiments": "Every TE is an independent single excitation from equilibrium, not a CPMG train or a steady state.",
            "fit": "Unweighted linear regression log(abs(echo)) vs TE, free intercept; no noise.",
        },
        "distribution_check": bundle["distribution_check"], "traces": bundle["traces"],
        "phase": bundle["phase"], "sweeps": bundle["sweeps"],
        "limits": [
            "Teaching simulation, not a clinical tool, scanner measurement, or paper reproduction.",
            "Static offsets remain constant for each stationary isochromat; no diffusion, motion, exchange or temporal B0 fluctuation.",
            "Ideal broadband RF center rotations; no finite-pulse off-resonance, slice profile, B1 error or imperfect refocusing.",
            "T2 relaxation is prescribed phenomenologically and is not undone by 180 degrees.",
            "Single-exponential T2_star applies to this Lorentzian model. Other distributions can have nonexponential envelopes.",
            "Finite frequency cutoff and quadrature cause small, reported differences from the continuous Lorentzian; the refinement check covers 0-160 ms only.",
            "No noise, coil variations, quantitative map, fitting uncertainty or claim about clinical measurement accuracy.",
        ],
    })


def run_all_figures(*, seed=DEMO_SEED, out_dir: Path):
    font = _cjk_font()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle = run_experiment(seed=seed)
    font_manager.fontManager.addfont(font)
    family = font_manager.FontProperties(fname=font).get_name()
    with plt.rc_context({"font.family": family, "font.size": 11, "axes.unicode_minus": False,
                         "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": GRAY}):
        for render, name in zip((render_sequence, render_phase, render_amplitudes), FIGURE_NAMES):
            render(out_dir / name, bundle)
    document = teaching_document(bundle)
    document["rendering"] = {"chinese_font_family": family}
    (out_dir / "spin_echo_t2_t2star.json").write_text(
        json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    return {"figure_names": list(FIGURE_NAMES), "document": document}
