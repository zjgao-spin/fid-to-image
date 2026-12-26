"""Repeated excitation approaching an ideally spoiled gradient-echo steady state.

pypulseq supplies RF, prephaser, readout and spoiler timings. MRzero-Core
isochromat_sim supplies every plotted echo. A recorder using the same MRzero
operators exposes longitudinal recovery and transverse dephasing, and its ADC
is checked against isochromat_sim. Analytical formulas are checks only.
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
from MRzeroCore.sequence import PulseUsage
from MRzeroCore.simulation.isochromat_sim import (
    B0_precess, dephase, flip, grad_precess, intravoxel_precess, measure, relax,
)

from fid_to_image.fid_spectrum import B0_TESLA, F0_HZ, GAMMA_BAR_1H_HZ_PER_T, WATER_PPM

DEMO_SEED = 42
TITLE_ZH = "稳态：重复激发后信号怎样稳定下来"
HEADING = "Steady state under repeated excitation"
T1_S = 1.0
T2_S = 0.080
T2DASH_S = 1.0e6
PD = 1.0
TR_S = (0.040, 0.200)
TE_S = 0.006
FLIP_DEG = 60.0
RF_DURATION_S = 200e-6
N_REPETITIONS = 80
SWEEP_REPETITIONS = 320
SWEEP_FLIPS_DEG = np.arange(1.0, 91.0)
N_ISOCHROMATS = 64
FOV_M = 0.16
NYQUIST_PER_M = 1.0e6
SPOILER_AREA_PER_M = 8.0 / FOV_M
SPOILER_DURATION_S = 1e-3
READOUT_FLAT_S = 2e-3
ADC_DWELL_S = 40e-6
N_ADC = 41
STEADY_REL_TOL = 0.01
TAIL_COUNT = 10
FIGURE_NAMES = (
    "steady_state_sequence_magnetization.png",
    "steady_state_repetitions.png",
    "steady_state_flip_angle.png",
)
BLUE = "#2568a6"
GREEN = "#21845c"
ORANGE = "#cb7730"
PURPLE = "#8055a2"
INK = "#263244"


def _seed(seed: int) -> None:
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))


def build_sequence(*, tr_s: float, flip_deg: float = FLIP_DEG,
                   repetitions: int = N_REPETITIONS, dense_adc: bool = True):
    """Same hard RF pulse each TR; actual kx=0 echo followed by a spoiler.

    All excitation phases are zero. Ideal transverse removal is supplied by
    MRzero's perfect_spoiling, in addition to the explicit gradient spoiler.
    A gradient spoiler alone is not claimed to implement perfect spoiling.
    """
    if not np.isfinite(tr_s) or tr_s < 0.012:
        raise ValueError("TR must be finite and at least 12 ms")
    if not np.isfinite(flip_deg) or not 0 < flip_deg <= 90:
        raise ValueError("flip angle must be in (0, 90] degrees")
    if repetitions < 1 or int(repetitions) != repetitions:
        raise ValueError("repetitions must be a positive integer")
    system = pp.Opts(
        max_grad=30, grad_unit="mT/m", max_slew=130, slew_unit="T/m/s",
        rf_dead_time=100e-6, adc_dead_time=20e-6, rf_raster_time=10e-6,
        grad_raster_time=10e-6, B0=B0_TESLA,
    )
    raster = system.grad_raster_time
    if abs(tr_s / raster - round(tr_s / raster)) > 1e-6:
        raise ValueError("TR must lie on the gradient raster")
    seq = pp.Sequence(system)
    rf = pp.make_block_pulse(
        np.deg2rad(flip_deg), duration=RF_DURATION_S, system=system,
        delay=system.rf_dead_time, phase_offset=0.0, use="excitation",
    )
    rf_center = float(rf.delay + rf.center)
    readout = pp.make_trapezoid(
        "x", amplitude=2.0 / FOV_M / READOUT_FLAT_S,
        flat_time=READOUT_FLAT_S, system=system,
    )
    pre = pp.make_trapezoid("x", area=-readout.area / 2, duration=1e-3, system=system)
    spoil = pp.make_trapezoid(
        "x", area=SPOILER_AREA_PER_M, duration=SPOILER_DURATION_S, system=system,
    )
    n_adc = N_ADC if dense_adc else 1
    adc_delay = readout.rise_time + READOUT_FLAT_S / 2 - n_adc * ADC_DWELL_S / 2
    adc = pp.make_adc(n_adc, dwell=ADC_DWELL_S, delay=adc_delay, system=system)
    ro_start = rf_center + TE_S - readout.rise_time - READOUT_FLAT_S / 2
    elapsed = 0.0

    def add(*events):
        nonlocal elapsed
        seq.add_block(*events)
        elapsed += float(pp.calc_duration(*events))

    def until(target):
        delay = target - elapsed
        if delay < -1e-9:
            raise ValueError("TR too short for the gradient echo and spoiler")
        if delay > 1e-9:
            add(pp.make_delay(delay))

    for rep in range(int(repetitions)):
        start = rep * tr_s
        until(start)
        add(rf)
        add(pp.make_delay(0.3e-3))
        add(pre)
        until(start + ro_start)
        add(readout, adc)
        add(pp.make_delay(0.3e-3))
        add(spoil)
        until(start + tr_s)
    ok, errors = seq.check_timing()
    if not ok:
        raise RuntimeError(f"gradient-echo timing failed: {errors[:3]}")
    return seq


def _import_sequence(seq):
    handle, name = tempfile.mkstemp(prefix="steady_state_", suffix=".seq")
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


def _data(*, batch_flips: np.ndarray | None = None):
    if batch_flips is None:
        x = ((np.arange(N_ISOCHROMATS) + 0.5) / N_ISOCHROMATS - 0.5) * FOV_M
        pos = [[float(v), 0.0, 0.0] for v in x]
        pd, b1 = PD / N_ISOCHROMATS, 1.0
    else:
        # Independent experiments in one call, not a spatial B1 phantom.
        # Identity receive weights keep each experiment's signal separate.
        pos = [[0.0, 0.0, 0.0] for _ in batch_flips]
        pd, b1 = PD, (batch_flips / 90.0).tolist()
    data = mr0.CustomVoxelPhantom(
        pos=pos, PD=pd, T1=T1_S, T2=T2_S, T2dash=T2DASH_S,
        D=0.0, B0=0.0, B1=b1,
    ).build()
    data.voxel_pos = data.voxel_pos.float()
    data.nyquist = torch.full((3,), NYQUIST_PER_M)
    if batch_flips is not None:
        data.coil_sens = torch.eye(len(batch_flips), dtype=torch.cfloat)
    return data


def _simulate(mrseq, data, *, seed: int) -> np.ndarray:
    _seed(seed)
    with torch.no_grad(), warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="To copy construct from a tensor")
        samples = mr0.isochromat_sim(
            mrseq, data, spin_count=1, perfect_spoiling=True, print_progress=False,
        )
    return samples.detach().cpu().numpy().astype(np.complex128)


def _record(mrseq, data, *, seed: int) -> dict:
    """MRzero isochromat operators, retaining pre-RF Mz and a dense first-4 trace.

    ADC is evaluated at the imported event endpoints, exactly as in the engine.
    Extra display samples interpolate integrated gradient moments between
    imported endpoints; they never replace the engine's ADC samples.
    """
    _seed(seed)
    spin_pos = 2 * np.pi * (torch.rand(1, 3) - 0.5) * (0.5 / data.nyquist)
    omega = torch.tan(np.pi * 0.999 * torch.linspace(-0.5, 0.5, 1))
    omega = omega[torch.randperm(1)]
    coil = data.coil_sens.t().to(torch.cfloat) * data.PD.unsqueeze(1)
    spins = torch.zeros((data.PD.numel(), 1, 3))
    spins[:, :, 2] = 1.0
    times, mz, envelope, net = [], [], [], []
    pre, post, rf_times, adc, adc_times, adc_moments = [], [], [], [], [], []
    absolute, index = 0.0, -1

    def save(t, state):
        mag = state[:, 0, :].detach().cpu().numpy()
        weights = data.PD.detach().cpu().numpy()
        times.append(t)
        mz.append(float(weights @ mag[:, 2]))
        envelope.append(float(weights @ np.hypot(mag[:, 0], mag[:, 1])))
        net.append(float(abs(weights @ (mag[:, 0] + 1j * mag[:, 1]))))

    def evolve(start, t, moment):
        state = relax(start, data.T1, data.T2, t)
        state = dephase(state, omega, data.T2dash, t)
        state = intravoxel_precess(state, moment, spin_pos)
        state = B0_precess(state, data.B0, t)
        return grad_precess(state, moment, data.voxel_pos)

    with torch.no_grad():
        for rep in mrseq:
            excitation = rep.pulse.usage == PulseUsage.EXCIT
            if excitation:
                index += 1
                pre.append(float(spins[:, :, 2].mean()))
                rf_times.append(absolute)
            if index < 4:
                save(absolute, spins)
            if excitation:
                spins[:, :, :2] = 0
            spins = flip(spins, rep.pulse.angle, rep.pulse.phase, data.B1)
            if excitation:
                post.append(float(spins[:, :, 2].mean()))
            if index < 4:
                save(absolute, spins)
            start = spins
            local = rep.event_time.cumsum(0)
            moments = rep.gradm.cumsum(0)
            previous_t = 0.0
            previous_g = torch.zeros(3)
            for e in range(rep.event_count):
                end_t = float(local[e])
                if 0 <= index < 4:
                    count = max(1, int(np.ceil((end_t - previous_t) / 0.0004)))
                    for fraction in np.linspace(0, 1, count + 1)[1:]:
                        t = previous_t + fraction * (end_t - previous_t)
                        g = previous_g + fraction * (moments[e] - previous_g)
                        save(absolute + t, evolve(start, t, g))
                spins = evolve(start, local[e], moments[e])
                if rep.adc_usage[e] > 0:
                    sample = measure(spins, coil) * torch.exp(1j * rep.adc_phase[e])
                    adc.append(complex(sample.reshape(-1)[0]))
                    adc_times.append(absolute + end_t)
                    adc_moments.append(moments[e].numpy().copy())
                previous_t, previous_g = end_t, moments[e]
            absolute += float(local[-1]) if len(local) else 0.0
    origin = rf_times[0]
    return {
        "time_s": np.asarray(times) - origin, "mz": np.asarray(mz),
        "transverse_individual_mean": np.asarray(envelope),
        "transverse_net_abs": np.asarray(net), "mz_before_rf": np.asarray(pre),
        "mz_after_rf": np.asarray(post), "rf_time_s": np.asarray(rf_times) - origin,
        "adc": np.asarray(adc), "adc_time_s": np.asarray(adc_times) - origin,
        "adc_gradient_moment_per_m": np.asarray(adc_moments),
    }


def analytical_check(tr_s: float, flip_deg) -> dict:
    """Ideal spoiled-GRE formula, never used as plotted simulation data."""
    alpha = np.deg2rad(flip_deg)
    e1 = np.exp(-tr_s / T1_S)
    mz_ss = (1 - e1) / (1 - e1 * np.cos(alpha))
    return {"mz_ss": mz_ss, "signal_ss": mz_ss * np.sin(alpha) * np.exp(-TE_S / T2_S),
            "ernst_deg": float(np.rad2deg(np.arccos(e1)))}


def acquire_train(*, tr_s: float, flip_deg: float = FLIP_DEG,
                  repetitions: int = N_REPETITIONS, seed: int = DEMO_SEED) -> dict:
    seq = build_sequence(tr_s=tr_s, flip_deg=flip_deg, repetitions=repetitions)
    mrseq = _import_sequence(seq)
    data = _data()
    samples = _simulate(mrseq, data, seed=seed).reshape(repetitions, N_ADC)
    recorded = _record(mrseq, data, seed=seed)
    echoes = np.abs(samples[:, N_ADC // 2])
    timing = recorded["adc_time_s"].reshape(repetitions, N_ADC)
    moment = recorded["adc_gradient_moment_per_m"].reshape(repetitions, N_ADC, 3)
    actual_te = timing[:, N_ADC // 2] - recorded["rf_time_s"]
    if len(recorded["mz_before_rf"]) != repetitions:
        raise RuntimeError("import changed the number of excitation pulses")
    reference = analytical_check(tr_s, flip_deg)
    final = float(np.mean(echoes[-TAIL_COUNT:]))
    # Empirical stationarity, relative to the simulated tail, not the formula.
    relative = np.abs(echoes - final) / final
    stable = np.maximum.accumulate(relative[::-1])[::-1] <= STEADY_REL_TOL
    steady_from = int(np.flatnonzero(stable)[0] + 1) if stable.any() else None
    n = np.arange(repetitions)
    e1 = np.exp(-tr_s / T1_S)
    mz_check = reference["mz_ss"] + (1 - reference["mz_ss"]) * (
        e1 * np.cos(np.deg2rad(flip_deg))
    ) ** n
    signal_check = mz_check * np.sin(np.deg2rad(flip_deg)) * np.exp(-TE_S / T2_S)
    waveform = seq.waveforms()[0]
    return {
        "tr_s": tr_s, "flip_deg": flip_deg, "repetitions": repetitions,
        "echo_abs": echoes, "steady_signal": final, "steady_from_repetition": steady_from,
        "tail_peak_to_peak": float(np.ptp(echoes[-TAIL_COUNT:])),
        "recorded": recorded,
        "gradient_time_s": waveform[0] - float(seq.get_block(1).rf.delay + RF_DURATION_S / 2),
        "gradient_Hz_per_m": waveform[1],
        "checks": {
            "sequence_timing_ok": True,
            "max_adc_recorder_abs_diff": float(np.max(np.abs(samples.ravel() - recorded["adc"]))),
            "max_te_abs_error_s": float(np.max(np.abs(actual_te - TE_S))),
            "max_echo_gradient_moment_per_m": float(np.max(np.abs(moment[:, N_ADC // 2]))),
            "max_tr_abs_error_s": float(np.max(np.abs(np.diff(recorded["rf_time_s"]) - tr_s)))
            if repetitions > 1 else 0.0,
            "analytical_steady_signal": float(reference["signal_ss"]),
            "analytical_transient_max_abs_diff": float(np.max(np.abs(echoes - signal_check))),
            "analytical_mz_before_max_abs_diff": float(np.max(np.abs(recorded["mz_before_rf"] - mz_check))),
        },
    }


def acquire_flip_sweep(*, tr_s: float, seed: int = DEMO_SEED) -> dict:
    # One channel per independent flip-angle experiment. All plotted points
    # are full isochromat_sim ADC results, not a sampled steady-state formula.
    seq = build_sequence(tr_s=tr_s, flip_deg=90, repetitions=SWEEP_REPETITIONS, dense_adc=False)
    samples = _simulate(_import_sequence(seq), _data(batch_flips=SWEEP_FLIPS_DEG), seed=seed)
    signals = np.abs(samples)
    tail = signals[-TAIL_COUNT:]
    steady = np.mean(tail, axis=0)
    peak = int(np.argmax(steady))
    check = analytical_check(tr_s, SWEEP_FLIPS_DEG)
    return {
        "tr_s": tr_s, "flip_deg": SWEEP_FLIPS_DEG.copy(),
        "repetitions": SWEEP_REPETITIONS, "steady_signal": steady,
        "last_ten_signals": tail,
        "max_tail_relative_peak_to_peak": float(np.max(np.ptp(tail, axis=0) / steady)),
        "best_sampled_flip_deg": float(SWEEP_FLIPS_DEG[peak]),
        "best_sampled_signal": float(steady[peak]),
        "analytical_ernst_deg": check["ernst_deg"],
        "analytical_signal_max_abs_diff": float(np.max(np.abs(steady - check["signal_ss"]))),
    }


def run_steady_state(*, seed: int = DEMO_SEED) -> dict:
    return {
        "seed": int(seed),
        "trains": [acquire_train(tr_s=tr, seed=seed) for tr in TR_S],
        "sweeps": [acquire_flip_sweep(tr_s=tr, seed=seed) for tr in TR_S],
    }


def _cjk_font() -> str:
    preferred = ("msyh.ttc", "notosanssc", "notosanscjk", "simhei.ttf", "wqy-microhei")
    paths = sorted(font_manager.findSystemFonts())
    for name in preferred:
        for path in paths:
            if name in path.lower().replace(" ", ""):
                return path
    raise RuntimeError("A Chinese font is required: install Microsoft YaHei or Noto Sans CJK/SC")


def _finish(fig, path):
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)


def _axes(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e7ebef", linewidth=0.7)
    ax.set_axisbelow(True)


def render_sequence(path: Path, bundle: dict):
    train = bundle["trains"][0]
    rec = train["recorded"]
    fig, axes = plt.subplots(3, 1, figsize=(13, 10.5), sharex=True,
                             gridspec_kw={"height_ratios": [1.35, 1.6, 1.9]})
    fig.subplots_adjust(top=0.87, bottom=0.13, left=0.10, right=0.97, hspace=0.27)
    fig.suptitle("先看发生了什么：同样的射频，下一次能翻出的磁化却变少了", fontsize=18, y=0.97)
    fig.text(0.10, 0.92, "扰相梯度回波 · 每隔 40 ms 激发一次 · 翻转角 60° · 蓝点为回波中心的采集位置", fontsize=12)
    ax = axes[0]
    rf_ms = rec["rf_time_s"][:4] * 1000
    for i, t in enumerate(rf_ms):
        ax.plot([t, t], [1.3, 1.95], color=ORANGE, lw=4)
        ax.text(t + 1.7, 1.85, f"第{i + 1}次射频", color=ORANGE, fontsize=11)
        ax.scatter(t + TE_S * 1000, 0.05, color=BLUE, s=45, zorder=5)
    gx = train["gradient_Hz_per_m"]
    ax.plot(train["gradient_time_s"] * 1000, 0.7 + gx / np.max(gx) * 0.38,
            color=PURPLE, lw=1.6)
    for y in (0.05, 0.7, 1.3):
        ax.axhline(y, color="#b6bec8", lw=0.6)
    ax.annotate("", xy=(0, 2.15), xytext=(40, 2.15),
                arrowprops={"arrowstyle": "<->", "color": INK})
    ax.text(20, 2.35, "TR = 40 ms（射频中心间隔）", ha="center", fontsize=11)
    ax.annotate("采集位置（每次脉冲后 6 ms）", xy=(6, 0.05), xytext=(14, -0.48),
                color=BLUE, arrowprops={"arrowstyle": "->", "color": BLUE}, fontsize=11)
    ax.annotate("扰相梯度", xy=(8.1, 1.04), xytext=(20, 0.95), color=PURPLE,
                arrowprops={"arrowstyle": "->", "color": PURPLE}, fontsize=11)
    ax.set_yticks([0.05, 0.7, 1.5], ["采集", "梯度", "射频"])
    ax.set_ylim(-0.65, 2.8)
    ax.set_title("① 相同的射频反复打；读出后加扰相梯度", loc="left", fontsize=13)
    ax.spines[["top", "right", "bottom", "left"]].set_visible(False)
    ax.tick_params(axis="both", length=0)
    t = rec["time_s"] * 1000
    ax = axes[1]
    ax.plot(t, rec["mz"], color=GREEN, lw=2.4)
    ax.axhline(1, color="#9aa3ad", ls="--", lw=1)
    ax.text(128, 1.015, "平衡值 = 1", color="#626d79", fontsize=11)
    ax.scatter(rf_ms, rec["mz_before_rf"][:4], s=40, facecolor="white", edgecolor=GREEN, zorder=5)
    ax.annotate("两次脉冲之间：纵向磁化在恢复", xy=(27, rec["mz"][np.argmin(abs(t - 27))]),
                xytext=(18, 0.78), color=GREEN, fontsize=12,
                arrowprops={"arrowstyle": "->", "color": GREEN})
    ax.annotate("下一次开始时\n还没恢复到平衡", xy=(40, rec["mz_before_rf"][1]),
                xytext=(57, 0.72), color=GREEN, fontsize=12,
                arrowprops={"arrowstyle": "->", "color": GREEN})
    ax.set_ylabel("纵向磁化 / 平衡值")
    ax.set_ylim(0, 1.12)
    ax.set_title("② 看绿线：射频使它骤降，恢复又被下一次射频打断", loc="left", fontsize=13)
    _axes(ax)
    ax = axes[2]
    ax.plot(t, rec["transverse_individual_mean"], color=ORANGE, lw=2)
    ax.plot(t, rec["transverse_net_abs"], color=BLUE, lw=2)
    ax.scatter(rf_ms + TE_S * 1000, train["echo_abs"][:4], color=BLUE, s=40, zorder=5)
    ax.annotate("橙线：各等色团横向幅度的平均\n脉冲后产生，随后按 T2 衰减", xy=(23, 0.64),
                xytext=(16, 0.95), fontsize=11, color=ORANGE,
                arrowprops={"arrowstyle": "->", "color": ORANGE})
    ax.annotate("蓝线：相位相加后的合信号\n蓝点一次比一次低", xy=(46, train["echo_abs"][1]),
                xytext=(66, 0.55), fontsize=12, color=BLUE,
                arrowprops={"arrowstyle": "->", "color": BLUE})
    ax.annotate("扰相后：合信号接近 0", xy=(12, 0), xytext=(15, 0.18), fontsize=11,
                color=BLUE, arrowprops={"arrowstyle": "->", "color": BLUE})
    ax.set_ylim(-0.035, 1.19)
    ax.set_title("③ 看蓝点：可供翻转的纵向磁化少了，采到的回波也小了", loc="left", fontsize=13)
    ax.set_ylabel("横向幅度 / 平衡值")
    ax.set_xlabel("时间（ms；从第一次射频中心算起）")
    _axes(ax)
    for ax in axes:
        ax.set_xlim(-2, 158)
        for rf_t in rf_ms:
            ax.axvline(rf_t, color=ORANGE, alpha=0.13, lw=5, zorder=0)
    fig.text(0.10, 0.055,
             "B0 = 3.0 T，水在共振上；T1 = 1000 ms、T2 = 80 ms 是教学值，非实测组织值。\n"
             "射频竖线标位置；仿真以射频中心瞬时翻转。下一次射频前另施加理想完全扰相。", fontsize=11, color="#566170")
    _finish(fig, path)


def render_repetitions(path: Path, bundle: dict):
    fig, axes = plt.subplots(2, 1, figsize=(12.5, 8.5), sharex=True)
    fig.subplots_adjust(top=0.85, bottom=0.15, left=0.11, right=0.96, hspace=0.32)
    fig.suptitle("重复足够多次后：每次开始时一样，采到的信号也一样", fontsize=18, y=0.97)
    fig.text(0.11, 0.90, "相同 60° 射频，相同 6 ms 回波时间；只改变重复时间 TR。显示前 30 次，实际各模拟 80 次。", fontsize=12)
    for train, color in zip(bundle["trains"], (BLUE, ORANGE)):
        n = np.arange(1, 31)
        tr_ms = round(train["tr_s"] * 1000)
        axes[0].plot(n, train["recorded"]["mz_before_rf"][:30], "o-", color=color, ms=4, lw=2)
        axes[1].plot(n, train["echo_abs"][:30], "o-", color=color, ms=4, lw=2)
        for ax, value in ((axes[0], train["recorded"]["mz_before_rf"][-1]),
                          (axes[1], train["steady_signal"])):
            ax.text(22, value + 0.035, f"TR = {tr_ms} ms", color=color, fontsize=12)
        axes[1].text(28, train["steady_signal"] - 0.045, f"{train['steady_signal']:.2f}",
                     color=color, fontsize=12, ha="center")
        stable = train["steady_from_repetition"]
        axes[1].scatter(stable, train["echo_abs"][stable - 1], facecolor="white", edgecolor=color,
                        s=100, linewidth=1.7, zorder=5)
    axes[0].set_title("① 每次射频脉冲前的纵向磁化：恢复与消耗逐渐达到平衡", loc="left", fontsize=13)
    axes[0].set_ylabel("脉冲前纵向磁化 / 平衡值")
    axes[0].set_ylim(0, 1.12)
    axes[0].annotate("第一次从平衡出发，两组都等于 1", xy=(1, 1), xytext=(5, 0.91), fontsize=12,
                     arrowprops={"arrowstyle": "->", "color": INK})
    axes[1].set_title("② 每次回波中心采到的信号：短 TR 恢复更少，稳态信号更低", loc="left", fontsize=13)
    axes[1].set_ylabel("采集信号幅度 / 平衡值")
    axes[1].set_xlabel("第几次射频激发（每次采一个回波中心）")
    axes[1].set_ylim(-0.03, 0.95)
    axes[1].annotate("第一次相同；后续信号下降", xy=(1, bundle["trains"][0]["echo_abs"][0]),
                     xytext=(4, 0.75), fontsize=12, arrowprops={"arrowstyle": "->", "color": INK})
    axes[1].text(13, 0.47, "圈出首次进入稳态 1% 范围的位置\n之后的回波保持在该范围内", fontsize=12, color=INK)
    for ax in axes:
        _axes(ax)
        ax.set_xlim(0.5, 30.8)
        ax.set_xticks([1, 5, 10, 15, 20, 25, 30])
    fig.text(0.11, 0.045,
             "实线与圆点均来自 MRzero 仿真。稳态范围以最后 10 次的均值为参照；完整 80 次与核对数字见 JSON。\n"
             "稳态是每个 TR 对应位置的磁化重复；一个 TR 内仍会发生翻转、衰减和恢复。", fontsize=11, color="#566170")
    _finish(fig, path)


def render_flip_angle(path: Path, bundle: dict):
    fig, ax = plt.subplots(figsize=(12.5, 7.5))
    fig.subplots_adjust(top=0.81, bottom=0.18, left=0.11, right=0.96)
    fig.suptitle("稳态下，翻转角越大，信号不一定越大", fontsize=19, y=0.96)
    fig.text(0.11, 0.87, "每个角度从平衡出发重复 320 次，取最后 10 次回波的平均；两条曲线都来自仿真。", fontsize=12)
    for sweep, color, offset in zip(bundle["sweeps"], (BLUE, ORANGE), ((15, 0.09), (16, 0.005))):
        ax.plot(sweep["flip_deg"], sweep["steady_signal"], color=color, lw=2.4)
        x, y = sweep["best_sampled_flip_deg"], sweep["best_sampled_signal"]
        ax.scatter(x, y, s=100, marker="*", color=color, zorder=5)
        ax.plot([x, x], [0, y], ls=":", color=color, lw=1.3)
        ax.annotate(f"TR = {sweep['tr_s'] * 1000:.0f} ms\n扫描中最大：{x:.0f}°，信号 {y:.2f}",
                    xy=(x, y), xytext=(x + offset[0], y + offset[1]), fontsize=13, color=color,
                    arrowprops={"arrowstyle": "->", "color": color})
    ax.text(49, 0.018, "角度太大：留给下一次的纵向磁化更少", fontsize=12, color=INK)
    ax.set_xlabel("翻转角（度）")
    ax.set_ylabel("稳态采集信号幅度 / 平衡值")
    ax.set_xlim(0, 92)
    ax.set_ylim(0, 0.37)
    ax.set_xticks([0, 15, 30, 45, 60, 75, 90])
    _axes(ax)
    fig.text(0.11, 0.055,
             "星号是 1° 网格上的仿真最大值；理想完全扰相公式的最优角（Ernst 角）只作 JSON 中的独立核对。\n"
             "最佳角依赖 TR、T1 及扰相条件；这里不是临床参数推荐。T1 = 1000 ms、T2 = 80 ms，TE = 6 ms。", fontsize=11, color="#566170")
    _finish(fig, path)


def _serializable(value):
    if isinstance(value, np.ndarray):
        if np.iscomplexobj(value):
            return {"real": value.real.tolist(), "imag": value.imag.tolist()}
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: _serializable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_serializable(item) for item in value]
    return value


def teaching_document(bundle: dict) -> dict:
    public_trains = []
    for train in bundle["trains"]:
        # Keep all 80 central echoes and pre/post-RF values, and every point
        # actually drawn in F1. Do not serialize thousands of unused ADCs.
        public = {key: value for key, value in train.items()
                  if key not in ("recorded", "gradient_time_s", "gradient_Hz_per_m")}
        recorded = train["recorded"]
        public["recorded"] = {key: value for key, value in recorded.items()
                              if key not in ("adc", "adc_time_s", "adc_gradient_moment_per_m")}
        mask = train["gradient_time_s"] <= 4 * train["tr_s"]
        public["gradient_time_s"] = train["gradient_time_s"][mask]
        public["gradient_Hz_per_m"] = train["gradient_Hz_per_m"][mask]
        public["first_readout"] = {
            "adc": recorded["adc"][:N_ADC],
            "adc_time_s": recorded["adc_time_s"][:N_ADC],
            "gradient_moment_per_m": recorded["adc_gradient_moment_per_m"][:N_ADC],
        }
        public_trains.append(public)
    return _serializable({
        "method": "pypulseq_mrzero_ideally_spoiled_gradient_echo",
        "heading": HEADING, "title_zh": TITLE_ZH, "seed": bundle["seed"],
        "packages": {name: version(name) for name in ("MRzeroCore", "pypulseq", "torch", "numpy", "matplotlib")},
        "field": {"B0_T": B0_TESLA, "f0_Hz": F0_HZ, "water_ppm": WATER_PPM,
                  "water_Hz": 0.0, "gamma_bar_Hz_per_T": GAMMA_BAR_1H_HZ_PER_T},
        "teaching": {"PD": PD, "T1_s": T1_S, "T2_s": T2_S, "T2dash_s": T2DASH_S,
                     "note": "Teaching values, not measured tissue values.",
                     "start": "equilibrium, Mz = 1", "flip_deg": FLIP_DEG, "TE_s": TE_S},
        "simulation": {
            "engine": "MRzeroCore.isochromat_sim", "perfect_spoiling": True,
            "rf_duration_s": RF_DURATION_S, "rf_phase_rad": 0.0, "samples_onres": 1,
            "n_isochromats": N_ISOCHROMATS, "fov_m": FOV_M, "spin_count": 1,
            "nyquist_per_m": NYQUIST_PER_M, "spoiler_area_per_m": SPOILER_AREA_PER_M,
            "spoiler_duration_s": SPOILER_DURATION_S, "spoiler_cycles": 8,
            "adc_samples_per_readout": N_ADC, "adc_dwell_s": ADC_DWELL_S,
            "echo_sample_zero_based": N_ADC // 2,
            "spoiling_note": "Explicit gradient spoiler plus ideal transverse reset before each excitation. A gradient alone need not achieve this.",
            "recorder_note": "MRzero operators; imported-event ADC independently matches isochromat_sim. Display-only extra points interpolate integrated gradient moments.",
            "sweep_batching": "Independent on-resonant point experiments in one call: B1=angle/90 and identity receive weights separate the experiments. This is not a spatial B1 map or a real receive array.",
        },
        "steady_definition": {"relative_tolerance": STEADY_REL_TOL, "reference": "mean of last 10 simulated echoes",
                              "first_stable": "first repetition after which every remaining echo stays within 1% of the reference"},
        "analytical_check_only": {
            "mz_ss": "(1-exp(-TR/T1))/(1-cos(alpha)*exp(-TR/T1))",
            "signal_ss": "Mz_ss*sin(alpha)*exp(-TE/T2)",
            "ernst_angle": "acos(exp(-TR/T1))",
            "plot_source": "All echo curves and flip-angle points are simulated ADC; formulas are not the plotted source.",
        },
        "trains": public_trains, "flip_sweeps": bundle["sweeps"],
        "limits": [
            "Teaching simulation, not a clinical tool, scanner measurement, or paper reproduction.",
            "Teaching T1 and T2 are not measured tissue values; no brain phantom is used.",
            "Ideal complete spoiling, uniform B1 within each experiment, on-resonance water, no diffusion, flow, noise or slice profile.",
            "Hard pulses are instantaneous at their centers in the import; no relaxation during finite RF.",
            "The optimum is a 1-degree sampled maximum under these assumptions, not a universally optimal scanner flip angle.",
            "Steady state is periodic at matching positions in TR, not constant magnetization throughout TR.",
        ],
        "figures": list(FIGURE_NAMES),
    })


def run_all_figures(*, seed: int = DEMO_SEED, out_dir: Path) -> dict:
    font_path = _cjk_font()  # Fail before a long run if Chinese cannot be drawn.
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    font_manager.fontManager.addfont(font_path)
    family = FontProperties(fname=font_path).get_name()
    with plt.rc_context({"font.family": family, "font.size": 11, "axes.unicode_minus": False,
                         "text.color": INK, "axes.labelcolor": INK, "axes.titlecolor": INK}):
        bundle = run_steady_state(seed=seed)
        render_sequence(out_dir / FIGURE_NAMES[0], bundle)
        render_repetitions(out_dir / FIGURE_NAMES[1], bundle)
        render_flip_angle(out_dir / FIGURE_NAMES[2], bundle)
    document = teaching_document(bundle)
    document["rendering"] = {"chinese_font_family": family, "dpi": 180}
    (out_dir / "steady_state.json").write_text(
        json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    bundle["figure_names"] = list(FIGURE_NAMES)
    return bundle
