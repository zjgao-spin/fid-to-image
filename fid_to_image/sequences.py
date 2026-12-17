"""Pulse sequences for the teaching demos.

Hard-pulse pulse-acquire and spin echo, a frequency-encoding readout, a
slice-selective sinc played with a slice-select gradient, a Cartesian
phase-encode loop in front of that readout, a second phase-encode loop that
stacks those planes into a kx–ky–kz volume, a multislice Cartesian loop that
shifts the same sinc with an RF frequency offset, and gradient-echo and
spin-echo readouts whose echo time is the time from the excitation center to
kx = 0.
"""

from __future__ import annotations

from copy import copy

import numpy as np
import pypulseq as pp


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
    )


def free_induction_decay(
    flip_deg: float = 90.0,
    n_adc: int = 200,
    adc_duration: float = 0.200,
    rf_duration: float = 200e-6,
) -> pp.Sequence:
    """One non-selective excitation, then an ADC, with no gradients.

    The block pulse is a 200 µs hard pulse, played once. Nothing refocuses
    it and no imaging gradient is added, so the ADC is a free-induction
    readout. MRzero imports the radiofrequency event as one instantaneous
    rotation at the pulse center.
    """
    system = _system()
    if int(n_adc) < 2:
        raise ValueError(f"n_adc must be at least 2, got {n_adc}")
    if float(adc_duration) <= 0 or float(rf_duration) <= 0:
        raise ValueError("adc_duration and rf_duration must be positive")
    seq = pp.Sequence(system)
    rf = pp.make_block_pulse(
        np.deg2rad(flip_deg),
        system=system,
        duration=float(rf_duration),
        delay=system.rf_dead_time,
        use="excitation",
    )
    adc = pp.make_adc(
        num_samples=int(n_adc),
        duration=float(adc_duration),
        delay=system.adc_dead_time,
        system=system,
    )
    seq.add_block(rf)
    seq.add_block(adc)
    return seq


def pulse_acquire(
    flip_deg: float = 90.0,
    n_adc: int = 512,
    adc_duration: float = 0.256,
    rf_duration: float = 200e-6,
    *,
    acq_delay: float = 0.0,
    b0_tesla: float = 3.0,
) -> pp.Sequence:
    """One hard-pulse excitation, optional delay, then ADC. No gradients.

    ``acq_delay`` is an extra delay block between the RF block and the ADC
    block (raster-rounded). It is an acquisition delay after excitation, not
    an echo time: there is no 180° pulse. Do not call this delay TE.

    ``b0_tesla`` is written only onto this sequence's ``Opts``. Chemical
    shift in hertz is computed at 3.0 T in the spectrum module; it does not
    read a 1.5 T system default. This does not change ``_system()``, which
    ``free_induction_decay`` still uses.
    """
    if int(n_adc) < 2:
        raise ValueError(f"n_adc must be at least 2, got {n_adc}")
    if float(adc_duration) <= 0 or float(rf_duration) <= 0:
        raise ValueError("adc_duration and rf_duration must be positive")
    if float(acq_delay) < 0:
        raise ValueError(f"acq_delay must be >= 0, got {acq_delay}")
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
    raster = float(system.grad_raster_time)
    seq = pp.Sequence(system)
    rf = pp.make_block_pulse(
        np.deg2rad(flip_deg),
        system=system,
        duration=float(rf_duration),
        delay=system.rf_dead_time,
        use="excitation",
    )
    adc = pp.make_adc(
        num_samples=int(n_adc),
        duration=float(adc_duration),
        delay=system.adc_dead_time,
        system=system,
    )
    seq.add_block(rf)
    if float(acq_delay) > 0:
        delay = max(raster, round(float(acq_delay) / raster) * raster)
        seq.add_block(pp.make_delay(delay))
    seq.add_block(adc)
    return seq


def pulse_acquire_spin_echo(
    te: float,
    n_adc: int = 64,
    adc_duration: float = 0.008,
    rf_duration: float = 200e-6,
    *,
    b0_tesla: float = 3.0,
) -> pp.Sequence:
    """Hard-pulse 90°–τ–180°–τ spin echo with ADC centered on TE=2τ.

    Uses the same 200 µs hard-pulse family as the FID readout, not a
    slice-selective sinc. No slice-select, no crushers, no imaging gradients.
    ``te`` is the echo time from the 90° center to the ADC mid-sample; τ=TE/2
    is the 90-center→180-center and 180-center→ADC-mid interval.
    """
    if float(te) <= 0:
        raise ValueError(f"te must be positive, got {te}")
    if int(n_adc) < 2:
        raise ValueError(f"n_adc must be at least 2, got {n_adc}")
    if float(adc_duration) <= 0 or float(rf_duration) <= 0:
        raise ValueError("adc_duration and rf_duration must be positive")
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
    raster = float(system.grad_raster_time)
    seq = pp.Sequence(system)
    rf90 = pp.make_block_pulse(
        np.pi / 2,
        system=system,
        duration=float(rf_duration),
        delay=system.rf_dead_time,
        use="excitation",
    )
    rf180 = pp.make_block_pulse(
        np.pi,
        system=system,
        duration=float(rf_duration),
        delay=system.rf_dead_time,
        use="refocusing",
    )
    rf_center = float(system.rf_dead_time) + float(rf_duration) / 2.0
    rf_block = float(pp.calc_duration(rf90))
    half = float(te) / 2.0
    d1 = half - rf_block
    if d1 < raster:
        raise ValueError(f"TE={te} is too short for the RF blocks (d1={d1})")
    d1 = round(d1 / raster) * raster
    adc_mid_into = float(system.adc_dead_time) + float(adc_duration) / 2.0
    d2 = half - (rf_block - rf_center) - adc_mid_into
    if d2 < raster:
        raise ValueError(
            f"adc_duration={adc_duration} is too long to center the ADC on TE={te} (d2={d2})"
        )
    d2 = round(d2 / raster) * raster
    adc = pp.make_adc(
        num_samples=int(n_adc),
        duration=float(adc_duration),
        delay=system.adc_dead_time,
        system=system,
    )
    seq.add_block(rf90)
    seq.add_block(pp.make_delay(d1))
    seq.add_block(rf180)
    seq.add_block(pp.make_delay(d2))
    seq.add_block(adc)
    return seq


def frequency_encode_readout(
    *,
    n_adc: int = 128,
    dwell_s: float = 20e-6,
    fov_m: float = 0.16,
    readout_sign: float = -1.0,
    flip_deg: float = 90.0,
    rf_duration: float = 200e-6,
    b0_tesla: float = 3.0,
    gamma_hz_per_t: float = 42_576_000.0,
) -> tuple[pp.Sequence, dict]:
    """90° hard pulse, readout prephaser, then a readout plateau with the ADC.

    The prephaser has the opposite sign to the plateau and half the plateau's
    area, so the echo (k_x = 0) sits at the middle of the ADC window. That
    interval is only there to center k-space. It is not an echo time: there
    is no 180°.

    ``readout_sign`` is the plateau polarity. The teaching demo uses −1 so a
    rod at positive x peaks at positive ``fftfreq``. ``|G|`` is
    ``BW / (γ/(2π) · FOV)`` with ``BW = 1/dwell``. No slice-select and no
    phase-encode.

    The chemical-shift displacement demo calls this same builder. Off-resonance
    is not a second sequence: each isochromat's MRzero ``B0`` carries the
    chemical-shift offset.
    """
    if int(n_adc) < 2:
        raise ValueError(f"n_adc must be at least 2, got {n_adc}")
    if float(dwell_s) <= 0 or float(fov_m) <= 0 or float(rf_duration) <= 0:
        raise ValueError("dwell_s, fov_m, and rf_duration must be positive")
    if abs(abs(float(readout_sign)) - 1.0) > 1e-12:
        raise ValueError(f"readout_sign must be +1 or -1, got {readout_sign}")
    n_adc = int(n_adc)
    dwell_s = float(dwell_s)
    fov_m = float(fov_m)
    gamma_hz_per_t = float(gamma_hz_per_t)
    bandwidth_hz = 1.0 / dwell_s
    g_abs = bandwidth_hz / (gamma_hz_per_t * fov_m)
    amplitude = float(readout_sign) * gamma_hz_per_t * g_abs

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
        raise RuntimeError(
            f"pypulseq gamma {system.gamma} does not match γ/(2π) = {gamma_hz_per_t}"
        )
    if abs(amplitude) >= float(system.max_grad):
        raise RuntimeError(
            f"readout amplitude {amplitude} Hz/m exceeds max_grad {system.max_grad}"
        )

    flat_time = dwell_s * n_adc
    gx = pp.make_trapezoid(
        channel="x",
        amplitude=amplitude,
        flat_time=flat_time,
        system=system,
    )
    if abs(float(gx.flat_time) - flat_time) > 1e-12:
        raise RuntimeError(
            f"readout flat time {gx.flat_time} s does not equal N·dwell = {flat_time} s"
        )
    if abs(float(gx.amplitude) - amplitude) > 1e-6 * abs(amplitude):
        raise RuntimeError(
            f"readout amplitude {gx.amplitude} Hz/m drifted from {amplitude} Hz/m"
        )

    # Same |amplitude| as the plateau, with a flat time that makes the area
    # exactly half. The rise matches, so the prephaser is shorter, not stronger.
    raster = float(system.grad_raster_time)
    flat_pre = 0.5 * float(gx.flat_time) - 0.5 * float(gx.rise_time)
    flat_pre = round(flat_pre / raster) * raster
    if flat_pre < raster:
        gx_pre = pp.make_trapezoid(
            channel="x",
            area=-float(gx.area) / 2.0,
            system=system,
        )
    else:
        gx_pre = pp.make_trapezoid(
            channel="x",
            amplitude=-float(gx.amplitude),
            flat_time=flat_pre,
            system=system,
        )
    area_err = abs(float(gx_pre.area) + 0.5 * float(gx.area))
    if area_err > 1e-6 * abs(float(gx.area)):
        gx_pre = pp.make_trapezoid(
            channel="x",
            area=-float(gx.area) / 2.0,
            system=system,
        )
        area_err = abs(float(gx_pre.area) + 0.5 * float(gx.area))
    if area_err > 1e-6 * abs(float(gx.area)):
        raise RuntimeError(
            f"prephaser area {gx_pre.area} is not half the readout area {gx.area}"
        )
    if float(gx_pre.amplitude) * float(gx.amplitude) >= 0:
        raise RuntimeError("prephaser and readout must have opposite signs")

    adc = pp.make_adc(
        num_samples=n_adc,
        dwell=dwell_s,
        delay=float(gx.rise_time),
        system=system,
    )
    if abs(float(adc.delay) - float(gx.rise_time)) > 1e-12:
        raise RuntimeError(
            f"ADC delay {adc.delay} s left the readout rise {gx.rise_time} s, "
            "so the samples would not sit on the plateau"
        )
    if abs(float(adc.dwell) * n_adc - float(gx.flat_time)) > 1e-9:
        raise RuntimeError("ADC window does not equal the readout flat time")

    rf = pp.make_block_pulse(
        np.deg2rad(flip_deg),
        system=system,
        duration=float(rf_duration),
        delay=system.rf_dead_time,
        use="excitation",
    )
    seq = pp.Sequence(system)
    seq.add_block(rf)
    seq.add_block(gx_pre)
    seq.add_block(gx, adc)
    timing_ok, timing_errors = seq.check_timing()
    if not timing_ok:
        raise RuntimeError(f"frequency-encoding timing failed: {timing_errors[:3]}")

    kspace = seq.calculate_kspace(output_as_dict=True)
    kx = np.asarray(kspace["k_traj_adc"][0], dtype=np.float64).reshape(-1)
    if kx.size != n_adc:
        raise RuntimeError(f"expected {n_adc} k-space samples, got {kx.size}")
    kx_center = 0.5 * (float(kx[n_adc // 2 - 1]) + float(kx[n_adc // 2]))
    if abs(kx_center) > 1e-3:
        raise RuntimeError(f"k-space is not centered at mid-ADC (k_x={kx_center} 1/m)")

    meta = {
        "n_adc": n_adc,
        "dwell_s": dwell_s,
        "fov_m": fov_m,
        "bandwidth_hz": bandwidth_hz,
        "pixel_bandwidth_hz": bandwidth_hz / n_adc,
        "delta_x_m": fov_m / n_adc,
        "g_abs_T_per_m": g_abs,
        "g_abs_mT_per_m": g_abs * 1e3,
        "readout_sign": float(readout_sign),
        "readout_amplitude_Hz_per_m": float(gx.amplitude),
        "readout_area_per_m": float(gx.area),
        "readout_rise_s": float(gx.rise_time),
        "readout_flat_s": float(gx.flat_time),
        "readout_fall_s": float(gx.fall_time),
        "prephaser_amplitude_Hz_per_m": float(gx_pre.amplitude),
        "prephaser_area_per_m": float(gx_pre.area),
        "prephaser_rise_s": float(gx_pre.rise_time),
        "prephaser_flat_s": float(gx_pre.flat_time),
        "prephaser_fall_s": float(gx_pre.fall_time),
        "rf_duration_s": float(rf.shape_dur),
        "rf_delay_s": float(rf.delay),
        "rf_flip_deg": float(flip_deg),
        "adc_delay_s": float(adc.delay),
        "kx_adc_first_per_m": float(kx[0]),
        "kx_adc_last_per_m": float(kx[-1]),
        "kx_mid_adc_per_m": kx_center,
        "gamma_hz_per_t": gamma_hz_per_t,
        "b0_tesla": float(b0_tesla),
        "timing_ok": True,
    }
    return seq, meta


def _waveform_kz(seq: pp.Sequence) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """Integrate the played Gz waveform from the start of the sequence.

    Gradient vertices are piecewise linear, so the trapezoidal integral on
    those vertices is the moment in cycles/m (pypulseq amplitude is Hz/m).
    Returns ``(time_s, kz_per_m, t_rf_center_s, t_adc_s)``.
    """
    wave, tfp_excitation, _tfp_ref, t_adc, _fp_adc = seq.waveforms_and_times(append_RF=True)
    gz = np.asarray(wave[2])
    if gz.size == 0:
        raise RuntimeError("slice-select sequence has no Gz waveform")
    time_s = np.real(np.asarray(gz[0], dtype=np.complex128)).astype(np.float64)
    grad_hz_per_m = np.real(np.asarray(gz[1], dtype=np.complex128)).astype(np.float64)
    t_adc_s = np.real(np.asarray(t_adc, dtype=np.complex128)).astype(np.float64).reshape(-1)
    if t_adc_s.size == 0:
        raise RuntimeError("slice-select sequence has no ADC samples")
    t_rf_center_s = float(np.real(np.asarray(tfp_excitation, dtype=np.complex128)[0, 0]))
    if time_s[0] > 0.0:
        time_s = np.concatenate([[0.0], time_s])
        grad_hz_per_m = np.concatenate([[0.0], grad_hz_per_m])
    if time_s[-1] < float(t_adc_s[-1]):
        time_s = np.concatenate([time_s, [float(t_adc_s[-1])]])
        grad_hz_per_m = np.concatenate([grad_hz_per_m, [0.0]])
    moment = 0.5 * (grad_hz_per_m[:-1] + grad_hz_per_m[1:]) * np.diff(time_s)
    kz_per_m = np.concatenate([[0.0], np.cumsum(moment)])
    return time_s, kz_per_m, t_rf_center_s, t_adc_s


def slice_select_excitation(
    *,
    flip_deg: float = 90.0,
    duration_s: float = 2.56e-3,
    time_bw_product: float = 4.0,
    slice_thickness_m: float = 0.010,
    slice_offset_m: float = 0.0,
    n_adc: int = 16,
    dwell_s: float = 20e-6,
    b0_tesla: float = 3.0,
    gamma_hz_per_t: float = 42_576_000.0,
) -> tuple[pp.Sequence, dict]:
    """90° truncated sinc, slice-select gradient, rephaser, then a short ADC.

    The RF envelope is an unapodized sinc,

    ``numpy.sinc(BW_rf * (t - T/2))``, ``numpy.sinc(x) = sin(π x) / (π x)``,

    with ``BW_rf = time_bw_product / duration_s``. That bandwidth is the full
    width of the rectangular spectrum of the infinite sinc. The plateau
    amplitude is ``BW_rf / slice_thickness_m`` in Hz/m, so

    ``Δz = BW_rf / ((γ/2π) |Gz|)``.

    ``center_pos`` is 0.5. The rephaser area is −½ the slice-select area,
    including both ramps. That cancels the gradient moment from the RF center
    through the falling ramp, so ``k_z`` at the ADC equals ``k_z`` at the RF
    center. The ADC is a sample of transverse magnetization after that
    rephaser. It is not an echo time: there is no 180°.

    ``slice_offset_m`` sets ``rf.freq_offset = Gz * slice_offset_m``, with
    ``Gz`` the plateau in Hz/m. The phase offset stays 0. Offset 0 leaves the
    pulse on resonance, centered at z = 0.

    No phase-encode and no readout gradient.
    """
    duration_s = float(duration_s)
    time_bw_product = float(time_bw_product)
    slice_thickness_m = float(slice_thickness_m)
    slice_offset_m = float(slice_offset_m)
    dwell_s = float(dwell_s)
    gamma_hz_per_t = float(gamma_hz_per_t)
    flip_deg = float(flip_deg)
    n_adc = int(n_adc)
    if duration_s <= 0 or time_bw_product <= 0 or slice_thickness_m <= 0 or dwell_s <= 0:
        raise ValueError("duration, time-bandwidth product, slice thickness, and dwell must be positive")
    if n_adc < 1:
        raise ValueError(f"n_adc must be at least 1, got {n_adc}")
    if not 0.0 < flip_deg <= 180.0:
        raise ValueError(f"flip_deg must be in (0, 180], got {flip_deg}")

    system = pp.Opts(
        max_grad=30,
        grad_unit="mT/m",
        max_slew=130,
        slew_unit="T/m/s",
        rf_dead_time=100e-6,
        adc_dead_time=20e-6,
        rf_raster_time=10e-6,
        grad_raster_time=10e-6,
        rf_ringdown_time=0.0,
        B0=float(b0_tesla),
    )
    if abs(float(system.gamma) - gamma_hz_per_t) > 1e-6:
        raise RuntimeError(
            f"pypulseq gamma {system.gamma} does not match γ/(2π) = {gamma_hz_per_t}"
        )
    raster = float(system.rf_raster_time)
    n_rf = int(round(duration_s / raster))
    if n_rf < 2 or abs(n_rf * raster - duration_s) > 1e-12:
        raise ValueError(
            f"duration_s={duration_s} is not a positive multiple of the RF raster {raster}"
        )
    bandwidth_hz = time_bw_product / duration_s

    rf, gz, gzr = pp.make_sinc_pulse(
        flip_angle=np.deg2rad(flip_deg),
        system=system,
        duration=duration_s,
        slice_thickness=slice_thickness_m,
        time_bw_product=time_bw_product,
        apodization=0.0,
        center_pos=0.5,
        return_gz=True,
        use="excitation",
        delay=0.0,
    )
    if int(np.asarray(rf.signal).size) != n_rf:
        raise RuntimeError(f"expected {n_rf} RF samples, got {np.asarray(rf.signal).size}")
    if abs(float(rf.freq_offset)) > 1e-9 or abs(float(rf.phase_offset)) > 1e-9:
        raise RuntimeError("make_sinc_pulse did not start on resonance with zero phase offset")
    freq_offset = float(gz.amplitude) * slice_offset_m
    rf.freq_offset = freq_offset
    if abs(float(rf.phase_offset)) > 1e-9:
        raise RuntimeError("a slice offset is a frequency offset; the phase offset stays 0")
    if gz.channel != "z" or gzr.channel != "z":
        raise RuntimeError("slice-select gradients must be on z")
    if abs(float(gz.flat_time) - duration_s) > 1e-12:
        raise RuntimeError(
            f"slice-select flat time {gz.flat_time} s does not equal the RF duration {duration_s} s"
        )
    g_hz_per_m = float(gz.amplitude)
    g_expected = bandwidth_hz / slice_thickness_m
    if abs(g_hz_per_m - g_expected) > 1e-6 * abs(g_expected):
        raise RuntimeError(
            f"plateau {g_hz_per_m} Hz/m drifted from BW_rf/Δz = {g_expected} Hz/m"
        )
    if abs(float(rf.delay) - (float(gz.delay) + float(gz.rise_time))) > 1e-12:
        raise RuntimeError("RF window is not aligned with the slice-select plateau")
    area_err = abs(float(gzr.area) + 0.5 * float(gz.area))
    if area_err > 1e-6 * abs(float(gz.area)):
        raise RuntimeError(
            f"rephaser area {gzr.area} is not −½ the slice-select area {gz.area}"
        )
    if float(gzr.amplitude) * float(gz.amplitude) >= 0:
        raise RuntimeError("rephaser and slice-select plateau must have opposite signs")

    adc = pp.make_adc(
        num_samples=n_adc,
        dwell=dwell_s,
        delay=system.adc_dead_time,
        system=system,
    )
    seq = pp.Sequence(system)
    seq.add_block(rf, gz)
    seq.add_block(gzr)
    seq.add_block(adc)
    timing_ok, timing_errors = seq.check_timing()
    if not timing_ok:
        raise RuntimeError(f"slice-select timing failed: {timing_errors[:3]}")
    refocus = np.asarray(seq.calculate_kspace(output_as_dict=True)["t_refocusing"])
    if refocus.size != 0:
        raise RuntimeError("slice-select excitation has a refocusing pulse")

    time_s, kz_per_m, t_rf_center_s, t_adc_s = _waveform_kz(seq)
    k_center = float(np.interp(t_rf_center_s, time_s, kz_per_m))
    k_adc = float(np.interp(float(t_adc_s[0]), time_s, kz_per_m))
    if abs(k_center - 0.5 * float(gz.area)) > 1e-4:
        raise RuntimeError(
            f"k_z at the RF center ({k_center} 1/m) is not half the slice-select area"
        )
    if abs(k_adc - k_center) > 1e-4:
        raise RuntimeError(
            f"k_z at the ADC ({k_adc} 1/m) does not match k_z at the RF center ({k_center} 1/m)"
        )
    if abs(t_rf_center_s - (float(rf.delay) + 0.5 * duration_s)) > 1e-9:
        raise RuntimeError("recorded RF center is not the middle of the sinc")

    g_abs = g_hz_per_m / gamma_hz_per_t
    meta = {
        "flip_deg": flip_deg,
        "duration_s": duration_s,
        "time_bw_product": time_bw_product,
        "apodization": 0.0,
        "center_pos": 0.5,
        "n_rf": n_rf,
        "rf_raster_s": raster,
        "rf_delay_s": float(rf.delay),
        "rf_center_s": t_rf_center_s,
        "rf_peak_Hz": float(np.max(np.real(np.asarray(rf.signal)))),
        "rf_min_Hz": float(np.min(np.real(np.asarray(rf.signal)))),
        "bandwidth_hz": bandwidth_hz,
        "slice_thickness_requested_m": slice_thickness_m,
        "slice_offset_m": slice_offset_m,
        "rf_freq_offset_hz": freq_offset,
        "predicted_thickness_m": bandwidth_hz / g_hz_per_m,
        "g_plateau_Hz_per_m": g_hz_per_m,
        "g_abs_T_per_m": g_abs,
        "g_abs_mT_per_m": g_abs * 1e3,
        "gz_area_per_m": float(gz.area),
        "gz_delay_s": float(gz.delay),
        "gz_rise_s": float(gz.rise_time),
        "gz_flat_s": float(gz.flat_time),
        "gz_fall_s": float(gz.fall_time),
        "gzr_amplitude_Hz_per_m": float(gzr.amplitude),
        "gzr_area_per_m": float(gzr.area),
        "gzr_rise_s": float(gzr.rise_time),
        "gzr_flat_s": float(gzr.flat_time),
        "gzr_fall_s": float(gzr.fall_time),
        "rephaser_over_slice_select_area": float(gzr.area) / float(gz.area),
        "n_adc": n_adc,
        "dwell_s": dwell_s,
        "adc_delay_s": float(adc.delay),
        "adc_first_s": float(t_adc_s[0]),
        "time_rf_center_to_adc_s": float(t_adc_s[0]) - t_rf_center_s,
        "k_rf_center_per_m": k_center,
        "k_adc_per_m": k_adc,
        "gamma_hz_per_t": gamma_hz_per_t,
        "b0_tesla": float(b0_tesla),
        "timing_ok": True,
    }
    return seq, meta


def phase_encode_ordinates(n_phase: int, fov_y_m: float) -> np.ndarray:
    """Phase-encode ordinates in acquisition order, in cycles/m.

    ``ky[n] = (N/2 − 1/2 − n) / FOV_y`` for ``n = 0 … N−1``. The first line
    is the most positive ky, and the step is ``Δky = −1/FOV_y``. ``FOV_y =
    1/|Δky|``. For even N the samples straddle ky = 0; none sits on it. That
    is the same centering as the readout samples about kx = 0.
    """
    n_phase = int(n_phase)
    fov_y_m = float(fov_y_m)
    if n_phase < 2 or n_phase % 2 != 0:
        raise ValueError(f"n_phase must be an even integer >= 2, got {n_phase}")
    if fov_y_m <= 0:
        raise ValueError(f"fov_y_m must be positive, got {fov_y_m}")
    n = np.arange(n_phase, dtype=np.float64)
    return (n_phase / 2.0 - 0.5 - n) / fov_y_m


def phase_encode_cartesian(
    *,
    n_read: int = 32,
    n_phase: int = 32,
    dwell_s: float = 20e-6,
    fov_x_m: float = 0.16,
    fov_y_m: float = 0.16,
    readout_sign: float = -1.0,
    recovery_s: float = 15.0,
    flip_deg: float = 90.0,
    rf_duration: float = 200e-6,
    b0_tesla: float = 3.0,
    gamma_hz_per_t: float = 42_576_000.0,
) -> tuple[pp.Sequence, dict]:
    """90° hard pulse, a phase-encode blip, then the centered readout, repeated.

    Each repetition is one Cartesian ky line. The phase-encode trapezoid is
    finished before the readout prephaser, so ky is constant while the ADC
    samples the readout plateau. Line ``n`` has area ``ky[n]`` from
    ``phase_encode_ordinates``. The first Gy is positive.

    The readout is the frequency-encoding plateau: ``Gx = readout_sign · |Gx|``,
    ``|Gx| = BW / ((γ/2π) FOV_x)``, ``BW = 1/dwell``. The prephaser has the
    opposite sign and half the plateau area, so kx = 0 at mid-ADC. That
    interval centers kx. It is not an echo time: there is no 180°.

    ``recovery_s`` is a wait after the readout, before the next excitation.
    With T1 = 1 s, 15 s puts the next excitation back at equilibrium. The
    wait is not an echo time. There is no slice-select gradient.

    Gradient moments in MRzero start again at each excitation. This builder
    does not rewind Gy. The encoding moment of a line is the moment after
    that line's excitation, which equals the blip area.
    """
    n_read = int(n_read)
    n_phase = int(n_phase)
    dwell_s = float(dwell_s)
    fov_x_m = float(fov_x_m)
    fov_y_m = float(fov_y_m)
    recovery_s = float(recovery_s)
    gamma_hz_per_t = float(gamma_hz_per_t)
    flip_deg = float(flip_deg)
    rf_duration = float(rf_duration)
    if n_read < 2 or n_read % 2 != 0:
        raise ValueError(f"n_read must be an even integer >= 2, got {n_read}")
    if dwell_s <= 0 or fov_x_m <= 0 or rf_duration <= 0:
        raise ValueError("dwell_s, fov_x_m, and rf_duration must be positive")
    if recovery_s <= 0:
        raise ValueError(f"recovery_s must be positive, got {recovery_s}")
    if abs(abs(float(readout_sign)) - 1.0) > 1e-12:
        raise ValueError(f"readout_sign must be +1 or -1, got {readout_sign}")
    ky = phase_encode_ordinates(n_phase, fov_y_m)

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
        raise RuntimeError(
            f"pypulseq gamma {system.gamma} does not match γ/(2π) = {gamma_hz_per_t}"
        )
    bandwidth_hz = 1.0 / dwell_s
    g_abs = bandwidth_hz / (gamma_hz_per_t * fov_x_m)
    amplitude = float(readout_sign) * gamma_hz_per_t * g_abs
    if abs(amplitude) >= float(system.max_grad):
        raise RuntimeError(
            f"readout amplitude {amplitude} Hz/m exceeds max_grad {system.max_grad}"
        )

    flat_time = dwell_s * n_read
    gx = pp.make_trapezoid(
        channel="x",
        amplitude=amplitude,
        flat_time=flat_time,
        system=system,
    )
    if abs(float(gx.flat_time) - flat_time) > 1e-12:
        raise RuntimeError(
            f"readout flat time {gx.flat_time} s does not equal N·dwell = {flat_time} s"
        )
    if abs(float(gx.amplitude) - amplitude) > 1e-6 * abs(amplitude):
        raise RuntimeError(
            f"readout amplitude {gx.amplitude} Hz/m drifted from {amplitude} Hz/m"
        )

    raster = float(system.grad_raster_time)
    flat_pre = 0.5 * float(gx.flat_time) - 0.5 * float(gx.rise_time)
    flat_pre = round(flat_pre / raster) * raster
    if flat_pre < raster:
        gx_pre = pp.make_trapezoid(
            channel="x",
            area=-float(gx.area) / 2.0,
            system=system,
        )
    else:
        gx_pre = pp.make_trapezoid(
            channel="x",
            amplitude=-float(gx.amplitude),
            flat_time=flat_pre,
            system=system,
        )
    area_err = abs(float(gx_pre.area) + 0.5 * float(gx.area))
    if area_err > 1e-6 * abs(float(gx.area)):
        gx_pre = pp.make_trapezoid(
            channel="x",
            area=-float(gx.area) / 2.0,
            system=system,
        )
        area_err = abs(float(gx_pre.area) + 0.5 * float(gx.area))
    if area_err > 1e-6 * abs(float(gx.area)):
        raise RuntimeError(
            f"prephaser area {gx_pre.area} is not half the readout area {gx.area}"
        )
    if float(gx_pre.amplitude) * float(gx.amplitude) >= 0:
        raise RuntimeError("prephaser and readout must have opposite signs")

    adc = pp.make_adc(
        num_samples=n_read,
        dwell=dwell_s,
        delay=float(gx.rise_time),
        system=system,
    )
    if abs(float(adc.delay) - float(gx.rise_time)) > 1e-12:
        raise RuntimeError(
            f"ADC delay {adc.delay} s left the readout rise {gx.rise_time} s, "
            "so the samples would not sit on the plateau"
        )
    if abs(float(adc.dwell) * n_read - float(gx.flat_time)) > 1e-9:
        raise RuntimeError("ADC window does not equal the readout flat time")

    # One duration for every blip, taken from the largest |ky|, so the
    # readout starts at the same time on every line.
    gy_max = pp.make_trapezoid(channel="y", area=float(ky[0]), system=system)
    gy_duration = float(pp.calc_duration(gy_max))
    gy_events = []
    for value in ky:
        gy = pp.make_trapezoid(
            channel="y",
            area=float(value),
            duration=gy_duration,
            system=system,
        )
        if abs(float(pp.calc_duration(gy)) - gy_duration) > 1e-12:
            raise RuntimeError(
                f"phase-encode duration {pp.calc_duration(gy)} s left {gy_duration} s"
            )
        if abs(float(gy.area) - float(value)) > 1e-6 * max(abs(float(value)), 1.0):
            raise RuntimeError(
                f"phase-encode area {gy.area} drifted from ky {value} 1/m"
            )
        if abs(float(gy.amplitude)) >= float(system.max_grad):
            raise RuntimeError(
                f"phase-encode amplitude {gy.amplitude} Hz/m exceeds max_grad {system.max_grad}"
            )
        gy_events.append(gy)
    if float(gy_events[0].amplitude) <= 0 or float(gy_events[-1].amplitude) >= 0:
        raise RuntimeError("the first phase-encode blip is positive and the last is negative")

    rf = pp.make_block_pulse(
        np.deg2rad(flip_deg),
        system=system,
        duration=rf_duration,
        delay=system.rf_dead_time,
        use="excitation",
    )
    recovery = pp.make_delay(recovery_s)
    seq = pp.Sequence(system)
    for gy in gy_events:
        seq.add_block(rf)
        seq.add_block(gy)
        seq.add_block(gx_pre)
        seq.add_block(gx, adc)
        seq.add_block(recovery)
    timing_ok, timing_errors = seq.check_timing()
    if not timing_ok:
        raise RuntimeError(f"phase-encoding timing failed: {timing_errors[:3]}")
    refocus = np.asarray(seq.calculate_kspace(output_as_dict=True)["t_refocusing"])
    if refocus.size != 0:
        raise RuntimeError("phase-encoding sequence has a refocusing pulse")

    kspace = seq.calculate_kspace(output_as_dict=True)
    kx_adc = np.asarray(kspace["k_traj_adc"][0], dtype=np.float64).reshape(-1)
    ky_adc = np.asarray(kspace["k_traj_adc"][1], dtype=np.float64).reshape(-1)
    if kx_adc.size != n_read * n_phase:
        raise RuntimeError(
            f"expected {n_read * n_phase} k-space samples, got {kx_adc.size}"
        )
    kx_line = kx_adc[:n_read]
    ky_line = ky_adc[:n_read]
    kx_center = 0.5 * (float(kx_line[n_read // 2 - 1]) + float(kx_line[n_read // 2]))
    if abs(kx_center) > 1e-3:
        raise RuntimeError(f"kx is not centered at mid-ADC (kx={kx_center} 1/m)")
    if float(np.max(ky_line) - np.min(ky_line)) > 1e-3:
        raise RuntimeError("ky changes during the first readout")
    if abs(float(np.mean(ky_line)) - float(ky[0])) > 1e-3:
        raise RuntimeError(
            f"first-line ky {float(np.mean(ky_line))} 1/m is not {float(ky[0])} 1/m"
        )

    keys = list(seq.block_events)
    block_durations = [float(pp.calc_duration(seq.get_block(key))) for key in keys[:5]]
    tr_s = float(sum(block_durations))
    gy_steps = []
    for value, gy in zip(ky, gy_events):
        gy_steps.append(
            {
                "ky_per_m": float(value),
                "area_per_m": float(gy.area),
                "amplitude_Hz_per_m": float(gy.amplitude),
                "amplitude_mT_per_m": float(gy.amplitude) / gamma_hz_per_t * 1e3,
                "rise_s": float(gy.rise_time),
                "flat_s": float(gy.flat_time),
                "fall_s": float(gy.fall_time),
            }
        )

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
        "delta_ky_per_m": -1.0 / fov_y_m,
        "g_abs_T_per_m": g_abs,
        "g_abs_mT_per_m": g_abs * 1e3,
        "readout_sign": float(readout_sign),
        "readout_amplitude_Hz_per_m": float(gx.amplitude),
        "readout_area_per_m": float(gx.area),
        "readout_rise_s": float(gx.rise_time),
        "readout_flat_s": float(gx.flat_time),
        "readout_fall_s": float(gx.fall_time),
        "prephaser_amplitude_Hz_per_m": float(gx_pre.amplitude),
        "prephaser_area_per_m": float(gx_pre.area),
        "prephaser_rise_s": float(gx_pre.rise_time),
        "prephaser_flat_s": float(gx_pre.flat_time),
        "prephaser_fall_s": float(gx_pre.fall_time),
        "rf_duration_s": float(rf.shape_dur),
        "rf_delay_s": float(rf.delay),
        "rf_flip_deg": flip_deg,
        "adc_delay_s": float(adc.delay),
        "kx_adc_first_per_m": float(kx_line[0]),
        "kx_adc_last_per_m": float(kx_line[-1]),
        "kx_mid_adc_per_m": kx_center,
        "ky_first_per_m": float(ky[0]),
        "ky_last_per_m": float(ky[-1]),
        "ky_per_m": [float(value) for value in ky],
        "gy_duration_s": gy_duration,
        "gy_steps": gy_steps,
        "recovery_s": recovery_s,
        "tr_s": tr_s,
        "block_durations_s": block_durations,
        "gamma_hz_per_t": gamma_hz_per_t,
        "b0_tesla": float(b0_tesla),
        "timing_ok": True,
    }
    return seq, meta


def _imaging_system(b0_tesla: float) -> pp.Opts:
    return pp.Opts(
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


def _hard_pulse(system: pp.Opts, flip_rad: float, rf_duration: float, use: str):
    return pp.make_block_pulse(
        float(flip_rad),
        system=system,
        duration=float(rf_duration),
        delay=system.rf_dead_time,
        use=use,
    )


def _rf_timing(system: pp.Opts, rf, rf_duration: float) -> tuple[float, float, float]:
    """Return (center inside the block, block duration, time from center to block end)."""
    center = float(system.rf_dead_time) + float(rf_duration) / 2.0
    block = float(pp.calc_duration(rf))
    return center, block, block - center


def _readout_pair(
    system: pp.Opts,
    *,
    n_adc: int,
    dwell_s: float,
    fov_m: float,
    readout_sign: float,
    gamma_hz_per_t: float,
    echo_fraction: float | None,
):
    """Readout plateau and, unless ``echo_fraction`` is None, the prephaser.

    ``echo_fraction`` is the fraction of the plateau flat time at which the
    readout moment cancels the prephaser. 0.5 puts kx = 0 halfway along the
    flat, between the two central ADC samples. None plays no prephaser: kx
    does not return to 0.
    """
    bandwidth_hz = 1.0 / float(dwell_s)
    g_abs = bandwidth_hz / (float(gamma_hz_per_t) * float(fov_m))
    amplitude = float(readout_sign) * float(gamma_hz_per_t) * g_abs
    if abs(amplitude) >= float(system.max_grad):
        raise RuntimeError(
            f"readout amplitude {amplitude} Hz/m exceeds max_grad {system.max_grad}"
        )
    flat_time = float(dwell_s) * int(n_adc)
    gx = pp.make_trapezoid(
        channel="x",
        amplitude=amplitude,
        flat_time=flat_time,
        system=system,
    )
    if abs(float(gx.flat_time) - flat_time) > 1e-12:
        raise RuntimeError(
            f"readout flat time {gx.flat_time} s does not equal N·dwell = {flat_time} s"
        )
    if abs(float(gx.amplitude) - amplitude) > 1e-6 * abs(amplitude):
        raise RuntimeError(
            f"readout amplitude {gx.amplitude} Hz/m drifted from {amplitude} Hz/m"
        )
    adc = pp.make_adc(
        num_samples=int(n_adc),
        dwell=float(dwell_s),
        delay=float(gx.rise_time),
        system=system,
    )
    if abs(float(adc.delay) - float(gx.rise_time)) > 1e-12:
        raise RuntimeError("ADC delay left the readout rise, so samples would leave the plateau")
    if abs(float(adc.dwell) * int(n_adc) - float(gx.flat_time)) > 1e-9:
        raise RuntimeError("ADC window does not equal the readout flat time")
    gx_pre = None
    if echo_fraction is not None:
        fraction = float(echo_fraction)
        if not 0.0 < fraction < 1.0:
            raise ValueError(f"echo_fraction must lie in (0, 1), got {echo_fraction}")
        moment = float(gx.amplitude) * (
            0.5 * float(gx.rise_time) + fraction * float(gx.flat_time)
        )
        gx_pre = pp.make_trapezoid(channel="x", area=-moment, system=system)
        area_err = abs(float(gx_pre.area) + moment)
        if area_err > 1e-6 * max(abs(moment), 1.0):
            raise RuntimeError(
                f"prephaser area {gx_pre.area} does not cancel the readout moment {moment}"
            )
        if float(gx_pre.amplitude) * float(gx.amplitude) >= 0.0:
            raise RuntimeError("prephaser and readout must have opposite signs")
    return gx, gx_pre, adc, g_abs, bandwidth_hz


def _phase_encode_blips(system: pp.Opts, ky: np.ndarray, gamma_hz_per_t: float):
    gy_max = pp.make_trapezoid(channel="y", area=float(ky[0]), system=system)
    gy_duration = float(pp.calc_duration(gy_max))
    events = []
    for value in ky:
        gy = pp.make_trapezoid(
            channel="y",
            area=float(value),
            duration=gy_duration,
            system=system,
        )
        if abs(float(pp.calc_duration(gy)) - gy_duration) > 1e-12:
            raise RuntimeError("phase-encode blips do not share one duration")
        if abs(float(gy.area) - float(value)) > 1e-6 * max(abs(float(value)), 1.0):
            raise RuntimeError(f"phase-encode area {gy.area} drifted from ky {value} 1/m")
        if abs(float(gy.amplitude)) >= float(system.max_grad):
            raise RuntimeError("phase-encode amplitude exceeds max_grad")
        events.append(gy)
    if float(events[0].amplitude) <= 0.0 or float(events[-1].amplitude) >= 0.0:
        raise RuntimeError("the first phase-encode blip is positive and the last is negative")
    steps = []
    for value, gy in zip(ky, events):
        steps.append(
            {
                "ky_per_m": float(value),
                "area_per_m": float(gy.area),
                "amplitude_Hz_per_m": float(gy.amplitude),
                "amplitude_mT_per_m": float(gy.amplitude) / float(gamma_hz_per_t) * 1e3,
                "rise_s": float(gy.rise_time),
                "flat_s": float(gy.flat_time),
                "fall_s": float(gy.fall_time),
            }
        )
    return events, gy_duration, steps


def _raster_delay(system: pp.Opts, seconds: float, *, what: str) -> float:
    raster = float(system.grad_raster_time)
    delay = round(float(seconds) / raster) * raster
    if delay < raster - 1e-15:
        raise ValueError(
            f"{what} delay {delay} s is below one gradient raster ({seconds} s requested)"
        )
    return float(delay)


def _zero_crossing(time_s: np.ndarray, values: np.ndarray) -> float | None:
    time_s = np.asarray(time_s, dtype=np.float64).reshape(-1)
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    hits = np.flatnonzero(values[:-1] * values[1:] <= 0.0)
    if hits.size == 0:
        return None
    index = int(hits[0])
    span = float(values[index + 1] - values[index])
    if abs(span) < 1e-18:
        return float(time_s[index])
    frac = float(-values[index] / span)
    return float(time_s[index] + frac * (time_s[index + 1] - time_s[index]))


def _line_kspace(seq: pp.Sequence, n_adc: int) -> dict:
    kspace = seq.calculate_kspace(output_as_dict=True)
    kx = np.asarray(kspace["k_traj_adc"][0], dtype=np.float64).reshape(-1)
    ky = np.asarray(kspace["k_traj_adc"][1], dtype=np.float64).reshape(-1)
    t_adc = np.asarray(kspace["t_adc"], dtype=np.float64).reshape(-1)
    t_ex = np.asarray(kspace["t_excitation"], dtype=np.float64).reshape(-1)
    t_ref = np.asarray(kspace["t_refocusing"], dtype=np.float64).reshape(-1)
    if kx.size % int(n_adc) != 0:
        raise RuntimeError(f"ADC count {kx.size} is not a multiple of n_adc {n_adc}")
    return {
        "kx": kx,
        "ky": ky,
        "t_adc": t_adc,
        "t_excitation": t_ex,
        "t_refocusing": t_ref,
    }


def _readout_meta(
    *,
    gx,
    gx_pre,
    adc,
    g_abs: float,
    bandwidth_hz: float,
    n_adc: int,
    dwell_s: float,
    fov_m: float,
    readout_sign: float,
    gamma_hz_per_t: float,
    b0_tesla: float,
    echo_fraction: float | None,
    rf_duration: float,
    flip_deg: float,
) -> dict:
    pre = gx_pre
    return {
        "n_adc": int(n_adc),
        "dwell_s": float(dwell_s),
        "fov_m": float(fov_m),
        "bandwidth_hz": float(bandwidth_hz),
        "pixel_bandwidth_hz": float(bandwidth_hz) / int(n_adc),
        "delta_x_m": float(fov_m) / int(n_adc),
        "g_abs_T_per_m": float(g_abs),
        "g_abs_mT_per_m": float(g_abs) * 1e3,
        "readout_sign": float(readout_sign),
        "readout_amplitude_Hz_per_m": float(gx.amplitude),
        "readout_area_per_m": float(gx.area),
        "readout_rise_s": float(gx.rise_time),
        "readout_flat_s": float(gx.flat_time),
        "readout_fall_s": float(gx.fall_time),
        "prephaser": pre is not None,
        "echo_fraction": None if echo_fraction is None else float(echo_fraction),
        "prephaser_amplitude_Hz_per_m": None if pre is None else float(pre.amplitude),
        "prephaser_area_per_m": None if pre is None else float(pre.area),
        "prephaser_rise_s": None if pre is None else float(pre.rise_time),
        "prephaser_flat_s": None if pre is None else float(pre.flat_time),
        "prephaser_fall_s": None if pre is None else float(pre.fall_time),
        "prephaser_duration_s": 0.0 if pre is None else float(pp.calc_duration(pre)),
        "rf_duration_s": float(rf_duration),
        "rf_flip_deg": float(flip_deg),
        "adc_delay_s": float(adc.delay),
        "gamma_hz_per_t": float(gamma_hz_per_t),
        "b0_tesla": float(b0_tesla),
        "timing_ok": True,
    }


def gradient_echo_line(
    *,
    n_adc: int = 48,
    dwell_s: float = 20e-6,
    fov_m: float = 0.16,
    readout_sign: float = -1.0,
    echo_fraction: float | None = 0.5,
    te_s: float | None = 20e-3,
    adc_start_s: float | None = None,
    flip_deg: float = 90.0,
    rf_duration: float = 200e-6,
    b0_tesla: float = 3.0,
    gamma_hz_per_t: float = 42_576_000.0,
) -> tuple[pp.Sequence, dict]:
    """90° hard pulse, optional readout prephaser, then the readout plateau.

    With a prephaser, ``te_s`` is the time from the RF center to the kx = 0
    crossing. That crossing is ``echo_fraction`` of the way along the plateau.
    It is the gradient echo. The ADC window starts earlier than this crossing.

    With ``echo_fraction=None`` there is no prephaser. ``adc_start_s`` is the
    time from the RF center to the first ADC sample. That interval is an
    acquisition delay. It is not an echo time: kx does not return to 0, and
    there is no 180°.
    """
    n_adc = int(n_adc)
    dwell_s = float(dwell_s)
    fov_m = float(fov_m)
    if n_adc < 2 or n_adc % 2 != 0:
        raise ValueError(f"n_adc must be an even integer >= 2, got {n_adc}")
    if dwell_s <= 0.0 or fov_m <= 0.0 or float(rf_duration) <= 0.0:
        raise ValueError("dwell_s, fov_m, and rf_duration must be positive")
    if abs(abs(float(readout_sign)) - 1.0) > 1e-12:
        raise ValueError(f"readout_sign must be +1 or -1, got {readout_sign}")
    system = _imaging_system(b0_tesla)
    if abs(float(system.gamma) - float(gamma_hz_per_t)) > 1e-6:
        raise RuntimeError(
            f"pypulseq gamma {system.gamma} does not match γ/(2π) = {gamma_hz_per_t}"
        )
    gx, gx_pre, adc, g_abs, bandwidth_hz = _readout_pair(
        system,
        n_adc=n_adc,
        dwell_s=dwell_s,
        fov_m=fov_m,
        readout_sign=readout_sign,
        gamma_hz_per_t=gamma_hz_per_t,
        echo_fraction=echo_fraction,
    )
    rf = _hard_pulse(system, np.deg2rad(flip_deg), rf_duration, "excitation")
    _center, _block, tail = _rf_timing(system, rf, rf_duration)
    pre_dur = 0.0 if gx_pre is None else float(pp.calc_duration(gx_pre))
    if echo_fraction is None:
        if te_s is not None:
            raise ValueError("a readout with no prephaser has an acquisition delay, not te_s")
        if adc_start_s is None or float(adc_start_s) <= 0.0:
            raise ValueError("adc_start_s is required when there is no prephaser")
        anchor = float(adc.delay) + 0.5 * dwell_s
        delay = _raster_delay(
            system,
            float(adc_start_s) - tail - pre_dur - anchor,
            what="acquisition delay",
        )
    else:
        if te_s is None or float(te_s) <= 0.0:
            raise ValueError("te_s must be positive when a prephaser forms the echo")
        if adc_start_s is not None:
            raise ValueError("adc_start_s is only for the readout with no prephaser")
        anchor = float(gx.rise_time) + float(echo_fraction) * float(gx.flat_time)
        delay = _raster_delay(
            system, float(te_s) - tail - pre_dur - anchor, what="echo-time"
        )
    seq = pp.Sequence(system)
    seq.add_block(rf)
    seq.add_block(pp.make_delay(delay))
    if gx_pre is not None:
        seq.add_block(gx_pre)
    seq.add_block(gx, adc)
    timing_ok, timing_errors = seq.check_timing()
    if not timing_ok:
        raise RuntimeError(f"gradient-echo timing failed: {timing_errors[:3]}")
    traced = _line_kspace(seq, n_adc)
    if traced["t_refocusing"].size != 0:
        raise RuntimeError("gradient echo has a refocusing pulse")
    if traced["t_excitation"].size != 1:
        raise RuntimeError("gradient-echo line should have one excitation")
    t_ex = float(traced["t_excitation"][0])
    t_adc = traced["t_adc"]
    kx = traced["kx"]
    crossing = _zero_crossing(t_adc, kx)
    if echo_fraction is None:
        if crossing is not None:
            raise RuntimeError("kx returned to 0 without a prephaser")
        if abs(float(t_adc[0]) - t_ex - float(adc_start_s)) > 1e-9:
            raise RuntimeError(
                f"first ADC sample at {float(t_adc[0]) - t_ex} s, requested {adc_start_s} s"
            )
        if not (abs(float(kx[-1])) > abs(float(kx[0])) > 0.0):
            raise RuntimeError("without a prephaser |kx| should grow through the ADC")
    else:
        if crossing is None:
            raise RuntimeError("prephaser did not bring kx through 0 during the ADC")
        if abs(crossing - t_ex - float(te_s)) > 1e-9:
            raise RuntimeError(
                f"kx = 0 at {crossing - t_ex} s after the RF center, requested TE {te_s} s"
            )
    meta = _readout_meta(
        gx=gx,
        gx_pre=gx_pre,
        adc=adc,
        g_abs=g_abs,
        bandwidth_hz=bandwidth_hz,
        n_adc=n_adc,
        dwell_s=dwell_s,
        fov_m=fov_m,
        readout_sign=readout_sign,
        gamma_hz_per_t=gamma_hz_per_t,
        b0_tesla=b0_tesla,
        echo_fraction=echo_fraction,
        rf_duration=rf_duration,
        flip_deg=flip_deg,
    )
    meta.update(
        {
            "kind": "gradient_echo_line",
            "delay_s": delay,
            "rf_delay_s": float(rf.delay),
            "t_excitation_s": t_ex,
            "t_adc_first_s": float(t_adc[0]),
            "t_adc_last_s": float(t_adc[-1]),
            "t_k0_s": None if crossing is None else float(crossing),
            "te_s": None if echo_fraction is None else float(crossing - t_ex),
            "adc_start_after_excitation_s": float(t_adc[0] - t_ex),
            "kx_adc_per_m": [float(value) for value in kx],
            "kx_adc_first_per_m": float(kx[0]),
            "kx_adc_last_per_m": float(kx[-1]),
            "refocusing_pulse": False,
        }
    )
    return seq, meta


def _cartesian_loop_meta(
    meta: dict,
    *,
    n_phase: int,
    fov_y_m: float,
    recovery_s: float,
    gy_duration: float,
    steps,
    block_durations,
    ky,
) -> dict:
    meta = dict(meta)
    meta.update(
        {
            "n_read": int(meta["n_adc"]),
            "n_phase": int(n_phase),
            "fov_x_m": float(meta["fov_m"]),
            "fov_y_m": float(fov_y_m),
            "delta_y_m": float(fov_y_m) / int(n_phase),
            "delta_ky_per_m": -1.0 / float(fov_y_m),
            "ky_first_per_m": float(ky[0]),
            "ky_last_per_m": float(ky[-1]),
            "ky_per_m": [float(value) for value in ky],
            "gy_duration_s": float(gy_duration),
            "gy_steps": steps,
            "recovery_s": float(recovery_s),
            "tr_s": float(sum(block_durations)),
            "block_durations_s": [float(value) for value in block_durations],
        }
    )
    return meta


def gradient_echo_cartesian(
    *,
    n_read: int = 32,
    n_phase: int = 32,
    dwell_s: float = 20e-6,
    fov_x_m: float = 0.16,
    fov_y_m: float = 0.16,
    te_s: float = 20e-3,
    readout_sign: float = -1.0,
    recovery_s: float = 15.0,
    flip_deg: float = 90.0,
    rf_duration: float = 200e-6,
    b0_tesla: float = 3.0,
    gamma_hz_per_t: float = 42_576_000.0,
) -> tuple[pp.Sequence, dict]:
    """Gradient-echo plane. kx = 0 at ``te_s`` after every excitation center.

    Each line is a 90° hard pulse, a delay, a phase-encode blip, the readout
    prephaser (half the plateau moment), and the readout. The prephaser, not
    the delay alone, puts the echo at mid-plateau. The recovery wait returns
    the next excitation to equilibrium. It is not an echo time. There is no 180°.
    """
    n_read = int(n_read)
    n_phase = int(n_phase)
    if n_phase < 2 or n_phase % 2 != 0:
        raise ValueError(f"n_phase must be an even integer >= 2, got {n_phase}")
    if float(recovery_s) <= 0.0:
        raise ValueError("recovery_s must be positive")
    system = _imaging_system(b0_tesla)
    if abs(float(system.gamma) - float(gamma_hz_per_t)) > 1e-6:
        raise RuntimeError(
            f"pypulseq gamma {system.gamma} does not match γ/(2π) = {gamma_hz_per_t}"
        )
    gx, gx_pre, adc, g_abs, bandwidth_hz = _readout_pair(
        system,
        n_adc=n_read,
        dwell_s=dwell_s,
        fov_m=fov_x_m,
        readout_sign=readout_sign,
        gamma_hz_per_t=gamma_hz_per_t,
        echo_fraction=0.5,
    )
    ky = (n_phase / 2.0 - 0.5 - np.arange(n_phase, dtype=np.float64)) / float(fov_y_m)
    gy_events, gy_duration, steps = _phase_encode_blips(system, ky, gamma_hz_per_t)
    rf = _hard_pulse(system, np.deg2rad(flip_deg), rf_duration, "excitation")
    _center, _block, tail = _rf_timing(system, rf, rf_duration)
    pre_dur = float(pp.calc_duration(gx_pre))
    anchor = float(gx.rise_time) + 0.5 * float(gx.flat_time)
    delay = _raster_delay(
        system,
        float(te_s) - tail - gy_duration - pre_dur - anchor,
        what="gradient-echo TE",
    )
    recovery = pp.make_delay(float(recovery_s))
    seq = pp.Sequence(system)
    for gy in gy_events:
        seq.add_block(rf)
        seq.add_block(pp.make_delay(delay))
        seq.add_block(gy)
        seq.add_block(gx_pre)
        seq.add_block(gx, adc)
        seq.add_block(recovery)
    timing_ok, timing_errors = seq.check_timing()
    if not timing_ok:
        raise RuntimeError(f"gradient-echo cartesian timing failed: {timing_errors[:3]}")
    traced = _line_kspace(seq, n_read)
    if traced["t_refocusing"].size != 0:
        raise RuntimeError("gradient-echo image has a refocusing pulse")
    if traced["t_excitation"].size != n_phase:
        raise RuntimeError(
            f"expected {n_phase} excitations, got {traced['t_excitation'].size}"
        )
    t_ex = float(traced["t_excitation"][0])
    t_adc = traced["t_adc"][:n_read]
    kx = traced["kx"][:n_read]
    crossing = _zero_crossing(t_adc, kx)
    if crossing is None or abs(crossing - t_ex - float(te_s)) > 1e-9:
        raise RuntimeError(f"image echo is not at TE={te_s} s (crossing {crossing})")
    keys = list(seq.block_events)
    block_durations = [float(pp.calc_duration(seq.get_block(key))) for key in keys[:6]]
    meta = _readout_meta(
        gx=gx,
        gx_pre=gx_pre,
        adc=adc,
        g_abs=g_abs,
        bandwidth_hz=bandwidth_hz,
        n_adc=n_read,
        dwell_s=dwell_s,
        fov_m=fov_x_m,
        readout_sign=readout_sign,
        gamma_hz_per_t=gamma_hz_per_t,
        b0_tesla=b0_tesla,
        echo_fraction=0.5,
        rf_duration=rf_duration,
        flip_deg=flip_deg,
    )
    meta = _cartesian_loop_meta(
        meta,
        n_phase=n_phase,
        fov_y_m=fov_y_m,
        recovery_s=recovery_s,
        gy_duration=gy_duration,
        steps=steps,
        block_durations=block_durations,
        ky=ky,
    )
    meta.update(
        {
            "kind": "gradient_echo_cartesian",
            "delay_s": delay,
            "rf_delay_s": float(rf.delay),
            "t_excitation_s": t_ex,
            "t_adc_first_s": float(t_adc[0]),
            "t_adc_last_s": float(t_adc[-1]),
            "t_k0_s": float(crossing),
            "te_s": float(crossing - t_ex),
            "adc_start_after_excitation_s": float(t_adc[0] - t_ex),
            "kx_adc_first_per_m": float(kx[0]),
            "kx_adc_last_per_m": float(kx[-1]),
            "kx_mid_adc_per_m": 0.5 * (float(kx[n_read // 2 - 1]) + float(kx[n_read // 2])),
            "refocusing_pulse": False,
        }
    )
    return seq, meta


def spin_echo_cartesian(
    *,
    n_read: int = 32,
    n_phase: int = 32,
    dwell_s: float = 20e-6,
    fov_x_m: float = 0.16,
    fov_y_m: float = 0.16,
    te_s: float = 50e-3,
    readout_sign: float = -1.0,
    recovery_s: float = 15.0,
    rf_duration: float = 200e-6,
    b0_tesla: float = 3.0,
    gamma_hz_per_t: float = 42_576_000.0,
) -> tuple[pp.Sequence, dict]:
    """Spin-echo plane. The 180° is at TE/2 and kx = 0 is at TE.

    Each line is a 90° hard pulse, a delay, a 180° hard pulse, a delay, the
    phase-encode blip, the readout prephaser, and the readout. The prephaser
    is after the 180°, so it plays the same role as in the gradient echo: it
    puts kx = 0 halfway along the plateau. The two delays make that instant
    equal to 2τ, with τ the 90°-center to 180°-center interval.

    No crushers and no slice-select gradient. The recovery wait is not an
    echo time.
    """
    n_read = int(n_read)
    n_phase = int(n_phase)
    te_s = float(te_s)
    if te_s <= 0.0:
        raise ValueError(f"te_s must be positive, got {te_s}")
    if n_phase < 2 or n_phase % 2 != 0:
        raise ValueError(f"n_phase must be an even integer >= 2, got {n_phase}")
    if float(recovery_s) <= 0.0:
        raise ValueError("recovery_s must be positive")
    system = _imaging_system(b0_tesla)
    if abs(float(system.gamma) - float(gamma_hz_per_t)) > 1e-6:
        raise RuntimeError(
            f"pypulseq gamma {system.gamma} does not match γ/(2π) = {gamma_hz_per_t}"
        )
    gx, gx_pre, adc, g_abs, bandwidth_hz = _readout_pair(
        system,
        n_adc=n_read,
        dwell_s=dwell_s,
        fov_m=fov_x_m,
        readout_sign=readout_sign,
        gamma_hz_per_t=gamma_hz_per_t,
        echo_fraction=0.5,
    )
    ky = (n_phase / 2.0 - 0.5 - np.arange(n_phase, dtype=np.float64)) / float(fov_y_m)
    gy_events, gy_duration, steps = _phase_encode_blips(system, ky, gamma_hz_per_t)
    rf90 = _hard_pulse(system, np.pi / 2.0, rf_duration, "excitation")
    rf180 = _hard_pulse(system, np.pi, rf_duration, "refocusing")
    center, _block, tail = _rf_timing(system, rf90, rf_duration)
    pre_dur = float(pp.calc_duration(gx_pre))
    anchor = float(gx.rise_time) + 0.5 * float(gx.flat_time)
    delay1 = _raster_delay(
        system, te_s / 2.0 - tail - center, what="spin-echo τ before the 180°"
    )
    delay2 = _raster_delay(
        system,
        te_s / 2.0 - tail - gy_duration - pre_dur - anchor,
        what="spin-echo τ after the 180°",
    )
    recovery = pp.make_delay(float(recovery_s))
    seq = pp.Sequence(system)
    for gy in gy_events:
        seq.add_block(rf90)
        seq.add_block(pp.make_delay(delay1))
        seq.add_block(rf180)
        seq.add_block(pp.make_delay(delay2))
        seq.add_block(gy)
        seq.add_block(gx_pre)
        seq.add_block(gx, adc)
        seq.add_block(recovery)
    timing_ok, timing_errors = seq.check_timing()
    if not timing_ok:
        raise RuntimeError(f"spin-echo cartesian timing failed: {timing_errors[:3]}")
    traced = _line_kspace(seq, n_read)
    if traced["t_excitation"].size != n_phase:
        raise RuntimeError(
            f"expected {n_phase} excitations, got {traced['t_excitation'].size}"
        )
    if traced["t_refocusing"].size != n_phase:
        raise RuntimeError(
            f"expected {n_phase} refocusing pulses, got {traced['t_refocusing'].size}"
        )
    t_ex = float(traced["t_excitation"][0])
    t_ref = float(traced["t_refocusing"][0])
    t_adc = traced["t_adc"][:n_read]
    kx = traced["kx"][:n_read]
    crossing = _zero_crossing(t_adc, kx)
    if crossing is None or abs(crossing - t_ex - te_s) > 1e-9:
        raise RuntimeError(f"spin-echo kx = 0 is not at TE={te_s} s")
    if abs((t_ref - t_ex) - te_s / 2.0) > 1e-9:
        raise RuntimeError(f"180° is not at TE/2 (τ={t_ref - t_ex} s, TE={te_s} s)")
    if abs((crossing - t_ref) - te_s / 2.0) > 1e-9:
        raise RuntimeError("the kx = 0 crossing is not one τ after the 180°")
    keys = list(seq.block_events)
    block_durations = [float(pp.calc_duration(seq.get_block(key))) for key in keys[:8]]
    meta = _readout_meta(
        gx=gx,
        gx_pre=gx_pre,
        adc=adc,
        g_abs=g_abs,
        bandwidth_hz=bandwidth_hz,
        n_adc=n_read,
        dwell_s=dwell_s,
        fov_m=fov_x_m,
        readout_sign=readout_sign,
        gamma_hz_per_t=gamma_hz_per_t,
        b0_tesla=b0_tesla,
        echo_fraction=0.5,
        rf_duration=rf_duration,
        flip_deg=90.0,
    )
    meta = _cartesian_loop_meta(
        meta,
        n_phase=n_phase,
        fov_y_m=fov_y_m,
        recovery_s=recovery_s,
        gy_duration=gy_duration,
        steps=steps,
        block_durations=block_durations,
        ky=ky,
    )
    meta.update(
        {
            "kind": "spin_echo_cartesian",
            "delay_before_refocus_s": delay1,
            "delay_after_refocus_s": delay2,
            "rf_delay_s": float(rf90.delay),
            "refocus_flip_deg": 180.0,
            "t_excitation_s": t_ex,
            "t_refocusing_s": t_ref,
            "t_adc_first_s": float(t_adc[0]),
            "t_adc_last_s": float(t_adc[-1]),
            "t_k0_s": float(crossing),
            "te_s": float(crossing - t_ex),
            "tau_s": float(t_ref - t_ex),
            "adc_start_after_excitation_s": float(t_adc[0] - t_ex),
            "kx_adc_first_per_m": float(kx[0]),
            "kx_adc_last_per_m": float(kx[-1]),
            "kx_mid_adc_per_m": 0.5 * (float(kx[n_read // 2 - 1]) + float(kx[n_read // 2])),
            "refocusing_pulse": True,
        }
    )
    return seq, meta


def _fixed_duration_blips(
    system: pp.Opts,
    channel: str,
    areas: np.ndarray,
    duration_s: float,
    gamma_hz_per_t: float,
    ordinate_name: str,
) -> tuple[list, list[dict]]:
    """Trapezoids of one area each, all lasting ``duration_s``.

    A shared duration lets Gy and Gz occupy the same block. The area is the
    phase-encode ordinate in 1/m.
    """
    events = []
    steps = []
    for value in areas:
        grad = pp.make_trapezoid(
            channel=channel,
            area=float(value),
            duration=float(duration_s),
            system=system,
        )
        if abs(float(pp.calc_duration(grad)) - float(duration_s)) > 1e-12:
            raise RuntimeError(
                f"{channel} blip duration {pp.calc_duration(grad)} s left {duration_s} s"
            )
        scale = max(abs(float(value)), 1.0)
        if abs(float(grad.area) - float(value)) > 1e-6 * scale:
            raise RuntimeError(
                f"{channel} blip area {grad.area} drifted from {value} 1/m"
            )
        if abs(float(grad.amplitude)) >= float(system.max_grad):
            raise RuntimeError(
                f"{channel} blip amplitude {grad.amplitude} Hz/m exceeds max_grad"
            )
        events.append(grad)
        steps.append(
            {
                f"{ordinate_name}_per_m": float(value),
                "area_per_m": float(grad.area),
                "amplitude_Hz_per_m": float(grad.amplitude),
                "amplitude_mT_per_m": float(grad.amplitude) / float(gamma_hz_per_t) * 1e3,
                "rise_s": float(grad.rise_time),
                "flat_s": float(grad.flat_time),
                "fall_s": float(grad.fall_time),
                "duration_s": float(pp.calc_duration(grad)),
            }
        )
    if float(events[0].amplitude) <= 0.0 or float(events[-1].amplitude) >= 0.0:
        raise RuntimeError(
            f"the first {channel} blip is positive and the last is negative"
        )
    return events, steps


def phase_encode_volume(
    *,
    n_read: int = 32,
    n_phase: int = 32,
    n_partition: int = 8,
    dwell_s: float = 20e-6,
    fov_x_m: float = 0.16,
    fov_y_m: float = 0.16,
    fov_z_m: float = 0.16,
    readout_sign: float = -1.0,
    recovery_s: float = 15.0,
    flip_deg: float = 90.0,
    rf_duration: float = 200e-6,
    b0_tesla: float = 3.0,
    gamma_hz_per_t: float = 42_576_000.0,
) -> tuple[pp.Sequence, dict]:
    """90° hard pulse, Gy and Gz blips together, then the centered readout.

    One excitation writes one kx line at one (ky, kz). The inner loop steps
    ky, so one pass is the Cartesian plane from ``phase_encode_cartesian``.
    The outer loop steps kz. Those planes are the volume.

    ky and kz use ``phase_encode_ordinates``: the first value is the most
    positive, and the step is −1/FOV. Gy and Gz are finished before the
    readout prephaser, so both are constant while the ADC samples the
    plateau. They share one duration, the longer of the two natural blips,
    and are played in the same block.

    The readout matches the phase-encoding demo. ``Gx = readout_sign · |Gx|``,
    ``|Gx| = BW / ((γ/2π) FOV_x)``, ``BW = 1/dwell``. The prephaser has the
    opposite sign and half the plateau area, so kx = 0 at mid-ADC. That
    interval centers kx. It is not an echo time.

    There is no slice-select gradient and no 180°. ``recovery_s`` is a wait
    after the readout. It is not an echo time. Gradient moments in MRzero
    start again at each excitation, so Gy and Gz are not rewound.
    """
    n_read = int(n_read)
    n_phase = int(n_phase)
    n_partition = int(n_partition)
    dwell_s = float(dwell_s)
    fov_x_m = float(fov_x_m)
    fov_y_m = float(fov_y_m)
    fov_z_m = float(fov_z_m)
    recovery_s = float(recovery_s)
    gamma_hz_per_t = float(gamma_hz_per_t)
    flip_deg = float(flip_deg)
    rf_duration = float(rf_duration)
    if n_read < 2 or n_read % 2 != 0:
        raise ValueError(f"n_read must be an even integer >= 2, got {n_read}")
    if dwell_s <= 0 or fov_x_m <= 0 or fov_z_m <= 0 or rf_duration <= 0:
        raise ValueError("dwell_s, fov_x_m, fov_z_m, and rf_duration must be positive")
    if recovery_s <= 0:
        raise ValueError(f"recovery_s must be positive, got {recovery_s}")
    if abs(abs(float(readout_sign)) - 1.0) > 1e-12:
        raise ValueError(f"readout_sign must be +1 or -1, got {readout_sign}")
    ky = phase_encode_ordinates(n_phase, fov_y_m)
    kz = phase_encode_ordinates(n_partition, fov_z_m)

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
        raise RuntimeError(
            f"pypulseq gamma {system.gamma} does not match γ/(2π) = {gamma_hz_per_t}"
        )
    bandwidth_hz = 1.0 / dwell_s
    g_abs = bandwidth_hz / (gamma_hz_per_t * fov_x_m)
    amplitude = float(readout_sign) * gamma_hz_per_t * g_abs
    if abs(amplitude) >= float(system.max_grad):
        raise RuntimeError(
            f"readout amplitude {amplitude} Hz/m exceeds max_grad {system.max_grad}"
        )

    flat_time = dwell_s * n_read
    gx = pp.make_trapezoid(
        channel="x",
        amplitude=amplitude,
        flat_time=flat_time,
        system=system,
    )
    if abs(float(gx.flat_time) - flat_time) > 1e-12:
        raise RuntimeError(
            f"readout flat time {gx.flat_time} s does not equal N·dwell = {flat_time} s"
        )
    if abs(float(gx.amplitude) - amplitude) > 1e-6 * abs(amplitude):
        raise RuntimeError(
            f"readout amplitude {gx.amplitude} Hz/m drifted from {amplitude} Hz/m"
        )

    raster = float(system.grad_raster_time)
    flat_pre = 0.5 * float(gx.flat_time) - 0.5 * float(gx.rise_time)
    flat_pre = round(flat_pre / raster) * raster
    if flat_pre < raster:
        gx_pre = pp.make_trapezoid(
            channel="x",
            area=-float(gx.area) / 2.0,
            system=system,
        )
    else:
        gx_pre = pp.make_trapezoid(
            channel="x",
            amplitude=-float(gx.amplitude),
            flat_time=flat_pre,
            system=system,
        )
    area_err = abs(float(gx_pre.area) + 0.5 * float(gx.area))
    if area_err > 1e-6 * abs(float(gx.area)):
        gx_pre = pp.make_trapezoid(
            channel="x",
            area=-float(gx.area) / 2.0,
            system=system,
        )
        area_err = abs(float(gx_pre.area) + 0.5 * float(gx.area))
    if area_err > 1e-6 * abs(float(gx.area)):
        raise RuntimeError(
            f"prephaser area {gx_pre.area} is not half the readout area {gx.area}"
        )
    if float(gx_pre.amplitude) * float(gx.amplitude) >= 0:
        raise RuntimeError("prephaser and readout must have opposite signs")

    adc = pp.make_adc(
        num_samples=n_read,
        dwell=dwell_s,
        delay=float(gx.rise_time),
        system=system,
    )
    if abs(float(adc.delay) - float(gx.rise_time)) > 1e-12:
        raise RuntimeError(
            f"ADC delay {adc.delay} s left the readout rise {gx.rise_time} s, "
            "so the samples would not sit on the plateau"
        )
    if abs(float(adc.dwell) * n_read - float(gx.flat_time)) > 1e-9:
        raise RuntimeError("ADC window does not equal the readout flat time")

    gy_natural = float(
        pp.calc_duration(pp.make_trapezoid(channel="y", area=float(ky[0]), system=system))
    )
    gz_natural = float(
        pp.calc_duration(pp.make_trapezoid(channel="z", area=float(kz[0]), system=system))
    )
    blip_duration = max(gy_natural, gz_natural)
    gy_events, gy_steps = _fixed_duration_blips(
        system, "y", ky, blip_duration, gamma_hz_per_t, "ky"
    )
    gz_events, gz_steps = _fixed_duration_blips(
        system, "z", kz, blip_duration, gamma_hz_per_t, "kz"
    )

    rf = pp.make_block_pulse(
        np.deg2rad(flip_deg),
        system=system,
        duration=rf_duration,
        delay=system.rf_dead_time,
        use="excitation",
    )
    recovery = pp.make_delay(recovery_s)
    seq = pp.Sequence(system)
    for gz in gz_events:
        for gy in gy_events:
            seq.add_block(rf)
            seq.add_block(gy, gz)
            seq.add_block(gx_pre)
            seq.add_block(gx, adc)
            seq.add_block(recovery)
    timing_ok, timing_errors = seq.check_timing()
    if not timing_ok:
        raise RuntimeError(f"3D phase-encoding timing failed: {timing_errors[:3]}")
    refocus = np.asarray(seq.calculate_kspace(output_as_dict=True)["t_refocusing"])
    if refocus.size != 0:
        raise RuntimeError("3D phase-encoding sequence has a refocusing pulse")

    n_exc = n_phase * n_partition
    kspace = seq.calculate_kspace(output_as_dict=True)
    kx_adc = np.asarray(kspace["k_traj_adc"][0], dtype=np.float64).reshape(n_exc, n_read)
    ky_adc = np.asarray(kspace["k_traj_adc"][1], dtype=np.float64).reshape(n_exc, n_read)
    kz_adc = np.asarray(kspace["k_traj_adc"][2], dtype=np.float64).reshape(n_exc, n_read)
    kx_line = kx_adc[0]
    kx_center = 0.5 * (float(kx_line[n_read // 2 - 1]) + float(kx_line[n_read // 2]))
    if abs(kx_center) > 1e-3:
        raise RuntimeError(f"kx is not centered at mid-ADC (kx={kx_center} 1/m)")
    if float(np.max(np.abs(kx_adc - kx_line[None, :]))) > 1e-3:
        raise RuntimeError("kx differs between phase-encode lines")
    if float(np.max(ky_adc.max(axis=1) - ky_adc.min(axis=1))) > 1e-3:
        raise RuntimeError("ky changes during a readout")
    if float(np.max(kz_adc.max(axis=1) - kz_adc.min(axis=1))) > 1e-3:
        raise RuntimeError("kz changes during a readout")
    ky_played = ky_adc.mean(axis=1).reshape(n_partition, n_phase)
    kz_played = kz_adc.mean(axis=1).reshape(n_partition, n_phase)
    if float(np.max(np.abs(ky_played - ky[None, :]))) > 1e-3:
        raise RuntimeError("played ky left the prescribed ordinates")
    if float(np.max(np.abs(kz_played - kz[:, None]))) > 1e-3:
        raise RuntimeError("played kz left the prescribed ordinates")
    if float(np.max(ky_played[:, 0]) - float(np.min(ky_played[:, 0]))) > 1e-6:
        raise RuntimeError("the first ky of each plane is not the same")

    keys = list(seq.block_events)
    if len(keys) != 5 * n_exc:
        raise RuntimeError(f"expected {5 * n_exc} blocks, got {len(keys)}")
    block_durations = [float(pp.calc_duration(seq.get_block(key))) for key in keys[:5]]
    tr_s = float(sum(block_durations))
    meta = {
        "kind": "phase_encode_volume",
        "n_read": n_read,
        "n_phase": n_phase,
        "n_partition": n_partition,
        "n_excitations": n_exc,
        "loop_order": "kz outer, ky inner, kx readout",
        "dwell_s": dwell_s,
        "fov_x_m": fov_x_m,
        "fov_y_m": fov_y_m,
        "fov_z_m": fov_z_m,
        "bandwidth_hz": bandwidth_hz,
        "pixel_bandwidth_hz": bandwidth_hz / n_read,
        "delta_x_m": fov_x_m / n_read,
        "delta_y_m": fov_y_m / n_phase,
        "delta_z_m": fov_z_m / n_partition,
        "delta_ky_per_m": -1.0 / fov_y_m,
        "delta_kz_per_m": -1.0 / fov_z_m,
        "g_abs_T_per_m": g_abs,
        "g_abs_mT_per_m": g_abs * 1e3,
        "readout_sign": float(readout_sign),
        "readout_amplitude_Hz_per_m": float(gx.amplitude),
        "readout_area_per_m": float(gx.area),
        "readout_rise_s": float(gx.rise_time),
        "readout_flat_s": float(gx.flat_time),
        "readout_fall_s": float(gx.fall_time),
        "prephaser_amplitude_Hz_per_m": float(gx_pre.amplitude),
        "prephaser_area_per_m": float(gx_pre.area),
        "prephaser_rise_s": float(gx_pre.rise_time),
        "prephaser_flat_s": float(gx_pre.flat_time),
        "prephaser_fall_s": float(gx_pre.fall_time),
        "rf_duration_s": float(rf.shape_dur),
        "rf_delay_s": float(rf.delay),
        "rf_flip_deg": flip_deg,
        "adc_delay_s": float(adc.delay),
        "kx_adc_first_per_m": float(kx_line[0]),
        "kx_adc_last_per_m": float(kx_line[-1]),
        "kx_mid_adc_per_m": kx_center,
        "ky_first_per_m": float(ky[0]),
        "ky_last_per_m": float(ky[-1]),
        "ky_per_m": [float(value) for value in ky],
        "kz_first_per_m": float(kz[0]),
        "kz_last_per_m": float(kz[-1]),
        "kz_per_m": [float(value) for value in kz],
        "gy_duration_natural_s": gy_natural,
        "gz_duration_natural_s": gz_natural,
        "blip_duration_s": blip_duration,
        "gy_steps": gy_steps,
        "gz_steps": gz_steps,
        "recovery_s": recovery_s,
        "tr_s": tr_s,
        "block_durations_s": block_durations,
        "gamma_hz_per_t": gamma_hz_per_t,
        "b0_tesla": float(b0_tesla),
        "slice_select": False,
        "timing_ok": True,
    }
    return seq, meta


def slice_selective_cartesian(
    *,
    slice_offsets_m: tuple[float, ...] | list[float],
    n_read: int = 32,
    n_phase: int = 32,
    dwell_s: float = 20e-6,
    fov_x_m: float = 0.16,
    fov_y_m: float = 0.16,
    slice_thickness_m: float = 0.010,
    rf_duration_s: float = 2.56e-3,
    time_bw_product: float = 4.0,
    readout_sign: float = -1.0,
    recovery_s: float = 15.0,
    flip_deg: float = 90.0,
    b0_tesla: float = 3.0,
    gamma_hz_per_t: float = 42_576_000.0,
) -> tuple[pp.Sequence, dict]:
    """Slice-selective sinc, a ky blip, then the centered readout, for each slice.

    The sinc is the slice-selection pulse: time–bandwidth product 4, duration
    2.56 ms, no apodization, ``center_pos`` 0.5, rephaser area −½ the
    slice-select area. Slice ``s`` sets ``rf.freq_offset = Gz * z_s`` with the
    phase offset left at 0. The outer loop is the slice. The inner loop is ky
    from ``phase_encode_ordinates``. There is no kz blip.

    The readout matches the phase-encoding demo. The prephaser centers kx in
    the ADC window. That interval centers kx. It is not an echo time. The
    rephaser makes kz at the ADC equal kz at the RF center. That interval is
    not an echo time either. ``recovery_s`` is a wait. It is not an echo time.
    """
    offsets = tuple(float(value) for value in slice_offsets_m)
    n_read = int(n_read)
    n_phase = int(n_phase)
    dwell_s = float(dwell_s)
    fov_x_m = float(fov_x_m)
    fov_y_m = float(fov_y_m)
    slice_thickness_m = float(slice_thickness_m)
    rf_duration_s = float(rf_duration_s)
    time_bw_product = float(time_bw_product)
    recovery_s = float(recovery_s)
    gamma_hz_per_t = float(gamma_hz_per_t)
    flip_deg = float(flip_deg)
    if len(offsets) < 1:
        raise ValueError("slice_offsets_m must contain at least one slice")
    if n_read < 2 or n_read % 2 != 0:
        raise ValueError(f"n_read must be an even integer >= 2, got {n_read}")
    if dwell_s <= 0 or fov_x_m <= 0 or fov_y_m <= 0 or slice_thickness_m <= 0:
        raise ValueError("dwell, fields of view, and slice thickness must be positive")
    if recovery_s <= 0:
        raise ValueError(f"recovery_s must be positive, got {recovery_s}")
    if abs(abs(float(readout_sign)) - 1.0) > 1e-12:
        raise ValueError(f"readout_sign must be +1 or -1, got {readout_sign}")

    system = pp.Opts(
        max_grad=30,
        grad_unit="mT/m",
        max_slew=130,
        slew_unit="T/m/s",
        rf_dead_time=100e-6,
        adc_dead_time=20e-6,
        rf_raster_time=10e-6,
        grad_raster_time=10e-6,
        rf_ringdown_time=0.0,
        B0=float(b0_tesla),
    )
    if abs(float(system.gamma) - gamma_hz_per_t) > 1e-6:
        raise RuntimeError(
            f"pypulseq gamma {system.gamma} does not match γ/(2π) = {gamma_hz_per_t}"
        )
    raster = float(system.rf_raster_time)
    n_rf = int(round(rf_duration_s / raster))
    if n_rf < 2 or abs(n_rf * raster - rf_duration_s) > 1e-12:
        raise ValueError(
            f"rf_duration_s={rf_duration_s} is not a positive multiple of the RF raster {raster}"
        )
    bandwidth_hz = time_bw_product / rf_duration_s
    rf, gz, gzr = pp.make_sinc_pulse(
        flip_angle=np.deg2rad(flip_deg),
        system=system,
        duration=rf_duration_s,
        slice_thickness=slice_thickness_m,
        time_bw_product=time_bw_product,
        apodization=0.0,
        center_pos=0.5,
        return_gz=True,
        use="excitation",
        delay=0.0,
    )
    if int(np.asarray(rf.signal).size) != n_rf:
        raise RuntimeError(f"expected {n_rf} RF samples, got {np.asarray(rf.signal).size}")
    if abs(float(rf.freq_offset)) > 1e-9 or abs(float(rf.phase_offset)) > 1e-9:
        raise RuntimeError("make_sinc_pulse did not start on resonance with zero phase offset")
    if abs(float(gz.amplitude) - bandwidth_hz / slice_thickness_m) > 1e-6 * abs(float(gz.amplitude)):
        raise RuntimeError("slice-select plateau is not BW_rf / thickness")
    if abs(float(gzr.area) + 0.5 * float(gz.area)) > 1e-6 * abs(float(gz.area)):
        raise RuntimeError("rephaser area is not −½ the slice-select area")

    ky = phase_encode_ordinates(n_phase, fov_y_m)
    gy_events, _gy_duration, gy_steps = _phase_encode_blips(system, ky, gamma_hz_per_t)
    gx, gx_pre, adc, g_abs, readout_bandwidth_hz = _readout_pair(
        system,
        n_adc=n_read,
        dwell_s=dwell_s,
        fov_m=fov_x_m,
        readout_sign=readout_sign,
        gamma_hz_per_t=gamma_hz_per_t,
        echo_fraction=0.5,
    )
    if gx_pre is None:
        raise RuntimeError("the multislice readout is missing its prephaser")
    recovery = pp.make_delay(recovery_s)
    seq = pp.Sequence(system)
    freq_offsets = []
    for offset in offsets:
        rf_slice = copy(rf)
        rf_slice.signal = np.array(rf.signal, copy=True)
        rf_slice.freq_offset = float(gz.amplitude) * float(offset)
        freq_offsets.append(float(rf_slice.freq_offset))
        for gy in gy_events:
            seq.add_block(rf_slice, gz)
            seq.add_block(gzr)
            seq.add_block(gy)
            seq.add_block(gx_pre)
            seq.add_block(gx, adc)
            seq.add_block(recovery)
    timing_ok, timing_errors = seq.check_timing()
    if not timing_ok:
        raise RuntimeError(f"multislice timing failed: {timing_errors[:3]}")
    refocus = np.asarray(seq.calculate_kspace(output_as_dict=True)["t_refocusing"])
    if refocus.size != 0:
        raise RuntimeError("multislice sequence has a refocusing pulse")

    n_slice = len(offsets)
    n_exc = n_slice * n_phase
    kspace = seq.calculate_kspace(output_as_dict=True)
    kx_adc = np.asarray(kspace["k_traj_adc"][0], dtype=np.float64).reshape(n_exc, n_read)
    ky_adc = np.asarray(kspace["k_traj_adc"][1], dtype=np.float64).reshape(n_exc, n_read)
    kz_adc = np.asarray(kspace["k_traj_adc"][2], dtype=np.float64).reshape(n_exc, n_read)
    t_adc = np.asarray(kspace["t_adc"], dtype=np.float64).reshape(n_exc, n_read)
    kx_line = kx_adc[0]
    kx_center = 0.5 * (float(kx_line[n_read // 2 - 1]) + float(kx_line[n_read // 2]))
    if abs(kx_center) > 1e-3:
        raise RuntimeError(f"kx is not centered at mid-ADC (kx={kx_center} 1/m)")
    if float(np.max(np.abs(kx_adc - kx_line[None, :]))) > 1e-3:
        raise RuntimeError("kx differs between lines")
    if float(np.max(ky_adc.max(axis=1) - ky_adc.min(axis=1))) > 1e-3:
        raise RuntimeError("ky changes during a readout")
    if float(np.max(kz_adc.max(axis=1) - kz_adc.min(axis=1))) > 1e-3:
        raise RuntimeError("kz changes during a readout")
    ky_played = ky_adc.mean(axis=1).reshape(n_slice, n_phase)
    if float(np.max(np.abs(ky_played - ky[None, :]))) > 1e-3:
        raise RuntimeError("played ky left the prescribed ordinates")
    kz_line = float(np.mean(kz_adc[0]))
    if float(np.max(np.abs(kz_adc - kz_line))) > 1e-3:
        raise RuntimeError("kz at the ADC is not the same on every line")

    keys = list(seq.block_events)
    if len(keys) != 6 * n_exc:
        raise RuntimeError(f"expected {6 * n_exc} blocks, got {len(keys)}")
    block_durations = [float(pp.calc_duration(seq.get_block(key))) for key in keys[:6]]
    g_hz_per_m = float(gz.amplitude)
    meta = {
        "kind": "slice_selective_cartesian",
        "n_read": n_read,
        "n_phase": n_phase,
        "n_slice": n_slice,
        "n_excitations": n_exc,
        "n_rf": n_rf,
        "loop_order": "slice outer, ky inner, kx readout",
        "dwell_s": dwell_s,
        "fov_x_m": fov_x_m,
        "fov_y_m": fov_y_m,
        "bandwidth_hz": readout_bandwidth_hz,
        "rf_bandwidth_hz": bandwidth_hz,
        "pixel_bandwidth_hz": readout_bandwidth_hz / n_read,
        "delta_x_m": fov_x_m / n_read,
        "delta_y_m": fov_y_m / n_phase,
        "slice_thickness_m": slice_thickness_m,
        "predicted_thickness_m": bandwidth_hz / g_hz_per_m,
        "slice_offsets_m": list(offsets),
        "rf_freq_offset_hz": freq_offsets,
        "g_slice_Hz_per_m": g_hz_per_m,
        "g_slice_T_per_m": g_hz_per_m / gamma_hz_per_t,
        "g_slice_mT_per_m": g_hz_per_m / gamma_hz_per_t * 1e3,
        "g_abs_T_per_m": g_abs,
        "g_abs_mT_per_m": g_abs * 1e3,
        "readout_sign": float(readout_sign),
        "readout_amplitude_Hz_per_m": float(gx.amplitude),
        "readout_rise_s": float(gx.rise_time),
        "readout_flat_s": float(gx.flat_time),
        "readout_fall_s": float(gx.fall_time),
        "prephaser_area_per_m": float(gx_pre.area),
        "prephaser_amplitude_Hz_per_m": float(gx_pre.amplitude),
        "prephaser_rise_s": float(gx_pre.rise_time),
        "prephaser_flat_s": float(gx_pre.flat_time),
        "prephaser_fall_s": float(gx_pre.fall_time),
        "rf_duration_s": float(rf.shape_dur),
        "rf_delay_s": float(rf.delay),
        "rf_flip_deg": flip_deg,
        "rf_peak_Hz": float(np.max(np.real(np.asarray(rf.signal)))),
        "time_bw_product": time_bw_product,
        "apodization": 0.0,
        "center_pos": 0.5,
        "gz_area_per_m": float(gz.area),
        "gz_delay_s": float(gz.delay),
        "gz_rise_s": float(gz.rise_time),
        "gz_flat_s": float(gz.flat_time),
        "gz_fall_s": float(gz.fall_time),
        "gzr_area_per_m": float(gzr.area),
        "gzr_rise_s": float(gzr.rise_time),
        "gzr_flat_s": float(gzr.flat_time),
        "gzr_fall_s": float(gzr.fall_time),
        "rephaser_over_slice_select_area": float(gzr.area) / float(gz.area),
        "kz_adc_per_m": kz_line,
        "kx_mid_adc_per_m": kx_center,
        "adc_first_s": float(t_adc[0, 0]),
        "adc_sample_s": [float(value) for value in t_adc[0]],
        "ky_first_per_m": float(ky[0]),
        "ky_last_per_m": float(ky[-1]),
        "delta_ky_per_m": -1.0 / fov_y_m,
        "gy_first_mT_per_m": float(gy_steps[0]["amplitude_mT_per_m"]),
        "gy_steps": gy_steps,
        "recovery_s": recovery_s,
        "block_durations_s": block_durations,
        "gamma_hz_per_t": gamma_hz_per_t,
        "b0_tesla": float(b0_tesla),
        "slice_select": True,
        "kz_phase_encode": False,
        "timing_ok": True,
    }
    return seq, meta
