"""Pulse sequences for the teaching demos.

Hard-pulse pulse-acquire and spin echo, a frequency-encoding readout, a
slice-selective sinc played with a slice-select gradient, and a Cartesian
phase-encode loop in front of that readout.
"""

from __future__ import annotations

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

    No phase-encode and no readout gradient.
    """
    duration_s = float(duration_s)
    time_bw_product = float(time_bw_product)
    slice_thickness_m = float(slice_thickness_m)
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
        raise RuntimeError("slice-select RF is on resonance with zero phase offset")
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
