"""Hard-pulse pulse-acquire and spin-echo sequences for the FID spectrum demo."""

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
