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
