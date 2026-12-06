"""Analytical singlet used only as a check on simulated ADC samples."""

from __future__ import annotations

import numpy as np


def single_isochromat_model(
    time_s: np.ndarray,
    *,
    pd: float,
    flip_rad: float,
    t2_s: float,
    b0_hz: float,
) -> np.ndarray:
    """Complex FID used only as a check on the simulated samples.

    ``t`` is seconds after the instantaneous radiofrequency rotation.
    The sign ``exp(-i 2π B0 t)`` is the combination of MRzero's B0 rotation
    and its ADC phase of π/2. It is not a claim about a scanner receiver.
    """
    time_s = np.asarray(time_s, dtype=np.float64)
    envelope = float(pd) * np.sin(float(flip_rad)) * np.exp(-time_s / float(t2_s))
    return envelope * np.exp(-1j * 2.0 * np.pi * float(b0_hz) * time_s)
